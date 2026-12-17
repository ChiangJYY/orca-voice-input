"""Low-latency microphone audio recorder with real-time FFT levels & live 16kHz PCM streaming."""

from __future__ import annotations

import logging
import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


def _resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or audio.size == 0:
        return audio
    new_len = max(1, int(round(audio.size * (dst_rate / float(src_rate)))))
    old_idx = np.linspace(0.0, audio.size - 1, num=audio.size, dtype=np.float64)
    new_idx = np.linspace(0.0, audio.size - 1, num=new_len, dtype=np.float64)
    return np.interp(new_idx, old_idx, audio).astype(np.float32)


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    """Convert 1D float32 [-1.0, 1.0] samples to raw little-endian 16-bit PCM bytes."""
    if audio.size == 0:
        return b""
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    return (np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _soft_limit_float32(samples: np.ndarray, knee: float = 0.80, ceiling: float = 0.98) -> np.ndarray:
    """Apply smooth soft-knee tanh limiting above `knee` to prevent harsh clipping."""
    if samples.size == 0:
        return samples
    out = np.asarray(samples, dtype=np.float32)
    abs_x = np.abs(out)
    over = abs_x > knee
    if not np.any(over):
        return out
    out = out.copy()
    headroom = max(0.02, ceiling - knee)
    excess = abs_x[over] - knee
    compressed = knee + headroom * np.tanh(excess / headroom)
    out[over] = np.sign(out[over]) * compressed
    return out


class SoftAudioAGC:
    """Smooth real-time software Automatic Gain Control + soft limiter for distant/quiet mics.

    Boosts soft distant desktop lavalier speech (RMS ~0.0012..0.015) up to comfortable
    cloud-ASR dictation level (target RMS ~0.065) with smooth gain transitions (zero clicks)
    and soft-knee limiting (zero distortion on loud plosives).
    """

    def __init__(
        self,
        target_rms: float = 0.065,
        min_gain: float = 1.0,
        max_gain: float = 32.0,
        min_active_rms: float = 0.0008,
        attack_alpha: float = 0.45,
        release_alpha: float = 0.22,
    ) -> None:
        self.target_rms = max(0.02, min(0.20, float(target_rms)))
        self.min_gain = max(0.5, float(min_gain))
        self.max_gain = max(self.min_gain, float(max_gain))
        self.min_active_rms = max(0.0002, float(min_active_rms))
        self.attack_alpha = max(0.05, min(1.0, float(attack_alpha)))
        self.release_alpha = max(0.05, min(1.0, float(release_alpha)))
        self._gain: float = 1.0
        self._initialized: bool = False
        self.last_gain: float = 1.0
        self.max_applied_gain: float = 1.0

    def reset(self) -> None:
        self._gain = 1.0
        self._initialized = False
        self.last_gain = 1.0
        self.max_applied_gain = 1.0

    def prime_from_rms(self, reference_rms: float) -> float:
        """Initialize gain immediately from confirmed onset speech RMS so pre-roll has matching loudness."""
        ref = float(reference_rms)
        if ref < self.min_active_rms:
            return self._gain
        desired = min(self.max_gain, max(self.min_gain, self.target_rms / ref))
        if not self._initialized:
            self._gain = desired
            self._initialized = True
        else:
            self._gain = 0.5 * self._gain + 0.5 * desired
        self.last_gain = self._gain
        if self._gain > self.max_applied_gain:
            self.max_applied_gain = self._gain
        return self._gain

    def process_pcm16(self, pcm16_bytes: bytes) -> tuple[bytes, float, float]:
        """Amplify one PCM16 chunk smoothly. Returns `(amplified_bytes, out_rms, applied_gain)`."""
        if not pcm16_bytes or len(pcm16_bytes) < 2:
            return pcm16_bytes, 0.0, 1.0
        samples = np.frombuffer(pcm16_bytes, dtype="<i2").astype(np.float32) / 32768.0
        if samples.size == 0:
            return pcm16_bytes, 0.0, 1.0

        sig = samples - float(np.mean(samples))
        in_rms = float(np.sqrt(np.mean(np.square(sig))))
        peak = float(np.max(np.abs(sig)))

        prev_gain = self._gain
        if in_rms >= self.min_active_rms:
            desired = min(self.max_gain, max(self.min_gain, self.target_rms / in_rms))
            # Respect peak ceiling headroom so sudden loud transients drop gain immediately
            if peak > 1e-6:
                peak_cap = 0.88 / peak
                desired = min(desired, max(self.min_gain, peak_cap))
            if not self._initialized:
                next_gain = desired
                self._initialized = True
            elif desired < prev_gain:
                # Fast attack downward when signal gets louder
                next_gain = prev_gain + (desired - prev_gain) * self.attack_alpha
            else:
                # Smooth release upward when signal is soft
                next_gain = prev_gain + (desired - prev_gain) * self.release_alpha
        else:
            # Brief intra-speech dip/pause: hold current gain gently without pumping background hiss
            next_gain = prev_gain if self._initialized else 1.0

        next_gain = min(self.max_gain, max(self.min_gain, next_gain))
        self._gain = next_gain
        self.last_gain = next_gain
        if next_gain > self.max_applied_gain:
            self.max_applied_gain = next_gain

        # Smooth per-sample ramp over the first ~10ms (160 samples) to prevent step clicks
        ramp_len = min(160, sig.size)
        if abs(next_gain - prev_gain) > 0.05 and ramp_len > 1:
            gains = np.full(sig.size, next_gain, dtype=np.float32)
            gains[:ramp_len] = np.linspace(prev_gain, next_gain, num=ramp_len, dtype=np.float32)
            scaled = sig * gains
        else:
            scaled = sig * next_gain

        limited = _soft_limit_float32(scaled, knee=0.80, ceiling=0.98)
        out_rms = float(np.sqrt(np.mean(np.square(limited))))
        out_bytes = (np.clip(limited, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        return out_bytes, out_rms, next_gain


def apply_soft_agc_float32(
    audio: np.ndarray,
    target_rms: float = 0.065,
    max_gain: float = 32.0,
) -> np.ndarray:
    """Normalize quiet float32 audio (e.g. for REST backup channel) with soft-knee limiting."""
    if audio.size == 0:
        return audio
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    mono = mono - float(np.mean(mono))
    # Estimate speech loudness from upper-energy 100ms chunks so pauses don't bias gain
    chunk_len = 1600
    chunk_rms_vals: list[float] = []
    for off in range(0, mono.size, chunk_len):
        seg = mono[off : off + chunk_len]
        if seg.size >= 320:
            chunk_rms_vals.append(float(np.sqrt(np.mean(np.square(seg)))))
    if chunk_rms_vals:
        ref_rms = float(np.percentile(chunk_rms_vals, 85))
    else:
        ref_rms = float(np.sqrt(np.mean(np.square(mono))))
    if ref_rms < 0.0005:
        return mono
    gain = min(float(max_gain), max(1.0, float(target_rms) / ref_rms))
    if gain <= 1.05:
        return mono
    return _soft_limit_float32(mono * gain, knee=0.80, ceiling=0.98)


def compute_spectrum_bars(
    samples: np.ndarray,
    sample_rate: int = 16000,
    num_bars: int = 20,
    visual_gain: float | None = None,
) -> tuple[list[float], float]:
    """Compute normalized [0.0, 1.0] speech-band FFT spectrum bars and raw RMS volume.

    Includes soft visual auto-gain so distant desktop lavalier mics (RMS ~0.0015..0.005)
    produce lively, clearly visible HUD bar movement while pure silence stays exactly 0.0.
    """
    n_bars = max(4, int(num_bars))
    if samples.size == 0:
        return [0.0] * n_bars, 0.0

    sig = np.asarray(samples, dtype=np.float32).reshape(-1)
    sig = sig - float(np.mean(sig))
    rms = float(np.sqrt(np.mean(np.square(sig))))
    if rms < 1e-6:
        return [0.0] * n_bars, 0.0

    # Soft visual AGC: gently lift quiet voice signals (0.0012..0.025) toward 0.055
    # while keeping ultra-quiet digital noise (<0.0004) restrained.
    if visual_gain is None:
        if rms >= 0.0010:
            auto_gain = min(22.0, max(1.0, 0.055 / rms))
        elif rms >= 0.0003:
            # Smooth ramp from 1x at 0.0003 to full auto-gain at 0.0010
            t = (rms - 0.0003) / 0.0007
            auto_gain = 1.0 + t * (min(22.0, 0.055 / 0.0010) - 1.0)
        else:
            auto_gain = 1.0
    else:
        auto_gain = max(1.0, min(32.0, float(visual_gain)))

    vis_sig = _soft_limit_float32(sig * auto_gain, knee=0.85, ceiling=0.98)
    vis_rms = float(np.sqrt(np.mean(np.square(vis_sig))))

    n_fft = min(1024, vis_sig.size)
    if n_fft < 64:
        lvl = min(1.0, math.log1p(vis_rms * 35.0) / math.log1p(4.0))
        return [lvl] * n_bars, rms

    seg = vis_sig[-n_fft:]
    window = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(np.fft.rfft(seg * window)) / (n_fft * 0.5)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(max(8000, sample_rate)))

    f_min = 90.0
    f_max = min(4400.0, float(sample_rate) * 0.45)
    edges = np.geomspace(f_min, f_max, num=n_bars + 1)

    raw_bands: list[float] = []
    for i in range(n_bars):
        lo, hi = edges[i], edges[i + 1]
        mask = (freqs >= lo) & (freqs <= hi)
        if np.any(mask):
            mag = float(np.sqrt(np.mean(np.square(spec[mask]))))
        else:
            idx = int(np.argmin(np.abs(freqs - (lo + hi) * 0.5)))
            mag = float(spec[idx])
        gated = max(0.0, mag - 0.0005)
        val = math.log1p(gated * 95.0) / math.log1p(7.5)
        raw_bands.append(min(1.0, max(0.0, val)))

    rms_norm = min(1.0, math.log1p(max(0.0, vis_rms - 0.0008) * 55.0) / math.log1p(5.5))

    ordered = [0.0] * n_bars
    mid_l = (n_bars - 1) // 2
    mid_r = n_bars // 2
    for idx, energy in enumerate(raw_bands):
        step = idx // 2
        if idx % 2 == 0:
            pos = max(0, mid_l - step)
        else:
            pos = min(n_bars - 1, mid_r + step)
        dist = abs(pos - (n_bars - 1) * 0.5) / max(1.0, n_bars * 0.5)
        weight = 1.0 - 0.28 * (dist * dist)
        combined = (0.72 * energy + 0.28 * rms_norm) * weight
        ordered[pos] = min(1.0, max(0.0, combined))

    return ordered, rms


@dataclass(frozen=True)
class SpeechChunkFeatures:
    """Lightweight 16kHz speech-band acoustic features for client-side VAD gating."""

    rms: float
    band_rms: float
    band_ratio: float
    lf_ratio: float
    hf_ratio: float
    flatness: float
    zcr: float
    crest: float
    active_sf: int
    max_consec_sf: int
    sf_peak_to_med: float
    band_vs_hf: float = 0.0


def analyze_speech_chunk(
    pcm16_bytes: bytes,
    sample_rate: int = 16000,
    sf_rms_thresh: float = 0.0012,
) -> SpeechChunkFeatures:
    """Extract 250-3500Hz speech-band energy, spectral flatness, ZCR, crest, and 20ms subframe continuity."""
    if not pcm16_bytes or len(pcm16_bytes) < 320:
        return SpeechChunkFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0, 0, 0.0, 0.0)

    samples = np.frombuffer(pcm16_bytes, dtype="<i2").astype(np.float32) / 32768.0
    n = samples.size
    if n < 160:
        return SpeechChunkFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0, 0, 0.0, 0.0)

    sig = samples - float(np.mean(samples))
    rms = float(np.sqrt(np.mean(np.square(sig))))
    if rms < 1e-6:
        return SpeechChunkFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0, 0, 0.0, 0.0)

    # Full-chunk power spectrum (speech band 250-3500Hz, low rumble/BGM bass <200Hz, high hiss/clicks >3800Hz)
    win = np.hanning(n).astype(np.float32)
    spec_pow = np.square(np.abs(np.fft.rfft(sig * win)))
    freqs = np.fft.rfftfreq(n, d=1.0 / float(max(8000, sample_rate)))
    total_pow = float(np.sum(spec_pow)) + 1e-12

    band_mask = (freqs >= 250.0) & (freqs <= 3500.0)
    lf_mask = freqs < 200.0
    hf_mask = freqs > 3800.0

    band_pow_arr = spec_pow[band_mask]
    band_sum = float(np.sum(band_pow_arr))
    hf_sum = float(np.sum(spec_pow[hf_mask]))
    band_ratio = band_sum / total_pow
    lf_ratio = float(np.sum(spec_pow[lf_mask])) / total_pow
    hf_ratio = hf_sum / total_pow
    # Bass-immune speech-vs-hiss dominance: prevents <250Hz BGM bass from masking human speech
    band_vs_hf = band_sum / (band_sum + hf_sum + 1e-12)
    band_rms = rms * math.sqrt(max(0.0, band_ratio))

    # Wiener spectral flatness inside 250-3500Hz:
    # White/breath/keyboard/cough noise -> ~0.47-0.70; voiced harmonic human speech -> ~0.004-0.38
    if band_pow_arr.size > 0:
        safe_bp = band_pow_arr + 1e-12
        flatness = float(np.exp(np.mean(np.log(safe_bp))) / (float(np.mean(safe_bp)) + 1e-12))
    else:
        flatness = 1.0

    zcr = float(np.mean((sig[:-1] * sig[1:]) < 0.0))
    crest = float(np.max(np.abs(sig))) / (rms + 1e-9)

    # 20ms subframe pulse-width check (discriminates continuous speech >=40ms vs <40ms key/mouse clicks)
    sf_len = max(160, int(round(sample_rate * 0.02)))
    n_sf = max(1, n // sf_len)
    sf_band_rms_list: list[float] = []
    sf_active_flags: list[bool] = []
    sf_win = np.hanning(sf_len).astype(np.float32)
    sf_freqs = np.fft.rfftfreq(sf_len, d=1.0 / float(max(8000, sample_rate)))
    sf_band_mask = (sf_freqs >= 250.0) & (sf_freqs <= 3500.0)
    sf_hf_mask = sf_freqs > 3800.0

    for i in range(n_sf):
        sf = sig[i * sf_len : (i + 1) * sf_len]
        sf_rms = float(np.sqrt(np.mean(np.square(sf))))
        if sf_rms < 1e-6:
            sf_band_rms_list.append(0.0)
            sf_active_flags.append(False)
            continue
        sf_sp = np.square(np.abs(np.fft.rfft(sf * sf_win)))
        sf_total = float(np.sum(sf_sp)) + 1e-12
        sf_band_sum = float(np.sum(sf_sp[sf_band_mask]))
        sf_hf_sum = float(np.sum(sf_sp[sf_hf_mask]))
        sf_br = sf_band_sum / sf_total
        sf_bvh = sf_band_sum / (sf_band_sum + sf_hf_sum + 1e-12)
        sf_brms = sf_rms * math.sqrt(max(0.0, sf_br))
        sf_z = float(np.mean((sf[:-1] * sf[1:]) < 0.0))
        sf_band_rms_list.append(sf_brms)
        sf_active_flags.append(
            sf_brms >= sf_rms_thresh
            and sf_br >= 0.06
            and sf_bvh >= 0.52
            and sf_z <= 0.38
        )

    active_sf = sum(sf_active_flags)
    max_consec_sf = 0
    cur_run = 0
    for flag in sf_active_flags:
        if flag:
            cur_run += 1
            if cur_run > max_consec_sf:
                max_consec_sf = cur_run
        else:
            cur_run = 0

    med_sf = float(np.median(sf_band_rms_list)) + 1e-6
    sf_peak_to_med = max(sf_band_rms_list) / med_sf

    return SpeechChunkFeatures(
        rms=rms,
        band_rms=band_rms,
        band_ratio=band_ratio,
        lf_ratio=lf_ratio,
        hf_ratio=hf_ratio,
        flatness=flatness,
        zcr=zcr,
        crest=crest,
        active_sf=active_sf,
        max_consec_sf=max_consec_sf,
        sf_peak_to_med=sf_peak_to_med,
        band_vs_hf=band_vs_hf,
    )


class SpeechBandVADGate:
    """Client-side speech-band adaptive VAD gate + Soft AGC for distant desktop lavalier mics.

    Hardened against desktop BGM & sustained-speech floor drift:
    - `noise_floor` (`ambient_floor`) updates ONLY from genuinely quiet / room-silence frames
      (`band_rms <= quiet_floor_ceiling`) and is hard-clamped `<= max_noise_floor` (0.00095).
      Continuous BGM or sustained speech can NEVER push the floor upward.
    - Effective onset & sustain thresholds are strictly hard-capped (`<= 0.0016` onset /
      `<= 0.00115` sustain with default config) so normal far-field speech corresponding to
      visible HUD spectrum bar movement is always passed through even over continuous BGM.
    - Uses bass-immune speech-vs-hiss dominance (`band_vs_hf`), spectral flatness, ZCR, crest,
      and 20ms subframe continuity to keep blocking pure digital silence, ultra-quiet room idle,
      broadband white noise, and brief keyboard/mouse micro-clicks.
    - Applies real-time `SoftAudioAGC` (target RMS ~0.065, soft-knee limiter) to all confirmed
      real-speech chunks (including 300ms Pre-Roll and 800ms Hangover) before streaming to cloud.
    """

    HARD_MAX_NOISE_FLOOR: float = 0.00095
    HARD_QUIET_FLOOR_CEILING: float = 0.00105
    HARD_MAX_ONSET_RMS: float = 0.0016

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_ms: int = 100,
        pre_roll_ms: int = 300,
        hangover_ms: int = 800,
        zero_tail_ms: int = 1500,
        onset_confirm_chunks: int = 2,
        min_band_rms: float = 0.0012,
        snr_multiplier: float = 1.65,
        max_onset_rms: float = 0.0025,
        max_noise_floor: float = HARD_MAX_NOISE_FLOOR,
        quiet_floor_ceiling: float = HARD_QUIET_FLOOR_CEILING,
        agc_enabled: bool = True,
        agc_target_rms: float = 0.065,
        agc_max_gain: float = 32.0,
        keepalive_interval_sec: float = 0.0,
    ) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.chunk_ms = max(40, int(chunk_ms))
        self.pre_roll_chunks = max(1, int(round(pre_roll_ms / float(self.chunk_ms))))
        self.hangover_chunks = max(1, int(round(hangover_ms / float(self.chunk_ms))))
        self.zero_tail_chunks = max(1, int(round(zero_tail_ms / float(self.chunk_ms))))
        self.keepalive_interval_sec = max(0.0, float(keepalive_interval_sec))
        self.keepalive_chunks_interval = (
            max(1, int(round((self.keepalive_interval_sec * 1000.0) / float(self.chunk_ms))))
            if self.keepalive_interval_sec > 0.0
            else 0
        )
        self.onset_confirm_chunks = max(1, int(onset_confirm_chunks))
        self.min_band_rms = max(0.0006, float(min_band_rms))
        self.max_onset_rms = max(self.min_band_rms, float(max_onset_rms))
        self.snr_multiplier = max(1.15, float(snr_multiplier))
        self.max_noise_floor = min(
            self.HARD_MAX_NOISE_FLOOR,
            max(0.0003, float(max_noise_floor)),
        )
        self.quiet_floor_ceiling = min(
            self.HARD_QUIET_FLOOR_CEILING,
            max(self.max_noise_floor, float(quiet_floor_ceiling)),
        )

        self.agc_enabled = bool(agc_enabled)
        self.agc: SoftAudioAGC | None = (
            SoftAudioAGC(target_rms=agc_target_rms, max_gain=agc_max_gain)
            if self.agc_enabled
            else None
        )

        self.state: str = "idle_silent"
        self.noise_floor: float = 0.0005
        self._noise_samples: deque[float] = deque(maxlen=30)
        self._pre_roll: deque[tuple[bytes, float]] = deque(maxlen=self.pre_roll_chunks)
        self._pending_onset: list[tuple[bytes, float]] = []
        self._hangover_count: int = 0
        self._zero_tail_count: int = 0
        self._idle_silent_chunks: int = 0

        # Latest acoustic activity telemetry (used by Live engines for relay & watchdog accuracy)
        self.last_features: SpeechChunkFeatures | None = None
        self.last_band_rms: float = 0.0
        self.last_chunk_has_speech_band_activity: bool = False
        self.consecutive_true_silent_chunks: int = 0

        # Telemetry / verification counters
        self.has_confirmed_speech: bool = False
        self.total_chunks_in: int = 0
        self.speech_chunks_out: int = 0
        self.zero_chunks_out: int = 0
        self.keepalive_chunks_out: int = 0
        self.suppressed_chunks: int = 0
        self.last_agc_gain: float = 1.0
        self.max_agc_gain: float = 1.0

    @property
    def ambient_floor(self) -> float:
        """Alias for the hard-clamped ambient noise floor."""
        return self.noise_floor

    @property
    def effective_max_onset_rms(self) -> float:
        """Hard safety ceiling aligned with HUD visual speech threshold (~0.0010-0.0016)."""
        return min(self.max_onset_rms, max(self.min_band_rms, self.HARD_MAX_ONSET_RMS))

    @property
    def onset_rms_threshold(self) -> float:
        raw = max(self.min_band_rms, self.noise_floor * self.snr_multiplier)
        return min(self.effective_max_onset_rms, raw)

    @property
    def sustain_rms_threshold(self) -> float:
        raw = max(self.min_band_rms * 0.65, self.noise_floor * 1.25)
        return min(self.effective_max_onset_rms * 0.72, raw)

    @property
    def is_speech_band_active(self) -> bool:
        """True when gate is active/hangover/pending-onset or latest chunk has speech-band activity."""
        return (
            self.state in ("active", "hangover")
            or bool(self._pending_onset)
            or self.last_chunk_has_speech_band_activity
        )

    def _update_noise_floor(self, band_rms: float) -> None:
        """Update ambient noise floor ONLY from genuinely quiet / room-silence frames.

        Continuous BGM or sustained speech (`band_rms > quiet_floor_ceiling`) is strictly
        ignored so `noise_floor` can NEVER drift upward and swallow far-field voice.
        """
        val = float(band_rms)
        if val <= 0.0:
            sample = 0.0003
        elif val <= self.quiet_floor_ceiling:
            sample = min(self.max_noise_floor, max(0.00025, val))
        else:
            # BGM or voice energy: NEVER allow upward ambient floor drift!
            return

        self._noise_samples.append(sample)
        if len(self._noise_samples) >= 3:
            p25 = float(np.percentile(list(self._noise_samples), 25))
            target = min(self.max_noise_floor, max(0.0003, p25))
        else:
            target = min(self.max_noise_floor, max(0.0003, min(self._noise_samples)))

        if target > self.noise_floor:
            # Very slow upward adaptation inside the quiet ceiling
            self.noise_floor = min(self.max_noise_floor, self.noise_floor * 0.90 + target * 0.10)
        else:
            # Responsive downward recovery when room becomes quieter
            self.noise_floor = min(
                self.max_noise_floor,
                max(0.0003, self.noise_floor * 0.70 + target * 0.30),
            )

    def _has_speech_band_activity(self, feat: SpeechChunkFeatures) -> bool:
        """True when a chunk carries speech-band energy matching visible HUD bar activity (non-hiss)."""
        return (
            feat.band_rms >= self.sustain_rms_threshold
            and feat.band_ratio >= 0.06
            and feat.band_vs_hf >= 0.48
            and feat.hf_ratio <= 0.45
            and feat.flatness <= 0.48
            and feat.zcr <= 0.40
            and feat.crest <= 11.0
        )

    def _is_onset_speech(self, feat: SpeechChunkFeatures) -> bool:
        if (
            feat.band_rms < self.onset_rms_threshold
            or feat.band_ratio < 0.08
            or feat.hf_ratio > 0.40
            or feat.zcr > 0.36
            or feat.crest > 10.0
            or feat.max_consec_sf < 2
        ):
            return False
        if feat.band_vs_hf >= 0.56 and feat.flatness <= 0.44:
            return True
        # HUD-aligned safeguard: strong visible speech-band energy over dense BGM (not white noise/clicks)
        return (
            feat.band_rms >= max(self.effective_max_onset_rms, 0.0016)
            and feat.band_vs_hf >= 0.62
            and feat.hf_ratio <= 0.32
            and feat.flatness <= 0.48
        )

    def _is_sustain_speech(self, feat: SpeechChunkFeatures) -> bool:
        return (
            feat.band_rms >= self.sustain_rms_threshold
            and feat.band_ratio >= 0.06
            and feat.band_vs_hf >= 0.48
            and feat.hf_ratio <= 0.45
            and feat.flatness <= 0.48
            and feat.zcr <= 0.40
            and feat.crest <= 11.0
            and (feat.max_consec_sf >= 2 or feat.active_sf >= 2)
        )

    def _apply_agc_chunk(self, pcm16_bytes: bytes, fallback_rms: float) -> tuple[bytes, float]:
        if self.agc is None:
            return pcm16_bytes, fallback_rms
        out_pcm, out_rms, gain = self.agc.process_pcm16(pcm16_bytes)
        self.last_agc_gain = gain
        if gain > self.max_agc_gain:
            self.max_agc_gain = gain
        return out_pcm, max(fallback_rms, out_rms)

    def process_chunk(self, pcm16_bytes: bytes) -> list[tuple[bytes, float, bool]]:
        """Process one ~100ms 16kHz PCM16 chunk.

        Returns a list of `(out_pcm_bytes, effective_rms, is_real_speech)` items to send
        to the cloud stream (empty list when gated silent or awaiting onset confirmation).
        """
        if not pcm16_bytes:
            return []
        self.total_chunks_in += 1

        # Handle tiny final flush chunks (<20ms) cleanly without false resets
        if len(pcm16_bytes) < 640:
            if self.state in ("active", "hangover"):
                self.speech_chunks_out += 1
                out_pcm, eff_rms = self._apply_agc_chunk(pcm16_bytes, self.sustain_rms_threshold)
                return [(out_pcm, eff_rms, True)]
            self.suppressed_chunks += 1
            return []

        sf_thresh = (
            self.sustain_rms_threshold
            if self.state in ("active", "hangover") or bool(self._pending_onset)
            else self.onset_rms_threshold
        )
        feat = analyze_speech_chunk(
            pcm16_bytes,
            sample_rate=self.sample_rate,
            sf_rms_thresh=sf_thresh,
        )
        self.last_features = feat
        self.last_band_rms = feat.band_rms
        self.last_chunk_has_speech_band_activity = self._has_speech_band_activity(feat)
        if self.last_chunk_has_speech_band_activity or feat.band_rms >= self.sustain_rms_threshold:
            self.consecutive_true_silent_chunks = 0
        else:
            self.consecutive_true_silent_chunks += 1

        # ---- State 1: ACTIVE ----
        if self.state == "active":
            self._idle_silent_chunks = 0
            self.speech_chunks_out += 1
            out_pcm, eff_rms = self._apply_agc_chunk(pcm16_bytes, feat.band_rms)
            if self._is_sustain_speech(feat):
                self._hangover_count = 0
                return [(out_pcm, eff_rms, True)]
            self.state = "hangover"
            self._hangover_count = 1
            return [(out_pcm, eff_rms, True)]

        # ---- State 2: HANGOVER (800ms real tail protection) ----
        if self.state == "hangover":
            self._idle_silent_chunks = 0
            self.speech_chunks_out += 1
            out_pcm, eff_rms = self._apply_agc_chunk(pcm16_bytes, feat.band_rms)
            if self._is_sustain_speech(feat):
                self.state = "active"
                self._hangover_count = 0
                return [(out_pcm, eff_rms, True)]
            self._hangover_count += 1
            if self._hangover_count >= self.hangover_chunks:
                self.state = "zero_tail"
                self._zero_tail_count = 0
                self._pre_roll.clear()
                self._pending_onset.clear()
            return [(out_pcm, eff_rms, True)]

        # ---- State 3 & 4: ZERO_TAIL or IDLE_SILENT ----
        is_onset_match = self._is_onset_speech(feat) or (
            len(self._pending_onset) >= 1
            and self._is_sustain_speech(feat)
            and feat.flatness <= 0.46
        )
        if is_onset_match:
            self._pending_onset.append((pcm16_bytes, feat.band_rms))
            if len(self._pending_onset) >= self.onset_confirm_chunks:
                # Prime AGC from confirmed onset chunks so flushed pre-roll starts at smooth speech gain
                if self.agc is not None:
                    onset_ref = max(r for _, r in self._pending_onset)
                    self.agc.prime_from_rms(onset_ref)
                out: list[tuple[bytes, float, bool]] = []
                for pre_bytes, pre_rms in self._pre_roll:
                    ag_pcm, ag_rms = self._apply_agc_chunk(pre_bytes, pre_rms)
                    out.append((ag_pcm, ag_rms, True))
                for on_bytes, on_rms in self._pending_onset:
                    ag_pcm, ag_rms = self._apply_agc_chunk(on_bytes, on_rms)
                    out.append((ag_pcm, ag_rms, True))
                self._pre_roll.clear()
                self._pending_onset.clear()
                self.state = "active"
                self._hangover_count = 0
                self._zero_tail_count = 0
                self.has_confirmed_speech = True
                self.speech_chunks_out += len(out)
                return out
            # Hold tentative onset chunk for 100ms until chunk #2 confirms genuine speech
            return []

        # Non-speech chunk while in ZERO_TAIL or IDLE_SILENT:
        if self._pending_onset:
            # Tentative onset was a brief noise/cough/click -> demote into pre_roll ring buffer
            for rej_bytes, rej_rms in self._pending_onset:
                self._pre_roll.append((rej_bytes, rej_rms))
            self._pending_onset.clear()

        self._update_noise_floor(feat.band_rms)
        self._pre_roll.append((pcm16_bytes, feat.band_rms))

        if self.state == "zero_tail":
            self._idle_silent_chunks = 0
            self._zero_tail_count += 1
            zero_bytes = b"\x00" * len(pcm16_bytes)
            self.zero_chunks_out += 1
            if self._zero_tail_count >= self.zero_tail_chunks:
                self.state = "idle_silent"
                self._zero_tail_count = 0
            return [(zero_bytes, 0.0, False)]

        # IDLE_SILENT: suppress packet transmission, emitting an optional periodic lightweight
        # silence keepalive frame during long silence periods to prevent cloud idle disconnects.
        self._idle_silent_chunks += 1
        if (
            self.keepalive_chunks_interval > 0
            and self._idle_silent_chunks >= self.keepalive_chunks_interval
        ):
            self._idle_silent_chunks = 0
            self.keepalive_chunks_out += 1
            self.zero_chunks_out += 1
            return [(b"\x00" * len(pcm16_bytes), 0.0, False)]
        self.suppressed_chunks += 1
        return []

    def flush_on_stop(self) -> list[tuple[bytes, float, bool]]:
        """Flush pending tail only if genuine speech was already confirmed earlier in the session."""
        if self.has_confirmed_speech and self._pending_onset:
            out: list[tuple[bytes, float, bool]] = []
            for pre_bytes, pre_rms in self._pre_roll:
                ag_pcm, ag_rms = self._apply_agc_chunk(pre_bytes, pre_rms)
                out.append((ag_pcm, ag_rms, True))
            for on_bytes, on_rms in self._pending_onset:
                ag_pcm, ag_rms = self._apply_agc_chunk(on_bytes, on_rms)
                out.append((ag_pcm, ag_rms, True))
            self._pre_roll.clear()
            self._pending_onset.clear()
            self.speech_chunks_out += len(out)
            return out
        self._pending_onset.clear()
        return []


def create_speech_vad_gate(
    cfg: dict[str, Any],
    *,
    default_silence_ms: int = 1200,
    min_zero_tail_ms: int = 1500,
    min_silence_ms: int = 600,
) -> SpeechBandVADGate | None:
    """Unified factory for hardened `SpeechBandVADGate` shared by Gemini Live and DashScope Live."""
    if not bool(cfg.get("client_vad_enabled", True)):
        return None
    silence_ms = max(
        min_silence_ms,
        min(5000, int(cfg.get("vad_silence_duration_ms", default_silence_ms))),
    )
    default_zero_tail = max(silence_ms + 300, min_zero_tail_ms)
    return SpeechBandVADGate(
        sample_rate=16000,
        chunk_ms=100,
        pre_roll_ms=max(100, int(cfg.get("client_vad_pre_roll_ms", 300))),
        hangover_ms=max(200, int(cfg.get("client_vad_hangover_ms", 800))),
        zero_tail_ms=max(600, int(cfg.get("client_vad_zero_tail_ms", default_zero_tail))),
        onset_confirm_chunks=max(1, int(cfg.get("client_vad_onset_chunks", 2))),
        min_band_rms=max(0.0006, float(cfg.get("client_vad_min_band_rms", 0.0012))),
        snr_multiplier=max(1.15, float(cfg.get("client_vad_snr_multiplier", 1.65))),
        max_onset_rms=max(0.0012, float(cfg.get("client_vad_max_onset_rms", 0.0025))),
        max_noise_floor=float(
            cfg.get("client_vad_max_noise_floor", SpeechBandVADGate.HARD_MAX_NOISE_FLOOR)
        ),
        quiet_floor_ceiling=float(
            cfg.get("client_vad_quiet_floor_ceiling", SpeechBandVADGate.HARD_QUIET_FLOOR_CEILING)
        ),
        agc_enabled=bool(cfg.get("agc_enabled", True)),
        agc_target_rms=float(cfg.get("agc_target_rms", 0.065)),
        agc_max_gain=float(cfg.get("agc_max_gain", 32.0)),
        keepalive_interval_sec=float(cfg.get("client_vad_keepalive_sec", 0.0)),
    )


def refresh_audio_devices() -> bool:
    """Re-initialize PortAudio so hot-plugged USB/wireless microphones & OS default changes take effect."""
    try:
        sd._terminate()
        sd._initialize()
        return True
    except Exception as exc:
        logger.debug("刷新 PortAudio 设备列表异常: %s", exc)
        return False


def get_default_input_device_info(device: Any = None) -> tuple[int | None, str]:
    """Return `(device_index, human_readable_name)` for the requested or current OS default input mic."""
    try:
        info = sd.query_devices(device, "input")
        name = str(info.get("name", "")).strip() or "未知麦克风"
        idx = info.get("index")
        if idx is None and device is None:
            default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else None
            idx = int(default_in) if default_in is not None and int(default_in) >= 0 else None
        return (int(idx) if idx is not None else None), name
    except Exception:
        return None, "未检测到麦克风"


def _list_fallback_input_devices(exclude_index: int | None = None) -> list[tuple[int, str]]:
    """Return candidate physical input devices ordered by preference (real mics first, stereo mix last)."""
    candidates: list[tuple[int, int, str]] = []
    try:
        devs = sd.query_devices()
        hostapis = sd.query_hostapis()
    except Exception:
        return []
    for idx, dev in enumerate(devs):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        if exclude_index is not None and idx == exclude_index:
            continue
        name = str(dev.get("name", "")).strip()
        low = name.lower()
        host_idx = int(dev.get("hostapi", 0))
        host_name = str(hostapis[host_idx].get("name", "")).lower() if 0 <= host_idx < len(hostapis) else ""

        # Rank: prefer real microphones on MME/DirectSound/WASAPI over Sound Mapper / Stereo Mix / WDM-KS
        score = 50
        if "stereo mix" in low or "立体声混音" in low:
            score += 40
        if "sound mapper" in low or "主声音捕获" in low:
            score += 20
        if "wdm-ks" in host_name:
            score += 15
        elif "mme" in host_name or "directsound" in host_name:
            score -= 10
        elif "wasapi" in host_name:
            score -= 5
        if "usb" in low or "麦克风" in low or "mic" in low:
            score -= 10
        candidates.append((score, idx, name))

    candidates.sort(key=lambda x: (x[0], x[1]))
    return [(idx, name) for _, idx, name in candidates]


class AudioRecorder:
    """Thread-safe push-to-toggle audio recorder with PortAudio hot-plug refresh & live 16kHz streaming."""

    def __init__(self, audio_cfg: dict[str, Any]) -> None:
        self._lock = threading.Lock()
        self._stream: sd.InputStream | None = None
        self._chunks: deque[np.ndarray] = deque()
        self._capture_rate: int = 16000
        self._recording: bool = False
        self._max_frames: int = 16000 * 300
        self._captured_frames: int = 0
        self._buffered_frames: int = 0
        self._max_duration_reached: bool = False
        self._max_duration_notice: str | None = None
        self._on_max_duration: Callable[[float], None] | None = None
        self._max_duration_cb_fired: bool = False
        self._recent_ring: np.ndarray = np.zeros(1024, dtype=np.float32)
        self._recent_filled: int = 0
        self._cfg: dict[str, Any] = {}

        # Hot-plug device telemetry & mute/zero-signal watchdog
        self._active_device_index: int | None = None
        self._active_device_name: str = "未知麦克风"
        self._fallback_notice: str | None = None
        self._zero_signal_samples: int = 0

        # Real-time streaming callback state (emits ~100ms 16kHz PCM16 chunks)
        self._on_pcm_chunk: Callable[[bytes, float], None] | None = None
        self._stream_chunk_samples: int = 1600  # 100ms @ 16kHz
        self._stream_buf: list[np.ndarray] = []
        self._stream_buf_samples: int = 0

        self.update_config(audio_cfg)
        idx, name = get_default_input_device_info(self._cfg.get("device", None))
        self._active_device_index = idx
        self._active_device_name = name

    def update_config(self, audio_cfg: dict[str, Any]) -> None:
        with self._lock:
            self._cfg = dict(audio_cfg)
            chunk_ms = max(40, min(250, int(audio_cfg.get("stream_chunk_ms", 100))))
            target_rate = int(audio_cfg.get("sample_rate", 16000))
            self._stream_chunk_samples = max(320, int(round(target_rate * chunk_ms / 1000.0)))

    @property
    def target_sample_rate(self) -> int:
        return int(self._cfg.get("sample_rate", 16000))

    @property
    def capture_sample_rate(self) -> int:
        with self._lock:
            return self._capture_rate

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def active_device_name(self) -> str:
        with self._lock:
            return self._active_device_name

    @property
    def fallback_notice(self) -> str | None:
        with self._lock:
            return self._fallback_notice

    @property
    def max_duration_reached(self) -> bool:
        with self._lock:
            return self._max_duration_reached

    @property
    def max_duration_notice(self) -> str | None:
        with self._lock:
            return self._max_duration_notice

    @property
    def captured_duration_sec(self) -> float:
        with self._lock:
            if self._capture_rate <= 0:
                return 0.0
            return self._captured_frames / float(self._capture_rate)

    def get_zero_signal_duration_sec(self) -> float:
        """Return continuous duration (seconds) of absolute-zero mic input (hardware mute detection)."""
        with self._lock:
            if not self._recording or self._capture_rate <= 0:
                return 0.0
            return self._zero_signal_samples / float(self._capture_rate)

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            logger.debug("Audio input status: %s", status)

        emit_audio: np.ndarray | None = None
        emit_cb: Callable[[bytes, float], None] | None = None
        max_dur_cb: Callable[[float], None] | None = None
        max_dur_sec: float = 0.0
        capture_rate = 16000
        target_rate = 16000

        with self._lock:
            if not self._recording:
                return
            chunk = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
            self._chunks.append(chunk)
            self._buffered_frames += chunk.size
            self._captured_frames += chunk.size

            # Rolling window protection at max_duration_sec: never silently return / zombie-freeze
            # the HUD waveform or live cloud PCM stream; bound RAM to `_max_frames` and notify once.
            if self._captured_frames >= self._max_frames:
                while self._buffered_frames > self._max_frames and len(self._chunks) > 1:
                    dropped = self._chunks.popleft()
                    self._buffered_frames -= dropped.size
                if not self._max_duration_reached:
                    self._max_duration_reached = True
                    hit_dur = self._captured_frames / float(max(1, self._capture_rate))
                    self._max_duration_notice = (
                        f"录音已达 {int(round(hit_dur))} 秒保护窗口，已启用滚动缓冲继续识别"
                    )
                    logger.warning(
                        "录音已达到 max_duration_sec 上限 (%.1fs)，启用滚动缓冲保护并继续流式推流",
                        hit_dur,
                    )
                if not self._max_duration_cb_fired and self._on_max_duration is not None:
                    self._max_duration_cb_fired = True
                    max_dur_cb = self._on_max_duration
                    max_dur_sec = self._captured_frames / float(max(1, self._capture_rate))

            # Track continuous absolute-zero signal for 3-second hardware-mute warning
            if chunk.size > 0:
                chunk_peak = float(np.max(np.abs(chunk)))
                if chunk_peak < 1e-6:
                    self._zero_signal_samples += chunk.size
                else:
                    self._zero_signal_samples = 0

            # Rolling 1024-sample window for 30fps HUD FFT
            ring_len = self._recent_ring.size
            n = chunk.size
            if n >= ring_len:
                self._recent_ring[:] = chunk[-ring_len:]
                self._recent_filled = ring_len
            else:
                self._recent_ring = np.roll(self._recent_ring, -n)
                self._recent_ring[-n:] = chunk
                self._recent_filled = min(ring_len, self._recent_filled + n)

            # Accumulate real-time streaming PCM chunk (~100ms)
            if self._on_pcm_chunk is not None:
                capture_rate = self._capture_rate
                target_rate = int(self._cfg.get("sample_rate", 16000))
                need_capture = max(
                    256,
                    int(round(self._stream_chunk_samples * (capture_rate / float(target_rate)))),
                )
                self._stream_buf.append(chunk)
                self._stream_buf_samples += chunk.size
                if self._stream_buf_samples >= need_capture:
                    emit_audio = np.concatenate(self._stream_buf).astype(np.float32, copy=False)
                    self._stream_buf = []
                    self._stream_buf_samples = 0
                    emit_cb = self._on_pcm_chunk

        # Fire optional max-duration notification once outside the audio lock
        if max_dur_cb is not None:
            try:
                max_dur_cb(max_dur_sec)
            except Exception as exc:
                logger.debug("录音时长上限回调异常: %s", exc)

        # Perform resampling + PCM16 encode + non-blocking enqueue outside the audio lock
        if emit_audio is not None and emit_cb is not None:
            try:
                if capture_rate != target_rate:
                    emit_audio = _resample_linear(emit_audio, capture_rate, target_rate)
                rms = float(np.sqrt(np.mean(np.square(emit_audio)))) if emit_audio.size else 0.0
                pcm_bytes = float32_to_pcm16_bytes(emit_audio)
                if pcm_bytes:
                    emit_cb(pcm_bytes, rms)
            except Exception as exc:
                logger.debug("实时音频块回调异常: %s", exc)

    def get_visual_levels(self, num_bars: int = 20) -> tuple[list[float], float]:
        """Return live (spectrum_bars, rms) for HUD visualization (~0.05ms)."""
        with self._lock:
            if not self._recording or self._recent_filled == 0:
                return [0.0] * max(4, int(num_bars)), 0.0
            window = self._recent_ring[-self._recent_filled :].copy()
            rate = self._capture_rate
        return compute_spectrum_bars(window, sample_rate=rate, num_bars=num_bars)

    def _try_open_stream(
        self,
        device: Any,
        target_rate: int,
    ) -> tuple[sd.InputStream, int, int | None, str]:
        dev_idx, dev_name = get_default_input_device_info(device)
        try:
            stream = sd.InputStream(
                samplerate=target_rate,
                channels=1,
                dtype="float32",
                blocksize=max(256, int(target_rate * 0.05)),
                device=device,
                callback=self._audio_callback,
            )
            stream.start()
            return stream, target_rate, dev_idx, dev_name
        except (sd.PortAudioError, ValueError):
            dev_info = sd.query_devices(device, "input")
            capture_rate = int(round(dev_info["default_samplerate"]))
            logger.info(
                "设备 [%s] 不支持 %dHz，回退到默认采样率 %dHz 并自动重采样",
                dev_name,
                target_rate,
                capture_rate,
            )
            stream = sd.InputStream(
                samplerate=capture_rate,
                channels=1,
                dtype="float32",
                blocksize=max(256, int(capture_rate * 0.05)),
                device=device,
                callback=self._audio_callback,
            )
            stream.start()
            return stream, capture_rate, dev_idx, dev_name

    def start(
        self,
        on_pcm_chunk: Callable[[bytes, float], None] | None = None,
        on_max_duration: Callable[[float], None] | None = None,
    ) -> None:
        with self._lock:
            if self._recording:
                return
            device = self._cfg.get("device", None)
            target_rate = int(self._cfg.get("sample_rate", 16000))
            max_dur = float(self._cfg.get("max_duration_sec", 300.0))

            self._chunks = deque()
            self._captured_frames = 0
            self._buffered_frames = 0
            self._max_duration_reached = False
            self._max_duration_notice = None
            self._on_max_duration = on_max_duration
            self._max_duration_cb_fired = False
            self._recent_ring = np.zeros(1024, dtype=np.float32)
            self._recent_filled = 0
            self._zero_signal_samples = 0
            self._fallback_notice = None
            self._on_pcm_chunk = on_pcm_chunk
            self._stream_buf = []
            self._stream_buf_samples = 0

            # Refresh PortAudio device cache so hot-plugged wireless/USB mics are immediately visible!
            refresh_audio_devices()

            stream: sd.InputStream | None = None
            capture_rate = target_rate
            opened_idx: int | None = None
            opened_name: str = "未知麦克风"
            primary_err: Exception | None = None

            try:
                stream, capture_rate, opened_idx, opened_name = self._try_open_stream(
                    device=device,
                    target_rate=target_rate,
                )
            except Exception as exc:
                primary_err = exc
                logger.warning(
                    "打开默认/指定麦克风失败 (device=%s, %s: %s)，尝试自动回退到可用输入设备...",
                    device,
                    type(exc).__name__,
                    str(exc)[:120],
                )
                primary_idx, _ = get_default_input_device_info(device)
                for cand_idx, cand_name in _list_fallback_input_devices(exclude_index=primary_idx):
                    try:
                        stream, capture_rate, opened_idx, opened_name = self._try_open_stream(
                            device=cand_idx,
                            target_rate=target_rate,
                        )
                        self._fallback_notice = f"默认麦不可用，已切换至 {opened_name}"
                        logger.warning("已自动回退到可用麦克风: [%d] %s", cand_idx, opened_name)
                        break
                    except Exception as fb_exc:
                        logger.debug("候选麦克风 [%d] %s 打开失败: %s", cand_idx, cand_name, fb_exc)

            if stream is None:
                raise RuntimeError(
                    f"无法打开任何可用麦克风设备: {primary_err}"
                ) from primary_err

            prev_name = self._active_device_name
            self._active_device_index = opened_idx
            self._active_device_name = opened_name
            self._capture_rate = capture_rate
            self._max_frames = max(capture_rate, int(capture_rate * max_dur))
            self._stream = stream
            self._recording = True
            if prev_name and prev_name != opened_name:
                logger.info("检测到麦克风切换: %s -> [%s] %s", prev_name, opened_idx, opened_name)
            logger.info(
                "开始录音 (rate=%dHz, device=[%s] %s)",
                capture_rate,
                opened_idx if opened_idx is not None else "default",
                opened_name,
            )

    def stop(self, flush_stream: bool = True) -> tuple[np.ndarray, float]:
        """Stop recording, optionally flush tail PCM chunk to callback, and return (audio, duration_sec)."""
        with self._lock:
            if not self._recording:
                return np.empty(0, dtype=np.float32), 0.0
            self._recording = False
            stream = self._stream
            self._stream = None
            chunks = list(self._chunks)
            self._chunks = deque()
            self._buffered_frames = 0
            self._on_max_duration = None
            self._recent_filled = 0
            capture_rate = self._capture_rate
            target_rate = int(self._cfg.get("sample_rate", 16000))
            tail_chunks = self._stream_buf
            self._stream_buf = []
            self._stream_buf_samples = 0
            emit_cb = self._on_pcm_chunk
            self._on_pcm_chunk = None

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception as exc:
                logger.warning("关闭音频流时出现异常: %s", exc)

        # Flush any buffered tail audio (<100ms) so final syllables are never clipped
        if flush_stream and emit_cb is not None and tail_chunks:
            try:
                tail_audio = np.concatenate(tail_chunks).astype(np.float32, copy=False)
                if capture_rate != target_rate:
                    tail_audio = _resample_linear(tail_audio, capture_rate, target_rate)
                rms = float(np.sqrt(np.mean(np.square(tail_audio)))) if tail_audio.size else 0.0
                pcm_bytes = float32_to_pcm16_bytes(tail_audio)
                if pcm_bytes:
                    emit_cb(pcm_bytes, rms)
            except Exception as exc:
                logger.debug("冲洗尾段 PCM 异常: %s", exc)

        if not chunks:
            return np.empty(0, dtype=np.float32), 0.0

        audio = np.concatenate(chunks).astype(np.float32, copy=False)
        duration_sec = audio.size / float(capture_rate)
        if capture_rate != target_rate:
            audio = _resample_linear(audio, capture_rate, target_rate)
        return audio, duration_sec

    def abort(self) -> None:
        self.stop(flush_stream=False)
