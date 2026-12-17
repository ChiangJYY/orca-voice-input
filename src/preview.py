"""Incremental live-streaming draft transcription using local CPU SenseVoice."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

import numpy as np

from .asr import SenseVoiceASR
from .text_utils import join_preview_segments

logger = logging.getLogger(__name__)


def _analyze_tail_vad(
    audio: np.ndarray,
    sample_rate: int,
    speech_rms_threshold: float,
    frame_sec: float = 0.05,
) -> tuple[bool, float]:
    """Return (has_speech, trailing_silence_sec) using 50ms RMS frames."""
    if audio.size == 0:
        return False, 0.0
    frame_len = max(160, int(sample_rate * frame_sec))
    n_frames = audio.size // frame_len
    if n_frames == 0:
        rms = float(np.sqrt(np.mean(np.square(audio))))
        return rms >= speech_rms_threshold, 0.0 if rms >= speech_rms_threshold else audio.size / float(sample_rate)

    trimmed = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(trimmed), axis=1))
    voiced = frame_rms >= speech_rms_threshold
    if not bool(np.any(voiced)):
        return False, n_frames * frame_sec

    last_voiced_idx = int(np.nonzero(voiced)[0][-1])
    trailing_silent_frames = (n_frames - 1) - last_voiced_idx
    return True, trailing_silent_frames * frame_sec


class LivePreviewWorker:
    """Background worker that streams live draft subtitles during recording.

    Uses local CPU SenseVoice (~100ms, 0 VRAM) on incremental audio tails:
    - Triggers on short speech pauses (~0.55s) or periodically (~1.5s) while talking.
    - Commits finished clauses on pauses (or max tail cap) so long dictations stay O(1).
    """

    def __init__(
        self,
        get_asr: Callable[[], SenseVoiceASR],
        get_snapshot: Callable[[int], tuple[np.ndarray, int, float]],
        get_capture_rate: Callable[[], int],
        target_sample_rate: int,
        on_preview: Callable[[str], None],
        preview_cfg: dict[str, Any] | None = None,
    ) -> None:
        cfg = preview_cfg or {}
        self._get_asr = get_asr
        self._get_snapshot = get_snapshot
        self._get_capture_rate = get_capture_rate
        self._target_sr = int(target_sample_rate)
        self._on_preview = on_preview

        self._poll_sec = max(0.05, float(cfg.get("poll_interval_sec", 0.12)))
        self._pause_sec = max(0.3, float(cfg.get("pause_trigger_sec", 0.55)))
        self._refresh_sec = max(0.5, float(cfg.get("refresh_interval_sec", 1.5)))
        self._min_tail_sec = max(0.25, float(cfg.get("min_audio_sec", 0.35)))
        self._commit_min_sec = max(1.0, float(cfg.get("commit_min_sec", 2.0)))
        self._max_tail_sec = max(4.0, float(cfg.get("max_segment_sec", 10.0)))
        self._speech_rms = max(0.002, float(cfg.get("speech_rms_threshold", 0.008)))

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="voice-live-preview",
            daemon=True,
        )
        self._thread.start()

    def stop(self, join_timeout: float = 0.0) -> None:
        self._stop_event.set()
        t = self._thread
        self._thread = None
        if t is not None and join_timeout > 0.0 and t.is_alive():
            t.join(timeout=join_timeout)

    def _run_loop(self) -> None:
        committed_text = ""
        segment_start_frame = 0
        last_decoded_frame = 0
        last_decode_ts = time.monotonic()
        last_emitted_text = ""
        pause_decoded_for_current_silence = False

        try:
            asr = self._get_asr()
        except Exception as exc:
            logger.warning("实时预览初始化 SenseVoice 失败，跳过本次实时字幕: %s", exc)
            return

        while not self._stop_event.wait(self._poll_sec):
            try:
                tail_audio, total_frames, _total_dur = self._get_snapshot(segment_start_frame)
            except Exception as exc:
                logger.debug("获取实时预览音频快照失败: %s", exc)
                continue

            if tail_audio.size == 0 or total_frames <= segment_start_frame:
                continue

            tail_dur = tail_audio.size / float(self._target_sr)
            if tail_dur < self._min_tail_sec:
                continue

            capture_rate = max(8000, int(self._get_capture_rate()))
            min_new_frames = int(capture_rate * 0.25)
            new_frames = total_frames - last_decoded_frame
            if new_frames < min_new_frames:
                continue

            # Inspect newly arrived portion for fresh speech, and full tail for pause boundary
            new_target_samples = max(
                1,
                int(round(new_frames * (self._target_sr / float(capture_rate)))),
            )
            new_slice = tail_audio[-min(tail_audio.size, new_target_samples) :]
            new_has_speech, _ = _analyze_tail_vad(
                new_slice, self._target_sr, self._speech_rms
            )
            tail_has_speech, trailing_silence_sec = _analyze_tail_vad(
                tail_audio, self._target_sr, self._speech_rms
            )

            if new_has_speech:
                pause_decoded_for_current_silence = False

            if not tail_has_speech:
                continue

            now = time.monotonic()
            is_pause_trigger = (
                trailing_silence_sec >= self._pause_sec
                and not pause_decoded_for_current_silence
            )
            is_periodic_trigger = (
                (now - last_decode_ts) >= self._refresh_sec
                and (new_has_speech or trailing_silence_sec < self._pause_sec)
            )

            if not (is_pause_trigger or is_periodic_trigger):
                continue

            if self._stop_event.is_set():
                break

            try:
                tail_text, _ms = asr.transcribe(
                    tail_audio,
                    sample_rate=self._target_sr,
                    quiet=True,
                )
            except Exception as exc:
                logger.debug("实时预览 SenseVoice 识别异常: %s", exc)
                last_decode_ts = time.monotonic()
                continue

            if self._stop_event.is_set():
                break

            last_decoded_frame = total_frames
            last_decode_ts = time.monotonic()

            if is_pause_trigger:
                pause_decoded_for_current_silence = True

            full_preview = join_preview_segments(committed_text, tail_text)
            if full_preview and full_preview != last_emitted_text:
                last_emitted_text = full_preview
                try:
                    self._on_preview(full_preview)
                except Exception as exc:
                    logger.debug("推送实时预览文本异常: %s", exc)

            # Commit completed clause to keep future SenseVoice decodes fast
            should_commit_on_pause = (
                is_pause_trigger
                and tail_dur >= self._commit_min_sec
                and bool(tail_text)
            )
            should_commit_on_cap = tail_dur >= self._max_tail_sec and bool(tail_text)

            if should_commit_on_pause or should_commit_on_cap:
                committed_text = full_preview
                overlap_frames = int(capture_rate * (0.12 if should_commit_on_pause else 0.22))
                segment_start_frame = max(segment_start_frame, total_frames - overlap_frames)
                pause_decoded_for_current_silence = False
