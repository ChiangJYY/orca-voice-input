"""End-to-end self-test & 20s real-time stress benchmark for Orca Voice Input.

Verifies:
1. Complete removal of local SenseVoice / sherpa_onnx from runtime pipeline.
2. Config, custom_vocabulary, proxy auto-detection, and text post-processing.
3. Dual-monitor Per-Monitor V2 DPI caret/input-box positioning (including simulated
   right-monitor x=3200, y=1200 input box, top-edge flip, work-area clamping, and live UIA).
4. Non-focus floating HUD (recording, cloud subtitles, finalizing, done, error toast).
5. Real 18~22s Chinese TTS 1x live streaming stress test on `gemini-3.5-transcribe-live`
   (with standby pre-warmed connection!):
   - Verifies real-time cloud subtitles arrive while speaking.
   - Verifies stop-to-final latency < 1.8s (hard requirement).
   - Verifies `Gemini`, `润色`, `Orca` 100% accurate, no filler words, clean punctuation.
6. Fast-fail network timeout test (< 3.0s, zero SenseVoice local fallback).
7. Hotkey (Right Alt + Esc), Tray icons, and Win32 SendInput struct layout.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import tempfile
import time
import wave
from ctypes import wintypes
from pathlib import Path

import numpy as np


def synthesize_chinese_wav(text: str, wav_path: Path, rate: int = 4) -> None:
    """Synthesize a 16kHz mono 16-bit PCM WAV using built-in Windows SAPI Chinese TTS."""
    escaped = text.replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$zh = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'zh*' } | Select-Object -First 1; "
        "if ($zh) { $s.SelectVoice($zh.VoiceInfo.Name) }; "
        f"$s.Rate = {int(rate)}; "
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); "
        f"$s.SetOutputToWaveFile('{str(wav_path)}', $fmt); "
        f"$s.Speak('{escaped}'); "
        "$s.SetOutputToNull(); "
        "$s.Dispose()"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=True,
    )
    if not wav_path.is_file() or wav_path.stat().st_size < 1000:
        raise RuntimeError(f"TTS 音频生成失败: {res.stderr}")


def load_wav_pcm16_and_float32(wav_path: Path) -> tuple[bytes, np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2 or nch != 1:
        raise ValueError(f"Expected 16-bit mono WAV, got ch={nch}, sw={sw}")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return raw, audio, sr


def main() -> int:
    print("=== [1/9] 校验无 SenseVoice 依赖、配置与精简热词表 ===")
    from src.caret_locator import (
        AnchorResult,
        CaretLocator,
        compute_hud_window_pos,
        enable_dpi_awareness,
    )

    enable_dpi_awareness()

    import google.genai as genai
    import PIL
    import pynput
    import pystray
    import sounddevice
    import tkinter as tk
    import websockets

    from src.app import VoiceInputApp
    from src.audio import SpeechBandVADGate, compute_spectrum_bars
    from src.config import DEFAULT_CONFIG_PATH, load_config
    from src.gemini_live import GeminiLiveEngine
    from src.hotkey import HotkeyListener, format_hotkey_label, parse_hotkey_vks
    from src.hud import FloatingHUD
    from src.paster import INPUT
    from src.text_utils import (
        apply_phonetic_aliases,
        clean_live_subtitle,
        join_preview_segments,
        merge_committed_transcript,
        normalize_cjk_commas,
        postprocess_text,
        remove_cjk_spaces,
        strip_vocab_hallucinations,
    )
    from src.tray import AppState, TrayController, create_state_icon

    # Strictly verify sherpa_onnx & src.asr are NOT imported by runtime
    assert "sherpa_onnx" not in sys.modules, "运行时不应加载 sherpa_onnx！"
    assert "src.asr" not in sys.modules, "运行时不应导入 src.asr (SenseVoice)！"
    assert "src.preview" not in sys.modules, "运行时不应导入本地 SenseVoice 预览模块！"

    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert cfg["mode"] == "gemini_live", f"默认模式应为 gemini_live，实际: {cfg['mode']}"
    assert cfg["gemini"]["live_model"] == "gemini-3.5-transcribe-live"
    assert cfg["gemini"]["transcription_mode"].upper() == "SMART"
    assert "custom_vocabulary" not in cfg["gemini"], "config.json 不应再向云端传递 custom_vocabulary！"
    aliases = cfg["gemini"].get("phonetic_aliases", {})
    assert aliases.get("欧卡") == "Orca" and aliases.get("杰米尼") == "Gemini"
    assert cfg["gemini"].get("client_vad_enabled") is True
    assert float(cfg["gemini"].get("standby_max_age_sec", 999.0)) <= 240.0, (
        f"Standby TTL 必须 <= 240s，实际: {cfg['gemini'].get('standby_max_age_sec')}"
    )
    assert float(cfg["gemini"].get("client_vad_max_onset_rms", 999.0)) <= 0.0025, (
        f"VAD 安全上限必须 <= 0.0025，实际: {cfg['gemini'].get('client_vad_max_onset_rms')}"
    )
    assert cfg["gemini"].get("agc_enabled") is True

    # Verify serialized cloud LiveConnectConfig NEVER carries custom_vocabulary (even if legacy key injected)
    dummy_cfg_engine = object.__new__(GeminiLiveEngine)
    live_wire_cfg = dummy_cfg_engine._build_live_connect_config(
        {**cfg["gemini"], "custom_vocabulary": ["Orca", "Gemini", "Python", "GitHub"]}
    )
    tr_dump = live_wire_cfg.input_audio_transcription.model_dump(exclude_none=True)
    assert "custom_vocabulary" not in tr_dump, f"云端请求仍包含 custom_vocabulary: {tr_dump}"
    vocab = []

    print(
        f"OK: google-genai={genai.__version__}, websockets={websockets.__version__}, "
        f"sounddevice={sounddevice.__version__}, pillow={PIL.__version__}, tk={tk.TkVersion}, "
        f"zero_local_sensevoice=True, cloud_custom_vocabulary=DISABLED, "
        f"local_phonetic_aliases={len(aliases)}, client_vad=ON"
    )

    print("\n=== [2/9] 校验文本后处理（中文单字空格/词表幻觉拦截/RMS门限/中英逗号/多轮拼接） ===")
    assert postprocess_text("测试一下，。") == "测试一下。"
    assert postprocess_text("列表、。") == "列表。"
    assert postprocess_text("末尾重复。。") == "末尾重复。"
    assert postprocess_text("省略号……保持不变") == "省略号……保持不变"
    assert postprocess_text("“被包住的句子，。”") == "被包住的句子。"
    assert postprocess_text("嗯，那个，测试一下。") == "测试一下。"
    assert postprocess_text("第一句。\n\n第二句。") == "第一句。第二句。"
    assert postprocess_text("1. 第一项\n\n2. 第二项") == "1. 第一项\n2. 第二项"
    assert postprocess_text("哎, 还真的能识别出来") == "哎，还真的能识别出来"
    assert postprocess_text("价格是 1,000 元，请确认") == "价格是 1,000 元，请确认"
    assert postprocess_text("Hello, world") == "Hello, world"
    assert normalize_cjk_commas("你好, 世界, 1,000") == "你好，世界，1,000"

    # Chinese single-character spacing cleanup (must keep CJK-ASCII spaces like `在 Orca 里面` intact)
    assert remove_cjk_spaces("你 查 一 下 这 个 对 话。") == "你查一下这个对话。"
    assert postprocess_text("你 查 一 下 这 个 对 话。") == "你查一下这个对话。"
    assert postprocess_text("我 在 Orca 里 面 测 试 Gemini 的 效 果。") == "我在 Orca 里面测试 Gemini 的效果。"
    assert postprocess_text("在 Orca 里面") == "在 Orca 里面"

    # Vocab-echo hallucination stripping (Defense 3)
    assert postprocess_text("AI 整理、Python、百炼、Gemini、Orca。") == ""
    assert strip_vocab_hallucinations("Orca、Gemini、Python、GitHub。") == ""
    assert (
        postprocess_text(
            "你 查 一 下 这 个 对 话。看一下我提了哪些东西没做的。"
            "AI 整理、Python、百炼、GitHub、DashScope、Gemini、OpenAI、Orca、Qwen、DeepSeek、润色、阿里云。"
        )
        == "你查一下这个对话。看一下我提了哪些东西没做的。"
    )
    assert (
        postprocess_text(
            "还没有实现的。 Orca, Gemini, Python，GitHub，OpenAI，DeepSeek，阿里云，百炼，润色，AI 整理，DashScope, Qwen."
        )
        == "还没有实现的。"
    )
    assert (
        postprocess_text(
            "但是你中断了，没有实现的。'Orca', 'Gemini', 'Python', 'GitHub', 'OpenAI', 'DeepSeek', '阿里云', '百炼', '润色', 'AI 整理', 'DashScope', 'Qwen' 或者说有别的任务挤掉了。"
        )
        == "但是你中断了，没有实现的。或者说有别的任务挤掉了。"
    )
    assert postprocess_text("前面正常的话。Orca、Gemini、Python、GitHub。") == "前面正常的话。"
    assert clean_live_subtitle("你 查 一 下。AI 整理、Python、百炼、Gemini、Orca。") == "你查一下。"
    # Legitimate prose mentioning vocabulary terms must NOT be falsely stripped
    assert (
        postprocess_text("我们在 Orca 里面测试 Gemini 和 Python 的效果。")
        == "我们在 Orca 里面测试 Gemini 和 Python 的效果。"
    )
    assert (
        postprocess_text("Gemini 云端实时字幕测试：Orca、Python、润色效果验证。")
        == "Gemini 云端实时字幕测试：Orca、Python、润色效果验证。"
    )

    # Deterministic local phonetic alias corrections (zero cloud bias, safe against false positives)
    assert apply_phonetic_aliases("我在欧卡里面测试杰米尼和派森的效果。") == "我在Orca里面测试Gemini和Python的效果。"
    assert apply_phonetic_aliases("用派森调用openai和deepseek接口。") == "用Python调用OpenAI和DeepSeek接口。"
    assert apply_phonetic_aliases("我们讨论一下反重力引擎。") == "我们讨论一下反重力引擎。"

    # Deterministic client-side SpeechBandVADGate unit test (blocks noise/breath/keyclicks/cough)
    gate_rng = np.random.default_rng(2026)
    gate_sr = 16000
    for noise_name, noise_arr in (
        ("pure_silence", np.zeros(gate_sr * 2, dtype=np.float32)),
        ("white_noise", gate_rng.normal(0.0, 0.006, gate_sr * 2).astype(np.float32)),
        ("keyboard_clicks", (lambda arr: (
            [arr.__setitem__(slice(int(t * gate_sr), int(t * gate_sr) + 320),
             gate_rng.normal(0.0, 0.12, 320).astype(np.float32) * np.exp(-np.arange(320, dtype=np.float32) / 80.0))
             for t in np.arange(0.15, 1.85, 0.18)],
            arr,
        )[1])(gate_rng.normal(0.0, 0.0015, gate_sr * 2).astype(np.float32))),
    ):
        g = SpeechBandVADGate(sample_rate=gate_sr)
        pcm = (np.clip(noise_arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        emitted_all = []
        for off in range(0, len(pcm), 3200):
            emitted_all.extend(g.process_chunk(pcm[off : off + 3200]))
        emitted_all.extend(g.flush_on_stop())
        assert not g.has_confirmed_speech and len(emitted_all) == 0, (
            f"SpeechBandVADGate 误放行非人声 [{noise_name}]: emitted={len(emitted_all)}"
        )

    # Verify VAD safety ceiling (<= 0.0025) & SoftAudioAGC boosting on 35dB attenuated speech (RMS 0.0020)
    quiet_gate = SpeechBandVADGate(sample_rate=gate_sr)
    for _ in range(20):
        quiet_gate._update_noise_floor(0.0025)
    assert quiet_gate.onset_rms_threshold <= 0.0025, (
        f"VAD 有效门限突破 0.0025 安全上限: {quiet_gate.onset_rms_threshold:.5f}"
    )
    with tempfile.TemporaryDirectory() as tmp_q:
        q_wav = Path(tmp_q) / "quiet_unit.wav"
        synthesize_chinese_wav("桌面领夹麦轻声测试，看看自动增益和频谱跳动是否正常。", q_wav, rate=2)
        _, q_f32, q_sr = load_wav_pcm16_and_float32(q_wav)
    q_orig_rms = float(np.sqrt(np.mean(np.square(q_f32))))
    for target_rms in (0.0020, 0.0035):
        q_scaled = (q_f32 * (target_rms / max(1e-6, q_orig_rms))).astype(np.float32)
        q_pcm = (np.clip(q_scaled, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        g_q = SpeechBandVADGate(sample_rate=q_sr, agc_enabled=True)
        out_chunks = []
        for off in range(0, len(q_pcm), 3200):
            out_chunks.extend(g_q.process_chunk(q_pcm[off : off + 3200]))
        out_chunks.extend(g_q.flush_on_stop())
        assert g_q.has_confirmed_speech and len(out_chunks) >= 5, (
            f"超轻声 (RMS={target_rms}) 被客户端 VAD 误杀: confirmed={g_q.has_confirmed_speech}, out={len(out_chunks)}"
        )
        assert g_q.max_agc_gain >= 5.0, f"超轻声 (RMS={target_rms}) AGC 未生效: max_gain={g_q.max_agc_gain:.2f}"
        best_q_idx = max(
            range(0, max(1, q_scaled.size - 1024), 512),
            key=lambda off: float(np.mean(np.square(q_scaled[off : off + 1024]))),
        )
        q_bars, _ = compute_spectrum_bars(q_scaled[best_q_idx : best_q_idx + 1024], sample_rate=q_sr, num_bars=20)
        assert max(q_bars) > 0.25, f"超轻声 (RMS={target_rms}) HUD 频谱跳动过弱: max_bar={max(q_bars):.3f}"

    assert join_preview_segments("第一句", "第二句") == "第一句第二句"
    assert join_preview_segments("第一句", "第一句继续说") == "第一句继续说"
    # Multi-turn merge: cumulative SMART replacement (no duplication) + disjoint turns (no loss)
    assert (
        merge_committed_transcript("第一段话。", "第一段话。第二段话。", is_smart_mode=True)
        == "第一段话。第二段话。"
    )
    assert (
        merge_committed_transcript("第一段话。", "第二段话。", is_smart_mode=True)
        == "第一段话。第二段话。"
    )
    assert (
        merge_committed_transcript("第一段话。第二段话。", "第一段话。", is_smart_mode=True)
        == "第一段话。第二段话。"
    )
    # Deterministic unit check: outer while-loop MUST keep receiving across multiple `turn_complete=True` breaks
    import asyncio as _asyncio
    from types import SimpleNamespace as _NS
    from src.gemini_live import _ActiveSessionState

    class _FakeMultiTurnSession:
        def __init__(self) -> None:
            self._turns = [
                [
                    _NS(server_content=_NS(interim_input_transcription=_NS(text="第一段"), input_transcription=None, turn_complete=False, generation_complete=False)),
                    _NS(server_content=_NS(interim_input_transcription=None, input_transcription=_NS(text="第一段完。"), turn_complete=True, generation_complete=True)),
                ],
                [
                    _NS(server_content=_NS(interim_input_transcription=_NS(text="第二段"), input_transcription=None, turn_complete=False, generation_complete=False)),
                    _NS(server_content=_NS(interim_input_transcription=None, input_transcription=_NS(text="第二段完。"), turn_complete=True, generation_complete=True)),
                ],
                [
                    _NS(server_content=_NS(interim_input_transcription=None, input_transcription=_NS(text="第三段完。"), turn_complete=True, generation_complete=True)),
                ],
            ]
            self.receive_calls = 0

        async def receive(self):
            idx = self.receive_calls
            self.receive_calls += 1
            if idx >= len(self._turns):
                return
            for msg in self._turns[idx]:
                yield msg

    async def _verify_multi_turn_receiver() -> None:
        fake_sess = _FakeMultiTurnSession()
        seen_subs: list[str] = []
        st = _ActiveSessionState(
            session_id=99,
            on_subtitle=seen_subs.append,
            vad_mode="hybrid",
            transcription_mode="SMART",
            speech_rms_threshold=0.004,
        )
        st.session = fake_sess
        dummy_eng = object.__new__(GeminiLiveEngine)
        await GeminiLiveEngine._receiver_loop(dummy_eng, st, fake_sess)
        assert fake_sess.receive_calls >= 3, f"应在 turn_complete 后持续循环接收，实际仅调用 {fake_sess.receive_calls} 次"
        assert st.committed_final == "第一段完。第二段完。第三段完。", f"多轮累加结果异常: {st.committed_final!r}"
        assert st.final_count == 3 and st.turn_complete_count == 3

    _asyncio.run(_verify_multi_turn_receiver())

    # Deterministic unit check for Defense 2 (per-turn RMS speech gate):
    # - Silent turn / weak noise / single keyclick pulse must drop hallucinated output
    # - Voiced Turn 1 followed by silent Turn 2 must keep Turn 1 and drop Turn 2
    async def _verify_rms_turn_gate() -> None:
        # Case A: Pure silence + single keyclick pulse -> hallucinated text MUST be dropped
        class _FakeSilentHallucinationSession:
            def __init__(self) -> None:
                self._done = False

            async def receive(self):
                if self._done:
                    return
                self._done = True
                yield _NS(
                    server_content=_NS(
                        interim_input_transcription=_NS(text="Orca、Gemini、Antigravity"),
                        input_transcription=None,
                        turn_complete=False,
                        generation_complete=False,
                    )
                )
                yield _NS(
                    server_content=_NS(
                        interim_input_transcription=None,
                        input_transcription=_NS(text="这是纯静音产生的幻觉文本。"),
                        turn_complete=True,
                        generation_complete=True,
                    )
                )

        silent_subs: list[str] = []
        st_sil = _ActiveSessionState(
            session_id=101,
            on_subtitle=silent_subs.append,
            vad_mode="hybrid",
            transcription_mode="SMART",
            speech_rms_threshold=0.004,
            custom_vocabulary=vocab,
            turn_speech_rms_threshold=0.006,
            turn_min_voiced_chunks=2,
        )
        fake_sil = _FakeSilentHallucinationSession()
        st_sil.session = fake_sil
        now_t = time.monotonic()
        # Simulate 29 silent/noise chunks + 1 isolated keypress click (rms=0.025)
        for i in range(30):
            rms_val = 0.025 if i == 15 else 0.0015
            st_sil.chunks_sent += 1
            st_sil.recent_chunks.append((now_t + i * 0.1, b"\x00\x00" * 1600, rms_val))
            GeminiLiveEngine._record_chunk_for_turn_gate(st_sil, rms_val)
        dummy_eng = object.__new__(GeminiLiveEngine)
        await GeminiLiveEngine._receiver_loop(dummy_eng, st_sil, fake_sil)
        assert st_sil.committed_final == "", f"静音+单次按键脉冲应拦截幻觉，实际: {st_sil.committed_final!r}"
        assert st_sil.active_interim == "", f"静音临时字幕应被抑制，实际: {st_sil.active_interim!r}"
        assert silent_subs == [], f"静音不应推送任何 HUD 字幕，实际: {silent_subs!r}"
        assert st_sil.dropped_silent_turns == 1

        # Case B: Voiced Turn 1 followed by Silent Turn 2 hallucination -> Turn 1 kept, Turn 2 dropped
        class _FakeVoicedThenSilentSession:
            def __init__(self) -> None:
                self._call = 0

            async def receive(self):
                self._call += 1
                if self._call == 1:
                    yield _NS(
                        server_content=_NS(
                            interim_input_transcription=None,
                            input_transcription=_NS(text="你 查 一 下 这 个 对 话。"),
                            turn_complete=True,
                            generation_complete=True,
                        )
                    )
                elif self._call == 2:
                    yield _NS(
                        server_content=_NS(
                            interim_input_transcription=None,
                            input_transcription=_NS(text="静音尾音误触发的胡言乱语。"),
                            turn_complete=True,
                            generation_complete=True,
                        )
                    )

        st_mix = _ActiveSessionState(
            session_id=102,
            on_subtitle=None,
            vad_mode="hybrid",
            transcription_mode="SMART",
            speech_rms_threshold=0.004,
            custom_vocabulary=vocab,
            turn_speech_rms_threshold=0.006,
            turn_min_voiced_chunks=2,
        )
        fake_mix = _FakeVoicedThenSilentSession()
        st_mix.session = fake_mix
        t0 = time.monotonic() - 2.0
        # 5 voiced chunks at t=-2.0..-1.6s, then 15 silent chunks at t=-1.5..-0.1s
        for i in range(20):
            rms_val = 0.04 if i < 5 else 0.001
            st_mix.chunks_sent += 1
            st_mix.recent_chunks.append((t0 + i * 0.1, b"\x00\x00" * 1600, rms_val))
            GeminiLiveEngine._record_chunk_for_turn_gate(st_mix, rms_val)
        await GeminiLiveEngine._receiver_loop(dummy_eng, st_mix, fake_mix)
        assert st_mix.committed_final == "你查一下这个对话。", f"应保留有声 Turn 1 并丢弃静音 Turn 2，实际: {st_mix.committed_final!r}"
        assert st_mix.dropped_silent_turns == 1

    _asyncio.run(_verify_rms_turn_gate())
    print("OK: 中文单字空格清理、词表幻觉剥离、分轮 RMS 门限、中英逗号与多轮接收验证通过。")

    print("\n=== [3/9] 验证双屏 Per-Monitor DPI 动态光标/输入框定位（含右屏 x=3200,y=1200） ===")
    right_work = (2560, 0, 5120, 1400)
    left_work = (0, 0, 2560, 1400)
    win_w, win_h, pill_y, pill_h = 560, 182, 122, 56

    # Case A: Simulated Orca input box on right 2K monitor at x=3200, y=1200
    rx, ry = compute_hud_window_pos(
        anchor_rect=(3000, 1200, 3400, 1248),
        work_area=right_work,
        win_w=win_w,
        win_h=win_h,
        pill_y=pill_y,
        pill_h=pill_h,
        gap_px=12,
        prefer_mode="above",
    )
    assert right_work[0] <= rx <= right_work[2] - win_w, f"右屏 X 越界: {rx}"
    assert rx == 3200 - win_w // 2, f"右屏应居中对齐输入框中心 x=3200，实际 rx={rx}"
    # Bottom of pill should sit 12px above anchor_top=1200 -> ry + 122 + 56 == 1188
    assert ry + pill_y + pill_h == 1188, f"胶囊底部应位于输入框上方 12px (1188)，实际 {ry + pill_y + pill_h}"

    # Case B: Top-of-screen address bar on right monitor (y=24..56) -> must flip BELOW without overlapping!
    tx, ty = compute_hud_window_pos(
        anchor_rect=(3000, 24, 3400, 56),
        work_area=right_work,
        win_w=win_w,
        win_h=win_h,
        pill_y=pill_y,
        pill_h=pill_h,
        gap_px=12,
        prefer_mode="above",
    )
    assert ty >= 56 + 12, f"顶部输入框应自动翻转至下方不遮挡，实际 ty={ty}"
    assert right_work[0] <= tx <= right_work[2] - win_w

    # Case C: Right edge clamping on right monitor (anchor near x=5080)
    ex, ey = compute_hud_window_pos(
        anchor_rect=(5040, 1100, 5110, 1140),
        work_area=right_work,
        win_w=win_w,
        win_h=win_h,
        pill_y=pill_y,
        pill_h=pill_h,
        gap_px=12,
        prefer_mode="above",
    )
    assert ex <= right_work[2] - win_w - 8, f"右边缘未钳制: {ex}"

    # Case D: Live CaretLocator query on real desktop (must finish quickly < 250ms)
    locator = CaretLocator(uia_timeout_sec=0.085)
    t_loc = time.perf_counter()
    live_anchor = locator.locate()
    loc_ms = (time.perf_counter() - t_loc) * 1000.0
    locator.stop()
    assert loc_ms < 250.0, f"CaretLocator 过慢: {loc_ms:.1f}ms"
    print(
        f"OK: 右屏模拟(x=3200,y=1200)->HUD=({rx},{ry}), 顶部翻转->({tx},{ty}), "
        f"右缘钳制->({ex},{ey}); 真机探测 source={live_anchor.source} rect={live_anchor.rect} "
        f"work={live_anchor.work_area} ({loc_ms:.1f}ms)"
    )

    print("\n=== [4/9] 验证无焦点悬浮条（双屏定位 + 频谱 + 云端字幕 + 错误提示 + 绝不抢焦点） ===")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetForegroundWindow.restype = wintypes.HWND
    fg_before = user32.GetForegroundWindow()

    hud = FloatingHUD({**cfg["hud"], "done_flash_ms": 260, "error_flash_ms": 280})
    assert hud.start(timeout_sec=4.0), "FloatingHUD 启动失败"
    try:
        hwnd = hud.get_hwnd()
        ex_style = hud.get_ex_style()
        assert hwnd != 0
        assert bool(ex_style & 0x08000000), f"缺少 WS_EX_NOACTIVATE: 0x{ex_style:08X}"
        assert bool(ex_style & 0x00000008), f"缺少 WS_EX_TOPMOST: 0x{ex_style:08X}"
        assert bool(ex_style & 0x00000080), f"缺少 WS_EX_TOOLWINDOW: 0x{ex_style:08X}"
        assert bool(ex_style & 0x00000020), f"缺少 WS_EX_TRANSPARENT: 0x{ex_style:08X}"

        fake_right_anchor = AnchorResult(
            rect=(3000, 1200, 3400, 1248),
            source="sim_right_screen",
            work_area=right_work,
            prefer_mode="above",
        )
        frames = [0]

        def _fake_levels() -> tuple[list[float], float]:
            frames[0] += 1
            return [0.45] * 20, 0.04

        hud.show_recording(
            time.monotonic(),
            _fake_levels,
            hotkey_label="右 Alt",
            anchor=fake_right_anchor,
        )
        time.sleep(0.18)
        assert hud.is_visible()
        assert hud.get_last_position()[0] >= 2560, f"HUD 未定位到右屏: {hud.get_last_position()}"
        assert user32.GetForegroundWindow() != hwnd, "HUD 弹出时抢走焦点！"

        hud.update_preview("Gemini 云端实时字幕测试：Orca、Python、润色效果验证。")
        time.sleep(0.15)
        assert user32.GetForegroundWindow() != hwnd

        hud.set_recording_status("连接云端中…")
        hud.set_mic_warning("未检测到麦克风声音，请检查麦克风是否静音")
        time.sleep(0.10)
        hud.set_recording_status("正在聆听")
        hud.set_mic_warning("")
        time.sleep(0.08)
        assert user32.GetForegroundWindow() != hwnd

        hud.show_polishing()
        time.sleep(0.14)
        assert user32.GetForegroundWindow() != hwnd

        hud.show_done("已上屏验证")
        time.sleep(0.12)
        assert user32.GetForegroundWindow() != hwnd
        time.sleep(0.28)
        assert not hud.is_visible(), "HUD 已上屏后未自动隐藏"

        hud.show_error("网络超时，请重试", duration_ms=260)
        time.sleep(0.12)
        assert hud.is_visible()
        assert user32.GetForegroundWindow() != hwnd
        time.sleep(0.28)
        assert not hud.is_visible(), "HUD 错误提示后未自动隐藏"

        print(
            f"OK: HUD 无焦点全状态+右屏定位通过 (hwnd={hwnd}, ex=0x{ex_style:08X}, "
            f"pos={hud.get_last_position()}, fg_before={fg_before}, frames={frames[0]})"
        )
    finally:
        hud.stop()

    print("\n=== [5/9] 20 秒长语音 1x 实时流式真机压测（gemini-3.5-transcribe-live + Standby 预热） ===")
    long_script = (
        "嗯，那个，我现在想在 Orca 里面测试一下 Gemini 的实时语音听写和润色效果。"
        "呃，之前那个本地模型总是把 Gemini 和润色识别错，不对不对，是根本不能用本地模型兜底。"
        "我们现在正在做一个语音听写工具项目，看看阿里云百炼和 Python 能不能全部准确识别，并且说完立刻上屏。"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "test_20s_long.wav"
        synthesize_chinese_wav(long_script, wav_path, rate=4)
        pcm16_bytes, audio_f32, sr = load_wav_pcm16_and_float32(wav_path)
    dur_sec = audio_f32.size / float(sr)
    assert 17.0 <= dur_sec <= 24.0, f"合成长语音时长偏离 18~22s 区间: {dur_sec:.2f}s"

    # Also validate FFT spectrum response on voiced audio
    sil_bars, sil_rms = compute_spectrum_bars(np.zeros(1024, dtype=np.float32), sample_rate=sr, num_bars=20)
    assert len(sil_bars) == 20 and max(sil_bars) == 0.0 and sil_rms == 0.0
    best_idx = max(
        range(0, max(1, audio_f32.size - 1024), 512),
        key=lambda off: float(np.mean(np.square(audio_f32[off : off + 1024]))),
    )
    voiced_seg = audio_f32[best_idx : best_idx + 1024]
    sp_bars, sp_rms = compute_spectrum_bars(voiced_seg, sample_rate=sr, num_bars=20)
    assert len(sp_bars) == 20 and sp_rms > 0.01 and max(sp_bars) > 0.25

    engine = GeminiLiveEngine(cfg["gemini"])
    try:
        assert engine.is_active(), f"未找到 Gemini API Key (source={engine.api_key_source})"
        warm_ok = engine.wait_until_standby_ready(timeout_sec=10.0)
        assert warm_ok, "Standby Live WebSocket 预热未在 10s 内就绪"
        print(
            f"OK: Standby Live WebSocket 已预热就绪 (model={engine.model_name}, "
            f"vad={engine.vad_mode}, proxy={engine.proxy_description}, key={engine.api_key_source})"
        )
        print(f"开始 1x 实时流式推送 {dur_sec:.2f}s 长语音...")

        subtitles: list[str] = []
        sid = engine.start_session(on_subtitle=lambda txt: subtitles.append(txt))
        assert sid > 0

        chunk_bytes = 3200  # 100ms @ 16kHz mono 16-bit PCM
        t_stream0 = time.perf_counter()
        sent_idx = 0
        for off in range(0, len(pcm16_bytes), chunk_bytes):
            chunk = pcm16_bytes[off : off + chunk_bytes]
            chunk_f32 = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(np.square(chunk_f32)))) if chunk_f32.size else 0.0
            engine.push_pcm(sid, chunk, rms=rms)
            sent_idx += 1
            sleep_s = (t_stream0 + sent_idx * 0.1) - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

        t_stop = time.perf_counter()
        res = engine.finish_session(sid, full_audio=audio_f32, sample_rate=sr)
        wall_stop_to_final_ms = (time.perf_counter() - t_stop) * 1000.0

        print(
            f"实测指标: ok={res.ok}, engine={res.engine}, warm={res.was_warm}, "
            f"connect_ms={res.connect_ms:.0f}ms, stop_to_final={wall_stop_to_final_ms:.0f}ms "
            f"(engine={res.stop_to_final_ms:.0f}ms), cloud_subtitles={len(subtitles)}, "
            f"interims={res.interim_count}, finals={res.final_count}"
        )
        print(f"实测最终转写: {res.text}")

        assert res.ok, f"Live 转写失败: {res.error}"
        assert res.was_warm, "应命中 Standby 预热连接 (0ms 建连)"
        assert wall_stop_to_final_ms < 1800.0, (
            f"20s 长语音停止到上屏耗时超标: {wall_stop_to_final_ms:.0f}ms >= 1800ms"
        )
        assert len(subtitles) >= 5, f"云端实时字幕推送次数过少: {len(subtitles)}"

        out = res.text
        for must_have in ("Gemini", "润色", "Orca"):
            assert must_have in out, f"关键热词 {must_have!r} 识别缺失: {out!r}"
        for must_not in ("杰米尼", "杰米奈", "运射", "欧卡", "，。", "、。", "。。"):
            assert must_not not in out, f"输出包含禁止错字/坏标点 {must_not!r}: {out!r}"
        assert not out.startswith("嗯") and not out.startswith("呃"), f"句首口癖未清理: {out!r}"
        print(
            f"OK: 20s 压测全指标达标！stop_to_final={wall_stop_to_final_ms:.0f}ms (<1800ms), "
            f"Gemini/润色/Orca 100% 准确, 云端实时字幕 {len(subtitles)} 次!"
        )

        print("\n=== [6/9] 三段式带 2.8s 长停顿真机压测（跨停顿 0 丢字 + 按停 < 1.0s） ===")
        seg1_text = "这个效果感觉还可以，Orca 真的能识别出来吗？"
        seg2_text = "哎，还真的能识别出来，那我停顿一下继续说第二段。"
        seg3_text = "最后测试第三段语音听写和 Gemini 会不会弄丢。"
        with tempfile.TemporaryDirectory() as tmpdir_pause:
            w1 = Path(tmpdir_pause) / "seg1.wav"
            w2 = Path(tmpdir_pause) / "seg2.wav"
            w3 = Path(tmpdir_pause) / "seg3.wav"
            synthesize_chinese_wav(seg1_text, w1, rate=0)
            synthesize_chinese_wav(seg2_text, w2, rate=0)
            synthesize_chinese_wav(seg3_text, w3, rate=0)
            p1_bytes, p1_f32, sr1 = load_wav_pcm16_and_float32(w1)
            p2_bytes, p2_f32, _ = load_wav_pcm16_and_float32(w2)
            p3_bytes, p3_f32, _ = load_wav_pcm16_and_float32(w3)

        silence_samples = int(sr1 * 2.8)
        silence_bytes = b"\x00\x00" * silence_samples
        silence_f32 = np.zeros(silence_samples, dtype=np.float32)

        paused_pcm = p1_bytes + silence_bytes + p2_bytes + silence_bytes + p3_bytes
        paused_f32 = np.concatenate([p1_f32, silence_f32, p2_f32, silence_f32, p3_f32])
        paused_dur_sec = paused_f32.size / float(sr1)
        assert 20.0 <= paused_dur_sec <= 27.0, f"三段带停顿音频时长异常: {paused_dur_sec:.2f}s"

        warm_ok_2 = engine.wait_until_standby_ready(timeout_sec=10.0)
        assert warm_ok_2, "三段停顿测试前 Standby 预热未就绪"
        print(
            f"开始 1x 实时流式推送 {paused_dur_sec:.2f}s 三段带长停顿音频 "
            f"(s1={p1_f32.size/sr1:.1f}s + 2.8s静音 + s2={p2_f32.size/sr1:.1f}s + 2.8s静音 + s3={p3_f32.size/sr1:.1f}s)..."
        )

        paused_subtitles: list[tuple[float, str]] = []
        t_pause_stream0 = time.perf_counter()
        sid_p = engine.start_session(
            on_subtitle=lambda txt: paused_subtitles.append((time.perf_counter() - t_pause_stream0, txt))
        )
        assert sid_p > 0

        sent_p = 0
        for off in range(0, len(paused_pcm), chunk_bytes):
            chunk = paused_pcm[off : off + chunk_bytes]
            chunk_f32 = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(np.square(chunk_f32)))) if chunk_f32.size else 0.0
            engine.push_pcm(sid_p, chunk, rms=rms)
            sent_p += 1
            sleep_s = (t_pause_stream0 + sent_p * 0.1) - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

        t_stop_p = time.perf_counter()
        res_p = engine.finish_session(sid_p, full_audio=paused_f32, sample_rate=sr1)
        wall_pause_stop_ms = (time.perf_counter() - t_stop_p) * 1000.0

        print(
            f"三段停顿实测指标: ok={res_p.ok}, warm={res_p.was_warm}, "
            f"stop_to_final={wall_pause_stop_ms:.0f}ms, subtitles={len(paused_subtitles)}, "
            f"interims={res_p.interim_count}, finals={res_p.final_count}"
        )
        print(f"三段停顿最终转写: {res_p.text}")

        assert res_p.ok, f"三段停顿转写失败: {res_p.error}"
        assert res_p.was_warm, "三段停顿测试应命中 Standby 预热连接"
        assert wall_pause_stop_ms < 1000.0, (
            f"三段停顿按停到最终文本耗时超标 (>= 1000ms): {wall_pause_stop_ms:.0f}ms"
        )
        assert len(paused_subtitles) >= 10, f"三段停顿云端实时字幕次数过少: {len(paused_subtitles)}"

        out_p = res_p.text
        # Hard assertions: ALL 3 segments must be present, without truncation or duplication!
        assert "Orca" in out_p and "效果" in out_p, f"第 1 段内容缺失: {out_p!r}"
        assert ("第二段" in out_p or "停顿" in out_p), f"第 2 段内容缺失: {out_p!r}"
        assert "第三段" in out_p and "语音听写" in out_p and "Gemini" in out_p, (
            f"第 3 段内容缺失: {out_p!r}"
        )
        assert out_p.count("Orca") == 1, f"第 1 段出现重复: {out_p!r}"
        assert out_p.count("语音听写") == 1, f"第 3 段出现重复: {out_p!r}"
        assert "哎," not in out_p, f"中文间残留英文逗号: {out_p!r}"
        print(
            f"OK: 三段带长停顿压测全通过！3 段全部完整零丢字零重复，"
            f"stop_to_final={wall_pause_stop_ms:.0f}ms (<1000ms), 实时字幕 {len(paused_subtitles)} 次!"
        )

        print("\n=== [7/9] 纯静音与微底噪 3 秒实时流式压测（绝不吐任何词表幻觉） ===")
        for label, noise_amp, inject_click in (
            ("纯静音 3.0s", 0.0, False),
            ("微底噪+单次按键脉冲 3.0s", 0.0012, True),
        ):
            warm_sil = engine.wait_until_standby_ready(timeout_sec=10.0)
            assert warm_sil, f"{label} 测试前 Standby 预热未就绪"
            rng = np.random.default_rng(2026)
            total_samples = sr * 3
            if noise_amp > 0.0:
                sil_arr = (rng.normal(0.0, noise_amp, size=total_samples)).astype(np.float32)
            else:
                sil_arr = np.zeros(total_samples, dtype=np.float32)
            if inject_click:
                # Inject a single ~40ms keypress pulse (rms ~ 0.015 in one 100ms chunk)
                click_start = int(sr * 1.5)
                click_len = int(sr * 0.04)
                sil_arr[click_start : click_start + click_len] = (
                    rng.normal(0.0, 0.022, size=click_len).astype(np.float32)
                )
            sil_pcm16 = (np.clip(sil_arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

            sil_subs: list[str] = []
            sid_s = engine.start_session(on_subtitle=sil_subs.append)
            assert sid_s > 0
            t_s0 = time.perf_counter()
            sent_s = 0
            for off in range(0, len(sil_pcm16), chunk_bytes):
                chunk = sil_pcm16[off : off + chunk_bytes]
                chunk_f32 = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
                rms_s = float(np.sqrt(np.mean(np.square(chunk_f32)))) if chunk_f32.size else 0.0
                engine.push_pcm(sid_s, chunk, rms=rms_s)
                sent_s += 1
                sleep_s = (t_s0 + sent_s * 0.1) - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)

            res_s = engine.finish_session(sid_s, full_audio=sil_arr, sample_rate=sr)
            print(
                f"静音压测 [{label}]: ok={res_s.ok}, text={res_s.text!r}, "
                f"subtitles={len(sil_subs)}, finals={res_s.final_count}, wait={res_s.stop_to_final_ms:.0f}ms"
            )
            assert res_s.ok, f"{label} 会话失败: {res_s.error}"
            assert res_s.text == "", f"{label} 吐出了幻觉文本: {res_s.text!r}"
            assert sil_subs == [], f"{label} 推送了幻觉实时字幕: {sil_subs!r}"
        print("OK: 纯静音 3s + 微底噪/单次按键脉冲 3s 流式压测零幻觉通过！")
    finally:
        engine.close()

    print("\n=== [8/9] 验证断网/不可达快速失败（< 3.0s，绝不回退本地 SenseVoice） ===")
    broken_cfg = {
        **cfg["gemini"],
        "api_key": "AQ.dummy-unreachable-test-key-000000",
        "base_url": "http://127.0.0.1:1",
        "standby_enabled": False,
        "connect_timeout_sec": 1.2,
        "finalize_timeout_sec": 1.2,
        "rest_backup_enabled": False,
    }
    broken_engine = GeminiLiveEngine(broken_cfg)
    try:
        t_fail0 = time.perf_counter()
        sid_b = broken_engine.start_session()
        broken_engine.push_pcm(sid_b, pcm16_bytes[:6400], rms=0.05)
        fail_res = broken_engine.finish_session(sid_b)
        fail_ms = (time.perf_counter() - t_fail0) * 1000.0
        assert not fail_res.ok, "断网不可达场景不应返回 ok=True"
        assert fail_res.text == "", f"断网不可达不应返回任何本地回退错字: {fail_res.text!r}"
        assert fail_ms < 3000.0, f"断网失败响应超时 (>= 3000ms): {fail_ms:.0f}ms"
        assert "sherpa_onnx" not in sys.modules and "src.asr" not in sys.modules
        print(f"OK: 不可达端点快速失败 ({fail_ms:.0f}ms < 3000ms, error={fail_res.error!r}, 零本地回退)")
    finally:
        broken_engine.close()

    print("\n=== [9/9] 验证热键（右 Alt + Esc 取消）、托盘图标与 SendInput 结构 ===")
    assert parse_hotkey_vks("right_alt") == {0xA5}
    assert format_hotkey_label("right_alt") == "右 Alt"
    hk = HotkeyListener(
        cfg["hotkey"],
        on_toggle=lambda: None,
        on_cancel=lambda: None,
        is_recording=lambda: False,
    )
    hk.start()
    time.sleep(0.1)
    assert hk.is_healthy(), "热键监听启动后应处于健康状态"
    hk._rehook("self_test_watchdog_verify")
    time.sleep(0.1)
    assert hk.is_healthy() and hk.rehook_count >= 1, "热键自愈重建验证失败"
    hk.stop()

    from src.audio import AudioRecorder, refresh_audio_devices
    assert refresh_audio_devices(), "PortAudio 热刷新失败"
    rec_probe = AudioRecorder(cfg["audio"])
    assert bool(rec_probe.active_device_name), "未能识别默认麦克风设备名"

    for st in AppState:
        assert create_state_icon(st).size == (64, 64)
    tray = TrayController(
        get_hotkey_name=lambda: "right_alt",
        on_open_config=lambda: None,
        on_reload_config=lambda: None,
        on_exit=lambda: None,
        get_mic_name=lambda: rec_probe.active_device_name,
    )
    assert rec_probe.active_device_name[:10] in tray._make_title(), "托盘悬停提示应包含当前麦克风名称"
    tray.set_state(AppState.RECORDING)
    tray.set_state(AppState.POLISHING)
    tray.set_state(AppState.IDLE)

    expected_input_size = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
    assert ctypes.sizeof(INPUT) == expected_input_size
    print(f"OK: 热键/Esc、托盘、SendInput(sizeof={ctypes.sizeof(INPUT)}) 全部通过。")
    print("\nALL SELF-TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
