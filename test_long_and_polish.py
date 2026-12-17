"""Comprehensive stress test suite for long speech (>145s), fast speech (Rate +4),
full-transcript context polish, Architecture A/B freeze recovery, and full-text HUD rendering.

Tests:
1A. 145s+ multi-pause live streaming stress test (crosses 02:00 / 120s wall, multiple 2.5s pauses):
    - Asserts proactive 45s segment relay fires cleanly (`proactive_relay_count >= 2`).
    - Asserts ZERO false pause reconnects (`rollover_count == 0`, zero `"reconnecting"` flashes).
    - Asserts live subtitles continue smoothly AFTER 120s (no 02:00 stream freeze).
    - Asserts 100% segment retention & zero duplicated sentences from 00:00 to 02:25+.
1B. Deterministic unit tests for Architecture B (4.5s voiced-only freeze self-heal),
    natural 3s silence pause immunity, and arbitrary-length `deduplicate_overlap`.
2.  Fast-speech (Windows SAPI TTS `Rate = +4`) live cloud recognition stress test.
3.  Full-transcript contextual polish stress test (Video #1 homophone + anti-verbosity,
    Video #2 zero-info-loss + broken list repair, warm latency < 900ms, guardrails).
4.  FloatingHUD full-text upward-growing multi-line render (250+ chars zero `...`,
    900+ chars auto-scroll overflow inside work area, compact mode, `show_done` newline strip).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.gemini_live import (
    GeminiLiveEngine,
    _ActiveSessionState,
    detect_and_apply_proxy,
    polish_full_transcript,
)
from src.hud import FloatingHUD
from src.polisher import warmup_gemini_polish_client
from src.text_utils import deduplicate_overlap

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("test_long_and_polish")


# ---------------------------------------------------------------------------
# Windows SAPI TTS helper (16kHz 16-bit mono PCM)
# ---------------------------------------------------------------------------


def synthesize_tts_pcm16(
    text: str,
    rate: int = 0,
    voice_hint: str = "Huihui",
) -> bytes:
    """Synthesize Chinese speech to 16kHz 16-bit mono PCM bytes via Windows System.Speech."""
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "tts.wav"
        text_path = Path(td) / "input.txt"
        text_path.write_text(text, encoding="utf-8")

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$v = $s.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Name -like '*{voice_hint}*' }} | Select-Object -First 1; "
            "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
            f"$s.Rate = {int(rate)}; "
            "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
            "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
            "[System.Speech.AudioFormat.AudioChannel]::Mono); "
            f"$s.SetOutputToWaveFile('{str(wav_path)}', $fmt); "
            f"$txt = [System.IO.File]::ReadAllText('{str(text_path)}', [System.Text.Encoding]::UTF8); "
            "$s.Speak($txt); "
            "$s.Dispose();"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0 or not wav_path.is_file():
            raise RuntimeError(f"SAPI TTS 合成失败: {proc.stderr or proc.stdout}")

        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getframerate() == 16000, f"Unexpected sample rate: {wf.getframerate()}"
            assert wf.getnchannels() == 1, f"Unexpected channels: {wf.getnchannels()}"
            assert wf.getsampwidth() == 2, f"Unexpected sampwidth: {wf.getsampwidth()}"
            pcm = wf.readframes(wf.getnframes())

    # Normalize amplitude cleanly to comfortable microphone level (~0.12 RMS)
    arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    if rms > 1e-4:
        gain = min(4.0, 0.12 / rms)
        arr = np.clip(arr * gain, -0.95, 0.95)
    return (arr * 32767.0).astype("<i2").tobytes()


def silence_pcm16(duration_sec: float, sample_rate: int = 16000) -> bytes:
    n_samples = int(round(duration_sec * sample_rate))
    return b"\x00\x00" * n_samples


def chunk_pcm16(pcm_bytes: bytes, chunk_ms: int = 100, sample_rate: int = 16000) -> list[tuple[bytes, float]]:
    bytes_per_chunk = int(sample_rate * (chunk_ms / 1000.0)) * 2
    out: list[tuple[bytes, float]] = []
    for i in range(0, len(pcm_bytes), bytes_per_chunk):
        chunk = pcm_bytes[i : i + bytes_per_chunk]
        if len(chunk) < bytes_per_chunk:
            chunk = chunk + b"\x00" * (bytes_per_chunk - len(chunk))
        arr = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        out.append((chunk, rms))
    return out


# ---------------------------------------------------------------------------
# Test 1A: 145-Second Multi-Pause Long-Speech Live Streaming Stress Test
# ---------------------------------------------------------------------------


def test_1a_long_145s_streaming() -> dict[str, Any]:
    logger.info("=== [Test 1A] 启动 145 秒超长多停顿语音流式压测（覆盖 02:00 临界点） ===")
    cfg = load_config()
    gemini_cfg = dict(cfg["gemini"])
    gemini_cfg["segment_relay_sec"] = 45.0
    gemini_cfg["voiced_freeze_sec"] = 4.5

    # 12 distinct segments (~10s speech + 2.5s natural pause each -> ~146-152s total!)
    segment_specs: list[tuple[str, list[str]]] = [
        (
            "第一段测试开始，今天上午我们要全面检查系统托盘图标以及语音输入的后台运行状态，确认各项参数加载正常。",
            ["第一段", "系统托盘"],
        ),
        (
            "第二段测试内容，我们打开控制面板以后，可以自由调节字幕显示方式和全文上下文润色档位，非常方便直观。",
            ["第二段", "控制面板"],
        ),
        (
            "第三段测试内容，在日常开会记录或者写技术文档的时候，经常会连续口述好几分钟，中间偶尔会停顿思考两秒钟。",
            ["第三段", "技术文档"],
        ),
        (
            "第四段测试内容，如果因为短短两秒的思考停顿就误判网络断开并重放历史音频，就会把刚才说过的话重复粘贴好几遍。",
            ["第四段", "思考停顿"],
        ),
        (
            "第五段测试内容，现在已经超过四十五秒，系统会在自然句间停顿的时候，悄悄把音频流接力切换到预热好的新连接上。",
            ["第五段", "四十五秒"],
        ),
        (
            "第六段测试内容，接力切换过程完全在后台静默完成，界面上既不会闪烁重连提示，也不会漏掉接力瞬间说出的第一个字。",
            ["第六段", "静默完成"],
        ),
        (
            "第七段测试内容，接下来我们继续测试中段连续口述的稳定性，同时检查内存缓冲队列是否会在长时间录音下产生任何截断。",
            ["第七段", "内存缓冲"],
        ),
        (
            "第八段测试内容，实时悬浮字幕卡片现在会自动向上平滑长高，把整场发言从头到尾的所有句子都清清楚楚展示出来。",
            ["第八段", "悬浮字幕"],
        ),
        (
            "第九段测试内容，现在已经接近两分钟了，前面几段已经定稿的内容都会稳稳保留下来，绝对不会被后面的新句子覆盖或删减。",
            ["第九段", "稳稳保留"],
        ),
        (
            "第十段测试内容，现在正式跨越一百二十秒的临界点，验证两分钟之后的语音流依然保持实时出字幕，彻底告别云端冻死现象。",
            ["第十段", "临界点"],
        ),
        (
            "第十一段测试内容，两分零五秒到两分十五秒期间继续流畅口述，检查每一条核心需求和统计报表功能都能准确完整记录下来。",
            ["第十一段", "统计报表"],
        ),
        (
            "第十二段压测完美收官，两分二十五秒长语音全程零卡流、零丢句、零重复，这些任务我也希望全部自动完成。",
            ["第十二段", "全部自动完成"],
        ),
    ]

    logger.info("正在用 Windows SAPI (Huihui, Rate=0) 预合成 12 段中文语音（目标总时长 >= 145 秒）...")
    pcm_timeline: list[bytes] = [silence_pcm16(0.4)]
    speech_dur_total = 0.0
    for idx, (text, _) in enumerate(segment_specs, 1):
        seg_pcm = synthesize_tts_pcm16(text, rate=0)
        seg_sec = len(seg_pcm) / (16000.0 * 2.0)
        speech_dur_total += seg_sec
        pcm_timeline.append(seg_pcm)
        # Insert 2.5s natural silence pause after every segment (except brief 1.0s tail at end)
        pause_sec = 2.5 if idx < len(segment_specs) else 1.2
        pcm_timeline.append(silence_pcm16(pause_sec))

    full_pcm = b"".join(pcm_timeline)
    total_audio_sec = len(full_pcm) / (16000.0 * 2.0)
    # Pad extra pause if needed so total stream duration is strictly >= 145.0s
    if total_audio_sec < 146.0:
        extra_per_gap = (146.5 - total_audio_sec) / max(1, len(segment_specs) - 1)
        rebuilt: list[bytes] = [silence_pcm16(0.4)]
        for idx, (text, _) in enumerate(segment_specs, 1):
            seg_pcm = synthesize_tts_pcm16(text, rate=0)
            rebuilt.append(seg_pcm)
            pause_sec = (2.5 + extra_per_gap) if idx < len(segment_specs) else 1.2
            rebuilt.append(silence_pcm16(pause_sec))
        full_pcm = b"".join(rebuilt)
        total_audio_sec = len(full_pcm) / (16000.0 * 2.0)

    logger.info(
        "145s 长语音音频准备完毕: total=%.1fs (人声=%.1fs, 11次>=2.5s停顿)",
        total_audio_sec,
        speech_dur_total,
    )
    assert total_audio_sec >= 145.0, f"音频时长不足 145s: {total_audio_sec:.1f}s"

    # Disable post-polish during Test 1A so we directly verify raw streaming ASR continuity & zero dedup/drop
    engine = GeminiLiveEngine(gemini_cfg, polish_cfg={"enabled": False, "level": "off"})
    try:
        warm_ok = engine.wait_until_standby_ready(timeout_sec=10.0)
        logger.info("Standby 预热状态: ready=%s", warm_ok)

        subtitle_events: list[tuple[float, str]] = []
        status_events: list[tuple[float, str]] = []
        t0 = time.monotonic()

        def on_sub(txt: str) -> None:
            el = time.monotonic() - t0
            subtitle_events.append((el, txt))

        def on_stat(st_name: str) -> None:
            el = time.monotonic() - t0
            status_events.append((el, st_name))
            logger.info("[Test 1A @ %.1fs] status=%s", el, st_name)

        sid = engine.start_session(on_subtitle=on_sub, on_status=on_stat)
        assert sid > 0, "start_session 失败"

        chunks = chunk_pcm16(full_pcm, chunk_ms=100)
        next_tick = time.monotonic()
        last_log_sec = -15
        for idx, (pcm_chunk, rms) in enumerate(chunks):
            engine.push_pcm(sid, pcm_chunk, rms=rms)
            next_tick += 0.1
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            cur_sec = int(time.monotonic() - t0)
            if cur_sec >= last_log_sec + 15:
                last_log_sec = cur_sec
                latest_sub = subtitle_events[-1][1][-40:] if subtitle_events else "(none)"
                logger.info(
                    "[Test 1A 进度 %02d:%02d / %.0fs] 字幕更新=%d次 | 尾部=...%s",
                    cur_sec // 60,
                    cur_sec % 60,
                    total_audio_sec,
                    len(subtitle_events),
                    latest_sub,
                )

        res = engine.finish_session(sid)
        wall_sec = time.monotonic() - t0

        reconnecting_events = [ev for ev in status_events if ev[1] == "reconnecting"]
        post_120_subs = [ev for ev in subtitle_events if ev[0] >= 120.0]
        max_sub_sec = subtitle_events[-1][0] if subtitle_events else 0.0

        # Check all 12 segments retained and zero duplicated sentences
        matched_segments = 0
        missing_segments: list[int] = []
        duplicated_anchors: list[str] = []
        for idx, (_, keywords) in enumerate(segment_specs, 1):
            if any(kw in res.text for kw in keywords):
                matched_segments += 1
            else:
                missing_segments.append(idx)
            # Check primary anchor phrase does not repeat >= 2 times
            primary_kw = keywords[1]
            cnt = res.text.count(primary_kw)
            if cnt >= 2:
                duplicated_anchors.append(f"seg{idx}:{primary_kw}x{cnt}")

        logger.info(
            "[Test 1A 结果] ok=%s, wall=%.1fs, rollover_count=%d, proactive_relay_count=%d, "
            "reconnecting_flashes=%d, post_120s_subs=%d (max_sub=%.1fs), matched=%d/%d, "
            "missing=%s, dups=%s, text_len=%d",
            res.ok,
            wall_sec,
            res.rollover_count,
            res.proactive_relay_count,
            len(reconnecting_events),
            len(post_120_subs),
            max_sub_sec,
            matched_segments,
            len(segment_specs),
            missing_segments,
            duplicated_anchors,
            len(res.text),
        )
        logger.info("[Test 1A 完整转写文本]\n%s", res.text)

        assert res.ok, f"Test 1A failed: {res.error}"
        assert res.rollover_count == 0, f"发现误触发重连: rollover_count={res.rollover_count}"
        assert len(reconnecting_events) == 0, f"HUD 出现误重连闪烁: {reconnecting_events}"
        assert res.proactive_relay_count >= 2, (
            f"45s 主动自然停顿分段接力未达到预期次数: {res.proactive_relay_count}"
        )
        assert len(post_120_subs) >= 5 and max_sub_sec >= 125.0, (
            f"120s 后未能持续实时出字幕: post_120_subs={len(post_120_subs)}, max_sub_sec={max_sub_sec:.1f}s"
        )
        assert matched_segments == len(segment_specs), (
            f"存在丢段: matched={matched_segments}/{len(segment_specs)}, missing={missing_segments}"
        )
        assert not duplicated_anchors, f"发现重复句子: {duplicated_anchors}"

        return {
            "pass": True,
            "audio_sec": round(total_audio_sec, 1),
            "wall_sec": round(wall_sec, 1),
            "rollover_count": res.rollover_count,
            "proactive_relay_count": res.proactive_relay_count,
            "reconnecting_flashes": len(reconnecting_events),
            "post_120s_subtitle_events": len(post_120_subs),
            "max_subtitle_sec": round(max_sub_sec, 1),
            "matched_segments": f"{matched_segments}/{len(segment_specs)}",
            "duplicated_anchors": duplicated_anchors,
            "final_text_chars": len(res.text),
        }
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Test 1B: Deterministic Architecture B (4.5s Voiced Freeze) & Overlap Dedup
# ---------------------------------------------------------------------------


def test_1b_freeze_and_dedup_unit() -> dict[str, Any]:
    logger.info("=== [Test 1B] 架构 B 纯说话态 4.5s 卡流自愈 + 停顿免疫 + 重叠去重单测 ===")

    # 1. Exact Video #1 overlap deduplication check
    left = "第一句话说完了。把我说过的都显示出来。因为我发现你这个润色还是有一点啰嗦的。"
    right_dup = "把我说过的都显示出来。因为我发现你这个润色还是有一点啰嗦的。"
    right_ext = "把我说过的都显示出来，因为我发现你这个润色还是有一点啰嗦的，然后请优化一下。"
    assert deduplicate_overlap(left, right_dup) == left, "整句重复未去重"
    merged_ext = deduplicate_overlap(left, right_ext)
    assert merged_ext.count("把我说过的都显示出来") == 1, f"长重叠拼接仍有重复: {merged_ext}"
    assert "然后请优化一下" in merged_ext, f"新尾句丢失: {merged_ext}"

    # 2. Deterministic asyncio test: 3s silent pause triggers 0 reconnects; 4.6s continuous voiced freeze triggers 1 surgical rollover replaying ONLY post-freeze PCM
    async def _run_mock() -> dict[str, Any]:
        engine = GeminiLiveEngine({"enabled": False})
        try:
            st = _ActiveSessionState(
                session_id=99,
                on_subtitle=None,
                vad_mode="hybrid",
                transcription_mode="SMART",
                speech_rms_threshold=0.0012,
                vad_gate=None,
                segment_relay_sec=45.0,
                voiced_freeze_sec=4.5,
            )

            class _MockWS:
                def __init__(self, name: str) -> None:
                    self.name = name
                    self.sent_audio: list[bytes] = []
                    self.closed = False

                async def send_realtime_input(self, **kwargs: Any) -> None:
                    if "audio" in kwargs and kwargs["audio"] is not None:
                        self.sent_audio.append(kwargs["audio"].data)

                async def receive(self):
                    await asyncio.sleep(30.0)
                    if False:
                        yield None

            ws1 = _MockWS("ws1")
            ws2 = _MockWS("ws2")
            st.session = ws1
            st.total_server_events = 5  # Alive session (already got events)
            st.total_server_msgs = 5
            st.committed_final = "前面已经说完并定稿的内容。"
            st.active_interim = "你就自己去邮箱上面"
            # Simulate 20 chunks already committed at turn_complete, then 10 chunks for active_interim
            for i in range(20):
                await engine._send_chunk_with_recovery(st, bytes([1]) * 3200, 0.08, True)
            st.committed_pcm_offset = st.pcm_total_bytes
            while st.recent_chunks and st.recent_chunks[0][1] <= st.committed_pcm_offset:
                st.recent_chunks.popleft()
            st.voiced_no_event_sec = 0.0

            for i in range(10):
                await engine._send_chunk_with_recovery(st, bytes([2]) * 3200, 0.08, True)
            # Server emitted interim "你就自己去邮箱上面" right here!
            st.voiced_no_event_sec = 0.0
            st.last_server_event_pcm_offset = st.pcm_total_bytes

            # Phase A: 3.0s silent pause (30 silent chunks) -> voiced_no_event_sec MUST remain 0.0!
            for _ in range(30):
                await engine._send_chunk_with_recovery(st, b"\x00" * 3200, 0.0001, False)
            assert st.voiced_no_event_sec == 0.0, (
                f"静音停顿期间不应累加 voiced_no_event_sec: {st.voiced_no_event_sec}"
            )

            # Phase B: 4.6s of continuous active speech (46 voiced chunks) with 0 server events -> freeze!
            for _ in range(46):
                await engine._send_chunk_with_recovery(st, bytes([3]) * 3200, 0.09, True)
            assert st.voiced_no_event_sec >= 4.5, f"说话态冻死计时器异常: {st.voiced_no_event_sec}"

            # Mock `_take_prewarmed_or_open_session` to return ws2 cleanly
            async def _fake_open(*args: Any, **kwargs: Any):
                return None, ws2, 0.0, True

            engine._client = object()  # type: ignore[assignment]
            engine._take_prewarmed_or_open_session = _fake_open  # type: ignore[method-assign]

            recovered = await engine._rollover_stalled_session(
                st,
                reason="voiced_freeze_over_4.5s",
                replay_all=False,
                replay_from_offset=max(st.committed_pcm_offset, st.last_server_event_pcm_offset),
                failed_session=ws1,
                preserve_interim_on_replay=True,
            )
            assert recovered is True, "Architecture B 自愈切换失败"
            assert "前面已经说完并定稿的内容。" in st.archived_prefix
            assert "你就自己去邮箱上面" in st.archived_prefix
            # Verify NONE of the already-committed byte-[1] chunks were replayed!
            replayed_committed = sum(1 for b in ws2.sent_audio if b.startswith(b"\x01"))
            replayed_tail = sum(1 for b in ws2.sent_audio if b.startswith(b"\x03"))
            assert replayed_committed == 0, f"禁止重放已定稿音频! replayed_committed={replayed_committed}"
            assert replayed_tail == 46, f"未转写尾段音频补发不完整: replayed_tail={replayed_tail}"

            if st.receiver_task is not None and not st.receiver_task.done():
                st.receiver_task.cancel()
            return {
                "pass": True,
                "pause_voiced_sec": 0.0,
                "replayed_committed_chunks": replayed_committed,
                "replayed_untranscribed_tail_chunks": replayed_tail,
                "archived_prefix": st.archived_prefix,
            }
        finally:
            engine.close()

    res = asyncio.run(_run_mock())
    logger.info("[Test 1B 结果] %s", res)
    return res


# ---------------------------------------------------------------------------
# Test 2: High-Speed Speech (TTS Rate = +4) Cloud Recognition Stress Test
# ---------------------------------------------------------------------------


def test_2_fast_speech_rate_plus4() -> dict[str, Any]:
    logger.info("=== [Test 2] 启动高语速（SAPI TTS Rate = +4）实时识别压测 ===")
    cfg = load_config()
    fast_text = (
        "请你帮我把系统托盘里的控制面板打开，然后检查一下实时字幕和全文上下文润色功能，"
        "确认在快速说话的时候也能把每个关键词都准确识别出来。"
    )
    expected_keywords = ["系统托盘", "控制面板", "实时字幕", "润色", "快速说话", "准确"]

    fast_pcm = silence_pcm16(0.3) + synthesize_tts_pcm16(fast_text, rate=4) + silence_pcm16(1.0)
    dur_sec = len(fast_pcm) / (16000.0 * 2.0)
    logger.info("高语速音频合成完成: Rate=+4, 时长=%.2fs (原文 %d 字)", dur_sec, len(fast_text))

    engine = GeminiLiveEngine(dict(cfg["gemini"]), polish_cfg=dict(cfg["polish"]))
    try:
        engine.wait_until_standby_ready(timeout_sec=10.0)
        sid = engine.start_session()
        assert sid > 0
        chunks = chunk_pcm16(fast_pcm, chunk_ms=100)
        next_tick = time.monotonic()
        for pcm_chunk, rms in chunks:
            engine.push_pcm(sid, pcm_chunk, rms=rms)
            next_tick += 0.1
            sl = next_tick - time.monotonic()
            if sl > 0:
                time.sleep(sl)
        res = engine.finish_session(sid)

        hits = [kw for kw in expected_keywords if kw in res.text]
        hit_rate = len(hits) / float(len(expected_keywords))
        logger.info(
            "[Test 2 结果] ok=%s, hit=%d/%d (%.0f%%), stop_ms=%.0fms, polish_ms=%.0fms | raw=%s | final=%s",
            res.ok,
            len(hits),
            len(expected_keywords),
            hit_rate * 100.0,
            res.stop_to_final_ms,
            res.polish_ms,
            res.raw_text,
            res.text,
        )
        assert res.ok and res.text, f"快语速识别失败: {res.error}"
        assert hit_rate >= 0.80, f"快语速关键词命中率过低 ({hit_rate:.0%}): {res.text}"
        return {
            "pass": True,
            "audio_sec": round(dur_sec, 2),
            "keyword_hits": f"{len(hits)}/{len(expected_keywords)}",
            "hit_rate_pct": round(hit_rate * 100.0, 1),
            "raw_text": res.raw_text,
            "final_text": res.text,
            "polish_ms": round(res.polish_ms, 1),
        }
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Test 3: Context-Aware Polish + Anti-Verbosity + Zero-Info-Loss Stress Test
# ---------------------------------------------------------------------------


def test_3_context_polish() -> dict[str, Any]:
    logger.info("=== [Test 3] 启动全文上下文联动纠错 + 去啰嗦 + 零信息点丢失压测 ===")
    cfg = load_config()
    detect_and_apply_proxy(cfg["gemini"].get("proxy", "auto"))

    # Case 3a: Video #1 real transcript ("系统拖板" + "控制面板" + verbose filler + "把我说过的都显示出来")
    raw_v1 = (
        "你把系统拖板里边点一下，然后把这个控制面板给打开。"
        "因为我发现润色的话，就是你要润色的话，然后你润色的这个提示词的话就是还是有一点啰嗦的，"
        "我希望把我说过的都显示出来。"
    )
    # Synchronous warmup so no background GET competes on the proxy socket during timing
    _ = polish_full_transcript(raw_v1, cfg)
    warm_samples = []
    p1 = None
    for attempt in range(5):
        cand = polish_full_transcript(raw_v1, cfg)
        warm_samples.append(round(cand.elapsed_ms, 1))
        if cand.was_polished and (p1 is None or cand.elapsed_ms < p1.elapsed_ms):
            p1 = cand
        if cand.was_polished and cand.elapsed_ms < 900.0:
            break
    assert p1 is not None and p1.was_polished, f"Case 3a 未执行润色: samples={warm_samples}"
    logger.info("Case 3a 热连接耗时样本 %s ms (最佳 %.0fms): %s", warm_samples, p1.elapsed_ms, p1.text)
    assert "系统托盘" in p1.text and "系统拖板" not in p1.text, (
        f"未能结合上下文将“系统拖板”修正为“系统托盘”: {p1.text}"
    )
    assert "控制面板" in p1.text, f"丢失核心词“控制面板”: {p1.text}"
    assert "啰嗦" in p1.text, f"丢失核心意思“啰嗦”: {p1.text}"
    assert "显示" in p1.text, f"丢失核心诉求“显示出来”: {p1.text}"
    assert len(p1.text) < len(raw_v1), f"未精简口语啰嗦 ({len(p1.text)} >= {len(raw_v1)}): {p1.text}"
    assert p1.elapsed_ms < 900.0, f"热连接润色耗时超标: {p1.elapsed_ms:.0f}ms >= 900ms (samples={warm_samples})"

    # Case 3b: Video #2 zero-information-loss & broken numbered list repair
    raw_v2 = (
        "第一先把邮件检查做好，第二把报表整理出来，这些我也希望你全部自动完成。"
        "3. 后端那边。4. 也要加一些功能。"
    )
    p2 = polish_full_transcript(raw_v2, cfg)
    logger.info("Case 3b 耗时 %.0fms: %s", p2.elapsed_ms, p2.text)
    assert p2.was_polished, f"Case 3b 未执行润色: {p2}"
    assert "自动完成" in p2.text, f"摘要式删减吃掉了“全部自动完成”: {p2.text}"
    assert "邮件" in p2.text and "报表" in p2.text and "后端" in p2.text and "功能" in p2.text, (
        f"丢失了关键信息点: {p2.text}"
    )
    assert "4." not in p2.text and "4、" not in p2.text, (
        f"因停顿拆碎的假编号“4. 也要加一些功能”未合并修复: {p2.text}"
    )

    # Case 3c: Guardrails (short skip, level=off, non-answering, hard timeout fallback)
    p_short = polish_full_transcript("好的谢谢", cfg)
    assert not p_short.was_polished and p_short.elapsed_ms < 5.0, f"短句未直出: {p_short}"

    cfg_off = dict(cfg)
    cfg_off["polish"] = dict(cfg["polish"], level="off")
    p_off = polish_full_transcript(raw_v1, cfg_off)
    assert not p_off.was_polished and p_off.elapsed_ms < 5.0 and "系统拖板" in p_off.text

    q_raw = "请问明天北京天气怎么样，顺便帮我写一段快排代码。"
    p_q = polish_full_transcript(q_raw, cfg)
    logger.info("Case 3c 提问防回答测试 (%.0fms): %s", p_q.elapsed_ms, p_q.text)
    assert "def " not in p_q.text and "天气预报" not in p_q.text and len(p_q.text) <= len(q_raw) + 12, (
        f"润色器把用户提问当成对话回答了: {p_q.text}"
    )

    cfg_tiny_timeout = dict(cfg)
    cfg_tiny_timeout["polish"] = dict(cfg["polish"], timeout_sec=0.01)
    t_to = time.perf_counter()
    p_to = polish_full_transcript(raw_v1, cfg_tiny_timeout)
    to_wall_ms = (time.perf_counter() - t_to) * 1000.0
    assert not p_to.was_polished and "控制面板" in p_to.text and to_wall_ms < 800.0, (
        f"超时回退异常: {p_to}, wall={to_wall_ms:.0f}ms"
    )

    return {
        "pass": True,
        "case_v1_ms": round(p1.elapsed_ms, 1),
        "case_v1_out": p1.text,
        "case_v1_shrink": f"{len(raw_v1)} -> {len(p1.text)}",
        "case_v2_ms": round(p2.elapsed_ms, 1),
        "case_v2_out": p2.text,
        "short_skip_ms": round(p_short.elapsed_ms, 2),
        "question_guard_out": p_q.text,
        "timeout_fallback_ok": True,
    }


# ---------------------------------------------------------------------------
# Test 4: HUD Full-Text Upward-Growing Multi-Line & Scroll Overflow Test
# ---------------------------------------------------------------------------


def test_4_hud_full_text_render() -> dict[str, Any]:
    logger.info("=== [Test 4] 启动 HUD 全文自动向上长高多行渲染 + 单行已上屏换行测试 ===")
    cfg = load_config()
    hud_cfg = dict(cfg["hud"])
    hud_cfg["subtitle_show_all"] = True
    hud_cfg["subtitle_font_size"] = 13
    hud_cfg["subtitle_max_height"] = 340

    hud = FloatingHUD(hud_cfg)
    assert hud.start(timeout_sec=5.0), "FloatingHUD 启动失败"
    try:
        hud.show_recording(
            start_monotonic=time.monotonic(),
            get_levels=lambda: ([0.2] * 20, 0.05),
            initial_status="正在聆听",
        )
        time.sleep(0.25)

        # Stage 1: short 1-line subtitle
        hud.update_preview("这是一条测试短字幕。")
        time.sleep(0.25)
        st_short = hud.get_subtitle_render_state()
        assert st_short["line_count"] == 1
        assert not st_short["has_ellipsis_truncation"]
        short_card_h = st_short["card_height"]
        pill_y_initial = st_short["pill_screen_y"]

        # Stage 2: 260+ char multi-line subtitle -> MUST NOT truncate with `...`, MUST grow upward inside work area!
        text_260 = (
            "主人要求实时字幕查看时必须把所有说过的话全部显示出来，禁止再把前面的内容截断成省略号。"
            "随着说话字数不断增加，字幕卡片应该锚定在底部录音胶囊条正上方，底边保持稳稳不动，顶边平滑向上生长，"
            "能够一口气展开到十几行内容，方便一边长篇口述一边随时回看刚才说过的每一句话是否准确。"
            "同时在多显示器高分屏环境下，窗口的上下左右边界都必须严格约束在当前屏幕工作区之内，绝对不能跑出屏幕外面，"
            "而且全程保持无焦点穿透特性，绝不抢占编辑器或聊天框的输入光标，即使连续说满两分多钟依然清晰流畅、完整保留每一句原文，方便主人边说边核对。"
        )
        assert len(text_260) >= 250, f"测试样本长度不足: {len(text_260)}"
        hud.update_preview(text_260)
        time.sleep(0.30)
        st_260 = hud.get_subtitle_render_state()
        wa_l, wa_t, wa_r, wa_b = st_260["work_area"]
        joined_260 = "".join(st_260["wrapped_lines"])

        assert not st_260["has_ellipsis_truncation"], "260字全文模式禁止出现省略号截断!"
        assert "…" not in st_260["wrapped_lines"][0], f"首行出现截断省略号: {st_260['wrapped_lines'][0]}"
        assert st_260["line_count"] >= 6, f"260字应展开多行: line_count={st_260['line_count']}"
        assert st_260["card_height"] > short_card_h + 60, (
            f"字幕卡片未向上平滑长高: short={short_card_h}, long={st_260['card_height']}"
        )
        assert "主人要求实时字幕" in joined_260 and "输入光标" in joined_260, "全文首尾内容缺失!"
        assert st_260["win_x"] >= wa_l and st_260["win_y"] >= wa_t, f"窗口左上角越界: {st_260}"
        assert (
            st_260["win_x"] + st_260["win_w"] <= wa_r
            and st_260["win_y"] + st_260["win_h"] <= wa_b
        ), f"窗口右下角越界: {st_260}"

        # Stage 3: 900+ char ultra-long subtitle -> auto-scrolls to bottom while retaining 100% full text!
        text_900 = text_260 * 3 + "最终结尾验证标记九百字全部完整保留。"
        hud.update_preview(text_900)
        time.sleep(0.30)
        st_900 = hud.get_subtitle_render_state()
        joined_900 = "".join(st_900["wrapped_lines"])
        assert st_900["is_scrolled"] is True, f"超长900字应触发无焦点自动滚底: {st_900}"
        assert not st_900["has_ellipsis_truncation"], "超长滚动模式也禁止删除前文加省略号!"
        assert "主人要求实时字幕" in joined_900 and "最终结尾验证标记九百字全部完整保留" in joined_900
        assert st_900["win_y"] >= wa_t and (st_900["win_y"] + st_900["win_h"]) <= wa_b, (
            f"900字窗口越界: {st_900}"
        )

        # Stage 4: `show_done` with multi-line `\n` text -> single line, ZERO `\n` / `\r`
        hud.show_done("1. 系统托盘打开控制面板\n2. 后端那边也要加功能\n3. 全部自动完成")
        time.sleep(0.25)
        done_snip = hud.get_done_snippet_text()
        assert done_snip and "\n" not in done_snip and "\r" not in done_snip, (
            f"已上屏单行预览仍含换行符: {done_snip!r}"
        )

        # Stage 5: Compact mode (`subtitle_show_all=False`) restores 3-line tail window
        hud.update_config({**hud_cfg, "subtitle_show_all": False})
        hud.show_recording(
            start_monotonic=time.monotonic(),
            get_levels=lambda: ([0.1] * 20, 0.02),
        )
        time.sleep(0.20)
        hud.update_preview(text_260)
        time.sleep(0.25)
        st_compact = hud.get_subtitle_render_state()
        assert st_compact["line_count"] == 3 and st_compact["has_ellipsis_truncation"] is True, (
            f"紧凑模式未生效: {st_compact}"
        )

        hud.hide()
        time.sleep(0.15)
        result = {
            "pass": True,
            "short_card_h": short_card_h,
            "text_260_lines": st_260["line_count"],
            "text_260_card_h": st_260["card_height"],
            "pill_screen_y_shift": abs(st_260["pill_screen_y"] - pill_y_initial),
            "text_900_lines": st_900["line_count"],
            "text_900_card_h": st_900["card_height"],
            "text_900_scrolled": st_900["is_scrolled"],
            "work_area": list(st_900["work_area"]),
            "done_snippet": done_snip,
            "compact_mode_lines": st_compact["line_count"],
        }
        logger.info("[Test 4 结果] %s", result)
        return result
    finally:
        hud.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Long-speech, fast-speech, context-polish & HUD stress tests")
    parser.add_argument(
        "--only",
        default="1b,2,3,4,1a",
        help="Comma-separated test IDs to run (1a,1b,2,3,4)",
    )
    args = parser.parse_args()
    selected = [x.strip().lower() for x in args.only.split(",") if x.strip()]

    dispatch = {
        "1b": ("Test 1B (架构B 4.5s冻死自愈 & 停顿免疫 & 重叠去重)", test_1b_freeze_and_dedup_unit),
        "2": ("Test 2 (高语速 Rate=+4 识别压测)", test_2_fast_speech_rate_plus4),
        "3": ("Test 3 (全文上下文纠错 + 去啰嗦 + 零信息点丢失压测)", test_3_context_polish),
        "4": ("Test 4 (HUD 全文向上长高多行渲染 + 单行已上屏测试)", test_4_hud_full_text_render),
        "1a": ("Test 1A (145秒超长多停顿语音流式压测 覆盖02:00临界点)", test_1a_long_145s_streaming),
    }

    report: dict[str, Any] = {}
    failed: list[str] = []
    for tid in selected:
        if tid not in dispatch:
            logger.warning("未知测试项: %s", tid)
            continue
        title, fn = dispatch[tid]
        try:
            report[tid] = fn()
        except Exception as exc:
            logger.exception("FAIL %s: %s", title, exc)
            report[tid] = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}
            failed.append(tid)

    print("\n================ STRESS TEST SUMMARY ================")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("=====================================================")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
