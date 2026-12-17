"""Comprehensive unit, mock E2E & live Bailian stress tests for real-time context-aware retroactive polish."""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_CONFIG, load_config
from src.dashscope_live import (
    DashScopeLiveEngine,
    compose_live_polished_subtitle,
    resolve_dashscope_api_key,
)
from src.polisher import polish_full_transcript

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("test_realtime_context_polish")


def _make_speech_pcm16(duration_sec: float = 0.8, rms_target: float = 0.008, sr: int = 16000) -> bytes:
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * np.pi * 360.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 720.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1180.0 * t)
    )
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 3.5 * t)
    sig = (sig * env).astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(np.square(sig)))) + 1e-9
    sig = sig * (rms_target / cur_rms)
    return (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _synthesize_sapi_pcm16(text: str, rate: int = 0) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "tts.wav"
        text_path = Path(td) / "input.txt"
        text_path.write_text(text, encoding="utf-8")
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Name -like '*Huihui*' } | Select-Object -First 1; "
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
            pcm = wf.readframes(wf.getnframes())

    arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    if rms > 1e-4:
        arr = np.clip(arr * min(4.0, 0.12 / rms), -0.95, 0.95)
    return (arr * 32767.0).astype("<i2").tobytes()


def _silence_pcm16(sec: float) -> bytes:
    return b"\x00\x00" * int(round(sec * 16000))


# ---------------------------------------------------------------------------
# Group 1: Unit tests for compose_live_polished_subtitle
# ---------------------------------------------------------------------------


def test_1_compose_live_polished_subtitle() -> None:
    logger.info("=== [Group 1] 实时字幕增量拼接与回改替换单元测试 ===")

    # 1. No polished text yet
    out = compose_live_polished_subtitle("把那个托班打开一下。", "", "", "就是桌面右下角")
    assert out == "把那个托班打开一下。就是桌面右下角", out

    # 2. Exact polished prefix + streaming interim
    out = compose_live_polished_subtitle(
        raw_committed_post="把那个托班打开一下。",
        polished_source="把那个托班打开一下。",
        polished_text="把那个托班打开一下。",
        active_interim="就是桌面右下角系统那个",
    )
    assert out == "把那个托班打开一下。就是桌面右下角系统那个", out

    # 3. Newly completed segment before async polish returns -> clean prefix + unpolished delta
    out = compose_live_polished_subtitle(
        raw_committed_post="把那个托班打开一下。就是桌面右下角系统那个图标。",
        polished_source="把那个托班打开一下。",
        polished_text="把那个托班打开一下。",
        active_interim="",
    )
    assert out == "把那个托班打开一下。就是桌面右下角系统那个图标。", out

    # 4. Async context-aware polish finishes and retroactively revises Segment 1!
    out = compose_live_polished_subtitle(
        raw_committed_post="把那个托班打开一下。就是桌面右下角系统那个图标。",
        polished_source="把那个托班打开一下。就是桌面右下角系统那个图标。",
        polished_text="把那个托盘打开一下，就是桌面右下角系统那个图标。",
        active_interim="顺便看一下设置",
    )
    assert out == "把那个托盘打开一下，就是桌面右下角系统那个图标。顺便看一下设置", out
    assert "托班" not in out and "托盘" in out

    # 5. Punctuation normalized at boundary between old polished_source and new raw_committed_post
    out = compose_live_polished_subtitle(
        raw_committed_post="明天上午十点开会，不对，改成下午三点半。",
        polished_source="明天上午十点开会。",
        polished_text="明天上午十点开会。",
        active_interim="",
    )
    assert "不对，改成下午三点半。" in out and out.startswith("明天上午十点开会。"), out

    logger.info("OK [Group 1]: compose_live_polished_subtitle 全部 5 项边界通过！")


# ---------------------------------------------------------------------------
# Group 2: Mock Multi-Segment E2E (Retroactive HUD Revision + 0ms Fast Reuse)
# ---------------------------------------------------------------------------


class _MockContextPolishServer:
    def __init__(self, delay_sec: float = 0.04) -> None:
        self.delay_sec = delay_sec
        self.calls: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                user_msg = payload["messages"][-1]["content"]
                outer.calls.append(payload)
                if outer.delay_sec > 0:
                    time.sleep(outer.delay_sec)

                # Simulate context-aware retroactive revision:
                if "桌面右下角" in user_msg:
                    reply = "你帮我把那个托盘打开一下，就是桌面右下角系统那个图标，顺便看一下里面的设置。"
                elif "托班" in user_msg:
                    reply = "你帮我把那个托班打开一下。"
                else:
                    reply = "通用润色结果。"

                body = json.dumps(
                    {"choices": [{"message": {"content": reply}}]},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/compatible-mode/v1"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class _MockMultiTurnWS:
    def __init__(self) -> None:
        self.port = 0
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop_fut: asyncio.Future[Any] | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())

    async def _handler(self, ws: Any) -> None:
        await ws.send(json.dumps({"type": "session.created", "session": {"id": "sess_multi"}}))
        chunks = 0
        async for raw in ws:
            ev = json.loads(raw)
            etype = ev.get("type", "")
            if etype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": ev.get("session", {})}))
            elif etype == "input_audio_buffer.append":
                chunks += 1
                if chunks == 2:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "嗯，你帮我把那个托班打开一下。",
                            }
                        )
                    )
                elif chunks == 6:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.text",
                                "text": "呃，就是桌面右下角系统那个",
                                "stash": "",
                            }
                        )
                    )
                elif chunks == 9:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "呃，就是桌面右下角系统那个图标，顺便看一下里面的设置。",
                            }
                        )
                    )
            elif etype == "session.finish":
                await ws.send(json.dumps({"type": "session.finished"}))
                break

    async def _serve(self) -> None:
        self._stop_fut = self._loop.create_future()
        async with websockets.serve(self._handler, "127.0.0.1", 0) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._ready.set()
            await self._stop_fut

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/api-ws/v1/realtime"

    def close(self) -> None:
        if self._stop_fut is not None and not self._stop_fut.done():
            self._loop.call_soon_threadsafe(self._stop_fut.set_result, None)
        self._thread.join(timeout=2.0)


def test_2_mock_live_retroactive_and_fast_reuse() -> None:
    logger.info("=== [Group 2] 模拟多分句实时前后文回改 + 停录 0ms 复用校验 (死代理隔离) ===")
    orig_https = os.environ.get("HTTPS_PROXY")
    orig_http = os.environ.get("HTTP_PROXY")
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:1"
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"

    ws_srv = _MockMultiTurnWS()
    pol_srv = _MockContextPolishServer(delay_sec=0.04)
    try:
        cfg = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-live-polish-1234567890",
            "model": "qwen3-asr-flash-realtime",
            "ws_url": ws_srv.url,
            "polish_base_url": pol_srv.base_url,
            "dashscope_polish_enabled": True,
            "realtime_polish_enabled": True,
            "polish_model": "qwen-flash",
            "polish_timeout_sec": 1.8,
            "client_vad_enabled": False,
        }
        eng = DashScopeLiveEngine(cfg)
        try:
            subs: list[str] = []
            sid = eng.start_session(on_subtitle=subs.append)
            pcm_chunk = _make_speech_pcm16(0.1, rms_target=0.02)
            for i in range(12):
                eng.push_pcm(sid, pcm_chunk, rms=0.02)
                time.sleep(0.06)

            # Wait briefly so Segment 2 async retroactive polish completes BEFORE stop!
            time.sleep(0.25)

            assert len(pol_srv.calls) == 2, f"期望录音中触发 2 次增量润色，实际: {len(pol_srv.calls)}"
            # Verify HUD received retroactively revised text BEFORE stop_recording was called!
            assert any("托班" in s for s in subs), f"应先显示第1句原始识别: {subs}"
            assert subs[-1] == "你帮我把那个托盘打开一下，就是桌面右下角系统那个图标，顺便看一下里面的设置。", (
                f"停录前 HUD 应已被实时回改为托盘: {subs}"
            )

            res = eng.finish_session(sid)
            assert res.ok, res
            assert res.was_polished is True
            assert res.text == "你帮我把那个托盘打开一下，就是桌面右下角系统那个图标，顺便看一下里面的设置。", res.text
            # Crucial: 0 extra HTTP call on stop because live polish already covered exact final transcript!
            assert len(pol_srv.calls) == 2, f"停录复用不应再发第3次重复 HTTP 请求，实际: {len(pol_srv.calls)}"
            assert res.polish_ms < 20.0, f"停录复用耗时应近 0ms，实际: {res.polish_ms:.1f}ms"
            logger.info(
                "OK [Group 2]: 录音中 HUD 实时把『托班』回改为『托盘』，停录 0ms 零重复请求秒出 (total=%.0fms)！",
                res.stop_to_final_ms,
            )
        finally:
            eng.close()
    finally:
        ws_srv.close()
        pol_srv.close()
        if orig_https is None:
            os.environ.pop("HTTPS_PROXY", None)
        else:
            os.environ["HTTPS_PROXY"] = orig_https
        if orig_http is None:
            os.environ.pop("HTTP_PROXY", None)
        else:
            os.environ["HTTP_PROXY"] = orig_http


# ---------------------------------------------------------------------------
# Group 3: Live Bailian qwen-flash Direct Corpus & Boundary Matrix (Dead Proxy)
# ---------------------------------------------------------------------------


def _load_test_config() -> tuple[dict[str, Any], Path | None]:
    local_cfg = PROJECT_ROOT / "config.json"
    cfg_path = local_cfg if local_cfg.is_file() else None
    if cfg_path is not None:
        return load_config(cfg_path), cfg_path
    return copy.deepcopy(DEFAULT_CONFIG), None


def test_3_live_bailian_corpus_matrix() -> dict[str, Any]:
    logger.info("=== [Group 3] 百炼 qwen-flash 国内直连真实语料压测 (老板原句 + 前后文回改 + 改口 + 术语 + 总结) ===")
    cfg, cfg_path = _load_test_config()
    ds_key, ds_src = resolve_dashscope_api_key(cfg["dashscope"], config_path=cfg_path)
    assert ds_key, f"未检测到有效百炼 API Key (source={ds_src})"

    orig_https = os.environ.get("HTTPS_PROXY")
    orig_http = os.environ.get("HTTP_PROXY")
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:1"
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"
    results: dict[str, Any] = {}
    try:
        ds_cfg = copy.deepcopy(cfg)
        ds_cfg["mode"] = "dashscope_live"
        ds_cfg["polish"]["level"] = "light"
        ds_cfg["polish"]["voice_summary_enabled"] = True

        # 3.1 Boss 21:55 original utterance
        boss_2155 = (
            "现在这个语音是不是没有实时润色的功能啊？就是去除一些口气啊。"
            "还有一些这种口气的过程，好像就是直接把语音转成文字一样。用国产大模型可以加这个功能吗？"
        )
        r1 = polish_full_transcript(boss_2155, ds_cfg, engine_mode="dashscope_live")
        logger.info("[3.1 老板21:55原句] %.0fms -> %s", r1.elapsed_ms, r1.text)
        assert r1.was_polished and not r1.was_summarized
        assert "口癖" in r1.text and "口气" not in r1.text, f"未纠正 口气->口癖: {r1.text}"
        assert "功能啊" not in r1.text and "口癖啊" not in r1.text, f"未清除句末口癖 啊: {r1.text}"
        assert "国产大模型" in r1.text
        results["boss_2155"] = {"ms": round(r1.elapsed_ms, 1), "out": r1.text}

        # 3.2 Boss 21:56 original utterance (broken punctuation inside word 改。动。)
        boss_2156 = (
            "还是想的是，这个语音输入能够根据前后文来自己润色，"
            "比如说我前面说了一些东西，他也可以自己去改。动。"
        )
        r2 = polish_full_transcript(boss_2156, ds_cfg, engine_mode="dashscope_live")
        logger.info("[3.2 老板21:56原句] %.0fms -> %s", r2.elapsed_ms, r2.text)
        assert r2.was_polished and not r2.was_summarized
        assert "改动" in r2.text and "改。动" not in r2.text, f"未修复错断词 改。动。->改动: {r2.text}"
        results["boss_2156"] = {"ms": round(r2.elapsed_ms, 1), "out": r2.text}

        # 3.3 Retroactive context homophone fix (托班 -> 托盘 from later context)
        retro_tuopan = "嗯，你帮我把那个托班打开一下，呃，就是桌面右下角系统那个图标，顺便看一下里面的设置。"
        r3 = polish_full_transcript(retro_tuopan, ds_cfg, engine_mode="dashscope_live")
        logger.info("[3.3 后文回改托班->托盘] %.0fms -> %s", r3.elapsed_ms, r3.text)
        assert r3.was_polished and not r3.was_summarized
        assert "托盘" in r3.text and "托班" not in r3.text, f"未回改 托班->托盘: {r3.text}"
        assert "嗯" not in r3.text and "呃" not in r3.text, f"口癖残留: {r3.text}"
        assert "设置" in r3.text
        results["retro_tuopan"] = {"ms": round(r3.elapsed_ms, 1), "out": r3.text}

        # 3.4 Mid-sentence self-correction (preserving all valid details)
        self_corr = "那个明天上午十点开会，不对，改成下午三点半吧，然后把会议室也订好。"
        r4 = polish_full_transcript(self_corr, ds_cfg, engine_mode="dashscope_live")
        logger.info("[3.4 中途改口落实] %.0fms -> %s", r4.elapsed_ms, r4.text)
        assert r4.was_polished and not r4.was_summarized
        assert "下午三点半" in r4.text and "会议室" in r4.text, f"丢失关键细节: {r4.text}"
        assert "上午十点" not in r4.text and "不对" not in r4.text, f"未清理作废前半句: {r4.text}"
        results["self_correction"] = {"ms": round(r4.elapsed_ms, 1), "out": r4.text}

        # 3.5 Heavy stutter + 拍森->Python
        heavy_stutter = (
            "呃嗯，我我想说的就是那个，这个这个语音输入啊，然后就是说，"
            "它在用的时候呢，有时候呃会把那个拍森脚本的名字给听错了，能不能改准确一点啊？"
        )
        r5 = polish_full_transcript(heavy_stutter, ds_cfg, engine_mode="dashscope_live")
        logger.info("[3.5 重度口癖结巴+拍森->Python] %.0fms -> %s", r5.elapsed_ms, r5.text)
        assert r5.was_polished and not r5.was_summarized
        assert "Python" in r5.text, f"未纠正 拍森->Python: {r5.text}"
        assert "我我想" not in r5.text and "这个这个" not in r5.text and "呃" not in r5.text, r5.text
        results["heavy_stutter"] = {"ms": round(r5.elapsed_ms, 1), "out": r5.text}

        # 3.6 Technical terms & code identifiers anti-corruption
        tech_text = (
            "嗯检查一下 src/dashscope_live.py 里面的 httpx.AsyncClient，"
            "必须保持 proxy=None 和 trust_env=False，另外 SessionId 要等于 1，不能进 JobObject。"
        )
        r6 = polish_full_transcript(tech_text, ds_cfg, engine_mode="dashscope_live")
        logger.info("[3.6 技术术语与代码防误改] %.0fms -> %s", r6.elapsed_ms, r6.text)
        assert r6.was_polished and not r6.was_summarized
        for tok in ("src/dashscope_live.py", "httpx.AsyncClient", "proxy=None", "trust_env=False", "SessionId", "JobObject"):
            assert tok in r6.text, f"技术词汇被误改 ({tok}): {r6.text}"
        results["tech_preserve"] = {"ms": round(r6.elapsed_ms, 1), "out": r6.text}

        # 3.7 Trailing summary compatibility (detailed structured summary MUST NOT regress)
        summary_input = (
            "嗯那个，今天下午开会主要有三件事，第一技术部小王周五前修好订单支付超时的问题，"
            "超时阈值改成 2.2 秒，最多重试 2 次；第二市场部小李明天上午把海报初稿发群里；"
            "第三运营下周一前把第三季度预算明细交张总签字。把这段话总结一下。"
        )
        r7 = polish_full_transcript(summary_input, ds_cfg, engine_mode="dashscope_live")
        logger.info("[3.7 句尾详细总结兼容] %.0fms, summarized=%s -> %s", r7.elapsed_ms, r7.was_summarized, r7.text)
        assert r7.was_polished and r7.was_summarized is True, f"句尾总结回归: {r7}"
        for tok in ("小王", "2.2", "小李", "张总"):
            assert tok in r7.text, f"总结丢失关键细节 ({tok}): {r7.text}"
        assert "把这段话总结一下" not in r7.text, f"触发指令未剥离: {r7.text}"
        results["trailing_summary"] = {"ms": round(r7.elapsed_ms, 1), "out": r7.text}

        logger.info("OK [Group 3]: 全部 7 类百炼直连真实语料压测 100%% 通过！")
        return results
    finally:
        if orig_https is None:
            os.environ.pop("HTTPS_PROXY", None)
        else:
            os.environ["HTTPS_PROXY"] = orig_https
        if orig_http is None:
            os.environ.pop("HTTP_PROXY", None)
        else:
            os.environ["HTTP_PROXY"] = orig_http


# ---------------------------------------------------------------------------
# Group 4: Live End-to-End Streaming (Real qwen3-asr-flash-realtime + Live qwen-flash)
# ---------------------------------------------------------------------------


def test_4_live_e2e_streaming_realtime_polish() -> dict[str, Any]:
    logger.info("=== [Group 4] 真机百炼流式端到端压测 (实时分句润色 + HUD 刷新 + 停录极速收尾) ===")
    cfg, cfg_path = _load_test_config()
    ds_key, _ = resolve_dashscope_api_key(cfg["dashscope"], config_path=cfg_path)
    assert ds_key

    orig_https = os.environ.get("HTTPS_PROXY")
    orig_http = os.environ.get("HTTP_PROXY")
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:1"
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"
    try:
        # Two-sentence speech separated by a 1.3s natural pause so server_vad commits Segment 1
        # mid-recording and triggers REAL background qwen-flash incremental polish while still speaking!
        seg1 = _synthesize_sapi_pcm16("嗯，明天上午十点开会，不对，改成下午三点半吧。")
        pause = _silence_pcm16(1.3)
        seg2 = _synthesize_sapi_pcm16("然后把三号会议室也订好，记得通知技术部小王。")
        tail_pause = _silence_pcm16(1.1)
        full_pcm = seg1 + pause + seg2 + tail_pause

        eng = DashScopeLiveEngine(cfg["dashscope"], config_path=cfg_path)
        try:
            subs: list[tuple[float, str]] = []
            t_start = time.perf_counter()
            sid = eng.start_session(on_subtitle=lambda s: subs.append((time.perf_counter() - t_start, s)))
            assert sid > 0

            for idx, off in enumerate(range(0, len(full_pcm), 3200), start=1):
                chunk = full_pcm[off : off + 3200]
                arr = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
                eng.push_pcm(sid, chunk, rms=rms)
                sleep_s = (t_start + idx * 0.1) - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)

            res = eng.finish_session(sid)
            logger.info(
                "[Group 4 真机流式] ok=%s, engine=%s, stop_to_final=%.0fms, polish_ms=%.0fms, subs=%d\n  FINAL: %s",
                res.ok,
                res.engine,
                res.stop_to_final_ms,
                res.polish_ms,
                len(subs),
                res.text,
            )
            assert res.ok and res.text, res
            assert res.was_polished is True, res
            assert "下午" in res.text and ("三点半" in res.text or "3点半" in res.text or "3:30" in res.text), res.text
            assert "上午十点" not in res.text and "上午10点" not in res.text, f"改口未清理: {res.text}"
            assert "会议室" in res.text and "小王" in res.text, res.text
            assert len(subs) >= 2, f"实时字幕过少: {subs}"
            logger.info("OK [Group 4]: 真机百炼流式 + 实时分句润色 + 改口清理全链路通过！")
            return {
                "stop_to_final_ms": round(res.stop_to_final_ms, 1),
                "polish_ms": round(res.polish_ms, 1),
                "subtitles": len(subs),
                "final_text": res.text,
            }
        finally:
            eng.close()
    finally:
        if orig_https is None:
            os.environ.pop("HTTPS_PROXY", None)
        else:
            os.environ["HTTPS_PROXY"] = orig_https
        if orig_http is None:
            os.environ.pop("HTTP_PROXY", None)
        else:
            os.environ["HTTP_PROXY"] = orig_http


def main() -> int:
    test_1_compose_live_polished_subtitle()
    test_2_mock_live_retroactive_and_fast_reuse()
    g3 = test_3_live_bailian_corpus_matrix()
    g4 = test_4_live_e2e_streaming_realtime_polish()
    print("\n=== SUMMARY ===")
    print(json.dumps({"group3": g3, "group4": g4}, ensure_ascii=False, indent=2))
    print("\nALL REALTIME CONTEXT POLISH TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
