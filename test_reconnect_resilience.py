"""Resilience, reconnect, keepalive, max_duration, live-polish locking & self-correction test suite.

Covers all 4 engine-side fixes from the 22:24 video diagnostic report:
1. [P0-1] 22:24 incident replay: InternalError -> rollover #1 -> InternalError -> rollover #2
   -> InternalError -> rollover #3 (clears done_event, receiver stays alive, throttled replay,
   0 lost tail sentences), plus unexpected EOF & Inference `task-failed` recovery.
2. [P0-2] High rollover cap (>2), consecutive failure backoff -> `disconnected` status,
   long-silence keepalive frames (SpeechBandVADGate + DashScopeLiveEngine),
   proactive long-recording segment relay, and AudioRecorder `max_duration_sec` rolling protection.
3. [P0-3] Terminal `disconnected`/`error` status emission, active_interim preserved on failed
   reconnect, and 0.8s safety lookback on `completed` with overlap deduplication.
4. [P1-2] Live incremental polish 2-3 sentence sliding window (earlier sentences locked, zero
   synonym oscillation), oral self-correction/deletion ("不是/去掉/删掉/不要了") validation pass,
   and live Bailian direct (`trust_env=False, proxy=None`) verification with dead proxy injected.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import logging
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio import AudioRecorder, SpeechBandVADGate
from src.config import DEFAULT_CONFIG, load_config
from src.dashscope_live import (
    COMPLETED_LOOKBACK_SAFETY_BYTES,
    DashScopeLiveEngine,
    resolve_dashscope_api_key,
)
from src.polisher import (
    _SELF_CORRECTION_RE,
    _validate_polished_output,
    polish_full_transcript,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("test_reconnect_resilience")

def _load_readonly_real_config() -> tuple[dict[str, Any], Path | None]:
    """Load real DashScope config read-only without creating or mutating local config.json."""
    local_cfg = PROJECT_ROOT / "config.json"
    if local_cfg.is_file():
        cfg = load_config(local_cfg)
        k, _ = resolve_dashscope_api_key(cfg.get("dashscope"), config_path=local_cfg)
        if k:
            return cfg, local_cfg
    return copy.deepcopy(DEFAULT_CONFIG), None


def _make_speech_pcm16(duration_sec: float = 0.1, rms_target: float = 0.02, sr: int = 16000) -> bytes:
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


# ---------------------------------------------------------------------------
# Mock WebSocket Servers for Deterministic Resilience Scenarios
# ---------------------------------------------------------------------------


class _Incident2224RealtimeServer:
    """Replays the 22:24 incident: 3 consecutive InternalErrors across 4 WS connections."""

    def __init__(self) -> None:
        self.port = 0
        self.conn_count = 0
        self.conn_chunk_timestamps: dict[int, list[float]] = {}
        self.conn_chunks_received: dict[int, int] = {}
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
        self.conn_count += 1
        cid = self.conn_count
        self.conn_chunk_timestamps[cid] = []
        self.conn_chunks_received[cid] = 0
        await ws.send(json.dumps({"type": "session.created", "session": {"id": f"sess_{cid}"}}))

        async for raw in ws:
            ev = json.loads(raw)
            etype = ev.get("type", "")
            if etype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": ev.get("session", {})}))
            elif etype == "input_audio_buffer.append":
                self.conn_chunks_received[cid] += 1
                self.conn_chunk_timestamps[cid].append(time.monotonic())
                cnt = self.conn_chunks_received[cid]

                if cid == 1:
                    if cnt == 3:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": "第一句已经正常上屏。",
                                }
                            )
                        )
                    elif cnt == 5:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.text",
                                    "text": "第二句刚说到一半",
                                    "stash": "",
                                }
                            )
                        )
                    elif cnt == 8:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "error": {
                                        "code": "InternalError",
                                        "message": "Simulated Bailian InternalError #1",
                                    },
                                }
                            )
                        )
                        await ws.close(code=1011, reason="InternalError #1")
                        return
                elif cid == 2:
                    if cnt == 4:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": "第二句刚说到一半也完整接上了。",
                                }
                            )
                        )
                    elif cnt == 6:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.text",
                                    "text": "第三句未定稿尾句",
                                    "stash": "",
                                }
                            )
                        )
                    elif cnt == 8:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "error": {
                                        "code": "InternalError",
                                        "message": "Simulated Bailian InternalError #2",
                                    },
                                }
                            )
                        )
                        await ws.close(code=1011, reason="InternalError #2")
                        return
                elif cid == 3:
                    if cnt == 4:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": "第三句未定稿尾句突破旧上限。",
                                }
                            )
                        )
                    elif cnt == 6:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.text",
                                    "text": "第四句继续说话",
                                    "stash": "",
                                }
                            )
                        )
                    elif cnt == 8:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "error": {
                                        "code": "InternalError",
                                        "message": "Simulated Bailian InternalError #3",
                                    },
                                }
                            )
                        )
                        await ws.close(code=1011, reason="InternalError #3")
                        return
                elif cid == 4:
                    if cnt == 4:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.text",
                                    "text": "第四句继续说话并且完美恢复",
                                    "stash": "",
                                }
                            )
                        )
            elif etype == "session.finish":
                if cid == 4:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "第四句继续说话并且完美恢复。",
                            }
                        )
                    )
                await ws.send(json.dumps({"type": "session.finished"}))
                return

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


class _FailAfterFirstConnServer:
    """Accepts Conn #1, emits text + interim, injects InternalError, then fails all reconnects."""

    def __init__(self, *, auth_fail_on_conn1: bool = False) -> None:
        self.port = 0
        self.conn_count = 0
        self.auth_fail_on_conn1 = auth_fail_on_conn1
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
        self.conn_count += 1
        cid = self.conn_count
        if cid >= 2:
            # Reject reconnect immediately during handshake!
            await ws.close(code=1011, reason="Simulated permanent outage")
            return

        await ws.send(json.dumps({"type": "session.created", "session": {"id": "sess_fail_1"}}))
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
                                "transcript": "断连前第一句已定稿。",
                            }
                        )
                    )
                elif chunks == 4:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.text",
                                "text": "断连前未定稿尾句绝不能丢",
                                "stash": "",
                            }
                        )
                    )
                elif chunks == 6:
                    if self.auth_fail_on_conn1:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "error": {
                                        "code": "InvalidApiKey",
                                        "message": "Invalid API-key provided.",
                                    },
                                }
                            )
                        )
                    else:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "error": {
                                        "code": "InternalError",
                                        "message": "Server outage",
                                    },
                                }
                            )
                        )
                    await ws.close(code=1011, reason="outage")
                    return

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


class _EofAndKeepaliveServer:
    """Supports natural EOF recovery, silence keepalive counting, and proactive relay verification."""

    def __init__(self, *, mode: str = "eof", protocol: str = "realtime") -> None:
        self.mode = mode  # "eof" | "keepalive" | "proactive" | "inference_fail"
        self.protocol = protocol
        self.port = 0
        self.conn_count = 0
        self.zero_frames_received = 0
        self.total_frames_received = 0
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
        self.conn_count += 1
        cid = self.conn_count

        if self.protocol == "inference":
            task_id = ""
            chunks = 0
            async for raw in ws:
                if isinstance(raw, (bytes, bytearray)):
                    chunks += 1
                    self.total_frames_received += 1
                    if cid == 1 and chunks == 3:
                        await ws.send(
                            json.dumps(
                                {
                                    "header": {"event": "result-generated", "task_id": task_id},
                                    "payload": {
                                        "output": {
                                            "sentence": {
                                                "text": "推理协议第一段",
                                                "sentence_end": False,
                                            }
                                        }
                                    },
                                }
                            )
                        )
                    elif cid == 1 and chunks == 5:
                        await ws.send(
                            json.dumps(
                                {
                                    "header": {
                                        "event": "task-failed",
                                        "task_id": task_id,
                                        "error_code": "InternalError",
                                        "error_message": "transient inference failure",
                                    }
                                }
                            )
                        )
                        await ws.close(code=1011)
                        return
                    continue

                ev = json.loads(raw)
                action = ev.get("header", {}).get("action", "")
                if action == "run-task":
                    task_id = ev["header"]["task_id"]
                    await ws.send(json.dumps({"header": {"event": "task-started", "task_id": task_id}}))
                elif action == "finish-task":
                    await ws.send(
                        json.dumps(
                            {
                                "header": {"event": "result-generated", "task_id": task_id},
                                "payload": {
                                    "output": {
                                        "sentence": {
                                            "text": "推理协议第一段重连后完整收尾。",
                                            "sentence_end": True,
                                        }
                                    }
                                },
                            }
                        )
                    )
                    await ws.send(json.dumps({"header": {"event": "task-finished", "task_id": task_id}}))
                    return
            return

        await ws.send(json.dumps({"type": "session.created", "session": {"id": f"sess_{self.mode}_{cid}"}}))
        chunks = 0
        async for raw in ws:
            ev = json.loads(raw)
            etype = ev.get("type", "")
            if etype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": ev.get("session", {})}))
            elif etype == "input_audio_buffer.append":
                pcm = base64.b64decode(ev.get("audio", ""))
                self.total_frames_received += 1
                if pcm and all(b == 0 for b in pcm):
                    self.zero_frames_received += 1
                chunks += 1
                if self.mode == "eof":
                    if cid == 1 and chunks == 3:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.text",
                                    "text": "自然EOF前的话",
                                    "stash": "",
                                }
                            )
                        )
                    elif cid == 1 and chunks == 5:
                        # Clean EOF close (code 1000) without session.finished!
                        await ws.close(code=1000, reason="idle close")
                        return
                    elif cid == 2 and chunks == 3:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": "自然EOF前的话重连后继续识别。",
                                }
                            )
                        )
                elif self.mode == "proactive":
                    if cid == 1 and chunks == 3:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": "分段接力前第一段。",
                                }
                            )
                        )
                    elif cid == 2 and chunks == 2:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.completed",
                                    "transcript": "分段接力后第二段。",
                                }
                            )
                        )
            elif etype == "session.finish":
                if self.mode == "keepalive":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "静音保活测试完成。",
                            }
                        )
                    )
                await ws.send(json.dumps({"type": "session.finished"}))
                return

    async def _serve(self) -> None:
        self._stop_fut = self._loop.create_future()
        async with websockets.serve(self._handler, "127.0.0.1", 0) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._ready.set()
            await self._stop_fut

    @property
    def url(self) -> str:
        path = "/api-ws/v1/realtime" if self.protocol == "realtime" else "/api-ws/v1/inference"
        return f"ws://127.0.0.1:{self.port}{path}"

    def close(self) -> None:
        if self._stop_fut is not None and not self._stop_fut.done():
            self._loop.call_soon_threadsafe(self._stop_fut.set_result, None)
        self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Test 1: 22:24 Incident Replay (3 consecutive InternalErrors -> 3 rollovers)
# ---------------------------------------------------------------------------


def test_1_incident_2224_multi_rollover_resilience() -> None:
    logger.info("=== [Test 1] 模拟 22:24 事故: InternalError x3 -> Rollover #1/#2/#3 全链路自愈 ===")
    srv = _Incident2224RealtimeServer()
    try:
        cfg = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-resilience-1234567890",
            "model": "qwen3-asr-flash-realtime",
            "ws_url": srv.url,
            "dashscope_polish_enabled": False,
            "client_vad_enabled": False,
            "max_rollovers": 12,
            "max_consecutive_rollover_failures": 3,
            "replay_batch_size": 2,
            "replay_batch_sleep_sec": 0.015,
        }
        eng = DashScopeLiveEngine(cfg)
        try:
            subs: list[str] = []
            statuses: list[str] = []
            sid = eng.start_session(on_subtitle=subs.append, on_status=statuses.append)
            assert sid > 0

            pcm_chunk = _make_speech_pcm16(0.1, rms_target=0.025)

            # Wait until initial WS is connected
            for _ in range(40):
                if "connected" in statuses:
                    break
                time.sleep(0.02)

            # Stream chunks continuously across 3 InternalErrors -> 4 connections
            done_event_snapshots: list[tuple[int, bool, bool]] = []
            for i in range(42):
                eng.push_pcm(sid, pcm_chunk, rms=0.025)
                time.sleep(0.05)
                if eng._active is not None and eng._active.rollover_count >= 1:
                    st = eng._active
                    recv_alive = st.receiver_task is not None and not st.receiver_task.done()
                    done_event_snapshots.append((st.rollover_count, st.done_event.is_set(), recv_alive))
                if srv.conn_count >= 4 and srv.conn_chunks_received.get(4, 0) >= 5:
                    break

            assert srv.conn_count == 4, f"应经历 4 个 WS 连接 (初始 + 3次重连)，实际: {srv.conn_count}"
            assert eng._active is not None
            assert not eng._active.done_event.is_set(), "重连后 done_event 必须已清零！"
            assert eng._active.receiver_task is not None and not eng._active.receiver_task.done(), (
                "重连后新 _receiver_loop 协程必须持续存活，绝不能秒退自杀！"
            )
            assert any(rc >= 1 and (not de) and alive for rc, de, alive in done_event_snapshots), (
                f"重连期间未观测到健康的 receiver 状态: {done_event_snapshots[:10]}"
            )

            # Verify 0.8s safety lookback retained recent_chunks even after completed events
            assert eng._active.committed_pcm_offset <= max(
                0, eng._active.pcm_total_bytes - COMPLETED_LOOKBACK_SAFETY_BYTES + 6400
            )

            res = eng.finish_session(sid)
            logger.info(
                "[Test 1] ok=%s, rollovers=%d, conns=%d, statuses=%s\n  TEXT: %s",
                res.ok,
                res.rollover_count,
                srv.conn_count,
                statuses,
                res.text,
            )
            assert res.ok, res
            assert res.rollover_count == 3, f"应成功完成 3 次重连 (解除2次硬上限)，实际: {res.rollover_count}"
            for expected in (
                "第一句已经正常上屏",
                "第二句刚说到一半也完整接上了",
                "第三句未定稿尾句突破旧上限",
                "第四句继续说话并且完美恢复",
            ):
                assert expected in res.text, f"尾句或中间句丢失 ({expected}): {res.text}"
            # Verify no duplicated sentences
            assert res.text.count("第二句刚说到一半") == 1, f"重连回放产生重复: {res.text}"
            assert res.text.count("第三句未定稿尾句") == 1, f"重连回放产生重复: {res.text}"
            assert "disconnected" not in statuses, f"自愈成功不应发出 disconnected: {statuses}"
            assert statuses.count("reconnecting") >= 3, statuses
            logger.info("OK [Test 1]: 22:24 事故 3 连 InternalError 全部无感自愈、0 丢句、0 假死！")
        finally:
            eng.close()
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# Test 2: Natural EOF Recovery & Inference `task-failed` Recovery
# ---------------------------------------------------------------------------


def test_2_eof_and_inference_task_failed_recovery() -> None:
    logger.info("=== [Test 2] 非主动停止自然 EOF 自动恢复 + Inference task-failed 自动恢复 ===")
    # 2A. Realtime unexpected clean EOF
    eof_srv = _EofAndKeepaliveServer(mode="eof", protocol="realtime")
    try:
        cfg = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-eof-1234567890",
            "model": "qwen3-asr-flash-realtime",
            "ws_url": eof_srv.url,
            "dashscope_polish_enabled": False,
            "client_vad_enabled": False,
        }
        eng = DashScopeLiveEngine(cfg)
        try:
            sid = eng.start_session()
            pcm = _make_speech_pcm16(0.1, rms_target=0.02)
            for _ in range(16):
                eng.push_pcm(sid, pcm, rms=0.02)
                time.sleep(0.04)
            res = eng.finish_session(sid)
            assert res.ok and res.rollover_count >= 1, res
            assert eof_srv.conn_count >= 2, eof_srv.conn_count
            assert "自然EOF前的话重连后继续识别" in res.text, res.text
            assert res.text.count("自然EOF前的话") == 1, res.text
        finally:
            eng.close()
    finally:
        eof_srv.close()

    # 2B. Inference protocol recoverable `task-failed`
    inf_srv = _EofAndKeepaliveServer(mode="inference_fail", protocol="inference")
    try:
        cfg_inf = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-inf-1234567890",
            "model": "paraformer-realtime-v2",
            "ws_url": inf_srv.url,
            "dashscope_polish_enabled": False,
            "client_vad_enabled": False,
        }
        eng_inf = DashScopeLiveEngine(cfg_inf)
        try:
            sid = eng_inf.start_session()
            pcm = _make_speech_pcm16(0.1, rms_target=0.02)
            for _ in range(14):
                eng_inf.push_pcm(sid, pcm, rms=0.02)
                time.sleep(0.04)
            res = eng_inf.finish_session(sid)
            assert res.ok and res.rollover_count >= 1, res
            assert inf_srv.conn_count >= 2, inf_srv.conn_count
            assert "推理协议第一段重连后完整收尾" in res.text, res.text
        finally:
            eng_inf.close()
    finally:
        inf_srv.close()

    logger.info("OK [Test 2]: 自然 EOF 与 Inference task-failed 均成功自愈！")


# ---------------------------------------------------------------------------
# Test 3: Consecutive Failure Limit -> `disconnected` + Preserve Uncommitted Text + Auth `error`
# ---------------------------------------------------------------------------


def test_3_consecutive_failure_disconnected_and_text_preservation() -> None:
    logger.info("=== [Test 3] 超过连续失败上限发出 disconnected 状态 + 保留未定稿尾句 + 鉴权发 error ===")
    # 3A. Permanent outage -> 3 consecutive reconnect failures -> `disconnected` + 0 lost interim
    srv = _FailAfterFirstConnServer(auth_fail_on_conn1=False)
    try:
        cfg = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-outage-1234567890",
            "model": "qwen3-asr-flash-realtime",
            "ws_url": srv.url,
            "dashscope_polish_enabled": False,
            "client_vad_enabled": False,
            "max_consecutive_rollover_failures": 3,
            "rollover_retry_backoff_sec": 0.03,
        }
        eng = DashScopeLiveEngine(cfg)
        try:
            statuses: list[str] = []
            sid = eng.start_session(on_status=statuses.append)
            pcm = _make_speech_pcm16(0.1, rms_target=0.02)
            for _ in range(10):
                eng.push_pcm(sid, pcm, rms=0.02)
                time.sleep(0.04)

            # Wait for 3 backoff retries to finish and emit `disconnected`
            for _ in range(60):
                if "disconnected" in statuses:
                    break
                time.sleep(0.03)

            assert "disconnected" in statuses, f"超过连续失败上限必须发出 disconnected: {statuses}"
            assert eng._active is not None
            assert eng._active.consecutive_rollover_failures == 3, (
                eng._active.consecutive_rollover_failures
            )
            # Crucial [P0-3]: failed reconnect MUST NOT wipe active_interim or committed_final!
            assert eng._active.active_interim == "断连前未定稿尾句绝不能丢", eng._active.active_interim
            assert "断连前第一句已定稿" in eng._active.committed_final

            res = eng.finish_session(sid)
            assert res.ok, res
            assert "断连前第一句已定稿" in res.text, res.text
            assert "断连前未定稿尾句绝不能丢" in res.text, f"失败重连吞掉了未定稿尾句: {res.text}"
            logger.info("[Test 3A] statuses=%s | preserved text=%s", statuses, res.text)
        finally:
            eng.close()
    finally:
        srv.close()

    # 3B. Auth error -> emits `error` immediately without reconnect storm
    auth_srv = _FailAfterFirstConnServer(auth_fail_on_conn1=True)
    try:
        cfg_auth = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-bad-key-1234567890",
            "model": "qwen3-asr-flash-realtime",
            "ws_url": auth_srv.url,
            "dashscope_polish_enabled": False,
            "client_vad_enabled": False,
        }
        eng_auth = DashScopeLiveEngine(cfg_auth)
        try:
            auth_statuses: list[str] = []
            sid = eng_auth.start_session(on_status=auth_statuses.append)
            pcm = _make_speech_pcm16(0.1, rms_target=0.02)
            for _ in range(8):
                eng_auth.push_pcm(sid, pcm, rms=0.02)
                time.sleep(0.04)
            for _ in range(30):
                if "error" in auth_statuses:
                    break
                time.sleep(0.03)
            assert "error" in auth_statuses, f"鉴权错误应发出 error 状态: {auth_statuses}"
            assert auth_srv.conn_count == 1, f"鉴权错误不应盲目重连: conn_count={auth_srv.conn_count}"
            _ = eng_auth.finish_session(sid)
        finally:
            eng_auth.close()
    finally:
        auth_srv.close()

    logger.info("OK [Test 3]: disconnected/error 断连态透传与失败不丢句全部通过！")


# ---------------------------------------------------------------------------
# Test 4: Silence Keepalive & Proactive Long-Recording Segment Relay
# ---------------------------------------------------------------------------


def test_4_silence_keepalive_and_proactive_relay() -> None:
    logger.info("=== [Test 4] 长静音保活帧 + 长录音主动无感分段接力 ===")
    # 4A. SpeechBandVADGate periodic silence keepalive
    gate = SpeechBandVADGate(sample_rate=16000, chunk_ms=100, keepalive_interval_sec=0.5)
    zero_100ms = b"\x00" * 3200
    emitted_count = 0
    for _ in range(16):  # 1.6s of pure silence -> should emit 3 keepalive frames
        out = gate.process_chunk(zero_100ms)
        emitted_count += len(out)
        for pcm, rms, is_speech in out:
            assert not is_speech and rms == 0.0 and len(pcm) == len(zero_100ms)
    assert gate.keepalive_chunks_out == 3 and emitted_count == 3, (
        gate.keepalive_chunks_out,
        emitted_count,
    )
    assert gate.speech_chunks_out == 0

    # 4B. DashScopeLiveEngine sender_loop keepalive during idle_silent
    ka_srv = _EofAndKeepaliveServer(mode="keepalive", protocol="realtime")
    try:
        cfg_ka = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-keepalive-1234567890",
            "model": "qwen3-asr-flash-realtime",
            "ws_url": ka_srv.url,
            "dashscope_polish_enabled": False,
            "client_vad_enabled": True,
            "keepalive_interval_sec": 0.25,
            "segment_relay_sec": 100.0,
        }
        eng_ka = DashScopeLiveEngine(cfg_ka)
        try:
            sid = eng_ka.start_session()
            # Push pure silence for ~0.85s -> VAD stays idle_silent, sender_loop emits >=2 keepalive frames
            for _ in range(9):
                eng_ka.push_pcm(sid, zero_100ms, rms=0.0)
                time.sleep(0.10)
            assert eng_ka._active is not None
            assert eng_ka._active.keepalive_frames_sent >= 2, eng_ka._active.keepalive_frames_sent
            assert eng_ka._active.speech_chunks_sent == 0, "保活帧绝不能误计为有效语音"
            assert ka_srv.zero_frames_received >= 2, ka_srv.zero_frames_received
            res = eng_ka.finish_session(sid)
            assert res.ok
        finally:
            eng_ka.close()
    finally:
        ka_srv.close()

    # 4C. Proactive seamless segment relay when connection reaches safe duration during natural pause
    rel_srv = _EofAndKeepaliveServer(mode="proactive", protocol="realtime")
    try:
        cfg_rel = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-relay-1234567890",
            "model": "qwen3-asr-flash-realtime",
            "ws_url": rel_srv.url,
            "dashscope_polish_enabled": False,
            "client_vad_enabled": True,
            "client_vad_hangover_ms": 200,
            "client_vad_zero_tail_ms": 600,
            "keepalive_interval_sec": 18.0,
            "segment_relay_sec": 100.0,
        }
        eng_rel = DashScopeLiveEngine(cfg_rel)
        try:
            rel_statuses: list[str] = []
            sid = eng_rel.start_session(on_status=rel_statuses.append)
            speech = _make_speech_pcm16(0.1, rms_target=0.025)
            # Speak 0.5s
            for _ in range(5):
                eng_rel.push_pcm(sid, speech, rms=0.025)
                time.sleep(0.05)
            # Age connection clock past 100s safe threshold to simulate 105s recording
            assert eng_rel._active is not None
            eng_rel._active.connection_start_mono -= 105.0
            # Enter natural silence pause (hangover 200ms + zero_tail 600ms -> idle_silent)
            for _ in range(14):
                eng_rel.push_pcm(sid, zero_100ms, rms=0.0)
                time.sleep(0.05)
            # Speak segment 2 on the proactively relayed new WS!
            for _ in range(5):
                eng_rel.push_pcm(sid, speech, rms=0.025)
                time.sleep(0.05)
            res = eng_rel.finish_session(sid)
            logger.info(
                "[Test 4C Proactive Relay] conns=%d, proactive=%d, rollovers=%d, statuses=%s | %s",
                rel_srv.conn_count,
                res.proactive_relay_count,
                res.rollover_count,
                rel_statuses,
                res.text,
            )
            assert res.ok
            assert rel_srv.conn_count >= 2
            assert res.proactive_relay_count >= 1
            assert res.rollover_count == 0, "主动接力不应计入错误重连计数"
            assert "reconnecting" not in rel_statuses, f"主动无感接力不应闪烁 reconnecting: {rel_statuses}"
            assert "分段接力前第一段" in res.text and "分段接力后第二段" in res.text, res.text
        finally:
            eng_rel.close()
    finally:
        rel_srv.close()

    logger.info("OK [Test 4]: 静音保活与长录音主动无感分段接力全部通过！")


# ---------------------------------------------------------------------------
# Test 5: AudioRecorder `max_duration_sec` Rolling Buffer & Callback Safety
# ---------------------------------------------------------------------------


def test_5_audio_recorder_max_duration_safety() -> None:
    logger.info("=== [Test 5] AudioRecorder 达 max_duration_sec 滚动缓冲保护与回调（不假死） ===")
    rec = AudioRecorder({"sample_rate": 16000, "stream_chunk_ms": 100, "max_duration_sec": 0.5})
    emitted_pcm: list[tuple[bytes, float]] = []
    max_dur_hits: list[float] = []

    # Simulate active recording directly without touching hardware mic
    with rec._lock:
        rec._recording = True
        rec._capture_rate = 16000
        rec._max_frames = 8000  # 0.5s @ 16kHz
        rec._chunks.clear()
        rec._captured_frames = 0
        rec._buffered_frames = 0
        rec._max_duration_reached = False
        rec._max_duration_notice = None
        rec._max_duration_cb_fired = False
        rec._on_pcm_chunk = lambda pcm, rms: emitted_pcm.append((pcm, rms))
        rec._on_max_duration = lambda dur: max_dur_hits.append(dur)

    # Feed 1.2s of audio (12 x 100ms chunks) -> crosses 0.5s limit!
    t = np.arange(1600, dtype=np.float32) / 16000.0
    tone = (0.05 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)
    for _ in range(12):
        rec._audio_callback(tone, 1600, None, 0)  # type: ignore[arg-type]

    assert rec.max_duration_reached is True, "达到 max_duration_sec 应标记 max_duration_reached"
    assert rec.max_duration_notice and "滚动" in rec.max_duration_notice, rec.max_duration_notice
    assert len(max_dur_hits) == 1 and max_dur_hits[0] >= 0.5, f"上限回调应精确触发1次: {max_dur_hits}"
    # Live streaming MUST NOT die after 0.5s! All 12 chunks should have streamed!
    assert len(emitted_pcm) == 12, f"达上限后流式推流假死！仅收到 {len(emitted_pcm)}/12 块"
    bars, vis_rms = rec.get_visual_levels(20)
    assert vis_rms > 0.01 and any(b > 0.05 for b in bars), "达上限后 HUD 频谱不应冻死"

    audio, dur = rec.stop(flush_stream=False)
    # Rolling buffer keeps RAM bounded to ~max_frames (8000 samples = 0.5s), NOT 19200!
    assert audio.size <= 9600, f"滚动缓冲未限制内存上限: samples={audio.size}"
    assert dur >= 0.45, dur
    logger.info("OK [Test 5]: max_duration_sec 滚动保护 + 单次回调 + 流式/波形持续存活通过！")


# ---------------------------------------------------------------------------
# Test 6: Live Incremental Polish 2-3 Sentence Sliding Window (Locks Old Sentences)
# ---------------------------------------------------------------------------


class _OscillatingPolishServer:
    """Mock polish server that alternates '麦'<->'麦克风' & '觉得'<->'认为' if old sentences are re-sent."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.call_idx = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                user_msg = payload["messages"][-1]["content"]
                # Extract only the actual <transcript>...</transcript> block (use rfind to skip instruction mention)
                start = user_msg.rfind("<transcript>")
                end = user_msg.rfind("</transcript>")
                transcript_in = (
                    user_msg[start + len("<transcript>") : end].strip()
                    if start >= 0 and end > start
                    else user_msg
                )
                outer.calls.append(transcript_in)
                outer.call_idx += 1

                # Deliberately alternate wording on odd vs even calls to prove locking prevents jitter!
                out = transcript_in
                if outer.call_idx % 2 == 1:
                    out = out.replace("这个麦", "这个麦克风").replace("我觉得", "我认为")
                else:
                    out = out.replace("这个麦克风", "这个麦").replace("我认为", "我觉得")

                body = json.dumps(
                    {"choices": [{"message": {"content": out}}]},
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


class _FiveSentenceWSServer:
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
        await ws.send(json.dumps({"type": "session.created", "session": {"id": "sess_5sent"}}))
        sentences = [
            (2, "第一句我测试这个麦的效果。"),
            (5, "第二句我觉得识别速度很快。"),
            (8, "第三句下午三点大家准时开会。"),
            (11, "第四句把会议室投影仪提前打开。"),
            (14, "第五句最后同步一下上线排期。"),
        ]
        sent_idx = 0
        chunks = 0
        async for raw in ws:
            ev = json.loads(raw)
            etype = ev.get("type", "")
            if etype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": ev.get("session", {})}))
            elif etype == "input_audio_buffer.append":
                chunks += 1
                while sent_idx < len(sentences) and chunks >= sentences[sent_idx][0]:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": sentences[sent_idx][1],
                            }
                        )
                    )
                    sent_idx += 1
            elif etype == "session.finish":
                await ws.send(json.dumps({"type": "session.finished"}))
                return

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


def test_6_live_polish_sentence_window_locking() -> None:
    logger.info("=== [Test 6] 实时润色 2-3 句窗口锁定更早稳定句（消除前文反复跳变） ===")
    ws_srv = _FiveSentenceWSServer()
    pol_srv = _OscillatingPolishServer()
    try:
        cfg = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-window-lock-1234567890",
            "model": "qwen3-asr-flash-realtime",
            "ws_url": ws_srv.url,
            "polish_base_url": pol_srv.base_url,
            "dashscope_polish_enabled": True,
            "realtime_polish_enabled": True,
            "realtime_polish_window_sentences": 3,
            "client_vad_enabled": False,
        }
        eng = DashScopeLiveEngine(cfg)
        try:
            subs: list[str] = []
            sid = eng.start_session(on_subtitle=subs.append)
            pcm = _make_speech_pcm16(0.1, rms_target=0.02)
            for i in range(16):
                eng.push_pcm(sid, pcm, rms=0.02)
                # Give async live polish time to complete between sentences
                time.sleep(0.10 if i in (2, 5, 8, 11, 14) else 0.03)
            time.sleep(0.20)

            assert len(pol_srv.calls) >= 5, f"期望 5 次实时润色调用，实际: {len(pol_srv.calls)}"
            # Call #4 (when Sentence 4 arrives): Sentence 1 MUST be locked & NOT re-sent in <transcript>!
            assert "第一句" not in pol_srv.calls[3], f"第4轮润色仍重发了已稳定第1句: {pol_srv.calls[3]}"
            assert "第二句" in pol_srv.calls[3] and "第四句" in pol_srv.calls[3], pol_srv.calls[3]
            # Call #5 (when Sentence 5 arrives): Sentences 1 & 2 MUST BOTH be locked!
            assert "第一句" not in pol_srv.calls[4] and "第二句" not in pol_srv.calls[4], (
                f"第5轮润色仍重发了已稳定前2句: {pol_srv.calls[4]}"
            )
            assert "第三句" in pol_srv.calls[4] and "第五句" in pol_srv.calls[4], pol_srv.calls[4]

            # Check locked prefix stayed identical from call #4 -> call #5 -> final stop!
            assert eng._active is not None
            locked_prefix = eng._active.frozen_polished_prefix
            assert "第一句" in locked_prefix and "第二句" in locked_prefix, locked_prefix

            res = eng.finish_session(sid)
            assert res.ok and res.was_polished
            assert res.text.startswith(locked_prefix), (
                f"停录后已锁定前文发生跳变！locked={locked_prefix!r} vs final={res.text!r}"
            )
            assert len(pol_srv.calls) == 5, f"停录应复用已润色结果零重复请求，实际: {len(pol_srv.calls)}"
            logger.info("OK [Test 6]: 更早稳定句已锁定，窗口外 0 重发、0 跳变！")
        finally:
            eng.close()
    finally:
        ws_srv.close()
        pol_srv.close()


# ---------------------------------------------------------------------------
# Test 7: Self-Correction Oral Deletion Validation + Live Bailian Direct Check
# ---------------------------------------------------------------------------


def test_7_self_correction_deletion_and_live_bailian() -> None:
    logger.info("=== [Test 7] 口语改口删除放行（不是/去掉/删掉/不要了）+ 百炼国内直连实测 ===")
    # 7A. Unit tests for `_SELF_CORRECTION_RE` & `_validate_polished_output`
    retraction_cases = [
        (
            "前面那段关于旧版报表导出的需求描述，不是，把前面那句去掉，直接看日志。",
            "直接看日志。",
        ),
        (
            "今天下午先把测试环境的数据库清空重建一遍，算了把前面删掉，改成只重启网关服务。",
            "只重启网关服务。",
        ),
        (
            "帮我把昨天那个PPT第五页和第六页重新排版一下，不要了，直接帮我写一封请假邮件。",
            "直接帮我写一封请假邮件。",
        ),
        (
            "明天上午十点在三号会议室对齐季度预算方案，不是，周四下午两点线上过一下就行。",
            "周四下午两点线上过一下就行。",
        ),
    ]
    for raw, candidate in retraction_cases:
        assert _SELF_CORRECTION_RE.search(raw), f"正则未命中改口删除词: {raw}"
        # Intentionally < 45% length ratio to verify old 45% guard no longer kills valid retractions!
        ratio = len(candidate) / len(raw)
        assert ratio < 0.45, (ratio, raw, candidate)
        validated = _validate_polished_output(
            raw_cleaned=raw,
            candidate=candidate,
            level="light",
            phonetic_aliases=None,
            contextual_aliases=True,
            was_summarized=False,
        )
        assert validated == candidate, f"正常改口删除被 45% 校验误杀！raw={raw!r}, out={validated!r}"

    # Verify non-retraction severe truncation (<45%) is STILL blocked!
    normal_raw = "今天下午三点我们在二号会议室一起复盘语音输入系统的网络重连稳定性和日志监控方案。"
    bad_trunc = "今天下午三点开会。"
    assert not _SELF_CORRECTION_RE.search(normal_raw)
    assert (
        _validate_polished_output(
            raw_cleaned=normal_raw,
            candidate=bad_trunc,
            level="light",
            phonetic_aliases=None,
            contextual_aliases=True,
            was_summarized=False,
        )
        is None
    ), "非改口语句异常截断应继续被 45% 护栏拦截！"

    # 7B. Live Bailian qwen-flash direct verification (dead proxy injected -> trust_env=False, proxy=None)
    cfg, cfg_path = _load_readonly_real_config()
    ds_key, ds_src = resolve_dashscope_api_key(cfg.get("dashscope"), config_path=cfg_path)
    if not ds_key:
        logger.warning("未检测到真实 DASHSCOPE_API_KEY，跳过 7B 真机直连验证")
        return

    orig_https = os.environ.get("HTTPS_PROXY")
    orig_http = os.environ.get("HTTP_PROXY")
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:1"
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"
    try:
        ds_cfg = copy.deepcopy(cfg)
        ds_cfg["mode"] = "dashscope_live"
        ds_cfg["dashscope"]["api_key"] = ds_key
        ds_cfg["polish"]["level"] = "light"
        ds_cfg["polish"]["voice_summary_enabled"] = True

        # Live oral deletion retraction
        live_retract = (
            "帮我把昨天那个旧版订单统计表格重新导出一遍再发给运营，"
            "不是，前面那句去掉删掉不要了，直接帮我看一下今天的报错日志就行。"
        )
        r_del = polish_full_transcript(live_retract, ds_cfg, engine_mode="dashscope_live")
        logger.info("[7B 百炼直连改口删除] %.0fms, polished=%s -> %s", r_del.elapsed_ms, r_del.was_polished, r_del.text)
        assert r_del.was_polished and not r_del.was_summarized, r_del
        assert "报错日志" in r_del.text, r_del.text
        assert "订单统计表格" not in r_del.text and "删掉不要了" not in r_del.text, r_del.text

        # Live trailing "总结一下" non-regression check
        live_sum = (
            "今天下午开会敲定三件事：第一研发小王周五前把百炼重连超时阈值调成 2.2 秒并支持最多 12 次恢复；"
            "第二测试小李明天上午跑完断连压测和静音保活验证；第三运维下周一前上线告警监控。总结一下。"
        )
        r_sum = polish_full_transcript(live_sum, ds_cfg, engine_mode="dashscope_live")
        logger.info("[7B 百炼直连句尾总结] %.0fms, summarized=%s -> %s", r_sum.elapsed_ms, r_sum.was_summarized, r_sum.text)
        assert r_sum.was_polished and r_sum.was_summarized is True, r_sum
        for kw in ("小王", "2.2", "小李", "运维"):
            assert kw in r_sum.text, f"句尾总结丢失细节 ({kw}): {r_sum.text}"
        assert "总结一下" not in r_sum.text
    finally:
        if orig_https is None:
            os.environ.pop("HTTPS_PROXY", None)
        else:
            os.environ["HTTPS_PROXY"] = orig_https
        if orig_http is None:
            os.environ.pop("HTTP_PROXY", None)
        else:
            os.environ["HTTP_PROXY"] = orig_http

    logger.info("OK [Test 7]: 口语改口删除放行与百炼国内直连实测 100%% 通过！")


def main() -> int:
    test_1_incident_2224_multi_rollover_resilience()
    test_2_eof_and_inference_task_failed_recovery()
    test_3_consecutive_failure_disconnected_and_text_preservation()
    test_4_silence_keepalive_and_proactive_relay()
    test_5_audio_recorder_max_duration_safety()
    test_6_live_polish_sentence_window_locking()
    test_7_self_correction_deletion_and_live_bailian()
    print("\nALL RECONNECT RESILIENCE & POLISH TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
