"""Comprehensive unit & local E2E verification for DashScope Live Engine & Dual-Engine Hot-Switch."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import websockets

from src.app import VoiceInputApp
from src.config import DEFAULT_CONFIG, load_config, normalize_engine_mode, save_mode_to_config
from src.dashscope_live import (
    DashScopeLiveEngine,
    build_dashscope_ws_headers,
    build_dashscope_ws_url,
    build_inference_run_task_event,
    build_realtime_session_update_event,
    detect_dashscope_protocol,
    resolve_dashscope_api_key,
)
from src.hud import FloatingHUD
from src.tray import AppState, TrayController


def _make_speech_like_pcm16(duration_sec: float = 1.2, rms_target: float = 0.0028, sr: int = 16000) -> bytes:
    """Generate harmonic speech-band (350/700/1100Hz) PCM16 audio simulating a distant desktop mic."""
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * np.pi * 360.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 720.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1180.0 * t)
    )
    # Slow syllable envelope
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 3.5 * t)
    sig = (sig * env).astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(np.square(sig)))) + 1e-9
    sig = sig * (rms_target / cur_rms)
    return (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def test_key_resolution_and_dynamic_reload() -> None:
    print("=== [1/6] 校验百炼 API Key 读取优先级与零重启热加载 ===")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg_file = tmp / "config.json"
        env_file = tmp / ".env"

        orig_env = os.environ.get("DASHSCOPE_API_KEY")
        try:
            # 1. Config key wins over .env and process env
            os.environ["DASHSCOPE_API_KEY"] = "demo-env-key-1234567890abcdef"
            env_file.write_text('DASHSCOPE_API_KEY="demo-dotenv-key-1234567890"\n', encoding="utf-8")
            key, src = resolve_dashscope_api_key(
                {"api_key": "demo-config-key-1234567890"},
                config_path=cfg_file,
                env_file_path=env_file,
                check_registry=False,
            )
            assert key == "demo-config-key-1234567890" and src == "config.json", (key, src)

            # 2. .env wins over process env when config.json empty
            key, src = resolve_dashscope_api_key(
                {"api_key": ""},
                config_path=cfg_file,
                env_file_path=env_file,
                check_registry=False,
            )
            assert key == "demo-dotenv-key-1234567890" and ".env" in src, (key, src)

            # 3. Process env used when config.json & .env empty
            env_file.unlink()
            key, src = resolve_dashscope_api_key(
                {"api_key": "your_placeholder_key"},
                config_path=cfg_file,
                env_file_path=env_file,
                check_registry=False,
            )
            assert key == "demo-env-key-1234567890abcdef" and src == "env:DASHSCOPE_API_KEY", (key, src)

            # 4. Dynamic runtime reload picks up freshly written config.json without restart
            os.environ.pop("DASHSCOPE_API_KEY", None)
            cfg_data = json.loads(json.dumps(DEFAULT_CONFIG))
            cfg_data["dashscope"]["api_key"] = ""
            cfg_file.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")
            eng = DashScopeLiveEngine(cfg_data["dashscope"], config_path=cfg_file)
            try:
                assert not eng.is_active(), "未填 Key 时应为 inactive"
                # User edits config.json while app is running
                cfg_data["dashscope"]["api_key"] = "demo-hot-reloaded-key-987654321"
                cfg_file.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")
                k, s = eng.refresh_api_key(config_path=cfg_file)
                assert k == "demo-hot-reloaded-key-987654321" and s == "config.json"
                assert eng.is_active(), "热填 Key 后应无需重启立即生效"
            finally:
                eng.close()
        finally:
            if orig_env is None:
                os.environ.pop("DASHSCOPE_API_KEY", None)
            else:
                os.environ["DASHSCOPE_API_KEY"] = orig_env
    print("OK: Key 优先级 (config.json > .env > env) 与运行时零重启热加载全部通过！")


def test_protocol_builders() -> None:
    print("\n=== [2/6] 校验百炼双协议封装 (qwen3-asr-flash-realtime & paraformer/fun-asr) ===")
    assert detect_dashscope_protocol("qwen3-asr-flash-realtime") == "realtime"
    assert detect_dashscope_protocol("qwen3-asr-flash-realtime-2025-10-27") == "realtime"
    assert detect_dashscope_protocol("fun-asr-realtime") == "inference"
    assert detect_dashscope_protocol("paraformer-realtime-v2") == "inference"

    rt_url = build_dashscope_ws_url({}, "qwen3-asr-flash-realtime", "realtime")
    assert rt_url == "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen3-asr-flash-realtime", rt_url

    ws_url = build_dashscope_ws_url(
        {"workspace": "ws-abc", "region": "cn-beijing"},
        "qwen3-asr-flash-realtime",
        "realtime",
    )
    assert ws_url == "wss://ws-abc.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model=qwen3-asr-flash-realtime", ws_url

    inf_url = build_dashscope_ws_url({}, "paraformer-realtime-v2", "inference")
    assert inf_url == "wss://dashscope.aliyuncs.com/api-ws/v1/inference", inf_url

    rt_headers = build_dashscope_ws_headers("demo-test-1234567890", "realtime", workspace="ws-1")
    assert rt_headers["Authorization"] == "Bearer demo-test-1234567890"
    assert rt_headers["OpenAI-Beta"] == "realtime=v1"
    assert rt_headers["X-DashScope-WorkSpace"] == "ws-1"

    su = build_realtime_session_update_event({"vad_mode": "server_vad", "vad_threshold": 0.25, "vad_silence_duration_ms": 700})
    assert su["type"] == "session.update"
    assert su["session"]["input_audio_format"] == "pcm"
    assert su["session"]["sample_rate"] == 16000
    assert su["session"]["turn_detection"]["type"] == "server_vad"
    assert su["session"]["turn_detection"]["silence_duration_ms"] == 700

    su_manual = build_realtime_session_update_event({"vad_mode": "manual"})
    assert su_manual["session"]["turn_detection"] is None

    rtask = build_inference_run_task_event(DEFAULT_CONFIG["dashscope"], "paraformer-realtime-v2", "tid-1")
    assert rtask["header"]["action"] == "run-task"
    params = rtask["payload"]["parameters"]
    assert params["disfluency_removal_enabled"] is True
    assert params["semantic_punctuation_enabled"] is True
    assert params["punctuation_prediction_enabled"] is True
    print("OK: Realtime 与 Inference 双协议 JSON/URL/Header 校验通过！")


class _LocalMockPolishServer:
    def __init__(self, delay_sec: float = 0.05) -> None:
        self.delay_sec = delay_sec
        self.received_payloads: list[dict[str, Any]] = []
        self.received_auth: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                outer.received_auth.append(self.headers.get("Authorization", ""))
                data = json.loads(raw.decode("utf-8"))
                outer.received_payloads.append(data)
                if outer.delay_sec > 0:
                    time.sleep(outer.delay_sec)
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "我们星期三下午在 Orca 里测试百炼流式语音。"
                                }
                            }
                        ]
                    },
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


class _LocalMockDashScopeWS:
    def __init__(self, protocol: str) -> None:
        self.protocol = protocol
        self.received_audio_bytes = 0
        self.received_events: list[str] = []
        self.received_headers: dict[str, str] = {}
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
        try:
            req_headers = getattr(getattr(ws, "request", None), "headers", {}) or {}
            self.received_headers = {k.lower(): v for k, v in req_headers.items()}
        except Exception:
            pass

        if self.protocol == "realtime":
            await ws.send(json.dumps({"type": "session.created", "session": {"id": "sess_mock_1"}}))
            chunks = 0
            async for raw in ws:
                ev = json.loads(raw)
                etype = ev.get("type", "")
                self.received_events.append(etype)
                if etype == "session.update":
                    await ws.send(json.dumps({"type": "session.updated", "session": ev.get("session", {})}))
                elif etype == "input_audio_buffer.append":
                    pcm = base64.b64decode(ev.get("audio", ""))
                    self.received_audio_bytes += len(pcm)
                    chunks += 1
                    if chunks == 2:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.text",
                                    "text": "我们星期二",
                                    "stash": "不对星期三",
                                }
                            )
                        )
                    elif chunks == 5:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.input_audio_transcription.text",
                                    "text": "我们星期二不对星期三下午在欧卡里",
                                    "stash": "测试百炼流式语音",
                                }
                            )
                        )
                elif etype == "session.finish":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": "嗯，我们星期二不对星期三下午在欧卡里测试百炼流式语音。",
                            }
                        )
                    )
                    await ws.send(json.dumps({"type": "session.finished"}))
                    break
        else:
            task_id = ""
            chunks = 0
            async for raw in ws:
                if isinstance(raw, (bytes, bytearray)):
                    self.received_audio_bytes += len(raw)
                    chunks += 1
                    if chunks == 2:
                        await ws.send(
                            json.dumps(
                                {
                                    "header": {"event": "result-generated", "task_id": task_id},
                                    "payload": {"output": {"sentence": {"text": "测试百炼", "sentence_end": False}}},
                                }
                            )
                        )
                    continue
                ev = json.loads(raw)
                action = ev.get("header", {}).get("action", "")
                self.received_events.append(action)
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
                                            "text": "测试百炼直连流式识别成功。",
                                            "end_time": 1200,
                                            "sentence_end": True,
                                        }
                                    }
                                },
                            }
                        )
                    )
                    await ws.send(json.dumps({"header": {"event": "task-finished", "task_id": task_id}}))
                    break

    async def _serve(self) -> None:
        self._stop_fut = self._loop.create_future()
        async with websockets.serve(self._handler, "127.0.0.1", 0) as server:
            sock = server.sockets[0]
            self.port = sock.getsockname()[1]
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


def test_proxy_isolation_and_streaming_e2e() -> None:
    print("\n=== [3/6] 校验本地代理强制绕过 (proxy=None + trust_env=False) 与 Realtime 流式+润色闭环 ===")
    # Inject a DEAD local proxy into os.environ (simulating an overseas local HTTP proxy setting!)
    # If DashScope leaked through os.environ proxy, BOTH WS and HTTP polish would fail immediately!
    orig_https = os.environ.get("HTTPS_PROXY")
    orig_http = os.environ.get("HTTP_PROXY")
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:1"
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"

    ws_server = _LocalMockDashScopeWS("realtime")
    polish_server = _LocalMockPolishServer(delay_sec=0.05)
    try:
        cfg = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-dashscope-key-1234567890",
            "model": "qwen3-asr-flash-realtime",
            "ws_url": ws_server.url,
            "polish_base_url": polish_server.base_url,
            "dashscope_polish_enabled": True,
            "polish_model": "qwen-turbo-latest",
            "polish_timeout_sec": 1.8,
            "client_vad_enabled": True,
            "agc_enabled": True,
        }
        eng = DashScopeLiveEngine(cfg)
        try:
            subs: list[str] = []
            statuses: list[str] = []
            sid = eng.start_session(on_subtitle=subs.append, on_status=statuses.append)
            assert sid > 0

            # Push quiet distant-mic speech (RMS ~0.0028) -> SoftAudioAGC boosts it smoothly!
            pcm = _make_speech_like_pcm16(duration_sec=1.0, rms_target=0.0028)
            for off in range(0, len(pcm), 3200):
                chunk = pcm[off : off + 3200]
                eng.push_pcm(sid, chunk, rms=0.0028)
                time.sleep(0.03)

            res = eng.finish_session(sid)
            assert res.ok, f"Realtime 模拟会话失败: {res.error}"
            assert res.text == "我们星期三下午在 Orca 里测试百炼流式语音。", f"润色结果异常: {res.text!r}"
            assert "polish:qwen-turbo-latest" in res.engine, res.engine
            assert len(subs) >= 2, f"实时字幕回调次数不足: {subs}"
            assert any("Orca" in s for s in subs), f"实时字幕应应用本地热词别名: {subs}"
            assert ws_server.received_audio_bytes > 0
            assert "session.update" in ws_server.received_events
            assert "session.finish" in ws_server.received_events
            assert ws_server.received_headers.get("authorization") == "Bearer demo-mock-dashscope-key-1234567890"
            assert polish_server.received_payloads[0].get("enable_thinking") is False
            # Verify Gemini proxy env vars were NOT mutated!
            assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:1"
            assert os.environ["HTTP_PROXY"] == "http://127.0.0.1:1"
            # Verify httpx client has _trust_env == False
            assert eng._http_client is not None and eng._http_client._trust_env is False
            print(
                f"OK: 死代理注入下百炼直连零干扰通过！实时字幕 {len(subs)} 次，润色收尾 {res.stop_to_final_ms:.0f}ms -> {res.text}"
            )
        finally:
            eng.close()
    finally:
        ws_server.close()
        polish_server.close()
        if orig_https is None:
            os.environ.pop("HTTPS_PROXY", None)
        else:
            os.environ["HTTPS_PROXY"] = orig_https
        if orig_http is None:
            os.environ.pop("HTTP_PROXY", None)
        else:
            os.environ["HTTP_PROXY"] = orig_http


def test_polish_timeout_fallback_and_inference_protocol() -> None:
    print("\n=== [4/6] 校验润色超时秒回退 ASR 定稿 & Inference (Paraformer/FunASR) 协议 ===")
    # A. Polish timeout (> 0.6s) -> instant fallback to DashScope punctuated ASR transcript!
    ws_rt = _LocalMockDashScopeWS("realtime")
    slow_polish = _LocalMockPolishServer(delay_sec=1.5)
    try:
        cfg = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-dashscope-key-1234567890",
            "model": "qwen3-asr-flash-realtime",
            "ws_url": ws_rt.url,
            "polish_base_url": slow_polish.base_url,
            "dashscope_polish_enabled": True,
            "polish_timeout_sec": 0.6,
        }
        eng = DashScopeLiveEngine(cfg)
        try:
            sid = eng.start_session()
            pcm = _make_speech_like_pcm16(duration_sec=0.8, rms_target=0.004)
            for off in range(0, len(pcm), 3200):
                eng.push_pcm(sid, pcm[off : off + 3200], rms=0.004)
                time.sleep(0.02)
            res = eng.finish_session(sid)
            assert res.ok, f"润色超时应优雅回退，不应失败: {res}"
            assert "星期三" in res.text and "Orca" in res.text, f"回退 ASR 文本异常: {res.text!r}"
            assert "+polish" not in res.engine, res.engine
            assert res.stop_to_final_ms < 1400.0, f"润色超时回退耗时过长: {res.stop_to_final_ms:.0f}ms"
            print(f"OK: 润色超时自动秒回退 ASR 定稿 ({res.stop_to_final_ms:.0f}ms) -> {res.text}")
        finally:
            eng.close()
    finally:
        ws_rt.close()
        slow_polish.close()

    # B. Inference protocol (paraformer-realtime-v2 / fun-asr-realtime)
    ws_inf = _LocalMockDashScopeWS("inference")
    try:
        cfg_inf = {
            **DEFAULT_CONFIG["dashscope"],
            "api_key": "demo-mock-dashscope-key-1234567890",
            "model": "paraformer-realtime-v2",
            "ws_url": ws_inf.url,
            "dashscope_polish_enabled": False,
        }
        eng_inf = DashScopeLiveEngine(cfg_inf)
        try:
            subs_inf: list[str] = []
            sid = eng_inf.start_session(on_subtitle=subs_inf.append)
            pcm = _make_speech_like_pcm16(duration_sec=0.8, rms_target=0.005)
            for off in range(0, len(pcm), 3200):
                eng_inf.push_pcm(sid, pcm[off : off + 3200], rms=0.005)
                time.sleep(0.02)
            res = eng_inf.finish_session(sid)
            assert res.ok and res.text == "测试百炼直连流式识别成功。", res
            assert "run-task" in ws_inf.received_events and "finish-task" in ws_inf.received_events
            assert ws_inf.received_audio_bytes > 0 and len(subs_inf) >= 1
            print(f"OK: Inference (paraformer-realtime-v2) 双工二进制推流验证通过 -> {res.text}")
        finally:
            eng_inf.close()
    finally:
        ws_inf.close()


def test_tray_hud_and_app_hot_switch() -> None:
    print("\n=== [5/6] 校验托盘右键热切换、HUD 引擎标识动态切换与无 Key 友好提示 ===")
    # 1. Tray radio menu rendering & click callback
    switched: list[str] = []
    cur_mode = {"m": "gemini_live"}
    tray = TrayController(
        get_hotkey_name=lambda: "right_alt",
        on_open_config=lambda: None,
        on_reload_config=lambda: None,
        on_exit=lambda: None,
        get_mic_name=lambda: "Test Mic",
        get_mode=lambda: cur_mode["m"],
        on_switch_mode=lambda m: (cur_mode.__setitem__("m", m), switched.append(m)),
    )
    menu_items = list(tray._tray.menu.items)
    texts_gemini = [it.text for it in menu_items if it.text]
    assert any("● 语音引擎：Gemini 3.5 Live (海外)" in t for t in texts_gemini), texts_gemini
    assert any("○ 语音引擎：阿里云百炼流式 (国产直连)" in t for t in texts_gemini), texts_gemini
    assert "[Gemini]" in tray._make_title()

    tray._handle_switch_dashscope(tray._tray, menu_items[0])
    assert cur_mode["m"] == "dashscope_live" and switched == ["dashscope_live"]
    texts_ds = [it.text for it in menu_items if it.text]
    assert any("○ 语音引擎：Gemini 3.5 Live (海外)" in t for t in texts_ds), texts_ds
    assert any("● 语音引擎：阿里云百炼流式 (国产直连)" in t for t in texts_ds), texts_ds
    assert "[百炼]" in tray._make_title()

    # 2. HUD dynamic subtitle badge ("Gemini 实时字幕" <-> "百炼 实时字幕")
    hud = FloatingHUD({"enabled": True, "hotkey_label": "右 Alt"})
    assert hud.start(timeout_sec=4.0)
    try:
        hud.show_recording(
            start_monotonic=time.monotonic(),
            get_levels=lambda: ([0.2] * 20, 0.02),
            engine_badge_name="Gemini",
            engine_pill_label="Gemini Live",
        )
        hud.update_preview("测试 Gemini 实时字幕")
        time.sleep(0.15)
        assert hud.get_engine_badge_name() == "Gemini"

        hud.set_engine_label("百炼", "百炼流式")
        hud.update_preview("测试百炼实时字幕")
        time.sleep(0.15)
        assert hud.get_engine_badge_name() == "百炼"

        # Friendly no-key error toast (verify non-truncated display)
        hud.show_error("未配置百炼 API Key，请填入 config.json", duration_ms=400)
        time.sleep(0.15)
        hud.hide()
        time.sleep(0.1)
    finally:
        hud.stop()

    # 3. VoiceInputApp zero-restart hot switch + missing key toast
    with tempfile.TemporaryDirectory() as td:
        tmp_cfg = Path(td) / "config.json"
        cfg_obj = json.loads(json.dumps(DEFAULT_CONFIG))
        cfg_obj["mode"] = "gemini_live"
        cfg_obj["gemini"]["standby_enabled"] = False
        cfg_obj["dashscope"]["api_key"] = ""
        cfg_obj["sound"]["enabled"] = False
        tmp_cfg.write_text(json.dumps(cfg_obj, ensure_ascii=False, indent=2), encoding="utf-8")

        orig_env = os.environ.pop("DASHSCOPE_API_KEY", None)
        try:
            app = VoiceInputApp(config_path=tmp_cfg, enable_hud=False)
            errors_shown: list[str] = []
            app.hud.show_error = lambda msg="网络超时，请重试", duration_ms=None: errors_shown.append(msg)  # type: ignore[method-assign]
            try:
                assert app.mode == "gemini_live"
                assert app.live is app.gemini_live
                assert app.hud.get_engine_badge_name() == "Gemini"

                # Hot-switch to DashScope (zero restart!)
                assert app.switch_mode("dashscope_live") is True
                assert app.mode == "dashscope_live"
                assert app.live is app.dashscope_live
                assert app.hud.get_engine_badge_name() == "百炼"
                assert json.loads(tmp_cfg.read_text(encoding="utf-8"))["mode"] == "dashscope_live"

                # Press Right Alt with no DashScope API Key -> clear friendly HUD toast!
                app.toggle_recording()
                assert app.state == AppState.IDLE
                assert errors_shown == ["未配置百炼 API Key，请填入 config.json"], errors_shown

                # Hot-switch back to Gemini Live
                assert app.switch_mode("gemini_live") is True
                assert app.mode == "gemini_live"
                assert app.live is app.gemini_live
                assert app.hud.get_engine_badge_name() == "Gemini"
                assert json.loads(tmp_cfg.read_text(encoding="utf-8"))["mode"] == "gemini_live"
            finally:
                app._cleanup()
        finally:
            if orig_env is not None:
                os.environ["DASHSCOPE_API_KEY"] = orig_env

    print("OK: 托盘右键单选切换、HUD 动态引擎标签、config.json 持久化与无 Key 友好提示全部通过！")


def test_real_dashscope_if_key_present() -> None:
    print("\n=== [6/6] 检测本机是否已配置真实 DASHSCOPE_API_KEY ===")
    local_cfg = Path(__file__).resolve().parent / "config.json"
    cfg_path = local_cfg if local_cfg.is_file() else None
    cfg = load_config(cfg_path) if cfg_path is not None else json.loads(json.dumps(DEFAULT_CONFIG))
    key, src = resolve_dashscope_api_key(cfg["dashscope"], config_path=cfg_path)
    if not key:
        print("INFO: 当前未检测到真实 DASHSCOPE_API_KEY，跳过真机云端百炼压测（保持默认模式为 gemini_live）。")
        return
    print(f"INFO: 检测到真实百炼 Key (来源: {src})，开始真机流式识别校验...")
    from self_test import load_wav_pcm16_and_float32, synthesize_chinese_wav

    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "dashscope_live_test.wav"
        synthesize_chinese_wav("你好，今天星期二不对星期三，我们在测试阿里云百炼实时流式语音识别。", wav_path)
        pcm16, _, _ = load_wav_pcm16_and_float32(wav_path)
        eng = DashScopeLiveEngine(cfg["dashscope"], config_path=cfg_path)
        try:
            subs: list[str] = []
            sid = eng.start_session(on_subtitle=subs.append)
            t0 = time.perf_counter()
            for idx, off in enumerate(range(0, len(pcm16), 3200), start=1):
                chunk = pcm16[off : off + 3200]
                eng.push_pcm(sid, chunk, rms=0.05)
                sleep_s = (t0 + idx * 0.1) - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
            res = eng.finish_session(sid)
            print(
                f"真机百炼压测结果: ok={res.ok}, engine={res.engine}, "
                f"stop_to_final={res.stop_to_final_ms:.0f}ms, subtitles={len(subs)}, text={res.text!r}"
            )
            assert res.ok and res.text, f"真机百炼流式压测失败: {res}"
        finally:
            eng.close()


def main() -> int:
    test_key_resolution_and_dynamic_reload()
    test_protocol_builders()
    test_proxy_isolation_and_streaming_e2e()
    test_polish_timeout_fallback_and_inference_protocol()
    test_tray_hud_and_app_hot_switch()
    test_real_dashscope_if_key_present()
    print("\nALL DASHSCOPE & HOT-SWITCH TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
