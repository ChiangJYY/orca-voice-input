"""Real-time Gemini Live streaming transcription engine (`gemini-3.5-transcribe-live`).

Architecture:
- Dedicated persistent asyncio event-loop thread managing `wss://` Live API sessions
  over `v1beta` (`mode="SMART"`, `custom_vocabulary`, Hybrid VAD or Manual VAD).
- Automatic local HTTP proxy detection (probes common local proxy ports if no proxy env
  is set) so Python `websockets` + `google-genai` tunnel smoothly without DNS/IPv6 stalls.
- Background **standby pre-warmed WebSocket session**: keeps one clean Live session warm
  while idle (auto-reconnecting on drop or before the 10-min limit), giving **0 ms**
  connection overhead when the user presses Right Alt to start dictating.
- Streams 16kHz 16-bit mono PCM chunks live every ~100ms while the user speaks,
  pushing real-time cloud subtitles (`interim_input_transcription` / `input_transcription`)
  to the HUD and finalizing in ~0.3-1.0s on stop via `audio_stream_end=True` (Hybrid VAD)
  or `activity_end` (Manual VAD) with a strict <= 2.5s hard timeout.
- ZERO local SenseVoice fallback: if the cloud connection fails or times out with no
  transcript, fails fast (< 3s) with a user-friendly error message for the HUD.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import logging
import os
import socket
import threading
import time
import urllib.request
import wave
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from google import genai
from google.genai import types

from .audio import SpeechBandVADGate, apply_soft_agc_float32, create_speech_vad_gate
from .config import DEFAULT_CONFIG, normalize_polish_level
from .gemini_audio import resolve_gemini_api_key
from .polisher import (
    PolishResult,
    load_live_polish_config,
    polish_full_transcript,
    warmup_gemini_polish_client,
)
from .text_utils import (
    DEFAULT_PHONETIC_ALIASES,
    clean_live_subtitle,
    deduplicate_overlap,
    join_preview_segments,
    merge_committed_transcript,
    postprocess_text,
    remove_cjk_spaces,
    strip_vocab_hallucinations,
)

logger = logging.getLogger(__name__)

DEFAULT_LIVE_MODEL = "gemini-3.5-transcribe-live"
DEFAULT_REST_MODEL = "gemini-3.5-transcribe"
_LOCAL_PROXY_CANDIDATE_PORTS = (7897, 7890, 7891, 10809, 10808, 1080)


def install_websockets_connection_lost_guard() -> None:
    """Guard upstream websockets>=14 bug where proxy/TLS reset triggers connection_lost before connection_made.

    In `websockets.asyncio.client.connect.open_tcp_connection` over an HTTP proxy,
    `transport.set_protocol(connection)` is called BEFORE `loop.start_tls(...)` and
    `connection.connection_made(transport)`. If the proxy resets the socket during TLS
    handshake or connect timeout cancels it, asyncio invokes `connection.connection_lost(...)`
    before `self.recv_messages` is initialized, raising unhandled
    `AttributeError: 'ClientConnection' object has no attribute 'recv_messages'`.
    """
    try:
        from websockets.asyncio.connection import Connection as _WsAsyncConnection
    except Exception:
        return
    if getattr(_WsAsyncConnection, "_orca_recv_messages_guard", False):
        return
    orig_connection_lost = _WsAsyncConnection.connection_lost

    def _safe_connection_lost(self: Any, exc: Exception | None) -> None:
        if not hasattr(self, "recv_messages"):
            try:
                self.protocol.receive_eof()
            except Exception:
                pass
            try:
                self.set_connection_exc(exc)
            except Exception:
                pass
            try:
                self.terminate_pending_pings()
            except Exception:
                pass
            keepalive = getattr(self, "keepalive_task", None)
            if keepalive is not None:
                try:
                    keepalive.cancel()
                except Exception:
                    pass
                self.keepalive_task = None
            waiter = getattr(self, "connection_lost_waiter", None)
            if waiter is not None and not waiter.done():
                waiter.set_result(None)
            if getattr(self, "paused", False):
                self.paused = False
                for w in getattr(self, "drain_waiters", ()):
                    if not w.done():
                        if exc is None:
                            w.set_result(None)
                        else:
                            w.set_exception(exc)
            return
        try:
            orig_connection_lost(self, exc)
        except AttributeError as attr_exc:
            if "recv_messages" in str(attr_exc):
                waiter = getattr(self, "connection_lost_waiter", None)
                if waiter is not None and not waiter.done():
                    waiter.set_result(None)
            else:
                raise

    _WsAsyncConnection.connection_lost = _safe_connection_lost  # type: ignore[method-assign]
    _WsAsyncConnection._orca_recv_messages_guard = True  # type: ignore[attr-defined]


def install_asyncio_ws_exception_handler(loop: asyncio.AbstractEventLoop) -> None:
    """Install a targeted asyncio loop exception handler suppressing benign WS teardown AttributeErrors."""
    def _handler(lp: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        msg = str(context.get("message") or "")
        if isinstance(exc, AttributeError) and "recv_messages" in str(exc):
            logger.debug("已安全忽略 websockets 握手期断连清理异常: %s (%s)", exc, msg)
            return
        lp.default_exception_handler(context)

    loop.set_exception_handler(_handler)


install_websockets_connection_lost_guard()


def detect_and_apply_proxy(proxy_setting: str = "auto") -> str:
    """Detect or apply HTTP(S) proxy so `websockets` & `httpx` route cleanly through local proxy.

    Returns a short human-readable description of the active proxy configuration.
    """
    setting = str(proxy_setting or "auto").strip()
    low = setting.lower()
    if low in ("none", "direct", "off", "false"):
        return "direct"

    if low != "auto":
        url = setting if "://" in setting else f"http://{setting}"
        os.environ["HTTPS_PROXY"] = url
        os.environ["HTTP_PROXY"] = url
        return f"explicit:{url}"

    # Respect existing environment proxy variables first
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        existing = os.environ.get(k, "").strip()
        if existing:
            return f"env:{k}={existing}"

    # Check Windows system proxy (IE / WinINET settings)
    sys_proxies = urllib.request.getproxies()
    sys_url = (sys_proxies.get("https") or sys_proxies.get("http") or "").strip()
    if sys_url:
        if "://" not in sys_url:
            sys_url = f"http://{sys_url}"
        os.environ["HTTPS_PROXY"] = sys_url
        os.environ["HTTP_PROXY"] = sys_url
        return f"system:{sys_url}"

    # Probe common local HTTP proxy ports on loopback
    for port in _LOCAL_PROXY_CANDIDATE_PORTS:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.12)
        try:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                url = f"http://127.0.0.1:{port}"
                os.environ["HTTPS_PROXY"] = url
                os.environ["HTTP_PROXY"] = url
                logger.info("自动探测到本机代理端口 %d，已注入 HTTPS_PROXY=%s", port, url)
                return f"auto:{url}"
        except OSError:
            pass
        finally:
            try:
                sock.close()
            except Exception:
                pass

    return "direct(no_local_proxy)"


def _is_ws_session_open(session: Any) -> bool:
    """Best-effort check whether an underlying websockets connection is still OPEN."""
    if session is None:
        return False
    ws = getattr(session, "_ws", None)
    if ws is None:
        return True
    closed = getattr(ws, "closed", None)
    if closed is not None and bool(closed):
        return False
    state = getattr(ws, "state", None)
    if state is not None:
        # websockets.protocol.State.OPEN == 1
        name = getattr(state, "name", None)
        if name is not None:
            return name == "OPEN"
        try:
            return int(state) == 1
        except Exception:
            pass
    return True


async def _ping_ws_session(session: Any, timeout_sec: float = 1.5) -> bool:
    """Lightweight WebSocket ping liveness probe; returns False if socket is dead/unresponsive."""
    if not _is_ws_session_open(session):
        return False
    ws = getattr(session, "_ws", None)
    ping_fn = getattr(ws, "ping", None) if ws is not None else None
    if not callable(ping_fn):
        return True
    try:
        pong_waiter = await asyncio.wait_for(ping_fn(), timeout=timeout_sec)
        if pong_waiter is not None and asyncio.isfuture(pong_waiter):
            await asyncio.wait_for(pong_waiter, timeout=timeout_sec)
        return _is_ws_session_open(session)
    except Exception:
        return False


def _clean_vocabulary_list(raw_items: Any) -> list[str]:
    """Normalize custom_vocabulary into clean phrases (strips parenthetical prompt notes)."""
    if not raw_items:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        s = str(item or "").strip()
        if not s:
            continue
        # Strip legacy parenthetical annotations like "Orca（常听成：欧卡）" -> "Orca"
        for sep in ("（", "("):
            if sep in s:
                s = s.split(sep, 1)[0].strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out[:1000]


def _encode_pcm_wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    if audio.size == 0:
        return b""
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    pcm16 = (np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


@dataclass
class LiveDictationResult:
    text: str
    ok: bool
    engine: str
    stop_to_final_ms: float
    connect_ms: float
    was_warm: bool
    interim_count: int
    final_count: int
    error: str | None = None
    raw_text: str = ""
    was_polished: bool = False
    polish_ms: float = 0.0
    was_summarized: bool = False
    rollover_count: int = 0
    proactive_relay_count: int = 0


class _ActiveSessionState:
    """Mutable state for a single live dictation session (owned strictly by asyncio loop)."""

    def __init__(
        self,
        session_id: int,
        on_subtitle: Callable[[str], None] | None,
        vad_mode: str,
        transcription_mode: str,
        speech_rms_threshold: float,
        custom_vocabulary: list[str] | None = None,
        turn_speech_rms_threshold: float | None = None,
        turn_min_voiced_chunks: int = 2,
        phonetic_aliases: dict[str, str] | None = None,
        contextual_aliases: bool = True,
        vad_gate: SpeechBandVADGate | None = None,
        on_status: Callable[[str], None] | None = None,
        stall_no_response_sec: float = 2.0,
        segment_relay_sec: float = 45.0,
        voiced_freeze_sec: float = 4.5,
    ) -> None:
        self.session_id = session_id
        self.on_subtitle = on_subtitle
        self.on_status = on_status
        self.vad_mode = vad_mode
        self.transcription_mode = transcription_mode
        self.speech_rms_threshold = speech_rms_threshold
        self.stall_no_response_sec = max(1.2, float(stall_no_response_sec))
        self.segment_relay_sec = max(15.0, float(segment_relay_sec))
        self.voiced_freeze_sec = max(2.5, float(voiced_freeze_sec))
        self.custom_vocabulary: list[str] = list(custom_vocabulary or [])
        self.phonetic_aliases: dict[str, str] = (
            dict(DEFAULT_PHONETIC_ALIASES)
            if phonetic_aliases is None
            else dict(phonetic_aliases)
        )
        self.contextual_aliases: bool = bool(contextual_aliases)
        self.vad_gate: SpeechBandVADGate | None = vad_gate
        self.turn_speech_rms_threshold: float = max(
            speech_rms_threshold,
            float(turn_speech_rms_threshold) if turn_speech_rms_threshold is not None else 0.0015,
        )
        self.turn_min_voiced_chunks: int = max(1, int(turn_min_voiced_chunks))

        self.cm: Any = None
        self.session: Any = None
        self.was_warm: bool = False
        self.standby_age_sec: float = 0.0
        self.connect_ms: float = 0.0
        self.connect_error: str | None = None

        self.ready_event = asyncio.Event()
        self.done_event = asyncio.Event()
        self.rollover_lock = asyncio.Lock()
        self.chunk_queue: asyncio.Queue[tuple[bytes, float] | None] = asyncio.Queue()

        self.sender_task: asyncio.Task[Any] | None = None
        self.receiver_task: asyncio.Task[Any] | None = None
        self.connect_task: asyncio.Task[Any] | None = None

        self.archived_prefix: str = ""
        self.committed_segments: list[str] = []
        self.committed_final: str = ""
        self.active_interim: str = ""
        self.last_emitted_subtitle: str = ""
        self.interim_count: int = 0
        self.final_count: int = 0
        self.turn_complete_count: int = 0
        self.total_server_msgs: int = 0
        self.total_server_events: int = 0
        self.server_speech_active: bool = False

        # Per-turn RMS speech energy gate state (blocks silence/noise/keyclick hallucinations)
        self.turn_voiced_chunks: int = 0
        self.turn_consecutive_voiced: int = 0
        self.turn_max_consecutive_voiced: int = 0
        self.turn_max_rms: float = 0.0
        self.turn_got_final: bool = False
        self.dropped_silent_turns: int = 0

        self.stop_requested: bool = False
        self.end_signal_sent: bool = False
        self.cancelled: bool = False
        self.final_after_stop: bool = False
        self.generation_done_after_stop: bool = False
        self.session_start_mono: float = time.monotonic()
        self.connection_start_mono: float = self.session_start_mono
        self.first_speech_sent_mono: float = 0.0
        self.last_final_mono: float = 0.0
        self.last_speech_sent_mono: float = 0.0
        self.last_recv_mono: float = 0.0
        self.last_text_recv_mono: float = 0.0
        self.voiced_chunks_since_recv: int = 0
        # Architecture B: active-speech-only no-event timer (NEVER ticks during silent pauses!)
        self.voiced_no_event_sec: float = 0.0
        self.last_server_event_pcm_offset: int = 0
        # Offset-tracked uncommitted PCM backup for zero-duplicate rollover / proactive segment relay:
        # stores (start_byte_offset, end_byte_offset, ts, pcm_bytes, gate_rms), pruned on every turn_complete.
        self.pcm_total_bytes: int = 0
        self.committed_pcm_offset: int = 0
        self.last_final_pcm_offset: int = 0
        self.recent_chunks: deque[tuple[int, int, float, bytes, float]] = deque(maxlen=3600)
        self.turn_rms_history: deque[tuple[float, float]] = deque(maxlen=30)
        self.rollover_count: int = 0
        self.proactive_relay_count: int = 0
        self.last_relay_turn_count: int = 0
        self.relay_prewarm_triggered: bool = False
        self.chunks_sent: int = 0
        self.speech_chunks_sent: int = 0
        self.was_gated_silent: bool = True
        self.runtime_error: str | None = None


class GeminiLiveEngine:
    """Real-time Gemini Live Transcribe engine with standby pre-warmed WebSocket pool."""

    def __init__(
        self,
        gemini_cfg: dict[str, Any],
        polish_cfg: dict[str, Any] | None = None,
        *,
        standby_active: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._cfg: dict[str, Any] = {}
        self._polish_cfg_override: dict[str, Any] | None = (
            dict(polish_cfg) if isinstance(polish_cfg, dict) else None
        )
        self._api_key: str = ""
        self._api_key_source: str = "none"
        self._proxy_desc: str = "direct"
        self._client: genai.Client | None = None
        self._config_generation: int = 0
        self._closed: bool = False
        self._standby_allowed: bool = bool(standby_active)

        # Background asyncio event loop thread
        self._loop: asyncio.AbstractEventLoop = asyncio.new_event_loop()
        self._loop_ready = threading.Event()
        self._loop_thread = threading.Thread(
            target=self._run_loop_thread,
            name="gemini-live-loop",
            daemon=True,
        )
        self._loop_thread.start()
        self._loop_ready.wait(timeout=3.0)

        # Asyncio-thread-only state
        self._standby_cm: Any = None
        self._standby_session: Any = None
        self._standby_created_mono: float = 0.0
        self._standby_last_ping_mono: float = 0.0
        self._standby_gen: int = -1
        self._standby_rotation_count: int = 0
        self._standby_wakeup: asyncio.Event | None = None
        self._standby_task: asyncio.Task[Any] | None = None
        self._active: _ActiveSessionState | None = None
        self._next_session_id: int = 0

        self.update_config(gemini_cfg)

        # Start background standby warmer
        fut = asyncio.run_coroutine_threadsafe(self._init_async_tasks(), self._loop)
        try:
            fut.result(timeout=3.0)
        except Exception as exc:
            logger.debug("初始化 GeminiLiveEngine 后台任务异常: %s", exc)

    def _run_loop_thread(self) -> None:
        asyncio.set_event_loop(self._loop)
        install_websockets_connection_lost_guard()
        install_asyncio_ws_exception_handler(self._loop)
        self._loop_ready.set()
        try:
            self._loop.run_forever()
        finally:
            pending = asyncio.all_tasks(self._loop)
            for t in pending:
                t.cancel()
            if pending:
                try:
                    self._loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                except Exception:
                    pass
            self._loop.close()

    async def _init_async_tasks(self) -> None:
        self._standby_wakeup = asyncio.Event()
        self._standby_wakeup.set()
        self._standby_task = asyncio.create_task(self._standby_maintainer_loop())

    def _build_client(self, api_key: str, cfg: dict[str, Any]) -> genai.Client:
        http_kwargs: dict[str, Any] = {
            "api_version": str(cfg.get("api_version", "v1beta")).strip() or "v1beta",
            "retry_options": types.HttpRetryOptions(attempts=1),
        }
        base_url = str(cfg.get("base_url", "")).strip()
        if base_url:
            http_kwargs["base_url"] = base_url
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(**http_kwargs),
        )

    def update_config(
        self,
        gemini_cfg: dict[str, Any],
        polish_cfg: dict[str, Any] | None = None,
    ) -> None:
        proxy_desc = detect_and_apply_proxy(str(gemini_cfg.get("proxy", "auto")))
        api_key, source = resolve_gemini_api_key(gemini_cfg)
        new_client = self._build_client(api_key, gemini_cfg) if api_key else None

        with self._lock:
            old_client = self._client
            self._cfg = dict(gemini_cfg)
            if polish_cfg is not None:
                self._polish_cfg_override = dict(polish_cfg)
            self._api_key = api_key
            self._api_key_source = source
            self._proxy_desc = proxy_desc
            self._client = new_client
            self._config_generation += 1

        if old_client is not None:
            try:
                old_client.close()
            except Exception:
                pass

        # Wake standby maintainer to rebuild standby connection with updated config
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._trigger_standby_refresh)

    def _resolve_polish_cfg(self, gemini_cfg: dict[str, Any]) -> dict[str, Any]:
        """Resolve effective polish config (explicit override -> nested dict -> live config.json)."""
        with self._lock:
            override = dict(self._polish_cfg_override) if self._polish_cfg_override is not None else None
        if override is not None:
            merged = dict(DEFAULT_CONFIG["polish"])
            merged.update(override)
            merged["level"] = normalize_polish_level(merged.get("level", "light"))
            return merged
        if isinstance(gemini_cfg.get("polish"), dict):
            merged = dict(DEFAULT_CONFIG["polish"])
            merged.update(gemini_cfg["polish"])
            merged["level"] = normalize_polish_level(merged.get("level", "light"))
            return merged
        return load_live_polish_config()

    def _trigger_standby_refresh(self) -> None:
        if self._standby_wakeup is not None:
            self._standby_wakeup.set()

    def set_standby_active(self, active: bool) -> None:
        """Enable or pause background standby pre-warming (e.g. when switched to another engine)."""
        with self._lock:
            self._standby_allowed = bool(active)
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._trigger_standby_refresh)

    @property
    def model_name(self) -> str:
        with self._lock:
            return str(self._cfg.get("live_model", DEFAULT_LIVE_MODEL)).strip() or DEFAULT_LIVE_MODEL

    @property
    def rest_model_name(self) -> str:
        with self._lock:
            return str(self._cfg.get("rest_model", DEFAULT_REST_MODEL)).strip() or DEFAULT_REST_MODEL

    @property
    def vad_mode(self) -> str:
        with self._lock:
            m = str(self._cfg.get("vad_mode", "hybrid")).strip().lower()
            return m if m in ("hybrid", "manual") else "hybrid"

    @property
    def transcription_mode(self) -> str:
        with self._lock:
            m = str(self._cfg.get("transcription_mode", "VERBATIM")).strip().upper()
            return m if m in ("VERBATIM", "SMART") else "VERBATIM"

    @property
    def api_key_source(self) -> str:
        with self._lock:
            return self._api_key_source

    @property
    def proxy_description(self) -> str:
        with self._lock:
            return self._proxy_desc

    def is_active(self) -> bool:
        with self._lock:
            return bool(self._cfg.get("enabled", True) and self._client is not None)

    def is_standby_ready(self) -> bool:
        """Non-blocking check whether a pre-warmed Live WebSocket session is ready."""
        if not self._loop.is_running() or self._closed:
            return False
        fut = asyncio.run_coroutine_threadsafe(self._check_standby_ready_coro(), self._loop)
        try:
            return bool(fut.result(timeout=0.5))
        except Exception:
            return False

    async def _check_standby_ready_coro(self) -> bool:
        if self._standby_session is None:
            return False
        _, cfg, gen = self._snapshot_runtime_cfg()
        max_age = max(1.0, min(240.0, float(cfg.get("standby_max_age_sec", 240.0))))
        age = time.monotonic() - self._standby_created_mono
        return (
            self._standby_gen == gen
            and age < max_age
            and _is_ws_session_open(self._standby_session)
        )

    def get_standby_info(self) -> dict[str, Any]:
        """Thread-safe snapshot of standby WebSocket state (for diagnostics & TTL tests)."""
        if not self._loop.is_running() or self._closed:
            return {"ready": False, "age_sec": 0.0, "rotation_count": self._standby_rotation_count, "session_id": 0}
        fut = asyncio.run_coroutine_threadsafe(self._get_standby_info_coro(), self._loop)
        try:
            return dict(fut.result(timeout=0.5))
        except Exception:
            return {"ready": False, "age_sec": 0.0, "rotation_count": self._standby_rotation_count, "session_id": 0}

    async def _get_standby_info_coro(self) -> dict[str, Any]:
        ready = await self._check_standby_ready_coro()
        age = (time.monotonic() - self._standby_created_mono) if self._standby_session is not None else 0.0
        return {
            "ready": ready,
            "age_sec": age,
            "rotation_count": self._standby_rotation_count,
            "session_id": id(self._standby_session) if self._standby_session is not None else 0,
        }

    def has_session_activity(self, session_id: int) -> bool:
        """Return True if the active session already confirmed speech or received any cloud text."""
        if not self._loop.is_running() or self._closed:
            return False
        fut = asyncio.run_coroutine_threadsafe(self._has_session_activity_coro(session_id), self._loop)
        try:
            return bool(fut.result(timeout=0.4))
        except Exception:
            return False

    async def _has_session_activity_coro(self, session_id: int) -> bool:
        st = self._active
        if st is None or st.session_id != session_id:
            return False
        return bool(
            st.speech_chunks_sent > 0
            or st.interim_count > 0
            or st.final_count > 0
            or st.committed_final
            or st.active_interim
            or st.archived_prefix
            or (
                st.vad_gate is not None
                and (st.vad_gate.has_confirmed_speech or st.vad_gate.is_speech_band_active)
            )
        )

    def wait_until_standby_ready(self, timeout_sec: float = 8.0) -> bool:
        """Block up to timeout_sec waiting for standby pre-warm (useful in tests/startup)."""
        deadline = time.monotonic() + max(0.2, float(timeout_sec))
        while time.monotonic() < deadline:
            if self.is_standby_ready():
                return True
            time.sleep(0.1)
        return self.is_standby_ready()

    def _snapshot_runtime_cfg(self) -> tuple[genai.Client | None, dict[str, Any], int]:
        with self._lock:
            return self._client, dict(self._cfg), self._config_generation

    def _build_live_connect_config(self, cfg: dict[str, Any]) -> types.LiveConnectConfig:
        mode = str(cfg.get("transcription_mode", "VERBATIM")).strip().upper()
        if mode not in ("SMART", "VERBATIM"):
            mode = "VERBATIM"

        lang_codes_raw = cfg.get("language_codes")
        if isinstance(lang_codes_raw, list):
            lang_codes = [str(c).strip() for c in lang_codes_raw if str(c).strip()]
        else:
            lang_codes = ["cmn-Hans-CN", "en-US"]

        # NEVER pass custom_vocabulary to cloud Gemini Live SMART mode:
        # biasing decoder logits causes the model to fabricate fluent sentences
        # containing custom_vocabulary terms during pauses/breathing.
        # Hotword normalization is handled purely locally via deterministic phonetic_aliases.
        transcription_cfg = types.AudioTranscriptionConfig(
            mode=mode,
            language_codes=lang_codes,
        )

        kwargs: dict[str, Any] = {
            "response_modalities": ["TEXT"],
            "input_audio_transcription": transcription_cfg,
        }
        vad_mode = str(cfg.get("vad_mode", "hybrid")).strip().lower()
        if vad_mode == "manual":
            kwargs["realtime_input_config"] = types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=True
                )
            )
        else:
            silence_ms = max(600, min(5000, int(cfg.get("vad_silence_duration_ms", 1200))))
            kwargs["realtime_input_config"] = types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=False,
                    silence_duration_ms=silence_ms,
                )
            )
        return types.LiveConnectConfig(**kwargs)

    async def _close_cm_quietly(self, cm: Any) -> None:
        if cm is None:
            return
        try:
            await asyncio.wait_for(cm.__aexit__(None, None, None), timeout=1.2)
        except Exception:
            pass

    async def _open_live_session(
        self,
        client: genai.Client,
        cfg: dict[str, Any],
        timeout_sec: float,
    ) -> tuple[Any, Any, float]:
        model = str(cfg.get("live_model", DEFAULT_LIVE_MODEL)).strip() or DEFAULT_LIVE_MODEL
        live_cfg = self._build_live_connect_config(cfg)
        t0 = time.perf_counter()
        cm = client.aio.live.connect(model=model, config=live_cfg)
        try:
            session = await asyncio.wait_for(cm.__aenter__(), timeout=max(0.4, float(timeout_sec)))
        except Exception:
            # Ensure partial websocket resources aren't leaked if connect aborted
            try:
                await asyncio.wait_for(cm.__aexit__(None, None, None), timeout=0.3)
            except Exception:
                pass
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return cm, session, elapsed_ms

    async def _standby_maintainer_loop(self) -> None:
        backoff = 1.0
        while not self._closed:
            try:
                if self._standby_wakeup is not None:
                    self._standby_wakeup.clear()

                client, cfg, gen = self._snapshot_runtime_cfg()
                with self._lock:
                    standby_allowed = self._standby_allowed
                standby_enabled = bool(cfg.get("standby_enabled", True)) and standby_allowed
                # Hard 240s (4-minute) TTL cap so overnight / idle sockets never go stale
                max_age = max(1.0, min(240.0, float(cfg.get("standby_max_age_sec", 240.0))))

                if not standby_enabled or not cfg.get("enabled", True) or client is None:
                    if self._standby_cm is not None:
                        cm = self._standby_cm
                        self._standby_cm = None
                        self._standby_session = None
                        await self._close_cm_quietly(cm)
                    if self._standby_wakeup is not None:
                        await self._standby_wakeup.wait()
                    continue

                # Do not build a new standby connection during short active recordings, EXCEPT when
                # a long recording is approaching its proactive 45s segment relay boundary so the
                # next relay WebSocket is pre-warmed for a 0ms seamless handoff!
                if self._active is not None:
                    st_act = self._active
                    prewarm_lead = max(10.0, st_act.segment_relay_sec - 15.0)
                    need_relay_prewarm = (
                        not st_act.stop_requested
                        and not st_act.cancelled
                        and (time.monotonic() - st_act.connection_start_mono) >= prewarm_lead
                    )
                    if not need_relay_prewarm:
                        if self._standby_wakeup is not None:
                            try:
                                await asyncio.wait_for(self._standby_wakeup.wait(), timeout=2.0)
                            except asyncio.TimeoutError:
                                pass
                        continue

                now = time.monotonic()
                age = (now - self._standby_created_mono) if self._standby_session is not None else 0.0
                expired = self._standby_session is not None and age >= max_age
                ws_alive = _is_ws_session_open(self._standby_session)

                # Periodic active WebSocket ping check to catch silently half-open sockets
                if (
                    ws_alive
                    and not expired
                    and self._standby_session is not None
                    and (now - self._standby_last_ping_mono) >= 35.0
                ):
                    self._standby_last_ping_mono = now
                    ws_alive = await _ping_ws_session(self._standby_session, timeout_sec=1.5)
                    if not ws_alive:
                        logger.info("Standby Live WebSocket 心跳探测失效，立即后台轮换重建")

                need_new = (
                    self._standby_session is None
                    or self._standby_gen != gen
                    or not ws_alive
                    or expired
                )

                if need_new:
                    had_old = self._standby_cm is not None
                    if self._standby_cm is not None:
                        if expired:
                            logger.info(
                                "Standby Live WebSocket 达到 %.0fs 保鲜上限，后台静默轮换重建...",
                                max_age,
                            )
                        old_cm = self._standby_cm
                        self._standby_cm = None
                        self._standby_session = None
                        await self._close_cm_quietly(old_cm)

                    warm_timeout = max(1.5, float(cfg.get("standby_connect_timeout_sec", 4.5)))
                    try:
                        cm, sess, ms = await self._open_live_session(
                            client, cfg, timeout_sec=warm_timeout
                        )
                        # Verify config hasn't changed and we aren't closed while connecting
                        _, _, latest_gen = self._snapshot_runtime_cfg()
                        if self._closed or latest_gen != gen:
                            await self._close_cm_quietly(cm)
                        else:
                            self._standby_cm = cm
                            self._standby_session = sess
                            self._standby_created_mono = time.monotonic()
                            self._standby_last_ping_mono = self._standby_created_mono
                            self._standby_gen = gen
                            if had_old:
                                self._standby_rotation_count += 1
                            backoff = 1.0
                            t_mode = str(cfg.get("transcription_mode", "VERBATIM")).strip().upper()
                            if t_mode not in ("SMART", "VERBATIM"):
                                t_mode = "VERBATIM"
                            logger.info(
                                "Standby Live WebSocket 预热就绪 (model=%s, mode=%s, vad=%s, ttl=%.0fs, %.0f ms, proxy=%s)",
                                cfg.get("live_model", DEFAULT_LIVE_MODEL),
                                t_mode,
                                cfg.get("vad_mode", "hybrid"),
                                max_age,
                                ms,
                                self._proxy_desc,
                            )
                            warmup_gemini_polish_client(
                                {"gemini": cfg, "polish": self._resolve_polish_cfg(cfg)},
                                gemini_client=client,
                                min_interval_sec=45.0,
                            )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.debug(
                            "Standby Live WebSocket 预热失败，%.1fs 后重试 (%s: %s)",
                            backoff,
                            type(exc).__name__,
                            str(exc)[:140],
                        )
                        if self._standby_wakeup is not None:
                            try:
                                await asyncio.wait_for(
                                    self._standby_wakeup.wait(), timeout=backoff
                                )
                            except asyncio.TimeoutError:
                                pass
                        backoff = min(10.0, backoff * 1.8)
                        continue

                # Standby is healthy — wake before TTL expiry or every 12s for liveness check
                remaining = max(0.15, max_age - (time.monotonic() - self._standby_created_mono))
                sleep_timeout = min(12.0, remaining + 0.05)
                if self._standby_wakeup is not None:
                    try:
                        await asyncio.wait_for(self._standby_wakeup.wait(), timeout=sleep_timeout)
                    except asyncio.TimeoutError:
                        pass
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("Standby 维护循环异常: %s", exc)
                await asyncio.sleep(2.0)

        # Shutdown cleanup
        if self._standby_cm is not None:
            cm = self._standby_cm
            self._standby_cm = None
            self._standby_session = None
            await self._close_cm_quietly(cm)

    # ------------------------------------------------------------------
    # Public thread-safe dictation lifecycle API
    # ------------------------------------------------------------------

    def start_session(
        self,
        on_subtitle: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> int:
        """Begin a new live streaming dictation session (non-blocking; 0ms if standby is warm)."""
        if self._closed or not self._loop.is_running():
            return 0
        fut = asyncio.run_coroutine_threadsafe(
            self._start_active_coro(on_subtitle, on_status), self._loop
        )
        try:
            return int(fut.result(timeout=1.0))
        except Exception as exc:
            logger.warning("启动 Live 会话异常: %s", exc)
            return 0

    def push_pcm(self, session_id: int, pcm16_bytes: bytes, rms: float = 0.0) -> None:
        """Push a ~100ms 16kHz 16-bit mono PCM chunk into the active Live WebSocket stream."""
        if not pcm16_bytes or self._closed or not self._loop.is_running():
            return
        self._loop.call_soon_threadsafe(
            self._enqueue_pcm_in_loop, session_id, pcm16_bytes, float(rms)
        )

    def _enqueue_pcm_in_loop(self, session_id: int, pcm16_bytes: bytes, rms: float) -> None:
        st = self._active
        if st is None or st.session_id != session_id or st.cancelled or st.stop_requested:
            return
        try:
            st.chunk_queue.put_nowait((pcm16_bytes, rms))
        except Exception:
            pass

    def finish_session(
        self,
        session_id: int,
        full_audio: np.ndarray | None = None,
        sample_rate: int = 16000,
    ) -> LiveDictationResult:
        """Signal end-of-speech and wait for finalized SMART transcript (<= 2.5s hard timeout)."""
        if self._closed or not self._loop.is_running():
            return LiveDictationResult(
                text="",
                ok=False,
                engine="gemini_live",
                stop_to_final_ms=0.0,
                connect_ms=0.0,
                was_warm=False,
                interim_count=0,
                final_count=0,
                error="引擎已关闭",
            )

        client, cfg, _ = self._snapshot_runtime_cfg()
        fin_timeout = max(0.5, min(2.8, float(cfg.get("finalize_timeout_sec", 2.5))))
        conn_timeout = max(0.5, min(3.0, float(cfg.get("connect_timeout_sec", 2.6))))
        fut = asyncio.run_coroutine_threadsafe(
            self._finish_active_coro(session_id, fin_timeout),
            self._loop,
        )
        try:
            res = fut.result(timeout=fin_timeout + conn_timeout + 1.0)
        except concurrent.futures.TimeoutError:
            res = LiveDictationResult(
                text="",
                ok=False,
                engine=f"gemini_live:{self.model_name}",
                stop_to_final_ms=fin_timeout * 1000.0,
                connect_ms=0.0,
                was_warm=False,
                interim_count=0,
                final_count=0,
                error="网络超时，请重试",
            )
        except Exception as exc:
            res = LiveDictationResult(
                text="",
                ok=False,
                engine=f"gemini_live:{self.model_name}",
                stop_to_final_ms=0.0,
                connect_ms=0.0,
                was_warm=False,
                interim_count=0,
                final_count=0,
                error=f"网络超时，请重试 ({type(exc).__name__})",
            )

        # Optional fast backup REST channel (`gemini-3.5-transcribe`) ONLY if WS failed completely
        # AND fast REST backup is explicitly enabled AND within strict short timeout budget.
        if (
            not res.ok
            and full_audio is not None
            and full_audio.size > 0
            and bool(cfg.get("rest_backup_enabled", False))
            and res.stop_to_final_ms < 1200.0
        ):
            backup = self._transcribe_rest_backup(full_audio, sample_rate=sample_rate)
            if backup.ok:
                res = backup

        # Post-stop full-transcript contextual polish (preserves `res.raw_text` for debugging/comparison)
        if res.ok and res.text:
            res.raw_text = res.text
            polish_cfg = self._resolve_polish_cfg(cfg)
            polish_level = normalize_polish_level(polish_cfg.get("level", "light"))
            if polish_cfg.get("enabled", True) and polish_level != "off":
                p_res = polish_full_transcript(
                    res.text,
                    {
                        "mode": "gemini_live",
                        "gemini": cfg,
                        "polish": polish_cfg,
                    },
                    gemini_client=client,
                    engine_mode="gemini_live",
                )
                res.text = p_res.text
                res.was_polished = p_res.was_polished
                res.was_summarized = p_res.was_summarized
                res.polish_ms = p_res.elapsed_ms
                res.stop_to_final_ms += p_res.elapsed_ms
                if p_res.was_polished and p_res.model:
                    suffix = "+summary" if p_res.was_summarized else ""
                    res.engine = f"{res.engine}+polish:{p_res.model}{suffix}"

        return res

    def cancel_session(self, session_id: int | None = None) -> None:
        """Immediately abort active Live session (e.g. Esc pressed) and re-warm standby."""
        if self._closed or not self._loop.is_running():
            return
        asyncio.run_coroutine_threadsafe(self._cancel_active_coro(session_id), self._loop)

    # ------------------------------------------------------------------
    # Asyncio-loop internals
    # ------------------------------------------------------------------

    async def _start_active_coro(
        self,
        on_subtitle: Callable[[str], None] | None,
        on_status: Callable[[str], None] | None = None,
    ) -> int:
        # Clean up any stray previous active session
        if self._active is not None:
            await self._teardown_active(self._active)
            self._active = None

        self._next_session_id += 1
        sid = self._next_session_id
        client, cfg, gen = self._snapshot_runtime_cfg()
        vad_mode = str(cfg.get("vad_mode", "hybrid")).strip().lower()
        if vad_mode not in ("hybrid", "manual"):
            vad_mode = "hybrid"
        transcription_mode = str(cfg.get("transcription_mode", "VERBATIM")).strip().upper()
        if transcription_mode not in ("SMART", "VERBATIM"):
            transcription_mode = "VERBATIM"
        speech_rms = max(0.0005, float(cfg.get("speech_rms_threshold", 0.0012)))
        turn_speech_rms = max(speech_rms, float(cfg.get("turn_speech_rms_threshold", 0.0015)))
        turn_min_voiced = max(1, int(cfg.get("turn_min_voiced_chunks", 2)))
        stall_no_response_sec = max(1.2, float(cfg.get("stall_no_response_sec", 2.0)))
        segment_relay_sec = max(15.0, float(cfg.get("segment_relay_sec", 45.0)))
        voiced_freeze_sec = max(2.5, float(cfg.get("voiced_freeze_sec", 4.5)))
        raw_aliases = cfg.get("phonetic_aliases")
        phonetic_aliases = (
            dict(raw_aliases) if isinstance(raw_aliases, dict) else dict(DEFAULT_PHONETIC_ALIASES)
        )
        contextual_aliases = bool(cfg.get("contextual_aliases_enabled", True))
        vad_gate: SpeechBandVADGate | None = create_speech_vad_gate(
            cfg,
            default_silence_ms=1200,
            min_zero_tail_ms=1500,
            min_silence_ms=600,
        )

        st = _ActiveSessionState(
            session_id=sid,
            on_subtitle=on_subtitle,
            vad_mode=vad_mode,
            transcription_mode=transcription_mode,
            speech_rms_threshold=speech_rms,
            custom_vocabulary=[],
            turn_speech_rms_threshold=turn_speech_rms,
            turn_min_voiced_chunks=turn_min_voiced,
            phonetic_aliases=phonetic_aliases,
            contextual_aliases=contextual_aliases,
            vad_gate=vad_gate,
            on_status=on_status,
            stall_no_response_sec=stall_no_response_sec,
            segment_relay_sec=segment_relay_sec,
            voiced_freeze_sec=voiced_freeze_sec,
        )
        self._active = st

        if not cfg.get("enabled", True) or client is None:
            st.connect_error = "未配置有效的 Gemini API Key"
            st.ready_event.set()
            return sid

        # Keep Gemini polish HTTPS socket warm while user is dictating (0 tokens, non-blocking)
        warmup_gemini_polish_client(
            {"gemini": cfg, "polish": self._resolve_polish_cfg(cfg)},
            gemini_client=client,
            min_interval_sec=45.0,
        )

        # Fast path: grab pre-warmed standby WebSocket session in 0 ms ONLY if strictly fresh (< max_age) & OPEN!
        max_age = max(1.0, min(240.0, float(cfg.get("standby_max_age_sec", 240.0))))
        standby_age = (
            (time.monotonic() - self._standby_created_mono)
            if self._standby_session is not None
            else max_age + 1.0
        )
        if (
            self._standby_session is not None
            and self._standby_gen == gen
            and _is_ws_session_open(self._standby_session)
            and standby_age < max_age
        ):
            st.cm = self._standby_cm
            st.session = self._standby_session
            st.was_warm = True
            st.standby_age_sec = standby_age
            st.connect_ms = 0.0
            now_warm = time.monotonic()
            st.last_recv_mono = now_warm
            st.connection_start_mono = now_warm
            self._standby_cm = None
            self._standby_session = None
            st.ready_event.set()
            self._emit_status(st, "connected")
            st.receiver_task = asyncio.create_task(self._receiver_loop(st, st.session))
            st.sender_task = asyncio.create_task(self._sender_loop(st))
            logger.info(
                "复用预热 Standby Live WebSocket (sid=%d, age=%.1fs, 0ms 建连, vad=%s)",
                sid,
                standby_age,
                vad_mode,
            )
            return sid

        # Discard stale/closed standby socket if one was sitting around
        if self._standby_cm is not None:
            stale_cm = self._standby_cm
            self._standby_cm = None
            self._standby_session = None
            logger.info(
                "丢弃已过期/断开的 Standby 连接 (age=%.1fs, ttl=%.0fs)，立即建立全新 Live 连接",
                standby_age,
                max_age,
            )
            asyncio.create_task(self._close_cm_quietly(stale_cm))

        # Cold path: connect asynchronously in background while audio chunks buffer in st.chunk_queue
        self._emit_status(st, "connecting")
        connect_timeout = max(0.5, min(3.0, float(cfg.get("connect_timeout_sec", 2.6))))
        st.connect_task = asyncio.create_task(
            self._cold_connect_and_start(st, client, cfg, connect_timeout)
        )
        return sid

    @staticmethod
    def _emit_status(st: _ActiveSessionState, status: str) -> None:
        cb = st.on_status
        if cb is None or st.cancelled:
            return
        try:
            cb(status)
        except Exception as exc:
            logger.debug("推送连接状态回调异常: %s", exc)

    async def _cold_connect_and_start(
        self,
        st: _ActiveSessionState,
        client: genai.Client,
        cfg: dict[str, Any],
        timeout_sec: float,
    ) -> None:
        try:
            cm, sess, ms = await self._open_live_session(client, cfg, timeout_sec=timeout_sec)
            if st.cancelled:
                await self._close_cm_quietly(cm)
                return
            st.cm = cm
            st.session = sess
            st.was_warm = False
            st.connect_ms = ms
            now_cold = time.monotonic()
            st.last_recv_mono = now_cold
            st.connection_start_mono = now_cold
            st.ready_event.set()
            self._emit_status(st, "connected")
            st.receiver_task = asyncio.create_task(self._receiver_loop(st, sess))
            st.sender_task = asyncio.create_task(self._sender_loop(st))
            logger.info(
                "冷启动 Live WebSocket 建连成功 (sid=%d, %.0f ms, vad=%s)",
                st.session_id,
                ms,
                st.vad_mode,
            )
        except asyncio.CancelledError:
            st.connect_error = "已取消"
            st.ready_event.set()
        except Exception as exc:
            st.connect_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            logger.warning("Live WebSocket 建连失败 (sid=%d): %s", st.session_id, st.connect_error)
            st.ready_event.set()

    async def _take_prewarmed_or_open_session(
        self,
        client: genai.Client,
        cfg: dict[str, Any],
        gen: int,
        connect_timeout: float,
    ) -> tuple[Any, Any, float, bool]:
        """Pop fresh pre-warmed standby WS in 0ms if available, otherwise open a new Live WS."""
        max_age = max(1.0, min(240.0, float(cfg.get("standby_max_age_sec", 240.0))))
        if (
            self._standby_session is not None
            and self._standby_gen == gen
            and _is_ws_session_open(self._standby_session)
            and (time.monotonic() - self._standby_created_mono) < max_age
        ):
            cm = self._standby_cm
            sess = self._standby_session
            self._standby_cm = None
            self._standby_session = None
            return cm, sess, 0.0, True
        cm, sess, ms = await self._open_live_session(client, cfg, timeout_sec=connect_timeout)
        return cm, sess, ms, False

    async def _proactive_segment_relay(
        self,
        st: _ActiveSessionState,
        trigger: str = "turn_complete_after_45s",
    ) -> bool:
        """Architecture A: Seamless background Live WS relay at natural pauses after >= 45s.

        Keeps every single cloud Live WebSocket well under Google's 120s stream-freeze wall
        and prevents SMART mode from dropping earlier details in long multi-minute sessions.
        Zero HUD flicker (`reconnecting` is NOT emitted) and 300ms pre-roll safety preserved.
        """
        async with st.rollover_lock:
            client, cfg, gen = self._snapshot_runtime_cfg()
            if client is None or st.cancelled or st.stop_requested:
                return False
            now = time.monotonic()
            if (now - st.connection_start_mono) < st.segment_relay_sec:
                return False
            if st.active_interim or st.server_speech_active:
                return False
            if (
                trigger in ("idle_pause_after_45s", "pause_after_45s")
                and st.vad_gate is not None
                and st.vad_gate.is_speech_band_active
            ):
                return False

            # Archive finalized text into committed_segments + archived_prefix
            if st.committed_final:
                st.committed_segments.append(st.committed_final)
                st.archived_prefix = deduplicate_overlap(st.archived_prefix, st.committed_final)
            st.committed_final = ""
            st.active_interim = ""
            committed_offset = st.committed_pcm_offset

            try:
                connect_timeout = max(3.5, float(cfg.get("standby_connect_timeout_sec", 4.5)))
                new_cm, new_sess, ms, was_warm = await self._take_prewarmed_or_open_session(
                    client, cfg, gen, connect_timeout
                )
            except Exception as exc:
                logger.warning(
                    "长语音分段接力建连失败，保持原连接继续 (sid=%d, trigger=%s): %s",
                    st.session_id,
                    trigger,
                    type(exc).__name__,
                )
                return False

            if st.cancelled or st.stop_requested:
                await self._close_cm_quietly(new_cm)
                return False

            # Replay any uncommitted PCM (including 300ms pre-roll if speech started during switch)
            replay_entries = [
                (pcm, rms)
                for _, end_off, _, pcm, rms in st.recent_chunks
                if end_off > committed_offset
            ]

            old_cm = st.cm
            old_recv = st.receiver_task
            st.cm = new_cm
            st.session = new_sess
            st.runtime_error = None
            st.proactive_relay_count += 1
            now_done = time.monotonic()
            st.connection_start_mono = now_done
            st.last_relay_turn_count = st.turn_complete_count
            st.relay_prewarm_triggered = False
            st.last_recv_mono = now_done
            st.voiced_chunks_since_recv = 0
            st.voiced_no_event_sec = 0.0
            st.last_server_event_pcm_offset = st.pcm_total_bytes
            st.server_speech_active = False

            cur_task = asyncio.current_task()
            if old_recv is not None and old_recv is not cur_task and not old_recv.done():
                old_recv.cancel()
            if old_cm is not None:
                asyncio.create_task(self._close_cm_quietly(old_cm))

            st.receiver_task = asyncio.create_task(self._receiver_loop(st, new_sess))
            if st.vad_mode == "manual":
                await new_sess.send_realtime_input(activity_start=types.ActivityStart())

            st.turn_voiced_chunks = 0
            st.turn_consecutive_voiced = 0
            st.turn_max_consecutive_voiced = 0
            st.turn_max_rms = 0.0
            st.turn_got_final = False
            for idx, (pcm_bytes, rms) in enumerate(replay_entries):
                if st.cancelled:
                    break
                await new_sess.send_realtime_input(
                    audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
                )
                self._record_chunk_for_turn_gate(st, rms)
                # Pace larger replays gently so Gemini Live's streaming VAD never overflows on 500x bursts
                if len(replay_entries) > 8 and idx > 0 and idx % 4 == 0:
                    await asyncio.sleep(0.015)

            logger.info(
                "长语音主动分段无感接力完成 (sid=%d, trigger=%s, relay=#%d, warm=%s, %.0fms, replayed=%d chunks, segments=%d)",
                st.session_id,
                trigger,
                st.proactive_relay_count,
                was_warm,
                ms,
                len(replay_entries),
                len(st.committed_segments),
            )
            return True

    async def _rollover_stalled_session(
        self,
        st: _ActiveSessionState,
        reason: str = "stalled",
        replay_all: bool = False,
        failed_session: Any = None,
        allow_after_stop: bool = False,
        replay_from_offset: int | None = None,
        preserve_interim_on_replay: bool = False,
    ) -> bool:
        """Seamlessly replace a dead/expired/frozen Live WebSocket and replay only untranscribed PCM."""
        async with st.rollover_lock:
            client, cfg, gen = self._snapshot_runtime_cfg()
            if client is None or st.cancelled:
                return False
            if st.stop_requested and not allow_after_stop:
                return False
            # If another task already rolled over past `failed_session`, reuse the new healthy session
            if failed_session is not None and st.session is not failed_session and _is_ws_session_open(st.session):
                return True
            if st.rollover_count >= 3:
                return False

            self._emit_status(st, "reconnecting")

            # Snapshot already-finalized text into archived_prefix with overlap dedup so zero earlier words are lost.
            # When `preserve_interim_on_replay=True` (Architecture B freeze recovery), we ALSO lock in `active_interim`
            # because we only replay PCM strictly AFTER `last_server_event_pcm_offset` (not the earlier interim audio).
            if st.committed_final:
                st.committed_segments.append(st.committed_final)
                st.archived_prefix = deduplicate_overlap(st.archived_prefix, st.committed_final)
            pending_interim = st.active_interim
            if preserve_interim_on_replay and pending_interim:
                st.archived_prefix = deduplicate_overlap(st.archived_prefix, pending_interim)
                pending_interim = ""
            st.committed_final = ""
            st.active_interim = ""

            committed_offset = st.committed_pcm_offset
            effective_offset = (
                max(committed_offset, int(replay_from_offset))
                if replay_from_offset is not None
                else committed_offset
            )
            should_replay_all = bool(replay_all or st.total_server_events == 0)

            try:
                connect_timeout = max(3.5, float(cfg.get("standby_connect_timeout_sec", 4.5)))
                new_cm, new_sess, ms, was_warm = await self._take_prewarmed_or_open_session(
                    client, cfg, gen, connect_timeout
                )
            except Exception as exc:
                logger.warning(
                    "Live 会话无感重连失败 (sid=%d, reason=%s): %s: %s",
                    st.session_id,
                    reason,
                    type(exc).__name__,
                    str(exc)[:120],
                )
                return False

            if st.cancelled:
                await self._close_cm_quietly(new_cm)
                return False

            # CRITICAL: Only replay uncommitted/untranscribed PCM strictly AFTER `effective_offset`
            # (`committed_pcm_offset` or `last_server_event_pcm_offset`) so already-transcribed text NEVER duplicates!
            # When `total_server_events == 0`, `committed_offset` is 0 so all buffered onset PCM is replayed.
            if should_replay_all and effective_offset == 0:
                replay_entries = [(pcm, rms) for _, _, _, pcm, rms in st.recent_chunks]
            else:
                # Include a tiny 300ms (9600 bytes) pre-roll lookback bounded by `committed_pcm_offset`
                # when recovering mid-turn from a voiced stream freeze so no boundary syllable clips.
                lookback_offset = (
                    max(committed_offset, effective_offset - 9600)
                    if preserve_interim_on_replay
                    else effective_offset
                )
                replay_entries = [
                    (pcm, rms)
                    for _, end_off, _, pcm, rms in st.recent_chunks
                    if end_off > lookback_offset
                ]

            if not replay_entries and pending_interim:
                st.archived_prefix = deduplicate_overlap(st.archived_prefix, pending_interim)

            old_cm = st.cm
            old_recv = st.receiver_task
            st.cm = new_cm
            st.session = new_sess
            st.runtime_error = None
            st.rollover_count += 1
            now = time.monotonic()
            st.connection_start_mono = now
            st.relay_prewarm_triggered = False
            st.last_recv_mono = now
            st.first_speech_sent_mono = now if replay_entries else 0.0
            st.voiced_chunks_since_recv = 0
            st.voiced_no_event_sec = 0.0
            if st.total_server_events > 0:
                st.last_server_event_pcm_offset = st.pcm_total_bytes
            else:
                st.last_server_event_pcm_offset = 0
            st.server_speech_active = False

            cur_task = asyncio.current_task()
            if old_recv is not None and old_recv is not cur_task and not old_recv.done():
                old_recv.cancel()
            if old_cm is not None:
                asyncio.create_task(self._close_cm_quietly(old_cm))

            st.receiver_task = asyncio.create_task(self._receiver_loop(st, new_sess))
            if st.vad_mode == "manual":
                await new_sess.send_realtime_input(activity_start=types.ActivityStart())

            st.turn_voiced_chunks = 0
            st.turn_consecutive_voiced = 0
            st.turn_max_consecutive_voiced = 0
            st.turn_max_rms = 0.0
            st.turn_got_final = False
            for idx, (pcm_bytes, rms) in enumerate(replay_entries):
                if st.cancelled:
                    break
                await new_sess.send_realtime_input(
                    audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
                )
                self._record_chunk_for_turn_gate(st, rms)
                # Pace larger replays gently so Gemini Live's streaming VAD never overflows on 500x bursts
                if len(replay_entries) > 8 and idx > 0 and idx % 4 == 0:
                    await asyncio.sleep(0.015)

            now_after = time.monotonic()
            st.connection_start_mono = now_after
            st.last_recv_mono = now_after
            st.voiced_chunks_since_recv = 0
            st.voiced_no_event_sec = 0.0

            self._emit_status(st, "connected")
            logger.info(
                "Live 会话已无感重连并补推内存音频 (sid=%d, reason=%s, rollover=#%d, %.0fms, replayed=%d chunks)",
                st.session_id,
                reason,
                st.rollover_count,
                ms,
                len(replay_entries),
            )
            return True

    @staticmethod
    def _record_chunk_for_turn_gate(st: _ActiveSessionState, rms: float) -> None:
        """Record per-chunk RMS energy for the current active turn's speech gate."""
        if rms > st.turn_max_rms:
            st.turn_max_rms = rms
        if rms >= st.turn_speech_rms_threshold:
            st.turn_voiced_chunks += 1
            st.turn_consecutive_voiced += 1
            if st.turn_consecutive_voiced > st.turn_max_consecutive_voiced:
                st.turn_max_consecutive_voiced = st.turn_consecutive_voiced
        else:
            st.turn_consecutive_voiced = 0

    @staticmethod
    def _turn_has_valid_speech(st: _ActiveSessionState) -> bool:
        """Return True if the current turn contains genuine speech rather than silence/noise/keyclicks."""
        if st.chunks_sent == 0:
            return True
        return (
            st.turn_max_consecutive_voiced >= st.turn_min_voiced_chunks
            or st.turn_voiced_chunks >= st.turn_min_voiced_chunks + 1
        )

    @classmethod
    def _reset_turn_speech_stats(cls, st: _ActiveSessionState, now: float) -> None:
        """Reset turn RMS gate counters after a turn closes, preserving a brief 0.30s lookback."""
        st.turn_voiced_chunks = 0
        st.turn_consecutive_voiced = 0
        st.turn_max_consecutive_voiced = 0
        st.turn_max_rms = 0.0
        if not st.stop_requested and st.turn_rms_history:
            lookback_cutoff = now - 0.30
            for ts, rms in st.turn_rms_history:
                if ts >= lookback_cutoff:
                    cls._record_chunk_for_turn_gate(st, rms)

    async def _send_chunk_with_recovery(
        self,
        st: _ActiveSessionState,
        out_pcm: bytes,
        eff_rms: float,
        is_real_speech: bool,
    ) -> bool:
        """Record chunk into offset-tracked uncommitted backup, send over Live WS, and rollover only on real socket error."""
        if st.cancelled:
            return False
        now = time.monotonic()
        if is_real_speech and st.was_gated_silent:
            st.was_gated_silent = False
            st.last_recv_mono = max(st.last_recv_mono, now - 0.5)

        gate_rms = eff_rms if is_real_speech else 0.0
        # Always archive into offset-tracked uncommitted backup BEFORE sending so even a failing chunk is replayed!
        start_off = st.pcm_total_bytes
        end_off = start_off + len(out_pcm)
        st.pcm_total_bytes = end_off
        st.recent_chunks.append((start_off, end_off, now, out_pcm, gate_rms))
        st.turn_rms_history.append((now, gate_rms))
        st.chunks_sent += 1
        self._record_chunk_for_turn_gate(st, gate_rms)
        if is_real_speech:
            st.speech_chunks_sent += 1
            speech_band_active = (
                st.vad_gate is not None and st.vad_gate.is_speech_band_active
            )
            if eff_rms >= st.speech_rms_threshold or speech_band_active:
                if st.first_speech_sent_mono <= 0.0:
                    st.first_speech_sent_mono = now
                st.last_speech_sent_mono = now
                st.voiced_chunks_since_recv += 1
                # Architecture B: tick voiced-only freeze timer (duration of voiced PCM chunk).
                # Silence/pause chunks NEVER enter this branch, preventing false pause reconnects!
                chunk_sec = (len(out_pcm) / 32000.0) if out_pcm else 0.1
                st.voiced_no_event_sec += chunk_sec

        session = st.session
        if session is None:
            return False

        try:
            await session.send_realtime_input(
                audio=types.Blob(data=out_pcm, mime_type="audio/pcm;rate=16000")
            )
            return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # If a proactive segment relay just swapped `st.session` while this chunk was in-flight
            # on the retiring socket, transparently forward this chunk to the brand-new live session!
            if not st.cancelled and st.session is not None and st.session is not session and _is_ws_session_open(st.session):
                try:
                    await st.session.send_realtime_input(
                        audio=types.Blob(data=out_pcm, mime_type="audio/pcm;rate=16000")
                    )
                    return True
                except Exception:
                    pass
            logger.warning(
                "Live WebSocket 推流异常 (sid=%d, events=%d, committed_off=%d, %s: %s)，触发无感重连并仅补推未定稿音频...",
                st.session_id,
                st.total_server_events,
                st.committed_pcm_offset,
                type(exc).__name__,
                str(exc)[:120],
            )
            if not st.cancelled and st.rollover_count < 3:
                recovered = await self._rollover_stalled_session(
                    st,
                    reason=f"send_error:{type(exc).__name__}",
                    replay_all=(st.total_server_events == 0),
                    failed_session=session,
                    allow_after_stop=st.stop_requested,
                )
                if recovered:
                    return True
            st.runtime_error = f"send:{type(exc).__name__}: {str(exc)[:140]}"
            st.done_event.set()
            return False

    async def _sender_loop(self, st: _ActiveSessionState) -> None:
        if st.session is None:
            return
        try:
            st.last_recv_mono = time.monotonic()
            if st.vad_mode == "manual":
                try:
                    await st.session.send_realtime_input(activity_start=types.ActivityStart())
                except Exception as exc:
                    recovered = await self._rollover_stalled_session(
                        st,
                        reason=f"activity_start_err:{type(exc).__name__}",
                        replay_all=True,
                        failed_session=st.session,
                    )
                    if not recovered:
                        raise

            while not st.cancelled:
                item = await st.chunk_queue.get()
                if item is None:
                    if st.vad_gate is not None and st.session is not None and not st.cancelled:
                        for tail_pcm, tail_rms, is_real in st.vad_gate.flush_on_stop():
                            ok = await self._send_chunk_with_recovery(st, tail_pcm, tail_rms, is_real)
                            if not ok:
                                break
                    break
                pcm_bytes, rms = item
                if st.cancelled:
                    break
                if st.session is None:
                    break

                if st.vad_gate is not None:
                    emitted = st.vad_gate.process_chunk(pcm_bytes)
                    if not emitted:
                        if st.vad_gate.is_speech_band_active:
                            st.was_gated_silent = False
                        elif st.vad_gate.state == "idle_silent":
                            st.was_gated_silent = True
                        # During genuine silence pauses past 45s (NEVER while speech-band is active!),
                        # check proactive segment relay!
                        now_idle = time.monotonic()
                        if (
                            not st.stop_requested
                            and not st.relay_prewarm_triggered
                            and (now_idle - st.connection_start_mono) >= max(10.0, st.segment_relay_sec - 15.0)
                        ):
                            st.relay_prewarm_triggered = True
                            self._trigger_standby_refresh()
                        if (
                            not st.stop_requested
                            and st.was_gated_silent
                            and not st.vad_gate.is_speech_band_active
                            and st.vad_gate.consecutive_true_silent_chunks >= 3
                            and not st.active_interim
                            and not st.server_speech_active
                            and st.turn_complete_count > st.last_relay_turn_count
                            and (now_idle - st.connection_start_mono) >= st.segment_relay_sec
                        ):
                            await self._proactive_segment_relay(st, trigger="idle_pause_after_45s")
                        continue
                else:
                    emitted = [(pcm_bytes, rms, rms >= st.speech_rms_threshold)]

                send_failed = False
                for out_pcm, eff_rms, is_real_speech in emitted:
                    if st.cancelled:
                        break
                    ok = await self._send_chunk_with_recovery(st, out_pcm, eff_rms, is_real_speech)
                    if not ok:
                        send_failed = True
                        break
                if send_failed:
                    break

                if st.vad_gate is not None:
                    if st.vad_gate.is_speech_band_active:
                        st.was_gated_silent = False
                    elif st.vad_gate.state == "idle_silent":
                        st.was_gated_silent = True

                now = time.monotonic()

                # Architecture A pre-warm trigger: wake standby maintainer 15s before 45s relay boundary
                if (
                    not st.stop_requested
                    and not st.relay_prewarm_triggered
                    and (now - st.connection_start_mono) >= max(10.0, st.segment_relay_sec - 15.0)
                ):
                    st.relay_prewarm_triggered = True
                    self._trigger_standby_refresh()

                # Architecture A proactive relay during genuine natural pause after >= 45s
                if (
                    not st.stop_requested
                    and st.was_gated_silent
                    and (
                        st.vad_gate is None
                        or (
                            not st.vad_gate.is_speech_band_active
                            and st.vad_gate.consecutive_true_silent_chunks >= 3
                        )
                    )
                    and not st.active_interim
                    and not st.server_speech_active
                    and st.turn_complete_count > st.last_relay_turn_count
                    and (now - st.connection_start_mono) >= st.segment_relay_sec
                ):
                    await self._proactive_segment_relay(st, trigger="pause_after_45s")

                # Startup Dead-Standby Watchdog ONLY:
                # Strictly permitted ONLY on aged pre-warmed Standby sockets (`st.was_warm` and
                # `standby_age_sec >= 15.0`) when `total_server_events == 0` within the initial 3.0s window!
                # Fresh (<15s) sockets playing pure BGM before human speech MUST NOT be killed early;
                # genuinely frozen streams are still caught by the 4.5s voiced-freeze Watchdog below.
                if (
                    not st.stop_requested
                    and st.was_warm
                    and st.standby_age_sec >= 15.0
                    and st.rollover_count == 0
                    and st.total_server_events == 0
                    and st.first_speech_sent_mono > 0.0
                    and (now - st.session_start_mono) <= 3.0
                    and (now - st.first_speech_sent_mono) >= st.stall_no_response_sec
                    and st.voiced_chunks_since_recv >= 10
                ):
                    logger.warning(
                        "开麦初期 %.1fs 内收到 0 次云端响应 (sid=%d, voiced=%d)，判定 Standby 假死并换连补推...",
                        now - st.first_speech_sent_mono,
                        st.session_id,
                        st.voiced_chunks_since_recv,
                    )
                    recovered = await self._rollover_stalled_session(
                        st,
                        reason="zero_response_initial_3s",
                        replay_all=True,
                        failed_session=st.session,
                    )
                    if not recovered:
                        st.voiced_chunks_since_recv = 0
                # Architecture B (Voiced-Only Stream Freeze Self-Heal):
                # Silent pauses NEVER increment `voiced_no_event_sec` (0 false pause reconnects!).
                # Requires BOTH audio-duration freeze (`voiced_no_event_sec >= 4.5s`) AND real wall-clock
                # elapsed time on the current connection (`conn_age >= 4.5s`, `since_recv >= 4.5s`) so
                # post-reconnect backlog bursts NEVER cause a rollover storm on a brand-new socket.
                # When `total_server_events == 0` (e.g. continuous BGM before user starts speaking),
                # use a wider threshold (>= 8.0s) and allow AT MOST ONE zero-event rollover (`rollover_count == 0`)
                # so a healthy socket waiting through a BGM intro is never killed mid-first-sentence.
                elif (
                    not st.stop_requested
                    and (
                        (
                            st.total_server_events > 0
                            and st.rollover_count < 3
                            and st.voiced_no_event_sec >= st.voiced_freeze_sec
                            and (now - st.connection_start_mono) >= st.voiced_freeze_sec
                            and (now - st.last_recv_mono) >= st.voiced_freeze_sec
                        )
                        or (
                            st.total_server_events == 0
                            and st.rollover_count == 0
                            and st.voiced_no_event_sec >= max(st.voiced_freeze_sec, 8.0)
                            and (now - st.connection_start_mono) >= max(st.voiced_freeze_sec, 8.0)
                        )
                    )
                ):
                    had_events = st.total_server_events > 0
                    logger.warning(
                        "检测到连续开口说话 %.1fs 收到 0 次云端事件（疑似云端卡流冻死, sid=%d, conn_age=%.1fs, events=%d），秒切新连接并仅补发未转写尾段...",
                        st.voiced_no_event_sec,
                        st.session_id,
                        now - st.connection_start_mono,
                        st.total_server_events,
                    )
                    recovered = await self._rollover_stalled_session(
                        st,
                        reason="voiced_freeze_over_4.5s",
                        replay_all=(not had_events),
                        replay_from_offset=(
                            max(st.committed_pcm_offset, st.last_server_event_pcm_offset)
                            if had_events
                            else 0
                        ),
                        failed_session=st.session,
                        preserve_interim_on_replay=had_events,
                    )
                    if not recovered:
                        st.voiced_no_event_sec = 0.0
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            st.runtime_error = f"send:{type(exc).__name__}: {str(exc)[:140]}"
            logger.warning("Live WebSocket 发送音频异常 (sid=%d): %s", st.session_id, st.runtime_error)
            st.done_event.set()

    async def _receiver_loop(self, st: _ActiveSessionState, session: Any = None) -> None:
        if session is None:
            session = st.session
        if session is None:
            return
        try:
            # CRITICAL: `session.receive()` breaks after EVERY `turn_complete` / `interaction_status=IDLE`.
            # Outer while-loop guarantees we keep consuming Turn 2, Turn 3, ... across arbitrary user pauses!
            while not st.cancelled and st.session is session:
                got_any = False
                async for resp in session.receive():
                    got_any = True
                    if st.cancelled or st.session is not session:
                        break
                    now = time.monotonic()
                    st.total_server_events += 1
                    st.total_server_msgs = st.total_server_events
                    st.last_recv_mono = now
                    st.voiced_chunks_since_recv = 0
                    st.voiced_no_event_sec = 0.0
                    st.last_server_event_pcm_offset = st.pcm_total_bytes

                    # Track server-side voice activity boundaries (ACTIVITY_START / ACTIVITY_END)
                    va = getattr(resp, "voice_activity", None)
                    if va is not None:
                        va_type = str(getattr(va, "voice_activity_type", "") or "").upper()
                        if "ACTIVITY_START" in va_type:
                            st.server_speech_active = True
                        elif "ACTIVITY_END" in va_type:
                            st.server_speech_active = False
                            if st.end_signal_sent:
                                if st.final_after_stop:
                                    st.done_event.set()
                                else:
                                    # On very short (<1s) utterances, Gemini Live sometimes emits
                                    # ACTIVITY_END + complete interim without a trailing FINAL.
                                    # Wait a brief 400ms grace window for FINAL, then complete cleanly.
                                    loop = asyncio.get_running_loop()

                                    def _grace_complete(
                                        _st: _ActiveSessionState = st,
                                    ) -> None:
                                        if (
                                            not _st.cancelled
                                            and _st.end_signal_sent
                                            and not _st.done_event.is_set()
                                            and (_st.active_interim or _st.committed_final)
                                        ):
                                            _st.done_event.set()

                                    loop.call_later(0.40, _grace_complete)

                    sc = getattr(resp, "server_content", None)
                    if not sc:
                        continue

                    # 1. Real-time speculative interim cloud hypothesis
                    interim = getattr(sc, "interim_input_transcription", None)
                    if interim is not None and interim.text is not None:
                        interim_txt = interim.text.strip()
                        if not self._turn_has_valid_speech(st):
                            if interim_txt:
                                logger.debug(
                                    "RMS门限忽略静音Turn临时字幕 (sid=%d, voiced=%d, consec=%d, max_rms=%.4f): %s",
                                    st.session_id,
                                    st.turn_voiced_chunks,
                                    st.turn_max_consecutive_voiced,
                                    st.turn_max_rms,
                                    interim_txt[:80],
                                )
                        else:
                            sanitized_interim = strip_vocab_hallucinations(
                                remove_cjk_spaces(interim_txt),
                                custom_vocabulary=st.custom_vocabulary,
                            )
                            st.active_interim = sanitized_interim
                            if sanitized_interim:
                                st.interim_count += 1
                                st.last_text_recv_mono = now
                                st.voiced_chunks_since_recv = 0
                                full_committed = join_preview_segments(
                                    st.archived_prefix, st.committed_final
                                )
                                display = join_preview_segments(full_committed, st.active_interim)
                                self._emit_subtitle(
                                    st,
                                    clean_live_subtitle(
                                        display,
                                        custom_vocabulary=st.custom_vocabulary,
                                        phonetic_aliases=st.phonetic_aliases,
                                        contextual_aliases=st.contextual_aliases,
                                    ),
                                )

                    # 2. Finalized transcript (supports both cumulative SMART and per-turn/VERBATIM)
                    final_tr = getattr(sc, "input_transcription", None)
                    if final_tr is not None and final_tr.text is not None:
                        final_txt = final_tr.text.strip()
                        has_valid_speech = self._turn_has_valid_speech(st)
                        if not has_valid_speech:
                            if final_txt:
                                st.dropped_silent_turns += 1
                                logger.info(
                                    "RMS门限拦截静音/底噪Turn幻觉输出 (sid=%d, voiced=%d, consec=%d, max_rms=%.4f): %s",
                                    st.session_id,
                                    st.turn_voiced_chunks,
                                    st.turn_max_consecutive_voiced,
                                    st.turn_max_rms,
                                    final_txt[:100],
                                )
                            st.active_interim = ""
                            st.turn_got_final = True
                            self._reset_turn_speech_stats(st, now)
                            if st.end_signal_sent:
                                st.final_after_stop = True
                                if st.generation_done_after_stop:
                                    st.done_event.set()
                        else:
                            cleaned_final = strip_vocab_hallucinations(
                                remove_cjk_spaces(final_txt),
                                custom_vocabulary=st.custom_vocabulary,
                            )
                            if cleaned_final:
                                st.committed_final = merge_committed_transcript(
                                    st.committed_final,
                                    cleaned_final,
                                    is_smart_mode=(st.transcription_mode == "SMART"),
                                )
                                st.final_count += 1
                                st.last_final_mono = now
                                st.last_text_recv_mono = now
                                st.last_final_pcm_offset = st.pcm_total_bytes
                            elif final_txt:
                                logger.info(
                                    "词表回显拦截已丢弃幻觉Turn (sid=%d): %s",
                                    st.session_id,
                                    final_txt[:100],
                                )
                            st.active_interim = ""
                            st.voiced_chunks_since_recv = 0
                            st.turn_got_final = True
                            self._reset_turn_speech_stats(st, now)
                            if st.end_signal_sent:
                                st.final_after_stop = True
                            full_committed = join_preview_segments(
                                st.archived_prefix, st.committed_final
                            )
                            self._emit_subtitle(
                                st,
                                clean_live_subtitle(
                                    full_committed,
                                    custom_vocabulary=st.custom_vocabulary,
                                    phonetic_aliases=st.phonetic_aliases,
                                    contextual_aliases=st.contextual_aliases,
                                ),
                            )
                            if st.end_signal_sent and st.generation_done_after_stop:
                                st.done_event.set()

                    # 3. Turn / generation completion signal
                    if getattr(sc, "generation_complete", False) or getattr(sc, "turn_complete", False):
                        st.turn_complete_count += 1
                        # Advance `committed_pcm_offset` on every finalized turn so any future
                        # WebSocketException reconnect can NEVER replay already-committed audio!
                        new_committed = max(
                            st.committed_pcm_offset,
                            st.last_final_pcm_offset if st.last_final_pcm_offset > 0 else st.pcm_total_bytes,
                            st.pcm_total_bytes,
                        )
                        st.committed_pcm_offset = new_committed
                        while st.recent_chunks and st.recent_chunks[0][1] <= st.committed_pcm_offset:
                            st.recent_chunks.popleft()
                        if st.turn_got_final:
                            st.turn_got_final = False
                        elif not st.end_signal_sent and not st.active_interim:
                            self._reset_turn_speech_stats(st, now)
                        if st.end_signal_sent:
                            st.generation_done_after_stop = True
                            if st.final_after_stop:
                                st.done_event.set()
                        elif (
                            not st.stop_requested
                            and not st.active_interim
                            and not st.server_speech_active
                            and (now - st.connection_start_mono) >= st.segment_relay_sec
                        ):
                            # Architecture A: Natural turn boundary reached after >= 45s ->
                            # immediately hand off to pre-warmed relay WebSocket in 0ms!
                            asyncio.create_task(
                                self._proactive_segment_relay(st, trigger="turn_complete_after_45s")
                            )

                if st.cancelled or st.session is not session:
                    break
                if st.end_signal_sent and st.final_after_stop:
                    st.done_event.set()
                    break
                if not got_any:
                    # Unexpected early EOF (e.g. Standby WS expired/closed within first 1.5s) -> rollover!
                    if (
                        getattr(self, "_client", None) is not None
                        and not st.stop_requested
                        and not st.end_signal_sent
                        and st.rollover_count < 3
                    ):
                        logger.warning(
                            "Live WebSocket 接收流意外提前结束 (sid=%d, msgs=%d)，立即透明换连补推...",
                            st.session_id,
                            st.total_server_msgs,
                        )
                        await self._rollover_stalled_session(
                            st,
                            reason="recv_early_eof",
                            replay_all=(st.total_server_msgs == 0),
                            failed_session=session,
                        )
                    break
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not st.cancelled and st.session is session:
                if (
                    getattr(self, "_client", None) is not None
                    and not st.stop_requested
                    and not st.end_signal_sent
                    and st.rollover_count < 3
                ):
                    logger.warning(
                        "Live WebSocket 接收异常 (sid=%d, %s: %s)，立即触发无感重连补推...",
                        st.session_id,
                        type(exc).__name__,
                        str(exc)[:120],
                    )
                    recovered = await self._rollover_stalled_session(
                        st,
                        reason=f"recv_error:{type(exc).__name__}",
                        replay_all=(st.total_server_msgs == 0),
                        failed_session=session,
                    )
                    if recovered:
                        return
                st.runtime_error = f"recv:{type(exc).__name__}: {str(exc)[:140]}"
                logger.warning("Live WebSocket 接收异常 (sid=%d): %s", st.session_id, st.runtime_error)
                st.done_event.set()

    @staticmethod
    def _emit_subtitle(st: _ActiveSessionState, text: str) -> None:
        cb = st.on_subtitle
        if cb is None or st.cancelled:
            return
        clean = (text or "").strip()
        if not clean or clean == st.last_emitted_subtitle:
            return
        st.last_emitted_subtitle = clean
        try:
            cb(clean)
        except Exception as exc:
            logger.debug("推送云端实时字幕异常: %s", exc)

    async def _finish_active_coro(
        self,
        session_id: int,
        finalize_timeout_sec: float,
    ) -> LiveDictationResult:
        t_stop = time.perf_counter()
        st = self._active
        model_label = f"gemini_live:{self.model_name}"

        if st is None or st.session_id != session_id:
            return LiveDictationResult(
                text="",
                ok=False,
                engine=model_label,
                stop_to_final_ms=0.0,
                connect_ms=0.0,
                was_warm=False,
                interim_count=0,
                final_count=0,
                error="会话不存在或已取消",
            )

        try:
            # Wait briefly if cold connect is still in flight
            if not st.ready_event.is_set():
                try:
                    await asyncio.wait_for(st.ready_event.wait(), timeout=finalize_timeout_sec)
                except asyncio.TimeoutError:
                    return LiveDictationResult(
                        text="",
                        ok=False,
                        engine=model_label,
                        stop_to_final_ms=(time.perf_counter() - t_stop) * 1000.0,
                        connect_ms=st.connect_ms,
                        was_warm=st.was_warm,
                        interim_count=st.interim_count,
                        final_count=st.final_count,
                        error="网络超时，请重试",
                    )

            if st.session is None or st.connect_error:
                return LiveDictationResult(
                    text="",
                    ok=False,
                    engine=model_label,
                    stop_to_final_ms=(time.perf_counter() - t_stop) * 1000.0,
                    connect_ms=st.connect_ms,
                    was_warm=st.was_warm,
                    interim_count=st.interim_count,
                    final_count=st.final_count,
                    error="网络超时，请重试" if st.connect_error else "云端连接失败，请重试",
                )

            # Signal sender loop to drain remaining buffered chunks and stop
            st.stop_requested = True
            await st.chunk_queue.put(None)
            if st.sender_task is not None:
                drain_timeout = 3.2 if st.rollover_lock.locked() else 1.2
                try:
                    await asyncio.wait_for(st.sender_task, timeout=drain_timeout)
                except asyncio.TimeoutError:
                    st.sender_task.cancel()

            # Fast zero-hallucination exit: if client speech-band VAD gate never confirmed
            # any human speech (pure silence, noise, breathing, keyboard clicks, cough),
            # 0 speech packets reached cloud -> return empty immediately without waiting!
            if (
                st.vad_gate is not None
                and st.speech_chunks_sent == 0
                and not st.committed_final
                and not st.archived_prefix
                and st.runtime_error is None
            ):
                stop_to_final_ms = (time.perf_counter() - t_stop) * 1000.0
                logger.info(
                    "客户端人声门控未检测到有效语音 (sid=%d, in=%d, suppressed=%d, noise_floor=%.4f)，零延迟返回空文本 (%.0fms)",
                    st.session_id,
                    st.vad_gate.total_chunks_in,
                    st.vad_gate.suppressed_chunks,
                    st.vad_gate.noise_floor,
                    stop_to_final_ms,
                )
                return LiveDictationResult(
                    text="",
                    ok=True,
                    engine=model_label,
                    stop_to_final_ms=stop_to_final_ms,
                    connect_ms=st.connect_ms,
                    was_warm=st.was_warm,
                    interim_count=st.interim_count,
                    final_count=st.final_count,
                    error=None,
                )

            # End-of-session dead-socket / silent-blackhole safety net:
            # If real speech was pushed yet 0 server messages ever arrived (whether socket errored,
            # closed, or silently black-holed past stall threshold), transparently open a fresh WS
            # and replay all backed-up PCM before sending `audio_stream_end=True`!
            silent_blackhole_at_stop = (
                st.speech_chunks_sent >= 10
                and st.first_speech_sent_mono > 0.0
                and (time.monotonic() - st.first_speech_sent_mono) >= st.stall_no_response_sec
            )
            if (
                st.speech_chunks_sent > 0
                and st.total_server_msgs == 0
                and st.rollover_count < 3
                and (
                    st.runtime_error is not None
                    or not _is_ws_session_open(st.session)
                    or silent_blackhole_at_stop
                )
            ):
                logger.warning(
                    "收尾时检测到原连接异常/静默假死且收到 0 条云端响应 (sid=%d)，透明重连并补推全部录音...",
                    st.session_id,
                )
                st.done_event.clear()
                await self._rollover_stalled_session(
                    st,
                    reason="finish_dead_or_blackhole_socket",
                    replay_all=True,
                    failed_session=st.session,
                    allow_after_stop=True,
                )

            # Send end-of-stream / activity-end signal for immediate server finalization.
            # If user pressed Stop immediately after the final syllable (active/hangover/early zero_tail),
            # burst 600ms of pure digital zero-PCM right before `audio_stream_end=True` (0ms wall time)
            # so Google's streaming ASR right-context lookahead NEVER clips the last 1-2 syllables!
            st.end_signal_sent = True

            async def _send_end_signals() -> None:
                if st.vad_mode == "manual":
                    await st.session.send_realtime_input(activity_end=types.ActivityEnd())
                    return
                pad_chunks = 0
                if st.vad_gate is None:
                    pad_chunks = 6
                elif st.vad_gate.state in ("active", "hangover"):
                    pad_chunks = 6
                elif st.vad_gate.state == "zero_tail":
                    pad_chunks = max(0, 6 - st.vad_gate._zero_tail_count)
                if pad_chunks > 0:
                    zero_chunk = b"\x00" * 3200
                    for _ in range(pad_chunks):
                        await st.session.send_realtime_input(
                            audio=types.Blob(
                                data=zero_chunk, mime_type="audio/pcm;rate=16000"
                            )
                        )
                await st.session.send_realtime_input(audio_stream_end=True)

            if st.runtime_error is None:
                try:
                    await _send_end_signals()
                except Exception as exc:
                    if st.total_server_msgs == 0 and st.speech_chunks_sent > 0 and st.rollover_count < 3:
                        logger.warning(
                            "发送收尾信号失败 (sid=%d, %s)，透明重连补推后重试收尾...",
                            st.session_id,
                            type(exc).__name__,
                        )
                        st.done_event.clear()
                        recovered = await self._rollover_stalled_session(
                            st,
                            reason=f"end_send_err:{type(exc).__name__}",
                            replay_all=True,
                            failed_session=st.session,
                            allow_after_stop=True,
                        )
                        if recovered:
                            try:
                                await _send_end_signals()
                            except Exception as exc2:
                                st.runtime_error = f"end:{type(exc2).__name__}: {str(exc2)[:120]}"
                        else:
                            st.runtime_error = f"end:{type(exc).__name__}: {str(exc)[:120]}"
                    else:
                        st.runtime_error = f"end:{type(exc).__name__}: {str(exc)[:120]}"

            # Compute wait budget:
            # - In Hybrid VAD, if server ALREADY finalized after all speech ended (user paused before pressing stop),
            #   finish immediately within <200ms (0.15s grace window) instead of waiting 2.5s!
            # - In Manual VAD (or when unfinalized speech remains), wait for server finalization up to finalize_timeout_sec.
            already_finalized_after_speech = (
                st.vad_mode == "hybrid"
                and st.final_count > 0
                and bool(st.committed_final)
                and not st.active_interim
                and not st.server_speech_active
                and st.last_final_mono >= st.last_speech_sent_mono
            )
            wait_budget = 0.15 if already_finalized_after_speech else finalize_timeout_sec

            if st.runtime_error is None and not st.done_event.is_set():
                try:
                    await asyncio.wait_for(st.done_event.wait(), timeout=wait_budget)
                except asyncio.TimeoutError:
                    if not already_finalized_after_speech:
                        logger.info(
                            "Live 收尾等待达到 %.2fs 上限 (sid=%d, finals=%d, interims=%d, rollovers=%d)，采用最新云端文本",
                            wait_budget,
                            st.session_id,
                            st.final_count,
                            st.interim_count,
                            st.rollover_count,
                        )

            stop_to_final_ms = (time.perf_counter() - t_stop) * 1000.0

            # Resolve best cloud text across archived segments + current session finalized/interim text
            if st.final_after_stop and st.committed_final:
                session_text = st.committed_final
            elif st.committed_final and not st.active_interim:
                session_text = st.committed_final
            else:
                session_text = join_preview_segments(st.committed_final, st.active_interim)

            raw_text = deduplicate_overlap(st.archived_prefix, session_text)
            final_text = postprocess_text(
                raw_text,
                custom_vocabulary=st.custom_vocabulary,
                phonetic_aliases=st.phonetic_aliases,
                contextual_aliases=st.contextual_aliases,
            )

            if final_text:
                return LiveDictationResult(
                    text=final_text,
                    ok=True,
                    engine=model_label,
                    stop_to_final_ms=stop_to_final_ms,
                    connect_ms=st.connect_ms,
                    was_warm=st.was_warm,
                    interim_count=st.interim_count,
                    final_count=st.final_count,
                    error=None,
                    raw_text=final_text,
                    rollover_count=st.rollover_count,
                    proactive_relay_count=st.proactive_relay_count,
                )

            if st.runtime_error or st.connect_error:
                return LiveDictationResult(
                    text="",
                    ok=False,
                    engine=model_label,
                    stop_to_final_ms=stop_to_final_ms,
                    connect_ms=st.connect_ms,
                    was_warm=st.was_warm,
                    interim_count=st.interim_count,
                    final_count=st.final_count,
                    error="网络超时，请重试",
                    rollover_count=st.rollover_count,
                    proactive_relay_count=st.proactive_relay_count,
                )

            # Valid session, simply no intelligible speech detected
            return LiveDictationResult(
                text="",
                ok=True,
                engine=model_label,
                stop_to_final_ms=stop_to_final_ms,
                connect_ms=st.connect_ms,
                was_warm=st.was_warm,
                interim_count=st.interim_count,
                final_count=st.final_count,
                error=None,
                rollover_count=st.rollover_count,
                proactive_relay_count=st.proactive_relay_count,
            )
        finally:
            if self._active is st:
                self._active = None
            # Close used session cleanly in background and immediately pre-warm next standby!
            asyncio.create_task(self._teardown_and_rewarm(st))

    async def _cancel_active_coro(self, session_id: int | None) -> None:
        st = self._active
        if st is None:
            return
        if session_id is not None and st.session_id != session_id:
            return
        st.cancelled = True
        self._active = None
        await self._teardown_and_rewarm(st)

    async def _teardown_active(self, st: _ActiveSessionState) -> None:
        st.cancelled = True
        for task in (st.connect_task, st.sender_task, st.receiver_task):
            if task is not None and not task.done():
                task.cancel()
        tasks = [t for t in (st.connect_task, st.sender_task, st.receiver_task) if t is not None]
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=0.6,
                )
            except Exception:
                pass
        if st.cm is not None:
            cm = st.cm
            st.cm = None
            st.session = None
            await self._close_cm_quietly(cm)

    async def _teardown_and_rewarm(self, st: _ActiveSessionState) -> None:
        await self._teardown_active(st)
        if not self._closed and self._standby_wakeup is not None:
            self._standby_wakeup.set()

    # ------------------------------------------------------------------
    # Optional fast REST backup channel (`gemini-3.5-transcribe`, v1beta)
    # ------------------------------------------------------------------

    def _transcribe_rest_backup(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> LiveDictationResult:
        """Backup unary transcription via `gemini-3.5-transcribe` (`mode="SMART"`, v1beta)."""
        client, cfg, _ = self._snapshot_runtime_cfg()
        model = self.rest_model_name
        if client is None or audio.size == 0:
            return LiveDictationResult(
                text="",
                ok=False,
                engine=f"gemini_rest:{model}",
                stop_to_final_ms=0.0,
                connect_ms=0.0,
                was_warm=False,
                interim_count=0,
                final_count=0,
                error="网络超时，请重试",
            )

        norm_audio = apply_soft_agc_float32(
            audio,
            target_rms=float(cfg.get("agc_target_rms", 0.065)),
            max_gain=float(cfg.get("agc_max_gain", 32.0)),
        )
        wav_bytes = _encode_pcm_wav_bytes(norm_audio, sample_rate=sample_rate)
        b64_wav = base64.b64encode(wav_bytes).decode("ascii")
        raw_aliases = cfg.get("phonetic_aliases")
        phonetic_aliases = (
            dict(raw_aliases) if isinstance(raw_aliases, dict) else dict(DEFAULT_PHONETIC_ALIASES)
        )
        contextual_aliases = bool(cfg.get("contextual_aliases_enabled", True))
        timeout_sec = max(1.0, min(2.8, float(cfg.get("rest_timeout_sec", 2.5))))
        t0 = time.perf_counter()
        try:
            interaction = client.interactions.create(
                model=model,
                input=[
                    {
                        "type": "audio",
                        "data": b64_wav,
                        "mime_type": "audio/wav",
                    }
                ],
                generation_config={
                    "transcription_config": {
                        "mode": self.transcription_mode,
                    }
                },
                store=False,
                timeout=timeout_sec,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            raw_out = getattr(interaction, "output_text", None) or ""
            cleaned = postprocess_text(
                raw_out,
                phonetic_aliases=phonetic_aliases,
                contextual_aliases=contextual_aliases,
            )
            logger.info("Gemini REST 备选通道完成 (model=%s, %.0f ms) -> %s", model, elapsed_ms, cleaned)
            return LiveDictationResult(
                text=cleaned,
                ok=True,
                engine=f"gemini_rest:{model}",
                stop_to_final_ms=elapsed_ms,
                connect_ms=0.0,
                was_warm=False,
                interim_count=0,
                final_count=1 if cleaned else 0,
                error=None,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning(
                "Gemini REST 备选通道异常 (model=%s, %.0f ms, %s)",
                model,
                elapsed_ms,
                type(exc).__name__,
            )
            return LiveDictationResult(
                text="",
                ok=False,
                engine=f"gemini_rest:{model}",
                stop_to_final_ms=elapsed_ms,
                connect_ms=0.0,
                was_warm=False,
                interim_count=0,
                final_count=0,
                error="网络超时，请重试",
            )

    def close(self) -> None:
        self._closed = True
        if self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._shutdown_coro(), self._loop)
            try:
                fut.result(timeout=2.5)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._loop_thread.is_alive():
            self._loop_thread.join(timeout=2.0)

        with self._lock:
            client = self._client
            self._client = None
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    async def _shutdown_coro(self) -> None:
        if self._standby_wakeup is not None:
            self._standby_wakeup.set()
        if self._standby_task is not None and not self._standby_task.done():
            self._standby_task.cancel()
            try:
                await asyncio.wait_for(self._standby_task, timeout=1.0)
            except Exception:
                pass
        if self._active is not None:
            st = self._active
            self._active = None
            await self._teardown_active(st)
        if self._standby_cm is not None:
            cm = self._standby_cm
            self._standby_cm = None
            self._standby_session = None
            await self._close_cm_quietly(cm)
