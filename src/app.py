"""Main application controller for Orca Voice Input (Pure Gemini Live Transcribe).

Zero local SenseVoice / ONNX dependencies:
- Streams 16kHz PCM audio in real time over a pre-warmed `gemini-3.5-transcribe-live`
  WebSocket (`mode="SMART"`, `custom_vocabulary`, Hybrid VAD).
- Displays live Gemini cloud subtitles & 20-bar FFT spectrum on a non-focus floating HUD
  that dynamically tracks the active input caret / focused edit box across monitors.
- Finalizes in < 1s on stop and pastes straight into the active window.
- Fails fast (< 3s) with a clean HUD error toast ("网络超时，请重试") on network error;
  never pastes garbled local ASR output.
"""

from __future__ import annotations

import copy
import ctypes
import inspect
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd

from .audio import AudioRecorder
from .config import (
    DEFAULT_CONFIG_PATH,
    load_config,
    normalize_engine_mode,
    normalize_hud_config,
    save_config,
    save_floating_mic_to_config,
    save_hud_partial_to_config,
    save_mode_to_config,
)
from .control_panel import (
    VoiceControlPanel,
    get_autostart_enabled,
    list_audio_input_devices,
    set_autostart_enabled,
)
from .dashscope_live import DashScopeLiveEngine
from .floating_mic import FloatingMicButton
from .focus_manager import (
    TargetWindowSnapshot,
    capture_target_window,
    resolve_and_prepare_paste_target,
)
from .gemini_live import GeminiLiveEngine
from .hotkey import HotkeyListener
from .hud import FloatingHUD
from .paster import TextPaster
from .sound import SoundFeedback
from .tray import AppState, TrayController

logger = logging.getLogger(__name__)

_ERROR_ALREADY_EXISTS = 183
_MUTEX_NAME = "Local\\OrcaVoiceInputSingleInstanceMutex"


class SingleInstanceLock:
    def __init__(self, name: str = _MUTEX_NAME) -> None:
        self._name = name
        self._handle: int | None = None

    def acquire(self) -> bool:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_bool,
            ctypes.c_wchar_p,
        ]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        handle = kernel32.CreateMutexW(None, False, self._name)
        err = ctypes.get_last_error()
        if not handle:
            return False
        if err == _ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle(handle)
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        if self._handle:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle(self._handle)
            self._handle = None


class VoiceInputApp:
    """Coordinates hotkey, real-time PCM recorder, Gemini Live streaming, HUD, paster, and tray."""

    def __init__(
        self,
        config_path: Path | str | None = None,
        enable_hud: bool = True,
    ) -> None:
        self._config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self._config: dict[str, Any] = load_config(self._config_path)
        self._mode: str = normalize_engine_mode(self._config.get("mode", "gemini_live"))

        self._state_lock = threading.Lock()
        self._session_op_lock = threading.Lock()
        self._state = AppState.IDLE
        self._recording_flag = False
        self._session_id = 0
        self._active_live_sid = 0
        self._active_engine: GeminiLiveEngine | DashScopeLiveEngine | None = None
        self._stopping = False
        self._session_targets: dict[int, TargetWindowSnapshot | None] = {}
        self._last_dictated_text: str = ""
        self._last_unpasted_text: str = ""

        self.sound = SoundFeedback(self._config["sound"])
        self.recorder = AudioRecorder(self._config["audio"])
        self.gemini_live = GeminiLiveEngine(
            self._config["gemini"],
            polish_cfg=self._config.get("polish"),
            standby_active=(self._mode == "gemini_live"),
        )
        self.dashscope_live = DashScopeLiveEngine(
            self._config["dashscope"],
            config_path=self._config_path,
        )
        self.gemini_live.set_standby_active(self._mode == "gemini_live")
        self.dashscope_live.set_standby_active(self._mode == "dashscope_live")
        self.paster = TextPaster(self._config["paste"])
        self.hotkey = HotkeyListener(
            self._config["hotkey"],
            on_toggle=self.toggle_recording,
            on_cancel=self.cancel_recording,
            is_recording=self.is_recording,
        )
        badge_name, pill_label = self._engine_hud_labels(self._mode)
        hud_cfg = dict(self._config.get("hud", {}))
        hud_cfg["hotkey_label"] = self.hotkey.key_label
        hud_cfg["engine_badge_name"] = badge_name
        hud_cfg["engine_pill_label"] = pill_label
        if not enable_hud:
            hud_cfg["enabled"] = False
        self.hud = FloatingHUD(
            hud_cfg,
            on_stop_click=self.stop_recording,
            on_recording_shown=self._on_hud_recording_shown,
            on_repaste_click=self.repaste_last_text,
        )

        floating_mic_enabled = bool(hud_cfg.get("floating_mic_enabled", True))
        self.floating_mic = FloatingMicButton(
            on_toggle=self.toggle_recording,
            on_cancel=self.cancel_recording,
            enabled=floating_mic_enabled,
            uia_timeout_sec=float(hud_cfg.get("uia_timeout_sec", 0.085)),
            extra_exclude_hwnds_getter=lambda: (
                {self.hud.get_hwnd()} if self.hud.get_hwnd() else set()
            ),
            hud_cfg=hud_cfg,
            on_position_changed=self._on_floating_position_changed,
            levels_getter=lambda: self.recorder.get_visual_levels(
                num_bars=int(self._config.get("hud", {}).get("num_bars", 20))
            ),
        )

        # Idle mic level probe state (used when user clicks "开始试音" in Control Panel while idle)
        self._probe_lock = threading.Lock()
        self._probe_stream: sd.InputStream | None = None
        self._probe_device: Any = ...
        self._probe_rms: float = 0.0
        self._probe_last_poll_mono: float = 0.0
        self._probe_timer: threading.Timer | None = None

        self.control_panel = VoiceControlPanel(
            config_getter=self.get_config_snapshot,
            config_saver=self.save_and_apply_config,
            devices_getter=self.get_input_devices,
            live_level_getter=self.get_live_mic_level,
            autostart_getter=get_autostart_enabled,
            autostart_setter=set_autostart_enabled,
            floating_live_applier=self.apply_floating_hud_live,
            floating_reset_position=self.reset_floating_position,
            floating_preview_cursor_offset=self.floating_mic.trigger_cursor_offset_preview,
        )

        self.tray = TrayController(
            get_hotkey_name=lambda: self.hotkey.key_name,
            on_open_panel=self.open_control_panel,
            on_open_config=self.open_config_file,
            on_reload_config=self.reload_config,
            on_exit=self.shutdown,
            get_mic_name=lambda: self.recorder.active_device_name,
            get_mode=lambda: self.mode,
            on_switch_mode=self.switch_mode,
            get_floating_mic_enabled=lambda: self.floating_mic.enabled,
            on_toggle_floating_mic=self.toggle_floating_mic,
            get_last_repaste_available=lambda: bool(self._last_unpasted_text or self._last_dictated_text),
            on_repaste_last=self.repaste_last_text,
        )

    @staticmethod
    def _engine_hud_labels(mode: str) -> tuple[str, str]:
        if mode == "dashscope_live":
            return "百炼", "百炼流式"
        return "Gemini", "Gemini Live"

    @staticmethod
    def _map_cloud_status(status: str) -> tuple[str, str]:
        """Map engine `on_status` string to `(status_kind, hud_label)` with full Stream A compatibility."""
        raw = str(status or "").strip()
        low = raw.lower()
        if low == "connecting":
            return "connecting", "连接云端中…"
        if low == "reconnecting":
            return "reconnecting", "重连云端中…"
        if low in ("connected", "listening", "ready", ""):
            return "listening", "正在聆听"
        if low == "disconnected" or low.startswith("disconnected") or "断开" in raw:
            if not raw or low.startswith("disconnected"):
                return "disconnected", "云端已断开 · 点击结束"
            return "disconnected", raw
        if low == "error" or low.startswith("error") or any(k in raw for k in ("异常", "失败", "错误")):
            if not raw or low.startswith("error"):
                return "error", "云端连接异常 · 点击结束"
            return "error", raw
        if "重连" in raw:
            return "reconnecting", raw
        if "连接" in raw:
            return "connecting", raw
        return "listening", raw

    @property
    def mode(self) -> str:
        with self._state_lock:
            return self._mode

    @property
    def live(self) -> GeminiLiveEngine | DashScopeLiveEngine:
        return self.dashscope_live if self.mode == "dashscope_live" else self.gemini_live

    @property
    def state(self) -> AppState:
        with self._state_lock:
            return self._state

    def is_recording(self) -> bool:
        with self._state_lock:
            return self._recording_flag

    def _is_session_active(self, session_id: int) -> bool:
        with self._state_lock:
            return (
                not self._stopping
                and self._session_id == session_id
                and self._recording_flag
                and self._state == AppState.RECORDING
            )

    def _set_state(self, new_state: AppState) -> None:
        with self._state_lock:
            self._state = new_state
            self._recording_flag = new_state == AppState.RECORDING
        self.tray.set_state(new_state)
        self.floating_mic.set_app_state(new_state)

    def _own_overlay_hwnds(self) -> set[int]:
        out: set[int] = set()
        hud_hwnd = self.hud.get_hwnd() if getattr(self, "hud", None) is not None else 0
        mic_hwnd = self.floating_mic.get_hwnd() if getattr(self, "floating_mic", None) is not None else 0
        if hud_hwnd:
            out.add(int(hud_hwnd))
        if mic_hwnd:
            out.add(int(mic_hwnd))
        return out

    def _on_hud_recording_shown(self) -> None:
        """Keep cursor-side floating stop orb topmost above the waveform HUD."""
        fm = getattr(self, "floating_mic", None)
        if fm is not None:
            fm.bump_topmost()

    def stop_recording(self) -> None:
        """Idempotent stop-and-paste entry point (e.g. clicking the recording waveform HUD)."""
        with self._state_lock:
            if self._stopping or self._state != AppState.RECORDING:
                return
            self._state = AppState.POLISHING
            self._recording_flag = False
            session_id = self._session_id
            live_sid = self._active_live_sid
            active_engine = self._active_engine
        self._finish_and_paste(session_id, live_sid, active_engine)

    def toggle_recording(self) -> None:
        with self._state_lock:
            if self._stopping:
                return
            current = self._state
            if current == AppState.POLISHING:
                logger.info("当前正在收尾上屏中，忽略本次按键")
                return
            if current == AppState.IDLE:
                self._state = AppState.RECORDING
                self._recording_flag = True
                self._session_id += 1
                session_id = self._session_id
                self._active_live_sid = 0
                self._active_engine = None
                action = "start"
                live_sid = 0
                active_engine = None
            else:
                self._state = AppState.POLISHING
                self._recording_flag = False
                session_id = self._session_id
                live_sid = self._active_live_sid
                active_engine = self._active_engine
                action = "stop"

        if action == "start":
            # Immediately capture the initial target window & control handle (<3ms)
            # before audio/WebSocket init or any user mouse/window movement during speech!
            recent_focus = self.floating_mic.get_recent_editable_focus(max_age_sec=3.0)
            target_snap = capture_target_window(
                exclude_hwnds=self._own_overlay_hwnds(),
                recent_focus=recent_focus,
            )
            with self._state_lock:
                self._session_targets[session_id] = target_snap
                if len(self._session_targets) > 16:
                    for old_k in sorted(self._session_targets.keys())[:-8]:
                        self._session_targets.pop(old_k, None)
            if target_snap is not None:
                logger.info(
                    "已锁定初始输入窗口 (sid=%d, fg_hwnd=%d, focus_hwnd=%d, editable=%s, cls=%s, title=%r)",
                    session_id,
                    target_snap.fg_hwnd,
                    target_snap.focus_hwnd,
                    target_snap.was_editable,
                    target_snap.class_name,
                    target_snap.window_title[:48],
                )
            # Immediately lock floating mic button into RECORDING stop state (<5ms)
            # before audio/WebSocket init so focus-polling can NEVER hide or shift it!
            self.floating_mic.set_app_state(AppState.RECORDING)
            self._begin_recording(session_id)
        else:
            self._finish_and_paste(session_id, live_sid, active_engine)

    def cancel_recording(self) -> None:
        """Cancel active recording immediately on Esc: discard stream, hide HUD, never paste."""
        with self._state_lock:
            if self._stopping or self._state != AppState.RECORDING:
                return
            self._state = AppState.IDLE
            self._recording_flag = False
            old_sid = self._session_id
            self._session_id += 1
            self._session_targets.pop(old_sid, None)
            live_sid = self._active_live_sid
            active_engine = self._active_engine or self.live
            self._active_live_sid = 0
            self._active_engine = None

        with self._session_op_lock:
            with self._state_lock:
                late_sid = self._active_live_sid
                late_engine = self._active_engine
                if late_sid:
                    self._active_live_sid = 0
                    self._active_engine = None
            try:
                self.recorder.abort()
            except Exception:
                logger.exception("取消录音释放音频流时异常")
            if live_sid:
                active_engine.cancel_session(live_sid)
            if late_sid and late_sid != live_sid:
                (late_engine or active_engine).cancel_session(late_sid)
            self.hud.hide()
            self.tray.set_state(AppState.IDLE)
            self.floating_mic.set_app_state(AppState.IDLE)
        self.sound.play_stop()
        logger.info("用户按下 Esc，已取消当前录音。")

    def _begin_recording(self, session_id: int) -> None:
        active_mode = self.mode
        active_engine = self.dashscope_live if active_mode == "dashscope_live" else self.gemini_live
        badge_name, pill_label = self._engine_hud_labels(active_mode)
        live_sid = 0
        recorder_started = False

        with self._session_op_lock:
            if not self._is_session_active(session_id):
                return
            try:
                # Dynamically re-check DASHSCOPE_API_KEY (config.json / .env / Windows env)
                # so filling in the key takes effect immediately without restarting!
                if active_mode == "dashscope_live":
                    self.dashscope_live.refresh_api_key(config_path=self._config_path)

                if not active_engine.is_active():
                    if not self._is_session_active(session_id):
                        return
                    if active_mode == "dashscope_live":
                        logger.warning("百炼 API Key 未配置，无法启动阿里云百炼流式识别")
                        self.hud.show_error("未配置百炼 API Key，请填入 config.json")
                    else:
                        logger.warning("Gemini API Key 未配置，无法启动云端听写")
                        self.hud.show_error("未配置 Gemini API Key")
                    self._set_state(AppState.IDLE)
                    self.sound.play_error()
                    return

                def _on_cloud_subtitle(text: str) -> None:
                    with self._state_lock:
                        if self._session_id != session_id or self._stopping:
                            return
                    self.floating_mic.set_live_preview(text)
                    if not self.floating_mic.should_suppress_main_hud():
                        self.hud.update_preview(text)

                status_state = {"kind": "listening", "text": "正在聆听"}

                def _on_cloud_status(status: str) -> None:
                    with self._state_lock:
                        if self._session_id != session_id or self._stopping:
                            return
                    kind, label = self._map_cloud_status(status)
                    status_state["kind"] = kind
                    status_state["text"] = label
                    self.floating_mic.set_recording_status(label, status_kind=kind)
                    if not self.floating_mic.should_suppress_main_hud():
                        self.hud.set_recording_status(label, status_kind=kind)

                live_sid = active_engine.start_session(
                    on_subtitle=_on_cloud_subtitle,
                    on_status=_on_cloud_status,
                )
                with self._state_lock:
                    if self._session_id != session_id or not self._recording_flag or self._stopping:
                        active_engine.cancel_session(live_sid)
                        return
                    self._active_live_sid = live_sid
                    self._active_engine = active_engine

                mute_warn_shown = {"active": False}
                limit_warn_stage = {"stage": 0}
                rec_start_mono = time.monotonic()
                max_dur_sec = float(self._config.get("audio", {}).get("max_duration_sec", 300.0))

                def _notify_audio_limit_reached(hit_dur_sec: float | None = None) -> None:
                    with self._state_lock:
                        if self._session_id != session_id or not self._recording_flag or self._stopping:
                            return
                    if limit_warn_stage["stage"] < 2:
                        limit_warn_stage["stage"] = 2
                        eff_dur = (
                            float(hit_dur_sec)
                            if hit_dur_sec is not None and hit_dur_sec > 0
                            else max_dur_sec
                        )
                        logger.warning(
                            "已达单次录音时长上限 (%.0fs)，已启用滚动缓冲并在 HUD 提示点击结束",
                            eff_dur,
                        )
                        self.hud.set_mic_warning(
                            f"已达单次录音上限 ({int(round(eff_dur))}s)，已启用滚动缓冲，请点击结束"
                        )

                def _on_pcm_chunk(pcm16_bytes: bytes, rms: float) -> None:
                    if not self._is_session_active(session_id):
                        return
                    elapsed_rec = max(0.0, time.monotonic() - rec_start_mono)
                    if max_dur_sec >= 30.0:
                        if elapsed_rec >= max_dur_sec or getattr(self.recorder, "max_duration_reached", False):
                            _notify_audio_limit_reached()
                        elif elapsed_rec >= (max_dur_sec - 15.0) and limit_warn_stage["stage"] < 1:
                            limit_warn_stage["stage"] = 1
                            rem_s = max(1, int(round(max_dur_sec - elapsed_rec)))
                            self.hud.set_mic_warning(
                                f"即将达到单次录音上限（剩余约 {rem_s} 秒），请及时点击结束"
                            )

                    if rms >= 1e-5:
                        if mute_warn_shown["active"]:
                            mute_warn_shown["active"] = False
                            if limit_warn_stage["stage"] == 0:
                                self.hud.set_mic_warning("")
                    elif (
                        limit_warn_stage["stage"] == 0
                        and not mute_warn_shown["active"]
                        and self.recorder.get_zero_signal_duration_sec() >= 3.0
                    ):
                        mute_warn_shown["active"] = True
                        logger.warning(
                            "麦克风 [%s] 连续 3 秒为绝对零信号，已在 HUD 提示检查静音开关",
                            self.recorder.active_device_name,
                        )
                        self.hud.set_mic_warning("未检测到麦克风声音，请检查麦克风是否静音")
                    active_engine.push_pcm(live_sid, pcm16_bytes, rms=rms)

                self._stop_idle_mic_probe()
                start_kwargs: dict[str, Any] = {"on_pcm_chunk": _on_pcm_chunk}
                try:
                    sig = inspect.signature(self.recorder.start)
                    if "on_max_duration" in sig.parameters:
                        start_kwargs["on_max_duration"] = _notify_audio_limit_reached
                except (TypeError, ValueError):
                    pass
                self.recorder.start(**start_kwargs)
                recorder_started = True

                # Re-verify session is STILL active after recorder open (guards rapid stop/cancel race!)
                if not self._is_session_active(session_id):
                    self.recorder.abort()
                    active_engine.cancel_session(live_sid)
                    with self._state_lock:
                        if self._active_live_sid == live_sid:
                            self._active_live_sid = 0
                            self._active_engine = None
                    return

                num_bars = int(self._config.get("hud", {}).get("num_bars", 20))
                levels_cb = lambda: self.recorder.get_visual_levels(num_bars=num_bars)
                self.floating_mic.set_recording_context(
                    start_monotonic=rec_start_mono,
                    levels_getter=levels_cb,
                    initial_status=status_state["text"],
                    initial_status_kind=status_state["kind"],
                )
                if not self.floating_mic.should_suppress_main_hud():
                    recent_anchor = (
                        self.floating_mic.get_recent_anchor(max_age_sec=1.5)
                        if self._config.get("hud", {}).get("follow_caret", True)
                        else None
                    )
                    self.hud.show_recording(
                        start_monotonic=rec_start_mono,
                        get_levels=levels_cb,
                        hotkey_label=self.hotkey.key_label,
                        anchor=recent_anchor,
                        initial_status=status_state["text"],
                        initial_status_kind=status_state["kind"],
                        initial_warning=self.recorder.fallback_notice or "",
                        engine_badge_name=badge_name,
                        engine_pill_label=pill_label,
                    )
                self.tray.set_state(AppState.RECORDING)
                self.floating_mic.set_app_state(AppState.RECORDING)
                self.sound.play_start()
            except Exception as exc:
                logger.exception("启动录音失败")
                if recorder_started:
                    try:
                        self.recorder.abort()
                    except Exception:
                        pass
                if live_sid:
                    try:
                        active_engine.cancel_session(live_sid)
                    except Exception:
                        pass
                else:
                    try:
                        active_engine.cancel_session()
                    except Exception:
                        pass
                with self._state_lock:
                    still_same = (self._session_id == session_id) and not self._stopping
                    if self._active_live_sid == live_sid:
                        self._active_live_sid = 0
                        self._active_engine = None
                if still_same:
                    msg = "无法打开麦克风，请检查设备" if "麦克风" in str(exc) else "启动录音失败"
                    self.hud.show_error(msg)
                    self._set_state(AppState.IDLE)
                    self.sound.play_error()

    def _finish_and_paste(
        self,
        session_id: int,
        live_sid: int,
        active_engine: GeminiLiveEngine | DashScopeLiveEngine | None = None,
    ) -> None:
        self.tray.set_state(AppState.POLISHING)
        self.floating_mic.set_app_state(AppState.POLISHING)
        self.sound.play_stop()
        keep_hud_toast = False
        engine = active_engine or self.live
        with self._state_lock:
            initial_target = self._session_targets.pop(session_id, None)
        try:
            # Synchronize with any concurrent _begin_recording before stopping audio stream
            with self._session_op_lock:
                with self._state_lock:
                    if live_sid == 0 and self._active_live_sid:
                        live_sid = self._active_live_sid
                    if active_engine is None and self._active_engine is not None:
                        engine = self._active_engine
                audio, duration_sec = self.recorder.stop(flush_stream=True)

            audio_cfg = self._config["audio"]
            min_dur = float(audio_cfg.get("min_duration_sec", 0.25))
            min_rms = float(audio_cfg.get("min_rms", 0.0005))

            if audio.size == 0 or duration_sec < min_dur:
                logger.info("录音时长过短 (%.2fs < %.2fs)，跳过识别", duration_sec, min_dur)
                if live_sid:
                    engine.cancel_session(live_sid)
                return

            # Use max 100ms chunk RMS (plus live-session activity check) so soft distant speech
            # with natural pauses is NEVER mistakenly discarded by whole-recording average RMS!
            sr = self.recorder.target_sample_rate
            win_len = max(320, int(sr * 0.1))
            if audio.size >= win_len:
                n_win = audio.size // win_len
                trimmed = audio[: n_win * win_len].reshape(n_win, win_len)
                peak_chunk_rms = float(np.max(np.sqrt(np.mean(np.square(trimmed), axis=1))))
            else:
                peak_chunk_rms = float(np.sqrt(np.mean(np.square(audio))))

            if peak_chunk_rms < min_rms and not engine.has_session_activity(live_sid):
                logger.info(
                    "未检测到有效人声 (peak_rms=%.5f < %.5f, mic=%s)，跳过识别",
                    peak_chunk_rms,
                    min_rms,
                    self.recorder.active_device_name,
                )
                engine.cancel_session(live_sid)
                return

            if not self.floating_mic.should_suppress_main_hud():
                self.hud.show_polishing()

            res = engine.finish_session(
                live_sid,
                full_audio=audio,
                sample_rate=self.recorder.target_sample_rate,
            )

            if not res.ok:
                err_msg = res.error or "网络超时，请重试"
                logger.warning(
                    "云端听写失败 (engine=%s, audio=%.2fs, wait=%.0fms, warm=%s, err=%s)",
                    res.engine,
                    duration_sec,
                    res.stop_to_final_ms,
                    res.was_warm,
                    err_msg,
                )
                toast_msg = (
                    err_msg
                    if any(k in err_msg for k in ("API Key", "config.json"))
                    else "网络超时，请重试"
                )
                self.hud.show_error(toast_msg)
                self.sound.play_error()
                keep_hud_toast = True
                return

            final_text = res.text.strip()
            if not final_text:
                logger.info(
                    "云端识别结果为空 (audio=%.2fs, wait=%.0fms)，跳过上屏",
                    duration_sec,
                    res.stop_to_final_ms,
                )
                return

            with self._state_lock:
                self._last_dictated_text = final_text
            self.tray.refresh_title()

            paste_cfg = self._config.get("paste") if isinstance(self._config.get("paste"), dict) else {}
            auto_restore = bool(paste_cfg.get("auto_restore_target", True))
            settle_sec = max(0.02, float(paste_cfg.get("focus_settle_delay_ms", 80)) / 1000.0)
            resolution = resolve_and_prepare_paste_target(
                initial_target,
                auto_restore_target=auto_restore,
                exclude_hwnds=self._own_overlay_hwnds(),
                locator=self.floating_mic._locator,
                settle_delay_sec=settle_sec,
            )

            if not resolution.can_paste:
                saved_clip = self.paster.save_to_clipboard_only(final_text)
                with self._state_lock:
                    self._last_unpasted_text = final_text
                self.tray.refresh_title()
                reason = resolution.fallback_reason or "未能切回目标窗"
                logger.warning(
                    "目标窗口不可上屏 (%s)，已安全写入剪贴板 (saved=%s, engine=%s): %s",
                    reason,
                    saved_clip,
                    res.engine,
                    final_text,
                )
                self.hud.show_clipboard_fallback(final_text, reason=reason, duration_ms=6000)
                keep_hud_toast = True
                return

            outcome = self.paster.paste_text_ex(
                final_text,
                preserve_clipboard=resolution.preserve_clipboard_backup,
                focus_restored=resolution.focus_restored,
            )
            pasted = outcome.ok
            logger.info(
                "上屏完成 (ok=%s, target_hwnd=%d, restored_focus=%s, clip_backup=%s, engine=%s, warm=%s, summarized=%s, audio=%.2fs, stop_to_final=%.0fms, interims=%d, finals=%d): %s",
                pasted,
                resolution.target_hwnd,
                resolution.focus_restored,
                outcome.clipboard_preserved,
                res.engine,
                res.was_warm,
                res.was_summarized,
                duration_sec,
                res.stop_to_final_ms,
                res.interim_count,
                res.final_count,
                final_text,
            )
            if pasted:
                if resolution.preserve_clipboard_backup:
                    with self._state_lock:
                        self._last_unpasted_text = final_text
                else:
                    with self._state_lock:
                        self._last_unpasted_text = ""
                if not self.floating_mic.should_suppress_main_hud() or resolution.focus_restored:
                    self.hud.show_done(final_text, summarized=res.was_summarized)
                    keep_hud_toast = True
            else:
                if not outcome.clipboard_preserved:
                    self.paster.save_to_clipboard_only(final_text)
                with self._state_lock:
                    self._last_unpasted_text = final_text
                self.tray.refresh_title()
                self.hud.show_clipboard_fallback(final_text, reason="直接上屏失败，已存剪贴板", duration_ms=6000)
                self.sound.play_error()
                keep_hud_toast = True
        except Exception:
            logger.exception("语音识别或上屏流程异常")
            self.hud.show_error("网络超时，请重试")
            self.sound.play_error()
            keep_hud_toast = True
        finally:
            with self._state_lock:
                if self._active_live_sid == live_sid:
                    self._active_live_sid = 0
                    self._active_engine = None
                should_reset = (self._session_id == session_id) and not self._stopping
            if not keep_hud_toast:
                self.hud.hide()
            if should_reset:
                self._set_state(AppState.IDLE)

    def switch_mode(self, new_mode: str, persist: bool = True) -> bool:
        """Hot-switch voice engine (`gemini_live` <-> `dashscope_live`) immediately with zero restart."""
        target = normalize_engine_mode(new_mode)
        with self._state_lock:
            if self._stopping:
                return False
            if self._state == AppState.POLISHING:
                logger.info("正在收尾上屏中，稍后再切换语音引擎")
                return False
            was_recording = self._state == AppState.RECORDING
        if was_recording:
            self.cancel_recording()

        with self._state_lock:
            prev = self._mode
            self._mode = target
            self._config["mode"] = target

        if persist:
            try:
                save_mode_to_config(target, self._config_path)
            except Exception:
                logger.exception("保存引擎模式到 config.json 失败")

        if target == "dashscope_live":
            self.dashscope_live.refresh_api_key(config_path=self._config_path)

        self.gemini_live.set_standby_active(target == "gemini_live")
        self.dashscope_live.set_standby_active(target == "dashscope_live")
        badge_name, pill_label = self._engine_hud_labels(target)
        self.hud.set_engine_label(badge_name, pill_label)
        self.floating_mic.set_engine_label(badge_name)
        self.tray.refresh_title()
        if prev != target:
            self.sound.play_start()
        logger.info(
            "已热切换语音引擎: %s -> %s (%s)",
            prev,
            target,
            self._describe_active_pipeline(),
        )
        return True

    def set_floating_mic_enabled(self, enabled: bool, persist: bool = True) -> bool:
        """Toggle cursor-side floating mic button immediately and persist to config.json."""
        val = bool(enabled)
        with self._state_lock:
            hud_sec = self._config.get("hud")
            if not isinstance(hud_sec, dict):
                hud_sec = {}
                self._config["hud"] = hud_sec
            hud_sec["floating_mic_enabled"] = val
        if persist:
            try:
                save_floating_mic_to_config(val, self._config_path)
            except Exception:
                logger.exception("保存悬浮麦按钮开关到 config.json 失败")
        self.floating_mic.set_enabled(val)
        self.tray.refresh_title()
        return val

    def toggle_floating_mic(self) -> bool:
        return self.set_floating_mic_enabled(not self.floating_mic.enabled, persist=True)

    def repaste_last_text(self) -> bool:
        """One-click repaste the most recent dictated/clipboard-fallback text into the active window."""
        with self._state_lock:
            text = (self._last_unpasted_text or self._last_dictated_text or "").strip()
        if not text:
            return False
        outcome = self.paster.paste_text_ex(text, preserve_clipboard=False)
        if outcome.ok:
            with self._state_lock:
                self._last_unpasted_text = ""
            self.hud.show_done(text, summarized=False)
            self.tray.refresh_title()
            logger.info("已一键重贴上次语音文本 (%d 字)", len(text))
            return True
        self.paster.save_to_clipboard_only(text)
        self.hud.show_error("重贴失败，文本仍在剪贴板")
        self.sound.play_error()
        return False

    def _on_floating_position_changed(self, updates: dict[str, Any]) -> None:
        if not updates:
            return
        with self._state_lock:
            hud_sec = self._config.get("hud")
            if not isinstance(hud_sec, dict):
                hud_sec = {}
                self._config["hud"] = hud_sec
            for k, v in updates.items():
                hud_sec[k] = v
            normalize_hud_config(hud_sec)
        try:
            save_hud_partial_to_config(updates, self._config_path)
        except Exception:
            logger.exception("保存悬浮窗拖拽坐标到 config.json 失败")

    def apply_floating_hud_live(
        self,
        hud_updates: dict[str, Any],
        paste_updates: dict[str, Any] | None = None,
    ) -> bool:
        """Hot-apply floating window mode/position/appearance changes immediately and persist to disk."""
        try:
            with self._state_lock:
                hud_sec = self._config.get("hud")
                if not isinstance(hud_sec, dict):
                    hud_sec = {}
                    self._config["hud"] = hud_sec
                for k, v in (hud_updates or {}).items():
                    hud_sec[k] = v
                normalize_hud_config(hud_sec)
                hud_snapshot = dict(hud_sec)

                paste_snapshot: dict[str, Any] | None = None
                if paste_updates:
                    paste_sec = self._config.get("paste")
                    if not isinstance(paste_sec, dict):
                        paste_sec = {}
                        self._config["paste"] = paste_sec
                    for k, v in paste_updates.items():
                        paste_sec[k] = v
                    paste_snapshot = dict(paste_sec)
                badge_name, pill_label = self._engine_hud_labels(self._mode)

            save_hud_partial_to_config(
                hud_updates or {},
                self._config_path,
                paste_updates=paste_updates,
            )
            self.floating_mic.update_hud_config(hud_snapshot, engine_label=badge_name)
            self.hud.update_config(
                hud_snapshot,
                hotkey_label=self.hotkey.key_label,
                engine_badge_name=badge_name,
                engine_pill_label=pill_label,
            )
            if paste_snapshot is not None:
                self.paster.update_config(paste_snapshot)
            self.tray.refresh_title()
            return True
        except Exception:
            logger.exception("实时热切换悬浮窗配置失败")
            return False

    def reset_floating_position(self) -> dict[str, Any]:
        """Reset floating widget coordinates/offsets to defaults immediately and persist."""
        return self.floating_mic.reset_position(persist=True)

    def open_control_panel(self) -> None:
        """Open (or bring to front) the desktop settings control panel without blocking tray."""
        try:
            self.control_panel.open()
        except Exception:
            logger.exception("打开控制面板失败")
            self.sound.play_error()

    def get_config_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            return copy.deepcopy(self._config)

    def get_input_devices(self) -> list[tuple[int | None, str]]:
        """Return live refreshed audio input devices for the Control Panel dropdown."""
        return list_audio_input_devices(refresh=True)

    def _stop_idle_mic_probe(self) -> None:
        with self._probe_lock:
            timer = self._probe_timer
            self._probe_timer = None
            stream = self._probe_stream
            self._probe_stream = None
            self._probe_device = ...
            self._probe_rms = 0.0
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _check_idle_mic_probe_timeout(self) -> None:
        with self._probe_lock:
            idle_for = time.monotonic() - self._probe_last_poll_mono
            has_stream = self._probe_stream is not None
        if has_stream and idle_for >= 0.55:
            self._stop_idle_mic_probe()
        elif has_stream and not self._stopping:
            with self._probe_lock:
                t = threading.Timer(0.5, self._check_idle_mic_probe_timeout)
                t.daemon = True
                self._probe_timer = t
                t.start()

    def get_live_mic_level(self) -> tuple[list[float], float]:
        """Return live mic visual levels & RMS for Control Panel mic test (works both recording & idle)."""
        if self.is_recording():
            self._stop_idle_mic_probe()
            return self.recorder.get_visual_levels(num_bars=20)

        # Determine currently selected device in panel (if open) or configured device
        target_dev = self._config.get("audio", {}).get("device", None)
        try:
            if self.control_panel.is_open:
                target_dev = self.control_panel._get_selected_device_id()
        except Exception:
            pass

        with self._probe_lock:
            self._probe_last_poll_mono = time.monotonic()
            need_open = (self._probe_stream is None) or (self._probe_device != target_dev)

        if need_open:
            self._stop_idle_mic_probe()

            def _cb(indata: np.ndarray, _frames: int, _t: Any, _status: Any) -> None:
                if indata.size == 0:
                    return
                mono = indata[:, 0] if indata.ndim > 1 else indata
                sig = mono - float(np.mean(mono))
                rms = float(np.sqrt(np.mean(np.square(sig))))
                with self._probe_lock:
                    self._probe_rms = rms

            stream: sd.InputStream | None = None
            try:
                try:
                    stream = sd.InputStream(
                        samplerate=16000,
                        channels=1,
                        dtype="float32",
                        blocksize=800,
                        device=target_dev,
                        callback=_cb,
                    )
                    stream.start()
                except Exception:
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                    dev_info = sd.query_devices(target_dev, "input")
                    sr = int(round(dev_info["default_samplerate"]))
                    stream = sd.InputStream(
                        samplerate=sr,
                        channels=1,
                        dtype="float32",
                        blocksize=max(256, int(sr * 0.05)),
                        device=target_dev,
                        callback=_cb,
                    )
                    stream.start()
            except Exception as exc:
                logger.debug("控制面板试音探测流打开失败 (device=%s): %s", target_dev, exc)
                return [0.0] * 20, 0.0

            with self._probe_lock:
                self._probe_stream = stream
                self._probe_device = target_dev
                self._probe_last_poll_mono = time.monotonic()
                t = threading.Timer(0.6, self._check_idle_mic_probe_timeout)
                t.daemon = True
                self._probe_timer = t
                t.start()

        with self._probe_lock:
            rms = float(self._probe_rms)
        return [0.0] * 20, rms

    def open_config_file(self) -> None:
        try:
            os.startfile(str(self._config_path))
        except Exception:
            logger.exception("打开配置文件失败: %s", self._config_path)
            self.sound.play_error()

    def _apply_loaded_config(self, new_cfg: dict[str, Any], *, play_feedback: bool = True) -> None:
        new_mode = normalize_engine_mode(new_cfg.get("mode", "gemini_live"))
        with self._state_lock:
            self._config = new_cfg
            self._mode = new_mode

        self.sound.update_config(new_cfg["sound"])
        self.recorder.update_config(new_cfg["audio"])
        self.gemini_live.update_config(
            new_cfg["gemini"],
            polish_cfg=new_cfg.get("polish"),
        )
        self.dashscope_live.update_config(
            new_cfg["dashscope"],
            config_path=self._config_path,
        )
        self.gemini_live.set_standby_active(new_mode == "gemini_live")
        self.dashscope_live.set_standby_active(new_mode == "dashscope_live")
        self.paster.update_config(new_cfg["paste"])
        self.hotkey.update_config(new_cfg["hotkey"])
        badge_name, pill_label = self._engine_hud_labels(new_mode)
        hud_cfg_new = new_cfg.get("hud", {})
        self.hud.update_config(
            hud_cfg_new,
            hotkey_label=self.hotkey.key_label,
            engine_badge_name=badge_name,
            engine_pill_label=pill_label,
        )
        self.floating_mic.update_hud_config(hud_cfg_new, engine_label=badge_name)

        self.tray.refresh_title()
        if play_feedback:
            self.sound.play_start()
        logger.info(
            "配置已热重载 (mode=%s, transcription=%s, hotkey=%s, polish=%s, voice_summary=%s, hud_all=%s | %s)",
            new_mode,
            self.gemini_live.transcription_mode,
            self.hotkey.key_name,
            new_cfg.get("polish", {}).get("level", "light"),
            new_cfg.get("polish", {}).get("voice_summary_enabled", True),
            new_cfg.get("hud", {}).get("subtitle_show_all", True),
            self._describe_active_pipeline(),
        )

    def save_and_apply_config(self, new_cfg: dict[str, Any]) -> bool:
        """Persist Control Panel edits to config.json and hot-reload every running subsystem."""
        try:
            saved = save_config(new_cfg, self._config_path)
            self._apply_loaded_config(saved, play_feedback=True)
            return True
        except Exception:
            logger.exception("保存并热重载控制面板配置失败")
            self.sound.play_error()
            return False

    def reload_config(self) -> None:
        try:
            new_cfg = load_config(self._config_path)
            self._apply_loaded_config(new_cfg, play_feedback=True)
        except Exception:
            logger.exception("重载配置失败，保留原有配置")
            self.sound.play_error()

    def _describe_active_pipeline(self) -> str:
        if self.mode == "dashscope_live":
            if self.dashscope_live.is_active():
                polish_cfg = self._config.get("polish") if isinstance(self._config.get("polish"), dict) else {}
                polish_level = str(polish_cfg.get("level", "light")).strip().lower()
                polish_on = (
                    self.dashscope_live.polish_enabled
                    and bool(polish_cfg.get("enabled", True))
                    and polish_level != "off"
                )
                live_tag = "+live" if self.dashscope_live.realtime_polish_enabled else ""
                polish_desc = (
                    f"polish={self.dashscope_live.polish_model_name}({polish_level}{live_tag})"
                    if polish_on
                    else "polish=OFF"
                )
                return (
                    f"阿里云百炼国内直连流式 ({self.dashscope_live.model_name}, "
                    f"proto={self.dashscope_live.protocol_name}, vad={self.dashscope_live.vad_mode}, "
                    f"{polish_desc}, proxy={self.dashscope_live.proxy_description}, "
                    f"key来源={self.dashscope_live.api_key_source})"
                )
            return "阿里云百炼流式（未配置 DASHSCOPE_API_KEY，填入 config.json 即刻可用）"

        if self.gemini_live.is_active():
            return (
                f"Gemini Live 实时流式直传 ({self.gemini_live.model_name}, "
                f"{self.gemini_live.transcription_mode}, "
                f"vad={self.gemini_live.vad_mode}, standby=ON, proxy={self.gemini_live.proxy_description}, "
                f"key来源={self.gemini_live.api_key_source}; 无本地模型兜底)"
            )
        return "Gemini API Key 未配置（已停用本地 SenseVoice）"

    def run(self) -> None:
        if self._config.get("hud", {}).get("enabled", True):
            self.hud.start()
        self.floating_mic.start()
        self.hotkey.start()
        logger.info(
            "语音输入工具已就绪！按一下 [%s] 开始录音，再按一下结束上屏，按 Esc 取消。(麦克风: %s | 模式: %s)",
            self.hotkey.key_name,
            self.recorder.active_device_name,
            self._describe_active_pipeline(),
        )
        try:
            self.tray.run()
        finally:
            self._cleanup()

    def shutdown(self) -> None:
        with self._state_lock:
            self._stopping = True
            self._recording_flag = False
        logger.info("正在退出语音输入工具...")
        self.tray.stop()

    def _cleanup(self) -> None:
        with self._state_lock:
            self._stopping = True
            self._recording_flag = False
        self._stop_idle_mic_probe()
        try:
            self.control_panel.close(wait=False)
        except Exception:
            pass
        self.hotkey.stop()
        self.recorder.abort()
        self.gemini_live.close()
        self.dashscope_live.close()
        self.floating_mic.stop()
        self.hud.stop()
        logger.info("所有后台资源已释放，已安全退出。")
