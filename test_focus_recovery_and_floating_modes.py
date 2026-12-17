"""Comprehensive boundary, regression & stress tests for:
1. Cross-window focus loss & multi-tasking paste recovery (switch window, drag window,
   click titlebar/frame, switch to another editable box, original window closed -> clipboard
   fallback + 1-click repaste, modifier release, and auto_restore_target toggle).
2. All 5 floating window modes (`follow_caret`, `free_orb`, `dynamic_island`, `edge_dock`,
   `stealth`), live hot-switching, non-activating dragging + edge snap + coordinate persistence,
   visibility modes (`always`, `recording_only`, `focus_only`), opacity/scale/offset tuning,
   reset position, and Control Panel live-apply roundtrip.
3. Dual-engine (`dashscope_live` domestic direct + `gemini_live`) dictation continuity across
   window switches without dropping sessions or violating domestic direct routing.
"""

from __future__ import annotations

import copy
import ctypes
import json
import tempfile
import threading
import time
import unittest
from ctypes import wintypes
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from src.app import VoiceInputApp
from src.caret_locator import enable_dpi_awareness, get_monitor_work_area_for_point
from src.config import (
    DEFAULT_CONFIG,
    VALID_FLOATING_MODES,
    VALID_VISIBILITY_MODES,
    load_config,
    normalize_floating_mode,
    normalize_hud_config,
    normalize_visibility_mode,
    save_config,
    save_hud_partial_to_config,
)
from src.floating_mic import (
    FloatingMicButton,
    _MA_NOACTIVATE,
    _WM_MOUSEACTIVATE,
    _WS_EX_APPWINDOW,
    _WS_EX_LAYERED,
    _WS_EX_NOACTIVATE,
    _WS_EX_TOOLWINDOW,
    _WS_EX_TOPMOST,
    compute_dynamic_island_pos,
    compute_edge_dock_pos,
    compute_free_orb_pos,
    compute_stealth_bar_pos,
    render_dynamic_island_bgra,
    render_edge_dock_bgra,
    render_stealth_bar_bgra,
)
from src.focus_manager import (
    TargetWindowSnapshot,
    activate_target_window,
    capture_target_window,
    is_window_alive,
    resolve_and_prepare_paste_target,
    wait_until_drag_settles,
)
from src.gemini_live import LiveDictationResult
from src.paster import (
    TextPaster,
    get_clipboard_text,
    release_stuck_modifiers,
    send_ctrl_v,
    set_clipboard_text,
)
from src.tray import AppState
from test_floating_mic import _NativeTestWindow, _get_edit_text

enable_dpi_awareness()

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_INPUT_MOUSE = 0
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MI(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _IU(ctypes.Union):
    _fields_ = [("mi", _MI), ("pad", ctypes.c_ubyte * 32)]


class _INP(ctypes.Structure):
    _anonymous_ = ("_u",)
    _fields_ = [("type", wintypes.DWORD), ("_u", _IU)]


_user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INP), ctypes.c_int]
_user32.SendInput.restype = wintypes.UINT
_user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
_user32.SetCursorPos.restype = wintypes.BOOL
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.SetFocus.argtypes = [wintypes.HWND]
_user32.SetFocus.restype = wintypes.HWND
_user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
_user32.SendMessageW.restype = ctypes.c_ssize_t


def _real_mouse_drag(x0: int, y0: int, x1: int, y1: int, steps: int = 8) -> None:
    _user32.SetCursorPos(int(x0), int(y0))
    time.sleep(0.05)
    down = _INP(type=_INPUT_MOUSE, mi=_MI(0, 0, 0, _MOUSEEVENTF_LEFTDOWN, 0, 0))
    if _user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INP)) != 1:
        raise RuntimeError("SendInput drag down failed")
    time.sleep(0.03)
    for i in range(1, steps + 1):
        nx = int(round(x0 + (x1 - x0) * (i / float(steps))))
        ny = int(round(y0 + (y1 - y0) * (i / float(steps))))
        _user32.SetCursorPos(nx, ny)
        time.sleep(0.025)
    up = _INP(type=_INPUT_MOUSE, mi=_MI(0, 0, 0, _MOUSEEVENTF_LEFTUP, 0, 0))
    if _user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INP)) != 1:
        raise RuntimeError("SendInput drag up failed")
    time.sleep(0.06)


class _DummyEngine:
    """Fast deterministic mock live engine (supports both DashScope & Gemini paths)."""

    def __init__(self, name: str, transcript: str, *, proxy_desc: str = "direct(proxy=None,trust_env=False)") -> None:
        self.name = name
        self.transcript = transcript
        self.proxy_description = proxy_desc
        self.model_name = "qwen3-asr-flash-realtime" if "dashscope" in name else "gemini-3.5-transcribe-live"
        self.protocol_name = "realtime"
        self.vad_mode = "server_vad"
        self.polish_enabled = True
        self.realtime_polish_enabled = True
        self.polish_model_name = "qwen-flash"
        self.api_key_source = "test"
        self.transcription_mode = "VERBATIM"
        self.started_sids: list[int] = []
        self.finished_sids: list[int] = []
        self.cancelled_sids: list[int] = []
        self.pushed_chunks = 0
        self._sid = 0
        self._on_sub = None
        self._on_status = None

    def is_active(self) -> bool:
        return True

    def refresh_api_key(self, **_kw: Any) -> None:
        pass

    def set_standby_active(self, _active: bool) -> None:
        pass

    def update_config(self, *_a: Any, **_kw: Any) -> None:
        pass

    def close(self) -> None:
        pass

    def has_session_activity(self, _sid: int) -> bool:
        return True

    def start_session(self, on_subtitle: Any = None, on_status: Any = None) -> int:
        self._sid += 1
        self._on_sub = on_subtitle
        self._on_status = on_status
        self.started_sids.append(self._sid)
        if on_status:
            on_status("listening")
        if on_subtitle:
            on_subtitle(self.transcript[:8])
        return self._sid

    def push_pcm(self, _sid: int, _pcm: bytes, rms: float = 0.0) -> None:
        self.pushed_chunks += 1

    def finish_session(self, sid: int, **_kw: Any) -> LiveDictationResult:
        self.finished_sids.append(sid)
        return LiveDictationResult(
            text=self.transcript,
            ok=True,
            engine=self.name,
            stop_to_final_ms=18.0,
            connect_ms=10.0,
            was_warm=True,
            interim_count=2,
            final_count=1,
        )

    def cancel_session(self, sid: int | None = None) -> None:
        if sid is not None:
            self.cancelled_sids.append(sid)


class _DummyRecorder:
    def __init__(self) -> None:
        self.target_sample_rate = 16000
        self.active_device_name = "Test Mic"
        self.fallback_notice = ""
        self.max_duration_reached = False
        self._cb = None

    def update_config(self, _cfg: Any) -> None:
        pass

    def start(self, on_pcm_chunk: Any = None, **_kw: Any) -> None:
        self._cb = on_pcm_chunk
        if on_pcm_chunk:
            # Push a small voiced PCM chunk
            pcm = (np.ones(1600, dtype=np.float32) * 0.05 * 32767.0).astype("<i2").tobytes()
            on_pcm_chunk(pcm, 0.05)

    def stop(self, flush_stream: bool = True) -> tuple[np.ndarray, float]:
        del flush_stream
        return np.ones(16000, dtype=np.float32) * 0.05, 1.0

    def abort(self) -> None:
        pass

    def get_visual_levels(self, num_bars: int = 20) -> tuple[list[float], float]:
        return [0.45] * num_bars, 0.05

    def get_zero_signal_duration_sec(self) -> float:
        return 0.0


class ConfigAndGeometryUnitTests(unittest.TestCase):
    def test_config_normalization_and_partial_persistence(self) -> None:
        self.assertEqual(normalize_floating_mode("island"), "dynamic_island")
        self.assertEqual(normalize_floating_mode("orb"), "free_orb")
        self.assertEqual(normalize_floating_mode("dock"), "edge_dock")
        self.assertEqual(normalize_floating_mode("minimal"), "stealth")
        self.assertEqual(normalize_floating_mode("unknown_xyz"), "follow_caret")

        self.assertEqual(normalize_visibility_mode("always"), "always")
        self.assertEqual(normalize_visibility_mode("recording_only"), "recording_only")
        self.assertEqual(normalize_visibility_mode("invalid"), "focus_only")

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            base = copy.deepcopy(DEFAULT_CONFIG)
            save_config(base, cfg_path)

            save_hud_partial_to_config(
                {
                    "floating_mode": "dynamic_island",
                    "visibility_mode": "always",
                    "floating_opacity": 0.20,  # clamped to 0.35
                    "floating_scale": 2.50,    # clamped to 1.50
                    "follow_offset_x": 999,    # clamped to 120
                    "follow_offset_y": -999,   # clamped to -120
                    "cursor_follow_offset_x": 999,   # clamped to 240
                    "cursor_follow_offset_y": -999,  # clamped to -120
                    "free_pos_x": 320,
                    "free_pos_y": 240,
                    "island_position": "bottom",
                    "edge_dock_side": "left",
                    "edge_dock_y_ratio": 0.99, # clamped to 0.92
                    "stealth_show_recording_bar": False,
                },
                cfg_path,
                paste_updates={"auto_restore_target": False},
            )
            reloaded = load_config(cfg_path)
            h = reloaded["hud"]
            self.assertEqual(h["floating_mode"], "dynamic_island")
            self.assertEqual(h["visibility_mode"], "always")
            self.assertEqual(h["floating_opacity"], 0.35)
            self.assertEqual(h["floating_scale"], 1.50)
            self.assertEqual(h["follow_offset_x"], 120)
            self.assertEqual(h["follow_offset_y"], -120)
            self.assertEqual(h["cursor_follow_offset_x"], 240)
            self.assertEqual(h["cursor_follow_offset_y"], -120)
            self.assertEqual((h["free_pos_x"], h["free_pos_y"]), (320, 240))
            self.assertEqual(h["island_position"], "bottom")
            self.assertEqual(h["edge_dock_side"], "left")
            self.assertEqual(h["edge_dock_y_ratio"], 0.92)
            self.assertFalse(h["stealth_show_recording_bar"])
            self.assertFalse(reloaded["paste"]["auto_restore_target"])

    def test_five_mode_geometry_and_renderers(self) -> None:
        wa = (0, 0, 1920, 1040)
        # Mode 2: free_orb default + soft edge snap
        dx, dy = compute_free_orb_pos(None, None, wa, 46, 46, snap_edges=True)
        self.assertGreaterEqual(dx, 0)
        self.assertLessEqual(dx + 46, 1920)

        sx, sy = compute_free_orb_pos(18, 22, wa, 46, 46, snap_edges=True, snap_dist=28, margin=10)
        self.assertEqual((sx, sy), (10, 10), "靠近左上边缘应触发轻吸附")

        nsx, nsy = compute_free_orb_pos(500, 400, wa, 46, 46, snap_edges=True)
        self.assertEqual((nsx, nsy), (500, 400))

        # Mode 3: dynamic_island top/bottom center
        tx, ty = compute_dynamic_island_pos(wa, 420, 56, position="top")
        self.assertEqual(tx, (1920 - 420) // 2)
        self.assertEqual(ty, 12)
        bx, by = compute_dynamic_island_pos(wa, 420, 56, position="bottom")
        self.assertEqual(bx, (1920 - 420) // 2)
        self.assertEqual(by, 1040 - 56 - 12)

        # Mode 4: edge_dock left/right flush
        lx, ly = compute_edge_dock_pos(wa, 20, 72, side="left", y_ratio=0.5)
        self.assertEqual(lx, 0)
        rx, ry = compute_edge_dock_pos(wa, 56, 72, side="right", y_ratio=0.5)
        self.assertEqual(rx, 1920 - 56)
        self.assertEqual(ly, ry)

        # Mode 5: stealth bar
        stx, sty = compute_stealth_bar_pos(wa, 212, 36)
        self.assertEqual(stx, (1920 - 212) // 2)
        self.assertEqual(sty, 14)

        # Renderers produce exact premultiplied BGRA buffer sizes without errors
        for st in (AppState.IDLE, AppState.RECORDING, AppState.POLISHING):
            b1 = render_dynamic_island_bgra(
                440, 96, st, levels=[0.5] * 14, elapsed_sec=12.4, preview_text="实时预览测试 Orca 灵动岛"
            )
            self.assertEqual(len(b1), 440 * 96 * 4)
            b2 = render_edge_dock_bgra(140, 56, st, side="right", expanded=True, levels=[0.6] * 7, elapsed_sec=5.0)
            self.assertEqual(len(b2), 140 * 56 * 4)
            b3 = render_stealth_bar_bgra(212, 36, st, levels=[0.3] * 8, elapsed_sec=3.0)
            self.assertEqual(len(b3), 212 * 36 * 4)

    def test_paster_modifier_release_and_scancode_ctrl_v(self) -> None:
        sent_batches: list[list[tuple[int, int, int]]] = []

        def _fake_send(n: int, arr: Any, _sz: int) -> int:
            batch = []
            for i in range(n):
                ki = arr[i].ki
                batch.append((int(ki.wVk), int(ki.wScan), int(ki.dwFlags)))
            sent_batches.append(batch)
            return n

        # Simulate stuck Alt + Shift keys during paste
        def _fake_key_state(vk: int) -> int:
            return -32768 if vk in (0xA4, 0xA0) else 0

        with patch("src.paster.user32.GetAsyncKeyState", side_effect=_fake_key_state), patch(
            "src.paster.user32.SendInput", side_effect=_fake_send
        ):
            ok = send_ctrl_v(step_delay_sec=0.0)
            self.assertTrue(ok)
            # First batch releases held Alt & Shift; second batch sends Ctrl+V with scan codes
            self.assertEqual(len(sent_batches), 2)
            released_vks = {vk for vk, _sc, fl in sent_batches[0] if fl == 0x0002}
            self.assertIn(0xA4, released_vks)
            self.assertIn(0xA0, released_vks)
            ctrl_v_vks = [vk for vk, _sc, _fl in sent_batches[1]]
            self.assertEqual(ctrl_v_vks, [0x11, 0x56, 0x56, 0x11])
            # Scan codes populated for V key (0x56)
            self.assertGreater(sent_batches[1][1][1], 0)


class CrossWindowFocusRecoveryLiveTests(unittest.TestCase):
    """Real Win32 multi-window end-to-end tests proving cross-window focus loss is fixed."""

    def test_cross_window_click_away_auto_restores_and_pastes_plus_closed_window_fallback(self) -> None:
        win_a = _NativeTestWindow(editable=True, x=180, y=180, w=420, h=200)
        win_b = _NativeTestWindow(editable=False, x=640, y=180, w=380, h=200)
        win_c = _NativeTestWindow(editable=True, x=180, y=420, w=420, h=200)
        paster = TextPaster({"restore_clipboard": True, "restore_delay_ms": 200, "pre_paste_delay_ms": 20})
        try:
            # --- Scenario 1: Start in Edit A -> click Non-Editable B -> finish -> auto-restore A & paste! ---
            win_a.focus()
            time.sleep(0.15)
            snap_a = capture_target_window()
            self.assertIsNotNone(snap_a)
            assert snap_a is not None
            self.assertEqual(snap_a.fg_hwnd, win_a.hwnd)
            self.assertEqual(snap_a.focus_hwnd, win_a.child_hwnd)

            # User clicks away to non-editable window B while speaking
            win_b.focus()
            time.sleep(0.15)
            self.assertEqual(int(_user32.GetForegroundWindow() or 0), win_b.hwnd)

            # Finish dictation -> should auto-restore win_a and paste reliably!
            res1 = resolve_and_prepare_paste_target(snap_a, auto_restore_target=True, settle_delay_sec=0.06)
            self.assertTrue(res1.can_paste, f"应自动切回原窗口 A: {res1}")
            self.assertTrue(res1.focus_restored)
            self.assertEqual(res1.target_hwnd, win_a.hwnd)
            self.assertEqual(int(_user32.GetForegroundWindow() or 0), win_a.hwnd)

            out1 = paster.paste_text_ex("跨窗切回成功A1", focus_restored=res1.focus_restored)
            self.assertTrue(out1.ok)
            time.sleep(0.12)
            self.assertIn("跨窗切回成功A1", _get_edit_text(win_a.child_hwnd))

            # --- Scenario 2: Click back on win_a top-level frame (child Edit loses hwndFocus) -> restore child focus! ---
            win_b.focus()
            time.sleep(0.10)
            _user32.SetForegroundWindow(win_a.hwnd)
            time.sleep(0.08)
            res2 = resolve_and_prepare_paste_target(snap_a, auto_restore_target=True, settle_delay_sec=0.05)
            self.assertTrue(res2.can_paste)
            self.assertEqual(res2.target_hwnd, win_a.hwnd)
            out2 = paster.paste_text_ex("+续写A2")
            self.assertTrue(out2.ok)
            time.sleep(0.12)
            self.assertIn("跨窗切回成功A1+续写A2", _get_edit_text(win_a.child_hwnd))

            # --- Scenario 3: User intentionally switches to DIFFERENT editable window C -> paste directly into C! ---
            win_c.focus()
            time.sleep(0.15)
            res3 = resolve_and_prepare_paste_target(snap_a, auto_restore_target=True, settle_delay_sec=0.05)
            self.assertTrue(res3.can_paste)
            self.assertEqual(res3.target_hwnd, win_c.hwnd)
            self.assertFalse(res3.used_initial_target)
            out3 = paster.paste_text_ex("切到新输入框C3")
            self.assertTrue(out3.ok)
            time.sleep(0.12)
            self.assertIn("切到新输入框C3", _get_edit_text(win_c.child_hwnd))

            # --- Scenario 4: Original window A CLOSED mid-speech -> clipboard fallback (zero text loss!) ---
            win_a.close()
            time.sleep(0.15)
            self.assertFalse(is_window_alive(snap_a.fg_hwnd))
            win_b.focus()
            time.sleep(0.12)
            res4 = resolve_and_prepare_paste_target(snap_a, auto_restore_target=True, settle_delay_sec=0.05)
            self.assertFalse(res4.can_paste)
            self.assertIn("已关闭", res4.fallback_reason)
            self.assertTrue(paster.save_to_clipboard_only("窗口已关绝不丢字"))
            time.sleep(0.28)
            self.assertEqual(get_clipboard_text(), "窗口已关绝不丢字")

            # --- Scenario 5: auto_restore_target=False respects user preference ---
            win_c.focus()
            time.sleep(0.12)
            snap_c = capture_target_window()
            self.assertIsNotNone(snap_c)
            win_b.focus()
            time.sleep(0.12)
            res5 = resolve_and_prepare_paste_target(snap_c, auto_restore_target=False, settle_delay_sec=0.05)
            self.assertFalse(res5.used_initial_target)
            self.assertEqual(int(_user32.GetForegroundWindow() or 0), win_b.hwnd)
        finally:
            win_a.close()
            win_b.close()
            win_c.close()

    def test_app_dual_engine_focus_recovery_and_closed_window_repaste_e2e(self) -> None:
        """Full VoiceInputApp E2E for BOTH DashScope (direct) and Gemini engines across focus switches."""
        win_edit = _NativeTestWindow(editable=True, x=200, y=200, w=440, h=200)
        win_other = _NativeTestWindow(editable=False, x=680, y=200, w=380, h=200)
        win_repaste = _NativeTestWindow(editable=True, x=200, y=440, w=440, h=200)

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg["mode"] = "dashscope_live"
            cfg["gemini"]["standby_enabled"] = False
            cfg["sound"]["enabled"] = False
            cfg["paste"]["auto_restore_target"] = True
            cfg["paste"]["restore_delay_ms"] = 120
            cfg["hud"]["done_flash_ms"] = 200
            save_config(cfg, cfg_path)

            app = VoiceInputApp(config_path=cfg_path, enable_hud=True)
            try:
                # Verify real DashScope engine maintains strict domestic direct proxy setting
                self.assertIn("proxy=None", app.dashscope_live.proxy_description)
                self.assertIn("trust_env=False", app.dashscope_live.proxy_description)

                # Swap engines & recorder with deterministic mocks for offline E2E verification
                dash_mock = _DummyEngine("dashscope_live:qwen3-asr-flash-realtime", "百炼直连跨窗上屏OK")
                gem_mock = _DummyEngine("gemini_live:gemini-3.5-transcribe-live", "+Gemini双引擎OK", proxy_desc="auto:proxy")
                app.dashscope_live.close()
                app.gemini_live.close()
                app.dashscope_live = dash_mock  # type: ignore[assignment]
                app.gemini_live = gem_mock  # type: ignore[assignment]
                app.recorder = _DummyRecorder()  # type: ignore[assignment]

                self.assertTrue(app.hud.start(timeout_sec=4.0))
                self.assertTrue(app.floating_mic.start(timeout_sec=4.0))

                # Round 1 (DashScope engine): Start in win_edit -> click win_other -> stop -> lands in win_edit!
                win_edit.focus()
                time.sleep(0.15)
                app.toggle_recording()
                self.assertEqual(app.state, AppState.RECORDING)
                win_other.focus()
                time.sleep(0.15)
                # Recording must NEVER be cancelled by switching windows!
                self.assertEqual(app.state, AppState.RECORDING)
                self.assertEqual(dash_mock.cancelled_sids, [])
                app.toggle_recording()
                time.sleep(0.25)
                self.assertEqual(app.state, AppState.IDLE)
                self.assertIn("百炼直连跨窗上屏OK", _get_edit_text(win_edit.child_hwnd))

                # Round 2 (Switch to Gemini engine): Start in win_edit -> click win_other -> stop -> lands in win_edit!
                self.assertTrue(app.switch_mode("gemini_live", persist=True))
                win_edit.focus()
                time.sleep(0.15)
                # Move caret to end of existing text via EM_SETSEL
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                app.toggle_recording()
                self.assertEqual(app.state, AppState.RECORDING)
                win_other.focus()
                time.sleep(0.15)
                self.assertEqual(app.state, AppState.RECORDING)
                app.toggle_recording()
                time.sleep(0.25)
                self.assertEqual(app.state, AppState.IDLE)
                self.assertIn("百炼直连跨窗上屏OK+Gemini双引擎OK", _get_edit_text(win_edit.child_hwnd))

                # Round 2b: Titlebar drag of win_edit mid-speech -> still pastes cleanly!
                gem_mock.transcript = "+拖窗不断流OK"
                win_edit.focus()
                time.sleep(0.12)
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                app.toggle_recording()
                self.assertEqual(app.state, AppState.RECORDING)
                # Drag win_edit by its titlebar (+80px right, +40px down) while recording!
                rc = wintypes.RECT()
                _user32.GetWindowRect(win_edit.hwnd, ctypes.byref(rc))
                tb_x = (int(rc.left) + int(rc.right)) // 2
                tb_y = int(rc.top) + 14
                _real_mouse_drag(tb_x, tb_y, tb_x + 80, tb_y + 40, steps=6)
                time.sleep(0.10)
                self.assertEqual(app.state, AppState.RECORDING, "拖动窗口绝不能中断录音！")
                app.toggle_recording()
                time.sleep(0.28)
                self.assertEqual(app.state, AppState.IDLE)
                self.assertIn("+拖窗不断流OK", _get_edit_text(win_edit.child_hwnd))

                # Round 2c: Minimized original window recovery -> SW_RESTORE + paste!
                gem_mock.transcript = "+最小化恢复OK"
                win_edit.focus()
                time.sleep(0.12)
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                app.toggle_recording()
                self.assertEqual(app.state, AppState.RECORDING)
                _user32.ShowWindow(win_edit.hwnd, 6)  # SW_MINIMIZE
                win_other.focus()
                time.sleep(0.15)
                app.toggle_recording()
                time.sleep(0.32)
                self.assertEqual(app.state, AppState.IDLE)
                self.assertIn("+最小化恢复OK", _get_edit_text(win_edit.child_hwnd))

                # Round 3: Start in win_edit -> CLOSE win_edit mid-speech -> stop -> clipboard fallback + HUD click repaste!
                dash_mock.transcript = "原窗已关一键重贴OK"
                self.assertTrue(app.switch_mode("dashscope_live", persist=False))
                win_edit.focus()
                time.sleep(0.12)
                app.toggle_recording()
                self.assertEqual(app.state, AppState.RECORDING)
                win_edit.close()
                time.sleep(0.12)
                win_other.focus()
                time.sleep(0.12)
                app.toggle_recording()
                time.sleep(0.30)
                self.assertEqual(app.state, AppState.IDLE)
                self.assertEqual(get_clipboard_text(), "原窗已关一键重贴OK")
                # HUD entered clickable clipboard fallback mode while preserving WS_EX_NOACTIVATE
                hud_ex = app.hud.get_ex_style()
                self.assertTrue(bool(hud_ex & _WS_EX_NOACTIVATE))
                self.assertEqual(app.hud._mode, app.hud._MODE_CLIPBOARD_FALLBACK)

                # User focuses win_repaste and triggers one-click repaste via HUD click handler
                win_repaste.focus()
                time.sleep(0.15)
                pl, pt, pr, pb = app.hud.get_pill_screen_rect()
                cx, cy = (pl + pr) // 2, (pt + pb) // 2
                self.assertTrue(app.hud.is_point_in_capsule(cx, cy))
                self.assertTrue(app.repaste_last_text())
                time.sleep(0.15)
                self.assertIn("原窗已关一键重贴OK", _get_edit_text(win_repaste.child_hwnd))
            finally:
                app._cleanup()
                win_edit.close()
                win_other.close()
                win_repaste.close()


class FiveFloatingModesLiveStressTests(unittest.TestCase):
    """Multi-round hot-switching, non-activating drag, persistence & Control Panel integration tests."""

    def test_five_modes_hot_switch_non_activating_drag_and_control_panel_live_apply(self) -> None:
        win_edit = _NativeTestWindow(editable=True, x=240, y=260, w=420, h=200)
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg["gemini"]["standby_enabled"] = False
            cfg["sound"]["enabled"] = False
            save_config(cfg, cfg_path)

            app = VoiceInputApp(config_path=cfg_path, enable_hud=True)
            try:
                self.assertTrue(app.hud.start(timeout_sec=4.0))
                self.assertTrue(app.floating_mic.start(timeout_sec=4.0))

                # 1. Rapid 3-round stress cycling across all 5 modes + visibility + opacity + scale
                for rnd in range(3):
                    for mode in VALID_FLOATING_MODES:
                        ok = app.apply_floating_hud_live(
                            {
                                "floating_mic_enabled": True,
                                "floating_mode": mode,
                                "visibility_mode": "always" if mode != "stealth" else "recording_only",
                                "floating_opacity": 0.70 + 0.1 * rnd,
                                "floating_scale": 0.90 + 0.1 * rnd,
                                "island_position": "bottom" if rnd % 2 else "top",
                                "edge_dock_side": "left" if rnd % 2 else "right",
                                "stealth_show_recording_bar": bool(rnd % 2 == 0),
                            }
                        )
                        self.assertTrue(ok)
                        time.sleep(0.08)
                        ex = app.floating_mic.get_ex_style()
                        self.assertTrue(bool(ex & _WS_EX_NOACTIVATE), f"模式 {mode} 缺失 WS_EX_NOACTIVATE")
                        self.assertTrue(bool(ex & _WS_EX_TOPMOST))
                        self.assertTrue(bool(ex & _WS_EX_TOOLWINDOW))
                        self.assertTrue(bool(ex & _WS_EX_LAYERED))
                        self.assertFalse(bool(ex & _WS_EX_APPWINDOW))
                        ma = int(_user32.SendMessageW(app.floating_mic.get_hwnd(), _WM_MOUSEACTIVATE, 0, 0))
                        self.assertEqual(ma, _MA_NOACTIVATE)

                # 2. Dynamic Island dynamic expansion on RECORDING + live preview -> collapse on IDLE
                app.apply_floating_hud_live(
                    {
                        "floating_mode": "dynamic_island",
                        "visibility_mode": "always",
                        "island_position": "top",
                        "floating_scale": 1.0,
                    }
                )
                time.sleep(0.12)
                self.assertTrue(app.floating_mic.is_visible())
                self.assertTrue(app.floating_mic.should_suppress_main_hud())
                idle_w, idle_h = app.floating_mic.get_window_size()

                app.floating_mic.set_recording_context(start_monotonic=time.monotonic())
                app.floating_mic.set_app_state(AppState.RECORDING)
                time.sleep(0.12)
                rec_w, rec_h = app.floating_mic.get_window_size()
                self.assertGreater(rec_w, idle_w * 2, f"灵动岛录音时应动态展开宽度: {idle_w} -> {rec_w}")

                app.floating_mic.set_live_preview("正在说话测试灵动岛实时字幕展开效果")
                time.sleep(0.12)
                prev_w, prev_h = app.floating_mic.get_window_size()
                self.assertGreater(prev_h, rec_h, f"灵动岛有实时字幕时应展开高度: {rec_h} -> {prev_h}")

                app.floating_mic.set_app_state(AppState.IDLE)
                time.sleep(0.12)
                back_w, back_h = app.floating_mic.get_window_size()
                self.assertEqual((back_w, back_h), (idle_w, idle_h))

                # 3. Edge Dock flush placement + vertical drag persistence + recording slide-out
                app.apply_floating_hud_live(
                    {
                        "floating_mode": "edge_dock",
                        "visibility_mode": "always",
                        "edge_dock_side": "right",
                        "edge_dock_y_ratio": 0.48,
                        "floating_scale": 1.0,
                    }
                )
                time.sleep(0.14)
                self.assertTrue(app.floating_mic.is_visible())
                dock_idle_w, dock_idle_h = app.floating_mic.get_window_size()
                ex0, ey0 = app.floating_mic.get_position()
                win_edit.focus()
                time.sleep(0.10)
                fg_before_dock_drag = int(_user32.GetForegroundWindow() or 0)
                _real_mouse_drag(ex0 + dock_idle_w // 2, ey0 + dock_idle_h // 2, ex0 + dock_idle_w // 2, ey0 + dock_idle_h // 2 + 120)
                time.sleep(0.18)
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg_before_dock_drag, "拖动侧边耳标绝不能抢焦点！")
                disk_dock = load_config(cfg_path)
                self.assertGreater(disk_dock["hud"]["edge_dock_y_ratio"], 0.48, "拖动侧边耳标后应持久化新垂直比例")

                app.floating_mic.set_app_state(AppState.RECORDING)
                time.sleep(0.12)
                dock_rec_w, _ = app.floating_mic.get_window_size()
                self.assertGreater(dock_rec_w, dock_idle_w * 3, "侧边耳标录音时应滑出展开")
                app.floating_mic.set_app_state(AppState.IDLE)
                time.sleep(0.10)

                # 4. Stealth Mode: hidden in IDLE, visible only in RECORDING when stealth_show_recording_bar=True
                app.apply_floating_hud_live(
                    {
                        "floating_mode": "stealth",
                        "stealth_show_recording_bar": True,
                    }
                )
                time.sleep(0.12)
                self.assertFalse(app.floating_mic.is_visible(), "极简隐身模式空闲时应无悬浮窗")
                app.floating_mic.set_app_state(AppState.RECORDING)
                time.sleep(0.12)
                self.assertTrue(app.floating_mic.is_visible(), "极简隐身开启极简状态条时录音应可见")
                app.apply_floating_hud_live({"stealth_show_recording_bar": False})
                time.sleep(0.12)
                self.assertFalse(app.floating_mic.is_visible(), "极简隐身关闭状态条时录音应完全隐身")
                app.floating_mic.set_app_state(AppState.IDLE)
                time.sleep(0.08)

                # 5. Free Orb real OS non-activating drag + coordinate persistence + reset_position!
                app.apply_floating_hud_live(
                    {
                        "floating_mode": "free_orb",
                        "visibility_mode": "always",
                        "free_pos_x": 520,
                        "free_pos_y": 360,
                        "free_edge_snap": True,
                        "floating_scale": 1.0,
                    }
                )
                time.sleep(0.15)
                self.assertTrue(app.floating_mic.is_visible())
                x0, y0 = app.floating_mic.get_position()
                bw, bh = app.floating_mic.get_window_size()

                # Focus win_edit before dragging the floating orb!
                win_edit.focus()
                time.sleep(0.15)
                fg_before = int(_user32.GetForegroundWindow() or 0)
                self.assertEqual(fg_before, win_edit.hwnd)
                clicks_before = app.floating_mic.click_count

                # Drag the free orb +140px right, +90px down via real OS SendInput
                _real_mouse_drag(x0 + bw // 2, y0 + bh // 2, x0 + bw // 2 + 140, y0 + bh // 2 + 90)
                time.sleep(0.20)

                fg_after = int(_user32.GetForegroundWindow() or 0)
                self.assertEqual(fg_after, fg_before, "拖动自由悬浮球绝不能抢走原输入框焦点！")
                self.assertEqual(app.floating_mic.click_count, clicks_before, "拖动悬浮球不应误触发录音点击！")
                x1, y1 = app.floating_mic.get_position()
                self.assertGreater(abs(x1 - x0) + abs(y1 - y0), 120, f"悬浮球应跟随拖动移动: ({x0},{y0}) -> ({x1},{y1})")

                # Persisted coordinates written cleanly to config.json
                disk_cfg = load_config(cfg_path)
                self.assertEqual(disk_cfg["hud"]["free_pos_x"], x1)
                self.assertEqual(disk_cfg["hud"]["free_pos_y"], y1)

                # Reset position restores free_pos_x/y to None and moves back to default corner
                app.reset_floating_position()
                time.sleep(0.15)
                disk_reset = load_config(cfg_path)
                self.assertIsNone(disk_reset["hud"]["free_pos_x"])
                self.assertIsNone(disk_reset["hud"]["free_pos_y"])
                self.assertEqual(disk_reset["hud"]["follow_offset_x"], 0)
                self.assertEqual(disk_reset["hud"]["follow_offset_y"], 0)
                self.assertEqual(disk_reset["hud"]["cursor_follow_offset_x"], 0)
                self.assertEqual(disk_reset["hud"]["cursor_follow_offset_y"], 0)

                # 6. Control Panel live hot-switch roundtrip (Tab 4 UI -> live app -> config.json)
                app.open_control_panel()
                self.assertTrue(app.control_panel.wait_until_ready(timeout=4.0))

                def _exercise_panel_tab4() -> dict[str, Any]:
                    p = app.control_panel
                    p.select_tab("hud")
                    assert p._var_floating_mode is not None
                    assert p._var_visibility_mode is not None
                    assert p._var_floating_opacity is not None
                    assert p._var_floating_scale is not None
                    assert p._var_island_position is not None
                    assert p._var_auto_restore_target is not None

                    p._var_floating_mode.set("dynamic_island")
                    p._on_floating_mode_selected()
                    p._var_island_position.set("bottom")
                    p._var_floating_opacity.set(0.85)
                    p._var_floating_scale.set(1.15)
                    p._var_auto_restore_target.set(True)
                    p._on_floating_setting_changed()
                    return {
                        "mode": p._var_floating_mode.get(),
                        "vis": p._var_visibility_mode.get(),
                    }

                ui_res = app.control_panel.run_on_ui(_exercise_panel_tab4)
                self.assertEqual(ui_res["mode"], "dynamic_island")
                self.assertEqual(ui_res["vis"], "always")
                self.assertEqual(app.floating_mic.floating_mode, "dynamic_island")
                disk_live = load_config(cfg_path)
                self.assertEqual(disk_live["hud"]["floating_mode"], "dynamic_island")
                self.assertEqual(disk_live["hud"]["island_position"], "bottom")
                self.assertEqual(disk_live["hud"]["floating_opacity"], 0.85)
                self.assertEqual(disk_live["hud"]["floating_scale"], 1.15)
                self.assertTrue(disk_live["paste"]["auto_restore_target"])

                app.control_panel.close(wait=True, timeout=4.0)
            finally:
                app._cleanup()
                win_edit.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
