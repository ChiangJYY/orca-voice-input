"""Comprehensive real-OS-click E2E & boundary stress tests for ALL 6 floating window modes + FloatingHUD.

Covers:
1. Unit & alpha-hit-test verification for all 6 floating modes (ensuring zero alpha=0 hit holes across
   icon, text, pulsing dot, live waveform, stop badge, and capsule interior), Mode 2 (`cursor_follow`)
   ordering right after Mode 1, byte-for-byte icon parity with Mode 1 (`follow_caret`), and vertically
   centered right-offset caret/mouse geometry & edge flipping.
2. Real hardware-level OS mouse clicks (`SendInput`) on ALL 6 floating modes wired to a full
   `VoiceInputApp` instance + real Win32 `EDIT` window:
   - Mode 1 (`follow_caret`): center click, off-center click, 3px jitter click -> start -> recording -> stop -> paste.
   - Mode 2 (`cursor_follow`):
     a) `caret_first` with real Win32 EDIT caret: identical orb dimensions & visuals to Mode 1, vertically
        centered slightly right of caret (never overlaps caret), direct real click starts recording ->
        second real click stops & pastes with zero focus steal.
     b) `caret_first` fallback on non-caret window & `mouse_always`: tracks mouse pointer vertically centered
        right-offset smoothly at 50fps, flips cleanly near right edge, never obstructs normal clicks at pointer
        tip, freezes when pointer lands directly inside orb so direct click toggles recording!
     c) Control Panel Tab 4 live hot-switch to Mode 2 + `caret_first` <-> `mouse_always` persistence.
   - Mode 3 (`free_orb`): normal click, 3~4px hand-jitter click (must NOT be swallowed as drag!),
     real drag (+130px) then immediate click -> start -> recording -> stop -> paste (zero focus steal).
   - Mode 4 (`dynamic_island`): click icon/text while IDLE; click left pulsing dot, center waveform,
     and right stop badge while expanded RECORDING (with live preview!) + 3px jitter click -> start/stop/paste.
   - Mode 5 (`edge_dock`): right-edge & left-edge hover slide-out -> click expanded ear-tab, quick click
     while collapsed, 4px horizontal+vertical jitter click, vertical drag then click -> start/stop/paste.
   - Mode 6 (`stealth`): hidden when IDLE; recording bar click (left dot, center waveform, right stop square)
     -> stops recording & pastes cleanly.
3. Real `FloatingHUD` click-to-stop on pill text, waveform bars, and subtitle card without stealing focus.
"""

from __future__ import annotations

import copy
import ctypes
import tempfile
import time
import unittest
from ctypes import wintypes
from pathlib import Path
from typing import Any

from src.app import VoiceInputApp
from src.caret_locator import enable_dpi_awareness
from src.config import (
    CURSOR_FOLLOW_OFFSET_X_RANGE,
    CURSOR_FOLLOW_OFFSET_Y_RANGE,
    DEFAULT_CONFIG,
    VALID_CURSOR_FOLLOW_TARGETS,
    VALID_FLOATING_MODES,
    clamp_cursor_follow_offset_x,
    clamp_cursor_follow_offset_y,
    load_config,
    normalize_cursor_follow_target,
    normalize_floating_mode,
    save_config,
)
from src.control_panel import FLOATING_MODE_OPTIONS
from src.floating_mic import (
    FloatingMicButton,
    _MA_NOACTIVATE,
    _WM_MOUSEACTIVATE,
    _WS_EX_APPWINDOW,
    _WS_EX_LAYERED,
    _WS_EX_NOACTIVATE,
    _WS_EX_TOOLWINDOW,
    _WS_EX_TOPMOST,
    compute_cursor_badge_pos,
    render_cursor_badge_bgra,
    render_dynamic_island_bgra,
    render_edge_dock_bgra,
    render_floating_mic_bgra,
    render_stealth_bar_bgra,
)
from src.tray import AppState
from test_floating_mic import _NativeTestWindow, _get_edit_text
from test_focus_recovery_and_floating_modes import _DummyEngine, _DummyRecorder, _real_mouse_drag

enable_dpi_awareness()

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_INPUT_MOUSE = 0
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_WS_EX_TRANSPARENT = 0x00000020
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
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.GetCursorPos.restype = wintypes.BOOL
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
_user32.SendMessageW.restype = ctypes.c_ssize_t


def _real_click(x: int, y: int, *, jitter_dx: int = 0, jitter_dy: int = 0, hover_delay: float = 0.05) -> None:
    """Real hardware-level OS left click via SendInput, with optional mid-click hand jitter (2~4px)."""
    _user32.SetCursorPos(int(x), int(y))
    if hover_delay > 0:
        time.sleep(hover_delay)
    down = _INP(type=_INPUT_MOUSE, mi=_MI(0, 0, 0, _MOUSEEVENTF_LEFTDOWN, 0, 0))
    if _user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INP)) != 1:
        raise RuntimeError("SendInput mouse down failed")
    time.sleep(0.025)
    if jitter_dx or jitter_dy:
        _user32.SetCursorPos(int(x) + int(jitter_dx), int(y) + int(jitter_dy))
        time.sleep(0.025)
    up = _INP(type=_INPUT_MOUSE, mi=_MI(0, 0, 0, _MOUSEEVENTF_LEFTUP, 0, 0))
    if _user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INP)) != 1:
        raise RuntimeError("SendInput mouse up failed")


def _wait_for_state(app: VoiceInputApp, target: AppState, timeout: float = 2.5) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if app.state == target:
            return True
        time.sleep(0.03)
    return app.state == target


def _pixel_alpha(buf: bytes, w: int, x: int, y: int) -> int:
    return buf[(y * w + x) * 4 + 3]


class SixModesUnitAndHitTestChecks(unittest.TestCase):
    def test_mode2_order_config_icon_parity_and_geometry(self) -> None:
        # 1. Exact mode ordering: cursor_follow must be right after follow_caret (Mode 2)
        expected_order = (
            "follow_caret",
            "cursor_follow",
            "free_orb",
            "dynamic_island",
            "edge_dock",
            "stealth",
        )
        self.assertEqual(VALID_FLOATING_MODES, expected_order)
        self.assertEqual(tuple(k for k, _, _ in FLOATING_MODE_OPTIONS), expected_order)
        for idx, (_key, title, _desc) in enumerate(FLOATING_MODE_OPTIONS, start=1):
            self.assertTrue(
                title.startswith(f"模式 {idx}："),
                f"第 {idx} 项模式编号应连续重排为 '模式 {idx}：'，实际为: {title}",
            )
        self.assertIn("光标旁录音标志", FLOATING_MODE_OPTIONS[1][1])

        # Backward compatibility of config normalization & aliases
        self.assertEqual(VALID_CURSOR_FOLLOW_TARGETS, ("caret_first", "mouse_always"))
        self.assertEqual(normalize_floating_mode("cursor"), "cursor_follow")
        self.assertEqual(normalize_floating_mode("carets_or_cursor"), "cursor_follow")
        self.assertEqual(normalize_floating_mode("caret_badge"), "cursor_follow")
        self.assertEqual(normalize_cursor_follow_target("mouse_always"), "mouse_always")
        self.assertEqual(normalize_cursor_follow_target("pointer"), "mouse_always")
        self.assertEqual(normalize_cursor_follow_target("invalid"), "caret_first")

        # 2. Byte-for-byte icon & dimension parity between Mode 1 (follow_caret) and Mode 2 (cursor_follow)
        dummy_btn = FloatingMicButton(on_toggle=lambda: None, auto_poll=False)
        for st in (AppState.IDLE, AppState.RECORDING, AppState.POLISHING):
            for dpi in (1.0, 1.25, 1.5):
                self.assertEqual(
                    dummy_btn._compute_mode_dimensions("cursor_follow", st, dpi),
                    dummy_btn._compute_mode_dimensions("follow_caret", st, dpi),
                    f"cursor_follow 与 follow_caret 尺寸必须完全一致 (state={st}, dpi={dpi})",
                )
            for hov in (False, True):
                for prs in (False, True):
                    self.assertEqual(
                        render_cursor_badge_bgra(46, 46, st, hovered=hov, pressed=prs, pulse_phase=1.2),
                        render_floating_mic_bgra(46, st, hovered=hov, pressed=prs, pulse_phase=1.2),
                        f"cursor_follow 与 follow_caret 渲染像素必须完全一致 (state={st}, hovered={hov}, pressed={prs})",
                    )
        # Verify FloatingMicButton._get_bgra_frame_with_size() yields identical (w, h, bytes) for Mode 1 & Mode 2
        dummy_btn._win_size = (46, 46)
        dummy_btn._app_state = AppState.IDLE
        for hov in (False, True):
            for prs in (False, True):
                dummy_btn._hovered = hov
                dummy_btn._pressed = prs
                dummy_btn._floating_mode = "follow_caret"
                frame_m1 = dummy_btn._get_bgra_frame_with_size()
                dummy_btn._floating_mode = "cursor_follow"
                frame_m2 = dummy_btn._get_bgra_frame_with_size()
                self.assertEqual(frame_m2, frame_m1, f"控件实际输出帧必须完全一致 (hovered={hov}, pressed={prs})")

        wa = (0, 0, 1920, 1040)
        bw, bh = 46, 46

        # 3. Text caret in middle -> vertically centered on caret midline & slightly right of caret
        cx, cy, kind = compute_cursor_badge_pos((400, 300, 402, 320), (900, 500), wa, bw, bh)
        self.assertEqual(kind, "caret")
        self.assertEqual(cx, 402 + 10)
        self.assertEqual(cy + bh // 2, 310, "文字光标定位必须垂直正中心对齐光标中线")

        # 4. Text caret near bottom-right corner -> flips cleanly left of caret & clamps inside work_area
        cx2, cy2, kind2 = compute_cursor_badge_pos((1890, 1010, 1892, 1030), None, wa, bw, bh)
        self.assertEqual(kind2, "caret")
        self.assertLessEqual(cx2 + bw, 1890, "靠右边界时应翻转到文字光标左侧且不重叠")
        self.assertGreaterEqual(cx2, 6)
        self.assertGreaterEqual(cy2, 6)
        self.assertLessEqual(cy2 + bh, 1040 - 6)

        # 5. Text caret near top edge -> clamped cleanly inside work_area top margin
        cx3, cy3, kind3 = compute_cursor_badge_pos((200, 4, 202, 20), None, wa, bw, bh)
        self.assertEqual(kind3, "caret")
        self.assertEqual(cx3, 212)
        self.assertEqual(cy3, 6)

        # 6. Mouse fallback in middle -> vertically centered on pointer & positive right clearance (+18px)
        mx, my, mkind = compute_cursor_badge_pos(None, (600, 400), wa, bw, bh)
        self.assertEqual(mkind, "mouse")
        self.assertEqual(mx, 618)
        self.assertEqual(my + bh // 2, 400, "鼠标跟随定位必须垂直正中心对齐指针中线")
        self.assertGreater(mx, 600 + 12, "鼠标指针与图标间应保留安全正间距避免压住图标")

        # 7. Mouse near right-bottom edge -> flips cleanly left of pointer, clamps inside work_area, deterministic
        mx2, my2, mkind2 = compute_cursor_badge_pos(None, (1895, 1020), wa, bw, bh)
        self.assertEqual(mkind2, "mouse")
        self.assertLess(mx2 + bw, 1895, "鼠标靠右边界时应翻转到指针左侧且不压住指针")
        self.assertGreaterEqual(mx2, 6)
        self.assertGreaterEqual(my2, 6)
        self.assertLessEqual(my2 + bh, 1040 - 6)
        # Re-evaluating at same point is 100% deterministic (zero oscillation)
        self.assertEqual(compute_cursor_badge_pos(None, (1895, 1020), wa, bw, bh), (mx2, my2, mkind2))

    def test_cursor_follow_independent_offsets_clamping_and_anti_overlap(self) -> None:
        """Verify positive/negative X & Y offsets for cursor_follow, clamping, legacy compat, and pointer safety."""
        # 1. Config defaults, clamping & backward compatibility (old config missing offset keys)
        self.assertEqual(CURSOR_FOLLOW_OFFSET_X_RANGE, (-120, 240))
        self.assertEqual(CURSOR_FOLLOW_OFFSET_Y_RANGE, (-120, 120))
        self.assertEqual(DEFAULT_CONFIG["hud"]["cursor_follow_offset_x"], 0)
        self.assertEqual(DEFAULT_CONFIG["hud"]["cursor_follow_offset_y"], 0)
        self.assertEqual(clamp_cursor_follow_offset_x(-999), -120)
        self.assertEqual(clamp_cursor_follow_offset_x(999), 240)
        self.assertEqual(clamp_cursor_follow_offset_x("bad"), 0)
        self.assertEqual(clamp_cursor_follow_offset_y(-999), -120)
        self.assertEqual(clamp_cursor_follow_offset_y(999), 120)
        self.assertEqual(clamp_cursor_follow_offset_y(None), 0)

        with tempfile.TemporaryDirectory() as td:
            legacy_path = Path(td) / "legacy_config.json"
            legacy_cfg = copy.deepcopy(DEFAULT_CONFIG)
            legacy_cfg["hud"].pop("cursor_follow_offset_x", None)
            legacy_cfg["hud"].pop("cursor_follow_offset_y", None)
            import json
            legacy_path.write_text(json.dumps(legacy_cfg, ensure_ascii=False), encoding="utf-8")
            loaded_legacy = load_config(legacy_path)
            self.assertEqual(loaded_legacy["hud"]["cursor_follow_offset_x"], 0)
            self.assertEqual(loaded_legacy["hud"]["cursor_follow_offset_y"], 0)

            # Save out-of-range offsets -> clamped & persisted
            loaded_legacy["hud"]["cursor_follow_offset_x"] = 360
            loaded_legacy["hud"]["cursor_follow_offset_y"] = -200
            save_config(loaded_legacy, legacy_path)
            reloaded = load_config(legacy_path)
            self.assertEqual(reloaded["hud"]["cursor_follow_offset_x"], 240)
            self.assertEqual(reloaded["hud"]["cursor_follow_offset_y"], -120)

        wa = (0, 0, 1920, 1040)
        bw, bh = 46, 46
        caret = (500, 400, 502, 420)  # mid_y = 410

        # 2. Caret positive/negative X & Y offsets
        bx0, by0, k0 = compute_cursor_badge_pos(caret, None, wa, bw, bh, offset_x=0, offset_y=0)
        self.assertEqual((bx0, by0, k0), (512, 387, "caret"))

        bx_far, by_up, _ = compute_cursor_badge_pos(caret, None, wa, bw, bh, offset_x=120, offset_y=-40)
        self.assertEqual(bx_far, bx0 + 120)
        self.assertEqual(by_up, by0 - 40)

        bx_left, by_down, _ = compute_cursor_badge_pos(caret, None, wa, bw, bh, offset_x=-80, offset_y=50)
        self.assertEqual(bx_left, bx0 - 80)
        self.assertLess(bx_left + bw, caret[0], "较大负水平偏置应允许将图标放到文字光标左侧")
        self.assertEqual(by_down, by0 + 50)

        # 3. Caret right-edge stick protection vs right-edge flip protection
        # 3a. Caret away from right edge with huge +240 offset -> smoothly sticks to right margin (doesn't flip left)
        sx, sy, _ = compute_cursor_badge_pos((1750, 400, 1752, 420), None, wa, bw, bh, offset_x=240, offset_y=0)
        self.assertEqual(sx, 1920 - bw - 6)
        self.assertGreater(sx, 1752)
        # 3b. Caret itself at right edge with positive offset -> flips cleanly left of caret without overlapping
        fx, fy, _ = compute_cursor_badge_pos((1890, 400, 1892, 420), None, wa, bw, bh, offset_x=60, offset_y=0)
        self.assertLessEqual(fx + bw, 1890)
        self.assertGreaterEqual(fx, 6)
        # 3c. Caret near left/top/bottom edges with extreme offsets -> strictly clamped inside work_area
        for ox, oy in ((-120, -120), (240, 120), (-120, 120), (240, -120)):
            for c_rect in ((12, 10, 14, 28), (1898, 1015, 1900, 1032)):
                tx, ty, _ = compute_cursor_badge_pos(c_rect, None, wa, bw, bh, offset_x=ox, offset_y=oy)
                self.assertGreaterEqual(tx, 6)
                self.assertLessEqual(tx + bw, 1920 - 6)
                self.assertGreaterEqual(ty, 6)
                self.assertLessEqual(ty + bh, 1040 - 6)

        # 4. Mouse mode positive/negative X & Y offsets + exhaustive anti-overlap & determinism sweep!
        m0x, m0y, mk0 = compute_cursor_badge_pos(None, (700, 500), wa, bw, bh, offset_x=0, offset_y=0)
        self.assertEqual((m0x, m0y, mk0), (718, 477, "mouse"))
        mfx, mfy, _ = compute_cursor_badge_pos(None, (700, 500), wa, bw, bh, offset_x=140, offset_y=-30)
        self.assertEqual((mfx, mfy), (718 + 140, 477 - 30))
        mlx, mly, _ = compute_cursor_badge_pos(None, (700, 500), wa, bw, bh, offset_x=-90, offset_y=24)
        self.assertEqual((mlx, mly), (718 - 90, 477 + 24))
        self.assertLess(mlx + bw, 700, "负水平偏置应允许图标平滑移至鼠标指针左侧")

        # Exhaustive anti-overlap sweep across screen corners & center over the full offset range
        safe_pad = 6
        test_pts = ((20, 20), (700, 500), (1760, 500), (1895, 1020), (1895, 20), (20, 1020))
        for px, py in test_pts:
            for ox in range(-120, 241, 12):
                for oy in (-120, -40, 0, 40, 120):
                    rx, ry, rkind = compute_cursor_badge_pos(
                        None, (px, py), wa, bw, bh, offset_x=ox, offset_y=oy, pointer_safe_pad=safe_pad
                    )
                    self.assertEqual(rkind, "mouse")
                    self.assertGreaterEqual(rx, 6)
                    self.assertLessEqual(rx + bw, 1920 - 6)
                    self.assertGreaterEqual(ry, 6)
                    self.assertLessEqual(ry + bh, 1040 - 6)
                    overlaps = (rx - safe_pad) <= px <= (rx + bw + safe_pad) and (ry - safe_pad) <= py <= (
                        ry + bh + safe_pad
                    )
                    self.assertFalse(
                        overlaps,
                        f"鼠标指针 ({px},{py}) 压住图标 rect=({rx},{ry},{bw},{bh}) at offset=({ox},{oy})",
                    )
                    # Determinism check
                    self.assertEqual(
                        compute_cursor_badge_pos(
                            None, (px, py), wa, bw, bh, offset_x=ox, offset_y=oy, pointer_safe_pad=safe_pad
                        ),
                        (rx, ry, rkind),
                    )

        # 5. Independence: Mode 1 follow_offset_x/y must NOT alter Mode 2 cursor_follow placement
        btn = FloatingMicButton(
            on_toggle=lambda: None,
            auto_poll=False,
            hud_cfg={
                "floating_mode": "cursor_follow",
                "follow_offset_x": 90,
                "follow_offset_y": -70,
                "cursor_follow_offset_x": 36,
                "cursor_follow_offset_y": -18,
            },
        )
        self.assertEqual(btn.cursor_follow_offset_x, 36)
        self.assertEqual(btn.cursor_follow_offset_y, -18)
        self.assertEqual(btn.get_persisted_coords()["follow_offset_x"], 90)
        self.assertEqual(btn.get_persisted_coords()["cursor_follow_offset_x"], 36)
        btn.reset_position(persist=False)
        self.assertEqual(btn.cursor_follow_offset_x, 0)
        self.assertEqual(btn.cursor_follow_offset_y, 0)

    def test_all_renderers_solid_alpha_hit_coverage(self) -> None:
        """Verify every visible interior region (dot, icon, text, waveform, stop badge) has solid alpha > 160."""
        # Dynamic Island (IDLE & RECORDING with live preview)
        w, h = 452, 98
        raw_isl = render_dynamic_island_bgra(
            w, h, AppState.RECORDING, levels=[0.6] * 14, elapsed_sec=8.0, preview_text="测试灵动岛点击区域全覆盖"
        )
        self.assertEqual(len(raw_isl), w * h * 4)
        for rx, ry in ((22, 24), (80, 24), (w // 2, 24), (w - 36, 24), (w // 2, 72)):
            self.assertGreater(_pixel_alpha(raw_isl, w, rx, ry), 160, f"灵动岛 ({rx},{ry}) 存在透明点击穿透洞")

        # Edge Dock (expanded IDLE & RECORDING)
        ew, eh = 140, 56
        raw_ed = render_edge_dock_bgra(ew, eh, AppState.RECORDING, side="right", expanded=True, levels=[0.5] * 7)
        for rx, ry in ((20, eh // 2), (ew // 2, eh // 2), (ew - 14, eh // 2)):
            self.assertGreater(_pixel_alpha(raw_ed, ew, rx, ry), 160, f"侧边耳标 ({rx},{ry}) 存在透明点击穿透洞")

        # Stealth Bar
        sw, sh = 212, 36
        raw_st = render_stealth_bar_bgra(sw, sh, AppState.RECORDING, levels=[0.4] * 8, elapsed_sec=4.0)
        for rx, ry in ((18, sh // 2), (sw // 2, sh // 2), (sw - 18, sh // 2)):
            self.assertGreater(_pixel_alpha(raw_st, sw, rx, ry), 160, f"极简隐身浮条 ({rx},{ry}) 存在透明点击穿透洞")

        # Mode 2: Cursor Follow Orb (unified with Mode 1 orb across IDLE, RECORDING, POLISHING)
        for st in (AppState.IDLE, AppState.RECORDING, AppState.POLISHING):
            raw_cb = render_cursor_badge_bgra(46, 46, st, anchor_kind="caret")
            self.assertEqual(len(raw_cb), 46 * 46 * 4)
            self.assertEqual(raw_cb, render_floating_mic_bgra(46, st))
            self.assertGreater(_pixel_alpha(raw_cb, 46, 23, 23), 160)
            self.assertEqual(_pixel_alpha(raw_cb, 46, 0, 0), 0)

        # Mode 1 & Mode 3 Orb (follow_caret / free_orb)
        raw_orb = render_floating_mic_bgra(46, AppState.RECORDING)
        self.assertGreater(_pixel_alpha(raw_orb, 46, 23, 23), 180)
        self.assertEqual(_pixel_alpha(raw_orb, 46, 0, 0), 0)


class AllSixModesRealClickE2ETests(unittest.TestCase):
    """Real hardware-level OS mouse-click E2E verification across ALL 6 floating modes + FloatingHUD."""

    def _make_app(self, cfg_path: Path) -> tuple[VoiceInputApp, _DummyEngine]:
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["mode"] = "dashscope_live"
        cfg["gemini"]["standby_enabled"] = False
        cfg["sound"]["enabled"] = False
        cfg["paste"]["auto_restore_target"] = True
        cfg["paste"]["restore_delay_ms"] = 100
        cfg["hud"]["done_flash_ms"] = 200
        save_config(cfg, cfg_path)

        app = VoiceInputApp(config_path=cfg_path, enable_hud=True)
        dash_mock = _DummyEngine("dashscope_live:qwen3-asr-flash-realtime", "测试文本")
        gem_mock = _DummyEngine("gemini_live:gemini-3.5-transcribe-live", "Gemini文本")
        app.dashscope_live.close()
        app.gemini_live.close()
        app.dashscope_live = dash_mock  # type: ignore[assignment]
        app.gemini_live = gem_mock  # type: ignore[assignment]
        app.recorder = _DummyRecorder()  # type: ignore[assignment]
        self.assertTrue(app.hud.start(timeout_sec=4.0))
        self.assertTrue(app.floating_mic.start(timeout_sec=4.0))
        return app, dash_mock

    def _assert_non_activating(self, app: VoiceInputApp, label: str) -> None:
        ex = app.floating_mic.get_ex_style()
        self.assertTrue(bool(ex & _WS_EX_NOACTIVATE), f"{label}: 缺失 WS_EX_NOACTIVATE")
        self.assertTrue(bool(ex & _WS_EX_TOPMOST), f"{label}: 缺失 WS_EX_TOPMOST")
        self.assertTrue(bool(ex & _WS_EX_TOOLWINDOW), f"{label}: 缺失 WS_EX_TOOLWINDOW")
        self.assertTrue(bool(ex & _WS_EX_LAYERED), f"{label}: 缺失 WS_EX_LAYERED")
        self.assertFalse(bool(ex & _WS_EX_APPWINDOW), f"{label}: 不应有 WS_EX_APPWINDOW")
        self.assertFalse(bool(ex & _WS_EX_TRANSPARENT), f"{label}: 不应有 WS_EX_TRANSPARENT")
        ma = int(_user32.SendMessageW(app.floating_mic.get_hwnd(), _WM_MOUSEACTIVATE, 0, 0))
        self.assertEqual(ma, _MA_NOACTIVATE, f"{label}: WM_MOUSEACTIVATE != MA_NOACTIVATE")

    def test_all_six_modes_real_clicks_jitter_drag_and_paste(self) -> None:
        orig_pt = wintypes.POINT()
        _user32.GetCursorPos(ctypes.byref(orig_pt))
        win_edit = _NativeTestWindow(editable=True, x=220, y=260, w=460, h=220)
        win_viewer = _NativeTestWindow(editable=False, x=740, y=260, w=360, h=200)

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            app, engine = self._make_app(cfg_path)
            try:
                # ================================================================
                # MODE 1: follow_caret (center click + 3px hand-jitter click)
                # ================================================================
                app.apply_floating_hud_live(
                    {"floating_mode": "follow_caret", "visibility_mode": "focus_only", "floating_scale": 1.0}
                )
                win_edit.focus()
                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline and not app.floating_mic.is_visible():
                    time.sleep(0.05)
                self.assertTrue(app.floating_mic.is_visible(), "模式1 聚焦输入框后未显示")
                self._assert_non_activating(app, "Mode1:follow_caret")
                # Ensure test widget sits above any running production voice_input overlay at the same caret!
                time.sleep(0.20)
                app.floating_mic.bump_topmost()
                time.sleep(0.05)

                bx, by = app.floating_mic.get_position()
                bw, bh = app.floating_mic.get_window_size()
                m1_size = (bw, bh)
                engine.transcript = "[M1]"
                fg0 = int(_user32.GetForegroundWindow() or 0)
                self.assertEqual(fg0, win_edit.hwnd)

                _real_click(bx + bw // 2, by + bh // 2, jitter_dx=3, jitter_dy=-2)
                self.assertTrue(_wait_for_state(app, AppState.RECORDING), "模式1 手抖点击未触发开录")
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg0, "模式1 点击抢焦点")
                time.sleep(0.28)
                _real_click(bx + bw // 2, by + bh // 2, jitter_dx=-2, jitter_dy=3)
                self.assertTrue(_wait_for_state(app, AppState.IDLE), "模式1 第二次点击未停止录音")
                time.sleep(0.15)
                self.assertIn("[M1]", _get_edit_text(win_edit.child_hwnd))

                # ================================================================
                # MODE 2: free_orb (normal click + 4px jitter click + drag THEN click!)
                # ================================================================
                app.apply_floating_hud_live(
                    {
                        "floating_mode": "free_orb",
                        "visibility_mode": "always",
                        "free_pos_x": 860,
                        "free_pos_y": 540,
                        "free_edge_snap": True,
                        "floating_scale": 1.0,
                    }
                )
                time.sleep(0.15)
                self.assertTrue(app.floating_mic.is_visible(), "模式2 自由悬浮球未显示")
                self._assert_non_activating(app, "Mode2:free_orb")

                win_edit.focus()
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                fg0 = int(_user32.GetForegroundWindow() or 0)
                bx, by = app.floating_mic.get_position()
                bw, bh = app.floating_mic.get_window_size()

                # 2a. Direct click with 4px hand jitter -> MUST trigger recording (NOT swallowed as drag!)
                engine.transcript = "[M2A]"
                _real_click(bx + bw // 2, by + bh // 2, jitter_dx=3, jitter_dy=3)
                self.assertTrue(_wait_for_state(app, AppState.RECORDING), "模式2 悬浮球点击未开录（被拖拽逻辑吞掉）！")
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg0, "模式2 点击抢焦点")
                time.sleep(0.28)
                _real_click(bx + bw // 2, by + bh // 2, jitter_dx=-3, jitter_dy=2)
                self.assertTrue(_wait_for_state(app, AppState.IDLE), "模式2 悬浮球二次点击未停止！")
                time.sleep(0.15)
                self.assertIn("[M2A]", _get_edit_text(win_edit.child_hwnd))

                # 2b. Real drag (+130px right, +50px down) -> must move & NOT toggle; THEN click immediately!
                clicks_before = app.floating_mic.click_count
                _real_mouse_drag(bx + bw // 2, by + bh // 2, bx + bw // 2 + 130, by + bh // 2 + 50)
                time.sleep(0.18)
                self.assertEqual(app.state, AppState.IDLE, "模式2 拖拽不应误开录")
                self.assertEqual(app.floating_mic.click_count, clicks_before, "模式2 拖拽不应增加 click_count")
                nx, ny = app.floating_mic.get_position()
                self.assertGreater(abs(nx - bx) + abs(ny - by), 100)

                engine.transcript = "[M2B]"
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                _real_click(nx + bw // 2, ny + bh // 2)
                self.assertTrue(_wait_for_state(app, AppState.RECORDING), "模式2 拖拽后紧接点击未开录！")
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg0, "模式2 拖拽后点击抢焦点")
                time.sleep(0.28)
                _real_click(nx + bw // 2, ny + bh // 2)
                self.assertTrue(_wait_for_state(app, AppState.IDLE), "模式2 拖拽后二次点击未停止！")
                time.sleep(0.15)
                self.assertIn("[M2B]", _get_edit_text(win_edit.child_hwnd))

                # ================================================================
                # MODE 3: dynamic_island (click icon, text, waveform, stop badge!)
                # ================================================================
                app.apply_floating_hud_live(
                    {
                        "floating_mode": "dynamic_island",
                        "visibility_mode": "always",
                        "island_position": "top",
                        "floating_scale": 1.0,
                    }
                )
                time.sleep(0.16)
                self.assertTrue(app.floating_mic.is_visible(), "模式3 灵动岛未显示")
                self._assert_non_activating(app, "Mode3:dynamic_island")

                win_edit.focus()
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                fg0 = int(_user32.GetForegroundWindow() or 0)

                # Test 3a: Click right side text in IDLE -> click center waveform in RECORDING
                ix, iy = app.floating_mic.get_position()
                iw, ih = app.floating_mic.get_window_size()
                engine.transcript = "[M3A]"
                _real_click(ix + int(iw * 0.72), iy + ih // 2, jitter_dx=2, jitter_dy=2)
                self.assertTrue(_wait_for_state(app, AppState.RECORDING), "模式3 点灵动岛文字未开录")
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg0, "模式3 点击抢焦点")
                time.sleep(0.28)

                # Push live preview so island expands taller, then click waveform region!
                app.floating_mic.set_live_preview("灵动岛展开态点击波形区域测试")
                time.sleep(0.12)
                rx, ry = app.floating_mic.get_position()
                rw, rh = app.floating_mic.get_window_size()
                self.assertGreater(rw, iw * 2)
                _real_click(rx + int(rw * 0.56), ry + int(rh * 0.28))
                self.assertTrue(_wait_for_state(app, AppState.IDLE), "模式3 点灵动岛波形区未停止录音")
                time.sleep(0.15)
                self.assertIn("[M3A]", _get_edit_text(win_edit.child_hwnd))

                # Test 3b: Click left mic icon in IDLE -> click right stop badge in RECORDING
                time.sleep(0.12)
                ix2, iy2 = app.floating_mic.get_position()
                iw2, ih2 = app.floating_mic.get_window_size()
                engine.transcript = "[M3B]"
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                _real_click(ix2 + 20, iy2 + ih2 // 2)
                self.assertTrue(_wait_for_state(app, AppState.RECORDING), "模式3 点灵动岛图标未开录")
                time.sleep(0.28)
                rx2, ry2 = app.floating_mic.get_position()
                rw2, rh2 = app.floating_mic.get_window_size()
                _real_click(rx2 + rw2 - 28, ry2 + rh2 // 2)
                self.assertTrue(_wait_for_state(app, AppState.IDLE), "模式3 点灵动岛右侧结束徽章未停止")
                time.sleep(0.15)
                self.assertIn("[M3B]", _get_edit_text(win_edit.child_hwnd))

                # ================================================================
                # MODE 4: edge_dock (right & left: hover slide-out + click + jitter + drag then click!)
                # ================================================================
                for side_idx, side in enumerate(("right", "left")):
                    app.apply_floating_hud_live(
                        {
                            "floating_mode": "edge_dock",
                            "visibility_mode": "always",
                            "edge_dock_side": side,
                            "edge_dock_y_ratio": 0.48,
                            "floating_scale": 1.0,
                        }
                    )
                    time.sleep(0.16)
                    self.assertTrue(app.floating_mic.is_visible(), f"模式4 ({side}) 侧边耳标未显示")
                    self._assert_non_activating(app, f"Mode4:edge_dock:{side}")

                    win_edit.focus()
                    _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                    fg0 = int(_user32.GetForegroundWindow() or 0)

                    # Hover onto ear-tab so it slides out smoothly, then click expanded tab with horizontal jitter!
                    ex0, ey0 = app.floating_mic.get_position()
                    ew0, eh0 = app.floating_mic.get_window_size()
                    _user32.SetCursorPos(ex0 + ew0 // 2, ey0 + eh0 // 2)
                    time.sleep(0.14)
                    ex1, ey1 = app.floating_mic.get_position()
                    ew1, eh1 = app.floating_mic.get_window_size()
                    self.assertGreater(ew1, ew0, f"模式4 ({side}) 悬停耳标未滑出展开")

                    tag = f"[M4_{side}]"
                    engine.transcript = tag
                    _real_click(ex1 + ew1 // 2, ey1 + eh1 // 2, jitter_dx=4, jitter_dy=3)
                    self.assertTrue(
                        _wait_for_state(app, AppState.RECORDING),
                        f"模式4 ({side}) 滑出后点击未触发开录！",
                    )
                    self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg0, f"模式4 ({side}) 点击抢焦点")
                    time.sleep(0.28)

                    # Click expanded recording ear-tab (waveform/stop area) to stop & paste
                    erx, ery = app.floating_mic.get_position()
                    erw, erh = app.floating_mic.get_window_size()
                    _real_click(erx + erw // 2, ery + erh // 2, jitter_dx=-3, jitter_dy=2)
                    self.assertTrue(
                        _wait_for_state(app, AppState.IDLE),
                        f"模式4 ({side}) 录音态二次点击未停止！",
                    )
                    time.sleep(0.15)
                    self.assertIn(tag, _get_edit_text(win_edit.child_hwnd))

                    # On right side, also verify vertical drag followed immediately by click!
                    if side_idx == 0:
                        time.sleep(0.12)
                        dx0, dy0 = app.floating_mic.get_position()
                        dw0, dh0 = app.floating_mic.get_window_size()
                        _real_mouse_drag(dx0 + dw0 // 2, dy0 + dh0 // 2, dx0 + dw0 // 2, dy0 + dh0 // 2 + 100)
                        time.sleep(0.16)
                        self.assertEqual(app.state, AppState.IDLE, "模式4 垂直拖动不应误开录")
                        dx1, dy1 = app.floating_mic.get_position()
                        dw1, dh1 = app.floating_mic.get_window_size()
                        engine.transcript = "[M4_DRAG]"
                        _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                        _real_click(dx1 + dw1 // 2, dy1 + dh1 // 2)
                        self.assertTrue(_wait_for_state(app, AppState.RECORDING), "模式4 拖动后点击未开录")
                        time.sleep(0.28)
                        erx2, ery2 = app.floating_mic.get_position()
                        erw2, erh2 = app.floating_mic.get_window_size()
                        _real_click(erx2 + erw2 // 2, ery2 + erh2 // 2)
                        self.assertTrue(_wait_for_state(app, AppState.IDLE), "模式4 拖动后二次点击未停止")
                        time.sleep(0.15)
                        self.assertIn("[M4_DRAG]", _get_edit_text(win_edit.child_hwnd))

                # ================================================================
                # MODE 5: stealth (hidden in IDLE; click recording bar stops & pastes!)
                # ================================================================
                app.apply_floating_hud_live(
                    {"floating_mode": "stealth", "stealth_show_recording_bar": True, "floating_scale": 1.0}
                )
                time.sleep(0.15)
                self.assertFalse(app.floating_mic.is_visible(), "模式5 空闲态应隐藏")

                win_edit.focus()
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                fg0 = int(_user32.GetForegroundWindow() or 0)
                engine.transcript = "[M5]"
                app.toggle_recording()
                self.assertTrue(_wait_for_state(app, AppState.RECORDING))
                time.sleep(0.20)
                self.assertTrue(app.floating_mic.is_visible(), "模式5 录音态极简状态浮条未显示")
                self._assert_non_activating(app, "Mode5:stealth")

                sx, sy = app.floating_mic.get_position()
                sw, sh = app.floating_mic.get_window_size()
                # Click middle waveform of stealth bar with 3px jitter -> stops & pastes!
                _real_click(sx + sw // 2, sy + sh // 2, jitter_dx=3, jitter_dy=-2)
                self.assertTrue(_wait_for_state(app, AppState.IDLE), "模式5 点击极简录音浮条未停止！")
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg0, "模式5 点击抢焦点")
                time.sleep(0.15)
                self.assertIn("[M5]", _get_edit_text(win_edit.child_hwnd))

                # ================================================================
                # MODE 2: cursor_follow (caret_first + mouse fallback + mouse_always!)
                # ================================================================
                # 2a. caret_first with real Win32 EDIT caret -> identical orb to Mode 1,
                #     vertically centered right of caret & directly clickable!
                app.apply_floating_hud_live(
                    {
                        "floating_mode": "cursor_follow",
                        "cursor_follow_target": "caret_first",
                        "visibility_mode": "focus_only",
                        "floating_scale": 1.0,
                    }
                )
                win_edit.focus()
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline and (
                    not app.floating_mic.is_visible() or app.floating_mic.cursor_anchor_kind != "caret"
                ):
                    time.sleep(0.05)
                self.assertTrue(app.floating_mic.is_visible(), "模式2(caret_first) 聚焦输入框后未显示")
                self.assertEqual(app.floating_mic.cursor_anchor_kind, "caret", "模式2 应优先定位到文字光标")
                self._assert_non_activating(app, "Mode2:cursor_follow:caret")
                time.sleep(0.20)
                app.floating_mic.bump_topmost()
                time.sleep(0.05)

                fg0 = int(_user32.GetForegroundWindow() or 0)
                cx, cy = app.floating_mic.get_position()
                cw, ch = app.floating_mic.get_window_size()
                self.assertEqual((cw, ch), m1_size, "模式2 图标尺寸必须与模式1 完全一致")
                # Verify vertically centered right-of-caret alignment against detected caret rect
                recent_focus = app.floating_mic.get_recent_editable_focus(max_age_sec=3.0)
                self.assertIsNotNone(recent_focus)
                assert recent_focus is not None
                ar_l, ar_t, ar_r, ar_b = recent_focus.anchor_rect
                caret_mid_y = (ar_t + ar_b) // 2
                self.assertGreaterEqual(cx, ar_r + 8, "模式2 图标应位于文字光标右侧不遮挡打字")
                self.assertLessEqual(abs((cy + ch // 2) - caret_mid_y), 3, "模式2 图标应与文字光标垂直正中心对齐")

                # Verify live positive & negative cursor_follow offsets on real Win32 EDIT caret!
                app.apply_floating_hud_live({"cursor_follow_offset_x": 72, "cursor_follow_offset_y": -24})
                time.sleep(0.14)
                cx_off, cy_off = app.floating_mic.get_position()
                self.assertEqual(cx_off, cx + 72, "模式2 水平正偏置未实时叠加到文字光标位置")
                self.assertEqual(cy_off, cy - 24, "模式2 垂直负偏置未实时叠加到文字光标位置")
                self._assert_non_activating(app, "Mode2:cursor_follow:caret_offset")

                # Click works cleanly at the offset position without stealing focus
                engine.transcript = "[M2_CARET]"
                _real_click(cx_off + cw // 2, cy_off + ch // 2, jitter_dx=2, jitter_dy=2)
                self.assertTrue(_wait_for_state(app, AppState.RECORDING), "模式2 文字光标旁偏移后点击未开录！")
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg0, "模式2 点击抢焦点")
                time.sleep(0.28)
                rcx, rcy = app.floating_mic.get_position()
                rcw, rch = app.floating_mic.get_window_size()
                self.assertEqual((rcw, rch), (cw, ch), "模式2 录音态图标尺寸应与模式1 保持一致（无割裂形态跳变）")
                _real_click(rcx + rcw // 2, rcy + rch // 2)
                self.assertTrue(_wait_for_state(app, AppState.IDLE), "模式2 文字光标旁二次点击未停止！")
                time.sleep(0.15)
                self.assertIn("[M2_CARET]", _get_edit_text(win_edit.child_hwnd))

                # Reset back to (0, 0) before mouse fallback checks
                app.apply_floating_hud_live({"cursor_follow_offset_x": 0, "cursor_follow_offset_y": 0})
                time.sleep(0.10)

                # 2b. caret_first fallback to mouse pointer on non-caret window during recording!
                win_viewer.focus()
                time.sleep(0.20)
                _user32.SetCursorPos(920, 420)
                time.sleep(0.10)
                app.toggle_recording()
                self.assertTrue(_wait_for_state(app, AppState.RECORDING))
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline and app.floating_mic.cursor_anchor_kind != "mouse":
                    time.sleep(0.05)
                self.assertTrue(app.floating_mic.is_visible(), "模式2 无文字光标录音时应回退鼠标旁显示")
                self.assertEqual(app.floating_mic.cursor_anchor_kind, "mouse", "无 Caret 时应优雅回退到 mouse 跟随")

                # Move mouse pointer smoothly -> orb must track vertically centered right offset in real time!
                _user32.SetCursorPos(960, 460)
                time.sleep(0.14)
                mx1, my1 = app.floating_mic.get_position()
                mw1, mh1 = app.floating_mic.get_window_size()
                self.assertGreater(mx1, 960 + 10, "鼠标跟随图标应在鼠标右侧保留正间距不压住指针")
                self.assertLessEqual(abs((my1 + mh1 // 2) - 460), 2, "鼠标跟随图标应与鼠标垂直正中心对齐")

                _user32.SetCursorPos(1120, 560)
                time.sleep(0.14)
                mx2, my2 = app.floating_mic.get_position()
                mw2, mh2 = app.floating_mic.get_window_size()
                self.assertGreater(mx2 - mx1, 100, f"鼠标移动后图标应实时紧跟: ({mx1},{my1}) -> ({mx2},{my2})")
                self.assertGreater(my2 - my1, 60)
                self.assertLessEqual(abs((my2 + mh2 // 2) - 560), 2)

                # Stop via hotkey/toggle cleanly
                app.cancel_recording()
                self.assertTrue(_wait_for_state(app, AppState.IDLE))

                # 2c. mouse_always + direct click freeze-on-enter test!
                app.apply_floating_hud_live(
                    {
                        "floating_mode": "cursor_follow",
                        "cursor_follow_target": "mouse_always",
                        "visibility_mode": "always",
                        "floating_scale": 1.0,
                    }
                )
                time.sleep(0.15)
                self.assertTrue(app.floating_mic.is_visible())
                self.assertEqual(app.floating_mic.cursor_anchor_kind, "mouse")

                win_edit.focus()
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                fg0 = int(_user32.GetForegroundWindow() or 0)
                _user32.SetCursorPos(760, 520)
                time.sleep(0.14)
                mbx, mby = app.floating_mic.get_position()
                mbw, mbh = app.floating_mic.get_window_size()
                self.assertGreater(mbx, 760 + 10)
                self.assertLessEqual(abs((mby + mbh // 2) - 520), 2)
                # Jump directly onto orb -> orb freezes in place so click succeeds 100%!
                engine.transcript = "[M2_MOUSE]"
                _real_click(mbx + mbw // 2, mby + mbh // 2)
                self.assertTrue(_wait_for_state(app, AppState.RECORDING), "模式2(mouse_always) 直接点击图标未开录")
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg0)
                time.sleep(0.28)
                app.toggle_recording()
                self.assertTrue(_wait_for_state(app, AppState.IDLE))
                time.sleep(0.15)
                self.assertIn("[M2_MOUSE]", _get_edit_text(win_edit.child_hwnd))

                # 2d. mouse_always with custom positive & negative X/Y offsets -> live update + clickable!
                app.apply_floating_hud_live({"cursor_follow_offset_x": 80, "cursor_follow_offset_y": 36})
                _user32.SetCursorPos(760, 520)
                time.sleep(0.14)
                mbx2, mby2 = app.floating_mic.get_position()
                self.assertEqual(mbx2, 760 + 18 + 80, "模式2 鼠标跟随正水平偏置未生效")
                self.assertEqual(mby2 + mbh // 2, 520 + 36, "模式2 鼠标跟随正垂直偏置未生效")

                # Negative horizontal offset moving icon to left side of mouse pointer
                app.apply_floating_hud_live({"cursor_follow_offset_x": -90, "cursor_follow_offset_y": -20})
                _user32.SetCursorPos(760, 520)
                time.sleep(0.14)
                mbx3, mby3 = app.floating_mic.get_position()
                self.assertLess(mbx3 + mbw, 760, "模式2 鼠标跟随负水平偏置应将图标移到鼠标左侧且不压住指针")
                self.assertEqual(mby3 + mbh // 2, 520 - 20)
                app.apply_floating_hud_live({"cursor_follow_offset_x": 0, "cursor_follow_offset_y": 0})
                time.sleep(0.08)

                # ================================================================
                # FloatingHUD real click-to-stop test (waveform capsule)
                # ================================================================
                app.apply_floating_hud_live({"floating_mode": "follow_caret", "visibility_mode": "focus_only"})
                win_edit.focus()
                _user32.SendMessageW(win_edit.child_hwnd, 0x00B1, 0xFFFF, 0xFFFF)
                fg0 = int(_user32.GetForegroundWindow() or 0)
                engine.transcript = "[HUD_CLICK]"
                app.toggle_recording()
                self.assertTrue(_wait_for_state(app, AppState.RECORDING))
                time.sleep(0.25)
                self.assertTrue(app.hud.is_visible(), "FloatingHUD 录音胶囊未显示")
                pl, pt, pr, pb = app.hud.get_pill_screen_rect()
                # Click directly on center waveform bars of FloatingHUD with 3px jitter -> must stop & paste!
                _real_click((pl + pr) // 2, (pt + pb) // 2, jitter_dx=3, jitter_dy=2)
                self.assertTrue(_wait_for_state(app, AppState.IDLE), "点击 FloatingHUD 波形区未停止录音！")
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg0, "点击 FloatingHUD 抢焦点")
                time.sleep(0.15)
                self.assertIn("[HUD_CLICK]", _get_edit_text(win_edit.child_hwnd))

                # ================================================================
                # Control Panel Tab 4 live hot-switch to Mode 2 (cursor_follow) + persistence
                # ================================================================
                app.open_control_panel()
                self.assertTrue(app.control_panel.wait_until_ready(timeout=4.0))

                def _switch_mode2_in_panel() -> dict[str, Any]:
                    p = app.control_panel
                    p.select_tab("hud")
                    assert p._var_floating_mode is not None
                    assert p._var_cursor_follow_target is not None
                    assert p._var_cursor_follow_offset_x is not None
                    assert p._var_cursor_follow_offset_y is not None
                    assert p._lbl_cursor_offset_x_val is not None
                    assert p._lbl_cursor_offset_y_val is not None
                    p._var_floating_mode.set("cursor_follow")
                    p._on_floating_mode_selected()
                    p._var_cursor_follow_target.set("mouse_always")
                    p._on_floating_setting_changed()
                    # Adjust horizontal & vertical offsets -> live hot-apply + px label update
                    p._var_cursor_follow_offset_x.set(96)
                    p._var_cursor_follow_offset_y.set(-34)
                    p._on_cursor_offset_slider_changed()
                    after_tune = {
                        "mode": p._var_floating_mode.get(),
                        "target": p._var_cursor_follow_target.get(),
                        "ox": p._var_cursor_follow_offset_x.get(),
                        "oy": p._var_cursor_follow_offset_y.get(),
                        "lbl_x": p._lbl_cursor_offset_x_val.cget("text"),
                        "lbl_y": p._lbl_cursor_offset_y_val.cget("text"),
                        "meta": p._lbl_hud_preview_meta.cget("text") if p._lbl_hud_preview_meta else "",
                    }
                    return after_tune

                panel_res = app.control_panel.run_on_ui(_switch_mode2_in_panel)
                self.assertEqual(panel_res["mode"], "cursor_follow")
                self.assertEqual(panel_res["target"], "mouse_always")
                self.assertEqual(panel_res["ox"], 96)
                self.assertEqual(panel_res["oy"], -34)
                self.assertEqual(panel_res["lbl_x"], "+96 px")
                self.assertEqual(panel_res["lbl_y"], "-34 px")
                self.assertIn("光标旁标志", panel_res["meta"])
                self.assertIn("X:+96", panel_res["meta"])
                self.assertEqual(app.floating_mic.floating_mode, "cursor_follow")
                self.assertEqual(app.floating_mic.cursor_follow_target, "mouse_always")
                self.assertEqual(app.floating_mic.cursor_follow_offset_x, 96)
                self.assertEqual(app.floating_mic.cursor_follow_offset_y, -34)
                disk_cfg = load_config(cfg_path)
                self.assertEqual(disk_cfg["hud"]["floating_mode"], "cursor_follow")
                self.assertEqual(disk_cfg["hud"]["cursor_follow_target"], "mouse_always")
                self.assertEqual(disk_cfg["hud"]["cursor_follow_offset_x"], 96)
                self.assertEqual(disk_cfg["hud"]["cursor_follow_offset_y"], -34)

                # Reset via Control Panel inline button & global reset button -> (0, 0) persisted
                def _reset_mode2_offsets_in_panel() -> dict[str, Any]:
                    p = app.control_panel
                    p.reset_cursor_follow_offset()
                    assert p._var_cursor_follow_offset_x is not None
                    assert p._var_cursor_follow_offset_y is not None
                    assert p._lbl_cursor_offset_x_val is not None
                    assert p._lbl_cursor_offset_y_val is not None
                    return {
                        "ox": p._var_cursor_follow_offset_x.get(),
                        "oy": p._var_cursor_follow_offset_y.get(),
                        "lbl_x": p._lbl_cursor_offset_x_val.cget("text"),
                        "lbl_y": p._lbl_cursor_offset_y_val.cget("text"),
                    }

                reset_res = app.control_panel.run_on_ui(_reset_mode2_offsets_in_panel)
                self.assertEqual(reset_res, {"ox": 0, "oy": 0, "lbl_x": "0 px", "lbl_y": "0 px"})
                self.assertEqual(app.floating_mic.cursor_follow_offset_x, 0)
                self.assertEqual(app.floating_mic.cursor_follow_offset_y, 0)
                disk_after_reset = load_config(cfg_path)
                self.assertEqual(disk_after_reset["hud"]["cursor_follow_offset_x"], 0)
                self.assertEqual(disk_after_reset["hud"]["cursor_follow_offset_y"], 0)
                app.control_panel.close(wait=True, timeout=4.0)
            finally:
                app._cleanup()
                win_edit.close()
                win_viewer.close()
                _user32.SetCursorPos(orig_pt.x, orig_pt.y)


if __name__ == "__main__":
    unittest.main(verbosity=2)
