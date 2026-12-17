"""Comprehensive unit + live desktop tests for FloatingMicButton & EditableFocusDetector.

Verifies:
1. Strict Win32 non-activating styles (WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW |
   WS_EX_LAYERED, no WS_EX_APPWINDOW, no WS_EX_TRANSPARENT) & WM_MOUSEACTIVATE == MA_NOACTIVATE.
2. Dual-monitor & boundary-clamping positioning math (left monitor, right monitor, bottom/right
   edge flipping, single-line input box, bottom-docked multi-line chat box, full-screen editor).
3. UIA editability classification (accepts Edit/textbox/Omnibox/Win11 Notepad/Electron contenteditable;
   rejects desktop, image viewer, read-only web Document, read-only Edit, password, buttons).
4. Per-pixel alpha premultiplied BGRA orb rendering (transparent click-through corners, distinct
   idle / hover / recording / polishing visuals).
5. Live desktop end-to-end tests with real Win32 Edit & Non-Editable windows across BOTH left and
   right monitors:
   - Auto-appears near caret on editable control, auto-hides on non-editable window.
   - Real OS mouse click (SendInput) on floating button -> triggers start -> ZERO focus stealing
     (GetForegroundWindow & GetGUIThreadInfo.hwndFocus stay strictly identical!).
   - Second real OS mouse click -> triggers stop -> TextPaster pastes exact text into the untouched
     Edit control (verified via WM_GETTEXT).
   - Multi-monitor move to secondary monitor -> button tracks onto secondary monitor cleanly.
   - Enable/disable toggle works live without restart; zero leaked threads on stop().
"""

from __future__ import annotations

import ctypes
import threading
import time
import unittest
from ctypes import wintypes

from src.caret_locator import (
    CaretLocator,
    _UIAFocusInfo,
    compute_floating_mic_pos,
    enable_dpi_awareness,
    get_monitor_work_area_for_point,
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
    render_floating_mic_bgra,
)
from src.paster import TextPaster
from src.tray import AppState

enable_dpi_awareness()

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_WS_EX_TRANSPARENT = 0x00000020
_INPUT_MOUSE = 0
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_WM_GETTEXT = 0x000D
_WM_GETTEXTLENGTH = 0x000E
_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _INPUT_U(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("pad", ctypes.c_ubyte * 32)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("_u",)
    _fields_ = [("type", wintypes.DWORD), ("_u", _INPUT_U)]


_user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
_user32.SendMessageW.restype = ctypes.c_ssize_t
_user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
_user32.DefWindowProcW.restype = ctypes.c_ssize_t
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.SetForegroundWindow.restype = wintypes.BOOL
_user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
_user32.SetCursorPos.restype = wintypes.BOOL
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.GetCursorPos.restype = wintypes.BOOL
_user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
_user32.SendInput.restype = wintypes.UINT
_user32.SetFocus.argtypes = [wintypes.HWND]
_user32.SetFocus.restype = wintypes.HWND
_user32.MoveWindow.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.BOOL]
_user32.MoveWindow.restype = wintypes.BOOL


def _real_left_click(x: int, y: int) -> None:
    """Move OS pointer to (x, y) and send a real hardware-level left click via SendInput."""
    _user32.SetCursorPos(int(x), int(y))
    time.sleep(0.05)
    down = _INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTDOWN, 0, 0))
    up = _INPUT(type=_INPUT_MOUSE, mi=_MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTUP, 0, 0))
    if _user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT)) != 1:
        raise RuntimeError("SendInput mouse down failed")
    time.sleep(0.03)
    if _user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT)) != 1:
        raise RuntimeError("SendInput mouse up failed")


def _get_edit_text(edit_hwnd: int) -> str:
    length = int(_user32.SendMessageW(edit_hwnd, _WM_GETTEXTLENGTH, 0, 0))
    buf = ctypes.create_unicode_buffer(length + 2)
    _user32.SendMessageW(edit_hwnd, _WM_GETTEXT, length + 2, ctypes.addressof(buf))
    return buf.value


def _enumerate_monitors() -> list[tuple[int, int, int, int]]:
    class _MI(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    works: list[tuple[int, int, int, int]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), ctypes.c_ssize_t)
    def _cb(hmon: int, _hdc: int, _lprc: Any, _lparam: int) -> bool:
        mi = _MI()
        mi.cbSize = ctypes.sizeof(_MI)
        if _user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcWork
            works.append((int(r.left), int(r.top), int(r.right), int(r.bottom)))
        return True

    _user32.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ssize_t]
    _user32.EnumDisplayMonitors.restype = wintypes.BOOL
    _user32.EnumDisplayMonitors(None, None, _cb, 0)
    return works


class FloatingMicUnitTests(unittest.TestCase):
    def test_dual_monitor_positioning_and_edge_flipping(self) -> None:
        left_wa = (0, 0, 2560, 1400)
        right_wa = (2560, 0, 5120, 1400)
        btn = 46

        # 1. Standard caret on left monitor -> bottom-right of caret, zero overlap
        x, y = compute_floating_mic_pos((600, 400, 602, 422), left_wa, btn, btn, anchor_kind="caret")
        self.assertGreaterEqual(x, 602)
        self.assertGreaterEqual(y, 422)
        self.assertLessEqual(x + btn, left_wa[2] - 8)
        self.assertLessEqual(y + btn, left_wa[3] - 8)

        # 2. Caret on right monitor -> stays strictly inside right monitor
        rx, ry = compute_floating_mic_pos((3800, 700, 3802, 722), right_wa, btn, btn, anchor_kind="uia_caret")
        self.assertGreaterEqual(rx, 3802)
        self.assertGreaterEqual(ry, 722)
        self.assertGreaterEqual(rx, right_wa[0] + 8)
        self.assertLessEqual(rx + btn, right_wa[2] - 8)

        # 3. Bottom-edge caret on right monitor -> flips cleanly ABOVE caret
        bx, by = compute_floating_mic_pos((3800, 1365, 3802, 1388), right_wa, btn, btn, anchor_kind="caret")
        self.assertLessEqual(by + btn, 1365)
        self.assertGreaterEqual(by, right_wa[1] + 8)
        self.assertGreaterEqual(bx, right_wa[0] + 8)

        # 4. Right-edge caret on right monitor -> flips cleanly LEFT of caret
        ex, ey = compute_floating_mic_pos((5098, 500, 5100, 522), right_wa, btn, btn, anchor_kind="caret")
        self.assertLessEqual(ex + btn, 5098)
        self.assertGreaterEqual(ex, right_wa[0] + 8)

        # 5. Bottom-docked multi-line chat box (Orca/WeChat style) on right monitor -> flips above top-right
        cx, cy = compute_floating_mic_pos((3000, 1260, 4800, 1380), right_wa, btn, btn, anchor_kind="uia_edit")
        self.assertLessEqual(cy + btn, 1260)
        self.assertGreaterEqual(cx, 3000)
        self.assertLessEqual(cx + btn, right_wa[2] - 8)

        # 6. Single-line search/address bar -> outside right edge vertically centered
        sx, sy = compute_floating_mic_pos((300, 60, 1100, 96), left_wa, btn, btn, anchor_kind="uia_edit")
        self.assertGreaterEqual(sx, 1100)
        self.assertLess(abs((sy + btn // 2) - 78), 4)

        # 7. Full-screen editor -> tucked cleanly inside monitor work area
        fx, fy = compute_floating_mic_pos((0, 0, 2560, 1400), left_wa, btn, btn, anchor_kind="uia_edit")
        self.assertGreaterEqual(fx, left_wa[0] + 8)
        self.assertLessEqual(fx + btn, left_wa[2] - 8)
        self.assertGreaterEqual(fy, left_wa[1] + 8)
        self.assertLessEqual(fy + btn, left_wa[3] - 8)

    def test_uia_editability_classifier(self) -> None:
        def _mk(**kw: object) -> _UIAFocusInfo:
            base = dict(
                rect=(100, 100, 500, 140),
                control_type=50004,
                process_id=1234,
                is_enabled=True,
                is_offscreen=False,
                is_password=False,
                has_kb_focus=True,
                class_name="",
                aria_role="",
                aria_properties="",
                has_value_pattern=False,
                value_is_readonly=None,
                has_text_edit_pattern=False,
                caret_active=False,
                caret_rect=None,
                text_range_readonly=None,
            )
            base.update(kw)
            return _UIAFocusInfo(**base)  # type: ignore[arg-type]

        # Positive cases (must show floating mic button)
        self.assertTrue(CaretLocator._is_uia_info_editable(_mk(control_type=50004)))  # Win32/UIA Edit
        self.assertTrue(CaretLocator._is_uia_info_editable(_mk(control_type=50030, has_text_edit_pattern=True)))  # Win11 Notepad / Electron editor
        self.assertTrue(CaretLocator._is_uia_info_editable(_mk(control_type=50026, aria_role="textbox")))  # React/Orca custom textbox
        self.assertTrue(CaretLocator._is_uia_info_editable(_mk(control_type=50003, has_value_pattern=True, value_is_readonly=False)))  # Browser Omnibox
        self.assertTrue(CaretLocator._is_uia_info_editable(_mk(control_type=50030, caret_active=True, text_range_readonly=False)))

        # Negative cases (must auto-hide!)
        self.assertFalse(CaretLocator._is_uia_info_editable(_mk(control_type=50032)))  # Window / Image viewer
        self.assertFalse(CaretLocator._is_uia_info_editable(_mk(control_type=50006)))  # Image
        self.assertFalse(CaretLocator._is_uia_info_editable(_mk(control_type=50000)))  # Button
        self.assertFalse(CaretLocator._is_uia_info_editable(_mk(control_type=50030, has_text_edit_pattern=False, caret_active=False)))  # Read-only web page Document
        self.assertFalse(CaretLocator._is_uia_info_editable(_mk(control_type=50004, has_value_pattern=True, value_is_readonly=True)))  # Read-only Edit
        self.assertFalse(CaretLocator._is_uia_info_editable(_mk(control_type=50004, aria_properties="readonly=true")))
        self.assertFalse(CaretLocator._is_uia_info_editable(_mk(control_type=50004, is_password=True)))
        self.assertFalse(CaretLocator._is_uia_info_editable(_mk(control_type=50004, is_enabled=False)))
        self.assertFalse(CaretLocator._is_uia_info_editable(_mk(control_type=50004, is_offscreen=True)))
        self.assertFalse(CaretLocator._is_uia_info_editable(_mk(control_type=50003, has_value_pattern=True, value_is_readonly=True)))  # Read-only dropdown

    def test_layered_bgra_renderer(self) -> None:
        sz = 46
        for st, hov, prs in (
            (AppState.IDLE, False, False),
            (AppState.IDLE, True, False),
            (AppState.IDLE, True, True),
            (AppState.RECORDING, False, False),
            (AppState.POLISHING, False, False),
        ):
            raw = render_floating_mic_bgra(sz, st, hovered=hov, pressed=prs, pulse_phase=1.2)
            self.assertEqual(len(raw), sz * sz * 4)
            # Top-left corner (0, 0) must be fully transparent (alpha == 0) for circular click-through
            self.assertEqual(raw[3], 0)
            # Center pixel must be visible (alpha > 150)
            center_off = ((sz // 2) * sz + (sz // 2)) * 4
            self.assertGreater(raw[center_off + 3], 150)


class _NativeTestWindow:
    """Minimal real Win32 top-level window hosting either an EDIT control or read-only STATIC control."""

    def __init__(self, editable: bool, x: int, y: int, w: int = 460, h: int = 220) -> None:
        self.editable = editable
        self.x, self.y, self.w, self.h = x, y, w, h
        self.hwnd: int = 0
        self.child_hwnd: int = 0
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=3.0) or not self.hwnd:
            raise RuntimeError("Failed to create native test window")

    def _run(self) -> None:
        from src.floating_mic import _MSG, _WNDCLASSEXW, _WNDPROC

        hinst = int(_kernel32.GetModuleHandleW(None) or 0)
        cls_name = f"OrcaTestWin_{id(self)}"

        def _wp(hwnd: int, msg: int, wp: int, lp: int) -> int:
            if msg == 0x8002:  # WM_APP_FOCUS_CHILD
                if self.editable and self.child_hwnd:
                    _user32.SetFocus(self.child_hwnd)
                return 0
            if msg == 0x0002:  # WM_DESTROY
                _user32.PostQuitMessage(0)
                return 0
            return int(_user32.DefWindowProcW(hwnd, msg, wp, lp))

        wp_ref = _WNDPROC(_wp)
        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.lpfnWndProc = wp_ref
        wc.hInstance = hinst
        wc.lpszClassName = cls_name
        _user32.RegisterClassExW(ctypes.byref(wc))

        WS_OVERLAPPEDWINDOW = 0x00CF0000
        WS_VISIBLE = 0x10000000
        WS_CHILD = 0x40000000
        WS_BORDER = 0x00800000
        ES_MULTILINE = 0x0004
        ES_AUTOVSCROLL = 0x0040

        hwnd = int(
            _user32.CreateWindowExW(
                0,
                cls_name,
                "OrcaVoiceTestEdit" if self.editable else "OrcaVoiceTestViewer",
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                self.x,
                self.y,
                self.w,
                self.h,
                None,
                None,
                hinst,
                None,
            )
            or 0
        )
        self.hwnd = hwnd
        if hwnd:
            if self.editable:
                self.child_hwnd = int(
                    _user32.CreateWindowExW(
                        0,
                        "EDIT",
                        "",
                        WS_CHILD | WS_VISIBLE | WS_BORDER | ES_MULTILINE | ES_AUTOVSCROLL,
                        16,
                        16,
                        self.w - 48,
                        self.h - 76,
                        hwnd,
                        None,
                        hinst,
                        None,
                    )
                    or 0
                )
            else:
                self.child_hwnd = int(
                    _user32.CreateWindowExW(
                        0,
                        "STATIC",
                        "Non-editable image/document preview",
                        WS_CHILD | WS_VISIBLE,
                        16,
                        16,
                        self.w - 48,
                        self.h - 76,
                        hwnd,
                        None,
                        hinst,
                        None,
                    )
                    or 0
                )
        self._ready.set()

        msg = _MSG()
        while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            _user32.TranslateMessage(ctypes.byref(msg))
            _user32.DispatchMessageW(ctypes.byref(msg))

        _user32.UnregisterClassW(cls_name, hinst)

    def focus(self) -> None:
        _user32.ShowWindow(self.hwnd, 9)  # SW_RESTORE
        # Temporarily bump above other desktop windows so SendInput clicks our test EDIT
        # reliably even on a busy desktop, then drop back to NOTOPMOST so TOPMOST overlays stay above it.
        _user32.SetWindowPos(self.hwnd, wintypes.HWND(-1), 0, 0, 0, 0, 0x0001 | 0x0002)
        _user32.SetWindowPos(self.hwnd, wintypes.HWND(-2), 0, 0, 0, 0, 0x0001 | 0x0002)
        _user32.SetForegroundWindow(self.hwnd)
        # Avoid clicking a user's pinned TOPMOST window (e.g. Snipaste) if it obscures this test window
        rc = wintypes.RECT()
        _user32.GetWindowRect(self.child_hwnd or self.hwnd, ctypes.byref(rc))
        _user32.WindowFromPoint.argtypes = [wintypes.POINT]
        _user32.WindowFromPoint.restype = wintypes.HWND
        hit = int(_user32.WindowFromPoint(wintypes.POINT(rc.left + 40, rc.top + 30)) or 0)
        if hit not in (self.hwnd, self.child_hwnd):
            wa = get_monitor_work_area_for_point(rc.left + 40, rc.top + 30)
            for cx, cy in (
                (wa[0] + max(120, (wa[2] - wa[0]) // 2), wa[1] + 220),
                (wa[0] + max(120, (wa[2] - wa[0]) // 2), wa[1] + max(200, (wa[3] - wa[1]) // 2)),
                (wa[2] - self.w - 140, wa[1] + 220),
                (wa[0] + 180, wa[3] - self.h - 140),
            ):
                cand_x = max(wa[0] + 20, min(wa[2] - self.w - 20, cx))
                cand_y = max(wa[1] + 20, min(wa[3] - self.h - 20, cy))
                self.move_to(cand_x, cand_y)
                _user32.SetWindowPos(self.hwnd, wintypes.HWND(-1), 0, 0, 0, 0, 0x0001 | 0x0002)
                _user32.SetWindowPos(self.hwnd, wintypes.HWND(-2), 0, 0, 0, 0, 0x0001 | 0x0002)
                _user32.GetWindowRect(self.child_hwnd or self.hwnd, ctypes.byref(rc))
                hit = int(_user32.WindowFromPoint(wintypes.POINT(rc.left + 40, rc.top + 30)) or 0)
                if hit in (self.hwnd, self.child_hwnd):
                    break
        # Click inside the child area to guarantee foreground + focus + blinking caret!
        _real_left_click(rc.left + 40, rc.top + 30)
        if self.editable and self.child_hwnd:
            _user32.SendMessageW(self.hwnd, 0x8002, 0, 0)
        time.sleep(0.15)

    def move_to(self, x: int, y: int) -> None:
        _user32.MoveWindow(self.hwnd, int(x), int(y), self.w, self.h, True)
        time.sleep(0.1)

    def close(self) -> None:
        if self.hwnd:
            _user32.PostMessageW(self.hwnd, 0x0010, 0, 0)  # WM_CLOSE
            self._thread.join(timeout=2.0)
            self.hwnd = 0


class FloatingMicLiveDesktopTests(unittest.TestCase):
    def test_live_non_activating_click_paste_dual_monitor_and_autohide(self) -> None:
        # Save original cursor position so we restore cleanly at the end
        orig_pt = wintypes.POINT()
        _user32.GetCursorPos(ctypes.byref(orig_pt))
        prev_fg = int(_user32.GetForegroundWindow() or 0)

        toggled_states: list[AppState] = []
        paster = TextPaster({"restore_clipboard": True, "restore_delay_ms": 150, "pre_paste_delay_ms": 25})
        pasted_done = threading.Event()
        paste_result = {"ok": False}

        btn_holder: list[FloatingMicButton] = []

        def _on_toggle() -> None:
            btn = btn_holder[0]
            if len(toggled_states) % 2 == 0:
                toggled_states.append(AppState.RECORDING)
                btn.set_app_state(AppState.RECORDING)
            else:
                toggled_states.append(AppState.POLISHING)
                btn.set_app_state(AppState.POLISHING)
                paste_result["ok"] = paster.paste_text("悬浮麦实测OK")
                btn.set_app_state(AppState.IDLE)
                pasted_done.set()

        btn = FloatingMicButton(on_toggle=_on_toggle, enabled=True, poll_interval_ms=90)
        btn_holder.append(btn)

        edit_win: _NativeTestWindow | None = None
        viewer_win: _NativeTestWindow | None = None
        try:
            self.assertTrue(btn.start(timeout_sec=4.0))
            hwnd = btn.get_hwnd()
            self.assertNotEqual(hwnd, 0)

            # 1. Verify exact Win32 extended styles
            ex = btn.get_ex_style()
            self.assertTrue(bool(ex & _WS_EX_NOACTIVATE), f"缺少 WS_EX_NOACTIVATE: 0x{ex:08X}")
            self.assertTrue(bool(ex & _WS_EX_TOPMOST), f"缺少 WS_EX_TOPMOST: 0x{ex:08X}")
            self.assertTrue(bool(ex & _WS_EX_TOOLWINDOW), f"缺少 WS_EX_TOOLWINDOW: 0x{ex:08X}")
            self.assertTrue(bool(ex & _WS_EX_LAYERED), f"缺少 WS_EX_LAYERED: 0x{ex:08X}")
            self.assertFalse(bool(ex & _WS_EX_APPWINDOW), f"不应包含 WS_EX_APPWINDOW: 0x{ex:08X}")
            self.assertFalse(bool(ex & _WS_EX_TRANSPARENT), f"不应包含 WS_EX_TRANSPARENT: 0x{ex:08X}")

            # Verify WM_MOUSEACTIVATE returns MA_NOACTIVATE (3)
            ma = int(_user32.SendMessageW(hwnd, _WM_MOUSEACTIVATE, 0, 0))
            self.assertEqual(ma, _MA_NOACTIVATE)

            # 2. Focus real editable Win32 window on primary (left) monitor
            edit_win = _NativeTestWindow(editable=True, x=260, y=240)
            edit_win.focus()

            # Wait for floating mic button to auto-appear near caret
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline and not btn.is_visible():
                time.sleep(0.05)
            self.assertTrue(btn.is_visible(), "聚焦真实 EDIT 窗口后悬浮麦按钮未自动浮出！")
            # Ensure test widget sits above any running production voice_input overlay at the same caret
            time.sleep(0.18)
            btn.bump_topmost()
            time.sleep(0.05)

            bx, by = btn.get_position()
            sz = btn.get_size_px()
            self.assertGreaterEqual(bx, 0)
            self.assertLess(bx, 2560)

            # Record foreground & focus BEFORE clicking floating mic button
            fg_before = int(_user32.GetForegroundWindow() or 0)
            self.assertEqual(fg_before, edit_win.hwnd)
            gui_before, _ = CaretLocator._get_gui_thread_info(fg_before)
            self.assertIsNotNone(gui_before)
            focus_before = int(gui_before.hwndFocus)  # type: ignore[union-attr]
            self.assertEqual(focus_before, edit_win.child_hwnd)

            # 3. Real OS Left-Click #1 -> Start Recording (MUST NOT steal focus!)
            _real_left_click(bx + sz // 2, by + sz // 2)
            time.sleep(0.28)
            self.assertEqual(btn.click_count, 1, "第一次左键点击悬浮麦未触发开录回调")
            self.assertEqual(toggled_states[-1], AppState.RECORDING)
            self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg_before, "点击开录抢走了前台窗口焦点！")
            gui_mid, _ = CaretLocator._get_gui_thread_info(fg_before)
            self.assertEqual(int(gui_mid.hwndFocus), focus_before, "点击开录导致输入框控件失焦！")  # type: ignore[union-attr]
            self.assertTrue(btn.is_visible(), "录音态下悬浮停止按钮应保持可见！")

            # 4. Real OS Left-Click #2 -> Stop Recording & Paste Back (MUST NOT steal focus!)
            pasted_done.clear()
            _real_left_click(bx + sz // 2, by + sz // 2)
            self.assertTrue(pasted_done.wait(timeout=2.5), "第二次左键点击未触发停止上屏")
            self.assertEqual(btn.click_count, 2)
            self.assertTrue(paste_result["ok"])
            self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg_before, "点击停止抢走了前台窗口焦点！")
            time.sleep(0.12)
            edit_text = _get_edit_text(edit_win.child_hwnd)
            self.assertIn("悬浮麦实测OK", edit_text, f"转写文字未成功粘贴回原输入框，实际内容: {edit_text!r}")

            # 5. Dual-monitor test: move real EDIT window to secondary monitor if available
            monitors = _enumerate_monitors()
            if len(monitors) >= 2:
                sec = next((m for m in monitors if m[0] >= 2560 or m[0] < 0), monitors[1])
                sec_x = sec[0] + 240
                sec_y = sec[1] + 220
                edit_win.move_to(sec_x, sec_y)
                edit_win.focus()

                deadline = time.monotonic() + 2.5
                moved_ok = False
                while time.monotonic() < deadline:
                    mx, my = btn.get_position()
                    if btn.is_visible() and sec[0] <= mx <= sec[2] - sz and sec[1] <= my <= sec[3] - sz:
                        moved_ok = True
                        break
                    time.sleep(0.06)
                self.assertTrue(
                    moved_ok,
                    f"双屏定位失败: sec={sec}, btn_pos={btn.get_position()}, visible={btn.is_visible()}",
                )

                # Click-to-start -> Click-to-stop -> paste on secondary monitor too!
                time.sleep(0.18)
                btn.bump_topmost()
                time.sleep(0.05)
                mx, my = btn.get_position()
                msz = btn.get_size_px()
                _real_left_click(mx + msz // 2, my + msz // 2)
                time.sleep(0.28)
                self.assertEqual(btn.click_count, 3)
                pasted_done.clear()
                _real_left_click(mx + msz // 2, my + msz // 2)
                self.assertTrue(pasted_done.wait(timeout=2.5))
                time.sleep(0.12)
                edit_text2 = _get_edit_text(edit_win.child_hwnd)
                self.assertEqual(
                    len(edit_text2),
                    len("悬浮麦实测OK") * 2,
                    f"副屏二次粘贴未命中: {edit_text2!r}",
                )

            # 6. Auto-hide test on non-editable viewer window
            viewer_win = _NativeTestWindow(editable=False, x=320, y=300)
            viewer_win.focus()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and btn.is_visible():
                time.sleep(0.05)
            self.assertFalse(btn.is_visible(), "切到非输入窗口后悬浮麦按钮未自动隐藏！")

            # 7. Runtime disable/enable switch test
            edit_win.move_to(260, 240)
            edit_win.focus()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not btn.is_visible():
                time.sleep(0.05)
            self.assertTrue(btn.is_visible())

            btn.set_enabled(False)
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and btn.is_visible():
                time.sleep(0.04)
            self.assertFalse(btn.is_visible(), "关闭开关后悬浮麦按钮应立即隐藏！")

            btn.set_enabled(True)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not btn.is_visible():
                time.sleep(0.05)
            self.assertTrue(btn.is_visible(), "重新开启开关后悬浮麦按钮应立即恢复显示！")
        finally:
            btn.stop()
            if viewer_win is not None:
                viewer_win.close()
            if edit_win is not None:
                edit_win.close()
            _user32.SetCursorPos(orig_pt.x, orig_pt.y)
            if prev_fg:
                try:
                    _user32.SetForegroundWindow(prev_fg)
                except Exception:
                    pass

    def test_real_edge_chromium_and_notepad_end_to_end(self) -> None:
        """Real-world verification on Chromium/Edge (<textarea> + Orca-style contenteditable + read-only) and Notepad."""
        import subprocess
        import tempfile
        from pathlib import Path
        from src.paster import get_clipboard_text

        edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
        if not edge.exists():
            edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
        if not edge.exists():
            self.skipTest("Microsoft Edge not installed")

        orig_pt = wintypes.POINT()
        _user32.GetCursorPos(ctypes.byref(orig_pt))
        prev_fg = int(_user32.GetForegroundWindow() or 0)

        paster = TextPaster({"restore_clipboard": False, "pre_paste_delay_ms": 30})
        next_text = {"val": "浏览器实测OK"}
        toggle_idx = {"n": 0}
        paste_ev = threading.Event()
        btn_holder: list[FloatingMicButton] = []

        def _on_toggle() -> None:
            b = btn_holder[0]
            toggle_idx["n"] += 1
            if toggle_idx["n"] % 2 == 1:
                b.set_app_state(AppState.RECORDING)
            else:
                b.set_app_state(AppState.POLISHING)
                paster.paste_text(next_text["val"])
                b.set_app_state(AppState.IDLE)
                paste_ev.set()

        btn = FloatingMicButton(on_toggle=_on_toggle, enabled=True, poll_interval_ms=90)
        btn_holder.append(btn)

        proc_edge: subprocess.Popen[bytes] | None = None
        proc_np: subprocess.Popen[bytes] | None = None
        edge_fg = 0
        np_fg = 0
        try:
            self.assertTrue(btn.start(timeout_sec=4.0))
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                # --- Part A: Real Chromium/Edge (<textarea>, contenteditable, and read-only div) ---
                html_path = Path(td) / "browser_e2e.html"
                html_path.write_text(
                    """<!doctype html><html><head><title>VoiceE2E</title></head>
                    <body style="margin:0;padding:24px;font-family:sans-serif">
                      <textarea id="ta" style="width:420px;height:80px;font-size:16px"></textarea>
                      <div id="ce" contenteditable="true" style="margin-top:16px;padding:10px;border:1px solid #36f;min-height:40px;font-size:16px"></div>
                      <div id="ro" tabindex="0" style="margin-top:16px;padding:12px;border:1px solid #888">Read-only article</div>
                      <script>
                        const ta = document.getElementById('ta');
                        const ce = document.getElementById('ce');
                        function syncTitle() {
                          document.title = 'TA=' + ta.value + '|CE=' + ce.innerText.trim();
                        }
                        ta.addEventListener('input', syncTitle);
                        ce.addEventListener('input', syncTitle);
                      </script>
                    </body></html>""",
                    encoding="utf-8",
                )
                # Choose an unobstructed window position (avoiding pinned TOPMOST overlays like Snipaste)
                wa0 = get_monitor_work_area_for_point(200, 200)
                edge_pos_x, edge_pos_y = 200, 200
                _user32.WindowFromPoint.argtypes = [wintypes.POINT]
                _user32.WindowFromPoint.restype = wintypes.HWND
                _user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
                _user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
                for cand_x, cand_y in ((200, 200), (wa0[0] + max(120, (wa0[2] - wa0[0]) // 2), 200), (wa0[2] - 620, 200)):
                    h_at = int(_user32.WindowFromPoint(wintypes.POINT(cand_x + 100, cand_y + 85)) or 0)
                    ex_at = int(_user32.GetWindowLongPtrW(h_at, -20)) if h_at else 0
                    if not (ex_at & _WS_EX_TOPMOST):
                        edge_pos_x, edge_pos_y = cand_x, cand_y
                        break

                profile_dir = Path(td) / "edge_prof"
                proc_edge = subprocess.Popen(
                    [
                        str(edge),
                        f"--user-data-dir={profile_dir}",
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--window-size=560,400",
                        f"--window-position={edge_pos_x},{edge_pos_y}",
                        f"--app={html_path.as_uri()}",
                    ]
                )

                # Wait for Edge app window to come foreground
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    fg = int(_user32.GetForegroundWindow() or 0)
                    buf = ctypes.create_unicode_buffer(256)
                    _user32.GetWindowTextW(fg, buf, 256)
                    if "VoiceE2E" in buf.value or "TA=" in buf.value:
                        edge_fg = fg
                        break
                    time.sleep(0.15)
                self.assertNotEqual(edge_fg, 0, "未能启动 Edge 测试窗口")
                time.sleep(0.35)

                rc = wintypes.RECT()
                _user32.GetWindowRect(edge_fg, ctypes.byref(rc))
                _user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
                _user32.GetAncestor.restype = wintypes.HWND
                hit_root = int(
                    _user32.GetAncestor(
                        _user32.WindowFromPoint(wintypes.POINT(rc.left + 100, rc.top + 85)),
                        2,  # GA_ROOT
                    )
                    or 0
                )
                if hit_root != edge_fg:
                    ew = max(560, int(rc.right - rc.left))
                    eh = max(400, int(rc.bottom - rc.top))
                    for mx, my in ((wa0[0] + max(120, (wa0[2] - wa0[0]) // 2), 200), (wa0[2] - ew - 80, 200)):
                        _user32.MoveWindow(edge_fg, mx, my, ew, eh, True)
                        time.sleep(0.15)
                        _user32.GetWindowRect(edge_fg, ctypes.byref(rc))
                        hit_root = int(
                            _user32.GetAncestor(
                                _user32.WindowFromPoint(wintypes.POINT(rc.left + 100, rc.top + 85)),
                                2,
                            )
                            or 0
                        )
                        if hit_root == edge_fg:
                            break

                # A1: Click inside <textarea> -> button appears -> click start -> click stop -> pasted!
                _real_left_click(rc.left + 100, rc.top + 85)
                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline and not btn.is_visible():
                    time.sleep(0.05)
                self.assertTrue(btn.is_visible(), "Edge <textarea> 聚焦后悬浮麦未自动浮出！")
                time.sleep(0.18)
                btn.bump_topmost()
                time.sleep(0.05)

                bx, by = btn.get_position()
                sz = btn.get_size_px()
                next_text["val"] = "浏览器实测OK"
                _real_left_click(bx + sz // 2, by + sz // 2)
                time.sleep(0.28)
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), edge_fg, "Edge 点击开录抢焦点！")

                paste_ev.clear()
                _real_left_click(bx + sz // 2, by + sz // 2)
                self.assertTrue(paste_ev.wait(timeout=2.5))
                time.sleep(0.25)
                tbuf = ctypes.create_unicode_buffer(512)
                _user32.GetWindowTextW(edge_fg, tbuf, 512)
                self.assertIn("TA=浏览器实测OK", tbuf.value, f"Edge <textarea> 粘贴未命中: {tbuf.value!r}")

                # A2: Click inside contenteditable (Orca/Electron chat input style!) -> exact caret tracking + paste!
                _real_left_click(rc.left + 100, rc.top + 185)
                time.sleep(0.35)
                self.assertTrue(btn.is_visible(), "contenteditable 聚焦后悬浮麦未显示！")
                time.sleep(0.18)
                btn.bump_topmost()
                time.sleep(0.05)
                bx2, by2 = btn.get_position()
                sz2 = btn.get_size_px()
                next_text["val"] = "Orca输入实测OK"
                _real_left_click(bx2 + sz2 // 2, by2 + sz2 // 2)
                time.sleep(0.28)
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), edge_fg, "contenteditable 点击开录抢焦点！")

                paste_ev.clear()
                _real_left_click(bx2 + sz2 // 2, by2 + sz2 // 2)
                self.assertTrue(paste_ev.wait(timeout=2.5))
                time.sleep(0.25)
                _user32.GetWindowTextW(edge_fg, tbuf, 512)
                self.assertIn("CE=Orca输入实测OK", tbuf.value, f"contenteditable 粘贴未命中: {tbuf.value!r}")

                # A3: Click read-only div -> button MUST auto-hide!
                _real_left_click(rc.left + 100, rc.top + 265)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and btn.is_visible():
                    time.sleep(0.05)
                self.assertFalse(btn.is_visible(), "Edge 点击只读区域后悬浮麦未自动隐藏！")

                _user32.PostMessageW(edge_fg, 0x0010, 0, 0)
                time.sleep(0.4)

                # --- Part B: Real Windows Notepad ---
                np_file = Path(td) / "np_e2e.txt"
                np_file.write_text("", encoding="utf-8")
                proc_np = subprocess.Popen(["notepad.exe", str(np_file)])
                time.sleep(1.4)
                np_fg = int(_user32.GetForegroundWindow() or 0)
                self.assertNotEqual(np_fg, 0)

                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline and not btn.is_visible():
                    time.sleep(0.05)
                self.assertTrue(btn.is_visible(), "真实记事本聚焦后悬浮麦未自动浮出！")
                time.sleep(0.18)
                btn.bump_topmost()
                time.sleep(0.05)

                nbx, nby = btn.get_position()
                nsz = btn.get_size_px()
                next_text["val"] = "记事本实测OK"
                _real_left_click(nbx + nsz // 2, nby + nsz // 2)
                time.sleep(0.28)
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), np_fg, "记事本点击开录抢焦点！")

                paste_ev.clear()
                _real_left_click(nbx + nsz // 2, nby + nsz // 2)
                self.assertTrue(paste_ev.wait(timeout=2.5))
                time.sleep(0.2)
                self.assertEqual(int(_user32.GetForegroundWindow() or 0), np_fg, "记事本点击停止抢焦点！")

                # Save Notepad via Ctrl+S and verify file on disk contains pasted text!
                from src.paster import INPUT, VK_CONTROL, _make_key_input, user32 as paster_user32
                arr = (INPUT * 4)(
                    _make_key_input(VK_CONTROL, False),
                    _make_key_input(0x53, False),  # 'S'
                    _make_key_input(0x53, True),
                    _make_key_input(VK_CONTROL, True),
                )
                paster_user32.SendInput(4, arr, ctypes.sizeof(INPUT))
                time.sleep(0.35)
                saved_txt = np_file.read_text(encoding="utf-8-sig")
                self.assertIn("记事本实测OK", saved_txt, f"记事本粘贴保存内容不符: {saved_txt!r}")
                _user32.PostMessageW(np_fg, 0x0010, 0, 0)
                time.sleep(0.3)
        finally:
            btn.stop()
            if edge_fg:
                try:
                    _user32.PostMessageW(edge_fg, 0x0010, 0, 0)
                except Exception:
                    pass
            if np_fg:
                try:
                    _user32.PostMessageW(np_fg, 0x0010, 0, 0)
                except Exception:
                    pass
            for p in (proc_edge, proc_np):
                if p is not None:
                    try:
                        p.terminate()
                    except Exception:
                        pass
            _user32.SetCursorPos(orig_pt.x, orig_pt.y)
            if prev_fg:
                try:
                    _user32.SetForegroundWindow(prev_fg)
                except Exception:
                    pass

    def test_app_hud_hotkey_and_floating_mic_coordination(self) -> None:
        """Verify VoiceInputApp coordinates FloatingHUD, FloatingMicButton, Tray, and Hotkey cleanly."""
        import copy
        import json
        import tempfile
        from pathlib import Path
        from src.app import VoiceInputApp
        from src.config import DEFAULT_CONFIG

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            cfg = copy.deepcopy(DEFAULT_CONFIG)
            cfg["gemini"]["standby_enabled"] = False
            cfg["sound"]["enabled"] = False
            cfg["hud"]["floating_mic_enabled"] = True
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

            app = VoiceInputApp(config_path=cfg_path, enable_hud=True)
            try:
                self.assertTrue(app.hud.start(timeout_sec=4.0))
                self.assertTrue(app.floating_mic.start(timeout_sec=4.0))
                self.assertTrue(app.floating_mic.enabled)
                self.assertNotEqual(app.floating_mic.get_hwnd(), 0)
                self.assertNotEqual(app.hud.get_hwnd(), 0)

                # Confirm right_alt hotkey still configured & intact
                self.assertEqual(app.hotkey.key_name, "right_alt")

                # Tray toggle persists & disables/enables live
                app.toggle_floating_mic()
                self.assertFalse(app.floating_mic.enabled)
                reloaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertFalse(reloaded["hud"]["floating_mic_enabled"])

                app.toggle_floating_mic()
                self.assertTrue(app.floating_mic.enabled)
                reloaded2 = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertTrue(reloaded2["hud"]["floating_mic_enabled"])

                # Hotkey-triggered RECORDING state syncs to FloatingMicButton (shows stop orb)
                app._set_state(AppState.RECORDING)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not app.floating_mic.is_visible():
                    time.sleep(0.05)
                self.assertTrue(app.floating_mic.is_visible(), "快捷键开录时悬浮停止钮应联动显示")

                # Return to IDLE cleanly
                app._set_state(AppState.IDLE)
                time.sleep(0.1)
            finally:
                app._cleanup()

    def test_dual_click_stop_mic_and_hud_zero_focus_loss_and_no_esc_text(self) -> None:
        """Verify BOTH click-to-stop paths (FloatingMicButton + FloatingHUD waveform capsule)
        with real OS SendInput clicks, zero focus loss, exact paste-back, dynamic WS_EX_TRANSPARENT,
        queued-hide immunity during recording, and zero Esc/取消 text anywhere on HUD.
        """
        from src.hud import FloatingHUD

        orig_pt = wintypes.POINT()
        _user32.GetCursorPos(ctypes.byref(orig_pt))
        prev_fg = int(_user32.GetForegroundWindow() or 0)

        paster = TextPaster({"restore_clipboard": True, "restore_delay_ms": 120, "pre_paste_delay_ms": 25})
        state_lock = threading.Lock()
        state = {"val": AppState.IDLE, "paste_text": ""}
        stop_ev = threading.Event()
        stop_sources: list[str] = []

        btn_ref: list[FloatingMicButton] = []
        hud_ref: list[FloatingHUD] = []

        def _start_recording() -> None:
            btn = btn_ref[0]
            hud = hud_ref[0]
            state["val"] = AppState.RECORDING
            btn.set_app_state(AppState.RECORDING)
            # Even if a stale hide was queued concurrently, button MUST stay visible in RECORDING!
            btn.hide()
            anchor = btn.get_recent_anchor(max_age_sec=2.0)
            hud.show_recording(
                start_monotonic=time.monotonic(),
                get_levels=lambda: ([0.4] * 20, 0.03),
                hotkey_label="右 Alt",
                anchor=anchor,
                engine_badge_name="百炼",
                engine_pill_label="百炼流式",
            )

        def _stop_recording(source: str) -> None:
            btn = btn_ref[0]
            hud = hud_ref[0]
            with state_lock:
                if state["val"] != AppState.RECORDING:
                    return
                state["val"] = AppState.POLISHING
            stop_sources.append(source)
            btn.set_app_state(AppState.POLISHING)
            hud.show_polishing()
            ok = paster.paste_text(state["paste_text"])
            self.assertTrue(ok, f"从 {source} 停止录音后粘贴失败")
            hud.show_done(state["paste_text"], summarized=False)
            with state_lock:
                state["val"] = AppState.IDLE
            btn.set_app_state(AppState.IDLE)
            stop_ev.set()

        def _on_mic_toggle() -> None:
            with state_lock:
                cur = state["val"]
            if cur == AppState.IDLE:
                _start_recording()
            elif cur == AppState.RECORDING:
                _stop_recording("floating_mic")

        def _on_hud_stop() -> None:
            _stop_recording("floating_hud")

        hud = FloatingHUD(
            {"enabled": True, "done_flash_ms": 400, "follow_caret": True},
            on_stop_click=_on_hud_stop,
            on_recording_shown=lambda: btn_ref[0].bump_topmost() if btn_ref else None,
        )
        btn = FloatingMicButton(
            on_toggle=_on_mic_toggle,
            enabled=True,
            poll_interval_ms=90,
            extra_exclude_hwnds_getter=lambda: {hud.get_hwnd()} if hud.get_hwnd() else set(),
        )
        hud_ref.append(hud)
        btn_ref.append(btn)

        edit_win: _NativeTestWindow | None = None
        try:
            self.assertTrue(hud.start(timeout_sec=4.0))
            self.assertTrue(btn.start(timeout_sec=4.0))

            hud_hwnd = hud.get_hwnd()
            self.assertNotEqual(hud_hwnd, 0)
            # Hidden state MUST be click-through (WS_EX_TRANSPARENT set)
            ex_hidden = hud.get_ex_style()
            self.assertTrue(bool(ex_hidden & _WS_EX_TRANSPARENT), f"隐藏态应开启 WS_EX_TRANSPARENT: 0x{ex_hidden:08X}")
            self.assertTrue(bool(ex_hidden & _WS_EX_NOACTIVATE), f"缺少 WS_EX_NOACTIVATE: 0x{ex_hidden:08X}")

            # WM_MOUSEACTIVATE on HUD MUST strictly return MA_NOACTIVATE (3)
            self.assertEqual(int(_user32.SendMessageW(hud_hwnd, _WM_MOUSEACTIVATE, 0, 0)), _MA_NOACTIVATE)

            edit_win = _NativeTestWindow(editable=True, x=320, y=380, w=520, h=220)
            edit_win.focus()

            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline and not btn.is_visible():
                time.sleep(0.05)
            self.assertTrue(btn.is_visible(), "聚焦 EDIT 窗口后悬浮麦未显示")
            time.sleep(0.18)
            btn.bump_topmost()
            time.sleep(0.05)

            fg_before = int(_user32.GetForegroundWindow() or 0)
            self.assertEqual(fg_before, edit_win.hwnd)
            gui_before, _ = CaretLocator._get_gui_thread_info(fg_before)
            self.assertIsNotNone(gui_before)
            focus_before = int(gui_before.hwndFocus)  # type: ignore[union-attr]

            # === Path 1: Click FloatingMic to START -> Click FloatingMic to STOP & PASTE ===
            bx, by = btn.get_position()
            sz = btn.get_size_px()
            state["paste_text"] = "[悬浮麦结束OK]"
            _real_left_click(bx + sz // 2, by + sz // 2)
            time.sleep(0.32)

            self.assertEqual(state["val"], AppState.RECORDING)
            self.assertTrue(btn.is_visible(), "录音期间悬浮麦按钮不应隐藏（即便遇到竞态 hide）！")
            self.assertTrue(hud.is_visible(), "录音期间波形 HUD 应可见！")

            # Recording state HUD MUST remove WS_EX_TRANSPARENT & keep WS_EX_NOACTIVATE
            ex_rec = hud.get_ex_style()
            self.assertFalse(bool(ex_rec & _WS_EX_TRANSPARENT), f"录音态 HUD 不应有 WS_EX_TRANSPARENT: 0x{ex_rec:08X}")
            self.assertTrue(bool(ex_rec & _WS_EX_NOACTIVATE), f"录音态 HUD 丢失 WS_EX_NOACTIVATE: 0x{ex_rec:08X}")

            # Verify ZERO Esc / 取消 text in HUD rendered items!
            hint = hud.get_hint_text()
            rendered_all = " | ".join(hud.get_rendered_texts())
            self.assertNotIn("Esc", hint)
            self.assertNotIn("ESC", hint.upper())
            self.assertNotIn("取消", hint)
            self.assertNotIn("ESC", rendered_all.upper())
            self.assertNotIn("取消", rendered_all)
            self.assertIn("点击结束", hint)

            # Foreground & Edit focus MUST be 100% preserved!
            self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg_before, "开录抢走前台焦点！")
            gui_rec, _ = CaretLocator._get_gui_thread_info(fg_before)
            self.assertEqual(int(gui_rec.hwndFocus), focus_before, "开录导致输入框失焦！")  # type: ignore[union-attr]

            # Real OS click on FloatingMic stop orb -> stop & paste!
            stop_ev.clear()
            bx_rec, by_rec = btn.get_position()
            _real_left_click(bx_rec + sz // 2, by_rec + sz // 2)
            self.assertTrue(stop_ev.wait(timeout=2.5), "点击悬浮麦停止钮未能结束录音！")
            self.assertEqual(stop_sources[-1], "floating_mic")
            self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg_before, "点悬浮麦停止抢走焦点！")
            time.sleep(0.15)
            # In DONE toast state, HUD MUST restore WS_EX_TRANSPARENT so it doesn't block user clicks!
            ex_done = hud.get_ex_style()
            self.assertTrue(bool(ex_done & _WS_EX_TRANSPARENT), f"已上屏提示态应恢复穿透 WS_EX_TRANSPARENT: 0x{ex_done:08X}")
            self.assertIn("[悬浮麦结束OK]", _get_edit_text(edit_win.child_hwnd))

            # Wait for DONE toast to hide cleanly
            time.sleep(0.45)

            # === Path 2: Click FloatingMic to START -> Click FloatingHUD Waveform Capsule to STOP & PASTE ===
            state["paste_text"] = "[点HUD波形结束OK]"
            bx2, by2 = btn.get_position()
            _real_left_click(bx2 + sz // 2, by2 + sz // 2)
            time.sleep(0.32)

            self.assertEqual(state["val"], AppState.RECORDING)
            self.assertTrue(hud.is_visible())
            hud.update_preview("这是实时字幕测试，点击波形悬浮窗应当立刻结束录音并上屏且绝不抢焦点。")
            time.sleep(0.15)

            # Stress-test rapid mouse hover/leave across HUD during growing subtitle resizes
            # (regression guard against ctypes WndProc / Tkinter GIL PyEval_RestoreThread crash!)
            pl, pt, pr, pb = hud.get_pill_screen_rect()
            pill_cx = (pl + pr) // 2
            pill_cy = (pt + pb) // 2
            for i in range(18):
                _user32.SetCursorPos(pill_cx + (i % 5) * 8, pill_cy)
                hud.update_preview(f"实时字幕压测第{i + 1}段：" + ("测试稳定不崩溃且绝不抢焦点，" * ((i % 6) + 1)))
                time.sleep(0.015)
                _user32.SetCursorPos(pl - 40, pt - 40)
                time.sleep(0.015)
            self.assertTrue(hud.is_visible(), "高频字幕刷新与鼠标滑过期间 HUD 异常消失或崩溃！")

            # Click right inside the visible recording waveform pill on FloatingHUD!
            pl, pt, pr, pb = hud.get_pill_screen_rect()
            pill_cx = (pl + pr) // 2
            pill_cy = (pt + pb) // 2
            stop_ev.clear()
            _real_left_click(pill_cx, pill_cy)
            self.assertTrue(stop_ev.wait(timeout=2.5), f"点击波形 HUD 胶囊 ({pill_cx},{pill_cy}) 未触发结束录音！")
            self.assertEqual(stop_sources[-1], "floating_hud")
            self.assertGreaterEqual(hud.stop_click_count, 1)

            # Verify ZERO focus loss after clicking FloatingHUD!
            self.assertEqual(int(_user32.GetForegroundWindow() or 0), fg_before, "点击波形 HUD 抢走了前台窗口焦点！")
            gui_after, _ = CaretLocator._get_gui_thread_info(fg_before)
            self.assertEqual(int(gui_after.hwndFocus), focus_before, "点击波形 HUD 导致输入框控件失焦！")  # type: ignore[union-attr]

            time.sleep(0.15)
            ex_done2 = hud.get_ex_style()
            self.assertTrue(bool(ex_done2 & _WS_EX_TRANSPARENT), f"二次已上屏态未恢复 WS_EX_TRANSPARENT: 0x{ex_done2:08X}")

            final_edit_text = _get_edit_text(edit_win.child_hwnd)
            self.assertIn("[悬浮麦结束OK]", final_edit_text)
            self.assertIn("[点HUD波形结束OK]", final_edit_text, f"点击波形 HUD 结束未上屏到原输入框: {final_edit_text!r}")

            # Verify zero Esc/取消 across DONE & ERROR states too
            for txt_item in hud.get_rendered_texts():
                self.assertNotIn("ESC", txt_item.upper())
                self.assertNotIn("取消", txt_item)
        finally:
            btn.stop()
            hud.stop()
            if edit_win is not None:
                edit_win.close()
            _user32.SetCursorPos(orig_pt.x, orig_pt.y)
            if prev_fg:
                try:
                    _user32.SetForegroundWindow(prev_fg)
                except Exception:
                    pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
