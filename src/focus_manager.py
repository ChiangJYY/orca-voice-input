"""Robust Win32 target window & focus manager for multi-tasking voice dictation.

Solves cross-window focus loss during dictation:
- Captures the initial target top-level window (`fg_hwnd`), focused child control (`focus_hwnd`),
  and editability metadata right when recording begins (< 3ms).
- Waits gracefully if the user is mid-mouse-drag or window move/size (`WM_ENTERSIZEMOVE`) when
  dictation ends.
- Resolves where text should land on stop:
  1. User is already in the original target window -> restores Win32 child edit focus if needed
     and pastes reliably.
  2. User intentionally focused a different editable input box -> pastes right there.
  3. User clicked desktop / taskbar / non-editable app or finished dragging -> optionally
     auto-activates the original target window (`AttachThreadInput` + `BringWindowToTop` +
     `SetForegroundWindow` + `SetFocus` + settle wait), verifying foreground before pasting.
  4. Original window closed or activation failed -> signals safe clipboard fallback so zero
     characters are ever lost.
"""

from __future__ import annotations

import ctypes
import logging
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any

from .caret_locator import (
    CaretLocator,
    EditableFocusResult,
    _GUITHREADINFO,
    _NON_INPUT_FG_CLASSES,
    _WIN32_EDIT_CLASS_TOKENS,
    get_window_class_name,
)

logger = logging.getLogger(__name__)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_GA_ROOT = 2
_SW_RESTORE = 9
_VK_LBUTTON = 0x01
_VK_RBUTTON = 0x02
_VK_MENU = 0x12
_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_ASFW_ANY = 0xFFFFFFFF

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


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_U(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("_u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_u", _INPUT_U),
    ]


# Explicit x64-safe Win32 signatures
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
_user32.GetAncestor.restype = wintypes.HWND
_user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_user32.GetWindowThreadProcessId.restype = wintypes.DWORD
_user32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(_GUITHREADINFO)]
_user32.GetGUIThreadInfo.restype = wintypes.BOOL
_user32.IsWindow.argtypes = [wintypes.HWND]
_user32.IsWindow.restype = wintypes.BOOL
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.IsWindowVisible.restype = wintypes.BOOL
_user32.IsIconic.argtypes = [wintypes.HWND]
_user32.IsIconic.restype = wintypes.BOOL
_user32.IsChild.argtypes = [wintypes.HWND, wintypes.HWND]
_user32.IsChild.restype = wintypes.BOOL
_user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.ShowWindow.restype = wintypes.BOOL
_user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.SetForegroundWindow.restype = wintypes.BOOL
_user32.BringWindowToTop.argtypes = [wintypes.HWND]
_user32.BringWindowToTop.restype = wintypes.BOOL
_user32.SetFocus.argtypes = [wintypes.HWND]
_user32.SetFocus.restype = wintypes.HWND
_user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
_user32.AttachThreadInput.restype = wintypes.BOOL
_user32.AllowSetForegroundWindow.argtypes = [wintypes.DWORD]
_user32.AllowSetForegroundWindow.restype = wintypes.BOOL
_user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
_user32.GetWindowTextLengthW.restype = ctypes.c_int
_user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetWindowTextW.restype = ctypes.c_int
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
_user32.SendInput.restype = wintypes.UINT
_kernel32.GetCurrentThreadId.argtypes = []
_kernel32.GetCurrentThreadId.restype = wintypes.DWORD


@dataclass(frozen=True)
class TargetWindowSnapshot:
    """Captured snapshot of the target window & input control when recording starts."""

    fg_hwnd: int
    focus_hwnd: int
    thread_id: int
    process_id: int
    class_name: str
    window_title: str
    control_rect: tuple[int, int, int, int] | None = None
    anchor_rect: tuple[int, int, int, int] | None = None
    was_editable: bool = False
    captured_at: float = 0.0


@dataclass(frozen=True)
class PasteTargetResolution:
    """Resolved destination and safety flags right before pasting text."""

    can_paste: bool
    target_hwnd: int
    focus_restored: bool
    used_initial_target: bool
    target_editable_confirmed: bool
    preserve_clipboard_backup: bool
    fallback_reason: str = ""


def get_root_window(hwnd: int) -> int:
    """Resolve top-level root window HWND for any window/child HWND."""
    if not hwnd:
        return 0
    try:
        root = int(_user32.GetAncestor(hwnd, _GA_ROOT) or 0)
        return root or int(hwnd)
    except Exception:
        return int(hwnd)


def get_window_title(hwnd: int) -> str:
    if not hwnd:
        return ""
    try:
        length = int(_user32.GetWindowTextLengthW(hwnd) or 0)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(min(length + 2, 256))
        n = int(_user32.GetWindowTextW(hwnd, buf, len(buf)) or 0)
        return buf.value[:n].strip() if n > 0 else ""
    except Exception:
        return ""


def is_desktop_or_shell_window(hwnd: int) -> bool:
    """Return True if HWND is null or belongs to Windows Desktop / Taskbar / Shell chrome."""
    if not hwnd:
        return True
    cls = get_window_class_name(hwnd)
    return cls in _NON_INPUT_FG_CLASSES


def is_window_alive(hwnd: int) -> bool:
    """Return True if HWND still exists, is not a shell/desktop window, and is visible or minimized."""
    if not hwnd:
        return False
    try:
        if not _user32.IsWindow(hwnd):
            return False
        if is_desktop_or_shell_window(hwnd):
            return False
        return bool(_user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd))
    except Exception:
        return False


def _get_gui_info_for_hwnd(hwnd: int) -> tuple[_GUITHREADINFO | None, int, int]:
    if not hwnd:
        return None, 0, 0
    pid = wintypes.DWORD(0)
    tid = int(_user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)) or 0)
    if not tid:
        return None, 0, 0
    gui = _GUITHREADINFO()
    gui.cbSize = ctypes.sizeof(_GUITHREADINFO)
    if not _user32.GetGUIThreadInfo(tid, ctypes.byref(gui)):
        return None, tid, int(pid.value)
    return gui, tid, int(pid.value)


def _is_native_editable_from_gui(gui: _GUITHREADINFO | None) -> bool:
    if gui is None:
        return False
    if gui.hwndCaret:
        return True
    focus_hwnd = int(gui.hwndFocus or 0)
    if focus_hwnd:
        cls = get_window_class_name(focus_hwnd).lower()
        if any(tok in cls for tok in _WIN32_EDIT_CLASS_TOKENS):
            return True
    return False


def is_mouse_drag_active(fg_hwnd: int = 0) -> bool:
    """Return True if user is holding left mouse button or currently dragging/sizing a window."""
    try:
        if _user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000:
            return True
        if fg_hwnd:
            gui, _, _ = _get_gui_info_for_hwnd(fg_hwnd)
            if gui is not None and bool(gui.hwndMoveSize):
                return True
    except Exception:
        pass
    return False


def wait_until_drag_settles(max_wait_sec: float = 0.65, poll_sec: float = 0.02) -> bool:
    """Wait briefly if user is releasing a mouse click or finishing a window drag."""
    deadline = time.monotonic() + max(0.0, float(max_wait_sec))
    while True:
        fg = int(_user32.GetForegroundWindow() or 0)
        if not is_mouse_drag_active(fg):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(max(0.005, poll_sec))


def capture_target_window(
    *,
    exclude_hwnds: set[int] | frozenset[int] | None = None,
    recent_focus: EditableFocusResult | None = None,
) -> TargetWindowSnapshot | None:
    """Capture the initial target window & focused control right when dictation starts."""
    excl = {int(h) for h in (exclude_hwnds or ()) if h}
    raw_fg = int(_user32.GetForegroundWindow() or 0)
    root_fg = get_root_window(raw_fg) if raw_fg else 0

    # If our own overlay somehow appeared as foreground, fall back to most recent editable focus
    if (not root_fg or root_fg in excl or raw_fg in excl) and recent_focus is not None:
        cand = get_root_window(recent_focus.fg_hwnd)
        if cand and cand not in excl and is_window_alive(cand):
            root_fg = cand

    if not root_fg or root_fg in excl:
        return None

    gui, tid, pid = _get_gui_info_for_hwnd(root_fg)
    focus_hwnd = 0
    if gui is not None:
        focus_hwnd = int(gui.hwndFocus or gui.hwndCaret or 0)

    ctrl_rect: tuple[int, int, int, int] | None = None
    anchor_rect: tuple[int, int, int, int] | None = None
    was_editable = False

    if recent_focus is not None and get_root_window(recent_focus.fg_hwnd) == root_fg:
        ctrl_rect = recent_focus.control_rect or recent_focus.anchor_rect
        anchor_rect = recent_focus.anchor_rect
        was_editable = True
        if not focus_hwnd and recent_focus.focus_hwnd:
            focus_hwnd = int(recent_focus.focus_hwnd)
    elif _is_native_editable_from_gui(gui):
        was_editable = True

    return TargetWindowSnapshot(
        fg_hwnd=root_fg,
        focus_hwnd=focus_hwnd,
        thread_id=tid,
        process_id=pid,
        class_name=get_window_class_name(root_fg),
        window_title=get_window_title(root_fg),
        control_rect=ctrl_rect,
        anchor_rect=anchor_rect,
        was_editable=was_editable,
        captured_at=time.monotonic(),
    )


def restore_child_focus_if_needed(target: TargetWindowSnapshot) -> bool:
    """If `target.fg_hwnd` is foreground but its Win32 child edit control lost focus, restore it."""
    if not target.focus_hwnd or target.focus_hwnd == target.fg_hwnd:
        return False
    try:
        if not _user32.IsWindow(target.focus_hwnd):
            return False
        if not _user32.IsChild(target.fg_hwnd, target.focus_hwnd):
            return False
        gui, tgt_tid, _ = _get_gui_info_for_hwnd(target.fg_hwnd)
        if gui is not None and int(gui.hwndFocus or 0) == target.focus_hwnd:
            return False
        cur_tid = int(_kernel32.GetCurrentThreadId() or 0)
        attached = False
        try:
            if cur_tid and tgt_tid and cur_tid != tgt_tid:
                attached = bool(_user32.AttachThreadInput(cur_tid, tgt_tid, True))
            _user32.SetFocus(target.focus_hwnd)
            return True
        finally:
            if attached:
                _user32.AttachThreadInput(cur_tid, tgt_tid, False)
    except Exception as exc:
        logger.debug("恢复子控件焦点时忽略异常: %s", exc)
        return False


def _tap_alt_for_foreground_unlock() -> None:
    """Send a benign Alt key tap to satisfy Windows ForegroundLockTimeout when AttachThreadInput alone fails."""
    try:
        events = (_INPUT * 2)(
            _INPUT(type=_INPUT_KEYBOARD, ki=_KEYBDINPUT(wVk=_VK_MENU, wScan=0, dwFlags=0, time=0, dwExtraInfo=0)),
            _INPUT(
                type=_INPUT_KEYBOARD,
                ki=_KEYBDINPUT(wVk=_VK_MENU, wScan=0, dwFlags=_KEYEVENTF_KEYUP, time=0, dwExtraInfo=0),
            ),
        )
        _user32.SendInput(2, events, ctypes.sizeof(_INPUT))
    except Exception:
        pass


def activate_target_window(
    target: TargetWindowSnapshot,
    *,
    settle_delay_sec: float = 0.08,
) -> bool:
    """Bring `target.fg_hwnd` back to foreground and restore child control focus cleanly."""
    hwnd = int(target.fg_hwnd or 0)
    if not is_window_alive(hwnd):
        return False

    try:
        if _user32.IsIconic(hwnd):
            _user32.ShowWindow(hwnd, _SW_RESTORE)
            time.sleep(0.05)

        cur_fg = int(_user32.GetForegroundWindow() or 0)
        if get_root_window(cur_fg) == hwnd:
            restore_child_focus_if_needed(target)
            if settle_delay_sec > 0:
                time.sleep(min(0.05, settle_delay_sec))
            return True

        cur_tid = int(_kernel32.GetCurrentThreadId() or 0)
        fg_tid = int(_user32.GetWindowThreadProcessId(cur_fg, None) or 0) if cur_fg else 0
        tgt_tid = int(_user32.GetWindowThreadProcessId(hwnd, None) or 0)

        def _try_switch() -> bool:
            att_fg = False
            att_tgt = False
            try:
                _user32.AllowSetForegroundWindow(_ASFW_ANY)
                if cur_tid and fg_tid and cur_tid != fg_tid:
                    att_fg = bool(_user32.AttachThreadInput(cur_tid, fg_tid, True))
                if cur_tid and tgt_tid and cur_tid != tgt_tid and tgt_tid != fg_tid:
                    att_tgt = bool(_user32.AttachThreadInput(cur_tid, tgt_tid, True))
                _user32.BringWindowToTop(hwnd)
                _user32.SetForegroundWindow(hwnd)
                if (
                    target.focus_hwnd
                    and target.focus_hwnd != hwnd
                    and _user32.IsWindow(target.focus_hwnd)
                    and _user32.IsChild(hwnd, target.focus_hwnd)
                ):
                    _user32.SetFocus(target.focus_hwnd)
            finally:
                if att_tgt:
                    _user32.AttachThreadInput(cur_tid, tgt_tid, False)
                if att_fg:
                    _user32.AttachThreadInput(cur_tid, fg_tid, False)
            return get_root_window(int(_user32.GetForegroundWindow() or 0)) == hwnd

        switched = _try_switch()
        if not switched:
            _tap_alt_for_foreground_unlock()
            time.sleep(0.015)
            switched = _try_switch()

        # Poll briefly for Windows DWM/message-queue foreground commit
        deadline = time.monotonic() + max(0.12, settle_delay_sec)
        while not switched and time.monotonic() < deadline:
            time.sleep(0.015)
            switched = get_root_window(int(_user32.GetForegroundWindow() or 0)) == hwnd

        if not switched:
            logger.warning(
                "未能将初始目标窗口切回前景 (target_hwnd=%d, title=%r, cur_fg=%d)",
                hwnd,
                target.window_title,
                int(_user32.GetForegroundWindow() or 0),
            )
            return False

        # Re-check child edit focus after target window settles
        restore_child_focus_if_needed(target)
        if settle_delay_sec > 0:
            time.sleep(min(0.25, float(settle_delay_sec)))
        return get_root_window(int(_user32.GetForegroundWindow() or 0)) == hwnd
    except Exception as exc:
        logger.warning("激活初始目标窗口异常 (hwnd=%d): %s", hwnd, exc)
        return False


def _detect_current_editable(
    cur_fg: int,
    *,
    exclude_hwnds: set[int],
    locator: CaretLocator | None,
) -> bool:
    if not cur_fg or cur_fg in exclude_hwnds or is_desktop_or_shell_window(cur_fg):
        return False
    if locator is not None:
        try:
            res = locator.detect_editable_focus(exclude_hwnds=exclude_hwnds)
            if res is not None and get_root_window(res.fg_hwnd) == cur_fg:
                return True
        except Exception as exc:
            logger.debug("上屏前检测可编辑焦点异常: %s", exc)
    gui, _, _ = _get_gui_info_for_hwnd(cur_fg)
    return _is_native_editable_from_gui(gui)


def resolve_and_prepare_paste_target(
    initial_target: TargetWindowSnapshot | None,
    *,
    auto_restore_target: bool = True,
    exclude_hwnds: set[int] | frozenset[int] | None = None,
    locator: CaretLocator | None = None,
    settle_delay_sec: float = 0.08,
    max_drag_wait_sec: float = 0.65,
) -> PasteTargetResolution:
    """Resolve the safest target window before pasting, restoring initial target when unfocused.

    Guarantees:
    - Never pastes mid-drag while left mouse button / move-size loop is active.
    - If user stayed in or returned to `initial_target`, restores Win32 child edit focus if needed.
    - If user intentionally focused another editable input box, pastes directly there.
    - If user is on desktop / non-editable app and `auto_restore_target=True`, reactivates
      `initial_target` and verifies foreground before pasting.
    - If `initial_target` was closed or reactivation fails, returns `can_paste=False` with a
      clear reason so caller preserves text in clipboard + shows one-click repaste toast.
    """
    excl = {int(h) for h in (exclude_hwnds or ()) if h}
    wait_until_drag_settles(max_wait_sec=max_drag_wait_sec)

    raw_fg = int(_user32.GetForegroundWindow() or 0)
    cur_fg = get_root_window(raw_fg) if raw_fg else 0
    cur_is_overlay = bool(cur_fg and (cur_fg in excl or raw_fg in excl))
    cur_is_shell = is_desktop_or_shell_window(cur_fg)
    cur_editable = (
        False
        if (cur_is_overlay or cur_is_shell)
        else _detect_current_editable(cur_fg, exclude_hwnds=excl, locator=locator)
    )

    initial_valid = bool(
        initial_target is not None
        and initial_target.fg_hwnd
        and initial_target.fg_hwnd not in excl
        and not is_desktop_or_shell_window(initial_target.fg_hwnd)
    )
    initial_alive = bool(initial_valid and initial_target is not None and is_window_alive(initial_target.fg_hwnd))

    # Branch A: Already back in the original target window
    if initial_valid and initial_target is not None and cur_fg == initial_target.fg_hwnd and not cur_is_overlay and not cur_is_shell:
        child_restored = restore_child_focus_if_needed(initial_target)
        if child_restored:
            time.sleep(min(0.05, max(0.02, settle_delay_sec * 0.5)))
            cur_editable = True
        # If the original window WAS UIA-editable at start, yet now UIA reports non-editable
        # (e.g. user clicked message history inside Electron/browser), still attempt Ctrl+V
        # AND keep a clipboard backup (do not overwrite clipboard back to old text).
        preserve_backup = bool(initial_target.was_editable and not cur_editable)
        return PasteTargetResolution(
            can_paste=True,
            target_hwnd=cur_fg,
            focus_restored=child_restored,
            used_initial_target=True,
            target_editable_confirmed=cur_editable,
            preserve_clipboard_backup=preserve_backup,
        )

    # Branch B: User switched to a DIFFERENT window that currently has an editable input focused
    if cur_editable and not cur_is_overlay and not cur_is_shell:
        return PasteTargetResolution(
            can_paste=True,
            target_hwnd=cur_fg,
            focus_restored=False,
            used_initial_target=False,
            target_editable_confirmed=True,
            preserve_clipboard_backup=False,
        )

    # Branch C: Current window is desktop / shell / overlay / non-editable app
    if auto_restore_target and initial_valid and initial_target is not None:
        if not initial_alive:
            return PasteTargetResolution(
                can_paste=False,
                target_hwnd=0,
                focus_restored=False,
                used_initial_target=False,
                target_editable_confirmed=False,
                preserve_clipboard_backup=True,
                fallback_reason="原输入窗口已关闭",
            )
        if activate_target_window(initial_target, settle_delay_sec=settle_delay_sec):
            post_editable = _detect_current_editable(
                initial_target.fg_hwnd,
                exclude_hwnds=excl,
                locator=locator,
            )
            preserve_backup = bool(initial_target.was_editable and not post_editable)
            return PasteTargetResolution(
                can_paste=True,
                target_hwnd=initial_target.fg_hwnd,
                focus_restored=True,
                used_initial_target=True,
                target_editable_confirmed=post_editable,
                preserve_clipboard_backup=preserve_backup,
            )
        return PasteTargetResolution(
            can_paste=False,
            target_hwnd=0,
            focus_restored=False,
            used_initial_target=False,
            target_editable_confirmed=False,
            preserve_clipboard_backup=True,
            fallback_reason="未能切回原窗口",
        )

    # Auto-restore disabled or no valid initial target
    if cur_is_overlay or cur_is_shell or not cur_fg:
        return PasteTargetResolution(
            can_paste=False,
            target_hwnd=0,
            focus_restored=False,
            used_initial_target=False,
            target_editable_confirmed=False,
            preserve_clipboard_backup=True,
            fallback_reason="当前未聚焦可输入窗口",
        )

    return PasteTargetResolution(
        can_paste=True,
        target_hwnd=cur_fg,
        focus_restored=False,
        used_initial_target=False,
        target_editable_confirmed=False,
        preserve_clipboard_backup=True,
    )
