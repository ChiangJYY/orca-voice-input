"""Global clipboard + Ctrl+V text paster using native Win32 API (x64-safe)."""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
MAPVK_VK_TO_VSC = 0

VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_LWIN = 0x5B
VK_RWIN = 0x5C
VK_LSHIFT = 0xA0
VK_RSHIFT = 0xA1
VK_LCONTROL = 0xA2
VK_RCONTROL = 0xA3
VK_LMENU = 0xA4
VK_RMENU = 0xA5
VK_V = 0x56

_STALE_MODIFIER_VKS = (
    VK_RMENU,
    VK_LMENU,
    VK_MENU,
    VK_RSHIFT,
    VK_LSHIFT,
    VK_SHIFT,
    VK_LWIN,
    VK_RWIN,
    VK_RCONTROL,
    VK_LCONTROL,
)

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_u", _INPUT_UNION),
    ]


# Explicit Win32 signatures (required on 64-bit Windows to avoid pointer truncation)
user32.OpenClipboard.argtypes = [wintypes.HWND]
user32.OpenClipboard.restype = wintypes.BOOL
user32.CloseClipboard.argtypes = []
user32.CloseClipboard.restype = wintypes.BOOL
user32.EmptyClipboard.argtypes = []
user32.EmptyClipboard.restype = wintypes.BOOL
user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
user32.GetClipboardData.argtypes = [wintypes.UINT]
user32.GetClipboardData.restype = ctypes.c_void_p
user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
user32.SetClipboardData.restype = ctypes.c_void_p
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
user32.MapVirtualKeyW.restype = wintypes.UINT
user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT

kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
kernel32.GlobalAlloc.restype = ctypes.c_void_p
kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
kernel32.GlobalLock.restype = ctypes.c_void_p
kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
kernel32.GlobalUnlock.restype = wintypes.BOOL
kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
kernel32.GlobalFree.restype = ctypes.c_void_p


def _open_clipboard_retry(retries: int = 8, delay_sec: float = 0.015) -> bool:
    for _ in range(retries):
        if user32.OpenClipboard(None):
            return True
        time.sleep(delay_sec)
    return False


def get_clipboard_text() -> str | None:
    if not _open_clipboard_retry():
        return None
    try:
        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return None
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    except Exception as exc:
        logger.debug("读取剪贴板失败: %s", exc)
        return None
    finally:
        user32.CloseClipboard()


def set_clipboard_text(text: str) -> bool:
    raw = (text + "\0").encode("utf-16-le")
    hmem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(raw))
    if not hmem:
        return False

    ptr = kernel32.GlobalLock(hmem)
    if not ptr:
        kernel32.GlobalFree(hmem)
        return False
    try:
        ctypes.memmove(ptr, raw, len(raw))
    finally:
        kernel32.GlobalUnlock(hmem)

    if not _open_clipboard_retry():
        kernel32.GlobalFree(hmem)
        return False
    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(CF_UNICODETEXT, hmem):
            kernel32.GlobalFree(hmem)
            return False
        # Ownership of hmem transferred to OS on success
        return True
    finally:
        user32.CloseClipboard()


def _make_key_input(vk: int, key_up: bool = False) -> INPUT:
    flags = KEYEVENTF_KEYUP if key_up else 0
    try:
        scan = int(user32.MapVirtualKeyW(int(vk), MAPVK_VK_TO_VSC) or 0) & 0xFFFF
    except Exception:
        scan = 0
    return INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0),
    )


def _send_inputs(events: list[INPUT]) -> bool:
    if not events:
        return True
    arr = (INPUT * len(events))(*events)
    sent = user32.SendInput(len(events), arr, ctypes.sizeof(INPUT))
    if sent != len(events):
        logger.warning(
            "SendInput 仅发送 %d/%d 个事件 (last_error=%d)",
            sent,
            len(events),
            ctypes.get_last_error(),
        )
        return False
    return True


def release_stuck_modifiers() -> int:
    """Release any physically/logically held Alt/Shift/Win/Ctrl modifiers before pasting."""
    releases: list[INPUT] = []
    for mod_vk in _STALE_MODIFIER_VKS:
        if user32.GetAsyncKeyState(mod_vk) & 0x8000:
            releases.append(_make_key_input(mod_vk, key_up=True))
    if releases:
        _send_inputs(releases)
    return len(releases)


def send_ctrl_v(step_delay_sec: float = 0.012) -> bool:
    """Send a clean hardware-scancode Ctrl+V sequence immune to held Alt/Shift/Win modifiers."""
    released = release_stuck_modifiers()
    if released > 0:
        time.sleep(0.012)

    if step_delay_sec <= 0:
        return _send_inputs(
            [
                _make_key_input(VK_CONTROL, key_up=False),
                _make_key_input(VK_V, key_up=False),
                _make_key_input(VK_V, key_up=True),
                _make_key_input(VK_CONTROL, key_up=True),
            ]
        )

    if not _send_inputs([_make_key_input(VK_CONTROL, key_up=False)]):
        return False
    time.sleep(step_delay_sec)
    ok_v_down = _send_inputs([_make_key_input(VK_V, key_up=False)])
    time.sleep(step_delay_sec)
    ok_v_up = _send_inputs([_make_key_input(VK_V, key_up=True)])
    time.sleep(step_delay_sec)
    ok_ctrl_up = _send_inputs([_make_key_input(VK_CONTROL, key_up=True)])
    return bool(ok_v_down and ok_v_up and ok_ctrl_up)


@dataclass(frozen=True)
class PasteOutcome:
    ok: bool
    clipboard_preserved: bool = False
    error: str = ""


class TextPaster:
    def __init__(self, paste_cfg: dict[str, Any]) -> None:
        self._lock = threading.Lock()
        self._cfg = dict(paste_cfg)
        self._generation = 0

    def update_config(self, paste_cfg: dict[str, Any]) -> None:
        with self._lock:
            self._cfg = dict(paste_cfg)

    def save_to_clipboard_only(self, text: str) -> bool:
        """Write text to clipboard without sending Ctrl+V and without scheduling restore."""
        if not text:
            return False
        with self._lock:
            self._generation += 1
        return set_clipboard_text(text)

    def paste_text_ex(
        self,
        text: str,
        *,
        preserve_clipboard: bool = False,
        focus_restored: bool = False,
    ) -> PasteOutcome:
        """Write text to clipboard and send Ctrl+V, returning structured outcome & backup status."""
        if not text:
            return PasteOutcome(ok=False, clipboard_preserved=False, error="empty_text")

        with self._lock:
            cfg = dict(self._cfg)
            self._generation += 1
            gen = self._generation

        restore_enabled = bool(cfg.get("restore_clipboard", True)) and not preserve_clipboard
        base_restore_ms = float(cfg.get("restore_delay_ms", 300))
        if focus_restored:
            # Give Electron/Chromium/WeChat apps extra headroom after focus reactivation
            base_restore_ms = max(base_restore_ms, 550.0)
        restore_delay_sec = max(0.05, base_restore_ms / 1000.0)
        pre_delay_sec = max(0.0, float(cfg.get("pre_paste_delay_ms", 35)) / 1000.0)

        prev_text = get_clipboard_text() if restore_enabled else None

        if not set_clipboard_text(text):
            logger.error("写入剪贴板失败")
            return PasteOutcome(ok=False, clipboard_preserved=False, error="clipboard_write_failed")

        if pre_delay_sec > 0:
            time.sleep(pre_delay_sec)

        ok = send_ctrl_v()
        if not ok:
            # Keep text safely in clipboard on SendInput failure (never restore old clipboard!)
            return PasteOutcome(ok=False, clipboard_preserved=True, error="send_input_failed")

        if restore_enabled and prev_text is not None:

            def _restore() -> None:
                time.sleep(restore_delay_sec)
                with self._lock:
                    if self._generation != gen:
                        return
                current = get_clipboard_text()
                if current == text:
                    set_clipboard_text(prev_text)

            threading.Thread(target=_restore, daemon=True).start()

        return PasteOutcome(ok=True, clipboard_preserved=not restore_enabled, error="")

    def paste_text(
        self,
        text: str,
        *,
        preserve_clipboard: bool = False,
        focus_restored: bool = False,
    ) -> bool:
        return self.paste_text_ex(
            text,
            preserve_clipboard=preserve_clipboard,
            focus_restored=focus_restored,
        ).ok
