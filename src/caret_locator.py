"""Dynamic multi-monitor input caret / focused edit box locator (pure Win32 + COM UIA).

Three-tier anchor resolution (never hardcoded to primary monitor):
1. Win32 ``GetGUIThreadInfo`` -> ``rcCaret`` via ``ClientToScreen`` (native Win32 editors).
2. Windows UIAutomation ``IUIAutomation::GetFocusedElement`` -> ``CurrentBoundingRectangle``
   on a dedicated persistent MTA COM worker thread with a strict short timeout
   (works seamlessly with Orca, Electron, Chrome, VS Code, WeChat, etc.).
3. Fallback: ``GetForegroundWindow`` -> ``GetWindowRect`` combined with ``GetCursorPos``:
   if cursor is inside the foreground window, anchor near cursor; otherwise anchor at the
   bottom-center of the foreground window (on whichever monitor it occupies).

Finally, clamps HUD coordinates strictly inside the target monitor's ``rcWork`` via
``MonitorFromPoint`` + ``GetMonitorInfoW`` so the HUD never clips across screens or
obscures the active text caret.
"""

from __future__ import annotations

import ctypes
import logging
import queue
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_ole32 = ctypes.WinDLL("ole32", use_last_error=True)
_oleaut32 = ctypes.WinDLL("oleaut32", use_last_error=True)

_MONITOR_DEFAULTTONEAREST = 2
_COINIT_MULTITHREADED = 0x0
_CLSCTX_INPROC_SERVER = 0x1
_GWL_STYLE = -16
_ES_READONLY = 0x0800

# UIA ControlType IDs that typically represent text input / editable areas
_UIA_TEXT_CONTROL_TYPES = frozenset(
    {
        50004,  # Edit
        50030,  # Document
        50003,  # ComboBox
    }
)

# UIA ControlType IDs that are definitely NOT text input controls
_UIA_NON_TEXT_CONTROL_TYPES = frozenset(
    {
        50000,  # Button
        50001,  # Calendar
        50002,  # CheckBox
        50005,  # Hyperlink
        50006,  # Image
        50007,  # ListItem
        50008,  # List
        50009,  # Menu
        50010,  # MenuBar
        50011,  # MenuItem
        50012,  # ProgressBar
        50013,  # RadioButton
        50014,  # ScrollBar
        50015,  # Slider
        50016,  # Spinner
        50017,  # StatusBar
        50018,  # Tab
        50019,  # TabItem
        50021,  # ToolBar
        50022,  # ToolTip
        50023,  # Tree
        50024,  # TreeItem
        50027,  # Thumb
        50028,  # DataGrid
        50029,  # DataItem
        50031,  # SplitButton
        50032,  # Window
        50034,  # Header
        50035,  # HeaderItem
        50036,  # Table
        50037,  # TitleBar
        50038,  # Separator
    }
)

# Desktop / shell window classes where floating mic button should never appear
_NON_INPUT_FG_CLASSES = frozenset(
    {
        "Progman",
        "WorkerW",
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "NotifyIconOverflowWindow",
        "TaskListThumbnailWnd",
        "MultitaskingViewFrame",
        "ForegroundStaging",
    }
)

# Native Win32 editable control class prefixes (lowercased)
_WIN32_EDIT_CLASS_TOKENS = (
    "edit",
    "richedit",
    "scintilla",
    "tmemo",
    "tedit",
    "qplaintextedit",
    "qtextedit",
    "qlineedit",
)

# UIA Pattern & Attribute IDs
_UIA_VALUE_PATTERN_ID = 10002
_UIA_TEXT_PATTERN_ID = 10014
_UIA_TEXT_PATTERN2_ID = 10024
_UIA_TEXT_EDIT_PATTERN_ID = 10032
_UIA_IS_READONLY_ATTR_ID = 40015
_VT_BOOL = 11

# Verified against C:\Windows\System32\UIAutomationCore.dll embedded TypeLib (64-bit / 32-bit vtable slots)
_SLOT_RELEASE = 2
_SLOT_UIA_GET_FOCUSED_ELEMENT = 8
_SLOT_ELEM_GET_CURRENT_PATTERN_AS = 14
_SLOT_ELEM_CURRENT_PROCESS_ID = 20
_SLOT_ELEM_CURRENT_CONTROL_TYPE = 21
_SLOT_ELEM_CURRENT_HAS_KB_FOCUS = 26
_SLOT_ELEM_CURRENT_IS_ENABLED = 28
_SLOT_ELEM_CURRENT_CLASS_NAME = 30
_SLOT_ELEM_CURRENT_IS_PASSWORD = 35
_SLOT_ELEM_CURRENT_IS_OFFSCREEN = 38
_SLOT_ELEM_CURRENT_BOUNDING_RECT = 43
_SLOT_ELEM_CURRENT_ARIA_ROLE = 45
_SLOT_ELEM_CURRENT_ARIA_PROPS = 46

_SLOT_VAL_CURRENT_IS_READONLY = 5
_SLOT_TEXT_GET_SELECTION = 5
_SLOT_TEXT2_GET_CARET_RANGE = 10
_SLOT_RANGE_ARR_LENGTH = 3
_SLOT_RANGE_ARR_GET_ELEMENT = 4
_SLOT_RANGE_GET_ATTR_VALUE = 9
_SLOT_RANGE_GET_BOUNDING_RECTS = 10


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, text: str) -> "_GUID":
        g = cls()
        hr = _ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(g))
        if hr != 0:
            raise OSError(f"CLSIDFromString failed for {text}: 0x{hr & 0xFFFFFFFF:08X}")
        return g


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    ]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class _VARIANT_UNION(ctypes.Union):
    _fields_ = [
        ("boolVal", ctypes.c_short),
        ("lVal", ctypes.c_long),
        ("llVal", ctypes.c_longlong),
        ("pVal", ctypes.c_void_p),
        ("pad", ctypes.c_void_p * 2),
    ]


class _VARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
        ("wReserved2", ctypes.c_ushort),
        ("wReserved3", ctypes.c_ushort),
        ("u", _VARIANT_UNION),
    ]


# Explicit Win32 signatures (x64-safe)
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_user32.GetWindowThreadProcessId.restype = wintypes.DWORD
_user32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(_GUITHREADINFO)]
_user32.GetGUIThreadInfo.restype = wintypes.BOOL
_user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
_user32.ClientToScreen.restype = wintypes.BOOL
_user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
_user32.GetWindowRect.restype = wintypes.BOOL
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.GetCursorPos.restype = wintypes.BOOL
_user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
_user32.MonitorFromPoint.restype = wintypes.HMONITOR
_user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
_user32.GetMonitorInfoW.restype = wintypes.BOOL
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.IsWindowVisible.restype = wintypes.BOOL
_user32.IsIconic.argtypes = [wintypes.HWND]
_user32.IsIconic.restype = wintypes.BOOL
_user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetClassNameW.restype = ctypes.c_int
_user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.GetWindowLongW.restype = wintypes.LONG
_user32.SystemParametersInfoW.argtypes = [
    wintypes.UINT,
    wintypes.UINT,
    ctypes.c_void_p,
    wintypes.UINT,
]
_user32.SystemParametersInfoW.restype = wintypes.BOOL

_ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
_ole32.CoInitializeEx.restype = ctypes.c_long
_ole32.CoUninitialize.argtypes = []
_ole32.CoUninitialize.restype = None
_ole32.CLSIDFromString.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(_GUID)]
_ole32.CLSIDFromString.restype = ctypes.c_long
_ole32.CoCreateInstance.argtypes = [
    ctypes.POINTER(_GUID),
    ctypes.c_void_p,
    wintypes.DWORD,
    ctypes.POINTER(_GUID),
    ctypes.POINTER(ctypes.c_void_p),
]
_ole32.CoCreateInstance.restype = ctypes.c_long

_oleaut32.SysFreeString.argtypes = [ctypes.c_void_p]
_oleaut32.SysFreeString.restype = None
_oleaut32.SafeArrayGetLBound.argtypes = [ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_long)]
_oleaut32.SafeArrayGetLBound.restype = ctypes.c_long
_oleaut32.SafeArrayGetUBound.argtypes = [ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_long)]
_oleaut32.SafeArrayGetUBound.restype = ctypes.c_long
_oleaut32.SafeArrayAccessData.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
_oleaut32.SafeArrayAccessData.restype = ctypes.c_long
_oleaut32.SafeArrayUnaccessData.argtypes = [ctypes.c_void_p]
_oleaut32.SafeArrayUnaccessData.restype = ctypes.c_long
_oleaut32.SafeArrayDestroy.argtypes = [ctypes.c_void_p]
_oleaut32.SafeArrayDestroy.restype = ctypes.c_long
_oleaut32.VariantClear.argtypes = [ctypes.c_void_p]
_oleaut32.VariantClear.restype = ctypes.c_long

_dpi_initialized = False


def enable_dpi_awareness() -> None:
    """Enable Per-Monitor V2 DPI Awareness once at process start."""
    global _dpi_initialized
    if _dpi_initialized:
        return
    _dpi_initialized = True
    # 1. Per-Monitor V2 (Windows 10 1703+): DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
    try:
        _user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        _user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if _user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    # 2. Fallback: shcore.SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE = 2)
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    # 3. Legacy fallback
    try:
        _user32.SetProcessDPIAware()
    except Exception:
        pass


def _vcall(obj_ptr: ctypes.c_void_p, slot: int, restype: Any, *argtypes: Any) -> Any:
    vtbl = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.c_void_p))[0]
    fn_ptr = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[slot]
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn_ptr)


def _com_release(ptr: ctypes.c_void_p | None) -> None:
    if ptr and ptr.value:
        try:
            _vcall(ptr, _SLOT_RELEASE, wintypes.ULONG)(ptr)
        except Exception:
            pass


def get_monitor_work_area_for_point(x: int, y: int) -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) rcWork for the monitor containing/nearest (x, y)."""
    pt = wintypes.POINT(int(x), int(y))
    hmon = _user32.MonitorFromPoint(pt, _MONITOR_DEFAULTTONEAREST)
    if hmon:
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if _user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcWork
            if r.right > r.left and r.bottom > r.top:
                return int(r.left), int(r.top), int(r.right), int(r.bottom)
    # Fallback to primary work area
    rect = wintypes.RECT()
    if _user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
        return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
    return 0, 0, 1920, 1040


def get_dpi_scale_for_point(x: int, y: int) -> float:
    """Return DPI scale factor (1.0 .. 2.5) for the monitor containing/nearest (x, y)."""
    try:
        pt = wintypes.POINT(int(x), int(y))
        hmon = _user32.MonitorFromPoint(pt, _MONITOR_DEFAULTTONEAREST)
        if hmon:
            shcore = ctypes.WinDLL("shcore", use_last_error=True)
            shcore.GetDpiForMonitor.argtypes = [
                wintypes.HMONITOR,
                ctypes.c_int,
                ctypes.POINTER(wintypes.UINT),
                ctypes.POINTER(wintypes.UINT),
            ]
            shcore.GetDpiForMonitor.restype = ctypes.c_long
            dpi_x = wintypes.UINT(96)
            dpi_y = wintypes.UINT(96)
            if shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y)) == 0:
                if dpi_x.value >= 72:
                    return max(1.0, min(2.5, float(dpi_x.value) / 96.0))
    except Exception:
        pass
    return 1.0


def get_window_class_name(hwnd: int) -> str:
    """Return Win32 class name for an HWND (empty string on failure)."""
    if not hwnd:
        return ""
    buf = ctypes.create_unicode_buffer(256)
    n = _user32.GetClassNameW(hwnd, buf, 256)
    return buf.value[:n] if n > 0 else ""


@dataclass(frozen=True)
class AnchorResult:
    rect: tuple[int, int, int, int]  # (left, top, right, bottom) in physical screen pixels
    source: str  # "caret" | "uia" | "cursor" | "window_bottom" | "primary_bottom"
    work_area: tuple[int, int, int, int]  # target monitor rcWork (left, top, right, bottom)
    prefer_mode: str = "above"  # "above" (above caret/input) | "bottom" (anchored near bottom)
    control_rect: tuple[int, int, int, int] | None = None  # enclosing input box rect (if known)


@dataclass(frozen=True)
class EditableFocusResult:
    """Strict result returned only when an actively editable text control/caret is focused."""

    anchor_rect: tuple[int, int, int, int]  # exact caret rect or focused input box rect
    anchor_kind: str  # "caret" | "uia_caret" | "uia_edit" | "win32_edit"
    control_rect: tuple[int, int, int, int] | None  # enclosing input box rect (if known)
    work_area: tuple[int, int, int, int]  # target monitor rcWork
    fg_hwnd: int
    focus_hwnd: int
    process_id: int
    source: str  # diagnostic label (e.g. "gui_caret", "uia_text2_caret", "uia_edit")

    def to_anchor_result(self) -> AnchorResult:
        """Convert to a HUD-compatible `AnchorResult` on the exact same monitor."""
        if self.anchor_kind in ("caret", "uia_caret"):
            return AnchorResult(
                rect=self.anchor_rect,
                source=self.source,
                work_area=self.work_area,
                prefer_mode="above",
                control_rect=self.control_rect,
            )
        box_h = self.anchor_rect[3] - self.anchor_rect[1]
        return AnchorResult(
            rect=self.anchor_rect,
            source=self.source,
            work_area=self.work_area,
            prefer_mode="bottom" if box_h > 260 else "above",
            control_rect=self.control_rect or self.anchor_rect,
        )


def _is_usable_control_rect(rect: tuple[int, int, int, int] | None) -> bool:
    if rect is None:
        return False
    l, t, r, b = rect
    return (r - l) >= 40 and (b - t) >= 16


def compute_floating_mic_pos(
    anchor_rect: tuple[int, int, int, int],
    work_area: tuple[int, int, int, int],
    btn_w: int,
    btn_h: int,
    anchor_kind: str = "caret",
    control_rect: tuple[int, int, int, int] | None = None,
    gap_x: int = 10,
    gap_y: int = 8,
    margin: int = 8,
) -> tuple[int, int]:
    """Compute non-obscuring, multi-monitor work-area clamped top-left (x, y) for floating mic button.

    - When an enclosing input box ``control_rect`` is known (or ``anchor_kind`` is an edit box):
      - Single-line/compact inputs (h <= 64): places just outside the right edge vertically
        centered (or above/below right corner if near screen right edge), never covering text
        or bottom-left toolbar icons.
      - Multi-line chat/composer boxes (64 < h <= max(460, 58% of work_area height)): docks
        strictly OUTSIDE the input box — preferring exterior right-bottom / below bottom-right,
        and flipping cleanly to exterior above top-right when the box sits near the bottom of
        the monitor (e.g. Orca / WeChat / browser chat). Completely avoids covering internal
        bottom-left ``+``, bottom toolbar buttons, and Send keys.
      - Full-screen document editors (h > max(460, 58% of work_area height)): falls back to
        caret offset when a caret anchor is present, or tucks cleanly inside bottom-right corner.
    - When ``control_rect`` is absent and ``anchor_kind`` is ``caret`` / ``uia_caret``: places
      neatly at bottom-right of the caret with automatic above/left flipping near screen edges.
    - Always clamps strictly inside ``work_area`` with ``margin``.
    """
    a_left, a_top, a_right, a_bottom = anchor_rect
    m_left, m_top, m_right, m_bottom = work_area
    wa_h = max(1, m_bottom - m_top)

    def _caret_fallback() -> tuple[int, int]:
        cx = a_right + gap_x
        cy = a_bottom + gap_y
        if cy + btn_h > m_bottom - margin:
            y_above = a_top - gap_y - btn_h
            if y_above >= m_top + margin:
                cy = y_above
        if cx + btn_w > m_right - margin:
            x_left = a_left - gap_x - btn_w
            if x_left >= m_left + margin:
                cx = x_left
        return cx, cy

    is_caret = anchor_kind in ("caret", "uia_caret")
    box_rect: tuple[int, int, int, int] | None = None
    if _is_usable_control_rect(control_rect):
        box_rect = control_rect
    elif not is_caret:
        box_rect = anchor_rect

    if box_rect is not None:
        c_left, c_top, c_right, c_bottom = box_rect
        c_w = max(1, c_right - c_left)
        c_h = max(1, c_bottom - c_top)
        max_chat_box_h = max(460, int(wa_h * 0.58))

        if is_caret and c_h > max_chat_box_h:
            # Tall / full-screen document editor with exact caret: track near caret
            x, y = _caret_fallback()
        elif c_h <= 64:
            # Single-line / compact input box: exterior right edge vertically centered,
            # else above/below right corner so we never cover text or a footer toolbar below.
            x_right = c_right + gap_x
            y_mid = (c_top + c_bottom - btn_h) // 2
            if x_right + btn_w <= m_right - margin:
                x, y = x_right, y_mid
            else:
                x = c_right - btn_w - 6
                y_above = c_top - gap_y - btn_h
                y_below = c_bottom + gap_y
                if y_above >= m_top + margin:
                    y = y_above
                elif y_below + btn_h <= m_bottom - margin:
                    y = y_below
                else:
                    y = y_mid
        else:
            # Multi-line chat / composer box (Orca / WeChat / browser) or edit box:
            # Dock strictly OUTSIDE the box on the right / bottom-right / above top-right so
            # we NEVER obscure bottom-left '+', bottom toolbar buttons, or the Send button.
            x_right = c_right + gap_x
            x_align_right = c_right - btn_w - 6
            y_below = c_bottom + gap_y
            y_above = c_top - gap_y - btn_h
            can_place_right = (x_right + btn_w) <= (m_right - margin)
            can_place_below = (y_below + btn_h) <= (m_bottom - margin)
            can_place_above = y_above >= (m_top + margin)

            if can_place_below:
                if can_place_right:
                    # Exterior right-bottom: completely outside box and any bottom footer bar
                    x = x_right
                    y = c_bottom - btn_h
                else:
                    # Flush against monitor right edge: place strictly below bottom-right corner
                    x = x_align_right
                    y = y_below
            elif can_place_above:
                # Bottom-docked chat box (Orca / WeChat): flip cleanly above top-right corner.
                # For narrow boxes (< 620px), shift just outside right edge when space allows
                # so the stop orb also stays clear of the centered HUD capsule.
                y = y_above
                x = x_right if (c_w < 620 and can_place_right) else x_align_right
            elif can_place_right:
                x = x_right
                y = min(c_bottom, m_bottom - margin) - btn_h
            else:
                # Full-screen editor fallback: tuck cleanly inside bottom-right corner
                x = min(c_right, m_right) - btn_w - 18
                y = min(c_bottom, m_bottom) - btn_h - 18
    else:
        x, y = _caret_fallback()

    min_x = m_left + margin
    max_x = max(min_x, m_right - btn_w - margin)
    min_y = m_top + margin
    max_y = max(min_y, m_bottom - btn_h - margin)

    return max(min_x, min(max_x, int(x))), max(min_y, min(max_y, int(y)))


def compute_hud_window_pos(
    anchor_rect: tuple[int, int, int, int],
    work_area: tuple[int, int, int, int],
    win_w: int,
    win_h: int,
    pill_y: int,
    pill_h: int,
    gap_px: int = 12,
    prefer_mode: str = "above",
    bottom_offset_px: int = 44,
    control_rect: tuple[int, int, int, int] | None = None,
) -> tuple[int, int]:
    """Compute top-left (x, y) for the HUD window so it tracks the input box/caret cleanly.

    The HUD window contains an expanding upper subtitle card above the bottom capsule pill
    (which occupies ``[pill_y, pill_y + pill_h]`` inside the window).

    - Horizontal centering prefers ``control_rect`` center when available (so a caret parked
      at the far left of a chat box never throws the 560px HUD off the left side of the box).
    - When ``prefer_mode == "above"``: places the bottom edge of the pill ``gap_px`` above
      ``anchor_top`` (or the top of a compact/multi-line ``control_rect`` so lines above the
      caret stay visible). If placing above would clip the top of the monitor work area,
      automatically flips below ``anchor_bottom + gap_px`` so it never overlaps the input box.
    - When ``prefer_mode == "bottom"``: places the bottom of the pill ``bottom_offset_px``
      above ``anchor_bottom`` (e.g. foreground window bottom-center).
    - Always clamps strictly inside ``work_area`` with an 8px margin.
    """
    a_left, a_top, a_right, a_bottom = anchor_rect
    m_left, m_top, m_right, m_bottom = work_area
    margin = 8

    has_ctrl = _is_usable_control_rect(control_rect)
    if has_ctrl:
        assert control_rect is not None
        c_left, c_top, c_right, c_bottom = control_rect
        anchor_cx = (c_left + c_right) // 2
        # For normal/multi-line input boxes (h <= 260), avoid covering upper lines of the box
        ref_top = min(a_top, c_top) if (c_bottom - c_top) <= 260 else a_top
        ref_bottom = max(a_bottom, c_bottom) if (c_bottom - c_top) <= 260 else a_bottom
    else:
        anchor_cx = (a_left + a_right) // 2
        ref_top = a_top
        ref_bottom = a_bottom

    x = anchor_cx - (win_w // 2)

    pill_bottom_in_win = pill_y + pill_h

    if prefer_mode == "bottom":
        y = a_bottom - bottom_offset_px - pill_bottom_in_win
    else:
        # Place bottom of pill `gap_px` above ref_top
        y_above = ref_top - gap_px - pill_bottom_in_win
        if y_above >= m_top + margin:
            y = y_above
        else:
            # Check if at least the pill itself fits cleanly above with room for 1-2 lines
            if ref_top - gap_px - pill_h >= m_top + margin + 42:
                y = y_above
            else:
                # Flip cleanly below ref_bottom so HUD never obscures the active input box
                y_below = ref_bottom + gap_px
                # If below fits cleanly in monitor work area, prefer it; else clamp
                if y_below + win_h <= m_bottom - margin:
                    y = y_below
                else:
                    # Place pill directly below ref_bottom even if subtitle area extends upward
                    y = ref_bottom + gap_px - pill_y

    # Strictly clamp within target monitor's work area
    min_x = m_left + margin
    max_x = max(min_x, m_right - win_w - margin)
    min_y = m_top + margin
    max_y = max(min_y, m_bottom - win_h - margin)

    x = max(min_x, min(max_x, int(x)))
    y = max(min_y, min(max_y, int(y)))
    return x, y


@dataclass(frozen=True)
class _UIAFocusInfo:
    rect: tuple[int, int, int, int]
    control_type: int
    process_id: int
    is_enabled: bool
    is_offscreen: bool
    is_password: bool
    has_kb_focus: bool
    class_name: str
    aria_role: str
    aria_properties: str
    has_value_pattern: bool
    value_is_readonly: bool | None
    has_text_edit_pattern: bool
    caret_active: bool
    caret_rect: tuple[int, int, int, int] | None
    text_range_readonly: bool | None


def _read_bstr_prop(pelem: ctypes.c_void_p, slot: int) -> str:
    bstr = ctypes.c_void_p()
    try:
        hr = _vcall(pelem, slot, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
            pelem, ctypes.byref(bstr)
        )
        if hr == 0 and bstr.value:
            return ctypes.wstring_at(bstr.value) or ""
    except Exception:
        pass
    finally:
        if bstr.value:
            try:
                _oleaut32.SysFreeString(bstr)
            except Exception:
                pass
    return ""


def _extract_range_caret_and_readonly(
    prange: ctypes.c_void_p,
) -> tuple[tuple[int, int, int, int] | None, bool | None]:
    """Extract first bounding rect & IsReadOnly attribute from an IUIAutomationTextRange."""
    caret_rect: tuple[int, int, int, int] | None = None
    is_readonly: bool | None = None

    # 1. Bounding rectangles (SAFEARRAY of double: [left, top, width, height, ...])
    psa = ctypes.c_void_p()
    try:
        hr_b = _vcall(
            prange,
            _SLOT_RANGE_GET_BOUNDING_RECTS,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_void_p),
        )(prange, ctypes.byref(psa))
        if hr_b == 0 and psa.value:
            lb = ctypes.c_long(0)
            ub = ctypes.c_long(-1)
            if (
                _oleaut32.SafeArrayGetLBound(psa, 1, ctypes.byref(lb)) == 0
                and _oleaut32.SafeArrayGetUBound(psa, 1, ctypes.byref(ub)) == 0
            ):
                cnt = int(ub.value - lb.value + 1)
                if cnt >= 4:
                    pdata = ctypes.c_void_p()
                    if _oleaut32.SafeArrayAccessData(psa, ctypes.byref(pdata)) == 0:
                        try:
                            arr = (ctypes.c_double * cnt).from_address(pdata.value)
                            # Take the last rect if multi-rect selection, or first if collapsed caret
                            base = cnt - 4 if cnt >= 8 else 0
                            rx, ry, rw, rh = (
                                float(arr[base]),
                                float(arr[base + 1]),
                                float(arr[base + 2]),
                                float(arr[base + 3]),
                            )
                            if (
                                abs(rx) < 30000.0
                                and abs(ry) < 30000.0
                                and 6.0 <= rh <= 160.0
                                and 0.0 <= rw <= 2000.0
                            ):
                                left = int(round(rx))
                                top = int(round(ry))
                                # For a selection, anchor at its right edge (active caret end)
                                if rw > 12.0:
                                    caret_x = int(round(rx + rw))
                                    caret_rect = (caret_x - 1, top, caret_x + 1, int(round(ry + rh)))
                                else:
                                    caret_rect = (
                                        left,
                                        top,
                                        max(left + 2, int(round(rx + rw))),
                                        int(round(ry + rh)),
                                    )
                        finally:
                            _oleaut32.SafeArrayUnaccessData(psa)
    except Exception:
        pass
    finally:
        if psa.value:
            try:
                _oleaut32.SafeArrayDestroy(psa)
            except Exception:
                pass

    # 2. UIA_IsReadOnlyAttributeId (40015)
    var = _VARIANT()
    try:
        hr_a = _vcall(
            prange,
            _SLOT_RANGE_GET_ATTR_VALUE,
            ctypes.c_long,
            ctypes.c_int,
            ctypes.POINTER(_VARIANT),
        )(prange, _UIA_IS_READONLY_ATTR_ID, ctypes.byref(var))
        if hr_a == 0 and var.vt == _VT_BOOL:
            is_readonly = bool(var.u.boolVal != 0)
    except Exception:
        pass
    finally:
        try:
            _oleaut32.VariantClear(ctypes.byref(var))
        except Exception:
            pass

    return caret_rect, is_readonly


class _UIAWorker:
    """Dedicated persistent MTA COM worker thread for fast (<15ms) UIA focus queries."""

    def __init__(self) -> None:
        self._req_queue: queue.Queue[tuple[str, threading.Event, list[Any]] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._stopped = False

    def _ensure_started(self) -> None:
        with self._lock:
            if self._stopped:
                return
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run,
                name="voice-uia-locator",
                daemon=True,
            )
            self._thread.start()

    @staticmethod
    def _inspect_editable(
        pelem: ctypes.c_void_p,
        iid_val: _GUID,
        iid_text: _GUID,
        iid_text2: _GUID,
        iid_text_edit: _GUID,
    ) -> _UIAFocusInfo | None:
        rc = wintypes.RECT()
        hr_r = _vcall(
            pelem,
            _SLOT_ELEM_CURRENT_BOUNDING_RECT,
            ctypes.c_long,
            ctypes.POINTER(wintypes.RECT),
        )(pelem, ctypes.byref(rc))
        if hr_r != 0:
            return None

        ct = ctypes.c_int(0)
        _vcall(pelem, _SLOT_ELEM_CURRENT_CONTROL_TYPE, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
            pelem, ctypes.byref(ct)
        )
        pid = ctypes.c_int(0)
        _vcall(pelem, _SLOT_ELEM_CURRENT_PROCESS_ID, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
            pelem, ctypes.byref(pid)
        )
        is_en = wintypes.BOOL(1)
        _vcall(pelem, _SLOT_ELEM_CURRENT_IS_ENABLED, ctypes.c_long, ctypes.POINTER(wintypes.BOOL))(
            pelem, ctypes.byref(is_en)
        )
        is_off = wintypes.BOOL(0)
        _vcall(pelem, _SLOT_ELEM_CURRENT_IS_OFFSCREEN, ctypes.c_long, ctypes.POINTER(wintypes.BOOL))(
            pelem, ctypes.byref(is_off)
        )
        is_pwd = wintypes.BOOL(0)
        _vcall(pelem, _SLOT_ELEM_CURRENT_IS_PASSWORD, ctypes.c_long, ctypes.POINTER(wintypes.BOOL))(
            pelem, ctypes.byref(is_pwd)
        )
        has_focus = wintypes.BOOL(1)
        _vcall(pelem, _SLOT_ELEM_CURRENT_HAS_KB_FOCUS, ctypes.c_long, ctypes.POINTER(wintypes.BOOL))(
            pelem, ctypes.byref(has_focus)
        )

        # Quick bail-out for obvious non-text UI elements before fetching strings/patterns
        ct_val = int(ct.value)
        if not bool(is_en.value) or bool(is_off.value) or ct_val in _UIA_NON_TEXT_CONTROL_TYPES:
            return _UIAFocusInfo(
                rect=(int(rc.left), int(rc.top), int(rc.right), int(rc.bottom)),
                control_type=ct_val,
                process_id=int(pid.value),
                is_enabled=bool(is_en.value),
                is_offscreen=bool(is_off.value),
                is_password=bool(is_pwd.value),
                has_kb_focus=bool(has_focus.value),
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

        cls_name = _read_bstr_prop(pelem, _SLOT_ELEM_CURRENT_CLASS_NAME)
        aria_role = _read_bstr_prop(pelem, _SLOT_ELEM_CURRENT_ARIA_ROLE).strip().lower()
        aria_props = _read_bstr_prop(pelem, _SLOT_ELEM_CURRENT_ARIA_PROPS).strip().lower()

        get_pat_fn = _vcall(
            pelem,
            _SLOT_ELEM_GET_CURRENT_PATTERN_AS,
            ctypes.c_long,
            ctypes.c_int,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_void_p),
        )

        # ValuePattern -> IsReadOnly
        has_val = False
        val_ro: bool | None = None
        pval = ctypes.c_void_p()
        if get_pat_fn(pelem, _UIA_VALUE_PATTERN_ID, ctypes.byref(iid_val), ctypes.byref(pval)) == 0 and pval.value:
            has_val = True
            try:
                ro = wintypes.BOOL(0)
                if (
                    _vcall(pval, _SLOT_VAL_CURRENT_IS_READONLY, ctypes.c_long, ctypes.POINTER(wintypes.BOOL))(
                        pval, ctypes.byref(ro)
                    )
                    == 0
                ):
                    val_ro = bool(ro.value)
            finally:
                _com_release(pval)

        # TextEditPattern availability (strong signal for editable fields in Chromium/Electron/Win11 Notepad)
        has_text_edit = False
        pte = ctypes.c_void_p()
        if (
            get_pat_fn(pelem, _UIA_TEXT_EDIT_PATTERN_ID, ctypes.byref(iid_text_edit), ctypes.byref(pte)) == 0
            and pte.value
        ):
            has_text_edit = True
            _com_release(pte)

        # TextPattern2 -> GetCaretRange (gives exact caret coordinates even in Chrome/Electron/Orca!)
        caret_active = False
        caret_rect: tuple[int, int, int, int] | None = None
        range_ro: bool | None = None

        ptp2 = ctypes.c_void_p()
        if (
            get_pat_fn(pelem, _UIA_TEXT_PATTERN2_ID, ctypes.byref(iid_text2), ctypes.byref(ptp2)) == 0
            and ptp2.value
        ):
            try:
                is_act = wintypes.BOOL(0)
                prng = ctypes.c_void_p()
                hr_c = _vcall(
                    ptp2,
                    _SLOT_TEXT2_GET_CARET_RANGE,
                    ctypes.c_long,
                    ctypes.POINTER(wintypes.BOOL),
                    ctypes.POINTER(ctypes.c_void_p),
                )(ptp2, ctypes.byref(is_act), ctypes.byref(prng))
                caret_active = bool(is_act.value)
                if hr_c == 0 and prng.value:
                    try:
                        caret_rect, range_ro = _extract_range_caret_and_readonly(prng)
                    finally:
                        _com_release(prng)
            finally:
                _com_release(ptp2)

        # Fallback TextPattern::GetSelection if TextPattern2 didn't yield caret rect or readonly state
        if caret_rect is None or range_ro is None:
            ptp = ctypes.c_void_p()
            if (
                get_pat_fn(pelem, _UIA_TEXT_PATTERN_ID, ctypes.byref(iid_text), ctypes.byref(ptp)) == 0
                and ptp.value
            ):
                try:
                    parr = ctypes.c_void_p()
                    if (
                        _vcall(
                            ptp,
                            _SLOT_TEXT_GET_SELECTION,
                            ctypes.c_long,
                            ctypes.POINTER(ctypes.c_void_p),
                        )(ptp, ctypes.byref(parr))
                        == 0
                        and parr.value
                    ):
                        try:
                            arr_len = ctypes.c_int(0)
                            _vcall(
                                parr,
                                _SLOT_RANGE_ARR_LENGTH,
                                ctypes.c_long,
                                ctypes.POINTER(ctypes.c_int),
                            )(parr, ctypes.byref(arr_len))
                            if arr_len.value > 0:
                                prng = ctypes.c_void_p()
                                if (
                                    _vcall(
                                        parr,
                                        _SLOT_RANGE_ARR_GET_ELEMENT,
                                        ctypes.c_long,
                                        ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_void_p),
                                    )(parr, 0, ctypes.byref(prng))
                                    == 0
                                    and prng.value
                                ):
                                    try:
                                        sel_rect, sel_ro = _extract_range_caret_and_readonly(prng)
                                        if caret_rect is None and sel_rect is not None:
                                            caret_rect = sel_rect
                                        if range_ro is None and sel_ro is not None:
                                            range_ro = sel_ro
                                    finally:
                                        _com_release(prng)
                        finally:
                            _com_release(parr)
                finally:
                    _com_release(ptp)

        return _UIAFocusInfo(
            rect=(int(rc.left), int(rc.top), int(rc.right), int(rc.bottom)),
            control_type=ct_val,
            process_id=int(pid.value),
            is_enabled=bool(is_en.value),
            is_offscreen=bool(is_off.value),
            is_password=bool(is_pwd.value),
            has_kb_focus=bool(has_focus.value),
            class_name=cls_name,
            aria_role=aria_role,
            aria_properties=aria_props,
            has_value_pattern=has_val,
            value_is_readonly=val_ro,
            has_text_edit_pattern=has_text_edit,
            caret_active=caret_active,
            caret_rect=caret_rect,
            text_range_readonly=range_ro,
        )

    def _run(self) -> None:
        hr_init = _ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        com_inited = hr_init in (0, 1)  # S_OK or S_FALSE
        puia = ctypes.c_void_p()
        try:
            clsid = _GUID.from_str("{FF48DBA4-60EF-4201-AA87-54103EEF594E}")
            iid = _GUID.from_str("{30CBE57D-D9D0-452A-AB13-7AC5AC4825EE}")
            iid_val = _GUID.from_str("{A94CD8B1-0844-4CD6-9D2D-640537AB39E9}")
            iid_text = _GUID.from_str("{32EBA289-3583-42C9-9C59-3B6D9A1E9B6A}")
            iid_text2 = _GUID.from_str("{506A921A-FCC9-409F-B23B-37EB74106872}")
            iid_text_edit = _GUID.from_str("{17E21576-996C-4870-99D9-BFF323380C06}")

            hr = _ole32.CoCreateInstance(
                ctypes.byref(clsid),
                None,
                _CLSCTX_INPROC_SERVER,
                ctypes.byref(iid),
                ctypes.byref(puia),
            )
            if hr != 0 or not puia.value:
                logger.debug("UIAutomation CoCreateInstance 失败: 0x%08X", hr & 0xFFFFFFFF)
                puia = ctypes.c_void_p()

            get_focused_fn = (
                _vcall(
                    puia,
                    _SLOT_UIA_GET_FOCUSED_ELEMENT,
                    ctypes.c_long,
                    ctypes.POINTER(ctypes.c_void_p),
                )
                if puia.value
                else None
            )

            while True:
                item = self._req_queue.get()
                if item is None:
                    break
                kind, ev, out = item
                try:
                    if get_focused_fn is not None and puia.value:
                        pelem = ctypes.c_void_p()
                        hr_f = get_focused_fn(puia, ctypes.byref(pelem))
                        if hr_f == 0 and pelem.value:
                            try:
                                if kind == "editable":
                                    info = self._inspect_editable(
                                        pelem, iid_val, iid_text, iid_text2, iid_text_edit
                                    )
                                    if info is not None:
                                        out.append(info)
                                else:
                                    rc = wintypes.RECT()
                                    hr_r = _vcall(
                                        pelem,
                                        _SLOT_ELEM_CURRENT_BOUNDING_RECT,
                                        ctypes.c_long,
                                        ctypes.POINTER(wintypes.RECT),
                                    )(pelem, ctypes.byref(rc))
                                    ct = ctypes.c_int(0)
                                    _vcall(
                                        pelem,
                                        _SLOT_ELEM_CURRENT_CONTROL_TYPE,
                                        ctypes.c_long,
                                        ctypes.POINTER(ctypes.c_int),
                                    )(pelem, ctypes.byref(ct))
                                    if hr_r == 0:
                                        out.append(
                                            (
                                                (int(rc.left), int(rc.top), int(rc.right), int(rc.bottom)),
                                                int(ct.value),
                                            )
                                        )
                            finally:
                                _com_release(pelem)
                except Exception as exc:
                    logger.debug("UIA GetFocusedElement 异常: %s", exc)
                finally:
                    ev.set()
        finally:
            _com_release(puia)
            if com_inited:
                _ole32.CoUninitialize()

    def query_focused_rect(
        self,
        timeout_sec: float = 0.085,
    ) -> tuple[tuple[int, int, int, int], int] | None:
        if self._stopped:
            return None
        self._ensure_started()
        # Drop any stale queued requests so we never pile up behind a sluggish app
        if self._req_queue.qsize() > 2:
            return None
        ev = threading.Event()
        out: list[Any] = []
        self._req_queue.put(("rect", ev, out))
        if not ev.wait(timeout=max(0.02, float(timeout_sec))):
            logger.debug("UIA 焦点查询超时 (%.0fms)，回退下一级定位", timeout_sec * 1000.0)
            return None
        return out[0] if out else None

    def query_focused_editable(
        self,
        timeout_sec: float = 0.085,
    ) -> _UIAFocusInfo | None:
        if self._stopped:
            return None
        self._ensure_started()
        if self._req_queue.qsize() > 2:
            return None
        ev = threading.Event()
        out: list[Any] = []
        self._req_queue.put(("editable", ev, out))
        if not ev.wait(timeout=max(0.02, float(timeout_sec))):
            return None
        return out[0] if out else None

    def stop(self) -> None:
        self._stopped = True
        try:
            self._req_queue.put_nowait(None)
        except Exception:
            pass


class CaretLocator:
    """Multi-tier active input box / caret locator across multiple high-DPI monitors."""

    def __init__(self, uia_timeout_sec: float = 0.085) -> None:
        self._uia_timeout_sec = max(0.02, float(uia_timeout_sec))
        self._uia = _UIAWorker()

    def stop(self) -> None:
        self._uia.stop()

    @staticmethod
    def _get_foreground_rect(fg_hwnd: int) -> tuple[int, int, int, int] | None:
        if not fg_hwnd:
            return None
        rc = wintypes.RECT()
        if not _user32.GetWindowRect(fg_hwnd, ctypes.byref(rc)):
            return None
        if rc.right <= rc.left + 20 or rc.bottom <= rc.top + 20:
            return None
        return int(rc.left), int(rc.top), int(rc.right), int(rc.bottom)

    @staticmethod
    def _get_cursor_pos() -> tuple[int, int] | None:
        pt = wintypes.POINT()
        if _user32.GetCursorPos(ctypes.byref(pt)):
            return int(pt.x), int(pt.y)
        return None

    @staticmethod
    def _get_gui_thread_info(fg_hwnd: int) -> tuple[_GUITHREADINFO | None, int]:
        if not fg_hwnd:
            return None, 0
        pid = wintypes.DWORD(0)
        tid = _user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(pid))
        if not tid:
            return None, 0
        gui = _GUITHREADINFO()
        gui.cbSize = ctypes.sizeof(_GUITHREADINFO)
        if not _user32.GetGUIThreadInfo(tid, ctypes.byref(gui)):
            return None, int(pid.value)
        return gui, int(pid.value)

    @staticmethod
    def _is_win32_readonly_edit(hwnd: int) -> bool:
        if not hwnd:
            return False
        cls = get_window_class_name(hwnd).lower()
        if any(tok in cls for tok in ("edit", "richedit")):
            style = int(_user32.GetWindowLongW(hwnd, _GWL_STYLE))
            return bool(style & _ES_READONLY)
        return False

    @staticmethod
    def _try_gui_caret(fg_hwnd: int) -> tuple[int, int, int, int] | None:
        gui, _ = CaretLocator._get_gui_thread_info(fg_hwnd)
        if gui is None or not gui.hwndCaret:
            return None
        rc = gui.rcCaret
        # Filter degenerate (0,0,0,0) or empty caret rects reported by non-Win32 apps
        if (rc.left == 0 and rc.top == 0 and rc.right == 0 and rc.bottom == 0) or (
            rc.bottom <= rc.top and rc.right <= rc.left
        ):
            return None

        p1 = wintypes.POINT(rc.left, rc.top)
        p2 = wintypes.POINT(rc.right, rc.bottom)
        if not _user32.ClientToScreen(gui.hwndCaret, ctypes.byref(p1)):
            return None
        if not _user32.ClientToScreen(gui.hwndCaret, ctypes.byref(p2)):
            return None

        left = min(int(p1.x), int(p2.x))
        top = min(int(p1.y), int(p2.y))
        right = max(int(p1.x), int(p2.x), left + 2)
        bottom = max(int(p1.y), int(p2.y), top + 16)
        if left == 0 and top == 0 and right <= 2 and bottom <= 16:
            return None
        return left, top, right, bottom

    @staticmethod
    def _is_uia_info_editable(info: _UIAFocusInfo) -> bool:
        """Strictly classify whether a focused UIA element is an editable text input control."""
        if not info.is_enabled or info.is_offscreen or info.is_password:
            return False
        if info.control_type in _UIA_NON_TEXT_CONTROL_TYPES:
            return False
        if info.has_value_pattern and info.value_is_readonly is True:
            return False
        if "readonly=true" in info.aria_properties:
            return False
        if info.text_range_readonly is True:
            return False

        # Positive classification
        ct = info.control_type
        role = info.aria_role
        cls_low = info.class_name.lower()

        if ct == 50004:  # Edit
            return True
        if role in ("textbox", "searchbox"):
            return True
        if role == "combobox" and (
            info.has_text_edit_pattern
            or (info.has_value_pattern and info.value_is_readonly is False)
            or info.caret_active
        ):
            return True
        if ct == 50003:  # ComboBox (only editable comboboxes, e.g. browser Omnibox)
            return (
                info.has_text_edit_pattern
                or (info.has_value_pattern and info.value_is_readonly is False)
                or info.caret_active
            )
        if ct == 50030:  # Document (Win11 Notepad, Word, contenteditable, Electron/Orca editors)
            if info.has_text_edit_pattern:
                return True
            if info.has_value_pattern and info.value_is_readonly is False:
                return True
            if info.caret_active and info.text_range_readonly is not True:
                return True
            if any(tok in cls_low for tok in ("richedit", "scintilla", "qplaintextedit", "qtextedit")):
                return True
            return False

        # Custom / Group / Pane / Text: accept ONLY with explicit editor/caret proof
        if ct in (50020, 50025, 50026, 50033):
            if info.has_text_edit_pattern:
                return True
            if info.caret_active and info.text_range_readonly is False:
                return True
            if info.caret_active and info.caret_rect is not None and info.text_range_readonly is not True:
                return True
        return False

    @staticmethod
    def _is_valid_editable_rect(rect: tuple[int, int, int, int]) -> bool:
        l, t, r, b = rect
        w = r - l
        h = b - t
        if w < 6 or h < 6:
            return False
        if l == 0 and t == 0 and r == 0 and b == 0:
            return False
        if abs(l) > 30000 or abs(t) > 30000 or w > 6000 or h > 4000:
            return False
        return True

    def detect_editable_focus(
        self,
        *,
        exclude_hwnds: set[int] | frozenset[int] | None = None,
        exclude_pids: set[int] | frozenset[int] | None = None,
    ) -> EditableFocusResult | None:
        """Strictly detect whether the active foreground focus is an editable text input.

        Returns an `EditableFocusResult` with exact caret or input-box coordinates and target
        monitor work area, or `None` when the user is on the desktop, viewing images/media,
        reading a non-editable webpage, or otherwise not in a text input field.
        """
        fg_hwnd = int(_user32.GetForegroundWindow() or 0)
        if not fg_hwnd:
            return None
        if exclude_hwnds and fg_hwnd in exclude_hwnds:
            return None
        if not _user32.IsWindowVisible(fg_hwnd) or _user32.IsIconic(fg_hwnd):
            return None

        fg_cls = get_window_class_name(fg_hwnd)
        if fg_cls in _NON_INPUT_FG_CLASSES:
            return None

        gui, fg_pid = self._get_gui_thread_info(fg_hwnd)
        if exclude_pids and fg_pid in exclude_pids:
            return None

        fg_rect = self._get_foreground_rect(fg_hwnd)
        focus_hwnd = int(gui.hwndFocus) if (gui is not None and gui.hwndFocus) else 0

        # Tier 1: Native Win32 Caret via GetGUIThreadInfo
        if gui is not None and gui.hwndCaret:
            caret_hwnd = int(gui.hwndCaret)
            if not self._is_win32_readonly_edit(caret_hwnd) and not self._is_win32_readonly_edit(focus_hwnd):
                caret_rect = self._try_gui_caret(fg_hwnd)
                if caret_rect is not None:
                    # Reject stale phantom carets lying far outside the foreground window
                    valid_in_fg = True
                    if fg_rect is not None:
                        fl, ft, fr, fb = fg_rect
                        if (
                            caret_rect[2] < fl - 40
                            or caret_rect[0] > fr + 40
                            or caret_rect[3] < ft - 40
                            or caret_rect[1] > fb + 40
                        ):
                            valid_in_fg = False
                    if valid_in_fg:
                        ctrl_rect = self._get_foreground_rect(focus_hwnd or caret_hwnd)
                        cx = (caret_rect[0] + caret_rect[2]) // 2
                        cy = (caret_rect[1] + caret_rect[3]) // 2
                        work = get_monitor_work_area_for_point(cx, cy)
                        return EditableFocusResult(
                            anchor_rect=caret_rect,
                            anchor_kind="caret",
                            control_rect=ctrl_rect,
                            work_area=work,
                            fg_hwnd=fg_hwnd,
                            focus_hwnd=focus_hwnd or caret_hwnd,
                            process_id=fg_pid,
                            source="gui_caret",
                        )

        # Tier 2: UIAutomation strict editable check + TextPattern2 caret range
        info = self._uia.query_focused_editable(timeout_sec=self._uia_timeout_sec)
        if info is not None:
            if exclude_pids and info.process_id in exclude_pids:
                return None
            if self._is_uia_info_editable(info):
                elem_rect = info.rect if self._is_valid_editable_rect(info.rect) else None
                caret_rect = info.caret_rect
                # Sanity-check caret rect against element rect when both exist
                if caret_rect is not None and elem_rect is not None:
                    el, et, er, eb = elem_rect
                    if (
                        caret_rect[2] < el - 80
                        or caret_rect[0] > er + 80
                        or caret_rect[3] < et - 80
                        or caret_rect[1] > eb + 80
                    ):
                        caret_rect = None

                if caret_rect is not None:
                    cx = (caret_rect[0] + caret_rect[2]) // 2
                    cy = (caret_rect[1] + caret_rect[3]) // 2
                    work = get_monitor_work_area_for_point(cx, cy)
                    return EditableFocusResult(
                        anchor_rect=caret_rect,
                        anchor_kind="uia_caret",
                        control_rect=elem_rect,
                        work_area=work,
                        fg_hwnd=fg_hwnd,
                        focus_hwnd=focus_hwnd,
                        process_id=info.process_id or fg_pid,
                        source="uia_caret",
                    )

                if elem_rect is not None:
                    cx = (elem_rect[0] + elem_rect[2]) // 2
                    cy = (elem_rect[1] + elem_rect[3]) // 2
                    work = get_monitor_work_area_for_point(cx, cy)
                    return EditableFocusResult(
                        anchor_rect=elem_rect,
                        anchor_kind="uia_edit",
                        control_rect=elem_rect,
                        work_area=work,
                        fg_hwnd=fg_hwnd,
                        focus_hwnd=focus_hwnd,
                        process_id=info.process_id or fg_pid,
                        source=f"uia_ct{info.control_type}",
                    )

        # Tier 3: Native Win32 editable class fallback (when caret momentarily absent)
        if focus_hwnd and not self._is_win32_readonly_edit(focus_hwnd):
            focus_cls = get_window_class_name(focus_hwnd).lower()
            if any(tok in focus_cls for tok in _WIN32_EDIT_CLASS_TOKENS):
                ctrl_rect = self._get_foreground_rect(focus_hwnd)
                if ctrl_rect is not None:
                    cx = (ctrl_rect[0] + ctrl_rect[2]) // 2
                    cy = (ctrl_rect[1] + ctrl_rect[3]) // 2
                    work = get_monitor_work_area_for_point(cx, cy)
                    return EditableFocusResult(
                        anchor_rect=ctrl_rect,
                        anchor_kind="win32_edit",
                        control_rect=ctrl_rect,
                        work_area=work,
                        fg_hwnd=fg_hwnd,
                        focus_hwnd=focus_hwnd,
                        process_id=fg_pid,
                        source=f"win32_{focus_cls}",
                    )

        return None

    @staticmethod
    def _is_usable_uia_rect(
        rect: tuple[int, int, int, int],
        control_type: int,
        fg_rect: tuple[int, int, int, int] | None,
    ) -> bool:
        left, top, right, bottom = rect
        w = right - left
        h = bottom - top
        if w < 6 or h < 6:
            return False
        if left == 0 and top == 0 and right == 0 and bottom == 0:
            return False
        # Reject absurd off-screen sentinel coordinates
        if abs(left) > 30000 or abs(top) > 30000 or w > 6000 or h > 4000:
            return False
        # Reject huge whole-window containers (e.g. Electron root pane / browser viewport)
        if fg_rect is not None:
            fg_h = max(1, fg_rect[3] - fg_rect[1])
            fg_w = max(1, fg_rect[2] - fg_rect[0])
            if control_type not in _UIA_TEXT_CONTROL_TYPES and h > 360:
                return False
            if h > fg_h * 0.78 and w > fg_w * 0.78:
                return False
        elif h > 450 and control_type not in _UIA_TEXT_CONTROL_TYPES:
            return False
        return True

    def locate(self) -> AnchorResult:
        """Locate the best screen anchor rect & target monitor work area for the HUD."""
        fg_hwnd = int(_user32.GetForegroundWindow() or 0)
        fg_rect = self._get_foreground_rect(fg_hwnd)
        cursor_pt = self._get_cursor_pos()

        # Tier 1: Native Win32 Caret (GetGUIThreadInfo)
        caret_rect = self._try_gui_caret(fg_hwnd)
        if caret_rect is not None:
            gui, _ = self._get_gui_thread_info(fg_hwnd)
            focus_hwnd = int(gui.hwndFocus or gui.hwndCaret) if gui is not None else 0
            ctrl_rect = self._get_foreground_rect(focus_hwnd) if focus_hwnd else None
            cx = (caret_rect[0] + caret_rect[2]) // 2
            cy = (caret_rect[1] + caret_rect[3]) // 2
            work = get_monitor_work_area_for_point(cx, cy)
            return AnchorResult(
                rect=caret_rect,
                source="caret",
                work_area=work,
                prefer_mode="above",
                control_rect=ctrl_rect,
            )

        # Tier 2: UIAutomation focused element (Orca / Electron / Chrome / WeChat / VS Code)
        uia_res = self._uia.query_focused_rect(timeout_sec=self._uia_timeout_sec)
        if uia_res is not None:
            uia_rect, control_type = uia_res
            if self._is_usable_uia_rect(uia_rect, control_type, fg_rect):
                left, top, right, bottom = uia_rect
                # For very tall multi-line text areas (e.g. full-screen editor), anchor near
                # cursor if cursor is inside the text box, else anchor near bottom of the box.
                if (bottom - top) > 260:
                    if (
                        cursor_pt is not None
                        and left <= cursor_pt[0] <= right
                        and top <= cursor_pt[1] <= bottom
                    ):
                        cx, cy = cursor_pt
                        work = get_monitor_work_area_for_point(cx, cy)
                        return AnchorResult(
                            rect=(cx - 12, cy - 12, cx + 12, cy + 12),
                            source="uia_cursor",
                            work_area=work,
                            prefer_mode="above",
                            control_rect=uia_rect,
                        )
                    # Anchor at bottom band of the tall editor
                    cx = (left + right) // 2
                    work = get_monitor_work_area_for_point(cx, bottom - 24)
                    return AnchorResult(
                        rect=(left, top, right, bottom),
                        source="uia_tall_bottom",
                        work_area=work,
                        prefer_mode="bottom",
                        control_rect=uia_rect,
                    )

                cx = (left + right) // 2
                cy = (top + bottom) // 2
                work = get_monitor_work_area_for_point(cx, cy)
                return AnchorResult(
                    rect=uia_rect,
                    source="uia",
                    work_area=work,
                    prefer_mode="above",
                    control_rect=uia_rect,
                )

        # Tier 3: Foreground window + mouse cursor fallback (strictly multi-monitor aware!)
        if fg_rect is not None:
            fl, ft, fr, fb = fg_rect
            if cursor_pt is not None and fl <= cursor_pt[0] <= fr and ft <= cursor_pt[1] <= fb:
                cx, cy = cursor_pt
                work = get_monitor_work_area_for_point(cx, cy)
                return AnchorResult(
                    rect=(cx - 10, cy - 16, cx + 10, cy + 16),
                    source="cursor",
                    work_area=work,
                    prefer_mode="above",
                )
            cx = (fl + fr) // 2
            cy = (ft + fb) // 2
            work = get_monitor_work_area_for_point(cx, cy)
            return AnchorResult(
                rect=fg_rect,
                source="window_bottom",
                work_area=work,
                prefer_mode="bottom",
            )

        # Final fallback: monitor where mouse cursor sits
        if cursor_pt is not None:
            work = get_monitor_work_area_for_point(cursor_pt[0], cursor_pt[1])
        else:
            work = get_monitor_work_area_for_point(0, 0)
        return AnchorResult(
            rect=work,
            source="primary_bottom",
            work_area=work,
            prefer_mode="bottom",
        )
