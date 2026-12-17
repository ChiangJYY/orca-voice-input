"""Non-activating multi-mode floating voice widget (pure Win32 layered window + Pillow).

Supports 6 switchable floating forms (hot-reloaded in real time, zero focus stealing):
1. `follow_caret`: Compact orb following the active text caret/input box (with X/Y offset tuning).
2. `cursor_follow`: Identical orb visuals to Mode 1 (`follow_caret`), aligned vertically centered and
   slightly to the right of the active text caret (preferred, stable & clickable) or gracefully
   tracking the mouse pointer's center-right offset when no caret is available
   (configurable between `caret_first` and `mouse_always`).
3. `free_orb`: Freely draggable floating orb anywhere across monitors (persists coordinates + soft edge snap).
4. `dynamic_island`: Top/bottom-centered Dynamic Island capsule that dynamically expands while recording
   to display status, timer, real-time audio waveform bars, and live subtitle preview.
5. `edge_dock`: Left/right screen-edge docked ear-tab (half-hidden when idle, slides out on hover or recording,
   vertically draggable along the edge).
6. `stealth`: Minimal stealth mode (completely hidden when idle; optional ultra-slim floating status bar while
   recording, or pure tray-only).

Win32 Focus Guarantee:
- Strictly enforces `WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED`
  (clears `WS_EX_APPWINDOW`) and handles `WM_MOUSEACTIVATE` -> `MA_NOACTIVATE` (3) so clicking,
  hovering, or dragging the floating widget NEVER steals foreground window focus or disrupts the caret.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import queue
import threading
import time
from ctypes import wintypes
from functools import lru_cache
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .caret_locator import (
    AnchorResult,
    CaretLocator,
    EditableFocusResult,
    compute_floating_mic_pos,
    enable_dpi_awareness,
    get_dpi_scale_for_point,
    get_monitor_work_area_for_point,
)
from .config import (
    clamp_cursor_follow_offset_x,
    clamp_cursor_follow_offset_y,
    normalize_cursor_follow_target,
    normalize_edge_dock_side,
    normalize_floating_mode,
    normalize_island_position,
    normalize_visibility_mode,
)
from .tray import AppState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Win32 Constants & x64-safe Types
# ---------------------------------------------------------------------------

_LRESULT = ctypes.c_ssize_t
_WPARAM = ctypes.c_size_t
_LPARAM = ctypes.c_ssize_t
_HCURSOR = wintypes.HANDLE
_WNDPROC = ctypes.WINFUNCTYPE(_LRESULT, wintypes.HWND, wintypes.UINT, _WPARAM, _LPARAM)

_WS_POPUP = 0x80000000
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_APPWINDOW = 0x00040000
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000

_REQUIRED_EX_STYLE = _WS_EX_NOACTIVATE | _WS_EX_TOPMOST | _WS_EX_TOOLWINDOW | _WS_EX_LAYERED

_GWL_EXSTYLE = -20
_HWND_TOPMOST = wintypes.HWND(-1)

_SW_HIDE = 0
_SW_SHOWNOACTIVATE = 4

_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020
_SWP_SHOWWINDOW = 0x0040

_WM_DESTROY = 0x0002
_WM_SETCURSOR = 0x0020
_WM_MOUSEACTIVATE = 0x0021
_WM_NCHITTEST = 0x0084
_WM_NCACTIVATE = 0x0086
_WM_TIMER = 0x0113
_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_RBUTTONUP = 0x0205
_WM_MOUSELEAVE = 0x02A3
_WM_APP_WAKE = 0x8001

_MA_NOACTIVATE = 3
_HTCLIENT = 1
_TME_LEAVE = 0x00000002

_IDC_ARROW = 32512
_IDC_HAND = 32649
_IDC_SIZEALL = 32646
_VK_LBUTTON = 0x01

_AC_SRC_OVER = 0x00
_AC_SRC_ALPHA = 0x01
_ULW_ALPHA = 0x00000002
_DIB_RGB_COLORS = 0
_BI_RGB = 0

_ANIM_TIMER_ID = 1
_DRAG_TIMER_ID = 2
_CURSOR_FOLLOW_TIMER_ID = 3


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", _HCURSOR),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


class _TRACKMOUSEEVENT(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("hwndTrack", wintypes.HWND),
        ("dwHoverTime", wintypes.DWORD),
    ]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", _WPARAM),
        ("lParam", _LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


_user32 = ctypes.WinDLL("user32", use_last_error=True)
_gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
_GetWindowLongPtr = _user32.GetWindowLongPtrW if _is_64 else _user32.GetWindowLongW
_SetWindowLongPtr = _user32.SetWindowLongPtrW if _is_64 else _user32.SetWindowLongW

_GetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int]
_GetWindowLongPtr.restype = ctypes.c_ssize_t
_SetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
_SetWindowLongPtr.restype = ctypes.c_ssize_t

_kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
_kernel32.GetModuleHandleW.restype = wintypes.HMODULE

_user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
_user32.RegisterClassExW.restype = wintypes.ATOM
_user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
_user32.UnregisterClassW.restype = wintypes.BOOL
_user32.CreateWindowExW.argtypes = [
    wintypes.DWORD,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
    wintypes.DWORD,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.HWND,
    wintypes.HMENU,
    wintypes.HINSTANCE,
    ctypes.c_void_p,
]
_user32.CreateWindowExW.restype = wintypes.HWND
_user32.DestroyWindow.argtypes = [wintypes.HWND]
_user32.DestroyWindow.restype = wintypes.BOOL
_user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, _WPARAM, _LPARAM]
_user32.DefWindowProcW.restype = _LRESULT
_user32.GetMessageW.argtypes = [ctypes.POINTER(_MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
_user32.GetMessageW.restype = wintypes.BOOL
_user32.TranslateMessage.argtypes = [ctypes.POINTER(_MSG)]
_user32.TranslateMessage.restype = wintypes.BOOL
_user32.DispatchMessageW.argtypes = [ctypes.POINTER(_MSG)]
_user32.DispatchMessageW.restype = _LRESULT
_user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, _WPARAM, _LPARAM]
_user32.PostMessageW.restype = wintypes.BOOL
_user32.PostQuitMessage.argtypes = [ctypes.c_int]
_user32.PostQuitMessage.restype = None
_user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.ShowWindow.restype = wintypes.BOOL
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.IsWindowVisible.restype = wintypes.BOOL
_user32.SetWindowPos.argtypes = [
    wintypes.HWND,
    wintypes.HWND,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.UINT,
]
_user32.SetWindowPos.restype = wintypes.BOOL
_user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p]
_user32.SetTimer.restype = ctypes.c_size_t
_user32.KillTimer.argtypes = [wintypes.HWND, ctypes.c_size_t]
_user32.KillTimer.restype = wintypes.BOOL
_user32.TrackMouseEvent.argtypes = [ctypes.POINTER(_TRACKMOUSEEVENT)]
_user32.TrackMouseEvent.restype = wintypes.BOOL
_user32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
_user32.LoadCursorW.restype = _HCURSOR
_user32.SetCursor.argtypes = [_HCURSOR]
_user32.SetCursor.restype = _HCURSOR
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
_user32.GetWindowRect.restype = wintypes.BOOL
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.GetCursorPos.restype = wintypes.BOOL
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.GetDC.argtypes = [wintypes.HWND]
_user32.GetDC.restype = wintypes.HDC
_user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
_user32.ReleaseDC.restype = ctypes.c_int
_user32.UpdateLayeredWindow.argtypes = [
    wintypes.HWND,
    wintypes.HDC,
    ctypes.POINTER(wintypes.POINT),
    ctypes.POINTER(wintypes.SIZE),
    wintypes.HDC,
    ctypes.POINTER(wintypes.POINT),
    wintypes.COLORREF,
    ctypes.POINTER(_BLENDFUNCTION),
    wintypes.DWORD,
]
_user32.UpdateLayeredWindow.restype = wintypes.BOOL

_gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
_gdi32.CreateCompatibleDC.restype = wintypes.HDC
_gdi32.DeleteDC.argtypes = [wintypes.HDC]
_gdi32.DeleteDC.restype = wintypes.BOOL
_gdi32.CreateDIBSection.argtypes = [
    wintypes.HDC,
    ctypes.POINTER(_BITMAPINFO),
    wintypes.UINT,
    ctypes.POINTER(ctypes.c_void_p),
    wintypes.HANDLE,
    wintypes.DWORD,
]
_gdi32.CreateDIBSection.restype = wintypes.HBITMAP
_gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
_gdi32.SelectObject.restype = wintypes.HGDIOBJ
_gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
_gdi32.DeleteObject.restype = wintypes.BOOL


# ---------------------------------------------------------------------------
# Pure Geometry Helpers (Multi-Monitor & Edge-Snapping Safe)
# ---------------------------------------------------------------------------


def compute_free_orb_pos(
    pos_x: int | None,
    pos_y: int | None,
    work_area: tuple[int, int, int, int],
    w: int,
    h: int,
    *,
    snap_edges: bool = True,
    snap_dist: int = 28,
    margin: int = 10,
) -> tuple[int, int]:
    """Compute clamped (and optionally edge-snapped) top-left position for free-floating orb."""
    m_left, m_top, m_right, m_bottom = work_area
    min_x = m_left + margin
    max_x = max(min_x, m_right - w - margin)
    min_y = m_top + margin
    max_y = max(min_y, m_bottom - h - margin)

    if pos_x is None or pos_y is None:
        x = m_right - w - 44
        y = m_bottom - h - 96
    else:
        x = int(pos_x)
        y = int(pos_y)

    x = max(min_x, min(max_x, x))
    y = max(min_y, min(max_y, y))

    if snap_edges:
        if x - min_x <= snap_dist:
            x = min_x
        elif max_x - x <= snap_dist:
            x = max_x
        if y - min_y <= snap_dist:
            y = min_y
        elif max_y - y <= snap_dist:
            y = max_y

    return int(x), int(y)


def compute_dynamic_island_pos(
    work_area: tuple[int, int, int, int],
    w: int,
    h: int,
    *,
    position: str = "top",
    margin_y: int = 12,
) -> tuple[int, int]:
    """Compute centered top or bottom position for the Dynamic Island capsule."""
    m_left, m_top, m_right, m_bottom = work_area
    x = m_left + (m_right - m_left - w) // 2
    x = max(m_left + 8, min(max(m_left + 8, m_right - w - 8), x))
    if normalize_island_position(position) == "bottom":
        y = m_bottom - h - margin_y
    else:
        y = m_top + margin_y
    y = max(m_top + 4, min(max(m_top + 4, m_bottom - h - 4), y))
    return int(x), int(y)


def compute_edge_dock_pos(
    work_area: tuple[int, int, int, int],
    w: int,
    h: int,
    *,
    side: str = "right",
    y_ratio: float = 0.48,
    margin_y: int = 12,
) -> tuple[int, int]:
    """Compute flush left-edge or right-edge docked ear-tab position."""
    m_left, m_top, m_right, m_bottom = work_area
    ratio = max(0.08, min(0.92, float(y_ratio)))
    x = m_left if normalize_edge_dock_side(side) == "left" else (m_right - w)
    avail_h = max(1, (m_bottom - m_top) - h - margin_y * 2)
    y = m_top + margin_y + int(round(avail_h * ratio))
    y = max(m_top + margin_y, min(max(m_top + margin_y, m_bottom - h - margin_y), y))
    return int(x), int(y)


def compute_stealth_bar_pos(
    work_area: tuple[int, int, int, int],
    w: int,
    h: int,
    *,
    margin_y: int = 14,
) -> tuple[int, int]:
    """Compute top-center position for the ultra-slim stealth recording bar."""
    return compute_dynamic_island_pos(work_area, w, h, position="top", margin_y=margin_y)


def compute_cursor_badge_pos(
    caret_rect: tuple[int, int, int, int] | None,
    cursor_pt: tuple[int, int] | None,
    work_area: tuple[int, int, int, int],
    w: int,
    h: int,
    *,
    offset_x: int = 0,
    offset_y: int = 0,
    caret_gap_x: int = 10,
    mouse_gap_x: int = 18,
    margin: int = 6,
    pointer_safe_pad: int = 6,
) -> tuple[int, int, str]:
    """Compute vertically centered, offset-adjustable orb position beside caret or mouse pointer.

    - Both caret and mouse modes align the icon's vertical center with the caret/cursor midline
      and place the icon slightly to the right by default, plus user-configured `(offset_x, offset_y)`
      so the user can pull it closer, move it farther away, shift it to the left side, or tune Y.
    - Near the monitor right edge: flips cleanly to the left when the caret/pointer itself cannot
      fit the right-side orb without overlapping, or clamps smoothly to the right margin when only
      a large positive `offset_x` extends past the edge.
    - In mouse mode, enforces deterministic non-overlapping clearance (`pointer_safe_pad`) around
      the pointer tip so negative horizontal offsets or edge clamping never let the pointer rest
      on top of the orb and trigger jitter or blocked clicks.

    Returns `(x, y, anchor_kind)` where `anchor_kind` is `"caret"` or `"mouse"`.
    """
    m_left, m_top, m_right, m_bottom = work_area
    min_x = m_left + margin
    max_x = max(min_x, m_right - w - margin)
    min_y = m_top + margin
    max_y = max(min_y, m_bottom - h - margin)
    ox = int(offset_x)
    oy = int(offset_y)

    if caret_rect is not None:
        a_left, a_top, a_right, a_bottom = caret_rect
        caret_cy = (int(a_top) + int(a_bottom)) / 2.0
        x = int(a_right) + int(caret_gap_x) + ox
        y = int(round(caret_cy - h / 2.0)) + oy
        if x + w > m_right - margin:
            if int(a_right) + int(caret_gap_x) + w > m_right - margin or max_x < int(a_right) + 2:
                x_left = int(a_left) - int(caret_gap_x) - w - max(0, ox)
                if x_left < min_x:
                    x_left = int(a_left) - int(caret_gap_x) - w
                if x_left >= min_x:
                    x = x_left
        return max(min_x, min(max_x, int(x))), max(min_y, min(max_y, int(y))), "caret"

    if cursor_pt is not None:
        px, py = int(cursor_pt[0]), int(cursor_pt[1])
        # Vertically center on pointer midline with safe positive horizontal clearance + user offset.
        raw_x = px + int(mouse_gap_x) + ox
        raw_y = int(round(py - h / 2.0)) + oy
        x = raw_x
        y = raw_y
        pad = max(2, int(pointer_safe_pad))

        if x + w > m_right - margin:
            if px + int(mouse_gap_x) + w > m_right - margin or max_x < px + pad + 1:
                x_left = px - int(mouse_gap_x) - w - max(0, ox)
                if x_left < min_x:
                    x_left = px - int(mouse_gap_x) - w
                if x_left >= min_x:
                    x = x_left

        x = max(min_x, min(max_x, int(x)))
        y = max(min_y, min(max_y, int(y)))

        # Anti-overlap protection: never let the mouse pointer tip land inside/on the orb
        # due to negative horizontal offset or screen-edge clamping.
        if (x - pad) <= px <= (x + w + pad) and (y - pad) <= py <= (y + h + pad):
            raw_cx = raw_x + w / 2.0
            x_right = px + pad + 1
            x_left = px - w - pad - 1
            if raw_cx < px:
                if x_left >= min_x:
                    x = x_left
                elif x_right <= max_x:
                    x = x_right
            else:
                if x_right <= max_x:
                    x = x_right
                elif x_left >= min_x:
                    x = x_left
            if (x - pad) <= px <= (x + w + pad) and (y - pad) <= py <= (y + h + pad):
                y_below = py + pad + 1
                y_above = py - h - pad - 1
                if y_below <= max_y:
                    y = y_below
                elif y_above >= min_y:
                    y = y_above

        return max(min_x, min(max_x, int(x))), max(min_y, min(max_y, int(y))), "mouse"

    fx, fy = compute_free_orb_pos(None, None, work_area, w, h, snap_edges=False)
    return fx, fy, "mouse"


# ---------------------------------------------------------------------------
# Font & RGBA -> Premultiplied BGRA Utilities
# ---------------------------------------------------------------------------


@lru_cache(maxsize=24)
def _load_ui_font(px_size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px = max(10, int(px_size))
    win_dir = os.environ.get("WINDIR", r"C:\Windows")
    candidates = (
        [
            os.path.join(win_dir, "Fonts", "msyhbd.ttc"),
            os.path.join(win_dir, "Fonts", "msyh.ttc"),
            os.path.join(win_dir, "Fonts", "simhei.ttf"),
            os.path.join(win_dir, "Fonts", "segoeui.ttf"),
        ]
        if bold
        else [
            os.path.join(win_dir, "Fonts", "msyh.ttc"),
            os.path.join(win_dir, "Fonts", "simhei.ttf"),
            os.path.join(win_dir, "Fonts", "segoeui.ttf"),
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=px)
            except Exception:
                continue
    return ImageFont.load_default()


def _blend_rgba_over(
    fg: tuple[int, int, int, int],
    bg: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Alpha-blend `fg` over `bg` while preserving high solid alpha (prevents Win32 layered hit-test holes)."""
    fa = max(0, min(255, int(fg[3]))) / 255.0
    r = int(round(bg[0] * (1.0 - fa) + fg[0] * fa))
    g = int(round(bg[1] * (1.0 - fa) + fg[1] * fa))
    b = int(round(bg[2] * (1.0 - fa) + fg[2] * fa))
    a = max(int(bg[3]), int(fg[3]))
    return (r, g, b, a)


def _rgba_image_to_premul_bgra(img: Image.Image) -> bytes:
    arr = np.asarray(img, dtype=np.uint16)
    a = arr[:, :, 3]
    r = (arr[:, :, 0] * a + 127) // 255
    g = (arr[:, :, 1] * a + 127) // 255
    b = (arr[:, :, 2] * a + 127) // 255
    bgra = np.stack((b, g, r, a), axis=-1).astype(np.uint8)
    return bgra.tobytes()


def _draw_mic_glyph(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int, int],
) -> None:
    cap_w = radius * 0.24
    cap_top = cy - radius * 0.48
    cap_bot = cy + radius * 0.12
    draw.rounded_rectangle(
        (cx - cap_w, cap_top, cx + cap_w, cap_bot),
        radius=max(1, int(round(cap_w))),
        fill=color,
    )
    stroke = max(2, int(round(radius * 0.13)))
    arc_rx = radius * 0.41
    arc_top = cy - radius * 0.24
    arc_bot = cy + radius * 0.32
    draw.arc(
        (cx - arc_rx, arc_top, cx + arc_rx, arc_bot),
        start=0,
        end=180,
        fill=color,
        width=stroke,
    )
    stem_top = arc_bot - stroke * 0.2
    stem_bot = cy + radius * 0.54
    draw.line((cx, stem_top, cx, stem_bot), fill=color, width=stroke)
    base_half = radius * 0.24
    draw.line((cx - base_half, stem_bot, cx + base_half, stem_bot), fill=color, width=stroke)


def _draw_mini_waveform(
    draw: ImageDraw.ImageDraw,
    left: float,
    right: float,
    cy: float,
    max_half_h: float,
    levels: list[float] | None,
    n_bars: int,
    pulse_phase: float,
    color_idle: tuple[int, int, int, int] = (148, 163, 184, 215),
    color_hot: tuple[int, int, int, int] = (251, 113, 133, 250),
) -> None:
    if n_bars <= 0 or right <= left:
        return
    step = (right - left) / float(max(1, n_bars - 1))
    bar_w = max(2, int(round(step * 0.46)))
    min_half_h = max(2.0, max_half_h * 0.16)
    src = list(levels) if levels else []
    for i in range(n_bars):
        if src:
            idx = min(len(src) - 1, int(round(i * (len(src) - 1) / float(max(1, n_bars - 1)))))
            lvl = max(0.0, min(1.0, float(src[idx])))
        else:
            lvl = 0.0
        idle_w = 0.10 + 0.10 * (0.5 + 0.5 * math.sin(pulse_phase * 0.9 + i * 0.55))
        val = max(idle_w, lvl)
        hh = min_half_h + (max_half_h - min_half_h) * val
        bx = left + i * step
        t = max(0.0, min(1.0, (val - 0.15) / 0.65))
        col = (
            int(round(color_idle[0] + (color_hot[0] - color_idle[0]) * t)),
            int(round(color_idle[1] + (color_hot[1] - color_idle[1]) * t)),
            int(round(color_idle[2] + (color_hot[2] - color_idle[2]) * t)),
            int(round(color_idle[3] + (color_hot[3] - color_idle[3]) * t)),
        )
        draw.rounded_rectangle(
            (bx - bar_w / 2.0, cy - hh, bx + bar_w / 2.0, cy + hh),
            radius=max(1, bar_w // 2),
            fill=col,
        )


def _wrap_preview_for_island(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_w: int,
    max_lines: int = 2,
) -> list[str]:
    clean = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    if not clean:
        return []
    lines: list[str] = []
    cur = ""
    for ch in clean:
        cand = cur + ch
        try:
            w = font.getlength(cand)
        except Exception:
            w = len(cand) * 14
        if cur and w > max_w:
            lines.append(cur)
            cur = ch.lstrip()
        else:
            cur = cand
    if cur:
        lines.append(cur)
    if len(lines) <= max_lines:
        return lines
    kept = lines[-max_lines:]
    first = kept[0]
    if not first.startswith("…"):
        while len(first) > 1:
            try:
                w = font.getlength("…" + first)
            except Exception:
                w = (len(first) + 1) * 14
            if w <= max_w:
                break
            first = first[1:]
        kept[0] = "…" + first
    return kept


# ---------------------------------------------------------------------------
# High-DPI Renderers for All 5 Floating Forms
# ---------------------------------------------------------------------------


def render_floating_mic_bgra(
    size_px: int,
    state: AppState,
    *,
    hovered: bool = False,
    pressed: bool = False,
    pulse_phase: float = 0.0,
) -> bytes:
    """Render crisp per-pixel alpha floating mic/stop orb as premultiplied BGRA bytes."""
    size_px = max(28, int(size_px))
    ss = 4
    sw = size_px * ss
    cx = sw / 2.0
    cy = sw / 2.0

    orb_r = sw * 0.355
    img = Image.new("RGBA", (sw, sw), (0, 0, 0, 0))

    # 1. Soft ambient drop shadow
    shadow_layer = Image.new("RGBA", (sw, sw), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)
    s_alpha = 95 if (hovered or state != AppState.IDLE) else 65
    s_off_y = sw * 0.03
    sdraw.ellipse(
        (cx - orb_r, cy - orb_r + s_off_y, cx + orb_r, cy + orb_r + s_off_y),
        fill=(4, 8, 18, s_alpha),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=sw * 0.045))
    img = Image.alpha_composite(img, shadow_layer)

    draw = ImageDraw.Draw(img)

    # 2. Recording outer breathing pulse halo OR hover subtle glow
    if state == AppState.RECORDING:
        pulse = 0.5 + 0.5 * math.sin(pulse_phase)
        halo_r = orb_r + sw * (0.045 + 0.065 * pulse)
        halo_a = int(round(125 - 65 * pulse))
        draw.ellipse(
            (cx - halo_r, cy - halo_r, cx + halo_r, cy + halo_r),
            fill=(244, 63, 94, halo_a),
        )
    elif state == AppState.IDLE and hovered:
        glow_r = orb_r + sw * 0.045
        draw.ellipse(
            (cx - glow_r, cy - glow_r, cx + glow_r, cy + glow_r),
            fill=(59, 130, 246, 72),
        )

    # 3. Main circular orb body & crisp border
    if state == AppState.RECORDING:
        if pressed:
            fill = (190, 28, 56, 252)
            border = (254, 205, 211, 250)
        elif hovered:
            fill = (244, 58, 88, 252)
            border = (255, 228, 230, 245)
        else:
            fill = (225, 38, 68, 242)
            border = (253, 164, 175, 220)
    elif state == AppState.POLISHING:
        fill = (67, 56, 202, 236)
        border = (165, 180, 252, 225)
    else:
        if pressed:
            fill = (37, 99, 235, 245)
            border = (191, 219, 254, 245)
        elif hovered:
            fill = (24, 34, 54, 240)
            border = (96, 165, 250, 240)
        else:
            fill = (18, 24, 38, 182)
            border = (148, 163, 184, 135)

    bw = max(2, int(round(sw * 0.028)))
    draw.ellipse(
        (cx - orb_r, cy - orb_r, cx + orb_r, cy + orb_r),
        fill=fill,
        outline=border,
        width=bw,
    )

    hi_r = orb_r - bw * 1.15
    draw.arc(
        (cx - hi_r, cy - hi_r, cx + hi_r, cy + hi_r),
        start=215,
        end=325,
        fill=(255, 255, 255, 75 if (hovered or state != AppState.IDLE) else 45),
        width=max(1, int(round(sw * 0.015))),
    )

    # 4. Crisp centered glyph
    if state == AppState.RECORDING:
        half_sq = orb_r * 0.37
        rad = max(2, int(round(half_sq * 0.36)))
        draw.rounded_rectangle(
            (cx - half_sq, cy - half_sq, cx + half_sq, cy + half_sq),
            radius=rad,
            fill=(255, 255, 255, 252),
        )
    elif state == AppState.POLISHING:
        dot_r = orb_r * 0.125
        spacing = orb_r * 0.34
        for idx, dx in enumerate((-spacing, 0.0, spacing)):
            wave = 0.5 + 0.5 * math.sin(pulse_phase * 1.4 - idx * 1.1)
            dy = -orb_r * 0.12 * (wave - 0.5)
            alpha = int(round(160 + 95 * wave))
            draw.ellipse(
                (cx + dx - dot_r, cy + dy - dot_r, cx + dx + dot_r, cy + dy + dot_r),
                fill=(238, 242, 255, alpha),
            )
    else:
        glyph_a = 250 if (hovered or pressed) else 225
        _draw_mic_glyph(draw, cx, cy, orb_r, (255, 255, 255, glyph_a))

    down = img.resize((size_px, size_px), Image.Resampling.LANCZOS)
    return _rgba_image_to_premul_bgra(down)


def render_dynamic_island_bgra(
    width_px: int,
    height_px: int,
    state: AppState,
    *,
    hovered: bool = False,
    pressed: bool = False,
    pulse_phase: float = 0.0,
    levels: list[float] | None = None,
    elapsed_sec: float = 0.0,
    status_text: str = "正在聆听",
    status_kind: str = "listening",
    preview_text: str = "",
    engine_label: str = "百炼",
) -> bytes:
    """Render Dynamic Island capsule bar (compact when idle, expanded with waveform & preview while recording)."""
    w = max(80, int(width_px))
    h = max(28, int(height_px))
    ss = 2
    sw, sh = w * ss, h * ss
    pad = int(round(1 * ss))

    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Colors by state
    if state == AppState.RECORDING:
        if status_kind == "disconnected":
            fill = (48, 22, 16, 244)
            border = (249, 115, 22, 240)
            dot_col = (249, 115, 22, 255)
        elif status_kind == "error":
            fill = (52, 18, 24, 244)
            border = (239, 68, 68, 240)
            dot_col = (239, 68, 68, 255)
        else:
            fill = (24, 18, 28, 246) if hovered else (16, 20, 30, 240)
            border = (244, 63, 94, 235) if hovered else (168, 56, 78, 210)
            dot_col = (255, 71, 87, 255)
    elif state == AppState.POLISHING:
        fill = (20, 22, 38, 242)
        border = (129, 140, 248, 220)
        dot_col = (129, 140, 248, 255)
    else:
        if pressed:
            fill = (30, 64, 145, 242)
            border = (147, 197, 253, 240)
        elif hovered:
            fill = (22, 32, 52, 238)
            border = (96, 165, 250, 230)
        else:
            fill = (15, 20, 32, 210)
            border = (100, 116, 139, 150)
        dot_col = (56, 189, 248, 230)

    box = (pad, pad, sw - pad - 1, sh - pad - 1)
    rad = min((sh - pad * 2) // 2, int(round(24 * ss)))
    draw.rounded_rectangle(box, radius=rad, fill=fill, outline=border, width=max(2, ss))

    inner_h = sh - pad * 2
    if state == AppState.IDLE:
        cy = sh / 2.0
        mic_cx = pad + inner_h * 0.52
        _draw_mic_glyph(draw, mic_cx, cy, inner_h * 0.34, (241, 245, 249, 245))
        font = _load_ui_font(int(round(inner_h * 0.37)), bold=True)
        label = "点击开录" if hovered else f"Orca · {engine_label}"
        draw.text(
            (mic_cx + inner_h * 0.44, cy),
            label,
            fill=(248, 250, 252, 245 if hovered else 215),
            font=font,
            anchor="lm",
        )
    elif state == AppState.POLISHING:
        cy = sh / 2.0
        dot_r = inner_h * 0.10
        base_x = pad + inner_h * 0.55
        for i in range(3):
            wave = 0.5 + 0.5 * math.sin(pulse_phase * 1.4 - i * 1.0)
            dx = base_x + i * inner_h * 0.28
            dy = cy - inner_h * 0.08 * (wave - 0.5)
            a = int(round(150 + 105 * wave))
            draw.ellipse((dx - dot_r, dy - dot_r, dx + dot_r, dy + dot_r), fill=(165, 180, 252, a))
        font = _load_ui_font(int(round(inner_h * 0.34)), bold=True)
        draw.text(
            (base_x + inner_h * 0.92, cy),
            "正在收尾上屏…",
            fill=(238, 242, 255, 245),
            font=font,
            anchor="lm",
        )
    else:
        # RECORDING: header row + optional live preview lines below
        has_preview = bool((preview_text or "").strip()) and h >= 72
        row_h = int(round(sh * 0.50)) if has_preview else sh
        cy = pad + (row_h - pad) / 2.0
        pulse = 0.5 + 0.5 * math.sin(pulse_phase)

        # Pulsing dot (alpha-blended over capsule fill so hit-test alpha stays solid)
        dot_cx = pad + 20 * ss
        r_halo = (7.5 + 2.5 * pulse) * ss
        r_core = 4.6 * ss
        draw.ellipse(
            (dot_cx - r_halo, cy - r_halo, dot_cx + r_halo, cy + r_halo),
            fill=_blend_rgba_over((dot_col[0], dot_col[1], dot_col[2], 78), fill),
        )
        draw.ellipse(
            (dot_cx - r_core, cy - r_core, dot_cx + r_core, cy + r_core),
            fill=dot_col,
        )

        # Status & timer
        f_status = _load_ui_font(int(round(12.5 * ss)), bold=True)
        f_timer = _load_ui_font(int(round(11.5 * ss)), bold=False)
        st_short = (status_text or "正在聆听")[:10]
        draw.text((dot_cx + 14 * ss, cy), st_short, fill=(248, 250, 252, 250), font=f_status, anchor="lm")

        mins = int(max(0.0, elapsed_sec)) // 60
        secs = int(max(0.0, elapsed_sec)) % 60
        timer_x = dot_cx + 76 * ss
        draw.text((timer_x, cy), f"{mins:02d}:{secs:02d}", fill=(148, 163, 184, 240), font=f_timer, anchor="lm")

        # Live waveform bars in center-right
        stop_btn_w = 56 * ss
        wave_left = timer_x + 48 * ss
        wave_right = sw - pad - stop_btn_w - 14 * ss
        if status_kind not in ("disconnected", "error") and wave_right > wave_left + 32 * ss:
            _draw_mini_waveform(
                draw,
                wave_left,
                wave_right,
                cy,
                max_half_h=12.5 * ss,
                levels=levels,
                n_bars=14,
                pulse_phase=pulse_phase,
            )

        # Right stop badge
        sb_left = sw - pad - stop_btn_w - 6 * ss
        sb_right = sw - pad - 8 * ss
        sb_top = cy - 12 * ss
        sb_bot = cy + 12 * ss
        draw.rounded_rectangle(
            (sb_left, sb_top, sb_right, sb_bot),
            radius=int(round(10 * ss)),
            fill=(225, 29, 72, 235) if hovered else (190, 24, 60, 210),
        )
        f_btn = _load_ui_font(int(round(10.5 * ss)), bold=True)
        draw.text(
            ((sb_left + sb_right) / 2.0, cy),
            "■ 结束",
            fill=(255, 255, 255, 250),
            font=f_btn,
            anchor="mm",
        )

        # Live subtitle preview lines in expanded lower section
        if has_preview:
            sep_y = int(round(row_h + 1 * ss))
            draw.line((pad + 16 * ss, sep_y, sw - pad - 16 * ss, sep_y), fill=(71, 85, 105, 115), width=max(1, ss // 2))
            f_prev = _load_ui_font(int(round(12.0 * ss)), bold=False)
            max_tw = sw - pad * 2 - 32 * ss
            lines = _wrap_preview_for_island(preview_text, f_prev, max_tw, max_lines=2)
            line_h = int(round(17 * ss))
            start_y = sep_y + 12 * ss
            for idx, ln in enumerate(lines):
                draw.text(
                    (pad + 16 * ss, start_y + idx * line_h),
                    ln,
                    fill=(241, 245, 249, 240),
                    font=f_prev,
                    anchor="lm",
                )

    down = img.resize((w, h), Image.Resampling.LANCZOS)
    return _rgba_image_to_premul_bgra(down)


def render_edge_dock_bgra(
    width_px: int,
    height_px: int,
    state: AppState,
    *,
    side: str = "right",
    expanded: bool = False,
    hovered: bool = False,
    pressed: bool = False,
    pulse_phase: float = 0.0,
    levels: list[float] | None = None,
    elapsed_sec: float = 0.0,
) -> bytes:
    """Render left/right screen-edge docked ear-tab (half-hidden idle peek -> slide-out on hover/recording)."""
    w = max(14, int(width_px))
    h = max(36, int(height_px))
    ss = 2
    sw, sh = w * ss, h * ss
    is_left = normalize_edge_dock_side(side) == "left"
    pad = 1 * ss

    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if state == AppState.RECORDING:
        fill = (210, 32, 62, 246) if hovered else (188, 28, 56, 238)
        border = (254, 205, 211, 235)
    elif state == AppState.POLISHING:
        fill = (67, 56, 202, 236)
        border = (165, 180, 252, 225)
    else:
        if pressed:
            fill = (37, 99, 235, 242)
            border = (191, 219, 254, 240)
        elif expanded or hovered:
            fill = (22, 32, 52, 236)
            border = (96, 165, 250, 230)
        else:
            fill = (18, 25, 40, 195)
            border = (148, 163, 184, 145)

    rad = min(sh // 2 - pad, int(round(16 * ss)))
    # Extend off the docked side so docked edge stays flat and flush with screen border
    if is_left:
        box = (-rad, pad, sw - pad - 1, sh - pad - 1)
    else:
        box = (pad, pad, sw + rad, sh - pad - 1)
    draw.rounded_rectangle(box, radius=rad, fill=fill, outline=border, width=max(2, ss))

    cy = sh / 2.0
    if state == AppState.IDLE and not expanded:
        # Half-hidden sleek indicator pill bar
        bar_w = max(3, int(round(4 * ss)))
        bar_h = sh * 0.42
        bx = sw * 0.52 if is_left else sw * 0.48
        draw.rounded_rectangle(
            (bx - bar_w / 2.0, cy - bar_h / 2.0, bx + bar_w / 2.0, cy + bar_h / 2.0),
            radius=bar_w // 2,
            fill=(96, 165, 250, 225),
        )
    elif state == AppState.IDLE:
        cx = sw * 0.46 if is_left else sw * 0.54
        _draw_mic_glyph(draw, cx, cy, min(sw, sh) * 0.34, (255, 255, 255, 245))
    elif state == AppState.POLISHING:
        dot_r = 4.2 * ss
        cx = sw / 2.0
        for idx, dx in enumerate((-14 * ss, 0.0, 14 * ss)):
            wave = 0.5 + 0.5 * math.sin(pulse_phase * 1.4 - idx * 1.0)
            a = int(round(155 + 100 * wave))
            draw.ellipse((cx + dx - dot_r, cy - dot_r, cx + dx + dot_r, cy + dot_r), fill=(238, 242, 255, a))
    else:
        # RECORDING slide-out tab: pulsing dot + mini waveform + timer + stop square
        pulse = 0.5 + 0.5 * math.sin(pulse_phase)
        stop_half = 7.5 * ss
        stop_cx = (sw - 20 * ss) if is_left else (20 * ss)
        draw.rounded_rectangle(
            (stop_cx - stop_half, cy - stop_half, stop_cx + stop_half, cy + stop_half),
            radius=int(round(3 * ss)),
            fill=(255, 255, 255, 250),
        )
        wf_left = 14 * ss if is_left else 38 * ss
        wf_right = (sw - 42 * ss) if is_left else (sw - 14 * ss)
        if wf_right > wf_left + 18 * ss:
            _draw_mini_waveform(
                draw,
                wf_left,
                wf_right,
                cy - 7 * ss,
                max_half_h=8.5 * ss,
                levels=levels,
                n_bars=7,
                pulse_phase=pulse_phase,
                color_idle=(255, 228, 230, 210),
                color_hot=(255, 255, 255, 255),
            )
            mins = int(max(0.0, elapsed_sec)) // 60
            secs = int(max(0.0, elapsed_sec)) % 60
            f_tm = _load_ui_font(int(round(10.5 * ss)), bold=True)
            draw.text(
                ((wf_left + wf_right) / 2.0, cy + 12 * ss),
                f"{mins:02d}:{secs:02d}",
                fill=(255, 241, 242, int(round(205 + 45 * pulse))),
                font=f_tm,
                anchor="mm",
            )

    down = img.resize((w, h), Image.Resampling.LANCZOS)
    return _rgba_image_to_premul_bgra(down)


def render_stealth_bar_bgra(
    width_px: int,
    height_px: int,
    state: AppState,
    *,
    hovered: bool = False,
    pressed: bool = False,
    pulse_phase: float = 0.0,
    levels: list[float] | None = None,
    elapsed_sec: float = 0.0,
    status_kind: str = "listening",
) -> bytes:
    """Render ultra-slim minimal floating status bar used during recording in stealth mode."""
    w = max(120, int(width_px))
    h = max(26, int(height_px))
    ss = 2
    sw, sh = w * ss, h * ss
    pad = 1 * ss

    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if state == AppState.POLISHING:
        fill = (20, 22, 38, 236)
        border = (129, 140, 248, 220)
    elif status_kind in ("disconnected", "error"):
        fill = (52, 20, 20, 240)
        border = (239, 68, 68, 230)
    else:
        fill = (26, 20, 32, 242) if hovered else (16, 20, 30, 232)
        border = (244, 63, 94, 230) if hovered else (148, 52, 74, 200)

    rad = (sh - pad * 2) // 2
    draw.rounded_rectangle((pad, pad, sw - pad - 1, sh - pad - 1), radius=rad, fill=fill, outline=border, width=max(2, ss))

    cy = sh / 2.0
    if state == AppState.POLISHING:
        f_txt = _load_ui_font(int(round(11 * ss)), bold=True)
        draw.text((sw / 2.0, cy), "● 正在收尾上屏…", fill=(224, 231, 255, 245), font=f_txt, anchor="mm")
    else:
        pulse = 0.5 + 0.5 * math.sin(pulse_phase)
        dot_cx = pad + 16 * ss
        r_core = 4.2 * ss
        r_halo = (6.8 + 2.2 * pulse) * ss
        dot_col = (249, 115, 22, 255) if status_kind in ("disconnected", "error") else (255, 71, 87, 255)
        draw.ellipse(
            (dot_cx - r_halo, cy - r_halo, dot_cx + r_halo, cy + r_halo),
            fill=_blend_rgba_over((dot_col[0], dot_col[1], dot_col[2], 75), fill),
        )
        draw.ellipse((dot_cx - r_core, cy - r_core, dot_cx + r_core, cy + r_core), fill=dot_col)

        mins = int(max(0.0, elapsed_sec)) // 60
        secs = int(max(0.0, elapsed_sec)) % 60
        f_tm = _load_ui_font(int(round(11 * ss)), bold=True)
        draw.text((dot_cx + 12 * ss, cy), f"{mins:02d}:{secs:02d}", fill=(241, 245, 249, 245), font=f_tm, anchor="lm")

        wf_left = dot_cx + 54 * ss
        wf_right = sw - pad - 34 * ss
        if wf_right > wf_left + 16 * ss:
            _draw_mini_waveform(draw, wf_left, wf_right, cy, max_half_h=8.5 * ss, levels=levels, n_bars=8, pulse_phase=pulse_phase)

        sq = 5.2 * ss
        scx = sw - pad - 16 * ss
        draw.rounded_rectangle((scx - sq, cy - sq, scx + sq, cy + sq), radius=2 * ss, fill=(255, 255, 255, 245))

    down = img.resize((w, h), Image.Resampling.LANCZOS)
    return _rgba_image_to_premul_bgra(down)


def render_cursor_badge_bgra(
    width_px: int,
    height_px: int,
    state: AppState,
    *,
    hovered: bool = False,
    pressed: bool = False,
    pulse_phase: float = 0.0,
    levels: list[float] | None = None,
    anchor_kind: str = "caret",
) -> bytes:
    """Render Mode 2 (`cursor_follow`) icon using the exact same orb visuals as Mode 1 (`follow_caret`)."""
    del levels, anchor_kind
    w = max(28, int(width_px))
    h = max(28, int(height_px))
    if w == h:
        return render_floating_mic_bgra(
            w,
            state,
            hovered=hovered,
            pressed=pressed,
            pulse_phase=pulse_phase,
        )
    # Compat fallback if a caller passes non-square dimensions: center the identical orb cleanly.
    sz = min(w, h)
    orb_bytes = render_floating_mic_bgra(
        sz,
        state,
        hovered=hovered,
        pressed=pressed,
        pulse_phase=pulse_phase,
    )
    arr = np.frombuffer(orb_bytes, dtype=np.uint8).reshape((sz, sz, 4))
    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    ox = (w - sz) // 2
    oy = (h - sz) // 2
    canvas[oy : oy + sz, ox : ox + sz] = arr
    return canvas.tobytes()


# ---------------------------------------------------------------------------
# FloatingMicButton Multi-Mode Controller
# ---------------------------------------------------------------------------


class FloatingMicButton:
    """Thread-safe, zero-focus-stealing multi-mode floating voice widget."""

    _BASE_LOGICAL_SIZE = 46  # Base logical orb canvas px

    def __init__(
        self,
        on_toggle: Callable[[], None],
        *,
        on_cancel: Callable[[], None] | None = None,
        enabled: bool = True,
        poll_interval_ms: int = 160,
        uia_timeout_sec: float = 0.08,
        extra_exclude_hwnds_getter: Callable[[], set[int]] | None = None,
        auto_poll: bool = True,
        hud_cfg: dict[str, Any] | None = None,
        on_position_changed: Callable[[dict[str, Any]], None] | None = None,
        levels_getter: Callable[[], tuple[list[float], float]] | None = None,
    ) -> None:
        self._on_toggle = on_toggle
        self._on_cancel = on_cancel
        self._extra_exclude_hwnds_getter = extra_exclude_hwnds_getter
        self._on_position_changed = on_position_changed
        self._levels_getter = levels_getter
        self._auto_poll = bool(auto_poll)

        self._lock = threading.Lock()
        self._enabled: bool = bool(enabled)
        self._poll_interval_sec: float = max(0.08, min(1.0, float(poll_interval_ms) / 1000.0))
        self._app_state: AppState = AppState.IDLE
        self._stopping: bool = False

        # Multi-mode configuration (hot-updatable)
        cfg = dict(hud_cfg or {})
        self._floating_mode: str = normalize_floating_mode(cfg.get("floating_mode", "follow_caret"))
        self._visibility_mode: str = normalize_visibility_mode(cfg.get("visibility_mode", "focus_only"))
        self._opacity: float = max(0.35, min(1.0, float(cfg.get("floating_opacity", 0.92))))
        self._scale: float = max(0.75, min(1.50, float(cfg.get("floating_scale", 1.0))))
        self._follow_offset_x: int = max(-120, min(120, int(round(float(cfg.get("follow_offset_x", 0))))))
        self._follow_offset_y: int = max(-120, min(120, int(round(float(cfg.get("follow_offset_y", 0))))))
        self._free_pos_x: int | None = int(cfg["free_pos_x"]) if cfg.get("free_pos_x") is not None else None
        self._free_pos_y: int | None = int(cfg["free_pos_y"]) if cfg.get("free_pos_y") is not None else None
        self._free_edge_snap: bool = bool(cfg.get("free_edge_snap", True))
        self._island_position: str = normalize_island_position(cfg.get("island_position", "top"))
        self._edge_dock_side: str = normalize_edge_dock_side(cfg.get("edge_dock_side", "right"))
        self._edge_dock_y_ratio: float = max(0.08, min(0.92, float(cfg.get("edge_dock_y_ratio", 0.48))))
        self._stealth_show_recording_bar: bool = bool(cfg.get("stealth_show_recording_bar", True))
        self._cursor_follow_target: str = normalize_cursor_follow_target(
            cfg.get("cursor_follow_target", "caret_first")
        )
        self._cursor_follow_offset_x: int = clamp_cursor_follow_offset_x(
            cfg.get("cursor_follow_offset_x", 0)
        )
        self._cursor_follow_offset_y: int = clamp_cursor_follow_offset_y(
            cfg.get("cursor_follow_offset_y", 0)
        )
        self._cursor_offset_preview_until: float = 0.0
        self._cursor_anchor_kind: str = "caret"
        self._engine_label: str = str(cfg.get("engine_badge_name", "百炼") or "百炼")

        # Live recording status & preview (for Dynamic Island / Edge Dock / Stealth Bar)
        self._rec_start_mono: float = 0.0
        self._preview_text: str = ""
        self._rec_status_text: str = "正在聆听"
        self._rec_status_kind: str = "listening"
        self._active_levels_getter: Callable[[], tuple[list[float], float]] | None = levels_getter

        self._locator = CaretLocator(uia_timeout_sec=uia_timeout_sec)

        # Shared diagnostic & coordination state
        self._hwnd: int = 0
        self._ex_style: int = 0
        self._visible: bool = False
        self._pos: tuple[int, int] = (0, 0)
        self._win_size: tuple[int, int] = (self._BASE_LOGICAL_SIZE, self._BASE_LOGICAL_SIZE)
        self._size_px: int = self._BASE_LOGICAL_SIZE
        self._dpi_scale: float = 1.0
        self._last_focus: EditableFocusResult | None = None
        self._last_focus_mono: float = 0.0
        self._last_click_mono: float = 0.0
        self._click_count: int = 0
        self._drag_count: int = 0
        self._init_error: Exception | None = None

        # Threading
        self._cmd_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._ready_event = threading.Event()
        self._ui_thread: threading.Thread | None = None
        self._poll_thread: threading.Thread | None = None
        self._poll_wake = threading.Event()

        # UI-thread-only state
        self._class_name: str = f"OrcaVoiceFloatingMic_{id(self)}"
        self._hinstance: int = 0
        self._wndproc_ref: Any = None
        self._hovered: bool = False
        self._pressed: bool = False
        self._pressed_mono: float = 0.0
        self._press_id: int = 0
        self._press_dispatched_id: int = 0
        self._press_screen_rect: tuple[int, int, int, int] | None = None
        self._tracking_leave: bool = False
        self._anim_running: bool = False
        self._cursor_timer_running: bool = False
        self._anim_start_mono: float = 0.0
        self._static_cache: dict[tuple[Any, ...], bytes] = {}
        self._anim_cache: dict[tuple[Any, ...], bytes] = {}
        self._anim_cache_steps: int = 24
        self._cursor_hand: int = 0
        self._cursor_arrow: int = 0
        self._cursor_move: int = 0

        # Non-activating drag tracking (UI thread only)
        self._drag_active: bool = False
        self._drag_moved: bool = False
        self._drag_start_cursor: tuple[int, int] = (0, 0)
        self._drag_start_pos: tuple[int, int] = (0, 0)

    # ------------------------------------------------------------------
    # Public Thread-Safe API
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def floating_mode(self) -> str:
        with self._lock:
            return self._floating_mode

    @property
    def visibility_mode(self) -> str:
        with self._lock:
            return self._visibility_mode

    @property
    def cursor_follow_target(self) -> str:
        with self._lock:
            return self._cursor_follow_target

    @property
    def cursor_follow_offset_x(self) -> int:
        with self._lock:
            return self._cursor_follow_offset_x

    @property
    def cursor_follow_offset_y(self) -> int:
        with self._lock:
            return self._cursor_follow_offset_y

    @property
    def cursor_anchor_kind(self) -> str:
        with self._lock:
            return self._cursor_anchor_kind

    @property
    def click_count(self) -> int:
        with self._lock:
            return self._click_count

    @property
    def drag_count(self) -> int:
        with self._lock:
            return self._drag_count

    def should_suppress_main_hud(self) -> bool:
        """Return True when the active floating mode renders its own recording UI (or stealth-only)."""
        with self._lock:
            if not self._enabled:
                return False
            return self._floating_mode in ("dynamic_island", "stealth")

    def get_hwnd(self) -> int:
        return self._hwnd

    def get_ex_style(self) -> int:
        if self._hwnd:
            try:
                return int(_GetWindowLongPtr(self._hwnd, _GWL_EXSTYLE))
            except Exception:
                pass
        return self._ex_style

    def is_visible(self) -> bool:
        if self._hwnd:
            try:
                return bool(_user32.IsWindowVisible(self._hwnd))
            except Exception:
                pass
        return self._visible

    def get_position(self) -> tuple[int, int]:
        with self._lock:
            return self._pos

    def get_size_px(self) -> int:
        with self._lock:
            return self._size_px

    def get_window_size(self) -> tuple[int, int]:
        with self._lock:
            return self._win_size

    def get_persisted_coords(self) -> dict[str, Any]:
        with self._lock:
            return {
                "free_pos_x": self._free_pos_x,
                "free_pos_y": self._free_pos_y,
                "edge_dock_y_ratio": self._edge_dock_y_ratio,
                "follow_offset_x": self._follow_offset_x,
                "follow_offset_y": self._follow_offset_y,
                "cursor_follow_offset_x": self._cursor_follow_offset_x,
                "cursor_follow_offset_y": self._cursor_follow_offset_y,
            }

    def get_recent_editable_focus(self, max_age_sec: float = 3.0) -> EditableFocusResult | None:
        """Return most recent detected `EditableFocusResult` if within `max_age_sec`."""
        with self._lock:
            focus = self._last_focus
            age = time.monotonic() - self._last_focus_mono
        if focus is None or age > max_age_sec:
            return None
        return focus

    def get_recent_anchor(self, max_age_sec: float = 1.5) -> AnchorResult | None:
        """Return the most recently detected editable focus as a HUD `AnchorResult` if fresh."""
        with self._lock:
            focus = self._last_focus
            age = time.monotonic() - self._last_focus_mono
        if focus is None or age > max_age_sec:
            return None
        fg_now = int(_user32.GetForegroundWindow() or 0)
        if fg_now and fg_now != focus.fg_hwnd:
            return None
        return focus.to_anchor_result()

    def start(self, timeout_sec: float = 4.0) -> bool:
        with self._lock:
            if self._ui_thread is not None and self._ui_thread.is_alive():
                return self._hwnd != 0
            self._stopping = False
        self._ready_event.clear()
        self._init_error = None
        self._poll_wake.clear()

        self._ui_thread = threading.Thread(
            target=self._ui_thread_main,
            name="voice-floating-mic-ui",
            daemon=True,
        )
        self._ui_thread.start()

        if not self._ready_event.wait(timeout=timeout_sec):
            logger.warning("FloatingMicButton UI 线程初始化超时 (%.1fs)", timeout_sec)
            return False
        if self._init_error is not None or not self._hwnd:
            logger.warning("FloatingMicButton 初始化失败: %s", self._init_error)
            return False

        if self._auto_poll:
            self._poll_thread = threading.Thread(
                target=self._poll_loop,
                name="voice-mic-focus-monitor",
                daemon=True,
            )
            self._poll_thread.start()
        self._enqueue("refresh_layout", None)
        return True

    def stop(self) -> None:
        with self._lock:
            self._stopping = True
        self._poll_wake.set()
        self._locator.stop()
        self._enqueue("quit", None)

        pt = self._poll_thread
        self._poll_thread = None
        if pt is not None and pt.is_alive():
            pt.join(timeout=1.5)

        ut = self._ui_thread
        self._ui_thread = None
        if ut is not None and ut.is_alive():
            ut.join(timeout=2.0)

    def set_enabled(self, enabled: bool) -> None:
        val = bool(enabled)
        with self._lock:
            changed = self._enabled != val
            self._enabled = val
        if not val:
            self._enqueue("hide", None)
        else:
            self._enqueue("refresh_layout", None)
        self._poll_wake.set()
        if changed:
            logger.info("悬浮窗按钮开关已更新: %s", "开启" if val else "关闭")

    def update_hud_config(
        self,
        hud_cfg: dict[str, Any],
        *,
        engine_label: str | None = None,
    ) -> None:
        """Hot-apply all floating window form, visibility, opacity, scale, and offset settings immediately."""
        cfg = dict(hud_cfg or {})
        with self._lock:
            if "floating_mic_enabled" in cfg:
                self._enabled = bool(cfg["floating_mic_enabled"])
            if "floating_mode" in cfg:
                new_fmode = normalize_floating_mode(cfg["floating_mode"])
                if new_fmode != "cursor_follow":
                    self._cursor_offset_preview_until = 0.0
                self._floating_mode = new_fmode
            if "visibility_mode" in cfg:
                self._visibility_mode = normalize_visibility_mode(cfg["visibility_mode"])
            if "floating_opacity" in cfg:
                self._opacity = max(0.35, min(1.0, float(cfg["floating_opacity"])))
            if "floating_scale" in cfg:
                self._scale = max(0.75, min(1.50, float(cfg["floating_scale"])))
            if "follow_offset_x" in cfg:
                self._follow_offset_x = max(-120, min(120, int(round(float(cfg["follow_offset_x"])))))
            if "follow_offset_y" in cfg:
                self._follow_offset_y = max(-120, min(120, int(round(float(cfg["follow_offset_y"])))))
            if "free_pos_x" in cfg:
                self._free_pos_x = int(cfg["free_pos_x"]) if cfg["free_pos_x"] is not None else None
            if "free_pos_y" in cfg:
                self._free_pos_y = int(cfg["free_pos_y"]) if cfg["free_pos_y"] is not None else None
            if "free_edge_snap" in cfg:
                self._free_edge_snap = bool(cfg["free_edge_snap"])
            if "island_position" in cfg:
                self._island_position = normalize_island_position(cfg["island_position"])
            if "edge_dock_side" in cfg:
                self._edge_dock_side = normalize_edge_dock_side(cfg["edge_dock_side"])
            if "edge_dock_y_ratio" in cfg:
                self._edge_dock_y_ratio = max(0.08, min(0.92, float(cfg["edge_dock_y_ratio"])))
            if "stealth_show_recording_bar" in cfg:
                self._stealth_show_recording_bar = bool(cfg["stealth_show_recording_bar"])
            if "cursor_follow_target" in cfg:
                self._cursor_follow_target = normalize_cursor_follow_target(cfg["cursor_follow_target"])
            if "cursor_follow_offset_x" in cfg:
                self._cursor_follow_offset_x = clamp_cursor_follow_offset_x(cfg["cursor_follow_offset_x"])
            if "cursor_follow_offset_y" in cfg:
                self._cursor_follow_offset_y = clamp_cursor_follow_offset_y(cfg["cursor_follow_offset_y"])
            if engine_label:
                self._engine_label = str(engine_label).strip() or self._engine_label
            elif cfg.get("engine_badge_name"):
                self._engine_label = str(cfg["engine_badge_name"]).strip() or self._engine_label

        self._enqueue("refresh_layout", None)
        self._poll_wake.set()

    def trigger_cursor_offset_preview(self, duration_sec: float = 2.2) -> None:
        """Briefly show the cursor_follow orb beside the pointer while tuning offsets in Control Panel."""
        dur = max(0.0, min(6.0, float(duration_sec)))
        with self._lock:
            if not self._enabled or self._floating_mode != "cursor_follow":
                self._cursor_offset_preview_until = 0.0
                return
            self._cursor_offset_preview_until = (time.monotonic() + dur) if dur > 0.0 else 0.0
        self._enqueue("refresh_layout", None)
        self._poll_wake.set()

    def reset_position(self, persist: bool = True) -> dict[str, Any]:
        """Reset custom coordinates & offsets back to clean defaults and re-layout immediately."""
        updates = {
            "free_pos_x": None,
            "free_pos_y": None,
            "follow_offset_x": 0,
            "follow_offset_y": 0,
            "cursor_follow_offset_x": 0,
            "cursor_follow_offset_y": 0,
            "edge_dock_y_ratio": 0.48,
        }
        with self._lock:
            self._free_pos_x = None
            self._free_pos_y = None
            self._follow_offset_x = 0
            self._follow_offset_y = 0
            self._cursor_follow_offset_x = 0
            self._cursor_follow_offset_y = 0
            self._edge_dock_y_ratio = 0.48
        self._enqueue("refresh_layout", None)
        self._poll_wake.set()
        if persist and self._on_position_changed is not None:
            try:
                self._on_position_changed(dict(updates))
            except Exception:
                logger.exception("持久化重置悬浮窗位置失败")
        return updates

    def set_engine_label(self, label: str) -> None:
        clean = str(label or "百炼").strip() or "百炼"
        with self._lock:
            self._engine_label = clean
        self._enqueue("redraw", None)

    def set_recording_context(
        self,
        *,
        start_monotonic: float,
        levels_getter: Callable[[], tuple[list[float], float]] | None = None,
        initial_status: str = "正在聆听",
        initial_status_kind: str = "listening",
    ) -> None:
        with self._lock:
            self._rec_start_mono = float(start_monotonic)
            if levels_getter is not None:
                self._active_levels_getter = levels_getter
            self._preview_text = ""
            self._rec_status_text = str(initial_status or "正在聆听")
            self._rec_status_kind = str(initial_status_kind or "listening")
        self._enqueue("refresh_layout", None)

    def set_live_preview(self, text: str) -> None:
        clean = str(text or "")
        with self._lock:
            changed = clean != self._preview_text
            self._preview_text = clean
            mode = self._floating_mode
            state = self._app_state
        if changed and state == AppState.RECORDING and mode == "dynamic_island":
            self._enqueue("refresh_layout", None)

    def set_recording_status(self, status_text: str, status_kind: str = "listening") -> None:
        with self._lock:
            self._rec_status_text = str(status_text or "正在聆听")
            self._rec_status_kind = str(status_kind or "listening")
            mode = self._floating_mode
        if mode in ("dynamic_island", "stealth"):
            self._enqueue("redraw", None)

    def set_app_state(self, state: AppState) -> None:
        """Synchronize widget visuals & layout with VoiceInputApp (IDLE / RECORDING / POLISHING)."""
        with self._lock:
            self._app_state = state
            is_enabled = self._enabled
            mode = self._floating_mode
            currently_visible = self._visible
            if state == AppState.IDLE:
                self._preview_text = ""
                self._rec_status_text = "正在聆听"
                self._rec_status_kind = "listening"
            elif state == AppState.RECORDING and self._rec_start_mono <= 0.0:
                self._rec_start_mono = time.monotonic()

        self._enqueue("state", state)

        if state == AppState.RECORDING and is_enabled:
            if mode == "follow_caret" and not currently_visible:
                threading.Thread(
                    target=self._show_for_active_recording,
                    name="voice-mic-sync-show",
                    daemon=True,
                ).start()
            elif mode == "follow_caret" and currently_visible:
                self._enqueue("bump_topmost", None)
            elif mode == "cursor_follow":
                self._enqueue("refresh_layout", None)
                threading.Thread(
                    target=self._show_for_active_recording,
                    name="voice-mic-cursor-sync-show",
                    daemon=True,
                ).start()
            else:
                self._enqueue("refresh_layout", None)
        elif state == AppState.IDLE and mode != "follow_caret":
            self._enqueue("refresh_layout", None)

        self._poll_wake.set()

    def show_at(self, x: int, y: int, *, dpi_scale: float | None = None) -> None:
        """Explicitly position and show the floating widget without stealing focus."""
        scale = dpi_scale if dpi_scale is not None else get_dpi_scale_for_point(x, y)
        self._enqueue("show_at", (int(x), int(y), float(scale)))

    def bump_topmost(self) -> None:
        """Keep the floating widget topmost above HUD without stealing focus."""
        self._enqueue("bump_topmost", None)

    def hide(self) -> None:
        """Hide the floating widget."""
        self._enqueue("hide", None)

    def _enqueue(self, cmd: str, payload: Any) -> None:
        self._cmd_queue.put((cmd, payload))
        hwnd = self._hwnd
        if hwnd:
            try:
                _user32.PostMessageW(hwnd, _WM_APP_WAKE, 0, 0)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Sizing & Work-Area Resolution for All 5 Modes
    # ------------------------------------------------------------------

    def _get_active_monitor_work_area(self) -> tuple[tuple[int, int, int, int], float]:
        """Pick target monitor work area & DPI scale for non-caret modes."""
        fg = int(_user32.GetForegroundWindow() or 0)
        excl = self._collect_exclude_hwnds()
        if fg and fg not in excl:
            rc = wintypes.RECT()
            if _user32.GetWindowRect(fg, ctypes.byref(rc)) and rc.right > rc.left and rc.bottom > rc.top:
                cx = (int(rc.left) + int(rc.right)) // 2
                cy = (int(rc.top) + int(rc.bottom)) // 2
                return get_monitor_work_area_for_point(cx, cy), get_dpi_scale_for_point(cx, cy)
        pt = wintypes.POINT()
        if _user32.GetCursorPos(ctypes.byref(pt)):
            return (
                get_monitor_work_area_for_point(int(pt.x), int(pt.y)),
                get_dpi_scale_for_point(int(pt.x), int(pt.y)),
            )
        return get_monitor_work_area_for_point(0, 0), get_dpi_scale_for_point(0, 0)

    def _compute_mode_dimensions(
        self,
        mode: str,
        state: AppState,
        dpi_scale: float,
        *,
        hovered: bool = False,
        has_preview: bool = False,
    ) -> tuple[int, int]:
        with self._lock:
            u_scale = self._scale
        s = max(0.75, float(dpi_scale) * float(u_scale))

        if mode in ("follow_caret", "cursor_follow", "free_orb"):
            sz = max(32, int(round(self._BASE_LOGICAL_SIZE * s)))
            return sz, sz

        if mode == "dynamic_island":
            if state == AppState.RECORDING:
                w = int(round((452 if has_preview else 426) * s))
                h = int(round((98 if has_preview else 54) * s))
                return max(260, w), max(40, h)
            if state == AppState.POLISHING:
                return max(180, int(round(270 * s))), max(36, int(round(46 * s)))
            return max(116, int(round(156 * s))), max(28, int(round(38 * s)))

        if mode == "edge_dock":
            if state == AppState.RECORDING:
                return max(108, int(round(140 * s))), max(44, int(round(56 * s)))
            if state == AppState.POLISHING:
                return max(88, int(round(112 * s))), max(40, int(round(48 * s)))
            if hovered:
                return max(44, int(round(56 * s))), max(56, int(round(72 * s)))
            return max(16, int(round(20 * s))), max(56, int(round(72 * s)))

        # stealth recording bar
        if state == AppState.POLISHING:
            return max(140, int(round(180 * s))), max(28, int(round(34 * s)))
        return max(160, int(round(212 * s))), max(28, int(round(36 * s)))

    def _should_be_visible_now(
        self,
        *,
        enabled: bool,
        mode: str,
        vis_mode: str,
        state: AppState,
        has_active_focus: bool,
        stealth_bar: bool,
    ) -> bool:
        if not enabled:
            return False
        if mode == "stealth":
            if state == AppState.IDLE:
                return False
            return bool(stealth_bar)
        if state != AppState.IDLE:
            return True
        if vis_mode == "always":
            return True
        if vis_mode == "recording_only":
            return False
        # focus_only
        return bool(has_active_focus)

    # ------------------------------------------------------------------
    # Background Focus Monitor Thread
    # ------------------------------------------------------------------

    def _collect_exclude_hwnds(self) -> set[int]:
        out: set[int] = set()
        if self._hwnd:
            out.add(self._hwnd)
        if self._extra_exclude_hwnds_getter is not None:
            try:
                extra = self._extra_exclude_hwnds_getter()
                if extra:
                    out.update(int(h) for h in extra if h)
            except Exception:
                pass
        return out

    def _is_cursor_near_button(self, pad_px: int = 16) -> bool:
        with self._lock:
            if not self._visible:
                return False
            bx, by = self._pos
            bw, bh = self._win_size
        pt = wintypes.POINT()
        if not _user32.GetCursorPos(ctypes.byref(pt)):
            return False
        return (bx - pad_px) <= pt.x <= (bx + bw + pad_px) and (by - pad_px) <= pt.y <= (by + bh + pad_px)

    def _apply_follow_offsets(
        self,
        x: int,
        y: int,
        work_area: tuple[int, int, int, int],
        w: int,
        h: int,
    ) -> tuple[int, int]:
        with self._lock:
            ox = self._follow_offset_x
            oy = self._follow_offset_y
        m_left, m_top, m_right, m_bottom = work_area
        nx = max(m_left + 6, min(max(m_left + 6, m_right - w - 6), int(x) + ox))
        ny = max(m_top + 6, min(max(m_top + 6, m_bottom - h - 6), int(y) + oy))
        return nx, ny

    @staticmethod
    def _get_cursor_pos() -> tuple[int, int] | None:
        pt = wintypes.POINT()
        if _user32.GetCursorPos(ctypes.byref(pt)):
            return int(pt.x), int(pt.y)
        return None

    def _compute_cursor_follow_placement(
        self,
        focus: EditableFocusResult | None,
        state: AppState,
    ) -> tuple[int, int, float, str]:
        """Compute `(x, y, dpi_scale, anchor_kind)` for Mode 2 (`cursor_follow`)."""
        with self._lock:
            target = self._cursor_follow_target
            ox = self._cursor_follow_offset_x
            oy = self._cursor_follow_offset_y

        caret_rect: tuple[int, int, int, int] | None = None
        wa: tuple[int, int, int, int] | None = None
        dpi: float = 1.0
        if target == "caret_first" and focus is not None and focus.anchor_kind in ("caret", "uia_caret"):
            caret_rect = focus.anchor_rect
            wa = focus.work_area
            cx = (caret_rect[0] + caret_rect[2]) // 2
            cy = (caret_rect[1] + caret_rect[3]) // 2
            dpi = get_dpi_scale_for_point(cx, cy)

        cursor_pt = self._get_cursor_pos()
        if wa is None:
            if cursor_pt is not None:
                wa = get_monitor_work_area_for_point(cursor_pt[0], cursor_pt[1])
                dpi = get_dpi_scale_for_point(cursor_pt[0], cursor_pt[1])
            else:
                wa, dpi = self._get_active_monitor_work_area()

        bw, bh = self._compute_mode_dimensions("cursor_follow", state, dpi, hovered=self._hovered)
        x, y, anchor_kind = compute_cursor_badge_pos(
            caret_rect,
            cursor_pt,
            wa,
            bw,
            bh,
            offset_x=ox,
            offset_y=oy,
        )
        return x, y, dpi, anchor_kind

    def _show_for_active_recording(self) -> None:
        """Locate current input/caret when recording starts via hotkey in follow_caret / cursor_follow mode."""
        try:
            with self._lock:
                cur_mode = self._floating_mode
                cursor_target = self._cursor_follow_target

            if cur_mode == "cursor_follow":
                focus = (
                    self._locator.detect_editable_focus(exclude_hwnds=self._collect_exclude_hwnds())
                    if cursor_target == "caret_first"
                    else None
                )
                x, y, scale, anchor_kind = self._compute_cursor_follow_placement(focus, AppState.RECORDING)
                with self._lock:
                    if self._app_state == AppState.RECORDING and self._enabled and self._floating_mode == "cursor_follow":
                        if focus is not None:
                            self._last_focus = focus
                            self._last_focus_mono = time.monotonic()
                        self._cursor_anchor_kind = anchor_kind
                        self._enqueue("show_at", (x, y, scale))
                return

            focus = self._locator.detect_editable_focus(exclude_hwnds=self._collect_exclude_hwnds())
            if focus is not None:
                scale = get_dpi_scale_for_point(
                    (focus.anchor_rect[0] + focus.anchor_rect[2]) // 2,
                    (focus.anchor_rect[1] + focus.anchor_rect[3]) // 2,
                )
                bw, bh = self._compute_mode_dimensions("follow_caret", AppState.RECORDING, scale)
                x, y = compute_floating_mic_pos(
                    anchor_rect=focus.anchor_rect,
                    work_area=focus.work_area,
                    btn_w=bw,
                    btn_h=bh,
                    anchor_kind=focus.anchor_kind,
                    control_rect=focus.control_rect,
                )
                x, y = self._apply_follow_offsets(x, y, focus.work_area, bw, bh)
                with self._lock:
                    if self._app_state == AppState.RECORDING and self._enabled and self._floating_mode == "follow_caret":
                        self._last_focus = focus
                        self._last_focus_mono = time.monotonic()
                        self._enqueue("show_at", (x, y, scale))
                return

            anchor = self._locator.locate()
            cx = (anchor.rect[0] + anchor.rect[2]) // 2
            cy = (anchor.rect[1] + anchor.rect[3]) // 2
            scale = get_dpi_scale_for_point(cx, cy)
            bw, bh = self._compute_mode_dimensions("follow_caret", AppState.RECORDING, scale)
            x, y = compute_floating_mic_pos(
                anchor_rect=anchor.rect,
                work_area=anchor.work_area,
                btn_w=bw,
                btn_h=bh,
                anchor_kind="caret" if anchor.source in ("caret", "cursor", "uia_cursor") else "uia_edit",
            )
            x, y = self._apply_follow_offsets(x, y, anchor.work_area, bw, bh)
            with self._lock:
                if self._app_state == AppState.RECORDING and self._enabled and self._floating_mode == "follow_caret":
                    self._enqueue("show_at", (x, y, scale))
        except Exception as exc:
            logger.debug("热键开录同步展示悬浮停止钮异常: %s", exc)

    def _poll_loop(self) -> None:
        miss_streak = 0
        last_fg_hwnd = 0

        while True:
            with self._lock:
                if self._stopping:
                    return
                enabled = self._enabled
                state = self._app_state
                mode = self._floating_mode
                vis_mode = self._visibility_mode
                stealth_bar = self._stealth_show_recording_bar
                interval = self._poll_interval_sec

            if not enabled:
                miss_streak = 0
                self._poll_wake.wait(timeout=0.5)
                self._poll_wake.clear()
                continue

            # While recording or polishing: NEVER hide mid-recording!
            if state != AppState.IDLE:
                miss_streak = 0
                if state == AppState.RECORDING:
                    if mode == "follow_caret":
                        with self._lock:
                            need_show = self._enabled and not self._visible
                        if need_show:
                            self._show_for_active_recording()
                    elif mode == "cursor_follow":
                        with self._lock:
                            cursor_target = self._cursor_follow_target
                            cur_vis = self._visible
                            cur_anchor = self._cursor_anchor_kind
                            cur_x, cur_y = self._pos
                        if cursor_target == "mouse_always":
                            if not cur_vis or cur_anchor != "mouse":
                                with self._lock:
                                    self._cursor_anchor_kind = "mouse"
                                self._enqueue("refresh_layout", None)
                        elif not self._is_cursor_near_button(pad_px=2 if cur_anchor == "mouse" else 6):
                            try:
                                focus = self._locator.detect_editable_focus(
                                    exclude_hwnds=self._collect_exclude_hwnds()
                                )
                            except Exception:
                                focus = None
                            if focus is not None and focus.anchor_kind in ("caret", "uia_caret"):
                                new_x, new_y, scale, _ = self._compute_cursor_follow_placement(
                                    focus, AppState.RECORDING
                                )
                                move_dist = abs(new_x - cur_x) + abs(new_y - cur_y)
                                with self._lock:
                                    self._last_focus = focus
                                    self._last_focus_mono = time.monotonic()
                                    still_rec = (
                                        self._enabled
                                        and self._app_state == AppState.RECORDING
                                        and self._floating_mode == "cursor_follow"
                                    )
                                    if still_rec:
                                        self._cursor_anchor_kind = "caret"
                                if still_rec and (not cur_vis or cur_anchor != "caret" or move_dist > 10):
                                    self._enqueue("show_at", (new_x, new_y, scale))
                            else:
                                with self._lock:
                                    still_rec = (
                                        self._enabled
                                        and self._app_state == AppState.RECORDING
                                        and self._floating_mode == "cursor_follow"
                                    )
                                    need_switch = still_rec and (not cur_vis or cur_anchor != "mouse")
                                    if need_switch:
                                        self._cursor_anchor_kind = "mouse"
                                if need_switch:
                                    self._enqueue("refresh_layout", None)
                    elif mode == "stealth":
                        if stealth_bar:
                            with self._lock:
                                need_show = not self._visible
                            if need_show:
                                self._enqueue("refresh_layout", None)
                        else:
                            with self._lock:
                                cur_v = self._visible
                            if cur_v:
                                self._enqueue("hide", None)
                    else:
                        with self._lock:
                            need_show = not self._visible
                        if need_show:
                            self._enqueue("refresh_layout", None)
                self._poll_wake.wait(timeout=0.20)
                self._poll_wake.clear()
                continue

            # IDLE state:
            if mode == "stealth":
                with self._lock:
                    cur_v = self._visible
                if cur_v:
                    self._enqueue("hide", None)
                self._poll_wake.wait(timeout=0.4)
                self._poll_wake.clear()
                continue

            # If visibility is recording_only, stay hidden in IDLE (unless briefly previewing cursor offset)
            if vis_mode == "recording_only":
                with self._lock:
                    cur_v = self._visible
                    preview_active = mode == "cursor_follow" and time.monotonic() < self._cursor_offset_preview_until
                if cur_v and not preview_active:
                    self._enqueue("hide", None)
                self._poll_wake.wait(timeout=0.35)
                self._poll_wake.clear()
                continue

            # Don't jump around while user is dragging/selecting with left mouse button
            if _user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000:
                self._poll_wake.wait(timeout=0.10)
                self._poll_wake.clear()
                continue

            # Mode 2: cursor_follow (prefer exact text caret -> graceful mouse pointer fallback)
            if mode == "cursor_follow":
                with self._lock:
                    cursor_target = self._cursor_follow_target
                    cur_vis = self._visible
                    cur_anchor = self._cursor_anchor_kind
                    cur_x, cur_y = self._pos
                # In mouse-follow mode the icon sits at px + mouse_gap_x (~18px), so only freeze
                # when the pointer actually enters the icon bounds (pad=2); in caret mode pad=6
                # keeps caret typing responsive while freezing as soon as the user aims to click.
                if self._is_cursor_near_button(pad_px=2 if cur_anchor == "mouse" else 6):
                    self._poll_wake.wait(timeout=0.10)
                    self._poll_wake.clear()
                    continue

                if cursor_target == "mouse_always":
                    if vis_mode == "always":
                        if not cur_vis or cur_anchor != "mouse":
                            with self._lock:
                                self._cursor_anchor_kind = "mouse"
                            self._enqueue("refresh_layout", None)
                        try:
                            focus = self._locator.detect_editable_focus(
                                exclude_hwnds=self._collect_exclude_hwnds()
                            )
                            if focus is not None:
                                with self._lock:
                                    self._last_focus = focus
                                    self._last_focus_mono = time.monotonic()
                        except Exception:
                            pass
                        self._poll_wake.wait(timeout=max(interval, 0.28))
                        self._poll_wake.clear()
                        continue
                    # focus_only + mouse_always
                    try:
                        focus = self._locator.detect_editable_focus(
                            exclude_hwnds=self._collect_exclude_hwnds()
                        )
                    except Exception:
                        focus = None
                    if focus is not None:
                        miss_streak = 0
                        last_fg_hwnd = focus.fg_hwnd
                        with self._lock:
                            self._last_focus = focus
                            self._last_focus_mono = time.monotonic()
                            self._cursor_anchor_kind = "mouse"
                            need_show = self._enabled and self._app_state == AppState.IDLE and not self._visible
                        if need_show:
                            self._enqueue("refresh_layout", None)
                    else:
                        fg_now = int(_user32.GetForegroundWindow() or 0)
                        if fg_now != last_fg_hwnd:
                            miss_streak = 2
                            last_fg_hwnd = fg_now
                        else:
                            miss_streak += 1
                        if miss_streak >= 2:
                            with self._lock:
                                preview_active = time.monotonic() < self._cursor_offset_preview_until
                                should_hide = (
                                    self._visible
                                    and self._app_state == AppState.IDLE
                                    and not preview_active
                                )
                            if should_hide:
                                self._enqueue("hide", None)
                    self._poll_wake.wait(timeout=interval)
                    self._poll_wake.clear()
                    continue

                # cursor_target == "caret_first"
                try:
                    focus = self._locator.detect_editable_focus(
                        exclude_hwnds=self._collect_exclude_hwnds()
                    )
                except Exception as exc:
                    logger.debug("cursor_follow 检测可编辑焦点异常: %s", exc)
                    focus = None

                if focus is not None:
                    miss_streak = 0
                    fg_changed = focus.fg_hwnd != last_fg_hwnd
                    last_fg_hwnd = focus.fg_hwnd
                    new_x, new_y, scale, anchor_kind = self._compute_cursor_follow_placement(
                        focus, AppState.IDLE
                    )
                    with self._lock:
                        self._last_focus = focus
                        self._last_focus_mono = time.monotonic()
                        still_idle_enabled = (
                            self._enabled
                            and self._app_state == AppState.IDLE
                            and self._floating_mode == "cursor_follow"
                        )
                        if still_idle_enabled:
                            self._cursor_anchor_kind = anchor_kind
                    if still_idle_enabled:
                        move_dist = abs(new_x - cur_x) + abs(new_y - cur_y)
                        if not cur_vis or cur_anchor != anchor_kind or fg_changed or (
                            anchor_kind == "caret" and move_dist > 8
                        ):
                            self._enqueue("show_at", (new_x, new_y, scale))
                else:
                    fg_now = int(_user32.GetForegroundWindow() or 0)
                    if fg_now != last_fg_hwnd:
                        miss_streak = 2
                        last_fg_hwnd = fg_now
                    else:
                        miss_streak += 1
                    if vis_mode == "always":
                        with self._lock:
                            still_idle = (
                                self._enabled
                                and self._app_state == AppState.IDLE
                                and self._floating_mode == "cursor_follow"
                            )
                            need_switch = still_idle and (not cur_vis or cur_anchor != "mouse")
                            if need_switch:
                                self._cursor_anchor_kind = "mouse"
                        if need_switch:
                            self._enqueue("refresh_layout", None)
                    elif miss_streak >= 2:
                        with self._lock:
                            preview_active = time.monotonic() < self._cursor_offset_preview_until
                            should_hide = (
                                self._visible
                                and self._app_state == AppState.IDLE
                                and not preview_active
                            )
                        if should_hide:
                            self._enqueue("hide", None)

                self._poll_wake.wait(timeout=interval)
                self._poll_wake.clear()
                continue

            # Non-caret modes (free_orb / dynamic_island / edge_dock):
            if mode != "follow_caret":
                if vis_mode == "always":
                    with self._lock:
                        need_show = not self._visible
                    if need_show:
                        self._enqueue("refresh_layout", None)
                    # Still opportunistically cache editable focus when user types, at lower cadence
                    try:
                        focus = self._locator.detect_editable_focus(exclude_hwnds=self._collect_exclude_hwnds())
                        if focus is not None:
                            with self._lock:
                                self._last_focus = focus
                                self._last_focus_mono = time.monotonic()
                    except Exception:
                        pass
                    self._poll_wake.wait(timeout=max(interval, 0.32))
                    self._poll_wake.clear()
                    continue

                # vis_mode == "focus_only" for non-caret modes
                if self._is_cursor_near_button(pad_px=16):
                    self._poll_wake.wait(timeout=0.10)
                    self._poll_wake.clear()
                    continue
                try:
                    focus = self._locator.detect_editable_focus(exclude_hwnds=self._collect_exclude_hwnds())
                except Exception:
                    focus = None
                if focus is not None:
                    miss_streak = 0
                    last_fg_hwnd = focus.fg_hwnd
                    with self._lock:
                        self._last_focus = focus
                        self._last_focus_mono = time.monotonic()
                        need_show = self._enabled and self._app_state == AppState.IDLE and not self._visible
                    if need_show:
                        self._enqueue("refresh_layout", None)
                else:
                    fg_now = int(_user32.GetForegroundWindow() or 0)
                    if fg_now != last_fg_hwnd:
                        miss_streak = 2
                        last_fg_hwnd = fg_now
                    else:
                        miss_streak += 1
                    if miss_streak >= 2:
                        with self._lock:
                            should_hide = self._visible and self._app_state == AppState.IDLE
                        if should_hide:
                            self._enqueue("hide", None)
                self._poll_wake.wait(timeout=interval)
                self._poll_wake.clear()
                continue

            # Mode 1: follow_caret (original smart caret/input-box tracking + offset + visibility_mode)
            if self._is_cursor_near_button(pad_px=16):
                self._poll_wake.wait(timeout=0.10)
                self._poll_wake.clear()
                continue

            try:
                focus = self._locator.detect_editable_focus(
                    exclude_hwnds=self._collect_exclude_hwnds()
                )
            except Exception as exc:
                logger.debug("检测可编辑输入框焦点异常: %s", exc)
                focus = None

            if focus is not None:
                miss_streak = 0
                fg_changed = focus.fg_hwnd != last_fg_hwnd
                last_fg_hwnd = focus.fg_hwnd
                cx = (focus.anchor_rect[0] + focus.anchor_rect[2]) // 2
                cy = (focus.anchor_rect[1] + focus.anchor_rect[3]) // 2
                scale = get_dpi_scale_for_point(cx, cy)
                bw, bh = self._compute_mode_dimensions("follow_caret", AppState.IDLE, scale)
                new_x, new_y = compute_floating_mic_pos(
                    anchor_rect=focus.anchor_rect,
                    work_area=focus.work_area,
                    btn_w=bw,
                    btn_h=bh,
                    anchor_kind=focus.anchor_kind,
                    control_rect=focus.control_rect,
                )
                new_x, new_y = self._apply_follow_offsets(new_x, new_y, focus.work_area, bw, bh)

                with self._lock:
                    self._last_focus = focus
                    self._last_focus_mono = time.monotonic()
                    still_idle_enabled = (
                        self._enabled
                        and self._app_state == AppState.IDLE
                        and self._floating_mode == "follow_caret"
                    )
                    cur_vis = self._visible
                    cur_x, cur_y = self._pos
                    cur_sz = self._size_px

                if still_idle_enabled:
                    move_dist = abs(new_x - cur_x) + abs(new_y - cur_y)
                    if not cur_vis or cur_sz != bw or fg_changed or move_dist > 10:
                        self._enqueue("show_at", (new_x, new_y, scale))
            else:
                fg_now = int(_user32.GetForegroundWindow() or 0)
                if fg_now != last_fg_hwnd:
                    miss_streak = 2
                    last_fg_hwnd = fg_now
                else:
                    miss_streak += 1

                if vis_mode == "always":
                    with self._lock:
                        need_show = self._enabled and self._app_state == AppState.IDLE and not self._visible
                    if need_show:
                        self._enqueue("refresh_layout", None)
                elif miss_streak >= 2:
                    with self._lock:
                        should_hide = self._visible and self._app_state == AppState.IDLE
                    if should_hide:
                        self._enqueue("hide", None)

            self._poll_wake.wait(timeout=interval)
            self._poll_wake.clear()

    # ------------------------------------------------------------------
    # Win32 UI Thread Internals
    # ------------------------------------------------------------------

    def _ui_thread_main(self) -> None:
        hwnd = 0
        class_registered = False
        try:
            enable_dpi_awareness()
            self._hinstance = int(_kernel32.GetModuleHandleW(None) or 0)
            self._cursor_hand = int(_user32.LoadCursorW(None, ctypes.c_void_p(_IDC_HAND)) or 0)
            self._cursor_arrow = int(_user32.LoadCursorW(None, ctypes.c_void_p(_IDC_ARROW)) or 0)
            self._cursor_move = int(_user32.LoadCursorW(None, ctypes.c_void_p(_IDC_SIZEALL)) or 0)

            self._wndproc_ref = _WNDPROC(self._wndproc)
            wc = _WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
            wc.style = 0x0003
            wc.lpfnWndProc = self._wndproc_ref
            wc.cbClsExtra = 0
            wc.cbWndExtra = 0
            wc.hInstance = self._hinstance
            wc.hIcon = None
            wc.hCursor = self._cursor_hand or self._cursor_arrow
            wc.hbrBackground = None
            wc.lpszMenuName = None
            wc.lpszClassName = self._class_name
            wc.hIconSm = None

            atom = _user32.RegisterClassExW(ctypes.byref(wc))
            if not atom:
                raise ctypes.WinError(ctypes.get_last_error())
            class_registered = True

            hwnd = int(
                _user32.CreateWindowExW(
                    _REQUIRED_EX_STYLE,
                    self._class_name,
                    "OrcaVoiceFloatingMic",
                    _WS_POPUP,
                    -2000,
                    -2000,
                    self._size_px,
                    self._size_px,
                    None,
                    None,
                    self._hinstance,
                    None,
                )
                or 0
            )
            if not hwnd:
                raise ctypes.WinError(ctypes.get_last_error())

            self._hwnd = hwnd
            self._enforce_ex_styles()
            self._render_layered()

            logger.info(
                "FloatingMicButton 已就绪 (hwnd=%d, ex=0x%08X, mode=%s, enabled=%s)",
                hwnd,
                self._ex_style,
                self._floating_mode,
                self._enabled,
            )
        except Exception as exc:
            self._init_error = exc
            if hwnd:
                try:
                    _user32.DestroyWindow(hwnd)
                except Exception:
                    pass
            if class_registered:
                try:
                    _user32.UnregisterClassW(self._class_name, self._hinstance)
                except Exception:
                    pass
            self._ready_event.set()
            return

        self._ready_event.set()

        msg = _MSG()
        try:
            while True:
                ret = _user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                _user32.TranslateMessage(ctypes.byref(msg))
                _user32.DispatchMessageW(ctypes.byref(msg))
        except Exception:
            logger.exception("FloatingMicButton Win32 消息循环异常")
        finally:
            for tid in (_ANIM_TIMER_ID, _DRAG_TIMER_ID, _CURSOR_FOLLOW_TIMER_ID):
                if self._hwnd:
                    try:
                        _user32.KillTimer(self._hwnd, tid)
                    except Exception:
                        pass
            self._anim_running = False
            self._cursor_timer_running = False
            self._drag_active = False
            if self._hwnd:
                try:
                    _user32.DestroyWindow(self._hwnd)
                except Exception:
                    pass
                self._hwnd = 0
            if class_registered:
                try:
                    _user32.UnregisterClassW(self._class_name, self._hinstance)
                except Exception:
                    pass
            with self._lock:
                self._visible = False

    def _enforce_ex_styles(self) -> None:
        if not self._hwnd:
            return
        ex = int(_GetWindowLongPtr(self._hwnd, _GWL_EXSTYLE))
        new_ex = (ex | _REQUIRED_EX_STYLE) & ~_WS_EX_APPWINDOW
        if new_ex != ex:
            _SetWindowLongPtr(self._hwnd, _GWL_EXSTYLE, new_ex)
        self._ex_style = int(_GetWindowLongPtr(self._hwnd, _GWL_EXSTYLE))

    def _query_live_levels(self) -> list[float] | None:
        with self._lock:
            getter = self._active_levels_getter or self._levels_getter
            state = self._app_state
        if getter is None or state != AppState.RECORDING:
            return None
        try:
            res = getter()
            if isinstance(res, tuple) and len(res) >= 1 and isinstance(res[0], list):
                return res[0]
        except Exception:
            pass
        return None

    def _get_bgra_frame(self) -> bytes:
        """Return premultiplied BGRA bytes for the current frame (compat API for unit tests)."""
        _, _, raw = self._get_bgra_frame_with_size()
        return raw

    def _get_bgra_frame_with_size(self) -> tuple[int, int, bytes]:
        with self._lock:
            state = self._app_state
            mode = self._floating_mode
            bw, bh = self._win_size
            side = self._edge_dock_side
            engine_lbl = self._engine_label
            preview = self._preview_text
            rec_st_txt = self._rec_status_text
            rec_st_kind = self._rec_status_kind
            rec_start = self._rec_start_mono

        elapsed = max(0.0, time.monotonic() - rec_start) if (state == AppState.RECORDING and rec_start > 0.0) else 0.0
        phase = (time.monotonic() - self._anim_start_mono) * 5.0

        # Modes 1, 2 & 3: unified circular orb (follow_caret / cursor_follow / free_orb)
        if mode in ("follow_caret", "cursor_follow", "free_orb"):
            sz = max(28, bw)
            if state == AppState.IDLE:
                key = ("orb", sz, state, self._hovered, self._pressed)
                cached = self._static_cache.get(key)
                if cached is None:
                    if len(self._static_cache) > 32:
                        self._static_cache.clear()
                    cached = render_floating_mic_bgra(
                        sz, state, hovered=self._hovered, pressed=self._pressed, pulse_phase=0.0
                    )
                    self._static_cache[key] = cached
                return sz, sz, cached

            steps = self._anim_cache_steps
            period = (2.0 * math.pi / 1.4) if state == AppState.POLISHING else (2.0 * math.pi)
            bucket = int(round(((phase % period) / period) * steps)) % steps
            anim_key = ("orb", sz, state, self._hovered, self._pressed, bucket)
            cached_anim = self._anim_cache.get(anim_key)
            if cached_anim is None:
                if len(self._anim_cache) >= 96:
                    stale = [k for k in self._anim_cache if k[1] != sz]
                    if stale:
                        for sk in stale:
                            self._anim_cache.pop(sk, None)
                    else:
                        for sk in list(self._anim_cache.keys())[:48]:
                            self._anim_cache.pop(sk, None)
                q_phase = bucket * (period / float(steps))
                cached_anim = render_floating_mic_bgra(
                    sz, state, hovered=self._hovered, pressed=self._pressed, pulse_phase=q_phase
                )
                self._anim_cache[anim_key] = cached_anim
            return sz, sz, cached_anim

        # Mode 4: Dynamic Island
        if mode == "dynamic_island":
            if state == AppState.IDLE:
                key = ("island", bw, bh, self._hovered, self._pressed, engine_lbl)
                cached = self._static_cache.get(key)
                if cached is None:
                    if len(self._static_cache) > 32:
                        self._static_cache.clear()
                    cached = render_dynamic_island_bgra(
                        bw,
                        bh,
                        state,
                        hovered=self._hovered,
                        pressed=self._pressed,
                        engine_label=engine_lbl,
                    )
                    self._static_cache[key] = cached
                return bw, bh, cached
            levels = self._query_live_levels()
            raw = render_dynamic_island_bgra(
                bw,
                bh,
                state,
                hovered=self._hovered,
                pressed=self._pressed,
                pulse_phase=phase,
                levels=levels,
                elapsed_sec=elapsed,
                status_text=rec_st_txt,
                status_kind=rec_st_kind,
                preview_text=preview,
                engine_label=engine_lbl,
            )
            return bw, bh, raw

        # Mode 5: Edge Dock
        if mode == "edge_dock":
            expanded = self._hovered or self._drag_active or (state != AppState.IDLE)
            if state == AppState.IDLE:
                key = ("edge", bw, bh, side, expanded, self._hovered, self._pressed)
                cached = self._static_cache.get(key)
                if cached is None:
                    if len(self._static_cache) > 32:
                        self._static_cache.clear()
                    cached = render_edge_dock_bgra(
                        bw,
                        bh,
                        state,
                        side=side,
                        expanded=expanded,
                        hovered=self._hovered,
                        pressed=self._pressed,
                    )
                    self._static_cache[key] = cached
                return bw, bh, cached
            levels = self._query_live_levels()
            raw = render_edge_dock_bgra(
                bw,
                bh,
                state,
                side=side,
                expanded=True,
                hovered=self._hovered,
                pressed=self._pressed,
                pulse_phase=phase,
                levels=levels,
                elapsed_sec=elapsed,
            )
            return bw, bh, raw

        # Mode 6: Stealth minimal recording bar
        levels = self._query_live_levels()
        raw = render_stealth_bar_bgra(
            bw,
            bh,
            state,
            hovered=self._hovered,
            pressed=self._pressed,
            pulse_phase=phase,
            levels=levels,
            elapsed_sec=elapsed,
            status_kind=rec_st_kind,
        )
        return bw, bh, raw

    def _render_layered(self) -> None:
        hwnd = self._hwnd
        if not hwnd:
            return
        with self._lock:
            x, y = self._pos
            opacity = self._opacity
            state = self._app_state

        bw, bh, bgra_bytes = self._get_bgra_frame_with_size()
        if len(bgra_bytes) != bw * bh * 4:
            return

        screen_dc = _user32.GetDC(None)
        if not screen_dc:
            return
        mem_dc = _gdi32.CreateCompatibleDC(screen_dc)
        if not mem_dc:
            _user32.ReleaseDC(None, screen_dc)
            return

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = bw
        bmi.bmiHeader.biHeight = -bh  # Top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB

        bits_ptr = ctypes.c_void_p()
        hbmp = _gdi32.CreateDIBSection(
            mem_dc,
            ctypes.byref(bmi),
            _DIB_RGB_COLORS,
            ctypes.byref(bits_ptr),
            None,
            0,
        )
        if not hbmp or not bits_ptr.value:
            _gdi32.DeleteDC(mem_dc)
            _user32.ReleaseDC(None, screen_dc)
            return

        old_bmp = _gdi32.SelectObject(mem_dc, hbmp)
        try:
            ctypes.memmove(bits_ptr.value, bgra_bytes, len(bgra_bytes))
            pt_dst = wintypes.POINT(int(x), int(y))
            pt_src = wintypes.POINT(0, 0)
            size_obj = wintypes.SIZE(bw, bh)
            # Slightly brighten opacity on hover or while recording so active cues stay crystal clear
            eff_op = max(opacity, 0.88) if (self._hovered or state != AppState.IDLE) else opacity
            const_alpha = max(60, min(255, int(round(eff_op * 255.0))))
            blend = _BLENDFUNCTION(_AC_SRC_OVER, 0, const_alpha, _AC_SRC_ALPHA)
            _user32.UpdateLayeredWindow(
                hwnd,
                screen_dc,
                ctypes.byref(pt_dst),
                ctypes.byref(size_obj),
                mem_dc,
                ctypes.byref(pt_src),
                0,
                ctypes.byref(blend),
                _ULW_ALPHA,
            )
        finally:
            _gdi32.SelectObject(mem_dc, old_bmp)
            _gdi32.DeleteObject(hbmp)
            _gdi32.DeleteDC(mem_dc)
            _user32.ReleaseDC(None, screen_dc)

    def _sync_anim_timer(self) -> None:
        if not self._hwnd:
            return
        with self._lock:
            need_anim = self._visible and self._app_state in (AppState.RECORDING, AppState.POLISHING)
        if need_anim and not self._anim_running:
            self._anim_start_mono = time.monotonic()
            _user32.SetTimer(self._hwnd, _ANIM_TIMER_ID, 50, None)
            self._anim_running = True
        elif not need_anim and self._anim_running:
            _user32.KillTimer(self._hwnd, _ANIM_TIMER_ID)
            self._anim_running = False

    def _sync_cursor_follow_timer(self) -> None:
        if not self._hwnd:
            return
        with self._lock:
            need_cursor = (
                self._visible
                and self._floating_mode == "cursor_follow"
                and self._cursor_anchor_kind == "mouse"
            )
        if need_cursor and not self._cursor_timer_running:
            _user32.SetTimer(self._hwnd, _CURSOR_FOLLOW_TIMER_ID, 20, None)
            self._cursor_timer_running = True
        elif not need_cursor and self._cursor_timer_running:
            _user32.KillTimer(self._hwnd, _CURSOR_FOLLOW_TIMER_ID)
            self._cursor_timer_running = False

    def _tick_cursor_follow_ui(self) -> None:
        if not self._hwnd or not self._cursor_timer_running:
            return
        now = time.monotonic()
        with self._lock:
            if (
                not self._visible
                or self._floating_mode != "cursor_follow"
                or self._cursor_anchor_kind != "mouse"
            ):
                self._sync_cursor_follow_timer()
                return
            bx, by = self._pos
            bw, bh = self._win_size
            cur_dpi = self._dpi_scale
            state = self._app_state
            vis_mode = self._visibility_mode
            preview_until = self._cursor_offset_preview_until
            ox = self._cursor_follow_offset_x
            oy = self._cursor_follow_offset_y
            preview_expired = (
                preview_until > 0.0
                and now >= preview_until
                and state == AppState.IDLE
                and vis_mode != "always"
            )
            if preview_expired:
                self._cursor_offset_preview_until = 0.0

        if preview_expired:
            self._refresh_layout_ui()
            return

        if self._pressed:
            return

        pt = wintypes.POINT()
        if not _user32.GetCursorPos(ctypes.byref(pt)):
            return
        px, py = int(pt.x), int(pt.y)
        # In IDLE mouse-follow mode, freeze if pointer lands directly inside the badge so a direct click lands cleanly;
        # during RECORDING, track smoothly in all 360 degrees (including down-right) without getting stuck!
        if state == AppState.IDLE and (bx - 2) <= px <= (bx + bw + 2) and (by - 2) <= py <= (by + bh + 2):
            return

        wa = get_monitor_work_area_for_point(px, py)
        dpi = get_dpi_scale_for_point(px, py)
        if abs(dpi - cur_dpi) > 0.05:
            nbw, nbh = self._compute_mode_dimensions("cursor_follow", state, dpi, hovered=self._hovered)
            nx, ny, _ = compute_cursor_badge_pos(None, (px, py), wa, nbw, nbh, offset_x=ox, offset_y=oy)
            self._apply_window_placement_ui(nx, ny, nbw, nbh, dpi)
            return

        nx, ny, _ = compute_cursor_badge_pos(None, (px, py), wa, bw, bh, offset_x=ox, offset_y=oy)
        if nx != bx or ny != by:
            with self._lock:
                self._pos = (int(nx), int(ny))
            _user32.SetWindowPos(
                self._hwnd,
                _HWND_TOPMOST,
                int(nx),
                int(ny),
                0,
                0,
                _SWP_NOACTIVATE | _SWP_NOSIZE,
            )

    def _apply_window_placement_ui(self, x: int, y: int, bw: int, bh: int, dpi_scale: float) -> None:
        with self._lock:
            self._pos = (int(x), int(y))
            self._win_size = (int(bw), int(bh))
            self._size_px = int(max(bw, bh)) if bw == bh else int(bw)
            self._dpi_scale = float(dpi_scale)
            self._visible = True
        self._render_layered()
        if self._hwnd:
            self._enforce_ex_styles()
            _user32.ShowWindow(self._hwnd, _SW_SHOWNOACTIVATE)
            _user32.SetWindowPos(
                self._hwnd,
                _HWND_TOPMOST,
                int(x),
                int(y),
                int(bw),
                int(bh),
                _SWP_NOACTIVATE | _SWP_SHOWWINDOW,
            )
        self._sync_anim_timer()
        self._sync_cursor_follow_timer()

    def _hide_window_ui(self) -> None:
        self._hovered = False
        self._pressed = False
        self._pressed_mono = 0.0
        self._press_screen_rect = None
        self._tracking_leave = False
        self._stop_drag_timer_ui()
        if self._hwnd:
            _user32.ShowWindow(self._hwnd, _SW_HIDE)
        with self._lock:
            self._visible = False
        self._sync_anim_timer()
        self._sync_cursor_follow_timer()

    def _refresh_layout_ui(self) -> None:
        """Recompute size, position, and visibility for the active floating mode immediately."""
        with self._lock:
            enabled = self._enabled
            mode = self._floating_mode
            vis_mode = self._visibility_mode
            state = self._app_state
            stealth_bar = self._stealth_show_recording_bar
            free_x, free_y = self._free_pos_x, self._free_pos_y
            snap = self._free_edge_snap
            island_pos = self._island_position
            dock_side = self._edge_dock_side
            dock_ratio = self._edge_dock_y_ratio
            has_preview = bool((self._preview_text or "").strip())
            last_focus = self._last_focus
            focus_age = time.monotonic() - self._last_focus_mono
            in_offset_preview = (
                mode == "cursor_follow"
                and enabled
                and time.monotonic() < self._cursor_offset_preview_until
            )

        has_focus = last_focus is not None and focus_age < 2.5
        should_show = in_offset_preview or self._should_be_visible_now(
            enabled=enabled,
            mode=mode,
            vis_mode=vis_mode,
            state=state,
            has_active_focus=has_focus,
            stealth_bar=stealth_bar,
        )
        if not should_show:
            self._hide_window_ui()
            return

        if mode == "free_orb":
            if free_x is not None and free_y is not None:
                wa = get_monitor_work_area_for_point(free_x, free_y)
                dpi = get_dpi_scale_for_point(free_x, free_y)
            else:
                wa, dpi = self._get_active_monitor_work_area()
            bw, bh = self._compute_mode_dimensions(mode, state, dpi, hovered=self._hovered)
            x, y = compute_free_orb_pos(free_x, free_y, wa, bw, bh, snap_edges=snap)
            self._apply_window_placement_ui(x, y, bw, bh, dpi)
            return

        if mode == "dynamic_island":
            wa, dpi = self._get_active_monitor_work_area()
            bw, bh = self._compute_mode_dimensions(
                mode, state, dpi, hovered=self._hovered, has_preview=has_preview
            )
            x, y = compute_dynamic_island_pos(wa, bw, bh, position=island_pos)
            self._apply_window_placement_ui(x, y, bw, bh, dpi)
            return

        if mode == "edge_dock":
            wa, dpi = self._get_active_monitor_work_area()
            bw, bh = self._compute_mode_dimensions(
                mode, state, dpi, hovered=(self._hovered or self._drag_active)
            )
            x, y = compute_edge_dock_pos(wa, bw, bh, side=dock_side, y_ratio=dock_ratio)
            self._apply_window_placement_ui(x, y, bw, bh, dpi)
            return

        if mode == "stealth":
            wa, dpi = self._get_active_monitor_work_area()
            bw, bh = self._compute_mode_dimensions(mode, state, dpi, hovered=self._hovered)
            x, y = compute_stealth_bar_pos(wa, bw, bh)
            self._apply_window_placement_ui(x, y, bw, bh, dpi)
            return

        if mode == "cursor_follow":
            fg_now = int(_user32.GetForegroundWindow() or 0)
            focus_matches_fg = last_focus is not None and (
                (fg_now != 0 and fg_now == last_focus.fg_hwnd)
                or (fg_now == 0 and focus_age < 2.5)
            )
            fresh_focus = (
                last_focus
                if (
                    last_focus is not None
                    and (focus_matches_fg or (not in_offset_preview and focus_age < 2.5))
                )
                else None
            )
            x, y, dpi, anchor_kind = self._compute_cursor_follow_placement(fresh_focus, state)
            with self._lock:
                self._cursor_anchor_kind = anchor_kind
            bw, bh = self._compute_mode_dimensions(mode, state, dpi, hovered=self._hovered)
            self._apply_window_placement_ui(x, y, bw, bh, dpi)
            return

        # Mode 1: follow_caret
        if last_focus is not None:
            cx = (last_focus.anchor_rect[0] + last_focus.anchor_rect[2]) // 2
            cy = (last_focus.anchor_rect[1] + last_focus.anchor_rect[3]) // 2
            dpi = get_dpi_scale_for_point(cx, cy)
            bw, bh = self._compute_mode_dimensions("follow_caret", state, dpi)
            x, y = compute_floating_mic_pos(
                anchor_rect=last_focus.anchor_rect,
                work_area=last_focus.work_area,
                btn_w=bw,
                btn_h=bh,
                anchor_kind=last_focus.anchor_kind,
                control_rect=last_focus.control_rect,
            )
            x, y = self._apply_follow_offsets(x, y, last_focus.work_area, bw, bh)
            self._apply_window_placement_ui(x, y, bw, bh, dpi)
        elif vis_mode == "always" or state != AppState.IDLE:
            wa, dpi = self._get_active_monitor_work_area()
            bw, bh = self._compute_mode_dimensions("follow_caret", state, dpi)
            x, y = compute_free_orb_pos(None, None, wa, bw, bh, snap_edges=False)
            x, y = self._apply_follow_offsets(x, y, wa, bw, bh)
            self._apply_window_placement_ui(x, y, bw, bh, dpi)

    def _drain_commands_ui(self) -> None:
        while True:
            try:
                cmd, payload = self._cmd_queue.get_nowait()
            except queue.Empty:
                return

            if cmd == "quit":
                self._stop_drag_timer_ui()
                if self._hwnd:
                    _user32.ShowWindow(self._hwnd, _SW_HIDE)
                with self._lock:
                    self._visible = False
                _user32.PostQuitMessage(0)
                return

            if cmd == "hide":
                with self._lock:
                    if (
                        self._enabled
                        and self._app_state != AppState.IDLE
                        and not (self._floating_mode == "stealth" and not self._stealth_show_recording_bar)
                    ):
                        continue
                self._hide_window_ui()

            elif cmd == "show_at":
                x, y, scale = payload
                with self._lock:
                    mode = self._floating_mode
                    state = self._app_state
                bw, bh = self._compute_mode_dimensions(mode, state, float(scale), hovered=self._hovered)
                self._apply_window_placement_ui(int(x), int(y), bw, bh, float(scale))

            elif cmd == "refresh_layout":
                self._refresh_layout_ui()

            elif cmd == "redraw":
                if self._visible:
                    self._render_layered()

            elif cmd == "state":
                if not (_user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000):
                    self._pressed = False
                    self._pressed_mono = 0.0
                with self._lock:
                    st_now = self._app_state
                    is_en = self._enabled
                    mode = self._floating_mode
                    cur_vis = self._visible
                    cur_x, cur_y = self._pos
                    cur_w, cur_h = self._win_size
                if mode != "follow_caret":
                    self._refresh_layout_ui()
                elif st_now == AppState.RECORDING and is_en and not cur_vis and (cur_x != 0 or cur_y != 0):
                    self._apply_window_placement_ui(cur_x, cur_y, cur_w, cur_h, self._dpi_scale)
                elif cur_vis:
                    self._render_layered()
                    if st_now == AppState.RECORDING and self._hwnd:
                        _user32.SetWindowPos(
                            self._hwnd,
                            _HWND_TOPMOST,
                            0,
                            0,
                            0,
                            0,
                            _SWP_NOACTIVATE | _SWP_NOMOVE | _SWP_NOSIZE,
                        )
                self._sync_anim_timer()

            elif cmd == "bump_topmost":
                if self._hwnd and self._visible:
                    _user32.SetWindowPos(
                        self._hwnd,
                        _HWND_TOPMOST,
                        0,
                        0,
                        0,
                        0,
                        _SWP_NOACTIVATE | _SWP_NOMOVE | _SWP_NOSIZE,
                    )

    # ------------------------------------------------------------------
    # Non-Activating Drag Support (Mode 3 Free Orb & Mode 5 Edge Dock)
    # ------------------------------------------------------------------

    def _is_draggable_mode(self) -> bool:
        with self._lock:
            return self._floating_mode in ("free_orb", "edge_dock")

    def _start_drag_tracking_ui(self) -> None:
        if not self._hwnd or not self._is_draggable_mode():
            return
        pt = wintypes.POINT()
        if not _user32.GetCursorPos(ctypes.byref(pt)):
            return
        with self._lock:
            self._drag_start_pos = self._pos
        self._drag_start_cursor = (int(pt.x), int(pt.y))
        self._drag_active = True
        self._drag_moved = False
        _user32.SetTimer(self._hwnd, _DRAG_TIMER_ID, 16, None)

    def _stop_drag_timer_ui(self) -> None:
        if self._drag_active and self._hwnd:
            try:
                _user32.KillTimer(self._hwnd, _DRAG_TIMER_ID)
            except Exception:
                pass
        self._drag_active = False

    def _is_release_in_hit_bounds_ui(
        self,
        client_x: int | None = None,
        client_y: int | None = None,
        pad_px: int = 16,
    ) -> bool:
        """Check generously whether pointer release landed on (or right beside) the floating widget."""
        with self._lock:
            bw, bh = self._win_size
            bx, by = self._pos
        if client_x is not None and client_y is not None:
            if -pad_px <= client_x <= bw + pad_px and -pad_px <= client_y <= bh + pad_px:
                return True
        pt = wintypes.POINT()
        if _user32.GetCursorPos(ctypes.byref(pt)):
            px, py = int(pt.x), int(pt.y)
            if self._hwnd:
                rc = wintypes.RECT()
                if _user32.GetWindowRect(self._hwnd, ctypes.byref(rc)) and rc.right > rc.left and rc.bottom > rc.top:
                    if (
                        rc.left - pad_px <= px <= rc.right + pad_px
                        and rc.top - pad_px <= py <= rc.bottom + pad_px
                    ):
                        return True
            if (bx - pad_px) <= px <= (bx + bw + pad_px) and (by - pad_px) <= py <= (by + bh + pad_px):
                return True
            if self._press_screen_rect is not None:
                rl, rt, rr, rb = self._press_screen_rect
                if (rl - pad_px) <= px <= (rr + pad_px) and (rt - pad_px) <= py <= (rb + pad_px):
                    return True
        return False

    def _tick_drag_ui(self) -> None:
        if not self._drag_active or not self._hwnd:
            return
        lbtn_down = bool(_user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000)
        pt = wintypes.POINT()
        if not _user32.GetCursorPos(ctypes.byref(pt)):
            if not lbtn_down:
                if self._drag_moved:
                    self._finish_drag_ui()
                else:
                    self._stop_drag_timer_ui()
            return

        dx = int(pt.x) - self._drag_start_cursor[0]
        dy = int(pt.y) - self._drag_start_cursor[1]
        with self._lock:
            mode = self._floating_mode
            bw, bh = self._win_size
            dock_side = self._edge_dock_side
            dpi_scale = self._dpi_scale

        if not self._drag_moved:
            # Generous DPI-scaled drag threshold so 2~6px hand jitter NEVER gets mistaken for drag!
            if mode == "edge_dock":
                vert_thresh = max(10.0, 10.0 * dpi_scale)
                if abs(dy) >= vert_thresh and abs(dy) >= abs(dx) * 1.2:
                    self._drag_moved = True
            else:
                dist_thresh = max(8.0, 8.0 * dpi_scale)
                if math.hypot(dx, dy) >= dist_thresh:
                    self._drag_moved = True

        if self._drag_moved:
            wa = get_monitor_work_area_for_point(int(pt.x), int(pt.y))
            m_left, m_top, m_right, m_bottom = wa
            if mode == "free_orb":
                nx = max(m_left + 4, min(max(m_left + 4, m_right - bw - 4), self._drag_start_pos[0] + dx))
                ny = max(m_top + 4, min(max(m_top + 4, m_bottom - bh - 4), self._drag_start_pos[1] + dy))
            else:
                # edge_dock: slide smoothly along docked side
                nx = m_left if dock_side == "left" else (m_right - bw)
                ny = max(m_top + 12, min(max(m_top + 12, m_bottom - bh - 12), self._drag_start_pos[1] + dy))

            with self._lock:
                self._pos = (int(nx), int(ny))
            _user32.SetWindowPos(
                self._hwnd,
                _HWND_TOPMOST,
                int(nx),
                int(ny),
                0,
                0,
                _SWP_NOACTIVATE | _SWP_NOSIZE,
            )

        if not lbtn_down:
            if self._drag_moved:
                self._finish_drag_ui()
            else:
                # Mouse released BEFORE WM_LBUTTONUP (or cursor drifted slightly off edge):
                # Do NOT swallow the click! Stop drag timer and dispatch click cleanly once.
                self._stop_drag_timer_ui()
                self._pressed = False
                self._render_layered()
                if (
                    self._press_id > 0
                    and self._press_id != self._press_dispatched_id
                    and self._pressed_mono > 0.0
                    and (time.monotonic() - self._pressed_mono) < 1.5
                    and self._is_release_in_hit_bounds_ui(pad_px=16)
                ):
                    self._press_dispatched_id = self._press_id
                    self._pressed_mono = 0.0
                    self._press_screen_rect = None
                    self._dispatch_toggle()

    def _finish_drag_ui(self) -> bool:
        """Finalize drag: apply soft edge snap, persist new coordinates. Returns True if drag occurred."""
        was_moved = self._drag_moved
        self._stop_drag_timer_ui()
        self._drag_moved = False

        if not was_moved:
            # CRITICAL: Do NOT wipe _pressed / _pressed_mono when no drag occurred,
            # so _WM_LBUTTONUP always recognizes a normal click!
            return False

        self._pressed = False
        self._pressed_mono = 0.0
        self._press_screen_rect = None
        self._press_dispatched_id = self._press_id

        with self._lock:
            mode = self._floating_mode
            x, y = self._pos
            bw, bh = self._win_size
            snap = self._free_edge_snap
            dock_side = self._edge_dock_side
            self._drag_count += 1

        wa = get_monitor_work_area_for_point(x + bw // 2, y + bh // 2)
        updates: dict[str, Any] = {}
        if mode == "free_orb":
            fx, fy = compute_free_orb_pos(x, y, wa, bw, bh, snap_edges=snap)
            with self._lock:
                self._free_pos_x = fx
                self._free_pos_y = fy
                self._pos = (fx, fy)
            if self._hwnd:
                _user32.SetWindowPos(
                    self._hwnd, _HWND_TOPMOST, fx, fy, 0, 0, _SWP_NOACTIVATE | _SWP_NOSIZE
                )
            updates = {"free_pos_x": fx, "free_pos_y": fy}
        elif mode == "edge_dock":
            m_left, m_top, m_right, m_bottom = wa
            avail_h = max(1, (m_bottom - m_top) - bh - 24)
            ratio = round(max(0.08, min(0.92, (y - (m_top + 12)) / float(avail_h))), 3)
            fx, fy = compute_edge_dock_pos(wa, bw, bh, side=dock_side, y_ratio=ratio)
            with self._lock:
                self._edge_dock_y_ratio = ratio
                self._pos = (fx, fy)
            if self._hwnd:
                _user32.SetWindowPos(
                    self._hwnd, _HWND_TOPMOST, fx, fy, 0, 0, _SWP_NOACTIVATE | _SWP_NOSIZE
                )
            updates = {"edge_dock_y_ratio": ratio}

        self._render_layered()
        if updates and self._on_position_changed is not None:
            threading.Thread(
                target=self._safe_notify_position_changed,
                args=(updates,),
                name="voice-floating-pos-save",
                daemon=True,
            ).start()
        return True

    def _safe_notify_position_changed(self, updates: dict[str, Any]) -> None:
        cb = self._on_position_changed
        if cb is None:
            return
        try:
            cb(updates)
        except Exception:
            logger.exception("保存悬浮窗拖拽坐标回调异常")

    # ------------------------------------------------------------------
    # Click Dispatch & Win32 WndProc
    # ------------------------------------------------------------------

    def _dispatch_toggle(self) -> None:
        now = time.monotonic()
        with self._lock:
            if self._stopping:
                return
            if self._app_state == AppState.POLISHING:
                return
            if now - self._last_click_mono < 0.22:
                return
            self._last_click_mono = now
            self._click_count += 1
        threading.Thread(
            target=self._safe_call_toggle,
            name="voice-mic-click-toggle",
            daemon=True,
        ).start()

    def _safe_call_toggle(self) -> None:
        try:
            self._on_toggle()
        except Exception:
            logger.exception("悬浮麦按钮点击切换录音回调异常")

    def _safe_call_cancel(self) -> None:
        if self._on_cancel is None:
            return
        try:
            self._on_cancel()
        except Exception:
            logger.exception("悬浮麦按钮右键取消回调异常")

    def _wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        if msg == _WM_APP_WAKE:
            self._drain_commands_ui()
            return 0

        # CRITICAL: Never allow mouse interaction or dragging to activate this window or steal focus!
        if msg == _WM_MOUSEACTIVATE:
            return _MA_NOACTIVATE

        if msg == _WM_NCACTIVATE:
            return 0

        if msg == _WM_NCHITTEST:
            return _HTCLIENT

        if msg == _WM_SETCURSOR:
            with self._lock:
                st = self._app_state
            if self._drag_moved and self._cursor_move:
                cur = self._cursor_move
            elif st == AppState.POLISHING:
                cur = self._cursor_arrow
            else:
                cur = self._cursor_hand or self._cursor_arrow
            if cur:
                _user32.SetCursor(cur)
            return 1

        if msg == _WM_MOUSEMOVE:
            if not self._tracking_leave:
                tme = _TRACKMOUSEEVENT(
                    cbSize=ctypes.sizeof(_TRACKMOUSEEVENT),
                    dwFlags=_TME_LEAVE,
                    hwndTrack=hwnd,
                    dwHoverTime=0,
                )
                _user32.TrackMouseEvent(ctypes.byref(tme))
                self._tracking_leave = True
            if not self._hovered:
                self._hovered = True
                with self._lock:
                    is_edge = self._floating_mode == "edge_dock" and self._app_state == AppState.IDLE
                if is_edge:
                    # Slide out edge-dock tab smoothly on hover!
                    self._refresh_layout_ui()
                else:
                    self._render_layered()
            return 0

        if msg == _WM_MOUSELEAVE:
            self._tracking_leave = False
            lbtn_down = bool(_user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000)
            if self._hovered or (self._pressed and not lbtn_down):
                self._hovered = False
                if not lbtn_down and not self._drag_active:
                    # Keep _pressed_mono intact briefly so a fast release arriving right after
                    # WM_MOUSELEAVE (e.g. during edge_dock slide-out or touchpad tap) is never dropped!
                    self._pressed = False
                with self._lock:
                    is_edge = self._floating_mode == "edge_dock" and self._app_state == AppState.IDLE
                if is_edge and not self._drag_active and not lbtn_down:
                    self._refresh_layout_ui()
                else:
                    self._render_layered()
            return 0

        if msg == _WM_LBUTTONDOWN:
            self._press_id += 1
            self._pressed_mono = time.monotonic()
            self._pressed = True
            rc = wintypes.RECT()
            if _user32.GetWindowRect(hwnd, ctypes.byref(rc)) and rc.right > rc.left and rc.bottom > rc.top:
                self._press_screen_rect = (int(rc.left), int(rc.top), int(rc.right), int(rc.bottom))
            else:
                with self._lock:
                    bx, by = self._pos
                    bw, bh = self._win_size
                self._press_screen_rect = (bx, by, bx + bw, by + bh)
            self._render_layered()
            if self._is_draggable_mode():
                self._start_drag_tracking_ui()
            return 0

        if msg == _WM_LBUTTONUP:
            if self._drag_active:
                if self._finish_drag_ui():
                    return 0
            already_dispatched = self._press_id > 0 and self._press_id == self._press_dispatched_id
            was_pressed = (not already_dispatched) and (
                self._pressed
                or (self._pressed_mono > 0.0 and (time.monotonic() - self._pressed_mono) < 1.5)
            )
            self._pressed = False
            self._pressed_mono = 0.0
            self._render_layered()
            if was_pressed:
                cx = ctypes.c_short(lparam & 0xFFFF).value
                cy = ctypes.c_short((lparam >> 16) & 0xFFFF).value
                if self._is_release_in_hit_bounds_ui(client_x=cx, client_y=cy, pad_px=16):
                    self._press_dispatched_id = self._press_id
                    self._press_screen_rect = None
                    self._dispatch_toggle()
                    return 0
            self._press_screen_rect = None
            return 0

        if msg == _WM_RBUTTONUP:
            with self._lock:
                is_rec = self._app_state == AppState.RECORDING
            if is_rec and self._on_cancel is not None:
                threading.Thread(
                    target=self._safe_call_cancel,
                    name="voice-mic-click-cancel",
                    daemon=True,
                ).start()
            return 0

        if msg == _WM_TIMER:
            if wparam == _DRAG_TIMER_ID:
                self._tick_drag_ui()
                return 0
            if wparam == _CURSOR_FOLLOW_TIMER_ID:
                self._tick_cursor_follow_ui()
                return 0
            if wparam == _ANIM_TIMER_ID:
                if self._visible:
                    self._render_layered()
                return 0

        if msg == _WM_DESTROY:
            return 0

        return int(_user32.DefWindowProcW(hwnd, msg, wparam, lparam))
