"""Non-focus floating HUD overlay (Orca / Typeless style) using tkinter + Win32.

Key guarantees:
- Strictly preserves foreground window focus (WS_EX_NOACTIVATE | WS_EX_TOPMOST |
  WS_EX_TOOLWINDOW, WM_MOUSEACTIVATE -> MA_NOACTIVATE, shown via SW_SHOWNOACTIVATE).
- Interactive click-to-stop during RECORDING: removes WS_EX_TRANSPARENT while recording
  so clicking anywhere on the visible waveform capsule or subtitle card stops recording
  and pastes without stealing focus (chroma-key pixels outside the capsule remain
  click-through); automatically restores WS_EX_TRANSPARENT in non-recording states
  (polishing / done / error / hidden) so status toasts never block clicks.
- Dynamically tracks the active text caret / focused input box across multiple high-DPI
  monitors (Per-Monitor V2 DPI aware, GetGUIThreadInfo -> UIAutomation -> Foreground/Cursor,
  clamped inside the target monitor's rcWork).
- Runs its own dedicated UI thread so all Tk calls stay single-threaded and
  never block pystray, audio callbacks, or hotkey hooks.
- Displays 30fps live FFT spectrum bars, pulsing status indicator, elapsed timer,
  minimalist click-to-stop cue, fast cloud finalizing shimmer, brief "已上屏" confirmation,
  crisp "网络超时，请重试" error toast, and real-time cloud subtitles.
"""

from __future__ import annotations

import ctypes
import logging
import math
import queue
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from ctypes import wintypes
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageTk

from .caret_locator import (
    AnchorResult,
    CaretLocator,
    compute_hud_window_pos,
    enable_dpi_awareness,
    get_monitor_work_area_for_point,
)

logger = logging.getLogger(__name__)

# Win32 constants
_GWL_EXSTYLE = -20
_GA_ROOT = 2
_HWND_TOPMOST = -1

_WS_EX_TOPMOST = 0x00000008
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_APPWINDOW = 0x00040000
_WS_EX_NOACTIVATE = 0x08000000

_SW_HIDE = 0
_SW_SHOWNOACTIVATE = 4

_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020
_SWP_SHOWWINDOW = 0x0040

_SPI_GETWORKAREA = 0x0030
_VK_LBUTTON = 0x01

# Transparent chroma key (near-black so dark capsule borders have zero bright fringe)
_TRANSPARENT_HEX = "#010101"
_TRANSPARENT_RGB = (1, 1, 1)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
_GetWindowLongPtr = _user32.GetWindowLongPtrW if _is_64 else _user32.GetWindowLongW
_SetWindowLongPtr = _user32.SetWindowLongPtrW if _is_64 else _user32.SetWindowLongW

_GetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int]
_GetWindowLongPtr.restype = ctypes.c_ssize_t
_SetWindowLongPtr.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
_SetWindowLongPtr.restype = ctypes.c_ssize_t
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.GetCursorPos.restype = wintypes.BOOL

_user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
_user32.GetAncestor.restype = wintypes.HWND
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
_user32.SystemParametersInfoW.argtypes = [
    wintypes.UINT,
    wintypes.UINT,
    ctypes.c_void_p,
    wintypes.UINT,
]
_user32.SystemParametersInfoW.restype = wintypes.BOOL


def get_primary_work_area() -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) of the primary monitor excluding taskbar."""
    rect = wintypes.RECT()
    if _user32.SystemParametersInfoW(_SPI_GETWORKAREA, 0, ctypes.byref(rect), 0):
        return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
    return 0, 0, 1920, 1040


def _lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = int(round(c1[0] + (c2[0] - c1[0]) * t))
    g = int(round(c1[1] + (c2[1] - c1[1]) * t))
    b = int(round(c1[2] + (c2[2] - c1[2]) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


def _render_rounded_card_image(
    width: int,
    height: int,
    radius: int,
    fill_rgb: tuple[int, int, int],
    border_rgb: tuple[int, int, int],
    border_width: int = 1,
    top_highlight_rgb: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Render an anti-aliased rounded card onto the dark chroma-key background."""
    ss = 2  # 2x supersampling for crisp curves
    sw, sh = max(2, width * ss), max(2, height * ss)
    sr = max(2, min(radius * ss, min(sw, sh) // 2 - 1))
    sbw = max(1, border_width * ss)

    # Render card on RGBA first so interior border anti-aliases smoothly
    rgba = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    pad = ss
    box = (pad, pad, sw - 1 - pad, sh - 1 - pad)
    draw.rounded_rectangle(
        box,
        radius=sr,
        fill=(*fill_rgb, 255),
        outline=(*border_rgb, 255),
        width=sbw,
    )

    # Subtle hairline sheen along the upper interior edge
    if top_highlight_rgb is not None and sw > sr * 2 + 12:
        draw.line(
            (pad + sr, pad + sbw, sw - 1 - pad - sr, pad + sbw),
            fill=(*top_highlight_rgb, 110),
            width=max(1, ss // 2),
        )

    down = rgba.resize((width, height), Image.Resampling.LANCZOS)

    # Composite cleanly onto chroma key with a crisp exterior threshold
    # so there are zero stray dark fringe pixels outside the rounded border.
    bg = Image.new("RGB", (width, height), _TRANSPARENT_RGB)
    r, g, b, a = down.split()
    hard_mask = a.point(lambda v: 255 if v >= 120 else 0)
    rgb_card = Image.merge("RGB", (r, g, b))
    bg.paste(rgb_card, (0, 0), hard_mask)
    return bg


def _normalize_recording_status(
    status_text: str,
    status_kind: str | None = None,
) -> tuple[str, str]:
    """Normalize recording status into `(kind, display_label)` with zero misleading '正在聆听' on disconnect/error."""
    raw = str(status_text or "").strip()
    low = raw.lower()
    kind_in = str(status_kind or "").strip().lower()

    if kind_in in ("disconnected", "error", "connecting", "reconnecting", "listening"):
        kind = kind_in
    elif low == "disconnected" or low.startswith("disconnected") or "断开" in raw:
        kind = "disconnected"
    elif low == "error" or low.startswith("error") or any(k in raw for k in ("异常", "失败", "错误")):
        kind = "error"
    elif low == "reconnecting" or "重连" in raw:
        kind = "reconnecting"
    elif low == "connecting" or "连接" in raw:
        kind = "connecting"
    elif low in ("connected", "listening", "ready", ""):
        kind = "listening"
    else:
        kind = "listening"

    if kind == "disconnected":
        if not raw or low.startswith("disconnected") or "正在聆听" in raw:
            return "disconnected", "云端已断开 · 点击结束"
        return "disconnected", raw
    if kind == "error":
        if not raw or low.startswith("error") or "正在聆听" in raw:
            return "error", "云端连接异常 · 点击结束"
        return "error", raw
    if kind == "reconnecting":
        if not raw or low == "reconnecting":
            return "reconnecting", "重连云端中…"
        return "reconnecting", raw
    if kind == "connecting":
        if not raw or low == "connecting":
            return "connecting", "连接云端中…"
        return "connecting", raw
    if not raw or low in ("connected", "listening", "ready"):
        return "listening", "正在聆听"
    return "listening", raw


def _wrap_all_lines(
    text: str,
    font: tkfont.Font,
    max_width_px: int,
) -> list[str]:
    """Wrap mixed CJK/ASCII text by pixel width preserving 100% of lines (zero ellipsis truncation).

    Uses character-width estimation + tight verification via ``font.measure`` so long subtitles
    require ~15x-20x fewer Tcl calls while remaining pixel-exact.
    """
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []

    max_w = max(16, int(max_width_px))
    w_cjk = max(6, int(font.measure("测")))
    w_ascii = max(3, int(font.measure("a")))
    w_space = max(2, int(font.measure(" ")))

    paragraphs = [ln.strip() for ln in raw.split("\n") if ln.strip()]
    lines: list[str] = []
    for para in paragraphs:
        clean = " ".join(para.split())
        if not clean:
            continue
        if font.measure(clean) <= max_w:
            lines.append(clean)
            continue

        n = len(clean)
        idx = 0
        while idx < n:
            while idx < n and clean[idx] == " ":
                idx += 1
            if idx >= n:
                break

            rem = clean[idx:]
            if font.measure(rem) <= max_w:
                lines.append(rem)
                break

            # Fast pure-Python width estimate to jump close to the true break index
            est_w = 0
            split = idx
            while split < n:
                ch = clean[split]
                cw = w_space if ch == " " else (w_ascii if ord(ch) < 128 else w_cjk)
                if split > idx and est_w + cw > max_w:
                    break
                est_w += cw
                split += 1
            if split <= idx:
                split = idx + 1

            # Pixel-exact correction using font.measure (typically 1-3 calls per line)
            cur_w = font.measure(clean[idx:split])
            if cur_w > max_w:
                # Step back quickly if estimate overshot significantly
                lo, hi = idx + 1, split
                if split - idx > 6 and font.measure(clean[idx : split - 2]) > max_w:
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if font.measure(clean[idx:mid]) <= max_w:
                            lo = mid + 1
                        else:
                            hi = mid
                    split = max(idx + 1, lo - 1)
                else:
                    while split > idx + 1 and font.measure(clean[idx:split]) > max_w:
                        split -= 1
            else:
                while split < n and font.measure(clean[idx : split + 1]) <= max_w:
                    split += 1

            lines.append(clean[idx:split])
            idx = split
    return lines


def _wrap_latest_lines(
    text: str,
    font: tkfont.Font,
    max_width_px: int,
    max_lines: int = 3,
) -> list[str]:
    """Wrap mixed CJK/ASCII text by pixel width and keep the latest max_lines (compact mode)."""
    lines = _wrap_all_lines(text, font, max_width_px)
    if len(lines) <= max_lines:
        return lines

    kept = lines[-max_lines:]
    first = kept[0]
    if not first.startswith("…"):
        # Trim leading char if adding ellipsis would overflow width
        while len(first) > 1 and font.measure("…" + first) > max_width_px:
            first = first[1:]
        kept[0] = "…" + first
    return kept


class FloatingHUD:
    """Thread-safe non-focus floating HUD overlay for recording, cloud subtitles, and status."""

    _MODE_HIDDEN = "hidden"
    _MODE_RECORDING = "recording"
    _MODE_POLISHING = "polishing"
    _MODE_DONE = "done"
    _MODE_ERROR = "error"
    _MODE_CLIPBOARD_FALLBACK = "clipboard_fallback"

    def __init__(
        self,
        hud_cfg: dict[str, Any] | None = None,
        *,
        on_stop_click: Callable[[], None] | None = None,
        on_recording_shown: Callable[[], None] | None = None,
        on_repaste_click: Callable[[], None] | None = None,
    ) -> None:
        cfg = hud_cfg or {}
        self._cfg_lock = threading.Lock()
        self._on_stop_click = on_stop_click
        self._on_recording_shown = on_recording_shown
        self._on_repaste_click = on_repaste_click
        self._enabled = bool(cfg.get("enabled", True))
        self._bottom_offset_px = int(cfg.get("bottom_offset_px", 56))
        self._caret_gap_px = max(4, min(40, int(cfg.get("caret_gap_px", 12))))
        self._follow_caret = bool(cfg.get("follow_caret", True))
        self._num_bars = max(12, min(28, int(cfg.get("num_bars", 20))))
        self._fps = max(15, min(40, int(cfg.get("fps", 30))))
        self._alpha = max(0.75, min(1.0, float(cfg.get("alpha", 0.95))))
        self._done_flash_ms = max(200, min(2000, int(cfg.get("done_flash_ms", 600))))
        self._error_flash_ms = max(800, min(4000, int(cfg.get("error_flash_ms", 2200))))
        self._hotkey_label = str(cfg.get("hotkey_label", "右 Alt"))
        self._engine_badge_name = str(cfg.get("engine_badge_name", "Gemini") or "Gemini")
        self._engine_pill_label = str(cfg.get("engine_pill_label", "Gemini Live") or "Gemini Live")
        self._subtitle_show_all = bool(cfg.get("subtitle_show_all", True))
        self._subtitle_font_size = max(10, min(24, int(cfg.get("subtitle_font_size", 13))))
        self._subtitle_max_height = max(100, min(600, int(cfg.get("subtitle_max_height", 340))))

        self._locator = CaretLocator(
            uia_timeout_sec=float(cfg.get("uia_timeout_sec", 0.085))
        )
        self._cmd_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._ready_event = threading.Event()
        self._stopped_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Shared diagnostic state (read from any thread)
        self._hwnd: int = 0
        self._ex_style: int = 0
        self._visible: bool = False
        self._last_pos: tuple[int, int] = (0, 0)
        self._last_anchor_source: str = ""
        self._init_error: Exception | None = None
        self._subtitle_state: dict[str, Any] = {}
        self._done_snippet_rendered: str = ""
        self._done_status_rendered: str = ""
        self._hint_text_rendered: str = ""
        self._rendered_texts_snapshot: list[str] = []
        self._recording_status_snapshot: dict[str, Any] = {
            "mode": self._MODE_HIDDEN,
            "status_kind": "listening",
            "status_text": "正在聆听",
            "pill_key": "pill_rec",
            "bars_visible": True,
            "warning_text": "",
        }
        self._stop_click_count: int = 0
        self._last_stop_click_mono: float = 0.0
        self._repaste_click_count: int = 0
        self._last_repaste_click_mono: float = 0.0

        # UI-thread-only state
        self._root: tk.Tk | None = None
        self._win: tk.Toplevel | None = None
        self._canvas: tk.Canvas | None = None
        self._sub_viewport: tk.Canvas | None = None
        self._rec_hovered: bool = False
        self._rec_pressed: bool = False
        self._rec_pressed_mono: float = 0.0
        self._hovered_widgets: set[str] = set()
        self._mode: str = self._MODE_HIDDEN
        self._rec_start_mono: float = 0.0
        self._get_levels: Callable[[], tuple[list[float], float]] | None = None
        self._preview_text: str = ""
        self._recording_status_kind: str = "listening"
        self._recording_status_text: str = "正在聆听"
        self._recording_pill_key: str = "pill_rec"
        self._mic_warning_text: str = ""
        self._sub_card_rect: tuple[int, int, int, int] | None = None
        self._wrap_cache_key: tuple[Any, ...] | None = None
        self._wrap_cache_lines: list[str] = []
        self._done_text: str = ""
        self._done_summarized: bool = False
        self._error_text: str = ""
        self._clipboard_fallback_reason: str = ""
        self._clipboard_fallback_text: str = ""
        self._done_hide_at: float = 0.0
        self._active_anchor: AnchorResult | None = None
        self._active_work_area: tuple[int, int, int, int] = get_primary_work_area()
        self._win_pos: tuple[int, int] = (0, 0)
        self._anchored_pill_screen_y: int = 0
        self._smoothed_bars: list[float] = [0.0] * self._num_bars
        self._card_cache: dict[tuple[Any, ...], ImageTk.PhotoImage] = {}
        self._scale: float = 1.0

        # Layout coordinates (set during UI init)
        self._win_w = 560
        self._base_win_h = 182
        self._win_h = 182
        self._pill_w = 500
        self._pill_h = 56
        self._pill_x = 30
        self._pill_y = 118

        # Canvas item handles
        self._items: dict[str, int] = {}
        self._bar_items: list[int] = []
        self._sub_line_items: list[int] = []
        self._font_status: tkfont.Font | None = None
        self._font_timer: tkfont.Font | None = None
        self._font_hint: tkfont.Font | None = None
        self._font_sub: tkfont.Font | None = None
        self._font_badge: tkfont.Font | None = None

    def update_config(
        self,
        hud_cfg: dict[str, Any],
        hotkey_label: str | None = None,
        engine_badge_name: str | None = None,
        engine_pill_label: str | None = None,
    ) -> None:
        with self._cfg_lock:
            self._enabled = bool(hud_cfg.get("enabled", True))
            self._bottom_offset_px = int(hud_cfg.get("bottom_offset_px", 56))
            self._caret_gap_px = max(4, min(40, int(hud_cfg.get("caret_gap_px", 12))))
            self._follow_caret = bool(hud_cfg.get("follow_caret", True))
            self._fps = max(15, min(40, int(hud_cfg.get("fps", 30))))
            self._alpha = max(0.75, min(1.0, float(hud_cfg.get("alpha", 0.95))))
            self._done_flash_ms = max(200, min(2000, int(hud_cfg.get("done_flash_ms", 600))))
            self._error_flash_ms = max(800, min(4000, int(hud_cfg.get("error_flash_ms", 2200))))
            if "subtitle_show_all" in hud_cfg:
                self._subtitle_show_all = bool(hud_cfg.get("subtitle_show_all", True))
            if "subtitle_font_size" in hud_cfg:
                self._subtitle_font_size = max(10, min(24, int(hud_cfg.get("subtitle_font_size", 13))))
            if "subtitle_max_height" in hud_cfg:
                self._subtitle_max_height = max(100, min(600, int(hud_cfg.get("subtitle_max_height", 340))))
            if hotkey_label:
                self._hotkey_label = hotkey_label
            if engine_badge_name:
                self._engine_badge_name = str(engine_badge_name)
            if engine_pill_label:
                self._engine_pill_label = str(engine_pill_label)
        self._cmd_queue.put(("config_updated", None))

    def set_engine_label(self, badge_name: str, pill_label: str | None = None) -> None:
        """Dynamically update HUD subtitle badge & polishing pill engine name (e.g. Gemini / 百炼)."""
        bname = str(badge_name or "Gemini").strip() or "Gemini"
        plabel = (
            str(pill_label).strip()
            if pill_label is not None and str(pill_label).strip()
            else ("百炼流式" if bname == "百炼" else f"{bname} Live")
        )
        with self._cfg_lock:
            self._engine_badge_name = bname
            self._engine_pill_label = plabel
        self._cmd_queue.put(("engine_label", {"badge": bname, "pill": plabel}))

    def get_engine_badge_name(self) -> str:
        with self._cfg_lock:
            return self._engine_badge_name

    def start(self, timeout_sec: float = 4.0) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return self._hwnd != 0
        self._ready_event.clear()
        self._stopped_event.clear()
        self._init_error = None
        self._thread = threading.Thread(
            target=self._ui_thread_main,
            name="voice-hud-ui",
            daemon=True,
        )
        self._thread.start()
        if not self._ready_event.wait(timeout=timeout_sec):
            logger.warning("FloatingHUD 初始化等待超时 (%.1fs)", timeout_sec)
            return False
        if self._init_error is not None:
            logger.warning("FloatingHUD 初始化失败: %s", self._init_error)
            return False
        return self._hwnd != 0

    def stop(self) -> None:
        self._locator.stop()
        self._cmd_queue.put(("quit", None))
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=2.0)

    def show_recording(
        self,
        start_monotonic: float,
        get_levels: Callable[[], tuple[list[float], float]],
        hotkey_label: str | None = None,
        anchor: AnchorResult | None = None,
        initial_status: str = "正在聆听",
        initial_warning: str = "",
        engine_badge_name: str | None = None,
        engine_pill_label: str | None = None,
        initial_status_kind: str | None = None,
    ) -> None:
        if not self._enabled:
            return
        if engine_badge_name:
            with self._cfg_lock:
                self._engine_badge_name = str(engine_badge_name)
                if engine_pill_label:
                    self._engine_pill_label = str(engine_pill_label)
        resolved_anchor = anchor
        if resolved_anchor is None and self._follow_caret:
            try:
                resolved_anchor = self._locator.locate()
            except Exception as exc:
                logger.debug("动态定位输入光标异常，回退默认位置: %s", exc)
        self._cmd_queue.put(
            (
                "recording",
                {
                    "start": float(start_monotonic),
                    "get_levels": get_levels,
                    "hotkey_label": hotkey_label,
                    "anchor": resolved_anchor,
                    "initial_status": str(initial_status or "正在聆听"),
                    "initial_status_kind": initial_status_kind,
                    "initial_warning": str(initial_warning or ""),
                    "engine_badge_name": engine_badge_name,
                    "engine_pill_label": engine_pill_label,
                },
            )
        )

    def update_preview(self, text: str) -> None:
        if not self._enabled:
            return
        self._cmd_queue.put(("preview", str(text or "")))

    def set_recording_status(
        self,
        status_text: str,
        *,
        status_kind: str | None = None,
    ) -> None:
        if not self._enabled:
            return
        self._cmd_queue.put(
            ("rec_status", (str(status_text or "正在聆听"), status_kind))
        )

    def set_mic_warning(self, warning_text: str) -> None:
        if not self._enabled:
            return
        self._cmd_queue.put(("mic_warning", str(warning_text or "")))

    def show_polishing(self) -> None:
        if not self._enabled:
            return
        self._cmd_queue.put(("polishing", None))

    def show_done(self, text: str = "", summarized: bool = False) -> None:
        if not self._enabled:
            return
        self._cmd_queue.put(
            ("done", {"text": str(text or ""), "summarized": bool(summarized)})
        )

    def show_error(self, message: str = "网络超时，请重试", duration_ms: int | None = None) -> None:
        if not self._enabled:
            return
        dur = self._error_flash_ms if duration_ms is None else max(200, int(duration_ms))
        self._cmd_queue.put(("error", {"message": str(message or "网络超时，请重试"), "duration_ms": dur}))

    def show_clipboard_fallback(
        self,
        text: str,
        reason: str = "未能切回目标窗",
        duration_ms: int = 5500,
    ) -> None:
        """Show a non-activating clickable toast confirming text is saved to clipboard for 1-click repaste."""
        if not self._enabled:
            return
        dur = max(1200, min(15000, int(duration_ms)))
        self._cmd_queue.put(
            (
                "clipboard_fallback",
                {
                    "text": str(text or ""),
                    "reason": str(reason or "已存入剪贴板"),
                    "duration_ms": dur,
                },
            )
        )

    def hide(self) -> None:
        self._cmd_queue.put(("hide", None))

    def get_hwnd(self) -> int:
        return self._hwnd

    def get_last_position(self) -> tuple[int, int]:
        return self._last_pos

    def get_last_anchor_source(self) -> str:
        return self._last_anchor_source

    def get_subtitle_render_state(self) -> dict[str, Any]:
        """Thread-safe snapshot of current subtitle layout, height, scroll state, and window bounds."""
        with self._cfg_lock:
            return dict(self._subtitle_state)

    def get_done_snippet_text(self) -> str:
        """Return the last rendered single-line `已上屏` / `已总结上屏` capsule snippet text."""
        with self._cfg_lock:
            return self._done_snippet_rendered

    def get_done_status_text(self) -> str:
        """Return the last rendered done status label (`已上屏` or `已总结上屏`)."""
        with self._cfg_lock:
            return self._done_status_rendered

    @property
    def stop_click_count(self) -> int:
        with self._cfg_lock:
            return self._stop_click_count

    def get_hint_text(self) -> str:
        """Return the last rendered right-side hint text on the HUD capsule."""
        with self._cfg_lock:
            return self._hint_text_rendered

    def get_rendered_texts(self) -> list[str]:
        """Return a thread-safe snapshot of all visible text items on the HUD canvas."""
        with self._cfg_lock:
            return list(self._rendered_texts_snapshot)

    def get_recording_status_state(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of the current recording capsule status & visual style."""
        with self._cfg_lock:
            return dict(self._recording_status_snapshot)

    def is_point_in_capsule(self, screen_x: int, screen_y: int, pad: int = 4) -> bool:
        """Return True if screen coordinates `(screen_x, screen_y)` fall inside the interactive HUD capsule/card."""
        with self._cfg_lock:
            wx, wy = self._win_pos
            px, py, pw, ph = self._pill_x, self._pill_y, self._pill_w, self._pill_h
            sub_rect = self._sub_card_rect
        sx, sy = int(screen_x), int(screen_y)
        if (wx + px - pad) <= sx <= (wx + px + pw + pad) and (wy + py - pad) <= sy <= (wy + py + ph + pad):
            return True
        if sub_rect is not None:
            sl, st, sr, sb = sub_rect
            if (wx + sl - pad) <= sx <= (wx + sr + pad) and (wy + st - pad) <= sy <= (wy + sb + pad):
                return True
        return False

    def get_pill_screen_rect(self) -> tuple[int, int, int, int]:
        """Return (left, top, right, bottom) of the bottom capsule pill in physical screen coordinates."""
        with self._cfg_lock:
            wx, wy = self._win_pos
            px, py, pw, ph = self._pill_x, self._pill_y, self._pill_w, self._pill_h
        return (wx + px, wy + py, wx + px + pw, wy + py + ph)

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

    # ------------------------------------------------------------------
    # UI-thread internals (all Tk / Canvas calls run strictly here)
    # ------------------------------------------------------------------

    def _s(self, px: float) -> int:
        return max(1, int(round(px * self._scale)))

    def _ui_thread_main(self) -> None:
        try:
            enable_dpi_awareness()
            root = tk.Tk()
            root.withdraw()
            self._root = root

            tk_scaling = float(root.tk.call("tk", "scaling"))
            # 96 DPI -> tk scaling ~1.3333. Clamp cleanly for 100%-200% displays.
            self._scale = max(1.0, min(2.0, tk_scaling / 1.3333))

            self._win_w = self._s(560)
            self._base_win_h = self._s(182)
            self._win_h = self._base_win_h
            self._pill_w = self._s(504)
            self._pill_h = self._s(56)
            self._pill_x = (self._win_w - self._pill_w) // 2
            self._pill_y = self._win_h - self._pill_h - self._s(4)

            win = tk.Toplevel(root)
            win.withdraw()
            win.overrideredirect(True)
            win.configure(bg=_TRANSPARENT_HEX)
            self._win = win

            canvas = tk.Canvas(
                win,
                width=self._win_w,
                height=self._win_h,
                bg=_TRANSPARENT_HEX,
                highlightthickness=0,
                bd=0,
                takefocus=0,
            )
            canvas.pack(fill="both", expand=True)
            self._canvas = canvas

            self._init_fonts()
            self._build_canvas_items()
            self._bind_native_click_events()

            x, y = self._compute_position()
            win.geometry(f"{self._win_w}x{self._win_h}{x:+d}{y:+d}")
            win.update_idletasks()

            hwnd = int(_user32.GetAncestor(win.winfo_id(), _GA_ROOT) or win.winfo_id())
            self._hwnd = hwnd

            # Apply non-activating Win32 styles before and after Tk attributes/deiconify,
            # because Tk's -alpha/-transparentcolor resets GWL_EXSTYLE under the hood.
            self._apply_ex_styles(click_through=True)
            win.attributes("-transparentcolor", _TRANSPARENT_HEX)
            win.attributes("-alpha", self._alpha)
            self._apply_ex_styles(click_through=True)

            # Map Tk once while non-activating, then hide cleanly via Win32 SW_HIDE
            # so Tk considers the canvas mapped and paints immediately on SW_SHOWNOACTIVATE.
            win.deiconify()
            _user32.ShowWindow(hwnd, _SW_HIDE)
            self._apply_ex_styles(click_through=True)
            root.update_idletasks()
            self._visible = False

            logger.info(
                "FloatingHUD 已就绪 (hwnd=%d, ex=0x%08X, scale=%.2f, size=%dx%d)",
                hwnd,
                self._ex_style,
                self._scale,
                self._win_w,
                self._win_h,
            )
        except Exception as exc:
            self._init_error = exc
            self._ready_event.set()
            return

        self._ready_event.set()

        try:
            self._schedule_tick()
            assert self._root is not None
            self._root.mainloop()
        except Exception:
            logger.exception("FloatingHUD 主循环异常")
        finally:
            self._visible = False
            self._stopped_event.set()

    def _init_fonts(self) -> None:
        # Negative font sizes in Tkinter specify exact pixel heights (consistent across DPI!)
        self._font_status = tkfont.Font(
            family="Microsoft YaHei UI",
            size=-self._s(13),
            weight="bold",
        )
        self._font_timer = tkfont.Font(
            family="Consolas",
            size=-self._s(12),
            weight="bold",
        )
        self._font_hint = tkfont.Font(
            family="Microsoft YaHei UI",
            size=-self._s(11),
        )
        self._font_sub = tkfont.Font(
            family="Microsoft YaHei UI",
            size=-self._s(self._subtitle_font_size),
        )
        self._font_badge = tkfont.Font(
            family="Microsoft YaHei UI",
            size=-self._s(10),
            weight="bold",
        )

    def _get_card_photo(
        self,
        key: str,
        width: int,
        height: int,
        radius: int,
        fill_rgb: tuple[int, int, int],
        border_rgb: tuple[int, int, int],
        top_highlight_rgb: tuple[int, int, int] | None = None,
    ) -> ImageTk.PhotoImage:
        cache_key = (key, width, height, radius)
        photo = self._card_cache.get(cache_key)
        if photo is None:
            # Cap dynamic subtitle card cache so arbitrary upward-growing heights never leak memory
            if key.startswith("sub_card") and len(self._card_cache) > 48:
                stale_keys = [k for k in self._card_cache if str(k[0]).startswith("sub_card")]
                for sk in stale_keys[:24]:
                    self._card_cache.pop(sk, None)
            img = _render_rounded_card_image(
                width=width,
                height=height,
                radius=radius,
                fill_rgb=fill_rgb,
                border_rgb=border_rgb,
                border_width=1,
                top_highlight_rgb=top_highlight_rgb,
            )
            photo = ImageTk.PhotoImage(img)
            self._card_cache[cache_key] = photo
        return photo

    def _build_canvas_items(self) -> None:
        assert self._canvas is not None
        c = self._canvas
        px, py, pw, ph = self._pill_x, self._pill_y, self._pill_w, self._pill_h
        cy = py + ph // 2

        # Pre-generate bottom pill backgrounds for the visual states
        pill_r = ph // 2
        self._get_card_photo(
            "pill_rec",
            pw,
            ph,
            pill_r,
            fill_rgb=(19, 22, 30),
            border_rgb=(92, 42, 54),
            top_highlight_rgb=(150, 72, 90),
        )
        self._get_card_photo(
            "pill_rec_hover",
            pw,
            ph,
            pill_r,
            fill_rgb=(28, 22, 32),
            border_rgb=(188, 66, 86),
            top_highlight_rgb=(251, 113, 133),
        )
        self._get_card_photo(
            "pill_rec_disconnected",
            pw,
            ph,
            pill_r,
            fill_rgb=(44, 21, 16),
            border_rgb=(234, 88, 12),
            top_highlight_rgb=(251, 146, 60),
        )
        self._get_card_photo(
            "pill_rec_disconnected_hover",
            pw,
            ph,
            pill_r,
            fill_rgb=(58, 26, 18),
            border_rgb=(249, 115, 22),
            top_highlight_rgb=(253, 186, 116),
        )
        self._get_card_photo(
            "pill_rec_error",
            pw,
            ph,
            pill_r,
            fill_rgb=(46, 16, 22),
            border_rgb=(220, 38, 38),
            top_highlight_rgb=(248, 113, 113),
        )
        self._get_card_photo(
            "pill_rec_error_hover",
            pw,
            ph,
            pill_r,
            fill_rgb=(60, 20, 28),
            border_rgb=(239, 68, 68),
            top_highlight_rgb=(252, 165, 165),
        )
        self._get_card_photo(
            "pill_pol",
            pw,
            ph,
            pill_r,
            fill_rgb=(19, 22, 32),
            border_rgb=(76, 70, 148),
            top_highlight_rgb=(129, 140, 248),
        )
        self._get_card_photo(
            "pill_done",
            pw,
            ph,
            pill_r,
            fill_rgb=(18, 26, 26),
            border_rgb=(36, 108, 82),
            top_highlight_rgb=(52, 211, 153),
        )
        self._get_card_photo(
            "pill_err",
            pw,
            ph,
            pill_r,
            fill_rgb=(32, 18, 22),
            border_rgb=(168, 52, 68),
            top_highlight_rgb=(248, 113, 113),
        )
        self._get_card_photo(
            "pill_clip",
            pw,
            ph,
            pill_r,
            fill_rgb=(34, 26, 16),
            border_rgb=(217, 119, 6),
            top_highlight_rgb=(251, 191, 36),
        )
        self._get_card_photo(
            "pill_clip_hover",
            pw,
            ph,
            pill_r,
            fill_rgb=(48, 36, 18),
            border_rgb=(245, 158, 11),
            top_highlight_rgb=(253, 224, 71),
        )

        # Upper live-preview subtitle card (hidden until cloud subtitle arrives)
        self._items["sub_bg"] = c.create_image(
            self._win_w // 2,
            py - self._s(10),
            anchor="s",
            state="hidden",
        )
        self._items["sub_badge"] = c.create_text(
            self._s(34),
            0,
            text=f"{self._engine_badge_name} 实时字幕",
            anchor="w",
            fill="#64748B",
            font=self._font_badge,
            state="hidden",
        )
        # Non-focus inner scrollable canvas viewport inside the subtitle card so full text
        # is 100% retained without `...` truncation and auto-scrolls smoothly past max height.
        self._sub_viewport = tk.Canvas(
            c,
            width=self._win_w - self._s(52),
            height=self._s(24),
            bg="#13161E",
            highlightthickness=0,
            bd=0,
            takefocus=0,
        )
        self._items["sub_viewport_win"] = c.create_window(
            self._s(26),
            0,
            window=self._sub_viewport,
            anchor="nw",
            state="hidden",
        )
        self._items["sub_scroll_track"] = c.create_line(
            0,
            0,
            0,
            0,
            width=max(2, self._s(3)),
            capstyle=tk.ROUND,
            fill="#1E293B",
            state="hidden",
        )
        self._items["sub_scroll_thumb"] = c.create_line(
            0,
            0,
            0,
            0,
            width=max(2, self._s(3)),
            capstyle=tk.ROUND,
            fill="#475569",
            state="hidden",
        )
        self._sub_line_items = []
        for _ in range(16):
            tid = self._sub_viewport.create_text(
                0,
                0,
                text="",
                anchor="w",
                fill="#F1F5F9",
                font=self._font_sub,
                state="hidden",
            )
            self._sub_line_items.append(tid)

        # Bottom main capsule background
        self._items["pill_bg"] = c.create_image(
            px,
            py,
            anchor="nw",
            image=self._card_cache[("pill_rec", pw, ph, pill_r)],
        )

        # Status pulsing halo & core dot
        dot_cx = px + self._s(26)
        r_halo = self._s(9)
        r_core = self._s(5)
        self._items["dot_halo"] = c.create_oval(
            dot_cx - r_halo,
            cy - r_halo,
            dot_cx + r_halo,
            cy + r_halo,
            fill="#4A1A24",
            outline="",
        )
        self._items["dot_core"] = c.create_oval(
            dot_cx - r_core,
            cy - r_core,
            dot_cx + r_core,
            cy + r_core,
            fill="#FF4757",
            outline="",
        )

        # Status text + elapsed timer
        self._items["status_text"] = c.create_text(
            px + self._s(44),
            cy,
            text="正在聆听",
            anchor="w",
            fill="#F8FAFC",
            font=self._font_status,
        )
        self._items["timer_text"] = c.create_text(
            px + self._s(110),
            cy + self._s(1),
            text="00:00",
            anchor="w",
            fill="#94A3B8",
            font=self._font_timer,
        )

        # Real-time 20-bar spectrum waveform in the center of the capsule
        wave_left = px + self._s(164)
        wave_right = px + self._s(328)
        n_bars = self._num_bars
        step = (wave_right - wave_left) / float(max(1, n_bars - 1))
        bar_w = max(2, self._s(3.2))
        self._bar_items = []
        self._bar_xs: list[float] = []
        for i in range(n_bars):
            bx = wave_left + i * step
            self._bar_xs.append(bx)
            bid = c.create_line(
                bx,
                cy - self._s(3),
                bx,
                cy + self._s(3),
                width=bar_w,
                capstyle=tk.ROUND,
                fill="#52607A",
            )
            self._bar_items.append(bid)

        # Right-side minimalist click-to-stop cue (zero Esc/cancel clutter)
        init_hint = self._format_recording_hint()
        with self._cfg_lock:
            self._hint_text_rendered = init_hint
        self._items["hint_text"] = c.create_text(
            px + pw - self._s(20),
            cy,
            text=init_hint,
            anchor="e",
            fill="#CBD5E1",
            font=self._font_hint,
        )

        # Done-state snippet text (hidden except in DONE flash)
        self._items["done_snippet"] = c.create_text(
            px + self._s(114),
            cy,
            text="",
            anchor="w",
            fill="#94A3B8",
            font=self._font_hint,
            state="hidden",
        )

    def _format_recording_hint(self) -> str:
        lbl = (self._hotkey_label or "").strip()
        if lbl and len(lbl) <= 6:
            return f"■ 点击结束 · {lbl}"
        return "■ 点击结束"

    def _recording_pill_key_for_state(self) -> str:
        hovered = self._rec_hovered or self._rec_pressed
        if self._recording_status_kind == "disconnected":
            return "pill_rec_disconnected_hover" if hovered else "pill_rec_disconnected"
        if self._recording_status_kind == "error":
            return "pill_rec_error_hover" if hovered else "pill_rec_error"
        return "pill_rec_hover" if hovered else "pill_rec"

    def _refresh_diagnostics_snapshot(self) -> None:
        if self._canvas is None:
            return
        c = self._canvas
        visible_texts: list[str] = []
        for key in ("sub_badge", "status_text", "timer_text", "hint_text", "done_snippet"):
            iid = self._items.get(key)
            if iid is not None:
                try:
                    if str(c.itemcget(iid, "state")) != "hidden":
                        txt_val = str(c.itemcget(iid, "text") or "")
                        if txt_val:
                            visible_texts.append(txt_val)
                except Exception:
                    pass
        bars_visible = False
        if self._bar_items:
            try:
                bars_visible = str(c.itemcget(self._bar_items[0], "state")) != "hidden"
            except Exception:
                bars_visible = False
        with self._cfg_lock:
            self._rendered_texts_snapshot = visible_texts
            self._recording_status_snapshot = {
                "mode": self._mode,
                "status_kind": self._recording_status_kind,
                "status_text": self._recording_status_text,
                "pill_key": self._recording_pill_key,
                "bars_visible": bars_visible,
                "warning_text": self._mic_warning_text,
            }

    def _apply_recording_status_visuals(self) -> None:
        if self._mode != self._MODE_RECORDING or self._canvas is None:
            return
        c = self._canvas
        px, py, pw, ph = self._pill_x, self._pill_y, self._pill_w, self._pill_h
        cy = py + ph // 2
        pill_r = ph // 2
        pill_key = self._recording_pill_key_for_state()
        self._recording_pill_key = pill_key
        photo = self._card_cache.get((pill_key, pw, ph, pill_r))
        if photo is not None:
            c.itemconfigure(self._items["pill_bg"], image=photo)

        kind = self._recording_status_kind
        st_txt = self._recording_status_text or "正在聆听"
        is_alert = kind in ("disconnected", "error")

        if kind == "disconnected":
            c.itemconfigure(self._items["dot_halo"], state="normal", fill="#7C2D12")
            c.itemconfigure(self._items["dot_core"], state="normal", fill="#F97316")
            c.itemconfigure(self._items["status_text"], text=st_txt, fill="#FEF3C7")
            c.coords(self._items["timer_text"], px + self._s(262), cy + self._s(1))
            c.itemconfigure(self._items["timer_text"], state="normal", fill="#FDBA74")
        elif kind == "error":
            c.itemconfigure(self._items["dot_halo"], state="normal", fill="#7F1D1D")
            c.itemconfigure(self._items["dot_core"], state="normal", fill="#EF4444")
            c.itemconfigure(self._items["status_text"], text=st_txt, fill="#FEE2E2")
            c.coords(self._items["timer_text"], px + self._s(262), cy + self._s(1))
            c.itemconfigure(self._items["timer_text"], state="normal", fill="#FCA5A5")
        elif kind in ("connecting", "reconnecting"):
            c.itemconfigure(self._items["dot_halo"], state="normal", fill="#5C3B10")
            c.itemconfigure(self._items["dot_core"], state="normal", fill="#F59E0B")
            c.itemconfigure(self._items["status_text"], text=st_txt, fill="#FBBF24")
            c.coords(self._items["timer_text"], px + self._s(124), cy + self._s(1))
            c.itemconfigure(self._items["timer_text"], state="normal", fill="#94A3B8")
        else:
            c.itemconfigure(self._items["dot_halo"], state="normal", fill="#4A1A24")
            c.itemconfigure(self._items["dot_core"], state="normal", fill="#FF4757")
            c.itemconfigure(self._items["status_text"], text=st_txt, fill="#F8FAFC")
            c.coords(self._items["timer_text"], px + self._s(110), cy + self._s(1))
            c.itemconfigure(self._items["timer_text"], state="normal", fill="#94A3B8")

        bar_state = "hidden" if is_alert else "normal"
        for bid in self._bar_items:
            c.itemconfigure(bid, state=bar_state)

        hovered = self._rec_hovered or self._rec_pressed
        if is_alert:
            hint_col = "#FFFFFF" if hovered else "#FDE68A"
        else:
            hint_col = "#FFE4E6" if hovered else "#CBD5E1"
        c.itemconfigure(self._items["hint_text"], fill=hint_col)
        self._refresh_diagnostics_snapshot()

    def _update_recording_hover_visuals(self) -> None:
        if self._canvas is None:
            return
        c = self._canvas
        pw, ph = self._pill_w, self._pill_h
        pill_r = ph // 2
        hovered = self._rec_hovered or self._rec_pressed
        if self._mode == self._MODE_CLIPBOARD_FALLBACK:
            key = "pill_clip_hover" if hovered else "pill_clip"
            photo = self._card_cache.get((key, pw, ph, pill_r))
            if photo is not None:
                c.itemconfigure(self._items["pill_bg"], image=photo)
            c.itemconfigure(self._items["hint_text"], fill="#FFFFFF" if hovered else "#FDE68A")
            return
        if self._mode != self._MODE_RECORDING:
            return
        key = self._recording_pill_key_for_state()
        self._recording_pill_key = key
        photo = self._card_cache.get((key, pw, ph, pill_r))
        if photo is not None:
            c.itemconfigure(self._items["pill_bg"], image=photo)
        if self._recording_status_kind in ("disconnected", "error"):
            hint_col = "#FFFFFF" if hovered else "#FDE68A"
        else:
            hint_col = "#FFE4E6" if hovered else "#CBD5E1"
        c.itemconfigure(self._items["hint_text"], fill=hint_col)

    def _dispatch_repaste_click(self) -> None:
        now = time.monotonic()
        with self._cfg_lock:
            if now - self._last_repaste_click_mono < 0.25:
                return
            self._last_repaste_click_mono = now
            self._repaste_click_count += 1
            cb = self._on_repaste_click
        if cb is not None:
            threading.Thread(
                target=self._safe_call_repaste_click,
                args=(cb,),
                name="voice-hud-click-repaste",
                daemon=True,
            ).start()

    @staticmethod
    def _safe_call_repaste_click(cb: Callable[[], None]) -> None:
        try:
            cb()
        except Exception:
            logger.exception("点击剪贴板提示一键重贴回调异常")

    def _dispatch_stop_click(self) -> None:
        now = time.monotonic()
        with self._cfg_lock:
            if now - self._last_stop_click_mono < 0.25:
                return
            self._last_stop_click_mono = now
            self._stop_click_count += 1
            cb = self._on_stop_click
        if cb is not None:
            threading.Thread(
                target=self._safe_call_stop_click,
                args=(cb,),
                name="voice-hud-click-stop",
                daemon=True,
            ).start()

    @staticmethod
    def _safe_call_stop_click(cb: Callable[[], None]) -> None:
        try:
            cb()
        except Exception:
            logger.exception("点击波形悬浮窗结束录音回调异常")

    def _notify_recording_shown(self) -> None:
        cb = self._on_recording_shown
        if cb is not None:
            try:
                cb()
            except Exception:
                pass

    def _bind_native_click_events(self) -> None:
        """Bind pure native Tk mouse events (zero ctypes WndProc subclass -> zero GIL/Tcl re-entrancy)."""
        widgets: list[tuple[str, tk.Widget]] = []
        if self._canvas is not None:
            widgets.append(("canvas", self._canvas))
        if self._sub_viewport is not None:
            widgets.append(("sub_viewport", self._sub_viewport))
        if self._win is not None:
            widgets.append(("win", self._win))

        for tag, widget in widgets:
            widget.bind("<Enter>", lambda _e, t=tag: self._on_tk_enter(t), add="+")
            widget.bind("<Leave>", lambda _e, t=tag: self._on_tk_leave(t), add="+")
            widget.bind("<ButtonPress-1>", self._on_tk_press, add="+")
            widget.bind("<ButtonRelease-1>", self._on_tk_release, add="+")

    def _set_recording_cursor(self, active: bool) -> None:
        cur = "hand2" if active else ""
        for w in (self._canvas, self._sub_viewport):
            if w is not None:
                try:
                    w.configure(cursor=cur)
                except Exception:
                    pass

    def _is_interactive_mode(self) -> bool:
        return self._mode in (self._MODE_RECORDING, self._MODE_CLIPBOARD_FALLBACK)

    def _on_tk_enter(self, tag: str) -> None:
        if not self._is_interactive_mode():
            return
        self._hovered_widgets.add(tag)
        if not self._rec_hovered:
            self._rec_hovered = True
            self._update_recording_hover_visuals()

    def _on_tk_leave(self, tag: str) -> None:
        self._hovered_widgets.discard(tag)
        if not self._is_interactive_mode():
            return
        if not self._hovered_widgets:
            lbtn_down = bool(_user32.GetAsyncKeyState(_VK_LBUTTON) & 0x8000)
            changed = self._rec_hovered or (self._rec_pressed and not lbtn_down)
            self._rec_hovered = False
            if not lbtn_down:
                # Keep _rec_pressed_mono briefly so a fast release right after Leave is never dropped
                self._rec_pressed = False
            if changed:
                self._update_recording_hover_visuals()

    def _on_tk_press(self, _event: Any = None) -> str:
        if not self._is_interactive_mode():
            return "break"
        self._rec_pressed = True
        self._rec_pressed_mono = time.monotonic()
        self._update_recording_hover_visuals()
        return "break"

    def _on_tk_release(self, event: Any = None) -> str:
        if not self._is_interactive_mode():
            return "break"
        was_pressed = self._rec_pressed or (
            self._rec_pressed_mono > 0.0
            and (time.monotonic() - self._rec_pressed_mono) < 1.2
        )
        self._rec_pressed = False
        self._rec_pressed_mono = 0.0
        self._update_recording_hover_visuals()
        if was_pressed:
            in_bounds = False
            rx = getattr(event, "x_root", None)
            ry = getattr(event, "y_root", None)
            if isinstance(rx, (int, float)) and isinstance(ry, (int, float)):
                in_bounds = self.is_point_in_capsule(int(rx), int(ry), pad=12)
            if not in_bounds:
                pt = wintypes.POINT()
                if _user32.GetCursorPos(ctypes.byref(pt)):
                    in_bounds = self.is_point_in_capsule(int(pt.x), int(pt.y), pad=12)
            if in_bounds:
                if self._mode == self._MODE_CLIPBOARD_FALLBACK:
                    self._dispatch_repaste_click()
                else:
                    self._dispatch_stop_click()
        return "break"

    def _apply_ex_styles(self, *, click_through: bool | None = None) -> None:
        if not self._hwnd:
            return
        if click_through is None:
            click_through = not self._is_interactive_mode()
        ex = int(_GetWindowLongPtr(self._hwnd, _GWL_EXSTYLE))
        base_ex = (
            ex
            | _WS_EX_NOACTIVATE
            | _WS_EX_TOPMOST
            | _WS_EX_TOOLWINDOW
        ) & ~_WS_EX_APPWINDOW
        if click_through:
            new_ex = base_ex | _WS_EX_TRANSPARENT
        else:
            new_ex = base_ex & ~_WS_EX_TRANSPARENT
        if new_ex != ex:
            _SetWindowLongPtr(self._hwnd, _GWL_EXSTYLE, new_ex)
        _user32.SetWindowPos(
            self._hwnd,
            _HWND_TOPMOST,
            0,
            0,
            0,
            0,
            _SWP_FRAMECHANGED | _SWP_NOACTIVATE | _SWP_NOMOVE | _SWP_NOSIZE,
        )
        self._ex_style = int(_GetWindowLongPtr(self._hwnd, _GWL_EXSTYLE))

    def _compute_position(self) -> tuple[int, int]:
        anchor = self._active_anchor
        if anchor is not None:
            self._last_anchor_source = anchor.source
            self._active_work_area = anchor.work_area
            pos = compute_hud_window_pos(
                anchor_rect=anchor.rect,
                work_area=anchor.work_area,
                win_w=self._win_w,
                win_h=self._win_h,
                pill_y=self._pill_y,
                pill_h=self._pill_h,
                gap_px=self._s(self._caret_gap_px),
                prefer_mode=anchor.prefer_mode,
                bottom_offset_px=self._s(self._bottom_offset_px),
                control_rect=anchor.control_rect,
            )
            self._last_pos = pos
            self._win_pos = pos
            return pos

        work = get_monitor_work_area_for_point(0, 0)
        self._active_work_area = work
        self._last_anchor_source = "primary_bottom"
        pos = compute_hud_window_pos(
            anchor_rect=work,
            work_area=work,
            win_w=self._win_w,
            win_h=self._win_h,
            pill_y=self._pill_y,
            pill_h=self._pill_h,
            gap_px=self._s(self._caret_gap_px),
            prefer_mode="bottom",
            bottom_offset_px=self._s(self._bottom_offset_px),
        )
        self._last_pos = pos
        self._win_pos = pos
        return pos

    def _prepare_window_height(
        self,
        new_win_h: int,
        anchor_pill: bool = True,
    ) -> tuple[int, int, int, int] | None:
        """Prepare canvas item offsets for a height change without committing OS geometry yet."""
        assert self._canvas is not None and self._win is not None
        new_h = max(self._base_win_h, int(new_win_h))
        if new_h == self._win_h:
            return None

        c = self._canvas
        old_pill_y = self._pill_y
        self._win_h = new_h
        self._pill_y = self._win_h - self._pill_h - self._s(4)
        dy = self._pill_y - old_pill_y

        if dy != 0:
            for key in (
                "pill_bg",
                "dot_halo",
                "dot_core",
                "status_text",
                "timer_text",
                "hint_text",
                "done_snippet",
            ):
                iid = self._items.get(key)
                if iid is not None:
                    c.move(iid, 0, dy)
            for bid in self._bar_items:
                c.move(bid, 0, dy)

        if anchor_pill and self._hwnd:
            wa_left, wa_top, wa_right, wa_bottom = self._active_work_area
            margin = self._s(4)
            target_y = self._anchored_pill_screen_y - self._pill_y
            min_y = wa_top + margin
            max_y = max(min_y, wa_bottom - margin - self._win_h)
            new_y = max(min_y, min(max_y, target_y))
            min_x = wa_left + margin
            max_x = max(min_x, wa_right - margin - self._win_w)
            new_x = max(min_x, min(max_x, self._win_pos[0]))

            with self._cfg_lock:
                self._win_pos = (new_x, new_y)
                self._last_pos = (new_x, new_y)
            return (self._win_w, self._win_h, new_x, new_y)

        return (self._win_w, self._win_h, self._win_pos[0], self._win_pos[1])

    def _commit_window_geometry(self, geom: tuple[int, int, int, int] | None) -> None:
        """Atomically apply canvas height and window geometry in a single OS move/resize step."""
        if geom is None or self._canvas is None or self._win is None:
            return
        w, h, new_x, new_y = geom
        self._canvas.configure(height=h)
        self._win.geometry(f"{w}x{h}{new_x:+d}{new_y:+d}")
        self._win.update_idletasks()
        if self._hwnd:
            self._apply_ex_styles()
        if self._visible and self._hwnd:
            if self._mode == self._MODE_RECORDING:
                self._notify_recording_shown()

    def _resize_window_height(self, new_win_h: int, anchor_pill: bool = True) -> None:
        """Smoothly resize HUD height while anchoring the bottom capsule pill stationary (growing upward)."""
        geom = self._prepare_window_height(new_win_h, anchor_pill=anchor_pill)
        self._commit_window_geometry(geom)

    def _show_window_noactivate(self, recompute_anchor: bool = True) -> None:
        if not self._hwnd:
            return
        if recompute_anchor:
            x, y = self._compute_position()
            self._anchored_pill_screen_y = y + self._pill_y
        else:
            x, y = self._win_pos
        if self._win is not None:
            self._win.geometry(f"{self._win_w}x{self._win_h}{x:+d}{y:+d}")
        self._apply_ex_styles(click_through=(not self._is_interactive_mode()))
        _user32.ShowWindow(self._hwnd, _SW_SHOWNOACTIVATE)
        _user32.SetWindowPos(
            self._hwnd,
            _HWND_TOPMOST,
            x,
            y,
            self._win_w,
            self._win_h,
            _SWP_NOACTIVATE | _SWP_SHOWWINDOW,
        )
        self._visible = True
        if self._mode == self._MODE_RECORDING:
            self._notify_recording_shown()

    def _hide_window(self) -> None:
        self._rec_hovered = False
        self._rec_pressed = False
        self._rec_pressed_mono = 0.0
        self._hovered_widgets.clear()
        with self._cfg_lock:
            self._sub_card_rect = None
        self._set_recording_cursor(False)
        if self._hwnd:
            self._apply_ex_styles(click_through=True)
            _user32.ShowWindow(self._hwnd, _SW_HIDE)
        self._visible = False

    def _update_subtitle_card(
        self,
        text: str,
        dimmed: bool = False,
        warning_text: str = "",
    ) -> None:
        assert (
            self._canvas is not None
            and self._font_sub is not None
            and self._sub_viewport is not None
        )
        c = self._canvas
        vp = self._sub_viewport
        clean = (text or "").strip()
        warn = (warning_text or "").strip()
        is_warn_mode = (not clean) and bool(warn)
        display_text = warn if is_warn_mode else clean
        if not display_text:
            c.itemconfigure(self._items["sub_bg"], state="hidden")
            c.itemconfigure(self._items["sub_badge"], state="hidden")
            c.itemconfigure(self._items["sub_viewport_win"], state="hidden")
            c.itemconfigure(self._items["sub_scroll_track"], state="hidden")
            c.itemconfigure(self._items["sub_scroll_thumb"], state="hidden")
            for tid in self._sub_line_items:
                vp.itemconfigure(tid, state="hidden")
            if self._win_h != self._base_win_h:
                self._resize_window_height(
                    self._base_win_h,
                    anchor_pill=(self._mode in (self._MODE_RECORDING, self._MODE_POLISHING)),
                )
            with self._cfg_lock:
                self._sub_card_rect = None
                self._subtitle_state = {
                    "full_text": "",
                    "wrapped_lines": [],
                    "line_count": 0,
                    "card_height": 0,
                    "viewport_height": 0,
                    "total_text_height": 0,
                    "win_w": self._win_w,
                    "win_h": self._win_h,
                    "win_x": self._win_pos[0],
                    "win_y": self._win_pos[1],
                    "pill_y": self._pill_y,
                    "pill_screen_y": self._win_pos[1] + self._pill_y,
                    "work_area": self._active_work_area,
                    "is_scrolled": False,
                    "has_ellipsis_truncation": False,
                    "subtitle_show_all": self._subtitle_show_all,
                }
            return

        card_w = self._win_w - self._s(20)
        card_x = (self._win_w - card_w) // 2
        pad_x = self._s(16)
        scroll_gutter = self._s(8)
        max_text_w = card_w - pad_x * 2 - scroll_gutter

        show_all = self._subtitle_show_all and not is_warn_mode
        wrap_key = (display_text, max_text_w, show_all, self._subtitle_font_size)
        if wrap_key == self._wrap_cache_key:
            lines = self._wrap_cache_lines
        else:
            if show_all:
                lines = _wrap_all_lines(display_text, self._font_sub, max_text_w)
            else:
                lines = _wrap_latest_lines(display_text, self._font_sub, max_text_w, max_lines=3)
            self._wrap_cache_key = wrap_key
            self._wrap_cache_lines = lines

        if not lines:
            c.itemconfigure(self._items["sub_bg"], state="hidden")
            c.itemconfigure(self._items["sub_badge"], state="hidden")
            c.itemconfigure(self._items["sub_viewport_win"], state="hidden")
            c.itemconfigure(self._items["sub_scroll_track"], state="hidden")
            c.itemconfigure(self._items["sub_scroll_thumb"], state="hidden")
            with self._cfg_lock:
                self._sub_card_rect = None
            return

        line_h = max(
            self._s(self._subtitle_font_size + 8),
            int(self._font_sub.metrics("linespace")) + self._s(3),
        )
        header_h = self._s(18)
        pad_top = self._s(8)
        pad_bot = self._s(10)

        wa_left, wa_top, wa_right, wa_bottom = self._active_work_area
        wa_h = max(self._s(220), wa_bottom - wa_top)
        max_work_card_h = max(self._s(96), wa_h - self._pill_h - self._s(28))
        max_card_h = (
            min(self._s(self._subtitle_max_height), max_work_card_h)
            if show_all
            else min(self._s(120), max_work_card_h)
        )

        total_text_h = len(lines) * line_h
        desired_card_h = pad_top + header_h + total_text_h + pad_bot
        card_h = min(desired_card_h, max_card_h)
        viewport_h = max(line_h, card_h - pad_top - header_h - pad_bot)
        is_scrolled = show_all and (total_text_h > viewport_h)
        has_ellipsis = (not show_all) and bool(lines and lines[0].startswith("…"))

        # Prepare window height & pill shift first, then position all subtitle items before
        # committing OS window geometry in ONE atomic step (eliminates 1-frame visual jump).
        needed_win_h = max(
            self._base_win_h,
            card_h + self._s(14) + self._pill_h + self._s(4),
        )
        needed_win_h = min(needed_win_h, max(self._base_win_h, wa_h - self._s(8)))
        pending_geom = (
            self._prepare_window_height(needed_win_h, anchor_pill=True)
            if needed_win_h != self._win_h
            else None
        )

        card_bottom = self._pill_y - self._s(10)
        card_top = max(self._s(2), card_bottom - card_h)

        if is_warn_mode:
            photo = self._get_card_photo(
                "sub_card_warn",
                card_w,
                card_h,
                self._s(14),
                fill_rgb=(30, 24, 18),
                border_rgb=(146, 102, 42),
                top_highlight_rgb=(251, 191, 36),
            )
            card_bg_hex = "#1E1812"
            badge_text = "录音时长提醒" if "上限" in warn else "麦克风提示"
            badge_color = "#FBBF24"
            text_color = "#FDE68A"
        else:
            photo = self._get_card_photo(
                "sub_card_dim" if dimmed else "sub_card",
                card_w,
                card_h,
                self._s(14),
                fill_rgb=(19, 22, 30),
                border_rgb=(54, 62, 88) if dimmed else (48, 57, 78),
                top_highlight_rgb=(90, 102, 136),
            )
            card_bg_hex = "#13161E"
            eng = self._engine_badge_name or "Gemini"
            if warn and not dimmed:
                badge_text = f"⚠ {warn}"
                badge_color = "#FBBF24"
            else:
                badge_text = f"{eng} 正在收尾..." if dimmed else f"{eng} 实时字幕"
                live_color = "#2DD4BF" if eng == "百炼" else "#38BDF8"
                badge_color = "#818CF8" if dimmed else live_color
            text_color = "#94A3B8" if dimmed else "#F1F5F9"

        c.itemconfigure(self._items["sub_bg"], image=photo, state="normal")
        c.coords(self._items["sub_bg"], self._win_w // 2, card_bottom)

        c.itemconfigure(
            self._items["sub_badge"],
            text=badge_text,
            fill=badge_color,
            state="normal",
        )
        c.coords(
            self._items["sub_badge"],
            card_x + pad_x,
            card_top + pad_top + self._s(7),
        )

        # Ensure enough pooled text items in inner scrollable viewport (zero line cap!)
        while len(self._sub_line_items) < len(lines):
            tid = vp.create_text(
                0,
                0,
                text="",
                anchor="w",
                fill=text_color,
                font=self._font_sub,
                state="hidden",
            )
            self._sub_line_items.append(tid)

        vp.configure(width=max_text_w, height=viewport_h, bg=card_bg_hex)
        for idx, tid in enumerate(self._sub_line_items):
            if idx < len(lines):
                vp.itemconfigure(
                    tid,
                    text=lines[idx],
                    fill=text_color,
                    font=self._font_sub,
                    state="normal",
                )
                vp.coords(tid, 0, idx * line_h + line_h // 2)
            else:
                vp.itemconfigure(tid, state="hidden")

        scroll_h = max(viewport_h, total_text_h)
        vp.configure(scrollregion=(0, 0, max_text_w, scroll_h))
        if is_scrolled:
            vp.yview_moveto(1.0)
        else:
            vp.yview_moveto(0.0)

        vp_x = card_x + pad_x
        vp_y = card_top + pad_top + header_h
        c.coords(self._items["sub_viewport_win"], vp_x, vp_y)
        c.itemconfigure(
            self._items["sub_viewport_win"],
            width=max_text_w,
            height=viewport_h,
            state="normal",
        )

        # Draw subtle non-interactive scrollbar indicator on right edge when overflowing max height
        if is_scrolled:
            sx = card_x + card_w - self._s(10)
            track_top = vp_y + self._s(2)
            track_bot = vp_y + viewport_h - self._s(2)
            track_len = max(self._s(16), track_bot - track_top)
            thumb_len = max(self._s(16), int(round(track_len * (viewport_h / float(total_text_h)))))
            thumb_top = track_bot - thumb_len
            c.coords(self._items["sub_scroll_track"], sx, track_top, sx, track_bot)
            c.coords(self._items["sub_scroll_thumb"], sx, thumb_top, sx, track_bot)
            c.itemconfigure(self._items["sub_scroll_track"], state="normal")
            c.itemconfigure(self._items["sub_scroll_thumb"], state="normal")
        else:
            c.itemconfigure(self._items["sub_scroll_track"], state="hidden")
            c.itemconfigure(self._items["sub_scroll_thumb"], state="hidden")

        # Commit window geometry ONCE after all canvas items are at their exact final coordinates
        self._commit_window_geometry(pending_geom)

        with self._cfg_lock:
            self._sub_card_rect = (card_x, card_top, card_x + card_w, card_bottom)
            self._subtitle_state = {
                "full_text": display_text,
                "wrapped_lines": list(lines),
                "line_count": len(lines),
                "card_height": card_h,
                "viewport_height": viewport_h,
                "total_text_height": total_text_h,
                "win_w": self._win_w,
                "win_h": self._win_h,
                "win_x": self._win_pos[0],
                "win_y": self._win_pos[1],
                "pill_y": self._pill_y,
                "pill_screen_y": self._win_pos[1] + self._pill_y,
                "work_area": self._active_work_area,
                "is_scrolled": is_scrolled,
                "has_ellipsis_truncation": has_ellipsis,
                "subtitle_show_all": self._subtitle_show_all,
            }
        self._refresh_diagnostics_snapshot()

    def _apply_mode_visuals(self) -> None:
        assert self._canvas is not None
        c = self._canvas
        pw, ph = self._pill_w, self._pill_h
        pill_r = ph // 2

        if self._mode == self._MODE_RECORDING:
            self._set_recording_cursor(True)
            c.itemconfigure(self._items["timer_text"], state="normal", text="00:00")
            hint_str = self._format_recording_hint()
            with self._cfg_lock:
                self._hint_text_rendered = hint_str
            c.itemconfigure(
                self._items["hint_text"],
                state="normal",
                text=hint_str,
            )
            c.itemconfigure(self._items["done_snippet"], state="hidden")
            self._apply_recording_status_visuals()
            self._update_subtitle_card(
                self._preview_text,
                dimmed=False,
                warning_text=self._mic_warning_text,
            )

        elif self._mode == self._MODE_POLISHING:
            self._rec_hovered = False
            self._rec_pressed = False
            self._rec_pressed_mono = 0.0
            self._hovered_widgets.clear()
            self._set_recording_cursor(False)
            c.itemconfigure(
                self._items["pill_bg"],
                image=self._card_cache[("pill_pol", pw, ph, pill_r)],
            )
            c.itemconfigure(self._items["dot_halo"], state="normal", fill="#292654")
            c.itemconfigure(self._items["dot_core"], state="normal", fill="#818CF8")
            c.itemconfigure(self._items["status_text"], text="正在收尾...", fill="#EEF2FF")
            c.itemconfigure(self._items["timer_text"], state="hidden")
            pol_hint = self._engine_pill_label or "Gemini Live"
            with self._cfg_lock:
                self._hint_text_rendered = pol_hint
            c.itemconfigure(
                self._items["hint_text"],
                state="normal",
                text=pol_hint,
                fill="#94A3B8",
            )
            c.itemconfigure(self._items["done_snippet"], state="hidden")
            for bid in self._bar_items:
                c.itemconfigure(bid, state="normal")
            self._update_subtitle_card(self._preview_text, dimmed=True)

        elif self._mode == self._MODE_DONE:
            self._rec_hovered = False
            self._rec_pressed = False
            self._rec_pressed_mono = 0.0
            self._hovered_widgets.clear()
            self._set_recording_cursor(False)
            c.itemconfigure(
                self._items["pill_bg"],
                image=self._card_cache[("pill_done", pw, ph, pill_r)],
            )
            status_label = "已总结上屏" if self._done_summarized else "已上屏"
            halo_col = "#134E4A" if self._done_summarized else "#164236"
            dot_col = "#2DD4BF" if self._done_summarized else "#34D399"
            status_col = "#CCFBF1" if self._done_summarized else "#ECFDF5"
            snip_offset = 136 if self._done_summarized else 114
            cy = self._pill_y + ph // 2
            c.itemconfigure(self._items["dot_halo"], state="normal", fill=halo_col)
            c.itemconfigure(self._items["dot_core"], state="normal", fill=dot_col)
            c.itemconfigure(self._items["status_text"], text=status_label, fill=status_col)
            c.itemconfigure(self._items["timer_text"], state="hidden")
            c.itemconfigure(self._items["hint_text"], state="hidden")
            for bid in self._bar_items:
                c.itemconfigure(bid, state="hidden")
            # Collapse all line breaks (\r, \n, Unicode line separators) into single spaces
            # so the single-line "已上屏" / "已总结上屏" capsule NEVER renders vertically stacked text.
            flat_done = (
                self._done_text.replace("\r\n", " ")
                .replace("\r", " ")
                .replace("\n", " ")
                .replace("\u2028", " ")
                .replace("\u2029", " ")
            )
            snippet = " ".join(flat_done.split())
            max_chars = 24 if self._done_summarized else 26
            if len(snippet) > max_chars:
                snippet = snippet[: max_chars - 1] + "…"
            if snippet and self._font_hint is not None:
                max_snip_w = max(self._s(80), self._pill_w - self._s(snip_offset + 20))
                while len(snippet) > 2 and self._font_hint.measure(snippet) > max_snip_w:
                    snippet = snippet[:-2].rstrip() + "…"
            c.coords(self._items["done_snippet"], self._pill_x + self._s(snip_offset), cy)
            c.itemconfigure(
                self._items["done_snippet"],
                text=snippet,
                fill="#A7F3D0" if self._done_summarized else "#94A3B8",
                state="normal" if snippet else "hidden",
            )
            with self._cfg_lock:
                self._done_snippet_rendered = snippet
                self._done_status_rendered = status_label
            self._update_subtitle_card("", dimmed=False)

        elif self._mode == self._MODE_ERROR:
            self._rec_hovered = False
            self._rec_pressed = False
            self._rec_pressed_mono = 0.0
            self._hovered_widgets.clear()
            self._set_recording_cursor(False)
            c.itemconfigure(
                self._items["pill_bg"],
                image=self._card_cache[("pill_err", pw, ph, pill_r)],
            )
            cy = self._pill_y + ph // 2
            c.itemconfigure(self._items["dot_halo"], state="normal", fill="#5C1D28")
            c.itemconfigure(self._items["dot_core"], state="normal", fill="#F87171")
            c.itemconfigure(self._items["status_text"], text="识别失败", fill="#FEF2F2")
            c.itemconfigure(self._items["timer_text"], state="hidden")
            c.itemconfigure(self._items["hint_text"], state="hidden")
            for bid in self._bar_items:
                c.itemconfigure(bid, state="hidden")
            err_msg = " ".join(self._error_text.split())
            if len(err_msg) > 36:
                err_msg = err_msg[:35] + "…"
            c.coords(self._items["done_snippet"], self._pill_x + self._s(114), cy)
            c.itemconfigure(
                self._items["done_snippet"],
                text=err_msg,
                fill="#FCA5A5",
                state="normal" if err_msg else "hidden",
            )
            self._update_subtitle_card("", dimmed=False)

        elif self._mode == self._MODE_CLIPBOARD_FALLBACK:
            self._set_recording_cursor(True)
            key = "pill_clip_hover" if (self._rec_hovered or self._rec_pressed) else "pill_clip"
            c.itemconfigure(
                self._items["pill_bg"],
                image=self._card_cache[(key, pw, ph, pill_r)],
            )
            cy = self._pill_y + ph // 2
            c.itemconfigure(self._items["dot_halo"], state="normal", fill="#78350F")
            c.itemconfigure(self._items["dot_core"], state="normal", fill="#F59E0B")
            c.itemconfigure(self._items["status_text"], text="已存剪贴板", fill="#FEF3C7")
            c.itemconfigure(self._items["timer_text"], state="hidden")
            repaste_hint = "点击一键重贴"
            with self._cfg_lock:
                self._hint_text_rendered = repaste_hint
            c.itemconfigure(
                self._items["hint_text"],
                state="normal",
                text=repaste_hint,
                fill="#FDE68A",
            )
            for bid in self._bar_items:
                c.itemconfigure(bid, state="hidden")
            flat_msg = " ".join((self._clipboard_fallback_reason or self._clipboard_fallback_text).split())
            if len(flat_msg) > 20:
                flat_msg = flat_msg[:19] + "…"
            c.coords(self._items["done_snippet"], self._pill_x + self._s(126), cy)
            c.itemconfigure(
                self._items["done_snippet"],
                text=flat_msg,
                fill="#FCD34D",
                state="normal" if flat_msg else "hidden",
            )
            self._update_subtitle_card("", dimmed=False)

        # Refresh visible text snapshot for diagnostics & regression tests
        self._refresh_diagnostics_snapshot()

    def _drain_commands(self) -> bool:
        """Process queued commands, coalescing high-frequency preview bursts to render only the latest frame."""
        pending_preview: str | None = None

        def _flush_pending_preview() -> None:
            nonlocal pending_preview
            if pending_preview is None:
                return
            latest = pending_preview
            pending_preview = None
            if self._mode in (self._MODE_RECORDING, self._MODE_POLISHING):
                if latest != self._preview_text:
                    self._preview_text = latest
                    self._update_subtitle_card(
                        self._preview_text,
                        dimmed=(self._mode == self._MODE_POLISHING),
                        warning_text="" if self._mode == self._MODE_POLISHING else self._mic_warning_text,
                    )

        while True:
            try:
                cmd, payload = self._cmd_queue.get_nowait()
            except queue.Empty:
                _flush_pending_preview()
                return True

            if cmd == "quit":
                pending_preview = None
                self._hide_window()
                # Release all Tk/ImageTk handles strictly on the UI thread to prevent Tcl_AsyncDelete
                self._card_cache.clear()
                self._font_status = None
                self._font_timer = None
                self._font_hint = None
                self._font_sub = None
                self._font_badge = None
                self._sub_viewport = None
                self._canvas = None
                self._win = None
                root = self._root
                self._root = None
                if root is not None:
                    try:
                        root.quit()
                        root.destroy()
                    except Exception:
                        pass
                return False

            if cmd == "preview":
                if self._mode in (self._MODE_RECORDING, self._MODE_POLISHING):
                    pending_preview = str(payload or "")
                continue

            if cmd == "config_updated":
                self._wrap_cache_key = None
                if pending_preview is not None and self._mode in (self._MODE_RECORDING, self._MODE_POLISHING):
                    self._preview_text = pending_preview
                    pending_preview = None
                if self._font_sub is not None:
                    try:
                        self._font_sub.configure(size=-self._s(self._subtitle_font_size))
                    except Exception:
                        pass
                if self._win is not None:
                    try:
                        self._win.attributes("-alpha", self._alpha)
                        self._apply_ex_styles()
                    except Exception:
                        pass
                if self._mode in (self._MODE_RECORDING, self._MODE_POLISHING):
                    self._apply_mode_visuals()

            elif cmd == "engine_label":
                if pending_preview is not None and self._mode in (self._MODE_RECORDING, self._MODE_POLISHING):
                    self._preview_text = pending_preview
                    pending_preview = None
                if isinstance(payload, dict):
                    if payload.get("badge"):
                        self._engine_badge_name = str(payload["badge"])
                    if payload.get("pill"):
                        self._engine_pill_label = str(payload["pill"])
                if self._mode in (self._MODE_RECORDING, self._MODE_POLISHING):
                    self._apply_mode_visuals()

            elif cmd == "recording":
                pending_preview = None
                self._mode = self._MODE_RECORDING
                self._rec_start_mono = float(payload["start"])
                self._get_levels = payload["get_levels"]
                self._active_anchor = payload.get("anchor")
                if payload.get("hotkey_label"):
                    self._hotkey_label = str(payload["hotkey_label"])
                if payload.get("engine_badge_name"):
                    self._engine_badge_name = str(payload["engine_badge_name"])
                if payload.get("engine_pill_label"):
                    self._engine_pill_label = str(payload["engine_pill_label"])
                self._preview_text = ""
                st_kind, st_label = _normalize_recording_status(
                    str(payload.get("initial_status") or "正在聆听"),
                    payload.get("initial_status_kind"),
                )
                self._recording_status_kind = st_kind
                self._recording_status_text = st_label
                self._mic_warning_text = str(payload.get("initial_warning") or "")
                self._done_text = ""
                self._done_summarized = False
                self._error_text = ""
                self._done_hide_at = 0.0
                self._smoothed_bars = [0.05] * self._num_bars
                self._apply_mode_visuals()
                self._show_window_noactivate()

            elif cmd == "rec_status":
                if isinstance(payload, tuple) and len(payload) == 2:
                    raw_txt, raw_kind = payload
                else:
                    raw_txt, raw_kind = payload, None
                st_kind, st_label = _normalize_recording_status(str(raw_txt or "正在聆听"), raw_kind)
                self._recording_status_kind = st_kind
                self._recording_status_text = st_label
                if self._mode == self._MODE_RECORDING and self._canvas is not None:
                    self._apply_recording_status_visuals()

            elif cmd == "mic_warning":
                if pending_preview is not None and self._mode in (self._MODE_RECORDING, self._MODE_POLISHING):
                    self._preview_text = pending_preview
                    pending_preview = None
                self._mic_warning_text = str(payload or "")
                if self._mode == self._MODE_RECORDING:
                    self._update_subtitle_card(
                        self._preview_text,
                        dimmed=False,
                        warning_text=self._mic_warning_text,
                    )

            elif cmd == "polishing":
                if pending_preview is not None:
                    self._preview_text = pending_preview
                    pending_preview = None
                self._mode = self._MODE_POLISHING
                self._get_levels = None
                self._done_hide_at = 0.0
                self._apply_mode_visuals()
                self._show_window_noactivate(recompute_anchor=False)

            elif cmd == "done":
                pending_preview = None
                self._mode = self._MODE_DONE
                self._get_levels = None
                if isinstance(payload, dict):
                    raw_done = str(payload.get("text", "") or "")
                    self._done_summarized = bool(payload.get("summarized", False))
                else:
                    raw_done = str(payload or "")
                    self._done_summarized = False
                self._done_text = " ".join(
                    raw_done.replace("\r\n", " ")
                    .replace("\r", " ")
                    .replace("\n", " ")
                    .replace("\u2028", " ")
                    .replace("\u2029", " ")
                    .split()
                )
                flash_ms = (
                    max(self._done_flash_ms, 1100)
                    if self._done_summarized
                    else self._done_flash_ms
                )
                self._done_hide_at = time.monotonic() + (flash_ms / 1000.0)
                self._apply_mode_visuals()
                self._show_window_noactivate(recompute_anchor=True)

            elif cmd == "error":
                pending_preview = None
                self._mode = self._MODE_ERROR
                self._get_levels = None
                self._error_text = str(payload.get("message", "网络超时，请重试"))
                dur_ms = int(payload.get("duration_ms", self._error_flash_ms))
                self._done_hide_at = time.monotonic() + (dur_ms / 1000.0)
                self._apply_mode_visuals()
                self._show_window_noactivate(recompute_anchor=True)

            elif cmd == "clipboard_fallback":
                pending_preview = None
                self._mode = self._MODE_CLIPBOARD_FALLBACK
                self._get_levels = None
                self._clipboard_fallback_text = str(payload.get("text", "") or "")
                self._clipboard_fallback_reason = str(payload.get("reason", "已存剪贴板") or "已存剪贴板")
                dur_ms = int(payload.get("duration_ms", 5500))
                self._done_hide_at = time.monotonic() + (dur_ms / 1000.0)
                self._apply_mode_visuals()
                self._show_window_noactivate(recompute_anchor=True)

            elif cmd == "hide":
                pending_preview = None
                self._mode = self._MODE_HIDDEN
                self._get_levels = None
                self._preview_text = ""
                self._recording_status_kind = "listening"
                self._recording_status_text = "正在聆听"
                self._mic_warning_text = ""
                self._done_text = ""
                self._done_summarized = False
                self._error_text = ""
                self._done_hide_at = 0.0
                self._hide_window()
                self._refresh_diagnostics_snapshot()

    def _animate_frame(self) -> None:
        assert self._canvas is not None
        c = self._canvas
        now = time.monotonic()
        cy = self._pill_y + self._pill_h // 2
        max_half_h = self._s(16.5)
        min_half_h = self._s(2.4)

        if self._mode == self._MODE_RECORDING:
            elapsed = max(0.0, now - self._rec_start_mono)
            mins = int(elapsed) // 60
            secs = int(elapsed) % 60
            c.itemconfigure(self._items["timer_text"], text=f"{mins:02d}:{secs:02d}")

            # Smooth breathing status dot (amber-red alert pulse on disconnect/error)
            pulse = 0.5 + 0.5 * math.sin(now * (6.8 if self._recording_status_kind in ("disconnected", "error") else 5.2))
            dot_cx = self._pill_x + self._s(26)
            r_halo = self._s(7.5 + 3.0 * pulse)
            c.coords(
                self._items["dot_halo"],
                dot_cx - r_halo,
                cy - r_halo,
                dot_cx + r_halo,
                cy + r_halo,
            )
            if self._recording_status_kind == "disconnected":
                c.itemconfigure(
                    self._items["dot_halo"],
                    fill=_lerp_color((102, 42, 16), (180, 68, 18), pulse),
                )
                c.itemconfigure(
                    self._items["dot_core"],
                    fill=_lerp_color((245, 158, 11), (239, 68, 68), pulse),
                )
                return
            if self._recording_status_kind == "error":
                c.itemconfigure(
                    self._items["dot_halo"],
                    fill=_lerp_color((112, 24, 34), (190, 32, 46), pulse),
                )
                c.itemconfigure(
                    self._items["dot_core"],
                    fill=_lerp_color((239, 68, 68), (252, 165, 165), pulse),
                )
                return
            if self._recording_status_kind in ("connecting", "reconnecting"):
                c.itemconfigure(
                    self._items["dot_halo"],
                    fill=_lerp_color((72, 48, 16), (138, 88, 22), pulse),
                )
                c.itemconfigure(
                    self._items["dot_core"],
                    fill=_lerp_color((217, 119, 6), (251, 191, 36), pulse),
                )
            else:
                c.itemconfigure(
                    self._items["dot_halo"],
                    fill=_lerp_color((52, 20, 28), (120, 32, 48), pulse),
                )
                c.itemconfigure(
                    self._items["dot_core"],
                    fill=_lerp_color((225, 52, 72), (255, 86, 102), pulse),
                )

            # Query real-time FFT bars
            raw_bars: list[float]
            rms = 0.0
            if self._get_levels is not None:
                try:
                    raw_bars, rms = self._get_levels()
                except Exception:
                    raw_bars = [0.0] * self._num_bars
            else:
                raw_bars = [0.0] * self._num_bars

            if len(raw_bars) != self._num_bars:
                raw_bars = [0.0] * self._num_bars

            # Smooth attack/release + gentle alive idle breathing when silent
            for i, bid in enumerate(self._bar_items):
                idle_wave = 0.055 + 0.035 * (0.5 + 0.5 * math.sin(now * 3.4 + i * 0.45))
                target = max(idle_wave, raw_bars[i])
                prev = self._smoothed_bars[i]
                alpha = 0.56 if target > prev else 0.24
                val = prev + (target - prev) * alpha
                self._smoothed_bars[i] = val

                half_h = min_half_h + (max_half_h - min_half_h) * val
                bx = self._bar_xs[i]
                c.coords(bid, bx, cy - half_h, bx, cy + half_h)

                # Color transitions smoothly from calm slate -> vibrant coral-rose when talking
                energy = max(0.0, min(1.0, (val - 0.10) / 0.65))
                if rms < 0.0010 and energy < 0.15:
                    color = _lerp_color((72, 86, 112), (105, 118, 145), val * 2.0)
                else:
                    color = _lerp_color((112, 128, 160), (255, 96, 116), energy)
                c.itemconfigure(bid, fill=color)

        elif self._mode == self._MODE_POLISHING:
            # Flowing blue-violet shimmer wave across the 20 bars
            pulse = 0.5 + 0.5 * math.sin(now * 6.0)
            c.itemconfigure(
                self._items["dot_core"],
                fill=_lerp_color((96, 165, 250), (167, 139, 250), pulse),
            )
            c.itemconfigure(
                self._items["dot_halo"],
                fill=_lerp_color((36, 42, 84), (68, 60, 138), pulse),
            )
            for i, bid in enumerate(self._bar_items):
                wave = 0.5 + 0.5 * math.sin(now * 7.5 - i * 0.48)
                val = 0.14 + 0.62 * (wave ** 1.4)
                half_h = min_half_h + (max_half_h - min_half_h) * val
                bx = self._bar_xs[i]
                c.coords(bid, bx, cy - half_h, bx, cy + half_h)
                color = _lerp_color((96, 165, 250), (167, 139, 250), wave)
                c.itemconfigure(bid, fill=color)

        elif self._mode in (self._MODE_DONE, self._MODE_ERROR, self._MODE_CLIPBOARD_FALLBACK):
            if self._done_hide_at > 0.0 and now >= self._done_hide_at:
                self._mode = self._MODE_HIDDEN
                self._done_hide_at = 0.0
                self._hide_window()

    def _schedule_tick(self) -> None:
        if self._root is None:
            return
        if not self._drain_commands():
            return
        if self._mode != self._MODE_HIDDEN:
            self._animate_frame()
            interval_ms = max(25, int(round(1000.0 / float(self._fps))))
        else:
            # Low-power idle poll when HUD is hidden (near-zero CPU!)
            interval_ms = 50
        self._root.after(interval_ms, self._schedule_tick)
