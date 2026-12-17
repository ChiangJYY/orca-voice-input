"""System tray icon (pystray) with Idle / Recording / Polishing states."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Callable

import pystray
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


class AppState(str, Enum):
    IDLE = "idle"
    RECORDING = "recording"
    POLISHING = "polishing"


_STATE_LABELS: dict[AppState, str] = {
    AppState.IDLE: "空闲",
    AppState.RECORDING: "录音中...",
    AppState.POLISHING: "识别与润色中...",
}


def create_state_icon(state: AppState, size: int = 64) -> Image.Image:
    """Draw crisp programmatic 64x64 tray icons for the 3 states."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = 4
    if state == AppState.IDLE:
        bg = (37, 99, 235, 255)  # Calm blue
    elif state == AppState.RECORDING:
        bg = (220, 38, 38, 255)  # Vivid red
    else:
        bg = (217, 119, 6, 255)  # Warm amber

    draw.ellipse((pad, pad, size - pad, size - pad), fill=bg)

    white = (255, 255, 255, 255)
    if state == AppState.POLISHING:
        # Three crisp processing dots
        r = 5
        cy = size // 2
        for cx in (size // 2 - 14, size // 2, size // 2 + 14):
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=white)
    else:
        # Minimalist microphone silhouette
        cx = size // 2
        # Mic capsule
        draw.rounded_rectangle(
            (cx - 8, 14, cx + 8, 36), radius=8, fill=white
        )
        # Mic stand arc
        draw.arc(
            (cx - 14, 22, cx + 14, 44),
            start=0,
            end=180,
            fill=white,
            width=3,
        )
        # Stem & base
        draw.line((cx, 44, cx, 51), fill=white, width=3)
        draw.line((cx - 8, 51, cx + 8, 51), fill=white, width=3)

    return img


class TrayController:
    def __init__(
        self,
        get_hotkey_name: Callable[[], str],
        on_open_config: Callable[[], None],
        on_reload_config: Callable[[], None],
        on_exit: Callable[[], None],
        get_mic_name: Callable[[], str] | None = None,
        get_mode: Callable[[], str] | None = None,
        on_switch_mode: Callable[[str], None] | None = None,
        on_open_panel: Callable[[], None] | None = None,
        get_floating_mic_enabled: Callable[[], bool] | None = None,
        on_toggle_floating_mic: Callable[[], None] | None = None,
        get_last_repaste_available: Callable[[], bool] | None = None,
        on_repaste_last: Callable[[], None] | None = None,
    ) -> None:
        self._get_hotkey_name = get_hotkey_name
        self._get_mic_name = get_mic_name
        self._get_mode = get_mode
        self._on_switch_mode = on_switch_mode
        self._on_open_panel = on_open_panel
        self._get_floating_mic_enabled = get_floating_mic_enabled
        self._on_toggle_floating_mic = on_toggle_floating_mic
        self._get_last_repaste_available = get_last_repaste_available
        self._on_repaste_last = on_repaste_last
        self._on_open_config = on_open_config
        self._on_reload_config = on_reload_config
        self._on_exit = on_exit
        self._state = AppState.IDLE
        self._icons: dict[AppState, Image.Image] = {
            s: create_state_icon(s) for s in AppState
        }
        self._tray = pystray.Icon(
            name="orca_voice_input",
            icon=self._icons[AppState.IDLE],
            title=self._make_title(),
            menu=self._build_menu(),
        )

    def _current_mode(self) -> str:
        if self._get_mode is None:
            return "gemini_live"
        try:
            m = str(self._get_mode() or "gemini_live").strip().lower()
            return "dashscope_live" if m == "dashscope_live" else "gemini_live"
        except Exception:
            return "gemini_live"

    def _current_engine_short_label(self) -> str:
        return "百炼" if self._current_mode() == "dashscope_live" else "Gemini"

    def _current_mic_label(self) -> str:
        if self._get_mic_name is None:
            return ""
        try:
            return str(self._get_mic_name() or "").strip()
        except Exception:
            return ""

    def _make_title(self) -> str:
        eng = self._current_engine_short_label()
        base = (
            f"语音输入[{eng}] - {_STATE_LABELS[self._state]} "
            f"(热键: {self._get_hotkey_name()})"
        )
        mic = self._current_mic_label()
        if mic:
            full = f"{base}\n麦: {mic}"
            # Windows NOTIFYICONDATA.szTip limit is 127 chars
            return full[:124] + "…" if len(full) > 125 else full
        return base

    def _build_menu(self) -> pystray.Menu:
        items: list[pystray.MenuItem] = []
        if self._on_open_panel is not None:
            items.extend(
                [
                    pystray.MenuItem(
                        "打开控制面板...",
                        self._handle_open_panel,
                        default=True,
                    ),
                    pystray.Menu.SEPARATOR,
                ]
            )
        items.append(
            pystray.MenuItem(
                lambda _item: (
                    f"状态: {_STATE_LABELS[self._state]} "
                    f"[{self._get_hotkey_name()}]"
                ),
                None,
                enabled=False,
            )
        )
        if self._get_mic_name is not None:
            items.append(
                pystray.MenuItem(
                    lambda _item: f"麦克风: {self._current_mic_label() or '未检测'}",
                    None,
                    enabled=False,
                )
            )
        if self._on_switch_mode is not None:
            items.extend(
                [
                    pystray.Menu.SEPARATOR,
                    pystray.MenuItem(
                        lambda _item: (
                            f"{'●' if self._current_mode() == 'gemini_live' else '○'} "
                            "语音引擎：Gemini 3.5 Live (海外)"
                        ),
                        self._handle_switch_gemini,
                        checked=lambda _item: self._current_mode() == "gemini_live",
                        radio=True,
                    ),
                    pystray.MenuItem(
                        lambda _item: (
                            f"{'●' if self._current_mode() == 'dashscope_live' else '○'} "
                            "语音引擎：阿里云百炼流式 (国产直连)"
                        ),
                        self._handle_switch_dashscope,
                        checked=lambda _item: self._current_mode() == "dashscope_live",
                        radio=True,
                    ),
                ]
            )
        if self._on_toggle_floating_mic is not None:
            items.extend(
                [
                    pystray.Menu.SEPARATOR,
                    pystray.MenuItem(
                        "显示悬浮窗入口",
                        self._handle_toggle_floating_mic,
                        checked=lambda _item: self._is_floating_mic_enabled(),
                    ),
                ]
            )
        if self._on_repaste_last is not None:
            items.append(
                pystray.MenuItem(
                    "重新粘贴上次语音文本",
                    self._handle_repaste_last,
                    enabled=lambda _item: self._has_repaste_text(),
                )
            )
        items.extend(
            [
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("打开配置文件 (config.json)", self._handle_open_config),
                pystray.MenuItem("重载配置", self._handle_reload_config),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("退出", self._handle_exit),
            ]
        )
        return pystray.Menu(*items)

    def _handle_open_panel(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        if self._on_open_panel is not None:
            self._on_open_panel()

    def _handle_switch_gemini(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        if self._on_switch_mode is not None:
            self._on_switch_mode("gemini_live")

    def _handle_switch_dashscope(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        if self._on_switch_mode is not None:
            self._on_switch_mode("dashscope_live")

    def _is_floating_mic_enabled(self) -> bool:
        if self._get_floating_mic_enabled is None:
            return True
        try:
            return bool(self._get_floating_mic_enabled())
        except Exception:
            return True

    def _handle_toggle_floating_mic(
        self, _icon: pystray.Icon, _item: pystray.MenuItem
    ) -> None:
        if self._on_toggle_floating_mic is not None:
            self._on_toggle_floating_mic()

    def _has_repaste_text(self) -> bool:
        if self._get_last_repaste_available is None:
            return False
        try:
            return bool(self._get_last_repaste_available())
        except Exception:
            return False

    def _handle_repaste_last(
        self, _icon: pystray.Icon, _item: pystray.MenuItem
    ) -> None:
        if self._on_repaste_last is not None:
            self._on_repaste_last()

    def _handle_open_config(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        self._on_open_config()

    def _handle_reload_config(
        self, _icon: pystray.Icon, _item: pystray.MenuItem
    ) -> None:
        self._on_reload_config()

    def _handle_exit(self, _icon: pystray.Icon, _item: pystray.MenuItem) -> None:
        self._on_exit()

    def set_state(self, state: AppState) -> None:
        self._state = state
        try:
            self._tray.icon = self._icons[state]
            self._tray.title = self._make_title()
            self._tray.update_menu()
        except Exception as exc:
            logger.debug("更新托盘状态时忽略异常: %s", exc)

    def refresh_title(self) -> None:
        try:
            self._tray.title = self._make_title()
            self._tray.update_menu()
        except Exception:
            pass

    def _on_tray_setup(self, icon: pystray.Icon) -> None:
        try:
            icon.visible = True
            hwnd = int(getattr(icon, "_hwnd", 0) or 0)
            logger.info(
                "系统托盘图标已注册就绪 (hwnd=%d, visible=%s, title=%s)",
                hwnd,
                bool(icon.visible),
                (icon.title or "").replace("\n", " | "),
            )
        except Exception:
            logger.exception("注册系统托盘图标失败")

    def run(self) -> None:
        self._tray.run(setup=self._on_tray_setup)

    def stop(self) -> None:
        try:
            self._tray.stop()
        except Exception:
            pass
