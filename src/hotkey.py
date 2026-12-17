"""Global toggle hotkey + conditional Esc-to-cancel listener (Right Alt by default)."""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from ctypes import wintypes
from typing import Any, Callable

from pynput import keyboard

logger = logging.getLogger(__name__)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.OpenInputDesktop.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_user32.OpenInputDesktop.restype = wintypes.HANDLE
_user32.CloseDesktop.argtypes = [wintypes.HANDLE]
_user32.CloseDesktop.restype = wintypes.BOOL
_DESKTOP_READOBJECTS = 0x0001


def _is_input_desktop_accessible() -> bool:
    """Return True when the interactive desktop is unlocked & accessible (False on lock/UAC desktop)."""
    try:
        hdesk = _user32.OpenInputDesktop(0, False, _DESKTOP_READOBJECTS)
        if hdesk:
            _user32.CloseDesktop(hdesk)
            return True
        return False
    except Exception:
        return True


def _is_any_vk_physically_down(vks: set[int]) -> bool:
    try:
        return any(bool(_user32.GetAsyncKeyState(int(vk)) & 0x8000) for vk in vks)
    except Exception:
        return False

WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105

VK_ESCAPE = 0x1B

# Windows Virtual-Key codes for friendly config names
KEY_NAME_TO_VK: dict[str, set[int]] = {
    "right_alt": {0xA5},  # VK_RMENU
    "alt_r": {0xA5},
    "alt_gr": {0xA5},
    "left_alt": {0xA4},  # VK_LMENU
    "alt_l": {0xA4},
    "right_ctrl": {0xA3},  # VK_RCONTROL
    "ctrl_r": {0xA3},
    "left_ctrl": {0xA2},  # VK_LCONTROL
    "ctrl_l": {0xA2},
    "right_shift": {0xA1},
    "shift_r": {0xA1},
    "caps_lock": {0x14},
    "pause": {0x13},
    "insert": {0x2D},
    "scroll_lock": {0x91},
    "print_screen": {0x2C},
    "media_play_pause": {0xB3},
    "media_volume_mute": {0xAD},
    "media_next": {0xB0},
    "media_previous": {0xB1},
    "launch_app1": {0xB6},
    "launch_app2": {0xB7},
    "num_lock": {0x90},
    "space": {0x20},
    "tab": {0x09},
    "esc": {0x1B},
}
for _i in range(1, 25):
    KEY_NAME_TO_VK[f"f{_i}"] = {0x6F + _i}  # VK_F1=0x70 .. VK_F24=0x87

_FRIENDLY_LABELS: dict[str, str] = {
    "right_alt": "右 Alt",
    "alt_r": "右 Alt",
    "alt_gr": "右 Alt",
    "left_alt": "左 Alt",
    "alt_l": "左 Alt",
    "right_ctrl": "右 Ctrl",
    "ctrl_r": "右 Ctrl",
    "left_ctrl": "左 Ctrl",
    "ctrl_l": "左 Ctrl",
    "right_shift": "右 Shift",
    "shift_r": "右 Shift",
    "caps_lock": "Caps",
    "pause": "Pause",
    "insert": "Insert",
}


def format_hotkey_label(key_spec: str) -> str:
    spec = key_spec.strip().lower().replace("-", "_").replace(" ", "_")
    if spec in _FRIENDLY_LABELS:
        return _FRIENDLY_LABELS[spec]
    return key_spec.strip().upper()


def parse_hotkey_vks(key_spec: str) -> set[int]:
    spec = key_spec.strip().lower().replace("-", "_").replace(" ", "_")
    if spec in KEY_NAME_TO_VK:
        return set(KEY_NAME_TO_VK[spec])
    if spec.startswith("vk:"):
        val_str = spec[3:].strip()
        vk = int(val_str, 16) if val_str.startswith("0x") else int(val_str)
        return {vk}
    if len(spec) == 1 and spec.isalnum():
        return {ord(spec.upper())}
    raise ValueError(
        f"不支持的快捷键配置 '{key_spec}'。"
        f"可选名称如 right_alt / f9 / f12 / pause / insert / right_ctrl 或 'vk:165'"
    )


class HotkeyListener:
    """Listens for a toggle hotkey and optional Esc-to-cancel via Windows LL hook."""

    def __init__(
        self,
        hotkey_cfg: dict[str, Any],
        on_toggle: Callable[[], None],
        on_cancel: Callable[[], None] | None = None,
        is_recording: Callable[[], bool] | None = None,
    ) -> None:
        self._on_toggle = on_toggle
        self._on_cancel = on_cancel
        self._is_recording = is_recording
        self._lock = threading.Lock()
        self._listener: keyboard.Listener | None = None
        self._watchdog_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._running: bool = False
        self._key_is_down = False
        self._key_down_since: float = 0.0
        self._esc_suppressed = False
        self._last_trigger_ts = 0.0
        self._last_event_mono: float = 0.0
        self._rehook_count: int = 0
        self._target_vks: set[int] = {0xA5}
        self._key_name: str = "right_alt"
        self._suppress: bool = True
        self._debounce_sec: float = 0.25
        self.update_config(hotkey_cfg)

    @property
    def rehook_count(self) -> int:
        with self._lock:
            return self._rehook_count

    def is_healthy(self) -> bool:
        with self._lock:
            return bool(self._running and self._listener is not None and self._listener.is_alive())

    @property
    def key_name(self) -> str:
        with self._lock:
            return self._key_name

    @property
    def key_label(self) -> str:
        return format_hotkey_label(self.key_name)

    def update_config(self, hotkey_cfg: dict[str, Any]) -> None:
        key_name = str(hotkey_cfg.get("key", "right_alt")).strip()
        target_vks = parse_hotkey_vks(key_name)
        suppress = bool(hotkey_cfg.get("suppress", True))
        debounce_sec = max(0.05, float(hotkey_cfg.get("debounce_ms", 250)) / 1000.0)
        with self._lock:
            self._key_name = key_name
            self._target_vks = target_vks
            self._suppress = suppress
            self._debounce_sec = debounce_sec
            self._key_is_down = False
            self._esc_suppressed = False
        logger.info(
            "热键配置已更新: key=%s (vk=%s, suppress=%s, debounce=%.0fms)",
            key_name,
            [hex(v) for v in sorted(target_vks)],
            suppress,
            debounce_sec * 1000.0,
        )

    def _win32_event_filter(self, msg: int, data: Any) -> bool:
        self._last_event_mono = time.monotonic()
        vk = getattr(data, "vkCode", None)

        # Conditional Esc cancellation: ONLY intercept Esc when actively recording!
        if (
            vk == VK_ESCAPE
            and self._on_cancel is not None
            and self._is_recording is not None
            and VK_ESCAPE not in self._target_vks
        ):
            if msg in (WM_KEYDOWN, WM_SYSKEYDOWN):
                if self._is_recording():
                    self._esc_suppressed = True
                    threading.Thread(target=self._safe_cancel, daemon=True).start()
                    if self._listener is not None:
                        self._listener.suppress_event()
                        return False
            elif msg in (WM_KEYUP, WM_SYSKEYUP):
                if self._esc_suppressed:
                    self._esc_suppressed = False
                    if self._listener is not None:
                        self._listener.suppress_event()
                        return False
            return True

        with self._lock:
            if vk not in self._target_vks:
                return True
            suppress = self._suppress
            should_fire = False

            if msg in (WM_KEYDOWN, WM_SYSKEYDOWN):
                if not self._key_is_down:
                    self._key_is_down = True
                    self._key_down_since = time.monotonic()
                    now = self._key_down_since
                    if now - self._last_trigger_ts >= self._debounce_sec:
                        self._last_trigger_ts = now
                        should_fire = True
            elif msg in (WM_KEYUP, WM_SYSKEYUP):
                self._key_is_down = False
                self._key_down_since = 0.0

        if should_fire:
            # Never block the Windows low-level hook thread
            threading.Thread(target=self._safe_fire, daemon=True).start()

        if suppress and self._listener is not None:
            self._listener.suppress_event()
            return False
        return True

    def _safe_fire(self) -> None:
        try:
            self._on_toggle()
        except Exception:
            logger.exception("处理热键切换事件时出错")

    def _safe_cancel(self) -> None:
        try:
            if self._on_cancel is not None:
                self._on_cancel()
        except Exception:
            logger.exception("处理 Esc 取消录音事件时出错")

    def _start_listener_unlocked(self) -> None:
        listener = keyboard.Listener(
            win32_event_filter=self._win32_event_filter,
            suppress=False,
        )
        listener.start()
        self._listener = listener

    def _rehook(self, reason: str) -> None:
        with self._lock:
            if not self._running:
                return
            old = self._listener
            self._listener = None
            self._key_is_down = False
            self._key_down_since = 0.0
            self._esc_suppressed = False

        if old is not None:
            try:
                old.stop()
            except Exception:
                pass
            try:
                old.join(timeout=0.5)
            except Exception:
                pass

        with self._lock:
            if not self._running:
                return
            self._start_listener_unlocked()
            self._rehook_count += 1
            cnt = self._rehook_count
        logger.info("全局热键钩子已自动自愈重建 (reason=%s, rehook=#%d, key=%s)", reason, cnt, self.key_name)

    def _watchdog_loop(self) -> None:
        """Guard against silent WH_KEYBOARD_LL hook drops after sleep/wake, lock/unlock, or crashes."""
        poll_sec = 5.0
        last_wall = time.time()
        last_mono = time.monotonic()
        was_desktop_accessible = _is_input_desktop_accessible()

        while not self._stop_event.wait(timeout=poll_sec):
            if not self._running:
                break
            now_wall = time.time()
            now_mono = time.monotonic()
            wall_dt = now_wall - last_wall
            mono_dt = now_mono - last_mono
            last_wall = now_wall
            last_mono = now_mono

            # 1. Recover stuck key-down state (e.g. KEYUP lost on secure desktop / sleep)
            with self._lock:
                stuck_down = self._key_is_down and (now_mono - self._key_down_since) > 3.0
                target_vks = set(self._target_vks)
                listener = self._listener
            if stuck_down and not _is_any_vk_physically_down(target_vks):
                with self._lock:
                    self._key_is_down = False
                    self._key_down_since = 0.0
                logger.debug("已清除热键残留按下状态")

            # 2. Listener thread died unexpectedly
            if listener is None or not listener.is_alive():
                self._rehook("listener_dead")
                continue

            # 3. System sleep/hibernation wake-up detected (large wall-clock jump vs monotonic or long gap)
            if abs(wall_dt - mono_dt) >= 15.0 or wall_dt >= poll_sec + 20.0:
                self._rehook(f"system_resume(wall_dt={wall_dt:.1f}s)")
                continue

            # 4. Windows screen lock -> unlock desktop transition detected
            cur_accessible = _is_input_desktop_accessible()
            if not was_desktop_accessible and cur_accessible:
                was_desktop_accessible = cur_accessible
                self._rehook("desktop_unlocked")
                continue
            was_desktop_accessible = cur_accessible

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._start_listener_unlocked()
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                name="hotkey-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()
        logger.info("全局热键监听已启动: %s (录音时按 Esc 可取消，含休眠/锁屏自愈看门狗)", self.key_name)

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._stop_event.set()
            listener = self._listener
            self._listener = None
            watchdog = self._watchdog_thread
            self._watchdog_thread = None

        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass
            logger.info("全局热键监听已停止")
        if watchdog is not None and watchdog.is_alive():
            try:
                watchdog.join(timeout=1.0)
            except Exception:
                pass
