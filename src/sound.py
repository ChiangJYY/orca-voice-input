"""Non-blocking Windows beep feedback."""

from __future__ import annotations

import logging
import threading
import winsound
from typing import Any

logger = logging.getLogger(__name__)


class SoundFeedback:
    def __init__(self, sound_cfg: dict[str, Any]) -> None:
        self._cfg = dict(sound_cfg)

    def update_config(self, sound_cfg: dict[str, Any]) -> None:
        self._cfg = dict(sound_cfg)

    def _beep_async(self, freq: int, duration_ms: int) -> None:
        if not self._cfg.get("enabled", True):
            return

        def _worker() -> None:
            try:
                f = max(37, min(32767, int(freq)))
                d = max(10, min(2000, int(duration_ms)))
                winsound.Beep(f, d)
            except Exception as exc:  # pragma: no cover
                logger.debug("Beep skipped: %s", exc)

        threading.Thread(target=_worker, daemon=True).start()

    def play_start(self) -> None:
        self._beep_async(
            self._cfg.get("start_freq", 880),
            self._cfg.get("start_ms", 65),
        )

    def play_stop(self) -> None:
        self._beep_async(
            self._cfg.get("stop_freq", 660),
            self._cfg.get("stop_ms", 65),
        )

    def play_error(self) -> None:
        self._beep_async(
            self._cfg.get("error_freq", 330),
            self._cfg.get("error_ms", 110),
        )
