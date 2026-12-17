"""Entrypoint for Orca Voice Input (Gemini Live Transcribe)."""

from __future__ import annotations

import argparse
import faulthandler
import logging
import os
import sys
import threading
from pathlib import Path

from src.caret_locator import enable_dpi_awareness

# Enable Per-Monitor V2 DPI Awareness before creating any Tk/Win32 windows
enable_dpi_awareness()

from src.app import SingleInstanceLock, VoiceInputApp
from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT


def setup_logging(debug: bool) -> None:
    log_file = PROJECT_ROOT / "voice_input.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    handlers: list[logging.Handler] = [file_handler]
    if debug or (sys.stdout is not None and hasattr(sys.stdout, "write")):
        handlers.append(logging.StreamHandler(sys.stdout))

    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpcore2").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)
    logging.getLogger("google_genai").setLevel(logging.WARNING)

    try:
        if file_handler.stream is not None:
            faulthandler.enable(file=file_handler.stream, all_threads=True)
    except Exception:
        pass


def install_crash_hooks(logger: logging.Logger) -> None:
    """Ensure uncaught main/background thread exceptions are always written to voice_input.log."""

    def _sys_hook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            return
        logger.critical("未捕获的主线程异常", exc_info=(exc_type, exc_value, exc_tb))

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        tname = getattr(args.thread, "name", "unknown")
        logger.critical(
            "后台线程 [%s] 未捕获异常",
            tname,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook


def main() -> int:
    parser = argparse.ArgumentParser(description="Orca 极简低延迟 Windows 后台语音输入工具")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="配置文件路径 (默认: config.json)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="输出详细调试日志",
    )
    args = parser.parse_args()

    setup_logging(debug=args.debug)
    logger = logging.getLogger("main")
    install_crash_hooks(logger)
    logger.info("启动 voice_input 进程 (pid=%d, ppid=%d)", os.getpid(), os.getppid())

    instance_lock = SingleInstanceLock()
    if not instance_lock.acquire():
        logger.warning("语音输入工具已经在运行中（请查看右下角系统托盘），本次启动自动退出。")
        return 0

    try:
        app = VoiceInputApp(config_path=args.config)
        app.run()
        return 0
    except KeyboardInterrupt:
        logger.info("收到 Ctrl+C，退出。")
        return 0
    except Exception:
        logger.exception("启动语音输入工具失败")
        return 1
    finally:
        instance_lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
