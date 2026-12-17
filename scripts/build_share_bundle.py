#!/usr/bin/env python3
"""Build a clean, sanitized shareable source directory and .zip bundle for Orca Voice Input.

Operates on an exported copy — NEVER modifies the working repository's source or runtime files.

Outputs inside `--output-dir`:
  1. `<bundle-name>/`      Clean source directory ready for distribution
  2. `<bundle-name>.zip`   Ready-to-share archive for AI-assisted or manual installation

Use `--verify` to unpack the freshly built `.zip` into a temporary directory and run:
  - Exhaustive archive path & full-file regex security scan (hard 0-hit assertion)
  - `py_compile` syntax validation across every `.py` file
  - Isolated subprocess import & functional smoke test of all core modules
"""

from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

DEFAULT_BUNDLE_NAME = "orca-voice-input"

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "ENV",
        "__pycache__",
        "dist",
        "build",
        "logs",
        "screenshots",
        "recordings",
        "tmp",
        "temp",
        "models",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".vscode",
        ".idea",
    }
)

EXCLUDED_EXACT_RELPATHS: frozenset[str] = frozenset(
    {
        "config.json",
        "config.json.tmp",
        "voice_input.log",
        "self_test.py",
        "stress_test.py",
        "stress_test_report.json",
        "src/asr.py",
        "scripts/build_share_bundle.py",
    }
)

EXCLUDED_FILE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".log",
        ".pyc",
        ".pyo",
        ".pyd",
        ".tmp",
        ".swp",
        ".swo",
        ".key",
        ".pem",
        ".p12",
        ".wav",
        ".pcm",
        ".mp3",
        ".m4a",
        ".ogg",
        ".flac",
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".webp",
        ".onnx",
        ".bin",
        ".pt",
    }
)

EXCLUDED_BASENAMES: frozenset[str] = frozenset(
    {
        ".DS_Store",
        "Thumbs.db",
        "desktop.ini",
        ".env",
    }
)


def _rel_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def should_exclude(rel_posix: str, is_dir: bool) -> bool:
    """Return True if a repository relative path must be excluded from the share bundle."""
    parts = rel_posix.split("/")
    if any(part in EXCLUDED_DIR_NAMES for part in parts):
        return True
    if is_dir:
        return False

    name = parts[-1]
    if rel_posix in EXCLUDED_EXACT_RELPATHS:
        return True
    if name in EXCLUDED_BASENAMES:
        return True
    if name.startswith(".env.") and name != ".env.example":
        return True
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if Path(name).suffix.lower() in EXCLUDED_FILE_SUFFIXES:
        return True
    return False


def build_share_bundle(
    source_dir: Path,
    output_dir: Path,
    bundle_name: str = DEFAULT_BUNDLE_NAME,
) -> tuple[Path, Path]:
    """Export sanitized source directory and zip archive into `output_dir`."""
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()

    if not (source_dir / "main.py").is_file() or not (source_dir / "src").is_dir():
        raise FileNotFoundError(f"无效的项目根目录: {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    export_dir = output_dir / bundle_name
    zip_path = output_dir / f"{bundle_name}.zip"

    if export_dir.exists():
        shutil.rmtree(export_dir)
    if zip_path.exists():
        zip_path.unlink()

    export_dir.mkdir(parents=True, exist_ok=True)

    copied_count = 0
    for root, dirnames, filenames in os.walk(source_dir):
        root_path = Path(root)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            rel = _rel_posix(root_path / d, source_dir)
            if not should_exclude(rel, is_dir=True):
                kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            src_file = root_path / fname
            rel = _rel_posix(src_file, source_dir)
            if should_exclude(rel, is_dir=False):
                continue
            dst_file = export_dir / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            copied_count += 1

    # Remove empty directories
    for root, _, _ in os.walk(export_dir, topdown=False):
        p = Path(root)
        if p != export_dir and not any(p.iterdir()):
            p.rmdir()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file_path in sorted(export_dir.rglob("*")):
            if file_path.is_file():
                arcname = f"{bundle_name}/{_rel_posix(file_path, export_dir)}"
                zf.write(file_path, arcname=arcname)

    print(
        f"[BUILD] 已生成脱敏目录 ({copied_count} 个文件): {export_dir}\n"
        f"[BUILD] 已生成分享压缩包: {zip_path} ({zip_path.stat().st_size:,} bytes)"
    )
    return export_dir, zip_path


# ---------------------------------------------------------------------------
# Post-build Security Scan, Syntax Check & Isolated Functional Smoke Test
# ---------------------------------------------------------------------------

FORBIDDEN_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Generic secret key patterns (constructed dynamically so the scanner itself never trips naive grep)
    ("api_key_sk", re.compile(r"(?<![A-Za-z0-9_])" + "s" + "k-[A-Za-z0-9_-]{8,}")),
    ("api_key_google", re.compile("AI" + "za[0-9A-Za-z_-]{10,}")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{10,}")),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("cn_mobile_number", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    ("windows_user_path", re.compile(r"[A-Za-z]:[\\/]{1,2}Users[\\/]{1,2}[^\s'\"`<>|]+", re.IGNORECASE)),
)

REQUIRED_BUNDLE_FILES: tuple[str, ...] = (
    ".gitignore",
    "AI_INSTALL_GUIDE.md",
    "README.md",
    "requirements.txt",
    "config.example.json",
    "main.py",
    "launch_detached.ps1",
    "启动语音输入.bat",
    "调试启动.bat",
    "src/__init__.py",
    "src/app.py",
    "src/audio.py",
    "src/caret_locator.py",
    "src/config.py",
    "src/control_panel.py",
    "src/dashscope_live.py",
    "src/floating_mic.py",
    "src/focus_manager.py",
    "src/gemini_audio.py",
    "src/gemini_live.py",
    "src/hotkey.py",
    "src/hud.py",
    "src/paster.py",
    "src/polisher.py",
    "src/preview.py",
    "src/sound.py",
    "src/text_utils.py",
    "src/tray.py",
    "src/voice_summary.py",
)

CORE_SMOKE_IMPORT_MODULES: tuple[str, ...] = (
    "src.config",
    "src.text_utils",
    "src.polisher",
    "src.voice_summary",
    "src.dashscope_live",
    "src.gemini_live",
    "src.hud",
    "src.floating_mic",
    "src.focus_manager",
    "src.caret_locator",
    "src.control_panel",
)


def _locate_unpacked_root(extract_dir: Path, bundle_name: str) -> Path:
    candidate = extract_dir / bundle_name
    if (candidate / "main.py").is_file():
        return candidate
    if (extract_dir / "main.py").is_file():
        return extract_dir
    raise AssertionError(f"解压目录中未找到项目入口 main.py: {extract_dir}")


def _verify_archive_entries(zip_path: Path, unpacked_root: Path) -> int:
    violations: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if not names:
            raise AssertionError("生成的 .zip 压缩包为空！")
        for arc in names:
            parts = [p for p in arc.replace("\\", "/").split("/") if p]
            if any(p in {".git", ".venv", "__pycache__", "dist", "build"} for p in parts):
                violations.append(f"禁止目录进入压缩包: {arc}")
            base = parts[-1] if parts else ""
            if base == "voice_input.log" or base.endswith(".log"):
                violations.append(f"禁止日志文件进入压缩包: {arc}")
            if base in {"config.json", "config.json.tmp"}:
                violations.append(f"禁止本地 config.json 进入压缩包（仅允许 config.example.json）: {arc}")
            if base == ".env" or (base.startswith(".env.") and base != ".env.example"):
                violations.append(f"禁止 .env 文件进入压缩包: {arc}")
            if (base.startswith("test_") and base.endswith(".py")) or base in {
                "self_test.py",
                "stress_test.py",
                "stress_test_report.json",
                "asr.py",
                "build_share_bundle.py",
            }:
                violations.append(f"禁止测试/遗留/打包脚本进入压缩包: {arc}")

    for req in REQUIRED_BUNDLE_FILES:
        if not (unpacked_root / req).is_file():
            violations.append(f"缺少必要交付文件: {req}")

    if violations:
        raise AssertionError("压缩包结构安全校验失败:\n  - " + "\n  - ".join(violations))

    file_count = sum(1 for p in unpacked_root.rglob("*") if p.is_file())
    print(f"[VERIFY 1/4] 压缩包结构与排除规则校验通过（共 {file_count} 个文件，零违规文件）")
    return file_count


def _verify_file_contents(unpacked_root: Path) -> None:
    hits: list[str] = []
    scanned_files = 0

    for file_path in sorted(unpacked_root.rglob("*")):
        if not file_path.is_file():
            continue
        scanned_files += 1
        rel = _rel_posix(file_path, unpacked_root)
        text = file_path.read_bytes().decode("utf-8", errors="replace")

        for lineno, line in enumerate(text.splitlines(), 1):
            for label, regex in FORBIDDEN_CONTENT_PATTERNS:
                m = regex.search(line)
                if m:
                    snippet = line.strip()[:120]
                    hits.append(f"{rel}:{lineno} 命中风险项 [{label}]: {snippet}")

    if hits:
        raise AssertionError(
            f"全量内容安全扫描发现 {len(hits)} 处风险命中:\n  - " + "\n  - ".join(hits[:50])
        )
    print(
        f"[VERIFY 2/4] 全量正则安全扫描通过（扫描 {scanned_files} 个文件，"
        f"{len(FORBIDDEN_CONTENT_PATTERNS)} 项规则全部 0 命中）"
    )


def _verify_py_compile(unpacked_root: Path) -> None:
    py_files = sorted(unpacked_root.rglob("*.py"))
    if not py_files:
        raise AssertionError("未在解压副本中找到任何 .py 文件！")
    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)
    print(f"[VERIFY 3/4] py_compile 语法全检通过（共 {len(py_files)} 个 .py 文件）")


def _verify_isolated_import_and_smoke(unpacked_root: Path) -> None:
    smoke_script = f"""
import importlib, pathlib, sys

expected_root = pathlib.Path({str(unpacked_root)!r}).resolve()
sys.path = [str(expected_root)] + [p for p in sys.path if p and pathlib.Path(p).resolve() != expected_root]

modules = {list(CORE_SMOKE_IMPORT_MODULES)!r}
for mod_name in modules:
    mod = importlib.import_module(mod_name)
    mod_file = pathlib.Path(getattr(mod, "__file__", "")).resolve()
    assert expected_root in mod_file.parents, f"模块未从解压临时目录隔离导入: {{mod_name}} -> {{mod_file}}"

from src.config import load_config
cfg = load_config(expected_root / "config.example.json")
assert cfg["mode"] == "dashscope_live", f"unexpected mode: {{cfg['mode']}}"
assert cfg["gemini"]["env_file_path"] == "", "gemini.env_file_path must be empty"
assert cfg["dashscope"]["workspace"] == "", "dashscope.workspace must be empty"
assert "Python" in cfg["phonetic_aliases"].values()

from src.text_utils import (
    DEFAULT_PHONETIC_ALIASES,
    apply_phonetic_aliases,
    clean_live_subtitle,
    postprocess_text,
    strip_vocab_hallucinations,
)
assert DEFAULT_PHONETIC_ALIASES.get("派森") == "Python"
assert postprocess_text("嗯，我今天用 杰米尼 和 派森 写完了一个测试脚本。。") == "我今天用Gemini和Python写完了一个测试脚本。"
assert clean_live_subtitle("杰米尼 和 派森 很好用") == "Gemini和Python很好用"
assert apply_phonetic_aliases("用派森调用openai接口", contextual_aliases=True) == "用Python调用OpenAI接口"
assert strip_vocab_hallucinations("Python、Gemini、GitHub、Qwen。") == ""

from src.voice_summary import detect_trailing_summary_intent, has_trailing_summary_cue
long_speech = (
    "今天下午三点开项目评审会，主要确认新版语音输入工具的发布计划、测试用例覆盖情况和安装包打包脚本，"
    "请在明天下班前把结果同步给全组。把这段话总结一下。"
)
assert has_trailing_summary_cue(long_speech) is True
det_pos = detect_trailing_summary_intent(long_speech)
assert det_pos.has_cue is True
assert det_pos.mode == "direct_summary", f"unexpected mode: {{det_pos}}"
assert "把这段话总结一下" not in det_pos.body_text
assert "把这段话总结一下" in det_pos.trailing_command

external_task = "请帮我把昨天发你邮箱的那份周报总结一下发给我。"
det_neg = detect_trailing_summary_intent(external_task)
assert det_neg.has_cue is False
assert det_neg.mode == "none"

print("ISOLATED_SMOKE_OK", len(modules))
"""

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    proc = subprocess.run(
        [sys.executable, "-c", smoke_script],
        cwd=str(unpacked_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    if proc.returncode != 0 or "ISOLATED_SMOKE_OK" not in proc.stdout:
        raise AssertionError(
            "隔离导入与功能冒烟测试失败!\n"
            f"returncode={proc.returncode}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
    print(
        f"[VERIFY 4/4] 子进程隔离导入与核心功能冒烟测试通过"
        f"（{len(CORE_SMOKE_IMPORT_MODULES)} 个核心模块 + config.example.json + text_utils + voice_summary）"
    )


def verify_share_zip(zip_path: Path, bundle_name: str = DEFAULT_BUNDLE_NAME) -> None:
    """Unpack `zip_path` to a temp directory and run full security + syntax + smoke verification."""
    with tempfile.TemporaryDirectory(prefix="orca_share_verify_") as tmp:
        extract_dir = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        unpacked_root = _locate_unpacked_root(extract_dir, bundle_name)
        _verify_archive_entries(zip_path, unpacked_root)
        _verify_file_contents(unpacked_root)
        _verify_py_compile(unpacked_root)
        _verify_isolated_import_and_smoke(unpacked_root)
    print("[VERIFY] 全部安全与可用性自检 100% 通过！")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="导出 Orca Voice Input 脱敏源码目录与 .zip 分享包，并可选执行全量安全与冒烟自检。"
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=repo_root,
        help="源项目根目录（默认：当前仓库根目录）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "dist",
        help="输出目录（默认：<repo>/dist）",
    )
    parser.add_argument(
        "--bundle-name",
        type=str,
        default=DEFAULT_BUNDLE_NAME,
        help=f"导出目录与 zip 名称前缀（默认：{DEFAULT_BUNDLE_NAME}）",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="构建完成后自动解压 .zip 到临时目录并执行全量安全扫描、语法校验与隔离冒烟测试",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _, zip_path = build_share_bundle(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        bundle_name=args.bundle_name,
    )
    if args.verify:
        verify_share_zip(zip_path, bundle_name=args.bundle_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
