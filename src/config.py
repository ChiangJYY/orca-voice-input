"""Configuration loading and validation for Orca Voice Input (Gemini Live Transcribe)."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

from .text_utils import DEFAULT_PHONETIC_ALIASES

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
VALID_ENGINE_MODES = ("gemini_live", "dashscope_live")
VALID_POLISH_LEVELS = ("off", "light", "standard", "custom")
VALID_FLOATING_MODES = (
    "follow_caret",
    "cursor_follow",
    "free_orb",
    "dynamic_island",
    "edge_dock",
    "stealth",
)
VALID_VISIBILITY_MODES = ("always", "recording_only", "focus_only")
VALID_ISLAND_POSITIONS = ("top", "bottom")
VALID_EDGE_DOCK_SIDES = ("left", "right")
VALID_CURSOR_FOLLOW_TARGETS = ("caret_first", "mouse_always")
CURSOR_FOLLOW_OFFSET_X_RANGE = (-120, 240)
CURSOR_FOLLOW_OFFSET_Y_RANGE = (-120, 120)


def normalize_engine_mode(mode: Any) -> str:
    m = str(mode or "gemini_live").strip().lower()
    if m in ("dashscope", "dashscope_live", "bailian", "qwen", "aliyun"):
        return "dashscope_live"
    return "gemini_live"


def normalize_polish_level(level: Any) -> str:
    lv = str(level or "light").strip().lower()
    if lv in ("faithful", "verbatim"):
        return "light"
    if lv in VALID_POLISH_LEVELS:
        return lv
    if lv in ("none", "false", "0", "disabled"):
        return "off"
    return "light"


def normalize_floating_mode(mode: Any) -> str:
    m = str(mode or "follow_caret").strip().lower()
    if m in VALID_FLOATING_MODES:
        return m
    aliases = {
        "follow": "follow_caret",
        "caret": "follow_caret",
        "orb": "free_orb",
        "free": "free_orb",
        "ball": "free_orb",
        "island": "dynamic_island",
        "capsule": "dynamic_island",
        "pill": "dynamic_island",
        "edge": "edge_dock",
        "dock": "edge_dock",
        "tab": "edge_dock",
        "hidden": "stealth",
        "minimal": "stealth",
        "tray_only": "stealth",
        "cursor": "cursor_follow",
        "cursor_follow": "cursor_follow",
        "caret_cursor": "cursor_follow",
        "carets_or_cursor": "cursor_follow",
        "caret_badge": "cursor_follow",
        "mouse": "cursor_follow",
    }
    return aliases.get(m, "follow_caret")


def normalize_visibility_mode(mode: Any) -> str:
    m = str(mode or "focus_only").strip().lower()
    if m in VALID_VISIBILITY_MODES:
        return m
    if m in ("show", "visible", "pin"):
        return "always"
    if m in ("recording", "rec", "active"):
        return "recording_only"
    return "focus_only"


def normalize_island_position(pos: Any) -> str:
    p = str(pos or "top").strip().lower()
    return "bottom" if p == "bottom" else "top"


def normalize_edge_dock_side(side: Any) -> str:
    s = str(side or "right").strip().lower()
    return "left" if s == "left" else "right"


def normalize_cursor_follow_target(target: Any) -> str:
    t = str(target or "caret_first").strip().lower()
    if t in ("mouse_always", "mouse", "pointer", "cursor_only", "always_mouse"):
        return "mouse_always"
    return "caret_first"


def clamp_cursor_follow_offset_x(val: Any) -> int:
    try:
        off = int(round(float(val)))
    except (TypeError, ValueError):
        off = 0
    return max(CURSOR_FOLLOW_OFFSET_X_RANGE[0], min(CURSOR_FOLLOW_OFFSET_X_RANGE[1], off))


def clamp_cursor_follow_offset_y(val: Any) -> int:
    try:
        off = int(round(float(val)))
    except (TypeError, ValueError):
        off = 0
    return max(CURSOR_FOLLOW_OFFSET_Y_RANGE[0], min(CURSOR_FOLLOW_OFFSET_Y_RANGE[1], off))


def normalize_hud_config(hud_cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize and clamp HUD + floating widget settings in place and return dict."""
    hud_cfg["floating_mode"] = normalize_floating_mode(hud_cfg.get("floating_mode", "follow_caret"))
    hud_cfg["visibility_mode"] = normalize_visibility_mode(hud_cfg.get("visibility_mode", "focus_only"))
    hud_cfg["island_position"] = normalize_island_position(hud_cfg.get("island_position", "top"))
    hud_cfg["edge_dock_side"] = normalize_edge_dock_side(hud_cfg.get("edge_dock_side", "right"))
    hud_cfg["cursor_follow_target"] = normalize_cursor_follow_target(
        hud_cfg.get("cursor_follow_target", "caret_first")
    )
    try:
        op = float(hud_cfg.get("floating_opacity", 0.92))
    except (TypeError, ValueError):
        op = 0.92
    hud_cfg["floating_opacity"] = round(max(0.35, min(1.0, op)), 2)

    try:
        sc = float(hud_cfg.get("floating_scale", 1.0))
    except (TypeError, ValueError):
        sc = 1.0
    hud_cfg["floating_scale"] = round(max(0.75, min(1.50, sc)), 2)

    for key in ("follow_offset_x", "follow_offset_y"):
        try:
            off = int(round(float(hud_cfg.get(key, 0))))
        except (TypeError, ValueError):
            off = 0
        hud_cfg[key] = max(-120, min(120, off))

    hud_cfg["cursor_follow_offset_x"] = clamp_cursor_follow_offset_x(
        hud_cfg.get("cursor_follow_offset_x", 0)
    )
    hud_cfg["cursor_follow_offset_y"] = clamp_cursor_follow_offset_y(
        hud_cfg.get("cursor_follow_offset_y", 0)
    )

    for key in ("free_pos_x", "free_pos_y"):
        val = hud_cfg.get(key, None)
        if val is None or val == "":
            hud_cfg[key] = None
        else:
            try:
                hud_cfg[key] = int(round(float(val)))
            except (TypeError, ValueError):
                hud_cfg[key] = None

    hud_cfg["free_edge_snap"] = bool(hud_cfg.get("free_edge_snap", True))
    try:
        yr = float(hud_cfg.get("edge_dock_y_ratio", 0.48))
    except (TypeError, ValueError):
        yr = 0.48
    hud_cfg["edge_dock_y_ratio"] = round(max(0.08, min(0.92, yr)), 3)
    hud_cfg["stealth_show_recording_bar"] = bool(hud_cfg.get("stealth_show_recording_bar", True))
    return hud_cfg

DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "gemini_live",
    "hotkey": {
        "key": "right_alt",
        "suppress": True,
        "debounce_ms": 250,
    },
    "audio": {
        "sample_rate": 16000,
        "stream_chunk_ms": 100,
        "device": None,
        "min_duration_sec": 0.25,
        "max_duration_sec": 300.0,
        "min_rms": 0.0005,
    },
    "hud": {
        "enabled": True,
        "follow_caret": True,
        "floating_mic_enabled": True,
        "floating_mode": "follow_caret",
        "visibility_mode": "focus_only",
        "floating_opacity": 0.92,
        "floating_scale": 1.0,
        "follow_offset_x": 0,
        "follow_offset_y": 0,
        "free_pos_x": None,
        "free_pos_y": None,
        "free_edge_snap": True,
        "island_position": "top",
        "edge_dock_side": "right",
        "edge_dock_y_ratio": 0.48,
        "stealth_show_recording_bar": True,
        "cursor_follow_target": "caret_first",
        "cursor_follow_offset_x": 0,
        "cursor_follow_offset_y": 0,
        "caret_gap_px": 12,
        "uia_timeout_sec": 0.085,
        "bottom_offset_px": 56,
        "num_bars": 20,
        "fps": 30,
        "alpha": 0.95,
        "done_flash_ms": 600,
        "error_flash_ms": 2200,
        "subtitle_show_all": True,
        "subtitle_font_size": 13,
        "subtitle_max_height": 340,
    },
    "polish": {
        "enabled": True,
        "level": "light",
        "voice_summary_enabled": True,
        "gemini_model": "gemini-3.5-flash-lite",
        "dashscope_model": "qwen-flash",
        "dashscope_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "timeout_sec": 2.2,
        "min_chars_for_polish": 8,
        "temperature": 0.0,
        "custom_prompt": "",
    },
    "gemini": {
        "enabled": True,
        "api_key": "",
        "env_file_path": "",
        "api_version": "v1beta",
        "live_model": "gemini-3.5-transcribe-live",
        "rest_model": "gemini-3.5-transcribe",
        "transcription_mode": "VERBATIM",
        "vad_mode": "hybrid",
        "vad_silence_duration_ms": 1200,
        "language_codes": ["cmn-Hans-CN", "en-US"],
        "proxy": "auto",
        "standby_enabled": True,
        "standby_max_age_sec": 240.0,
        "standby_connect_timeout_sec": 4.5,
        "connect_timeout_sec": 2.6,
        "finalize_timeout_sec": 2.5,
        "stall_no_response_sec": 2.0,
        "segment_relay_sec": 45.0,
        "voiced_freeze_sec": 4.5,
        "speech_rms_threshold": 0.0012,
        "turn_speech_rms_threshold": 0.0015,
        "turn_min_voiced_chunks": 2,
        "client_vad_enabled": True,
        "client_vad_pre_roll_ms": 300,
        "client_vad_hangover_ms": 800,
        "client_vad_zero_tail_ms": 1500,
        "client_vad_onset_chunks": 2,
        "client_vad_min_band_rms": 0.0012,
        "client_vad_max_onset_rms": 0.0025,
        "client_vad_snr_multiplier": 1.65,
        "agc_enabled": True,
        "agc_target_rms": 0.065,
        "agc_max_gain": 32.0,
        "rest_backup_enabled": True,
        "rest_timeout_sec": 2.0,
        "phonetic_aliases": dict(DEFAULT_PHONETIC_ALIASES),
        "contextual_aliases_enabled": True,
    },
    "dashscope": {
        "enabled": True,
        "api_key": "",
        "workspace": "",
        "region": "cn-beijing",
        "model": "qwen3-asr-flash-realtime",
        "ws_url": "",
        "language": "",
        "language_hints": ["zh", "en"],
        "vad_mode": "server_vad",
        "vad_threshold": 0.2,
        "vad_silence_duration_ms": 800,
        "disfluency_removal_enabled": True,
        "semantic_punctuation_enabled": True,
        "punctuation_prediction_enabled": True,
        "connect_timeout_sec": 3.0,
        "finalize_timeout_sec": 2.2,
        "speech_rms_threshold": 0.0012,
        "dashscope_polish_enabled": True,
        "realtime_polish_enabled": True,
        "realtime_polish_window_chars": 500,
        "realtime_polish_timeout_sec": 1.8,
        "polish_model": "qwen-flash",
        "polish_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "polish_timeout_sec": 2.2,
        "polish_temperature": 0.0,
        "client_vad_enabled": True,
        "client_vad_pre_roll_ms": 300,
        "client_vad_hangover_ms": 800,
        "client_vad_zero_tail_ms": 1500,
        "client_vad_onset_chunks": 2,
        "client_vad_min_band_rms": 0.0012,
        "client_vad_max_onset_rms": 0.0025,
        "client_vad_snr_multiplier": 1.65,
        "agc_enabled": True,
        "agc_target_rms": 0.065,
        "agc_max_gain": 32.0,
        "phonetic_aliases": dict(DEFAULT_PHONETIC_ALIASES),
        "contextual_aliases_enabled": True,
    },
    "paste": {
        "restore_clipboard": True,
        "restore_delay_ms": 300,
        "pre_paste_delay_ms": 35,
        "auto_restore_target": True,
        "focus_settle_delay_ms": 80,
    },
    "sound": {
        "enabled": True,
        "start_freq": 880,
        "start_ms": 65,
        "stop_freq": 660,
        "stop_ms": 65,
        "error_freq": 330,
        "error_ms": 110,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def resolve_path(path_str: str, base_dir: Path = PROJECT_ROOT) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        logger.warning("配置文件不存在，将自动生成默认配置: %s", path)
        path.write_text(
            json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return copy.deepcopy(DEFAULT_CONFIG)

    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件顶层必须为 JSON 对象: {path}")
    merged = _deep_merge(DEFAULT_CONFIG, raw)
    merged["mode"] = normalize_engine_mode(merged.get("mode", "gemini_live"))
    if isinstance(merged.get("polish"), dict):
        merged["polish"]["level"] = normalize_polish_level(
            merged["polish"].get("level", "light")
        )
    if isinstance(merged.get("hud"), dict):
        normalize_hud_config(merged["hud"])
    return merged


def save_config(
    cfg: dict[str, Any],
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Atomically write complete config dict to config.json and return normalized merged copy."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    merged = _deep_merge(DEFAULT_CONFIG, cfg)
    merged["mode"] = normalize_engine_mode(merged.get("mode", "gemini_live"))
    if isinstance(merged.get("polish"), dict):
        merged["polish"]["level"] = normalize_polish_level(
            merged["polish"].get("level", "light")
        )
    if isinstance(merged.get("hud"), dict):
        normalize_hud_config(merged["hud"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)
    return merged


def save_mode_to_config(
    mode: str,
    config_path: Path | str | None = None,
) -> str:
    """Persist switched engine mode (`gemini_live` / `dashscope_live`) to config.json."""
    normalized = normalize_engine_mode(mode)
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raw = copy.deepcopy(DEFAULT_CONFIG)
    else:
        raw = copy.deepcopy(DEFAULT_CONFIG)
    raw["mode"] = normalized
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)
    return normalized


def save_floating_mic_to_config(
    enabled: bool,
    config_path: Path | str | None = None,
) -> bool:
    """Persist `hud.floating_mic_enabled` toggle to config.json cleanly."""
    val = bool(enabled)
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raw = copy.deepcopy(DEFAULT_CONFIG)
    else:
        raw = copy.deepcopy(DEFAULT_CONFIG)
    hud_sec = raw.get("hud")
    if not isinstance(hud_sec, dict):
        hud_sec = copy.deepcopy(DEFAULT_CONFIG["hud"])
        raw["hud"] = hud_sec
    hud_sec["floating_mic_enabled"] = val
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)
    return val


def save_hud_partial_to_config(
    hud_updates: dict[str, Any],
    config_path: Path | str | None = None,
    *,
    paste_updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically persist partial `hud` (and optional `paste`) edits to config.json."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raw = copy.deepcopy(DEFAULT_CONFIG)
    else:
        raw = copy.deepcopy(DEFAULT_CONFIG)

    hud_sec = raw.get("hud")
    if not isinstance(hud_sec, dict):
        hud_sec = copy.deepcopy(DEFAULT_CONFIG["hud"])
        raw["hud"] = hud_sec
    for k, v in (hud_updates or {}).items():
        hud_sec[k] = v
    normalize_hud_config(hud_sec)

    if paste_updates:
        paste_sec = raw.get("paste")
        if not isinstance(paste_sec, dict):
            paste_sec = copy.deepcopy(DEFAULT_CONFIG["paste"])
            raw["paste"] = paste_sec
        for k, v in paste_updates.items():
            paste_sec[k] = v

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)
    return hud_sec
