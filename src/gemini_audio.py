"""Direct Gemini multimodal audio dictation + spoken-text polishing engine.

Sends recorded 16kHz mono WAV bytes directly (in memory, no temp files) to the
Gemini Interactions API via the official ``google-genai`` SDK for one-step
transcription, filler removal, self-correction cleanup, punctuation, and
hotword correction. Leaves proxy settings enabled by default so local proxies
such as local HTTP proxies work out of the box.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from .config import PROJECT_ROOT, resolve_path
from .text_utils import postprocess_text

logger = logging.getLogger(__name__)

_KEY_ENV_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
_PLACEHOLDER_PREFIXES = ("your_", "placeholder", "replace_me", "<")
_MODELS_WITHOUT_MINIMAL_THINKING = (
    "gemini-4-",
    "gemini-3.8-",
)


def _is_usable_key(value: str) -> bool:
    v = value.strip()
    if not v or len(v) < 12:
        return False
    low = v.lower()
    return not any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def _read_key_from_env_file(env_path: Path) -> tuple[str, str]:
    """Read GEMINI_API_KEY / GOOGLE_API_KEY from a .env file without extra deps."""
    if not env_path.is_file():
        return "", ""
    try:
        lines = env_path.read_text(encoding="utf-8-sig").splitlines()
    except Exception as exc:
        logger.warning("读取 .env 配置文件失败 (%s): %s", env_path, exc)
        return "", ""

    parsed: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1].strip()
        if key:
            parsed[key] = val

    for env_name in _KEY_ENV_NAMES:
        candidate = parsed.get(env_name, "")
        if _is_usable_key(candidate):
            return candidate, f"env_file:{env_path.name}({env_name})"
    return "", ""


def resolve_gemini_api_key(gemini_cfg: dict[str, Any]) -> tuple[str, str]:
    """Resolve Gemini API key without logging secret values.

    Resolution order:
    1. ``gemini.api_key`` in config.json
    2. ``gemini.env_file_path`` (optional path to an external .env file)
    3. Environment variables ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``
    4. Local ``voice_input/.env`` if present
    """
    inline_key = str(gemini_cfg.get("api_key", "")).strip()
    if _is_usable_key(inline_key):
        return inline_key, "config.json"

    env_file_cfg = str(gemini_cfg.get("env_file_path", "")).strip()
    if env_file_cfg:
        env_path = resolve_path(env_file_cfg)
        key, source = _read_key_from_env_file(env_path)
        if key:
            return key, source

    for env_name in _KEY_ENV_NAMES:
        env_val = os.environ.get(env_name, "").strip()
        if _is_usable_key(env_val):
            return env_val, f"env:{env_name}"

    local_env = PROJECT_ROOT / ".env"
    key, source = _read_key_from_env_file(local_env)
    if key:
        return key, source

    return "", "none"


def encode_float32_to_wav_bytes(
    audio: np.ndarray,
    sample_rate: int = 16000,
) -> bytes:
    """Encode 1D float32 audio [-1.0, 1.0] into 16kHz mono 16-bit PCM WAV bytes in memory."""
    if audio.size == 0:
        return b""
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    pcm16 = (np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _normalize_thinking_level(model: str, raw_level: str) -> str:
    level = raw_level.strip().lower()
    if not level or level in ("off", "none", "disabled"):
        level = "minimal"
    if level == "minimal" and any(
        model.startswith(prefix) for prefix in _MODELS_WITHOUT_MINIMAL_THINKING
    ):
        return "low"
    return level


def _clean_output_text(text: str) -> str:
    return postprocess_text(text)


class GeminiAudioEngine:
    """One-step Gemini audio transcription and spoken-Chinese polishing client."""

    def __init__(
        self,
        gemini_cfg: dict[str, Any],
        fallback_hotwords: list[str] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._client: genai.Client | None = None
        self._cfg: dict[str, Any] = {}
        self._fallback_hotwords: list[str] = list(fallback_hotwords or [])
        self._api_key_source: str = "none"
        self.update_config(gemini_cfg, fallback_hotwords=fallback_hotwords)

    def _build_client(self, api_key: str, cfg: dict[str, Any]) -> genai.Client:
        timeout_sec = max(0.5, float(cfg.get("timeout_sec", 12.0)))
        # Give the shared HTTP client headroom for scaled per-request timeouts on long dictations
        client_timeout_sec = max(timeout_sec, 30.0) if timeout_sec >= 3.0 else timeout_sec
        http_kwargs: dict[str, Any] = {
            "timeout": int(round(client_timeout_sec * 1000.0)),
            # Voice input requires fast fail-over to local SenseVoice instead of
            # stalling tens of seconds on SDK exponential backoff retries.
            "retry_options": types.HttpRetryOptions(attempts=1),
        }
        base_url = str(cfg.get("base_url", "")).strip()
        if base_url:
            http_kwargs["base_url"] = base_url
        api_version = str(cfg.get("api_version", "")).strip()
        if api_version:
            http_kwargs["api_version"] = api_version
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(**http_kwargs),
        )

    def update_config(
        self,
        gemini_cfg: dict[str, Any],
        fallback_hotwords: list[str] | None = None,
    ) -> None:
        api_key, source = resolve_gemini_api_key(gemini_cfg)
        new_client = self._build_client(api_key, gemini_cfg) if api_key else None
        with self._lock:
            old_client = self._client
            self._cfg = dict(gemini_cfg)
            if fallback_hotwords is not None:
                self._fallback_hotwords = list(fallback_hotwords)
            self._api_key_source = source
            self._client = new_client

        if old_client is not None:
            self._close_client(old_client)

    @staticmethod
    def _close_client(client: genai.Client) -> None:
        try:
            client.close()
        except Exception:
            pass

    @property
    def api_key_source(self) -> str:
        with self._lock:
            return self._api_key_source

    @property
    def model_name(self) -> str:
        with self._lock:
            return str(self._cfg.get("model", "gemini-3.1-flash-lite")).strip()

    def is_active(self) -> bool:
        with self._lock:
            return bool(self._cfg.get("enabled", True) and self._client is not None)

    def _build_system_prompt(self, cfg: dict[str, Any], fallback_hw: list[str]) -> str:
        base_prompt = str(cfg.get("system_prompt", "")).strip()
        hotwords = cfg.get("hotwords") or fallback_hw
        if hotwords:
            items = [str(w).strip() for w in hotwords if str(w).strip()]
            if items:
                hw_str = "；".join(items)
                return f"{base_prompt}\n\n专属热词与易误听对照表（遇到读音相近词务必优先纠正为标准写法）：\n{hw_str}"
        return base_prompt

    def transcribe_and_polish(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> tuple[str, bool, float, str | None]:
        """Send audio directly to Gemini.

        Returns ``(text, ok, elapsed_ms, error_reason)``.
        When ``ok`` is False, callers should fall back to local SenseVoice ASR.
        """
        if audio.size == 0:
            return "", True, 0.0, None

        with self._lock:
            cfg = dict(self._cfg)
            client = self._client
            fallback_hw = list(self._fallback_hotwords)

        if not cfg.get("enabled", True) or client is None:
            return "", False, 0.0, "no_api_key"

        wav_bytes = encode_float32_to_wav_bytes(audio, sample_rate=sample_rate)
        if not wav_bytes:
            return "", True, 0.0, None

        b64_wav = base64.b64encode(wav_bytes).decode("ascii")
        model = str(cfg.get("model", "gemini-3.1-flash-lite")).strip()
        base_timeout = max(0.5, float(cfg.get("timeout_sec", 12.0)))
        audio_dur_sec = audio.size / float(max(8000, int(sample_rate)))
        # Scale timeout gently for long monologues (e.g. 30-60s) while keeping short clips snappy
        if base_timeout >= 3.0 and audio_dur_sec > 10.0:
            timeout_sec = min(28.0, base_timeout + (audio_dur_sec - 10.0) * 0.35)
        else:
            timeout_sec = base_timeout
        temperature = float(cfg.get("temperature", 0.1))
        thinking_level = _normalize_thinking_level(
            model, str(cfg.get("thinking_level", "minimal"))
        )
        system_prompt = self._build_system_prompt(cfg, fallback_hw)
        user_prompt = str(
            cfg.get(
                "user_prompt",
                "听写并按规则润色此音频，只输出最终纯文本。",
            )
        ).strip()

        generation_config: dict[str, Any] = {
            "temperature": temperature,
        }
        if thinking_level:
            generation_config["thinking_level"] = thinking_level

        t0 = time.perf_counter()
        try:
            interaction = client.interactions.create(
                model=model,
                system_instruction=system_prompt,
                input=[
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "audio",
                        "data": b64_wav,
                        "mime_type": "audio/wav",
                    },
                ],
                generation_config=generation_config,
                store=False,
                automatic_continuation=False,
                timeout=timeout_sec,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            raw_out = getattr(interaction, "output_text", None) or ""
            text = _clean_output_text(raw_out)
            logger.info(
                "Gemini 音频直出完成 (model=%s, thinking=%s, %.0f ms) -> %s",
                model,
                thinking_level,
                elapsed_ms,
                text,
            )
            return text, True, elapsed_ms, None
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            reason = f"{type(exc).__name__}"
            detail = str(exc).replace("\n", " ").strip()
            if len(detail) > 220:
                detail = detail[:220] + "..."
            logger.warning(
                "Gemini 音频直出异常 (model=%s, %.0f ms, %s: %s)，自动降级到本地 SenseVoice",
                model,
                elapsed_ms,
                reason,
                detail,
            )
            return "", False, elapsed_ms, f"{reason}: {detail}"

    def close(self) -> None:
        with self._lock:
            client = self._client
            self._client = None
        if client is not None:
            self._close_client(client)
