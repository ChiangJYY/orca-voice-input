"""Local CPU SenseVoice ASR via sherpa-onnx (zero GPU/VRAM usage)."""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx

from .config import resolve_path

logger = logging.getLogger(__name__)

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|]+\|>")


class SenseVoiceASR:
    def __init__(self, asr_cfg: dict[str, Any]) -> None:
        self._decode_lock = threading.Lock()
        self._model_path = resolve_path(asr_cfg["model_path"])
        self._tokens_path = resolve_path(asr_cfg["tokens_path"])
        self._num_threads = int(asr_cfg.get("num_threads", 6))
        self._language = str(asr_cfg.get("language", "auto"))
        self._use_itn = bool(asr_cfg.get("use_itn", True))
        self._provider = str(asr_cfg.get("provider", "cpu"))

        if not self._model_path.is_file():
            raise FileNotFoundError(f"SenseVoice 模型文件不存在: {self._model_path}")
        if not self._tokens_path.is_file():
            raise FileNotFoundError(f"SenseVoice 词表文件不存在: {self._tokens_path}")

        t0 = time.perf_counter()
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(self._model_path),
            tokens=str(self._tokens_path),
            num_threads=self._num_threads,
            use_itn=self._use_itn,
            language=self._language,
            provider=self._provider,
            debug=False,
        )
        load_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "SenseVoice 模型加载完成: %.1f ms (provider=%s, threads=%d, model=%s)",
            load_ms,
            self._provider,
            self._num_threads,
            self._model_path.name,
        )

    @property
    def model_path(self) -> Path:
        return self._model_path

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        quiet: bool = False,
    ) -> tuple[str, float]:
        """Recognize 1D float32 audio and return (text, elapsed_ms). Thread-safe."""
        if audio.size == 0:
            return "", 0.0
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        t0 = time.perf_counter()
        with self._decode_lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, samples)
            self._recognizer.decode_stream(stream)
            raw_text = stream.result.text or ""
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        text = _SENSEVOICE_TAG_RE.sub("", raw_text).strip()
        if quiet:
            logger.debug("ASR 实时预览耗时 %.1f ms -> %s", elapsed_ms, text)
        else:
            logger.info("ASR 识别耗时 %.1f ms -> %s", elapsed_ms, text)
        return text, elapsed_ms
