"""Offline Orukeet ONNX recognizer backed by sherpa-onnx."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .audio import iter_file_windows
from .config import (
    DEFAULT_BACKEND,
    DEFAULT_DEVICE,
    DEFAULT_NUM_THREADS,
    SAMPLE_RATE,
)
from .install import ModelPaths, model_paths

FEATURE_DIM = 128
MODEL_TYPE = "nemo_transducer"
DECODING_METHOD = "greedy_search"


@runtime_checkable
class Recognizer(Protocol):
    def load(self) -> None: ...

    def transcribe(self, audio: np.ndarray | str | os.PathLike[str]) -> str: ...

    def close(self) -> None: ...


class SherpaOnnxRecognizer:
    """Load Orukeet's offline Parakeet-TDT graph with sherpa-onnx.

    Orukeet is multilingual and its ONNX graph has no language-forcing input,
    so the configured ``language`` value is informational only.
    """

    def __init__(
        self,
        encoder: str | os.PathLike[str],
        decoder: str | os.PathLike[str],
        joiner: str | os.PathLike[str],
        tokens: str | os.PathLike[str],
        *,
        device: str = DEFAULT_DEVICE,
        num_threads: int = DEFAULT_NUM_THREADS,
        sample_rate: int = SAMPLE_RATE,
        feature_dim: int = FEATURE_DIM,
    ) -> None:
        self.encoder = Path(encoder)
        self.decoder = Path(decoder)
        self.joiner = Path(joiner)
        self.tokens = Path(tokens)
        for path in (self.encoder, self.decoder, self.joiner, self.tokens):
            if not path.is_file():
                raise FileNotFoundError(f"model file not found: {path}")
        self.device = device
        self.num_threads = int(num_threads)
        self.sample_rate = int(sample_rate)
        self.feature_dim = int(feature_dim)
        self._recognizer: Any | None = None

    @classmethod
    def from_paths(
        cls,
        paths: ModelPaths,
        *,
        device: str = DEFAULT_DEVICE,
        num_threads: int = DEFAULT_NUM_THREADS,
    ) -> SherpaOnnxRecognizer:
        return cls(
            paths.encoder,
            paths.decoder,
            paths.joiner,
            paths.tokens,
            device=device,
            num_threads=num_threads,
        )

    def load(self) -> None:
        if self._recognizer is not None:
            return
        import sherpa_onnx

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(self.encoder),
            decoder=str(self.decoder),
            joiner=str(self.joiner),
            tokens=str(self.tokens),
            num_threads=self.num_threads,
            sample_rate=self.sample_rate,
            feature_dim=self.feature_dim,
            decoding_method=DECODING_METHOD,
            provider=self.device,
            model_type=MODEL_TYPE,
        )

    def close(self) -> None:
        self._recognizer = None

    def _decode_samples(self, samples: np.ndarray, sample_rate: int) -> str:
        self.load()
        recognizer = self._recognizer
        if recognizer is None:
            raise RuntimeError("sherpa-onnx recognizer failed to load")
        array = np.asarray(samples, dtype=np.float32).reshape(-1)
        if array.size == 0:
            return ""
        array = np.ascontiguousarray(array)
        stream = recognizer.create_stream()
        stream.accept_waveform(int(sample_rate), array)
        recognizer.decode_stream(stream)
        result = stream.result
        text = getattr(result, "text", "") or ""
        return str(text).strip()

    def transcribe(self, audio: np.ndarray | str | os.PathLike[str]) -> str:
        """Transcribe a float32 mono buffer or a local audio file path."""
        if isinstance(audio, (str, os.PathLike)):
            path = Path(audio)
            if not path.is_file():
                raise FileNotFoundError(f"Local audio file does not exist: {path}")
            texts: list[str] = []
            for _offset, samples in iter_file_windows(
                path, sample_rate=self.sample_rate
            ):
                if samples.size == 0:
                    continue
                if float(np.max(np.abs(samples))) <= 0.00025:
                    continue
                text = self._decode_samples(samples, self.sample_rate)
                if text:
                    texts.append(text)
            return " ".join(texts).strip()
        return self._decode_samples(np.asarray(audio, dtype=np.float32), self.sample_rate)


def create_recognizer(
    receipt: dict[str, Any],
    *,
    backend: str = DEFAULT_BACKEND,
    device: str | None = None,
    num_threads: int = DEFAULT_NUM_THREADS,
) -> SherpaOnnxRecognizer:
    """Construct the configured recognizer from an installation receipt."""
    if backend != DEFAULT_BACKEND:
        raise ValueError(
            f"unsupported backend {backend!r}; only {DEFAULT_BACKEND!r} is available"
        )
    selected_device = device or str(receipt.get("device") or DEFAULT_DEVICE)
    paths = model_paths(receipt)
    return SherpaOnnxRecognizer.from_paths(
        paths, device=selected_device, num_threads=num_threads
    )
