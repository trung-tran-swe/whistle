"""Default runtime settings and validation for the whistle utility."""

from __future__ import annotations

from dataclasses import dataclass

APP_NAME = "whistle"
DEFAULT_HOTKEY = "<ctrl>+<space>"
DEFAULT_MODE = "toggle"
DEFAULT_LANGUAGE = "en"
DEFAULT_BACKEND = "sherpa-onnx"
DEFAULT_DEVICE = "cpu"
DEFAULT_NUM_THREADS = 4

MIN_RECORDING_SECONDS = 0.25
MAX_RECORDING_SECONDS = 120.0
SILENCE_RMS_THRESHOLD = 0.001
CLIPBOARD_RESTORATION = True
AUDIBLE_CUES = True
CHANNELS = 1
SAMPLE_RATE = 16_000

# Delays used when copying, pasting, and restoring the clipboard.
PASTE_DELAY_SECONDS = 0.05
CLIPBOARD_RESTORE_DELAY_SECONDS = 0.25


@dataclass(frozen=True)
class RuntimeConfig:
    """Validated runtime options shared by the CLI and controller."""

    hotkey: str = DEFAULT_HOTKEY
    mode: str = DEFAULT_MODE
    language: str = DEFAULT_LANGUAGE
    backend: str = DEFAULT_BACKEND
    device: str = DEFAULT_DEVICE
    min_recording_seconds: float = MIN_RECORDING_SECONDS
    max_recording_seconds: float = MAX_RECORDING_SECONDS
    silence_rms_threshold: float = SILENCE_RMS_THRESHOLD
    clipboard_restoration: bool = CLIPBOARD_RESTORATION
    audible_cues: bool = AUDIBLE_CUES
    channels: int = CHANNELS
    sample_rate: int = SAMPLE_RATE

    def __post_init__(self) -> None:
        if self.mode not in ("hold", "toggle"):
            raise ValueError(f"mode must be 'hold' or 'toggle', got {self.mode!r}")
        if self.backend != "sherpa-onnx":
            raise ValueError(
                f"unsupported backend {self.backend!r}; only 'sherpa-onnx' is available"
            )
        if self.device not in ("cpu", "cuda"):
            raise ValueError(f"device must be 'cpu' or 'cuda', got {self.device!r}")
        if not isinstance(self.language, str) or not self.language.strip():
            raise ValueError("language must be a non-empty string")
        if self.min_recording_seconds < 0:
            raise ValueError("min_recording_seconds must be non-negative")
        if self.max_recording_seconds <= 0:
            raise ValueError("max_recording_seconds must be positive")
        if self.max_recording_seconds < self.min_recording_seconds:
            raise ValueError("max_recording_seconds must be >= min_recording_seconds")
        if self.silence_rms_threshold < 0:
            raise ValueError("silence_rms_threshold must be non-negative")
        if self.channels != 1:
            raise ValueError("Orukeet dictation requires mono audio (channels=1)")
        if self.sample_rate != SAMPLE_RATE:
            raise ValueError(f"Orukeet dictation requires a {SAMPLE_RATE} Hz sample rate")
