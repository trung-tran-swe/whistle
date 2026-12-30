"""Microphone capture and PyAV audio-file decoding for 16 kHz mono float32 audio."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from .config import (
    CHANNELS,
    MAX_RECORDING_SECONDS,
    SAMPLE_RATE,
)

# These window limits mirror Orukeet's own PyAV file decoder so long recordings
# are decoded in bounded 24-30 second chunks instead of one unbounded buffer.
MAX_WINDOW_SAMPLES = 30 * SAMPLE_RATE
MIN_WINDOW_SAMPLES = 24 * SAMPLE_RATE
SILENT_WINDOW_PEAK = 0.00025


def rms(samples: np.ndarray) -> float:
    """Return the root-mean-square level of normalised float audio."""
    array = np.asarray(samples, dtype=np.float32).reshape(-1)
    if array.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(array), dtype=np.float64)))


def duration_seconds(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    return float(np.asarray(samples).size) / float(sample_rate)


def split_point(audio: np.ndarray) -> int:
    """Choose a low-energy split point in the 24-30 second region."""
    if len(audio) < MAX_WINDOW_SAMPLES:
        return len(audio)
    region = np.asarray(audio, dtype=np.float32)[MIN_WINDOW_SAMPLES:MAX_WINDOW_SAMPLES]
    energy = np.mean(region.reshape(-1, 1600) ** 2, axis=1)
    return MIN_WINDOW_SAMPLES + (int(np.argmin(energy)) + 1) * 1600


def iter_file_windows(
    audio_path: str | Path, *, sample_rate: int = SAMPLE_RATE
) -> Iterator[tuple[float, np.ndarray]]:
    """Decode a local audio file with PyAV into 16 kHz mono float32 windows.

    Each yielded item is ``(offset_seconds, samples)``. Only local files are
    supported so transcription remains offline.
    """
    import av

    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Local audio file does not exist: {path}")

    pending = np.empty(MAX_WINDOW_SAMPLES, dtype=np.float32)
    count = 0
    offset = 0
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    with av.open(str(path)) as container:
        def frames():
            for frame in container.decode(audio=0):
                frame.pts = None
                yield from resampler.resample(frame)
            yield from resampler.resample(None)

        for frame in frames():
            samples = frame.to_ndarray().reshape(-1).astype(np.float32) / 32768.0
            start = 0
            while start < samples.size:
                take = min(MAX_WINDOW_SAMPLES - count, samples.size - start)
                pending[count : count + take] = samples[start : start + take]
                count += take
                start += take
                if count == MAX_WINDOW_SAMPLES:
                    end = split_point(pending)
                    yield offset / sample_rate, pending[:end].copy()
                    offset += end
                    count -= end
                    pending[:count] = pending[end:].copy()
        if count:
            yield offset / sample_rate, pending[:count].copy()


class MicrophoneRecorder:
    """Capture mono float32 audio from the default input device via sounddevice."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        device: int | str | None = None,
        max_duration_seconds: float = MAX_RECORDING_SECONDS,
        blocksize: int = 1600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if channels != 1:
            raise ValueError("MicrophoneRecorder only supports mono input")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be positive")
        self._sample_rate = int(sample_rate)
        self._channels = int(channels)
        self._device = device
        self._blocksize = int(blocksize)
        self._max_frames = max(1, int(round(max_duration_seconds * self._sample_rate)))
        self._clock = clock
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._frames = 0
        self._stream = None
        self._recording = False
        self._limit_reached = False
        self._started_at: float | None = None
        self.last_status: str | None = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def limit_reached(self) -> bool:
        with self._lock:
            return self._limit_reached

    @property
    def elapsed_seconds(self) -> float:
        with self._lock:
            if self._recording and self._started_at is not None:
                wall = max(0.0, self._clock() - self._started_at)
                captured = self._frames / self._sample_rate
                return max(captured, min(wall, self._max_frames / self._sample_rate))
            return self._frames / self._sample_rate

    def _create_stream(self):
        import sounddevice as sd

        return sd.InputStream(
            samplerate=self._sample_rate,
            channels=self._channels,
            dtype="float32",
            blocksize=self._blocksize,
            device=self._device,
            callback=self._callback,
        )

    def start(self) -> None:
        with self._lock:
            if self._recording:
                raise RuntimeError("Microphone recording is already running")
            self._chunks = []
            self._frames = 0
            self._limit_reached = False
            self._started_at = self._clock()
            self.last_status = None
            # Mark recording before PortAudio can invoke the callback so the
            # first audio block is not dropped.
            self._recording = True
        stream = None
        try:
            stream = self._create_stream()
            with self._lock:
                self._stream = stream
            stream.start()
        except BaseException:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            with self._lock:
                self._recording = False
                self._stream = None
                self._started_at = None
            raise

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            self.last_status = str(status)
        data = np.asarray(indata, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1) if data.shape[1] > 1 else data.reshape(-1)
        else:
            data = data.reshape(-1)
        data = np.array(data, dtype=np.float32, copy=True)
        with self._lock:
            if not self._recording or self._limit_reached:
                return
            remaining = self._max_frames - self._frames
            if remaining <= 0:
                self._limit_reached = True
                return
            if data.size > remaining:
                data = data[:remaining]
            self._chunks.append(data)
            self._frames += int(data.size)
            if self._frames >= self._max_frames:
                self._limit_reached = True

    def stop(self) -> np.ndarray:
        with self._lock:
            self._recording = False
            stream = self._stream
            self._stream = None
            self._started_at = None
        error: BaseException | None = None
        if stream is not None:
            try:
                stream.stop()
            except BaseException as exc:
                error = exc
            finally:
                try:
                    stream.close()
                except Exception as exc:
                    if error is None:
                        error = exc
        with self._lock:
            if self._chunks:
                samples = np.concatenate(self._chunks).astype(np.float32, copy=False)
            else:
                samples = np.empty(0, dtype=np.float32)
            self._chunks = []
            self._frames = 0
            result = np.ascontiguousarray(samples)
        if error is not None:
            raise error
        return result
