"""IDLE -> RECORDING -> TRANSCRIBING -> IDLE state machine for dictation."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from enum import Enum
from typing import Any, Protocol

import numpy as np

from .audio import rms
from .config import RuntimeConfig
from .hotkey import HotkeyListener

HOTKEY_PRESS = "hotkey_press"
HOTKEY_RELEASE = "hotkey_release"
STOP = "stop"


class State(str, Enum):
    IDLE = "IDLE"
    RECORDING = "RECORDING"
    TRANSCRIBING = "TRANSCRIBING"


class RecognizerLike(Protocol):
    def transcribe(self, audio: np.ndarray) -> str: ...


class RecorderLike(Protocol):
    @property
    def is_recording(self) -> bool: ...

    @property
    def limit_reached(self) -> bool: ...

    def start(self) -> None: ...

    def stop(self) -> np.ndarray: ...


class PasterLike(Protocol):
    def paste(self, text: str, *, restore: bool = True) -> None: ...


class CuesLike(Protocol):
    def play(self, cue: str) -> None: ...


class ListenerLike(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...


class DictationController:
    """Coordinate global hotkeys, recording, local transcription, and paste."""

    def __init__(
        self,
        *,
        recognizer: RecognizerLike,
        recorder: RecorderLike,
        paster: PasterLike,
        cues: CuesLike,
        config: RuntimeConfig,
        listener_factory: Callable[
            [str, Callable[[], None], Callable[[], None]], ListenerLike
        ]
        | None = None,
        log: Callable[[str], None] | None = None,
        poll_interval: float = 0.05,
    ) -> None:
        self.recognizer = recognizer
        self.recorder = recorder
        self.paster = paster
        self.cues = cues
        self.config = config
        self._listener_factory = listener_factory or self._default_listener_factory
        self._log = log or print
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._state = State.IDLE
        self._stop_event = threading.Event()
        self._listener: ListenerLike | None = None
        self._poll_interval = poll_interval

    @property
    def state(self) -> State:
        return self._state

    @staticmethod
    def _default_listener_factory(
        expression: str,
        on_activate: Callable[[], None],
        on_deactivate: Callable[[], None],
    ) -> HotkeyListener:
        return HotkeyListener(
            expression, on_activate=on_activate, on_deactivate=on_deactivate
        )

    def handle_hotkey_press(self) -> None:
        self._events.put((HOTKEY_PRESS, None))

    def handle_hotkey_release(self) -> None:
        self._events.put((HOTKEY_RELEASE, None))

    def request_stop(self) -> None:
        self._stop_event.set()
        self._events.put((STOP, None))

    def _set_state(self, state: State) -> None:
        previous = self._state
        self._state = state
        if previous is not state:
            self._log(f"{previous.value} -> {state.value}")

    def _drain_events(self) -> None:
        while True:
            try:
                self._events.get_nowait()
            except queue.Empty:
                return

    def _process_hotkey_event(self, event: str) -> None:
        if self._state is State.IDLE:
            if event == HOTKEY_PRESS:
                self._start_recording()
        elif self._state is State.RECORDING:
            if self.config.mode == "hold" and event == HOTKEY_RELEASE:
                self._finish_recording()
            elif self.config.mode == "toggle" and event == HOTKEY_PRESS:
                self._finish_recording()
        elif self._state is State.TRANSCRIBING:
            # The offline model has no incremental results. Ignore hotkeys while
            # a result is pending; stale events are drained before returning to IDLE.
            return

    def _start_recording(self) -> None:
        try:
            self.recorder.start()
        except Exception as exc:
            self._log(f"Could not start microphone recording: {exc}")
            self.cues.play("error")
            self._set_state(State.IDLE)
            return
        self._set_state(State.RECORDING)
        self._log("Recording... release the hotkey (or press again in toggle mode) to stop.")
        self.cues.play("recording_started")

    def _finish_recording(self) -> None:
        if self._state is not State.RECORDING:
            return
        try:
            samples = self.recorder.stop()
        except Exception as exc:
            self._log(f"Could not stop microphone recording: {exc}")
            self.cues.play("error")
            self._set_state(State.IDLE)
            return
        self.cues.play("recording_stopped")

        array = np.asarray(samples, dtype=np.float32).reshape(-1)
        max_samples = int(
            round(self.config.max_recording_seconds * self.config.sample_rate)
        )
        if array.size > max_samples:
            array = array[:max_samples]
        duration = array.size / float(self.config.sample_rate)
        self._log(f"Captured {duration:.2f}s of audio.")

        if duration < self.config.min_recording_seconds:
            self._log(
                "Recording too short "
                f"({duration:.2f}s < {self.config.min_recording_seconds:.2f}s); discarding."
            )
            self.cues.play("ignored")
            self._set_state(State.IDLE)
            return

        level = rms(array)
        if array.size == 0 or level < self.config.silence_rms_threshold:
            self._log(
                "No speech detected "
                f"(RMS {level:.5f} < {self.config.silence_rms_threshold:.5f}); discarding."
            )
            self.cues.play("silence")
            self._set_state(State.IDLE)
            return

        self._set_state(State.TRANSCRIBING)
        self._log("Transcribing...")
        try:
            text = (self.recognizer.transcribe(array) or "").strip()
        except Exception as exc:
            self._log(f"Transcription failed: {exc}")
            self.cues.play("error")
            self._drain_events()
            self._set_state(State.IDLE)
            return

        if not text:
            self._log("No transcript produced; nothing pasted.")
            self.cues.play("ignored")
            self._drain_events()
            self._set_state(State.IDLE)
            return

        self._log(f"Transcript: {text}")
        try:
            self.paster.paste(
                text, restore=self.config.clipboard_restoration
            )
        except Exception as exc:
            self._log(f"Could not paste transcript: {exc}")
            self.cues.play("error")
            self._drain_events()
            self._set_state(State.IDLE)
            return

        self.cues.play("done")
        self._drain_events()
        self._set_state(State.IDLE)

    def run(self) -> int:
        """Start the global hotkey listener and process events until stopped."""
        self._stop_event.clear()
        self._state = State.IDLE
        self._drain_events()
        listener = self._listener_factory(
            self.config.hotkey,
            self.handle_hotkey_press,
            self.handle_hotkey_release,
        )
        self._listener = listener
        try:
            listener.start()
        except Exception as exc:
            self._log(f"Could not start global hotkey listener: {exc}")
            self._listener = None
            return 1
        self._log(
            f"Listening for {self.config.hotkey} in {self.config.mode} mode. "
            "Press Ctrl+C to quit."
        )
        try:
            while not self._stop_event.is_set():
                try:
                    event, _payload = self._events.get(timeout=self._poll_interval)
                except queue.Empty:
                    event = None
                if self._stop_event.is_set():
                    break
                if event == STOP:
                    break
                if event in (HOTKEY_PRESS, HOTKEY_RELEASE):
                    self._process_hotkey_event(event)
                if self._state is State.RECORDING and getattr(
                    self.recorder, "limit_reached", False
                ):
                    self._log("Maximum recording duration reached; stopping.")
                    self._finish_recording()
        except KeyboardInterrupt:
            self._log("Interrupted; stopping.")
        finally:
            self._shutdown()
        return 0

    def _shutdown(self) -> None:
        self._stop_event.set()
        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass
        if getattr(self.recorder, "is_recording", False):
            try:
                self.recorder.stop()
            except Exception:
                pass
        self._state = State.IDLE
