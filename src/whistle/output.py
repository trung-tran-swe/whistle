"""Clipboard paste with optional restoration and audible status cues."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable

from .config import (
    CLIPBOARD_RESTORE_DELAY_SECONDS,
    PASTE_DELAY_SECONDS,
)

CUE_PATTERNS: dict[str, tuple[tuple[int, float], ...]] = {
    "ready": ((660, 0.06), (880, 0.08)),
    "recording_started": ((880, 0.07),),
    "recording_stopped": ((660, 0.07),),
    "done": ((880, 0.06), (1175, 0.09)),
    "error": ((300, 0.12),),
    "ignored": ((440, 0.06),),
    "silence": ((330, 0.08),),
}


def send_paste_keystroke() -> None:
    """Send Ctrl+V to the currently focused application."""
    from pynput.keyboard import Controller, Key

    keyboard = Controller()
    with keyboard.pressed(Key.ctrl):
        keyboard.press("v")
        keyboard.release("v")


def _default_clipboard_paste() -> str:
    import pyperclip

    return pyperclip.paste()


def _default_clipboard_copy(text: str) -> None:
    import pyperclip

    pyperclip.copy(text)


class ClipboardPaster:
    """Copy text to the clipboard, paste it, then optionally restore the old clipboard."""

    def __init__(
        self,
        *,
        copy_fn: Callable[[str], None] | None = None,
        paste_fn: Callable[[], str] | None = None,
        send_paste_fn: Callable[[], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        paste_delay: float = PASTE_DELAY_SECONDS,
        restore_delay: float = CLIPBOARD_RESTORE_DELAY_SECONDS,
    ) -> None:
        self._copy = copy_fn or _default_clipboard_copy
        self._paste = paste_fn or _default_clipboard_paste
        self._send_paste = send_paste_fn or send_paste_keystroke
        self._sleep = sleep_fn
        self._paste_delay = max(0.0, float(paste_delay))
        self._restore_delay = max(0.0, float(restore_delay))

    def paste(self, text: str, *, restore: bool = True) -> None:
        if not text:
            return
        previous: str | None = None
        have_previous = False
        if restore:
            try:
                previous = self._paste()
                have_previous = True
            except Exception:
                have_previous = False

        self._copy(text)
        if self._paste_delay:
            self._sleep(self._paste_delay)
        try:
            self._send_paste()
            if self._restore_delay:
                self._sleep(self._restore_delay)
        finally:
            if restore and have_previous:
                try:
                    self._copy(previous if previous is not None else "")
                except Exception:
                    pass


def _default_beep(frequency: int, duration: float) -> None:
    if sys.platform == "win32":
        import winsound

        winsound.Beep(int(frequency), max(1, int(round(duration * 1000))))
    else:
        sys.stdout.write("\a")
        sys.stdout.flush()
        time.sleep(duration)


class AudibleCues:
    """Play short non-blocking tones for dictation state changes."""

    def __init__(
        self,
        enabled: bool = True,
        *,
        beep_fn: Callable[[int, float], None] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._beep = beep_fn or _default_beep

    def play(self, cue: str) -> None:
        if not self.enabled:
            return
        pattern = CUE_PATTERNS.get(cue)
        if not pattern:
            return
        thread = threading.Thread(
            target=self._play_pattern,
            args=(pattern,),
            name=f"whistle-cue-{cue}",
            daemon=True,
        )
        thread.start()

    def _play_pattern(self, pattern: tuple[tuple[int, float], ...]) -> None:
        try:
            for frequency, duration in pattern:
                self._beep(frequency, duration)
        except Exception:
            pass
