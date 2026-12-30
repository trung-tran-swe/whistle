"""Global hotkey parsing and edge-triggered chord listener built on pynput."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass

_MODIFIER_ALIASES = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "ctrl_l": "ctrl",
    "ctrl_r": "ctrl",
    "alt": "alt",
    "option": "alt",
    "alt_l": "alt",
    "alt_r": "alt",
    "alt_gr": "alt",
    "shift": "shift",
    "shift_l": "shift",
    "shift_r": "shift",
    "win": "win",
    "windows": "win",
    "win_l": "win",
    "win_r": "win",
    "cmd": "win",
    "cmd_l": "win",
    "cmd_r": "win",
    "command": "win",
    "super": "win",
    "meta": "win",
}

# Named keys exposed by pynput.keyboard.Key (excluding modifier aliases).
_NAMED_KEYS = frozenset(
    {
        "alt",
        "alt_l",
        "alt_r",
        "alt_gr",
        "backspace",
        "caps_lock",
        "cmd",
        "cmd_r",
        "ctrl",
        "ctrl_l",
        "ctrl_r",
        "delete",
        "down",
        "end",
        "enter",
        "esc",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "f6",
        "f7",
        "f8",
        "f9",
        "f10",
        "f11",
        "f12",
        "f13",
        "f14",
        "f15",
        "f16",
        "f17",
        "f18",
        "f19",
        "f20",
        "f21",
        "f22",
        "f23",
        "f24",
        "home",
        "left",
        "page_down",
        "page_up",
        "right",
        "shift",
        "shift_r",
        "space",
        "tab",
        "up",
        "media_play_pause",
        "media_stop",
        "media_volume_mute",
        "media_volume_down",
        "media_volume_up",
        "media_previous",
        "media_next",
        "insert",
        "menu",
        "num_lock",
        "pause",
        "print_screen",
        "scroll_lock",
    }
)


@dataclass(frozen=True)
class HotkeySpec:
    expression: str
    keys: frozenset[str]


def _normalize_token(token: str, expression: str) -> str:
    text = token.strip()
    if not text:
        raise ValueError(f"empty key in hotkey expression: {expression!r}")
    if text.startswith("<") and text.endswith(">"):
        inner = text[1:-1].strip().lower()
        if not inner:
            raise ValueError(f"empty key in hotkey expression: {expression!r}")
        return _MODIFIER_ALIASES.get(inner, inner)
    lowered = text.lower()
    if lowered in _MODIFIER_ALIASES:
        return _MODIFIER_ALIASES[lowered]
    if len(lowered) == 1:
        return lowered
    return lowered


def parse_hotkey(expression: str) -> HotkeySpec:
    """Parse a pynput-style combination such as ``<ctrl>+<win>``.

    ``<win>`` and ``<cmd>`` are accepted as aliases for the Windows/Super key.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("hotkey expression must be a non-empty string")
    keys: list[str] = []
    for raw in expression.split("+"):
        key = _normalize_token(raw, expression)
        if (
            len(key) != 1
            and key not in _MODIFIER_ALIASES.values()
            and key not in _NAMED_KEYS
        ):
            raise ValueError(f"unknown key {raw.strip()!r} in hotkey expression: {expression!r}")
        if key in keys:
            raise ValueError(f"duplicate key {key!r} in hotkey expression: {expression!r}")
        keys.append(key)
    if not keys:
        raise ValueError(f"empty hotkey expression: {expression!r}")
    return HotkeySpec(expression=expression, keys=frozenset(keys))


def normalize_key(key: object) -> str | None:
    """Map a pynput key event to a canonical hotkey token."""
    from pynput import keyboard

    if isinstance(key, keyboard.Key):
        name = key.name
        if name in _MODIFIER_ALIASES:
            return _MODIFIER_ALIASES[name]
        if name in _NAMED_KEYS:
            return name
        return None

    if isinstance(key, keyboard.KeyCode):
        if key.char:
            return key.char.lower()
        vk = getattr(key, "vk", None)
        if vk in (0x5B, 0x5C):  # VK_LWIN / VK_RWIN
            return "win"
        if vk in (0x11, 0xA2, 0xA3):  # VK_CONTROL / L / R
            return "ctrl"
        if vk in (0x12, 0xA4, 0xA5):  # VK_MENU / L / R
            return "alt"
        if vk in (0x10, 0xA0, 0xA1):  # VK_SHIFT / L / R
            return "shift"
    return None


class HotkeyListener:
    """Fire callbacks when a key chord is completed and released.

    ``on_activate`` fires once when every key in the chord is held and repeats
    only after the chord is broken. ``on_deactivate`` fires when the fully-held
    chord is broken. This gives hold-to-talk a clean press/release edge and
    toggle mode a single edge per chord press.
    """

    def __init__(
        self,
        expression: str,
        on_activate: Callable[[], None] | None = None,
        on_deactivate: Callable[[], None] | None = None,
    ) -> None:
        self.spec = parse_hotkey(expression)
        self._on_activate = on_activate or (lambda: None)
        self._on_deactivate = on_deactivate or (lambda: None)
        self._lock = threading.Lock()
        self._held: set[str] = set()
        self._active = False
        self._listener = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def keys(self) -> frozenset[str]:
        return self.spec.keys

    def start(self) -> None:
        from pynput import keyboard

        if self._listener is not None:
            raise RuntimeError("hotkey listener is already running")
        listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        listener.start()
        self._listener = listener

    def stop(self) -> None:
        listener = self._listener
        self._listener = None
        if listener is not None:
            listener.stop()
            join = getattr(listener, "join", None)
            if join is not None:
                try:
                    join(timeout=1.0)
                except Exception:
                    pass
        with self._lock:
            self._held.clear()
            self._active = False

    def _on_press(self, key: object) -> None:
        name = normalize_key(key)
        if name is None:
            return
        fire = False
        with self._lock:
            self._held.add(name)
            if not self._active and self.spec.keys.issubset(self._held):
                self._active = True
                fire = True
        if fire:
            self._invoke(self._on_activate)

    def _on_release(self, key: object) -> None:
        name = normalize_key(key)
        if name is None:
            return
        fire = False
        with self._lock:
            self._held.discard(name)
            if self._active and not self.spec.keys.issubset(self._held):
                self._active = False
                fire = True
        if fire:
            self._invoke(self._on_deactivate)

    @staticmethod
    def _invoke(callback: Callable[[], None]) -> None:
        try:
            callback()
        except Exception as exc:  # pragma: no cover - defensive listener guard
            print(f"whistle: hotkey callback error: {exc}", file=sys.stderr)
