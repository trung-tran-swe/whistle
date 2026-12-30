# Orukeet Dictation (`whistle`)

An offline dictation utility for Windows and Linux built around
[Orukeet](https://github.com/Oruk-AI/orukeet)'s ONNX INT8 speech recognizer.
It captures the microphone globally, toggles recording from a system-wide
hotkey, transcribes locally with `sherpa-onnx`, copies the transcript to the
clipboard, and pastes it into the focused text field.

No hosted API, Oruk account, or network connection is used at runtime.

## Requirements

- Windows or Linux
- Python 3.12+ (tested with Python 3.14)
- A working microphone input device
- On Linux:
  - PortAudio for `sounddevice` (`libportaudio2` on Debian/Ubuntu)
  - A clipboard utility: `xclip` or `xsel` on X11, or `wl-clipboard` for
    Wayland setups that support it
  - An X11 session or XWayland for `pynput` hotkeys and paste keystrokes; see
    [Platform notes](#platform-notes)

These are native system components, not Python packages, so they are installed
with the system package manager rather than `pip`. `sounddevice` loads the
system PortAudio library (`libportaudio2`), and `pyperclip` calls the
`xclip`/`xsel` command-line tool for clipboard access on X11.

On Debian/Ubuntu, install them with:

```bash
sudo apt install libportaudio2 xclip
```

## Install

```bash
python -m pip install -e .
```

Use `python3` if your distribution does not provide a `python` executable.

Runtime dependencies include `sherpa-onnx>=1.13,<3`, `sounddevice`, `numpy`,
`pynput`, `pyperclip`, `huggingface-hub`, and `av` (PyAV, used like Orukeet's
file decoder to resample local audio files to 16 kHz mono).

## Set up the model

```bash
whistle setup --output installation.json
```

`whistle setup`:

1. Downloads the pinned Orukeet ONNX manifest from Hugging Face
   (`oruk/orukeet` at revision `55a984d46f68323301837194ce647c702f55facc`).
2. Verifies the manifest's SHA-256.
3. Downloads the pinned `sherpa-onnx-orukeet-v0.1.0-int8.tar.bz2` archive and
   verifies its size and SHA-256 against the manifest.
4. Reuses the extracted model if every extracted file still matches the
   manifest, otherwise extracts the archive into the cache.
5. Verifies every extracted model file and writes `installation.json`.

The default cache is project-local at `models/orukeet` (resolved from the
project root). No extra configuration is required; `--cache` is only an optional
override. Use `--local-files-only` to verify and reuse already cached Hugging
Face files without network access. In `installation.json`, an absolute
`model.directory` is used as-is; a relative one is resolved from the project
root. The extracted model files are platform-independent, so an existing cache
can be reused on another OS by writing a valid path for that platform (for
example `models/orukeet/sherpa-onnx-orukeet-v0.1.0-int8`), or by rerunning
`whistle setup`.

## Run

Hold-to-talk (record while `Ctrl + Space` is held):

```bash
whistle run --receipt installation.json --hotkey "<ctrl>+<space>" --mode hold
```

Toggle mode (press `Ctrl + Space` to start and press again to stop):

```bash
whistle run --receipt installation.json --hotkey "<ctrl>+<space>" --mode toggle
```

The hotkey parser also accepts `<win>`, `<cmd>`, and `<super>` for the
Windows/Super key.

State flow:

```text
IDLE -> RECORDING -> TRANSCRIBING -> IDLE
```

### Launcher scripts

On Windows, the project root includes `whistle.bat` and `whistle.ps1`,
which run hold mode with `<ctrl>+<space>` using the project-local `.venv` and
`installation.json` regardless of the current working directory:

```powershell
.\whistle.bat
.\whistle.ps1
```

If PowerShell blocks local scripts, run it with
`powershell -ExecutionPolicy Bypass -File .\whistle.ps1`.

On Linux, `whistle.sh` runs the same hold-mode command with the
project-local `.venv` and `installation.json` regardless of the current working
directory:

```bash
./whistle.sh
```

If the script is not executable, run it with `bash whistle.sh` or mark it
executable with `chmod +x whistle.sh`.

The sherpa-onnx Orukeet graph is offline and full-context. It has no
incremental streaming results, so the utility records the utterance and
transcribes it after recording stops. Very short recordings
(`< 0.25 s`) and recordings below the RMS silence threshold (`0.001`) are
discarded. Recording stops automatically at 120 seconds.

### Runtime defaults

| Option | Default |
| --- | --- |
| Hotkey | `<ctrl>+<space>` |
| Mode | `toggle` (`--mode hold` for hold-to-talk) |
| Language | `en` |
| Backend | `sherpa-onnx` |
| Device | `cpu` |
| Minimum recording | `0.25` seconds |
| Maximum recording | `120` seconds |
| Silence RMS threshold | `0.001` |
| Clipboard restoration | enabled (`--no-clipboard-restore` to disable) |
| Audible status cues | enabled (`--no-cues` to disable) |
| Channels | `1` (mono) |
| Sample rate | `16000` Hz |

The transcript is placed on the clipboard, pasted with `Ctrl+V`, and the
previous text clipboard contents are restored afterward when clipboard
restoration is enabled. Terminals on Linux commonly require `Ctrl+Shift+V`
instead of `Ctrl+V`.

Orukeet detects language automatically: its weights and ONNX graph have no
language-forcing input, so `--language en` is a configured label rather than a
decoder constraint.

### Platform notes

- **Linux display server**: `pynput` uses X11 for global key listening and for
  sending `Ctrl+V`. It works in an X11 session and for XWayland applications,
  but native Wayland applications may not see the hotkey or receive the paste.
  For reliable global dictation on Linux, use an X11 session.
- **Linux clipboard**: `pyperclip` uses `xclip` or `xsel` on X11; Wayland setups
  may need `wl-clipboard`.
- **Audible cues**: Windows uses `winsound.Beep`. Other platforms use the
  terminal bell (`\a`), which may be silent depending on terminal settings; use
  `--no-cues` to disable cues.

## Transcribe local audio files

The same installed model can transcribe local files. PyAV decoding matches
Orukeet's approach and splits long inputs into bounded windows:

```bash
whistle transcribe --receipt installation.json recording.wav
```

## Model artifacts

- Repository: `oruk/orukeet` (Hugging Face), revision
  `55a984d46f68323301837194ce647c702f55facc`
- Manifest: `onnx/manifest.json`, SHA-256
  `7e80f93f0e9b923c392424b0f85d28a717feee0a4d2a6aa9bfa723693868e727`
- Archive: `onnx/sherpa-onnx-orukeet-v0.1.0-int8.tar.bz2`, SHA-256
  `f9191f30178cc9122ce2f023bf9fefafc822028307b0efa4caff645ba3fe8d0a`
- Archive size: `486807585` bytes
- Extracted layout: `encoder.int8.onnx`, `decoder.int8.onnx`,
  `joiner.int8.onnx`, `tokens.txt`, `bpe.vocab`, `LICENSE-WEIGHTS`, `NOTICE.md`

The recognizer uses `sherpa_onnx.OfflineRecognizer.from_transducer` with
`model_type="nemo_transducer"`, `sample_rate=16000`, `feature_dim=128`,
`decoding_method="greedy_search"`, and the configured provider (`cpu` by
default).

## Attribution

[Orukeet](https://oruk.ai/models/orukeet) by [Oruk](https://oruk.ai), built on
NVIDIA Parakeet-TDT v3; weights on [Hugging Face](https://huggingface.co/oruk/orukeet)
under CC BY-SA 4.0.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
```


## Donations

[![GitHub Sponsors](https://img.shields.io/github/sponsors/trung-tran-swe?style=social)](https://github.com/sponsors/trung-tran-swe)

[<img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="BuyMeACoffee" width="100">](https://buymeacoffee.com/trung.tran.swe)

[![Paypal](https://img.shields.io/badge/paypal-ttran7977-yellow?style=social&logo=paypal)](https://www.paypal.com/paypalme/ttran7977)


## License

MIT License.
