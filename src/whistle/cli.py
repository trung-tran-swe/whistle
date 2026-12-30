"""Command line interface for Orukeet dictation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .audio import MicrophoneRecorder
from .config import (
    AUDIBLE_CUES,
    CHANNELS,
    CLIPBOARD_RESTORATION,
    DEFAULT_BACKEND,
    DEFAULT_DEVICE,
    DEFAULT_HOTKEY,
    DEFAULT_LANGUAGE,
    DEFAULT_MODE,
    DEFAULT_NUM_THREADS,
    MAX_RECORDING_SECONDS,
    MIN_RECORDING_SECONDS,
    SAMPLE_RATE,
    SILENCE_RMS_THRESHOLD,
    RuntimeConfig,
)
from .controller import DictationController
from .install import (
    default_cache_dir,
    read_installation,
    setup_model,
    write_receipt,
)
from .output import AudibleCues, ClipboardPaster
from .recognizer import create_recognizer


def _stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whistle",
        description="Offline Orukeet dictation with a global hotkey and clipboard paste.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    setup = sub.add_parser(
        "setup",
        help="Download, verify, and extract the pinned Orukeet ONNX INT8 model",
    )
    setup.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the installation receipt JSON (for example installation.json)",
    )
    setup.add_argument(
        "--cache",
        type=Path,
        default=None,
        help=f"Model cache directory (default: {default_cache_dir()})",
    )
    setup.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use only files already present in the Hugging Face cache",
    )
    setup.set_defaults(func=_cmd_setup)

    run = sub.add_parser("run", help="Run global dictation")
    run.add_argument(
        "--receipt",
        type=Path,
        default=Path("installation.json"),
        help="installation.json receipt written by `whistle setup`",
    )
    run.add_argument(
        "--hotkey",
        default=DEFAULT_HOTKEY,
        help=f"Global hotkey combination (default: {DEFAULT_HOTKEY})",
    )
    run.add_argument(
        "--mode",
        choices=("hold", "toggle"),
        default=DEFAULT_MODE,
        help="hold = record while held; toggle = press to start/stop",
    )
    run.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help="Configured language label (Orukeet detects language automatically)",
    )
    run.add_argument(
        "--backend",
        choices=("sherpa-onnx",),
        default=DEFAULT_BACKEND,
        help=f"ASR backend (default: {DEFAULT_BACKEND})",
    )
    run.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=DEFAULT_DEVICE,
        help=f"ONNX Runtime device/provider (default: {DEFAULT_DEVICE})",
    )
    run.add_argument(
        "--min-recording",
        type=float,
        default=MIN_RECORDING_SECONDS,
        help=f"Minimum recording duration in seconds (default: {MIN_RECORDING_SECONDS})",
    )
    run.add_argument(
        "--max-recording",
        type=float,
        default=MAX_RECORDING_SECONDS,
        help=f"Maximum recording duration in seconds (default: {MAX_RECORDING_SECONDS})",
    )
    run.add_argument(
        "--silence-rms",
        type=float,
        default=SILENCE_RMS_THRESHOLD,
        help=f"Discard recordings below this RMS level (default: {SILENCE_RMS_THRESHOLD})",
    )
    run.add_argument(
        "--channels",
        type=int,
        default=CHANNELS,
        help=f"Microphone channels (default: {CHANNELS}, mono)",
    )
    run.add_argument(
        "--sample-rate",
        type=int,
        default=SAMPLE_RATE,
        help=f"Microphone and model sample rate in Hz (default: {SAMPLE_RATE})",
    )
    run.add_argument(
        "--no-clipboard-restore",
        dest="clipboard_restoration",
        action="store_false",
        default=CLIPBOARD_RESTORATION,
        help="Leave the transcript on the clipboard instead of restoring the previous clipboard",
    )
    run.add_argument(
        "--no-cues",
        dest="audible_cues",
        action="store_false",
        default=AUDIBLE_CUES,
        help="Disable audible status beeps",
    )
    run.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_NUM_THREADS,
        help=f"sherpa-onnx CPU inference threads (default: {DEFAULT_NUM_THREADS})",
    )
    run.set_defaults(func=_cmd_run)

    transcribe = sub.add_parser(
        "transcribe",
        help="Transcribe local audio files with the installed Orukeet model",
    )
    transcribe.add_argument("audio", nargs="+", type=Path, help="Local audio files")
    transcribe.add_argument(
        "--receipt",
        type=Path,
        default=Path("installation.json"),
        help="installation.json receipt written by `whistle setup`",
    )
    transcribe.add_argument(
        "--backend",
        choices=("sherpa-onnx",),
        default=DEFAULT_BACKEND,
    )
    transcribe.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=DEFAULT_DEVICE,
    )
    transcribe.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_NUM_THREADS,
    )
    transcribe.set_defaults(func=_cmd_transcribe)
    return parser


def _cmd_setup(args: argparse.Namespace) -> int:
    cache = args.cache if args.cache is not None else default_cache_dir()
    receipt = setup_model(
        cache,
        local_files_only=args.local_files_only,
        log=_stderr,
    )
    if args.output is not None:
        write_receipt(args.output, receipt)
        _stderr(f"Wrote installation receipt: {args.output}")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.num_threads < 1:
        raise ValueError("--num-threads must be at least 1")
    config = RuntimeConfig(
        hotkey=args.hotkey,
        mode=args.mode,
        language=args.language,
        backend=args.backend,
        device=args.device,
        min_recording_seconds=args.min_recording,
        max_recording_seconds=args.max_recording,
        silence_rms_threshold=args.silence_rms,
        clipboard_restoration=args.clipboard_restoration,
        audible_cues=args.audible_cues,
        channels=args.channels,
        sample_rate=args.sample_rate,
    )
    receipt = read_installation(args.receipt)
    _stderr(f"Loading Orukeet ONNX model ({config.backend}, device={config.device})...")
    recognizer = create_recognizer(
        receipt,
        backend=config.backend,
        device=config.device,
        num_threads=args.num_threads,
    )
    try:
        recognizer.load()
    except Exception:
        recognizer.close()
        raise
    cues = AudibleCues(enabled=config.audible_cues)
    recorder = MicrophoneRecorder(
        sample_rate=config.sample_rate,
        channels=config.channels,
        max_duration_seconds=config.max_recording_seconds,
    )
    controller = DictationController(
        recognizer=recognizer,
        recorder=recorder,
        paster=ClipboardPaster(),
        cues=cues,
        config=config,
        log=_stderr,
    )
    _stderr(f"Model directory: {receipt['model'].get('directory', '<receipt paths>')}")
    _stderr(
        f"Hotkey: {config.hotkey} | Mode: {config.mode} | "
        f"Language: {config.language} (Orukeet detects language automatically)"
    )
    if config.audible_cues:
        cues.play("ready")
    try:
        return controller.run()
    finally:
        recognizer.close()


def _cmd_transcribe(args: argparse.Namespace) -> int:
    if args.num_threads < 1:
        raise ValueError("--num-threads must be at least 1")
    receipt = read_installation(args.receipt)
    recognizer = create_recognizer(
        receipt,
        backend=args.backend,
        device=args.device,
        num_threads=args.num_threads,
    )
    try:
        recognizer.load()
        for path in args.audio:
            text = recognizer.transcribe(path)
            print(
                json.dumps(
                    {"file": str(path), "text": text},
                    ensure_ascii=False,
                )
            )
    finally:
        recognizer.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.func(args)
        return int(result) if result is not None else 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"whistle: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
