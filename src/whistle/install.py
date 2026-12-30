"""Pinned Orukeet ONNX INT8 model download, verification, extraction, and receipt I/O."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ID = "oruk/orukeet"
REVISION = "55a984d46f68323301837194ce647c702f55facc"
MANIFEST_PATH = "onnx/manifest.json"
MANIFEST_SHA256 = "7e80f93f0e9b923c392424b0f85d28a717feee0a4d2a6aa9bfa723693868e727"

MODEL_BACKEND = "sherpa-onnx"
RECEIPT_SCHEMA_VERSION = 1
REQUIRED_MODEL_FILES = (
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def project_root() -> Path:
    """Return the project root containing ``pyproject.toml`` (or cwd as fallback)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


def default_cache_dir() -> Path:
    """Return the project-local cache directory (``models/orukeet``)."""
    return project_root() / "models" / "orukeet"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(
    path: str | Path,
    expected_sha256: str,
    expected_bytes: int | None = None,
    *,
    label: str | None = None,
) -> Path:
    """Verify a file's optional size and required SHA-256 digest."""
    file_path = Path(path)
    name = label or file_path.name
    if not file_path.is_file():
        raise FileNotFoundError(f"{name} not found: {file_path}")
    if expected_bytes is not None and file_path.stat().st_size != expected_bytes:
        actual = file_path.stat().st_size
        raise ValueError(
            f"{name} size mismatch: expected {expected_bytes} bytes, got {actual}"
        )
    actual_sha = sha256_file(file_path)
    if actual_sha != expected_sha256.lower():
        raise ValueError(
            f"{name} SHA-256 mismatch: expected {expected_sha256.lower()}, got {actual_sha}"
        )
    return file_path


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value.lower()))


def _safe_single_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value or value in (".", ".."):
        raise ValueError(f"manifest field {field!r} must be a non-empty name")
    if any(separator in value for separator in ("/", "\\", ":")):
        raise ValueError(f"manifest field {field!r} must not contain a path: {value!r}")
    return value


def _safe_relative_path(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"manifest field {field!r} must be a non-empty relative path")
    normalized = value.replace("\\", "/")
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ValueError(f"unsafe path in manifest {field!r}: {value!r}")
    if ":" in normalized:
        raise ValueError(f"unsafe path in manifest {field!r}: {value!r}")
    return pure.as_posix()


def validate_manifest(data: object) -> dict[str, Any]:
    """Validate the pinned ONNX manifest schema and required payload files."""
    if not isinstance(data, Mapping):
        raise ValueError("ONNX manifest must be a JSON object")
    manifest = dict(data)

    archive = _safe_single_name(manifest.get("archive"), "archive")
    if not archive.endswith((".tar.bz2", ".tar.gz", ".tgz")):
        raise ValueError(f"unsupported archive type: {archive!r}")
    manifest["archive"] = archive

    archive_bytes = manifest.get("archive_bytes")
    if isinstance(archive_bytes, bool) or not isinstance(archive_bytes, int) or archive_bytes <= 0:
        raise ValueError("manifest field 'archive_bytes' must be a positive integer")
    archive_sha = manifest.get("archive_sha256")
    if not _is_sha256(archive_sha):
        raise ValueError("manifest field 'archive_sha256' must be a SHA-256 digest")
    manifest["archive_sha256"] = str(archive_sha).lower()

    extract_dir = _safe_single_name(manifest.get("extract_dir"), "extract_dir")
    manifest["extract_dir"] = extract_dir

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("manifest field 'files' must be a non-empty list")
    seen: set[str] = set()
    normalized_files: list[dict[str, Any]] = []
    for index, entry in enumerate(files):
        if not isinstance(entry, Mapping):
            raise ValueError(f"manifest files[{index}] must be an object")
        relative = _safe_relative_path(entry.get("path"), f"files[{index}].path")
        if relative in seen:
            raise ValueError(f"duplicate manifest file path: {relative!r}")
        size = entry.get("bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"manifest files[{index}].bytes must be a non-negative integer")
        sha = entry.get("sha256")
        if not _is_sha256(sha):
            raise ValueError(f"manifest files[{index}].sha256 must be a SHA-256 digest")
        seen.add(relative)
        normalized_files.append(
            {"path": relative, "bytes": size, "sha256": str(sha).lower()}
        )
    manifest["files"] = normalized_files

    missing = [name for name in REQUIRED_MODEL_FILES if name not in seen]
    if missing:
        raise ValueError(f"manifest is missing required model files: {', '.join(missing)}")
    return manifest


def fetch_hub_file(
    relative_path: str,
    cache_dir: str | Path,
    *,
    local_files_only: bool = False,
) -> Path:
    """Download one file from the pinned Hugging Face revision into the cache."""
    from huggingface_hub import hf_hub_download

    local_dir = Path(cache_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    return Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=relative_path,
            revision=REVISION,
            local_dir=str(local_dir),
            local_files_only=local_files_only,
        )
    )


def download_manifest(
    cache_dir: str | Path, *, local_files_only: bool = False
) -> tuple[Path, dict[str, Any]]:
    path = fetch_hub_file(MANIFEST_PATH, cache_dir, local_files_only=local_files_only)
    verify_file(path, MANIFEST_SHA256, label="ONNX manifest")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid ONNX manifest JSON: {exc}") from exc
    return path, validate_manifest(raw)


def download_archive(
    manifest: Mapping[str, Any],
    cache_dir: str | Path,
    *,
    local_files_only: bool = False,
) -> Path:
    archive_name = _safe_single_name(manifest["archive"], "archive")
    path = fetch_hub_file(
        f"onnx/{archive_name}", cache_dir, local_files_only=local_files_only
    )
    verify_file(
        path,
        str(manifest["archive_sha256"]),
        int(manifest["archive_bytes"]),
        label="ONNX archive",
    )
    return path


def verify_extracted_model(directory: str | Path, manifest: Mapping[str, Any]) -> bool:
    """Return True only when every manifest file exists and matches size and SHA-256."""
    root = Path(directory)
    if not root.is_dir():
        return False
    try:
        resolved_root = root.resolve()
    except OSError:
        return False
    for entry in manifest["files"]:
        relative = _safe_relative_path(entry["path"], "files.path")
        path = root.joinpath(*PurePosixPath(relative).parts)
        try:
            if path.is_symlink() or not path.is_file():
                return False
            if not path.resolve().is_relative_to(resolved_root):
                return False
            if path.stat().st_size != entry["bytes"]:
                return False
            if sha256_file(path) != str(entry["sha256"]).lower():
                return False
        except OSError:
            return False
    return True


def _validate_archive_members(archive_path: Path) -> None:
    with tarfile.open(archive_path, "r:*") as bundle:
        for member in bundle.getmembers():
            name = member.name.replace("\\", "/")
            pure = PurePosixPath(name)
            if pure.is_absolute() or ".." in pure.parts or ":" in name:
                raise ValueError(f"unsafe archive member: {member.name!r}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"unsupported archive member: {member.name!r}")


def extract_archive(
    archive_path: str | Path,
    manifest: Mapping[str, Any],
    models_dir: str | Path,
) -> Path:
    """Safely extract the verified archive and return the verified model directory."""
    archive = Path(archive_path)
    destination_root = Path(models_dir)
    destination_root.mkdir(parents=True, exist_ok=True)
    _validate_archive_members(archive)

    staging = Path(
        tempfile.mkdtemp(prefix=".extract-", dir=str(destination_root))
    )
    try:
        with tarfile.open(archive, "r:*") as bundle:
            bundle.extractall(staging, filter="data")
        extracted_root = staging / manifest["extract_dir"]
        if not extracted_root.is_dir():
            raise ValueError(
                f"archive did not contain the expected directory {manifest['extract_dir']!r}"
            )
        if not verify_extracted_model(extracted_root, manifest):
            raise ValueError("extracted model files failed verification")

        destination = destination_root / manifest["extract_dir"]
        if destination.exists() or destination.is_symlink():
            if destination.is_dir() and not destination.is_symlink():
                shutil.rmtree(destination)
            else:
                destination.unlink()
        os.replace(extracted_root, destination)
        return destination
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def build_receipt(
    manifest: Mapping[str, Any],
    model_dir: str | Path,
) -> dict[str, Any]:
    directory = Path(model_dir).resolve()
    files = {
        entry["path"]: {"bytes": entry["bytes"], "sha256": entry["sha256"]}
        for entry in manifest["files"]
    }
    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "backend": MODEL_BACKEND,
        "device": "cpu",
        "model": {
            "id": REPO_ID,
            "revision": REVISION,
            "manifest_sha256": MANIFEST_SHA256,
            "archive": manifest["archive"],
            "archive_sha256": manifest["archive_sha256"],
            "archive_bytes": manifest["archive_bytes"],
            "directory": str(directory),
            "files": files,
            "verified": True,
        },
    }


def setup_model(
    cache_dir: str | Path | None = None,
    *,
    local_files_only: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Download, verify, extract (or reuse) the pinned Orukeet ONNX INT8 model."""
    emit = log or (lambda _message: None)
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    models_dir = cache
    models_dir.mkdir(parents=True, exist_ok=True)

    emit(f"Fetching pinned manifest {REPO_ID}@{REVISION}:{MANIFEST_PATH}")
    manifest_file, manifest = download_manifest(cache, local_files_only=local_files_only)
    emit(f"Verified manifest SHA-256: {manifest_file}")

    emit(f"Fetching pinned archive: {manifest['archive']}")
    archive_file = download_archive(
        manifest, cache, local_files_only=local_files_only
    )
    emit(
        f"Verified archive ({manifest['archive_bytes']} bytes, sha256 {manifest['archive_sha256']})"
    )

    model_dir = models_dir / manifest["extract_dir"]
    if verify_extracted_model(model_dir, manifest):
        emit(f"Reusing verified extracted model: {model_dir}")
    else:
        emit(f"Extracting {archive_file.name} into {models_dir}")
        model_dir = extract_archive(archive_file, manifest, models_dir)
        if not verify_extracted_model(model_dir, manifest):
            raise ValueError("extracted model failed verification")
        emit(f"Verified extracted model: {model_dir}")

    return build_receipt(manifest, model_dir)


def write_receipt(path: str | Path, receipt: Mapping[str, Any]) -> Path:
    """Atomically write an installation receipt as UTF-8 JSON."""
    output = Path(path)
    if output.parent and not output.parent.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    text = json.dumps(receipt, indent=2, ensure_ascii=False) + "\n"
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    return output


@dataclass(frozen=True)
class ModelPaths:
    directory: Path
    encoder: Path
    decoder: Path
    joiner: Path
    tokens: Path


def read_installation(path: str | Path) -> dict[str, Any]:
    """Read and validate an ``installation.json`` receipt."""
    receipt_path = Path(path)
    if not receipt_path.is_file():
        raise FileNotFoundError(
            f"installation receipt not found: {receipt_path}. Run `whistle setup --output {receipt_path}` first."
        )
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid installation receipt JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("installation receipt must be a JSON object")
    if data.get("schema_version", RECEIPT_SCHEMA_VERSION) != RECEIPT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported installation receipt schema: {data.get('schema_version')!r}"
        )
    backend = data.get("backend", MODEL_BACKEND)
    if backend != MODEL_BACKEND:
        raise ValueError(f"unsupported receipt backend: {backend!r}")
    model = data.get("model")
    if not isinstance(model, dict):
        raise ValueError("installation receipt is missing the 'model' object")
    return data


def model_paths(receipt: Mapping[str, Any]) -> ModelPaths:
    """Derive and validate model file paths from the receipt's model directory.

    Absolute ``directory`` values are used as-is; relative values are resolved
    against the project root.
    """
    model = receipt.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("installation receipt is missing the 'model' object")
    directory_value = model.get("directory")
    if not directory_value or not isinstance(directory_value, str):
        raise ValueError("installation receipt is missing the model 'directory'")
    directory = Path(directory_value).expanduser()
    if not directory.is_absolute():
        directory = project_root() / directory
    paths = ModelPaths(
        directory=directory,
        encoder=directory / "encoder.int8.onnx",
        decoder=directory / "decoder.int8.onnx",
        joiner=directory / "joiner.int8.onnx",
        tokens=directory / "tokens.txt",
    )
    if not paths.directory.is_dir():
        raise FileNotFoundError(f"model directory not found: {paths.directory}")
    missing = [
        str(path)
        for path in (paths.encoder, paths.decoder, paths.joiner, paths.tokens)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "installation receipt points at missing model files: " + ", ".join(missing)
        )
    return paths
