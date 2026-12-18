"""Local (user-compiled or user-supplied) driving models.

Local models live in an independent namespace ``local_<slug>`` and are described by
``<manager-root>/local_models.json``. Artifacts are stored next to downloaded model
artifacts (``<root>/<model_id>/<model_id>_driving_tinygrad.pkl``) so the existing
verification, selection and receipt paths can load them unchanged, while the signed
catalog manifest is never modified or weakened.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

LOCAL_PREFIX = "local_"
LOCAL_MANIFEST = "local_models.json"
MAX_LOCAL_MANIFEST = 1024 * 1024
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_SLUG = re.compile(r"[^a-z0-9]+")
_MODEL_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
SUPPORTED_LOCAL_VERSIONS = frozenset(f"v{version}" for version in range(8, 17))
SUPPORTED_LOCAL_KINDS = ("onnx", "mxr", "pkl")
MIGRAPHX_FORMAT = "migraphx_fused_v1"


def normalize_name(name: str) -> str:
  """Lowercase, filesystem/ID-safe slug (case-insensitive matching baseline)."""
  slug = _SLUG.sub("_", str(name).strip().lower()).strip("_")
  return slug[:64].rstrip("_")


def local_model_id(name: str) -> str:
  """Return the canonical ``local_<slug>`` id for a display name or user input."""
  raw = str(name).strip()
  if raw.lower().startswith(LOCAL_PREFIX):
    raw = raw[len(LOCAL_PREFIX):]
  slug = normalize_name(raw) or "model"
  mid = f"{LOCAL_PREFIX}{slug}"
  return mid[:69] if len(mid) > 69 else mid


def is_local_id(model_id: object) -> bool:
  return isinstance(model_id, str) and model_id.startswith(LOCAL_PREFIX)


def sha256_file(path: Path) -> str:
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def local_manifest_path(root: Path) -> Path:
  return Path(root) / LOCAL_MANIFEST


def _manifest_identity(root: Path) -> tuple:
  path = local_manifest_path(root)
  try:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
  except OSError:
    return ()


def local_manifest_identity(root: Path) -> tuple:
  return _manifest_identity(Path(root))


def _atomic_json(path: Path, value: dict) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
  try:
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
      json.dump(value, stream, indent=2, sort_keys=True)
      stream.write("\n")
    os.replace(tmp, path)
  except BaseException:
    try:
      os.unlink(tmp)
    except OSError:
      pass
    raise


def _read_manifest(root: Path) -> dict:
  path = local_manifest_path(root)
  if not path.is_file() or path.is_symlink():
    return {"schema_version": 1, "models": {}}
  if path.stat().st_size > MAX_LOCAL_MANIFEST:
    raise ValueError("Local model manifest is too large")
  data = json.loads(path.read_text(encoding="utf-8"))
  if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("models"), dict):
    raise ValueError("Invalid local model manifest")
  return data


def _valid_row(mid: str, row: object) -> bool:
  if not isinstance(row, dict) or not isinstance(mid, str) or not mid.startswith(LOCAL_PREFIX) or not _MODEL_ID.fullmatch(mid):
    return False
  if mid in ("local_",) or not isinstance(row.get("name"), str) or not row["name"].strip():
    return False
  if row.get("version") not in SUPPORTED_LOCAL_VERSIONS or type(row.get("uses_external_gpu", False)) is not bool:
    return False
  fmt = row.get("artifact_format")
  if fmt not in ("tinygrad_single_v1_arena", MIGRAPHX_FORMAT):
    return False
  if fmt == MIGRAPHX_FORMAT:
    filename = row.get("artifact_filename")
    if not isinstance(filename, str) or not filename.endswith(".mxr") or "/" in filename or "\\" in filename:
      return False
    res = row.get("camera_resolution")
    if (not isinstance(res, list) or len(res) != 2 or any(type(v) is not int or v <= 0 for v in res)):
      return False
    if row.get("artifact_chunk_count", 0) != 0:
      return False
  sha = row.get("artifact_sha256")
  size = row.get("artifact_size")
  chunks = row.get("artifact_chunk_count", 0)
  if not isinstance(sha, str) or not _SHA.fullmatch(sha) or type(size) is not int or size <= 0:
    return False
  if type(chunks) is not int or not 0 <= chunks <= 99:
    return False
  if row.get("source_kind", "onnx") not in SUPPORTED_LOCAL_KINDS:
    return False
  return True


def local_catalog(root: Path, *, base_ids: set[str] | None = None) -> dict[str, dict]:
  """Return validated local model rows (never shadowing official catalog ids)."""
  try:
    manifest = _read_manifest(root)
  except (OSError, ValueError, TypeError):
    return {}
  rows: dict[str, dict] = {}
  for mid, row in manifest["models"].items():
    if base_ids is not None and mid in base_ids:
      continue
    if _valid_row(mid, row):
      rows[mid] = dict(row)
  return rows


def resolve_local_id(root: Path, name: str) -> list[str]:
  """Case-insensitive lookup over local model ids and display names."""
  wanted = str(name).strip().lower()
  wanted_slug = normalize_name(wanted)
  matches = []
  for mid, row in local_catalog(root).items():
    if mid.lower() == wanted or normalize_name(mid[len(LOCAL_PREFIX):]) == wanted_slug or \
        normalize_name(row.get("name", "")) == wanted_slug:
      matches.append(mid)
  return sorted(set(matches))


def register_local_artifact(root: Path, artifact_path: Path, *, display_name: str, model_id: str | None = None,
                            version: str = "v16", source_kind: str = "onnx",
                            source_sha256: dict | None = None, uses_external_gpu: bool = False) -> dict:
  """Copy a compiled/inspected artifact into the model store and register it."""
  root = Path(root)
  artifact_path = Path(artifact_path)
  if not artifact_path.is_file() or artifact_path.is_symlink():
    raise ValueError("Local model artifact is missing")
  if version not in SUPPORTED_LOCAL_VERSIONS:
    raise ValueError(f"Unsupported local model behavior version: {version}")
  if source_kind not in SUPPORTED_LOCAL_KINDS:
    raise ValueError(f"Unsupported local model kind: {source_kind}")
  mid = local_model_id(model_id or display_name)
  if not _MODEL_ID.fullmatch(mid):
    raise ValueError("Invalid local model id")
  from openpilot.starpilot.models.catalog import BY_ID
  if mid in BY_ID:
    raise ValueError("Local model id collides with the official catalog")
  artifact_dir = root / mid
  artifact_dir.mkdir(parents=True, exist_ok=True)
  target = artifact_dir / f"{mid}_driving_tinygrad.pkl"
  fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(artifact_dir))
  os.close(fd)
  try:
    shutil.copyfile(artifact_path, tmp)
    os.replace(tmp, target)
  except BaseException:
    try:
      os.unlink(tmp)
    except OSError:
      pass
    raise
  digest = sha256_file(target)
  size = target.stat().st_size
  row = {
    "id": mid,
    "name": str(display_name).strip() or mid,
    "version": version,
    "uses_external_gpu": bool(uses_external_gpu),
    "artifact_sha256": digest,
    "artifact_size": size,
    "artifact_chunk_count": 0,
    "artifact_format": "tinygrad_single_v1_arena",
    "local": True,
    "removable": True,
    "source_kind": source_kind,
    "source_sha256": dict(source_sha256 or {}),
    "source_path": str(artifact_path),
    "created_at": int(time.time()),
  }
  manifest = _read_manifest(root)
  manifest["models"][mid] = row
  _atomic_json(local_manifest_path(root), manifest)
  return row


def load_mxr_sidecar(mxr_path: Path) -> dict:
  """Read and validate the metadata sidecar written next to a fused MIGraphX artifact."""
  sidecar = Path(mxr_path).with_name(Path(mxr_path).name + ".json")
  if sidecar.is_symlink() or not sidecar.is_file():
    raise ValueError(f"MIGraphX sidecar is missing: {sidecar}")
  try:
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
  except (OSError, ValueError) as error:
    raise ValueError(f"Invalid MIGraphX sidecar: {sidecar}") from error
  if (not isinstance(meta, dict) or not isinstance(meta.get("input_shapes"), dict) or
      not isinstance(meta.get("output_slices"), dict) or type(meta.get("frame_skip")) is not int or meta["frame_skip"] <= 0):
    raise ValueError(f"Invalid MIGraphX sidecar metadata: {sidecar}")
  return meta


def infer_mxr_version(meta: dict) -> str:
  """Infer the catalog behavior version from the fused graph sidecar metadata.

  New stateful supercombos (ch3 / SupercomboWithHistory) carry state_* history queues and are
  v16; older action-head supercombos are v15; pre-action models are v8.
  """
  shapes = meta.get("input_shapes", {})
  if any(name in shapes for name in ("state_feat_q", "state_img_q", "state_desire_q")):
    return "v16"
  return "v15" if "action" in meta.get("output_slices", {}) else "v8"


def register_local_mxr_artifact(root: Path, mxr_path: Path, *, display_name: str, model_id: str | None = None,
                                version: str | None = None, source_kind: str = "mxr",
                                source_sha256: dict | None = None, uses_external_gpu: bool = False) -> dict:
  """Copy a compiled fused MIGraphX artifact (+ .json sidecar) into the model store and register it."""
  root = Path(root)
  mxr_path = Path(mxr_path)
  if mxr_path.is_symlink() or not mxr_path.is_file() or not mxr_path.name.endswith(".mxr"):
    raise ValueError("Local MIGraphX artifact is missing")
  meta = load_mxr_sidecar(mxr_path)
  version = version or infer_mxr_version(meta)
  if version not in SUPPORTED_LOCAL_VERSIONS:
    raise ValueError(f"Unsupported local model behavior version: {version}")
  if source_kind not in SUPPORTED_LOCAL_KINDS:
    raise ValueError(f"Unsupported local model kind: {source_kind}")
  camera = meta.get("camera_resolution") or [1920, 1080]
  if not isinstance(camera, list) or len(camera) != 2 or any(type(v) is not int or v <= 0 for v in camera):
    raise ValueError("Invalid MIGraphX camera resolution metadata")
  mid = local_model_id(model_id or display_name)
  if not _MODEL_ID.fullmatch(mid):
    raise ValueError("Invalid local model id")
  from openpilot.starpilot.models.catalog import BY_ID
  if mid in BY_ID:
    raise ValueError("Local model id collides with the official catalog")
  artifact_dir = root / mid
  artifact_dir.mkdir(parents=True, exist_ok=True)
  target = artifact_dir / f"{mid}_driving_migraphx_{camera[0]}x{camera[1]}.mxr"
  sidecar_src = mxr_path.with_name(mxr_path.name + ".json")
  sidecar_dst = target.with_name(target.name + ".json")
  for src, dst in ((mxr_path, target), (sidecar_src, sidecar_dst)):
    fd, tmp = tempfile.mkstemp(prefix=f".{dst.name}.", dir=str(artifact_dir))
    os.close(fd)
    try:
      shutil.copyfile(src, tmp)
      os.replace(tmp, dst)
    except BaseException:
      try:
        os.unlink(tmp)
      except OSError:
        pass
      raise
  digest = sha256_file(target)
  size = target.stat().st_size
  row = {
    "id": mid,
    "name": str(display_name).strip() or mid,
    "version": version,
    "uses_external_gpu": bool(uses_external_gpu),
    "artifact_sha256": digest,
    "artifact_size": size,
    "artifact_chunk_count": 0,
    "artifact_format": MIGRAPHX_FORMAT,
    "artifact_filename": target.name,
    "camera_resolution": [int(camera[0]), int(camera[1])],
    "sidecar_sha256": sha256_file(sidecar_dst),
    "sidecar_size": sidecar_dst.stat().st_size,
    "frame_skip": int(meta["frame_skip"]),
    "local": True,
    "removable": True,
    "source_kind": source_kind,
    "source_sha256": dict(source_sha256 or {}),
    "source_path": str(mxr_path),
    "created_at": int(time.time()),
  }
  manifest = _read_manifest(root)
  manifest["models"][mid] = row
  _atomic_json(local_manifest_path(root), manifest)
  return row


def remove_local_model(root: Path, model_id: str) -> bool:
  root = Path(root)
  manifest = _read_manifest(root)
  row = manifest["models"].pop(model_id, None)
  if row is None:
    return False
  _atomic_json(local_manifest_path(root), manifest)
  target_dir = root / model_id
  if target_dir.exists() and target_dir.is_dir():
    shutil.rmtree(target_dir, ignore_errors=True)
  return True
