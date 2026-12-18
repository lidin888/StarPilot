"""Versioned model downloads and next-start Small/Chestnut selections."""

from __future__ import annotations

from contextlib import contextmanager
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import random
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from urllib.request import urlopen

from openpilot.starpilot.models import onnx_sources
from openpilot.starpilot.models.chronos_plan import CHRONOS_FORMAT, CHRONOS_RELEASES, ROAD_CONTEXT_FORMAT, WARP_PART_SIZES
from openpilot.starpilot.models.catalog import (
  ARTIFACT_ABI, BUNDLED_CURRENT, BY_ID, CATALOG_PATH, COMPILER_REVISION, DEFAULT_SMALL, DEFAULT_SMALL_SHA256,
  DEFAULT_SMALL_SIZE, GENERATION, MANIFEST_VERSION, RETIRED_CRUMBLY_SHA256, _document_identity, model_entries,
)

RESOURCE_URL = "https://huggingface.co/buckets/StarPilot-Driving/StarPilot-Resources/resolve"
from openpilot.common.hardware import PC
from openpilot.starpilot.storage import starpilot_storage_root

# PC(AMD/CL) 无法运行远端目录里的 QCOM 预编译模型；在线模型目录默认打开，
# 但 PC 上的在线模型统一走 ONNX 源文件下载 + 本地 MIGraphX 编译（不下载设备侧预编译产物）。
# 设 SP_DISABLE_ONLINE_MODELS=1 可在 PC 上临时关闭在线模型目录。
ONLINE_MODELS_DISABLED = PC and os.environ.get("SP_DISABLE_ONLINE_MODELS", "").strip().lower() in {"1", "true", "yes", "on"}
ONNX_SOURCES_ENABLED = PC
MIGRAPHX_FORMAT = "migraphx_fused_v1"

_HOST_MODELS = os.environ.get("STARPILOT_MODEL_DIR", "") if PC else ""
ROOT = (Path(_HOST_MODELS) if _HOST_MODELS else starpilot_storage_root() / "models" if PC else Path("/data/models")) / GENERATION
MAX_MANIFEST = 2 * 1024 * 1024
MAX_ARTIFACT = 2 * 1024 * 1024 * 1024
MODEL_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
SUPPORTED_VERSIONS = {f"v{version}" for version in range(8, 17)}
SHA = re.compile(r"[0-9a-f]{64}\Z")
# The catalog only refreshes from a Models view, so a cache written by the previous build must keep loading offline after an update.
CACHED_MANIFEST_VERSIONS = (MANIFEST_VERSION - 2, MANIFEST_VERSION - 1, MANIFEST_VERSION)
SHIPPED_MODELS = Path(__file__).resolve().parents[2] / "selfdrive/modeld/models"
DOM_CATALOG_PATH = Path(__file__).with_name("catalog-dom-v25.json")
DOM_CATALOG_SHA256 = "363dd6d29182186bdaf6a32f0cd6f0bbf7d7720ee77cfd1538e3b82b874d2821"
MODEL_RUNNER_REVISION = 2
RUNTIME_ARTIFACT_KEYS = {"min_runner_revision", "artifact_format", "artifact_sha256", "artifact_size",
                         "artifact_chunk_count", "conversion_provenance", "validation"}


FAILURE_SHOWN_SECONDS = 600


class ModelError(ValueError):
  pass


class ModelDownloadOffroadError(ModelError):
  pass


def read_json(path: Path, limit: int = MAX_MANIFEST) -> dict:
  with path.open("rb") as stream:
    raw = stream.read(limit + 1)
  if len(raw) > limit:
    raise ModelError("Model document is too large")
  data = json.loads(raw)
  if not isinstance(data, dict):
    raise ModelError("Invalid model document")
  return data


def atomic_json(path: Path, value: dict) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  fd, name = tempfile.mkstemp(prefix=".model-", dir=path.parent)
  try:
    with os.fdopen(fd, "w") as out:
      json.dump(value, out, ensure_ascii=False, allow_nan=False, sort_keys=True)
      out.flush()
      os.fsync(out.fileno())
    os.replace(name, path)
  finally:
    Path(name).unlink(missing_ok=True)


@contextmanager
def state_lock(root: Path):
  root.mkdir(parents=True, exist_ok=True)
  with (root / ".state.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    yield


def validate_manifest(data: object, *, online: bool = False) -> dict[str, dict]:
  if (not isinstance(data, dict) or data.get("generation") != GENERATION or data.get("compiler_revision") != COMPILER_REVISION or
      data.get("artifact_abi") != ARTIFACT_ABI or not isinstance(data.get("models"), list) or
      data.get("manifest_version") not in ((MANIFEST_VERSION,) if online else (None, *CACHED_MANIFEST_VERSIONS))):
    raise ModelError("The model catalog targets a different runtime")
  chronos_versions = (MANIFEST_VERSION,) if online else CACHED_MANIFEST_VERSIONS
  rows = {}
  for entry in data["models"]:
    if not isinstance(entry, dict):
      raise ModelError("Invalid model entry")
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id) or model_id == BUNDLED_CURRENT or model_id in rows:
      raise ModelError("Unknown or duplicate model")
    name = entry.get("name")
    if (not isinstance(name, str) or not name.strip() or len(name) > 128 or
        any(ord(char) < 32 or ord(char) == 127 for char in name) or
        not isinstance(entry.get("version"), str) or entry["version"] not in SUPPORTED_VERSIONS or type(entry.get("uses_external_gpu", False)) is not bool):
      raise ModelError("Invalid model identity or behavior")
    for key in ("series", "released"):
      if key in entry and (not isinstance(entry[key], str) or len(entry[key]) > 128 or
                           any(ord(char) < 32 for char in entry[key])):
        raise ModelError("Invalid model display metadata")
    for key in ("community_favorite", "model_lab_eligible"):
      if key in entry and type(entry[key]) is not bool:
        raise ModelError("Invalid model capability metadata")
    known = BY_ID.get(model_id)
    if known is not None and (entry["version"] != known.version or
                              entry.get("uses_external_gpu", False) != known.uses_external_gpu):
      raise ModelError("Model behavior or hardware changed")
    variants = entry.get("accelerator_artifacts", {})
    if not isinstance(variants, dict) or set(variants) - {"amd"}:
      raise ModelError("Unknown model accelerator")
    amd = variants.get("amd")
    if amd is not None and (not isinstance(amd, dict) or entry.get("uses_external_gpu", False) or
                            entry.get("model_lab_eligible") is not True or amd.get("execution_device") != "AMD" or
                            amd.get("compiler_revision") != COMPILER_REVISION):
      raise ModelError("Invalid laboratory artifact hardware or runtime")
    runtime_artifacts = entry.get("runtime_artifacts", [])
    if not isinstance(runtime_artifacts, list):
      raise ModelError("Invalid runtime artifacts")
    revisions = set()
    for artifact in runtime_artifacts:
      if (not isinstance(artifact, dict) or set(artifact) - RUNTIME_ARTIFACT_KEYS or
          set(artifact) & {"artifact_format", "artifact_sha256", "artifact_size", "artifact_chunk_count"} !=
          {"artifact_format", "artifact_sha256", "artifact_size", "artifact_chunk_count"} or
          type(artifact.get("min_runner_revision")) is not int or artifact["min_runner_revision"] < 2 or
          artifact["min_runner_revision"] in revisions):
        raise ModelError("Invalid runtime artifact variant")
      revisions.add(artifact["min_runner_revision"])
    for artifact in (entry, *variants.values(), *runtime_artifacts):
      if "artifact_sha256" not in artifact:
        continue
      size, chunks = artifact.get("artifact_size"), artifact.get("artifact_chunk_count")
      release = CHRONOS_RELEASES.get(model_id)
      chronos = (release is not None and data.get("manifest_version") in chronos_versions and
                 artifact is entry and not variants and not runtime_artifacts and
                 entry.get("version") == "v16" and not entry.get("uses_external_gpu") and
                 not entry.get("model_lab_eligible") and artifact["artifact_sha256"] == release.sha256 and
                 size == release.size and chunks == release.chunk_count and artifact.get("artifact_format") == CHRONOS_FORMAT)
      road_context = (release is None and known is None and artifact is entry and not variants and not runtime_artifacts and
                      data.get("manifest_version") in range(29, MANIFEST_VERSION + 1) and entry["version"] == "v16" and
                      not entry.get("uses_external_gpu") and not entry.get("model_lab_eligible") and
                      artifact.get("artifact_format") == ROAD_CONTEXT_FORMAT and type(size) is int and
                      sum(WARP_PART_SIZES) < size <= sum(WARP_PART_SIZES) + 512 * 1024**2)
      if (not isinstance(artifact["artifact_sha256"], str) or not SHA.fullmatch(artifact["artifact_sha256"]) or
          type(size) is not int or not 0 < size <= MAX_ARTIFACT or type(chunks) is not int or not 0 <= chunks <= 99 or
          (not (chronos or road_context) and (release is not None or artifact.get("artifact_format") != ARTIFACT_ABI))):
        raise ModelError("Invalid compiled artifact metadata")
    row = dict(entry)
    compatible = [artifact for artifact in runtime_artifacts if artifact["min_runner_revision"] <= MODEL_RUNNER_REVISION]
    if compatible:
      selected = max(compatible, key=lambda artifact: artifact["min_runner_revision"])
      row.update({key: value for key, value in selected.items() if key != "min_runner_revision"})
    if known is None and "artifact_sha256" not in row:
      raise ModelError("New models require a compatible compiled artifact")
    rows[model_id] = row
  return rows


def dom_laboratory_catalog() -> dict[str, dict]:
  # This is the authenticated original Dom publication, not a rebuilt v26 bank.
  if DOM_CATALOG_PATH.is_symlink() or not DOM_CATALOG_PATH.is_file():
    raise ModelError('Missing original Dom laboratory catalog')
  raw = DOM_CATALOG_PATH.read_bytes()
  if len(raw) > MAX_MANIFEST or hashlib.sha256(raw).hexdigest() != DOM_CATALOG_SHA256:
    raise ModelError('Original Dom laboratory catalog changed')
  document = json.loads(raw)
  if not isinstance(document, dict) or not isinstance(document.get('models'), list):
    raise ModelError('Invalid original Dom catalog')
  rows = {}
  seen = set()
  for row in document['models']:
    if not isinstance(row, dict):
      raise ModelError('Invalid original Dom row')
    mid = row.get('id')
    if not isinstance(mid, str) or not MODEL_ID.fullmatch(mid) or mid in seen:
      raise ModelError('Duplicate or invalid original Dom identity')
    seen.add(mid)
    artifact = row.get('accelerator_artifacts', {}).get('chestnut')
    if artifact is None:
      continue
    known = BY_ID.get(mid)
    if (known is None or known.uses_external_gpu or row.get('model_size') != 'small' or
        row.get('model_lab_eligible') is not True or row.get('version') != known.version or
        not isinstance(artifact, dict) or artifact.get('execution_device') != 'AMD' or
        artifact.get('artifact_format') != 'tinygrad_single_v1' or
        artifact.get('artifact_filename') != f'{mid}_driving_chestnut_tinygrad.pkl' or
        'compiler_revision' in artifact or not isinstance(artifact.get('artifact_sha256'), str) or
        not SHA.fullmatch(artifact['artifact_sha256']) or type(artifact.get('artifact_size')) is not int or
        not 0 < artifact['artifact_size'] <= MAX_ARTIFACT or type(artifact.get('artifact_chunk_count')) is not int or
        not 0 <= artifact['artifact_chunk_count'] <= 99):
      raise ModelError('Invalid original Dom AMD Small artifact')
    rows[mid] = {**artifact, 'artifact_format': 'dom_v25_protocol5', 'source_format': 'tinygrad_single_v1',
                 'source_compiler_revision': None, 'target_runtime_revision': COMPILER_REVISION,
                 'source_manifest_sha256': DOM_CATALOG_SHA256, '_generation': 'v25',
                 '_runtime_family': 'legacy9d', '_source_contract': 'dom_v25_protocol5'}
  return rows



def _catalog_identity(root: Path) -> tuple:
  from openpilot.starpilot.models.local_models import local_manifest_identity
  return (_document_identity(CATALOG_PATH), _document_identity(root / "catalog.json"),
          _document_identity(DOM_CATALOG_PATH), local_manifest_identity(root), ONLINE_MODELS_DISABLED)


@lru_cache(maxsize=8)
def _cached_catalog(root: Path, identity: tuple) -> dict[str, dict]:
  base = validate_manifest(read_json(CATALOG_PATH))
  try:
    base.update(validate_manifest(read_json(root / "catalog.json")))
  except (OSError, ValueError, TypeError):
    pass
  base[DEFAULT_SMALL]["name"] = BY_ID[DEFAULT_SMALL].name
  for mid, artifact in dom_laboratory_catalog().items():
    if mid in base and 'amd' not in base[mid].get('accelerator_artifacts', {}):
      base[mid] = {**base[mid], 'model_lab_eligible': True,
                   'accelerator_artifacts': {**base[mid].get('accelerator_artifacts', {}), 'amd': artifact}}
  # Local models live in an independent namespace and never shadow official entries.
  from openpilot.starpilot.models.local_models import local_catalog
  if ONLINE_MODELS_DISABLED:
    # PC 上远端 manifest 是设备侧预编译产物，只保留内置模型，本地模型在下面另行并入。
    base = {mid: row for mid, row in base.items() if mid in (DEFAULT_SMALL, BUNDLED_CURRENT)}
  base.update(local_catalog(root, base_ids=set(base)))
  return base


def catalog(root: Path = ROOT) -> dict[str, dict]:
  # Parsing and validating the manifests takes hundreds of milliseconds; the snapshot
  # path asks for the catalog once per model entry, so cache until a catalog file changes.
  root = Path(root)
  return {mid: dict(row) for mid, row in _cached_catalog(root, _catalog_identity(root)).items()}


def preferences(root: Path = ROOT) -> dict:
  default = {"small": DEFAULT_SMALL, "big": "", "userFavorites": [], "sortMode": "name",
             "randomizer": False, "blacklistedModels": []}
  try:
    saved = read_json(root / "preferences.json", 16384)
    entries = model_entries(root)
    for profile in ("small", "big"):
      mid = saved.get(profile)
      if isinstance(mid, str) and (mid == BUNDLED_CURRENT or (profile == "big" and mid == "") or (
          mid in entries and entries[mid].uses_external_gpu == (profile == "big"))):
        default[profile] = (DEFAULT_SMALL if profile == "small" else "") if mid == BUNDLED_CURRENT else mid
    for key in ("userFavorites", "blacklistedModels"):
      if isinstance(saved.get(key), list):
        default[key] = list(dict.fromkeys(x for x in saved[key] if isinstance(x, str) and x in entries))
    if type(saved.get("randomizer")) is bool:
      default["randomizer"] = saved["randomizer"]
    if saved.get("sortMode") in ("name", "date", "date_oldest", "community", "series", "favorites", "released"):
      default["sortMode"] = saved["sortMode"]
  except (OSError, ValueError, TypeError):
    pass
  return default


def artifact_path(model_id: str, root: Path = ROOT, variant: str = "standard") -> Path:
  entries = model_entries(root)
  if not isinstance(model_id, str) or model_id not in entries or model_id == BUNDLED_CURRENT:
    raise ModelError("Unknown downloadable model")
  if variant not in ("standard", "amd") or (variant == "amd" and entries[model_id].uses_external_gpu):
    raise ModelError("Unknown model artifact variant")
  row = catalog(root).get(model_id, {})
  if row.get("artifact_format") == MIGRAPHX_FORMAT:
    filename = row.get("artifact_filename")
    if variant != "standard" or not isinstance(filename, str) or not filename.endswith(".mxr") or "/" in filename or "\\" in filename:
      raise ModelError("Invalid MIGraphX artifact")
    return root / model_id / filename
  if variant == 'amd':
    artifact = artifact_entry(model_id, catalog(root), variant)
    if artifact.get('_source_contract') == 'dom_v25_protocol5':
      return root / 'dom-v25' / model_id / artifact['artifact_filename']
  suffix = "amd_" if variant == "amd" else ""
  return root / model_id / f"{model_id}_driving_{suffix}tinygrad.pkl"


def artifact_entry(model_id: str, entries: dict[str, dict], variant: str = "standard") -> dict:
  row = entries.get(model_id, {})
  if variant == "standard":
    return row
  if variant == "amd" and not row.get("uses_external_gpu") and row.get("model_lab_eligible") is True:
    return row.get("accelerator_artifacts", {}).get("amd", {})
  return {}


def verified_artifact(model_id: str, entries: dict[str, dict], root: Path = ROOT, variant: str = "standard") -> Path | None:
  row = artifact_entry(model_id, entries, variant)
  if "artifact_sha256" not in row:
    return None
  path = artifact_path(model_id, root, variant)
  try:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != row["artifact_size"]:
      return None
    with path.open("rb") as stream:
      digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != row["artifact_sha256"]:
      return None
    if row.get("artifact_format") == MIGRAPHX_FORMAT:
      sidecar = path.with_name(path.name + ".json")
      if sidecar.is_symlink() or not sidecar.is_file():
        return None
      if row.get("sidecar_sha256"):
        with sidecar.open("rb") as stream:
          sidecar_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if sidecar.stat().st_size != row.get("sidecar_size") or sidecar_digest != row["sidecar_sha256"]:
          return None
    return path
  except OSError:
    return None


def onnx_sha256(row: dict) -> str | None:
  """The ONNX a big model was built from, by the hash the catalog gives it: what Jetlink runs. None without one."""
  digests = row.get("source_sha256")
  if not isinstance(digests, dict) or len(digests) != 1:
    return None
  digest = next(iter(digests.values()))
  return digest if isinstance(digest, str) and SHA.fullmatch(digest) else None


def jetlink_active_big(entries: dict[str, dict], pick: dict | None) -> tuple[str, str]:
  """Active Big while Jetlink runs the big model: the model whose ONNX Jetlink was told to run, and what none
  means, the Jetlink app's choice, named when it is one StarPilot does not list."""
  sha = pick["sha256"] if pick else None
  mid = next((mid for mid, row in entries.items() if row.get("uses_external_gpu") and onnx_sha256(row) == sha), "") if sha else ""
  name = pick.get("displayName") if pick and not mid else None
  return mid, f"{name} · from the Jetlink app" if isinstance(name, str) and name else "Jetlink app's choice"


def shipped_mxr_default() -> Path | None:
  """PC uses the fused MIGraphX graph built from the tracked ONNX source."""
  mxr = SHIPPED_MODELS / f"{DEFAULT_SMALL}_driving_migraphx_1920x1080.mxr"
  sidecar = mxr.with_name(mxr.name + ".json")
  try:
    if mxr.is_file() and not mxr.is_symlink() and mxr.stat().st_size > 0 and sidecar.is_file() and not sidecar.is_symlink():
      return mxr
  except OSError:
    pass
  return None


def shipped_default() -> Path | None:
  if PC:
    return shipped_mxr_default()
  from openpilot.common.file_chunker import materialize_file_chunked

  try:
    path = materialize_file_chunked(SHIPPED_MODELS / f"{DEFAULT_SMALL}_driving_tinygrad.pkl",
                                    expected_sha256=DEFAULT_SMALL_SHA256)
    return path if path.stat().st_size == DEFAULT_SMALL_SIZE else None
  except (OSError, ValueError, TypeError, KeyError):
    return None


@dataclass(frozen=True)
class RuntimeSelection:
  small_id: str = BUNDLED_CURRENT
  small_path: Path | None = None
  small_version: str = "current"
  big_id: str = BUNDLED_CURRENT
  big_path: Path | None = None
  big_version: str = "current"
  allow_big: bool = True
  small_sha256: str | None = None
  big_sha256: str | None = None


def requested_runtime_id(chestnut_available: bool, *, root: Path = ROOT) -> str:
  prefs = preferences(root)
  return prefs["big"] if chestnut_available and prefs["big"] else prefs["small"]


def randomize_next_start(chestnut_available: bool, *, root: Path = ROOT, chooser=random.choice) -> dict:
  with state_lock(root):
    prefs = preferences(root)
    if not prefs["randomizer"]:
      return prefs
    profile = "big" if chestnut_available and prefs["big"] else "small"
    entries = catalog(root)
    blocked = set(prefs["blacklistedModels"])
    choices = [mid for mid in entries if mid not in blocked and
               entries[mid].get("uses_external_gpu", False) == (profile == "big") and verified_artifact(mid, entries, root) is not None]
    if profile == "small" and DEFAULT_SMALL not in blocked and DEFAULT_SMALL not in choices and shipped_default() is not None:
      choices.append(DEFAULT_SMALL)
    alternatives = [mid for mid in choices if mid != prefs[profile]]
    prefs[profile] = chooser(alternatives or choices) if choices else ("" if profile == "big" else DEFAULT_SMALL)
    atomic_json(root / "preferences.json", prefs)
    return prefs


def resolve_runtime(chestnut_available: bool, *, root: Path = ROOT, randomize: bool = False) -> RuntimeSelection:
  prefs = randomize_next_start(chestnut_available, root=root) if randomize else preferences(root)
  entries = catalog(root)
  small, big = prefs["small"], prefs["big"]
  # An older cached catalog and download must not take precedence over the
  # bundled rebuild of the same Crumbly model.
  retired_crumbly = small == DEFAULT_SMALL and entries[small].get("artifact_sha256") in RETIRED_CRUMBLY_SHA256
  small_path = None if retired_crumbly else verified_artifact(small, entries, root)
  shipped = small == DEFAULT_SMALL and small_path is None
  if shipped:
    small_path = shipped_default()
  if small_path is None:
    small = DEFAULT_SMALL
    shipped = True
    small_path = shipped_default()
  if small_path is None:
    raise ModelError("Shipped Scarab is missing or corrupt; reinstall the validated model package")
  big_path = verified_artifact(big, entries, root) if big not in ("", BUNDLED_CURRENT) and chestnut_available else None
  allow_big = chestnut_available and big_path is not None
  expected_small_sha256 = None
  if small_path is not None:
    if shipped and small_path.suffix == ".mxr":
      with small_path.open("rb") as stream:
        expected_small_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    else:
      expected_small_sha256 = DEFAULT_SMALL_SHA256 if shipped else entries[small]["artifact_sha256"]
  return RuntimeSelection(small, small_path, entries[small]["version"], big, big_path,
                          entries[big]["version"] if big in entries else "current", allow_big,
                          expected_small_sha256,
                          entries[big]["artifact_sha256"] if big_path is not None else None)


class ModelManager:
  def __init__(self, *, root: Path = ROOT, parked: Callable[[], bool] | None = None,
               download_allowed: Callable[[], bool] | None = None, gpu_present: Callable[[], bool] | None = None,
               opener=urlopen, jetlink=None, refresh_catalog: bool = False):
    self.root, self.opener = root, opener
    self.refresh_catalog = refresh_catalog
    self.last_refresh_attempt: float | None = None
    self.jetlink = jetlink
    self.parked = parked or (lambda: False)
    self.download_allowed = download_allowed
    if gpu_present is None:
      from openpilot.selfdrive.modeld.helpers import chestnut_present
      gpu_present = chestnut_present
    self.gpu_present = gpu_present
    self.lock = threading.RLock()
    self.cancelled = threading.Event()
    self.worker: threading.Thread | None = None
    self.progress = ""
    self.downloading = ""
    self.download_all = False
    self.job_id = ""
    self.checked: dict[str, tuple[tuple, bool]] = {}
    self.snapshot_checked: dict[str, tuple[tuple, bool]] = {}
    self.verify_queue: deque[tuple[str, dict, tuple, str]] = deque()
    self.verifying: dict[str, tuple] = {}
    self.verify_worker: threading.Thread | None = None
    self.verify_closed = False
    self.onnx_thread: threading.Thread | None = None
    self.onnx_refresh_thread: threading.Thread | None = None
    self.onnx_refreshing = False
    self.onnx_refresh_error = ""
    self._onnx_refresh_requested_at = 0.0

  def _onnx_job_busy(self) -> bool:
    return self.onnx_thread is not None and self.onnx_thread.is_alive()

  def _read_onnx_job(self) -> dict:
    job = onnx_sources.read_job(self.root)
    if job is None:
      return {"schemaVersion": 1, "jobId": "", "operation": "", "model": "", "state": "idle",
              "progress": "", "detail": {}, "startedAt": 0, "finishedAt": 0, "error": ""}
    if job.get("state") == "running" and not self._onnx_job_busy():
      job = {**job, "state": "interrupted", "progress": "Previous ONNX job was interrupted",
             "error": "Previous ONNX job was interrupted"}
      try:
        onnx_sources.write_job(self.root, job)
      except OSError:
        pass
    return job

  def _onnx_opener(self):
    # Injected test/custom openers keep working; default urlopen is replaced by
    # the proxy-aware opener so downloading works without shell proxy exports.
    return self.opener if self.opener is not urlopen else onnx_sources.open_url

  @staticmethod
  def _pc_onnx_unavailable_reason(model_id: str, inventory: dict | None) -> str:
    src = onnx_sources.load_source_map().get(model_id)
    source_id = src.get("source_id") if isinstance(src, dict) and isinstance(src.get("source_id"), str) else model_id
    files = list(((inventory or {}).get("sources") or {}).get(source_id, []))
    if isinstance(src, dict) and (src.get("input_format") or "supercombo") != "supercombo":
      return "PC supports single-file supercombo ONNX only (split model)"
    if files:
      roles = {onnx_sources._role_for(str(item.get("name", ""))) for item in files if isinstance(item, dict)}
      if "supercombo" not in roles:
        return "PC supports single-file supercombo ONNX only (split model)"
    if inventory is None:
      return "Refresh the online model list to check the ONNX source"
    return "ONNX source is not archived online"

  def _onnx_refresh_worker(self, inventory: bool = True) -> None:
    error_text = ""
    if inventory:
      try:
        onnx_sources.refresh_inventory(self.root, opener=self._onnx_opener())
      except Exception as error:
        error_text = str(error)[:300]
    if self.refresh_catalog and not ONLINE_MODELS_DISABLED and not error_text:
      # PC 上更新在线模型目录（远端 model_names manifest）；刷新 ONNX 清单时顺带更新。
      try:
        self._refresh()
      except Exception as error:
        logging.warning("Could not refresh online model catalog: %s", error)
        error_text = str(error)[:300]
      else:
        try:
          # 按 PKL 重建脚本的 ref/source_url 关系补查上游 comma 仓库归档的 ONNX 源。
          onnx_sources.refresh_upstream_index(self.root, opener=self._onnx_opener(), force=inventory)
        except Exception as error:
          logging.warning("Could not refresh upstream ONNX index: %s", error)
    self.onnx_refresh_error = error_text
    self.onnx_refreshing = False

  def _start_onnx_refresh(self, *, force: bool = False, inventory: bool = True) -> bool:
    if not ONNX_SOURCES_ENABLED or self.onnx_refreshing:
      return False
    if self.onnx_refresh_thread is not None and self.onnx_refresh_thread.is_alive():
      return False
    if not force:
      if inventory:
        cached = onnx_sources.load_inventory(self.root)
        if onnx_sources.inventory_fresh(cached):
          return False
      now = time.monotonic()
      if now - self._onnx_refresh_requested_at < 30:
        return False
      self._onnx_refresh_requested_at = now
    self.onnx_refreshing = True
    self.onnx_refresh_error = ""
    self.onnx_refresh_thread = threading.Thread(target=self._onnx_refresh_worker, args=(inventory,),
                                               name="onnx-inventory-refresh", daemon=True)
    self.onnx_refresh_thread.start()
    return True

  def _refresh_onnx_if_needed(self) -> None:
    if ONNX_SOURCES_ENABLED and self.refresh_catalog:
      self._start_onnx_refresh(force=False)

  def _load_onnx_entry(self, model_id: str) -> dict:
    inventory = onnx_sources.load_inventory(self.root)
    if inventory is None:
      raise ModelError("Refresh the online ONNX list first")
    from openpilot.starpilot.models.local_models import local_catalog
    local_rows = local_catalog(self.root, base_ids=set(catalog(self.root)))
    entries = {entry["id"]: entry for entry in onnx_sources.build_entries(self.root, inventory=inventory, local_rows=local_rows)}
    entry = entries.get(model_id)
    if entry is None:
      raise ModelError("Unknown ONNX model")
    return entry

  def _start_onnx_job(self, operation: str, model_id: str, entry: dict) -> None:
    job = onnx_sources.make_job(operation, model_id)
    if operation == "download":
      job["progress"] = f"{entry['name']}: 0%"
      job["detail"] = {"phase": "downloading", "received": 0, "total": int(entry.get("size") or 0), "rate": 0}
    onnx_sources.write_job(self.root, job)

    def publish() -> None:
      onnx_sources.write_job(self.root, job)

    def worker() -> None:
      try:
        if operation == "download":
          last = [0.0, -1]

          def download_progress(detail: dict) -> None:
            received, total = int(detail.get("received") or 0), int(detail.get("total") or 0)
            percent = received * 100 // total if total else 0
            now = time.monotonic()
            if now - last[0] < 0.5 and percent == last[1]:
              return
            last[0], last[1] = now, percent
            rate = int(detail.get("rate") or 0)
            job["detail"] = {**detail, "phase": detail.get("phase", "downloading")}
            speed = onnx_sources.format_rate(rate)
            job["progress"] = (f"{entry['name']}: {percent}% · {speed}" if total and speed else
                               f"{entry['name']}: {percent}%" if total else "Downloading ONNX")
            publish()

          onnx_sources.download_source(self.root, entry, opener=self._onnx_opener(), on_progress=download_progress)
          job["progress"] = "ONNX downloaded"
        else:
          def compile_progress(detail: dict) -> None:
            job["detail"] = dict(detail)
            job["progress"] = f"Compiling {entry['name']} ({detail.get('backend', '')})"
            publish()

          onnx_sources.compile_source(self.root, model_id, on_progress=compile_progress)
          job["progress"] = "ONNX compiled"
        job["state"] = "completed"
        job["finishedAt"] = time.time()
      except Exception as error:
        job["state"] = "failed"
        job["error"] = str(error)[:500]
        job["progress"] = str(error)[:300]
        job["finishedAt"] = time.time()
      finally:
        try:
          onnx_sources.write_job(self.root, job)
        except OSError:
          pass

    self.onnx_thread = threading.Thread(target=worker, name=f"onnx-{operation}-{model_id}", daemon=True)
    self.onnx_thread.start()

  def _onnx_action(self, action: str, model_id: str) -> dict:
    self._require_parked()
    if self._job_busy():
      raise ModelError("Wait for the model download to finish")
    if self._onnx_job_busy():
      raise ModelError("Wait for the current ONNX job to finish")
    entry = self._load_onnx_entry(model_id)
    if action == "download_onnx":
      if not entry["available"]:
        raise ModelError(entry.get("reason") or "ONNX source is not available")
      if entry["downloaded"]:
        return {"message": "ONNX source already downloaded"}
      self._start_onnx_job("download", model_id, entry)
      return {"message": "Downloading ONNX source"}
    if action == "compile_onnx":
      if not entry["available"]:
        raise ModelError(entry.get("reason") or "ONNX source is not available")
      if not entry["downloaded"]:
        raise ModelError("Download the ONNX source first")
      self._start_onnx_job("compile", model_id, entry)
      return {"message": "Compiling ONNX source"}
    if action == "delete_onnx":
      removed = onnx_sources.delete_source(self.root, model_id)
      return {"message": "ONNX source deleted" if removed else "No downloaded ONNX source"}
    raise ModelError("Unknown ONNX action")

  def _refresh_if_needed(self) -> None:
    if ONLINE_MODELS_DISABLED or not self.refresh_catalog:
      return
    if ONNX_SOURCES_ENABLED:
      # PC: periodically refresh the online catalog manifest (new models) in the background;
      # the ONNX inventory itself refreshes on its own 6h TTL via _refresh_onnx_if_needed().
      if not self.parked():
        return
      now = time.monotonic()
      if self.last_refresh_attempt is not None and now - self.last_refresh_attempt < 300:
        return
      if self.onnx_refreshing or (self.onnx_refresh_thread is not None and self.onnx_refresh_thread.is_alive()):
        return
      self.last_refresh_attempt = now
      self._start_onnx_refresh(force=True, inventory=False)
      return
    if not self._can_download():
      return
    now = time.monotonic()
    if self.last_refresh_attempt is not None and now - self.last_refresh_attempt < 300:
      return
    if self.worker is not None and self.worker.is_alive():
      return
    self.last_refresh_attempt = now
    try:
      self.action("refresh_manifest", {})
    except (OSError, ModelError):
      pass

  def _read_job(self) -> dict:
    try:
      job = read_json(self.root / ".download-job.json", 16384)
      if (job.get("schemaVersion") == 1 and isinstance(job.get("jobId"), str) and
          re.fullmatch(r"[0-9a-f]{32}", job["jobId"]) and job.get("state") in ("running", "completed", "failed", "interrupted") and
          (job.get("model") == "" or job.get("model") in catalog(self.root)) and isinstance(job.get("progress"), str) and
          type(job.get("downloadAll")) is bool and type(job.get("cancelRequested")) is bool and
          job.get("variant", "standard") in ("standard", "amd")):
        return job
    except (OSError, ValueError, TypeError):
      pass
    return {}

  def _job_busy(self) -> bool:
    with (self.root / ".download.lock").open("a") as lock:
      try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
      except BlockingIOError:
        return True
      return False

  def _job_status(self) -> dict:
    with state_lock(self.root):
      job, busy = self._read_job(), self._job_busy()
      if not busy and job.get("state") == "running":
        job.update(state="interrupted", progress="Previous model download was interrupted", model="", downloadAll=False, cancelRequested=False)
        atomic_json(self.root / ".download-job.json", job)
      return {**job, "downloading": busy,
              "refreshing": busy and job.get("state") == "running" and job.get("operation") == "refresh_manifest"}

  def _publish_job(self, *, progress: str | None = None, model: str | None = None, detail: dict | None = None) -> None:
    with state_lock(self.root):
      job = self._read_job()
      if job.get("jobId") != self.job_id or job.get("state") != "running":
        raise ModelError("Download job state is unavailable")
      if progress is not None:
        self.progress = progress[:1000]
        job["progress"] = self.progress
      if model is not None:
        self.downloading = model
        job["model"] = model
      if detail is not None:
        previous = job.get("detail")
        job["detail"] = {**(previous if isinstance(previous, dict) else {}), **detail}
      atomic_json(self.root / ".download-job.json", job)

  def _check_cancelled(self) -> None:
    if self.cancelled.is_set():
      raise ModelError("Download cancelled")
    job = self._read_job()
    if job.get("jobId") != self.job_id or job.get("state") != "running":
      raise ModelError("Download job state is unavailable")
    if job["cancelRequested"]:
      raise ModelError("Download cancelled")

  def _finish_job(self, lock, failed: bool) -> None:
    self.downloading, self.download_all = "", False
    try:
      with state_lock(self.root):
        try:
          job = self._read_job()
          if job.get("jobId") == self.job_id:
            previous = job.get("detail")
            detail = previous if isinstance(previous, dict) else {}
            if failed and self.progress != "Download cancelled" and job.get("operation") != "refresh_manifest":
              detail = {**detail, "phase": "failed", "failed": True, "error": self.progress[:300], "rate": 0, "finishedAt": time.monotonic()}
            else:
              detail = {}
            job.update(state="failed" if failed else "completed", progress=self.progress[:1000], model="", downloadAll=False, detail=detail)
            atomic_json(self.root / ".download-job.json", job)
        finally:
          lock.close()
    finally:
      if not lock.closed:
        lock.close()

  def _signature(self, mid: str, row: dict, variant: str = "standard") -> tuple | None:
    path = artifact_path(mid, self.root, variant)
    try:
      if row.get("shipped"):
        from openpilot.common.file_chunker import get_existing_chunks
        parts = get_existing_chunks(SHIPPED_MODELS / f"{DEFAULT_SMALL}_driving_tinygrad.pkl")
        sidecar = Path(f"{SHIPPED_MODELS / f'{DEFAULT_SMALL}_driving_tinygrad.pkl'}.chunksha256")
        if sidecar.exists():
          parts.append(sidecar)
        identity = tuple((str(part), part.stat().st_ino, part.stat().st_size,
                          part.stat().st_mtime_ns, part.stat().st_ctime_ns) for part in parts)
        return (0, 0, DEFAULT_SMALL_SIZE, 0, 0, DEFAULT_SMALL_SHA256, DEFAULT_SMALL_SIZE,
                any(part.is_symlink() for part in parts), identity)
      st = path.stat()
      return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
              row["artifact_sha256"], row["artifact_size"], path.is_symlink())
    except (OSError, ValueError, KeyError):
      return None

  def _installed(self, mid: str, entries: dict, variant: str = "standard") -> bool:
    if mid == BUNDLED_CURRENT:
      return shipped_default() is not None
    if mid == DEFAULT_SMALL and variant == "standard" and shipped_default() is not None:
      return True
    row = artifact_entry(mid, entries, variant)
    if "artifact_sha256" not in row:
      return False
    signature = self._signature(mid, row, variant)
    if signature is None:
      return False
    key = f"{mid}:{variant}"
    if self.checked.get(key, (None,))[0] != signature:
      self.checked[key] = (signature, verified_artifact(mid, entries, self.root, variant) is not None)
    return self.checked[key][1]

  def _verification_receipt(self, mid: str, variant: str) -> Path:
    return self.root / ".verified" / f"{mid}-{variant}.json"

  def _remember_verification(self, mid: str, variant: str, signature: tuple) -> None:
    if len(signature) != 8:
      return
    try:
      atomic_json(self._verification_receipt(mid, variant), {"version": 1, "signature": list(signature)})
    except OSError:
      logging.exception("Could not save model verification for %s", mid)

  def _snapshot_installed(self, mid: str, row: dict, variant: str = "standard") -> tuple[bool, bool]:
    if PC and mid == DEFAULT_SMALL and variant == "standard" and shipped_mxr_default() is not None:
      return True, False
    if mid == DEFAULT_SMALL and variant == "standard" and self._signature(mid, row, variant) is None:
      row = {**row, "shipped": True, "artifact_sha256": DEFAULT_SMALL_SHA256, "artifact_size": DEFAULT_SMALL_SIZE}
    artifact = artifact_entry(mid, {mid: row}, variant)
    if "artifact_sha256" not in artifact:
      return False, False
    signature = self._signature(mid, artifact, variant)
    if signature is None or signature[7] or signature[2] != artifact["artifact_size"]:
      return False, False
    key = f"{mid}:{variant}"
    # Local user artifacts are small and verified synchronously so they are immediately selectable.
    if row.get("local"):
      if self.checked.get(key, (None,))[0] != signature:
        self.checked[key] = (signature, verified_artifact(mid, {mid: row}, self.root, variant) is not None)
      return self.checked[key][1], False
    checked = self.checked.get(key)
    if checked is not None and checked[0] == signature:
      return checked[1], False
    if len(signature) == 8:
      if self.snapshot_checked.get(key, (None,))[0] != signature:
        try:
          receipt = read_json(self._verification_receipt(mid, variant), 4096)
          valid = receipt == {"version": 1, "signature": list(signature)}
        except (OSError, ValueError, TypeError):
          valid = False
        self.snapshot_checked[key] = (signature, valid)
      if self.snapshot_checked[key][1]:
        return True, False
    if self.verify_worker is not None and not self.verify_worker.is_alive():
      self.verify_worker = None
      self.verifying.clear()
      self.verify_queue.clear()
    if not self.verify_closed and self.verifying.get(key) != signature:
      self.verifying[key] = signature
      self.verify_queue.append((mid, row, signature, variant))
      if self.verify_worker is None:
        self.verify_worker = threading.Thread(target=self._verify_pending, daemon=True)
        self.verify_worker.start()
    return False, True

  def _verify_pending(self) -> None:
    while True:
      with self.lock:
        if self.verify_closed or not self.verify_queue:
          self.verify_worker = None
          return
        mid, row, signature, variant = self.verify_queue.popleft()
        key = f"{mid}:{variant}"
        if self.verifying.get(key) != signature:
          continue
      try:
        valid = (shipped_default() if row.get("shipped") else verified_artifact(mid, {mid: row}, self.root, variant)) is not None
      except Exception:
        logging.exception("Model verification failed for %s", mid)
        valid = False
      with self.lock:
        if self.verifying.get(key) == signature:
          self.verifying.pop(key)
          if self._signature(mid, artifact_entry(mid, {mid: row}, variant), variant) == signature:
            self.checked[key] = (signature, valid)
            if valid:
              self._remember_verification(mid, variant, signature)

  def selected_gpu_status(self) -> tuple[bool, bool]:
    """Verify the selected download asynchronously, without starting a model or download job."""
    with self.lock:
      mid = preferences(self.root)["big"]
      if not mid:
        return False, False
      return self._snapshot_installed(mid, catalog(self.root).get(mid, {}))

  def jetlink_owner(self):
    if self.jetlink is None:
      from openpilot.starpilot.models.jetlink_settings import JetlinkSettings
      self.jetlink = JetlinkSettings()
    return self.jetlink

  def _download_progress(self, job: dict) -> dict | None:
    detail = job.get("detail")
    if not isinstance(detail, dict):
      return None

    def whole(key: str) -> int:
      value = detail.get(key)
      return value if type(value) is int and value >= 0 else 0

    rate = detail.get("rate")
    rate = float(rate) if type(rate) in (int, float) and rate >= 0 else 0.0
    if job["downloading"]:
      phase = detail.get("phase") if detail.get("phase") in ("catalog", "downloading", "verifying", "installing") else "downloading"
      model, error = job.get("model", ""), ""
    elif (job.get("state") == "failed" and detail.get("failed") is True and
          0 <= time.monotonic() - (detail.get("finishedAt") if type(detail.get("finishedAt")) in (int, float) else 0) < FAILURE_SHOWN_SECONDS):
      phase, model, error = "failed", detail.get("model", ""), str(detail.get("error", ""))[:300]
    else:
      return None
    return {"phase": phase, "model": model if model in catalog(self.root) else "", "received": whole("received"), "total": whole("total"),
            "rate": rate, "index": whole("index"), "count": whole("count"), "error": error}

  def prepare_snapshot(self) -> tuple[bool, bool]:
    # Read live transport state on its owning thread. These flags are display-only.
    with self.lock:
      self._refresh_if_needed()
      self._refresh_onnx_if_needed()
      parked = self.parked()
      if ONLINE_MODELS_DISABLED or PC:
        # PC cannot run the device-side prebuilt artifacts; online models use ONNX + local compile.
        return parked, False
      return parked, parked or (self.download_allowed is not None and self.download_allowed())

  def snapshot(self) -> dict:
    with self.lock:
      return self.read_snapshot(*self.prepare_snapshot())

  def read_snapshot(self, parked: bool, downloads: bool) -> dict:
    with self.lock:
      downloads = downloads and not ONLINE_MODELS_DISABLED and not PC
      from openpilot.starpilot.models.laboratory import configuration
      # Reuse only the display metadata. Actions and artifact checks still read live state.
      from openpilot.starpilot.models.local_models import local_catalog, local_manifest_identity
      identities = MODEL_RUNNER_REVISION, tuple(_document_identity(path) for path in (CATALOG_PATH, self.root / "catalog.json", DOM_CATALOG_PATH)), \
                   local_manifest_identity(self.root)
      if identities != getattr(self, "_display_identities", None):
        self._display_entries = catalog(self.root)
        self._display_identities = identities
      entries, prefs = self._display_entries, preferences(self.root)
      gpu = self.gpu_present()
      job = self._job_status()
      owner = self.jetlink_owner()
      jetlink = owner.snapshot()
      # with Jetlink running the big model, Active Big is its choice: a model whose ONNX the catalog names
      jetlink_big = owner.chooses_big(jetlink)
      active_big, big_none = (jetlink_active_big(entries, owner.pick()) if jetlink_big else
                              (prefs["big"], "None — always use Active Small"))
      onnx_job = self._read_onnx_job() if ONNX_SOURCES_ENABLED else {
        "schemaVersion": 1, "jobId": "", "operation": "", "model": "", "state": "idle",
        "progress": "", "detail": {}, "startedAt": 0, "finishedAt": 0, "error": ""}
      onnx_running = ONNX_SOURCES_ENABLED and onnx_job.get("state") == "running" and self._onnx_job_busy()
      onnx_items: dict[str, dict] = {}
      onnx_inventory: dict | None = None
      if ONNX_SOURCES_ENABLED:
        onnx_inventory = onnx_sources.load_inventory(self.root)
        if onnx_inventory is not None:
          local_rows = local_catalog(self.root, base_ids=set(entries))
          onnx_items = {item["id"]: item for item in onnx_sources.build_entries(self.root, inventory=onnx_inventory, local_rows=local_rows)}
      models = []
      count = 0
      for mid, row in entries.items():
        installed, checking = self._snapshot_installed(mid, row)
        count += bool(installed)
        if ONNX_SOURCES_ENABLED and mid in onnx_items:
          # PC 在线模型目录里该模型由下面的 ONNX 源行承载（下载 ONNX -> MIGraphX 编译），不下载设备侧预编译产物。
          continue
        if ONNX_SOURCES_ENABLED and not row.get("local") and mid not in (DEFAULT_SMALL, BUNDLED_CURRENT):
          # PC 只保留单文件 supercombo ONNX + MIGraphX 的在线模型；旧 split（双模型/三模型）直接隐藏，不列入目录。
          src = onnx_sources.load_source_map().get(mid)
          if isinstance(src, dict) and (src.get("input_format") or "supercombo") != "supercombo":
            continue
        requires_gpu = bool(row.get("uses_external_gpu"))
        published = "artifact_sha256" in row
        download_available = published
        unavailable_reason = ("" if installed else "Checking artifact" if checking else
                              "Download required" if published else f"{GENERATION} download not published")
        if ONNX_SOURCES_ENABLED and not row.get("local") and mid not in (DEFAULT_SMALL, BUNDLED_CURRENT):
          # PC 不能运行设备侧预编译产物；没有可用 ONNX 源的在线模型在 PC 上标记为不可用。
          download_available = False
          if not installed:
            unavailable_reason = self._pc_onnx_unavailable_reason(mid, onnx_inventory)
        models.append({"value": mid, "label": row["name"], "version": row["version"], "series": row.get("series", ""),
                       "released": row.get("released", ""), "communityFavorite": bool(row.get("community_favorite")),
                       "upstreamMaster": row.get("op_master") is True,
                       "userFavorite": mid in prefs["userFavorites"], "blacklisted": mid in prefs["blacklistedModels"],
                       "installed": installed, "checking": checking,
                       "builtin": mid == DEFAULT_SMALL,
                       "requiresGpu": requires_gpu, "gpuAvailable": gpu or not requires_gpu, "small": not requires_gpu,
                       "selectable": onnx_sha256(row) is not None if requires_gpu and jetlink_big else installed,
                       "local": bool(row.get("local")), "sourceKind": row.get("source_kind", ""),
                       "removable": bool(row.get("local") or row.get("removable", False)),
                       "downloadAvailable": download_available, "artifactSize": row.get("artifact_size", 0),
                       "unavailableReason": unavailable_reason})
      if ONNX_SOURCES_ENABLED and onnx_inventory is not None:
        for item in onnx_items.values():
          running_download = onnx_running and onnx_job.get("operation") == "download" and onnx_job.get("model") == item["id"]
          running_compile = onnx_running and onnx_job.get("operation") == "compile" and onnx_job.get("model") == item["id"]
          progress = onnx_job.get("progress", "") if running_download or running_compile else ""
          percent, rate = 0, 0
          if running_download:
            detail = onnx_job.get("detail") if isinstance(onnx_job.get("detail"), dict) else {}
            received, total = detail.get("received"), detail.get("total")
            if type(received) is int and type(total) is int and total > 0:
              percent = max(0, min(100, received * 100 // total))
            rate_value = detail.get("rate")
            if type(rate_value) in (int, float) and rate_value >= 0:
              rate = int(rate_value)
          big = bool(item.get("big"))
          models.append({
            "value": f"onnx:{item['id']}", "label": f"{item['name']} (ONNX)", "version": item["version"],
            "series": item.get("series", ""), "released": item.get("released", ""), "communityFavorite": False,
            "upstreamMaster": False, "userFavorite": False, "blacklisted": False,
            "installed": False, "checking": False, "builtin": False,
            "requiresGpu": big, "gpuAvailable": True, "small": not big, "profiles": ["big"] if big else ["small"],
            "selectable": False, "local": False, "sourceKind": "onnx", "removable": False,
            "downloadAvailable": False, "artifactSize": item["size"],
            "unavailableReason": item.get("reason", ""),
            "onnx": True, "onnxModelId": item["id"], "onnxSourceId": item["source_id"],
            "onnxInputFormat": item["input_format"], "onnxAvailable": item["available"],
            "onnxDownloaded": item["downloaded"], "onnxCompiled": item["compiled"],
            "onnxCompiledModel": item["compiled_model_id"] if item["compiled"] else "",
            "onnxSize": item["size"], "onnxBig": item["big"],
            "onnxCompileBackend": "migraphx",
            "onnxDownloading": running_download, "onnxCompiling": running_compile,
            "onnxProgress": progress, "onnxPercent": percent, "onnxRate": rate,
          })
      base_total = len(models)
      return {"schemaVersion": 1, "models": models, "activeSmallModel": prefs["small"], "activeBigModel": active_big,
              "jetlinkBig": jetlink_big, "bigNoneLabel": big_none, "laboratory": configuration(self.root),
              "currentModel": prefs["big"] if gpu and prefs["big"] else prefs["small"], "userFavorites": prefs["userFavorites"],
              "sortMode": prefs["sortMode"], "randomizer": prefs["randomizer"], "blacklistedModels": prefs["blacklistedModels"],
              "summary": {"total": base_total, "installed": count, "missing": base_total-count},
              "jobId": job.get("jobId", ""), "cancelRequested": job.get("cancelRequested", False),
              "downloadVariant": job.get("variant", "standard"),
              "modelToDownload": job.get("model", ""), "downloadAll": job.get("downloadAll", False),
              "downloading": job["downloading"], "refreshing": job["refreshing"], "progress": job.get("progress", ""),
              "downloadProgress": self._download_progress(job),
              "onnxRefreshing": self.onnx_refreshing if ONNX_SOURCES_ENABLED else False,
              "onnxRefreshError": self.onnx_refresh_error if ONNX_SOURCES_ENABLED else "",
              "onnxBusy": onnx_running,
              "onnxJobModel": onnx_job.get("model", "") if onnx_running else "",
              "onnxJobOperation": onnx_job.get("operation", "") if onnx_running else "",
              "onnxProgress": onnx_job.get("progress", "") if onnx_running else "",
              "onnxError": onnx_job.get("error", "") if onnx_job.get("state") == "failed" else "",
              "onnxFailedModel": onnx_job.get("model", "") if onnx_job.get("state") == "failed" else "",
              "onnxFailedOperation": onnx_job.get("operation", "") if onnx_job.get("state") == "failed" else "",
              "isOnroad": not parked, "gpuAvailable": gpu, "jetlink": jetlink,
              "capabilities": {"configureLaboratory": not job["downloading"], "select": True, "download": downloads,
                               "downloadAll": downloads, "cancel": True,
                               "jetlink": parked, "refresh": downloads or ONNX_SOURCES_ENABLED,
                               "download_onnx": ONNX_SOURCES_ENABLED, "compile_onnx": ONNX_SOURCES_ENABLED,
                               "delete_onnx": ONNX_SOURCES_ENABLED,
                               "favorites": True, "delete": parked, "randomizer": True, "exclusions": True}}

  def _require_parked(self) -> None:
    if not self.parked():
      raise ModelError("Turn the vehicle off before changing driving models")

  def _can_download(self) -> bool:
    if ONLINE_MODELS_DISABLED or PC:
      return False
    return (self.download_allowed or self.parked)()

  def _require_download_allowed(self) -> None:
    if not self._can_download():
      raise ModelDownloadOffroadError("Model downloads require confirmed offroad status")

  def action(self, action: str, payload: dict) -> dict:
    if not isinstance(payload, dict):
      raise ModelError("Invalid model request")
    with self.lock:
      if action == "refresh_manifest" and ONNX_SOURCES_ENABLED:
        if set(payload) - {"allowGpuWithoutGpu"}:
          raise ModelError("Invalid download request")
        started = self._start_onnx_refresh(force=True)
        return {"message": "Refreshing online ONNX sources" if started else "Online ONNX refresh is already running"}
      if action in ("download_onnx", "compile_onnx", "delete_onnx") and ONNX_SOURCES_ENABLED:
        if set(payload) != {"model"} or not isinstance(payload["model"], str) or not MODEL_ID.fullmatch(payload["model"]):
          raise ModelError("Invalid ONNX model request")
        return self._onnx_action(action, payload["model"])
      if action == "jetlink":
        self._require_parked()
        return self.jetlink_owner().configure(payload)
      if action == "cancel":
        if set(payload) - {"jobId"} or ("jobId" in payload and not isinstance(payload["jobId"], str)):
          raise ModelError("Invalid cancel request")
        with state_lock(self.root):
          job, busy = self._read_job(), self._job_busy()
          if "jobId" in payload and payload["jobId"] != job.get("jobId"):
            raise ModelError("This download job is no longer running")
          if not busy:
            return {"message": "No model download is running"}
          if job.get("state") != "running":
            raise ModelError("Download job state is unavailable")
          job["cancelRequested"] = True
          atomic_json(self.root / ".download-job.json", job)
          if job["jobId"] == self.job_id:
            self.cancelled.set()
        return {"message": "Download cancellation requested"}
      if action == "preferences":
        if not payload or set(payload) - {"userFavorites", "sortMode", "randomizer", "blacklistedModels"}:
          raise ModelError("Invalid model preferences")
        for key in ("userFavorites", "blacklistedModels"):
          values = payload.get(key, [])
          if (not isinstance(values, list) or len(values) > len(model_entries(self.root)) or
              any(not isinstance(x, str) or x not in model_entries(self.root) for x in values)):
            raise ModelError("Unknown model preference")
        if "randomizer" in payload and type(payload["randomizer"]) is not bool:
          raise ModelError("Invalid randomizer preference")
        if "sortMode" in payload and payload["sortMode"] not in ("name", "date", "date_oldest", "community", "series", "favorites", "released"):
          raise ModelError("Invalid sort mode")
        with state_lock(self.root):
          saved = preferences(self.root)
          saved.update(payload)
          atomic_json(self.root / "preferences.json", saved)
        return {**self.snapshot(), "message": "Model preferences saved"}
      if action in ("download", "download_all", "refresh_manifest"):
        if ONLINE_MODELS_DISABLED:
          raise ModelError("Online models are disabled on this platform (unset SP_DISABLE_ONLINE_MODELS to enable)")
        if PC:
          raise ModelError("On PC download the ONNX source and compile it locally with MIGraphX")
        self._require_download_allowed()
        if self.worker is not None and self.worker.is_alive():
          raise ModelError("A model download is already running")
        if action == "download" and (set(payload) - {"model", "allowGpuWithoutGpu", "variant"} or
                                     not isinstance(payload.get("model"), str) or payload["model"] not in catalog(self.root)):
          raise ModelError("Unknown model download")
        if action == "download_all" and (set(payload) - {"allowGpuWithoutGpu", "smallOnly"} or
                                         "smallOnly" in payload and type(payload["smallOnly"]) is not bool):
          raise ModelError("Invalid bulk download request")
        if action == "refresh_manifest" and set(payload) - {"allowGpuWithoutGpu"}:
          raise ModelError("Invalid download request")
        if "allowGpuWithoutGpu" in payload and type(payload["allowGpuWithoutGpu"]) is not bool:
          raise ModelError("Invalid GPU download preference")
        variant = payload.get("variant", "standard")
        if variant not in ("standard", "amd"):
          raise ModelError("Unknown model artifact variant")
        if variant == "amd" and not artifact_entry(payload["model"], catalog(self.root), "amd").get("artifact_sha256"):
          raise ModelError("This model has no eGPU variant for this software version yet")
        if (action == "download" and catalog(self.root)[payload["model"]].get("uses_external_gpu", False) and
            not self.gpu_present() and not payload.get("allowGpuWithoutGpu")):
          raise ModelError("Connect Chestnut or choose to download for later")
        with state_lock(self.root):
          self._require_download_allowed()
          lock = (self.root / ".download.lock").open("a")
          try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
          except BlockingIOError as error:
            lock.close()
            raise ModelError("Another model manager is downloading") from error
          except OSError:
            lock.close()
            raise
          self.cancelled.clear()
          self.job_id = uuid.uuid4().hex
          self.progress = "Refreshing catalog" if action == "refresh_manifest" else "Starting download"
          self.downloading = payload.get("model", "")
          self.download_all = action == "download_all"
          try:
            atomic_json(self.root / ".download-job.json", {
              "schemaVersion": 1, "jobId": self.job_id, "state": "running", "model": self.downloading,
              "progress": self.progress, "downloadAll": self.download_all, "cancelRequested": False, "variant": variant, "operation": action,
            })
          except BaseException:
            lock.close()
            raise
        message = self.progress
        self.worker = threading.Thread(target=self._work, args=(action, dict(payload), lock), daemon=True)
        try:
          self.worker.start()
        except BaseException:
          self.progress = "Model download could not start"
          self._finish_job(lock, True)
          raise
        return {"message": message}
      if action != "active":
        self._require_parked()
      if action == "active":
        job = self._job_status()
        if job["downloading"] and not job["refreshing"]:
          raise ModelError("Wait for the model download to finish before selecting a model")
        if (set(payload) != {"profile", "model"} or payload["profile"] not in ("small", "big") or
            not isinstance(payload["model"], str)):
          raise ModelError("Invalid model selection")
        if preferences(self.root)["randomizer"]:
          raise ModelError("Turn Model Randomizer off before choosing a model")
        mid, profile, entries = payload["model"], payload["profile"], catalog(self.root)
        # Jetlink runs a big model's ONNX, so it needs no download here, only the catalog's hash for it
        jetlink = profile == "big" and self.jetlink_owner().chooses_big()
        if mid != BUNDLED_CURRENT and not (profile == "big" and mid == ""):
          if mid not in entries or entries[mid].get("uses_external_gpu", False) != (profile == "big"):
            raise ModelError("Model does not match the selected hardware profile")
          if jetlink:
            if onnx_sha256(entries[mid]) is None:
              raise ModelError("Jetlink cannot run this model yet: its catalog entry names no ONNX")
          elif not self._installed(mid, entries):
            raise ModelError("Download and verify this model first")
        with state_lock(self.root):
          if jetlink:
            self._require_parked()
          saved = preferences(self.root)
          if saved["randomizer"]:
            raise ModelError("Turn Model Randomizer off before choosing a model")
          job = self._read_job()
          if self._job_busy() and not (job.get("state") == "running" and job.get("operation") == "refresh_manifest"):
            raise ModelError("Wait for the model download to finish before selecting a model")
          if jetlink:
            # Chestnut's choice stays as it was; none leaves the model to the Jetlink app
            row = entries.get(mid, {})
            self.jetlink_owner().choose(onnx_sha256(row), row.get("name", ""))
            return {"message": "Model selected for Jetlink"}
          saved[profile] = mid
          atomic_json(self.root / "preferences.json", saved)
        return {**self.snapshot(), "message": "Model selected for the next drive"}
      if action == "delete":
        if set(payload) != {"model"}:
          raise ModelError("Invalid delete request")
        mid = payload["model"]
        path = artifact_path(mid, self.root)
        with state_lock(self.root):
          saved = preferences(self.root)
          if self._job_busy():
            raise ModelError("Wait for the model download to finish before deleting a model")
          if mid in (saved["small"], saved["big"]):
            raise ModelError("Select another model before deleting this one")
          self._require_parked()
          from openpilot.starpilot.models.local_models import is_local_id, remove_local_model
          if is_local_id(mid):
            remove_local_model(self.root, mid)
          else:
            path.unlink(missing_ok=True)
          self.checked.pop(f"{mid}:standard", None)
        return {"message": "Downloaded model deleted"}
      raise ModelError("Unknown model action")

  def _refresh(self) -> None:
    url = f"{RESOURCE_URL}/manifests/model_names_v{MANIFEST_VERSION}.json"
    opener = self._onnx_opener() if PC else self.opener
    with opener(url, timeout=30) as response:
      raw = response.read(MAX_MANIFEST + 1)
    if len(raw) > MAX_MANIFEST:
      raise ModelError("Model catalog is too large")
    data = json.loads(raw)
    validate_manifest(data, online=True)
    path = self.root / "catalog.json"
    # Replacing an identical file invalidates catalog and model-name caches in every process.
    try:
      if path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_MANIFEST and path.read_bytes() == json.dumps(
          data, ensure_ascii=False, allow_nan=False, sort_keys=True).encode():
        return
    except OSError:
      pass
    atomic_json(path, data)

  def _work(self, action: str, payload: dict, lock) -> None:
    failed = True
    try:
      self._require_download_allowed()
      self._check_cancelled()
      self._publish_job(detail={"phase": "catalog"})
      self._refresh()
      self._check_cancelled()
      entries = catalog(self.root)
      variant = payload.get("variant", "standard")
      ids = [payload["model"]] if action == "download" else [mid for mid, row in entries.items()
            if "artifact_sha256" in row and (not row.get("uses_external_gpu") or
              not payload.get("smallOnly") and (self.gpu_present() or payload.get("allowGpuWithoutGpu")))]
      if action != "refresh_manifest":
        variants = {mid: ('standard', 'amd') if variant == 'amd' and 'artifact_sha256' in entries[mid] else (variant,) for mid in ids}
        pending = [mid for mid in ids if any(not self._installed(mid, entries, current) for current in variants[mid])]
        for index, mid in enumerate(pending, 1):
          self._check_cancelled()
          for current in variants[mid]:
            if not self._installed(mid, entries, current):
              entry = artifact_entry(mid, entries, current)
              self._publish_job(model=mid, detail={"phase": "downloading", "model": mid, "index": index, "count": len(pending),
                                                   "received": 0, "total": entry.get("artifact_size", 0), "rate": 0})
              self._download(mid, entry, current)
      self._check_cancelled()
      self.progress = "Catalog updated" if action == "refresh_manifest" else "Downloaded!"
      failed = False
    except (OSError, ValueError, KeyError, TimeoutError) as error:
      failed = True
      self.progress = str(error) or "Model download failed"
    finally:
      self._finish_job(lock, failed)

  def _download(self, mid: str, entry: dict, variant: str = "standard") -> None:
    if "artifact_sha256" not in entry:
      raise ModelError("This model is not available for this software version yet")
    destination = artifact_path(mid, self.root, variant)
    destination.parent.mkdir(parents=True, exist_ok=True)
    size, chunks = entry["artifact_size"], entry["artifact_chunk_count"]
    if shutil.disk_usage(self.root).free < size + 256 * 1024 * 1024:
      raise ModelError("Not enough storage for this model")
    filename = destination.name
    display_name = catalog(self.root)[mid]["name"]
    pieces = [filename] if chunks == 0 else [f"{filename}.chunk{i:02d}of{chunks:02d}" for i in range(1, chunks+1)]
    fd, temp = tempfile.mkstemp(prefix=".download-", dir=destination.parent)
    try:
      digest, received = hashlib.sha256(), 0
      rate, sampled_at, sampled_bytes, published_at = 0.0, time.monotonic(), 0, 0.0
      with os.fdopen(fd, "wb") as out:
        for piece in pieces:
          generation = 'v25' if entry.get('_source_contract') == 'dom_v25_protocol5' else GENERATION
          with self.opener(f"{RESOURCE_URL}/models/{generation}/{mid}/{piece}", timeout=30) as response:
            while data := response.read(1024 * 1024):
              self._check_cancelled()
              received += len(data)
              if received > size:
                raise ModelError("Model exceeds its declared size")
              out.write(data)
              digest.update(data)
              now = time.monotonic()
              if now - sampled_at >= 0.5:
                instant = (received - sampled_bytes) / (now - sampled_at)
                rate = instant if rate == 0 else rate * 0.7 + instant * 0.3
                sampled_at, sampled_bytes = now, received
              progress = f"{display_name}: {received * 100 // size}%"
              if progress != self.progress or now - published_at >= 0.5:
                published_at = now
                self._publish_job(progress=progress, detail={"phase": "downloading", "received": received, "total": size, "rate": int(rate)})
        self._publish_job(detail={"phase": "verifying", "received": received, "total": size, "rate": 0})
        out.flush()
        os.fsync(out.fileno())
      if received != size or digest.hexdigest() != entry["artifact_sha256"]:
        raise ModelError("Model checksum did not match; download discarded")
      self._publish_job(detail={"phase": "installing"})
      with state_lock(self.root):
        self._require_download_allowed()
        self._check_cancelled()
        os.replace(temp, destination)
      self.checked.pop(f"{mid}:{variant}", None)
    finally:
      Path(temp).unlink(missing_ok=True)

  def close(self) -> None:
    self.cancelled.set()
    with self.lock:
      self.verify_closed = True
      self.verify_queue.clear()
      verify_worker = self.verify_worker
    if verify_worker is not None:
      verify_worker.join(timeout=2)
    if self.worker is not None:
      self.worker.join(timeout=2)
