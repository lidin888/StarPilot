"""Discovery, download and compilation of local driving-model sources.

Naming conventions (same as the legacy local-model pipeline):
  - ``{id}_driving_vision.onnx`` + ``{id}_driving_policy.onnx``          -> vision_policy
  - ``{id}_vision.onnx`` + ``{id}_policy.onnx``                          -> vision_policy
  - ``{id}_vision.onnx`` + ``{id}_off_policy.onnx`` + ``{id}_on_policy.onnx`` -> vision_multi_policy
  - ``{id}_driving_supercombo.onnx`` / ``driving_supercombo.onnx``       -> supercombo
  - a directory containing ``ONNX_SOURCE.json`` (pointer with url/sha256/size) is
    downloaded into the cache and verified before compiling.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from openpilot.common.basedir import BASEDIR
from openpilot.starpilot.models.local_models import (
  MIGRAPHX_FORMAT, local_model_id, normalize_name, register_local_artifact, register_local_mxr_artifact, sha256_file,
)

DEFAULT_MODEL_SIZE = "512x256"
DEFAULT_CAMERA_RESOLUTIONS = ("1920x1080", "1928x1208", "1344x760")
MIGRAPHX_CAMERA_RESOLUTIONS = ("1920x1080",)
DEFAULT_BEHAVIOR_VERSION = "v16"
DEFAULT_FRAME_SKIP = 4
_SHA = re.compile(r"[0-9a-f]{64}\Z")


class LocalSourceError(RuntimeError):
  pass


def default_source_roots() -> list[Path]:
  configured = os.environ.get("STARPILOT_LOCAL_MODEL_DIRS", "")
  roots = [Path(p) for p in configured.split(os.pathsep) if p] if configured else []
  if not roots:
    roots = [Path(BASEDIR) / "local_models"]
  return roots


def _sha_digest(path: Path) -> str:
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def _parse_pointer(path: Path) -> dict | None:
  try:
    data = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return None
  if not isinstance(data, dict) or not isinstance(data.get("url"), str) or not isinstance(data.get("sha256"), str):
    return None
  if not _SHA.fullmatch(data["sha256"]) or not isinstance(data.get("file_name"), str):
    return None
  name = data.get("what") or path.parent.name
  model_type = "supercombo" if "supercombo" in (data.get("artifact_name", "") + data.get("file_name", "")).lower() else "supercombo"
  return {
    "name": data.get("display_name") or path.parent.name,
    "model_key": normalize_name(path.parent.name) or "model",
    "model_type": model_type,
    "version": data.get("version", DEFAULT_BEHAVIOR_VERSION),
    "files": {
      "supercombo": {
        "kind": "pointer",
        "name": data["file_name"],
        "url": data["url"],
        "sha256": data["sha256"],
        "size": data.get("size"),
        "needs_domain_fix": bool(data.get("needs_domain_fix", False)),
      },
    },
    "source_root": str(path.parent),
    "pointer": str(path),
    "description": str(name),
    "needs_download": True,
  }


def _file_entry(path: Path) -> dict:
  return {"kind": "local", "path": str(path), "name": path.name, "sha256": _sha_digest(path), "size": path.stat().st_size}


def _discover_directory(root: Path, files: list[Path], *, prefix: str = "") -> dict | None:
  by_name = {p.name.lower(): p for p in files}
  display = prefix or root.name

  def pick(alias: str) -> Path | None:
    for candidate in (f"{prefix}_{alias}" if prefix else None, alias):
      if candidate and candidate.lower() in by_name:
        return by_name[candidate.lower()]
    return None

  supercombo = pick("driving_supercombo.onnx") or pick("supercombo.onnx")
  if supercombo is not None:
    return {"name": display, "model_key": normalize_name(display) or root.name, "model_type": "supercombo",
            "version": DEFAULT_BEHAVIOR_VERSION, "files": {"supercombo": _file_entry(supercombo)},
            "source_root": str(root), "needs_download": False, "description": supercombo.stem}

  vision = pick("driving_vision.onnx") or pick("vision.onnx")
  policy = pick("driving_policy.onnx") or pick("policy.onnx")
  off_policy = pick("off_policy.onnx") or pick("driving_off_policy.onnx")
  on_policy = pick("on_policy.onnx") or pick("driving_on_policy.onnx")
  primary = on_policy or policy
  if vision is not None and primary is not None:
    if off_policy is not None:
      files_map = {"vision": _file_entry(vision), "on_policy": _file_entry(primary), "off_policy": _file_entry(off_policy)}
      model_type, description = "vision_multi_policy", f"{vision.stem}+{primary.stem}+{off_policy.stem}"
    else:
      files_map = {"vision": _file_entry(vision), "policy": _file_entry(primary)}
      model_type, description = "vision_policy", f"{vision.stem}+{primary.stem}"
    return {"name": display, "model_key": normalize_name(display) or root.name, "model_type": model_type,
            "version": DEFAULT_BEHAVIOR_VERSION, "files": files_map, "source_root": str(root),
            "needs_download": False, "description": description}
  return None


def discover_sources(roots: list[Path] | None = None) -> list[dict]:
  """Scan roots for ONNX model sources and pointer directories."""
  roots = default_source_roots() if roots is None else [Path(r) for r in roots]
  found: dict[str, dict] = {}
  for root in roots:
    if not root.is_dir():
      continue
    # Pointer directories first (root or one level deep).
    for pointer in sorted(list(root.glob("ONNX_SOURCE.json")) + list(root.glob("*/ONNX_SOURCE.json"))):
      entry = _parse_pointer(pointer)
      if entry is not None:
        found.setdefault(entry["model_key"], entry)
    # Single-model root directory.
    flat = sorted(root.glob("*.onnx"))
    if flat:
      entry = _discover_directory(root, flat)
      if entry is not None:
        found.setdefault(entry["model_key"], entry)
    # Model subdirectories: files with a shared model-id prefix or per-model folders.
    prefixes: dict[str, list[Path]] = {}
    for path in flat:
      lower = path.stem.lower()
      for suffix in ("_driving_supercombo", "_driving_vision", "_driving_policy", "_off_policy",
                     "_on_policy", "_vision", "_policy"):
        if lower.endswith(suffix):
          prefixes.setdefault(path.stem[:-len(suffix)], []).append(path)
          break
    for prefix, files in prefixes.items():
      entry = _discover_directory(root, files, prefix=prefix)
      if entry is not None:
        found.setdefault(entry["model_key"], entry)
    for subdir in sorted(p for p in root.iterdir() if p.is_dir()):
      entry = _discover_directory(subdir, sorted(subdir.glob("*.onnx")))
      if entry is not None:
        found.setdefault(entry["model_key"], entry)
  return [found[k] for k in sorted(found)]


def download_cache_root() -> Path:
  env = os.environ.get("STARPILOT_LOCAL_MODEL_CACHE")
  if env:
    return Path(env)
  from openpilot.common.hardware.hw import Paths
  return Path(Paths.download_cache_root()) / "local_models"


def ensure_source_files(entry: dict, cache_root: Path | None = None, *, opener=urlopen) -> dict[str, Path]:
  """Resolve local files; download/verify pointer sources into the cache."""
  cache = download_cache_root() if cache_root is None else Path(cache_root)
  resolved: dict[str, Path] = {}
  for role, item in entry["files"].items():
    if item["kind"] == "local":
      path = Path(item["path"])
      if not path.is_file():
        raise LocalSourceError(f"Missing local source file: {path}")
      if item.get("sha256") and _sha_digest(path) != item["sha256"]:
        raise LocalSourceError(f"Local source checksum changed: {path}")
      resolved[role] = path
      continue
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{item['sha256'][:16]}_{item['name']}"
    if target.is_file() and target.stat().st_size == item.get("size", target.stat().st_size) and _sha_digest(target) == item["sha256"]:
      resolved[role] = target
      continue
    partial = target.with_name(f".{target.name}.{os.getpid()}.part")
    try:
      with opener(item["url"], timeout=60) as response, partial.open("wb") as sink:
        shutil.copyfileobj(response, sink, length=1024 * 1024)
      if item.get("size") is not None and partial.stat().st_size != item["size"]:
        raise LocalSourceError(f"Downloaded source size mismatch for {item['name']}")
      if _sha_digest(partial) != item["sha256"]:
        raise LocalSourceError(f"Downloaded source checksum mismatch for {item['name']}")
      os.replace(partial, target)
    finally:
      try:
        partial.unlink()
      except OSError:
        pass
    resolved[role] = target
  return resolved


def compile_command(entry: dict, files: dict[str, Path], output_path: Path, *, version: str | None = None,
                    frame_skip: int = DEFAULT_FRAME_SKIP, image_history_pipeline: str = "policy",
                    camera_resolutions: tuple[str, ...] = DEFAULT_CAMERA_RESOLUTIONS) -> list[str]:
  model_type = entry["model_type"]
  cmd = [sys.executable, "-m", "openpilot.starpilot.models.compile",
         "--model-type", model_type, "--model-size", DEFAULT_MODEL_SIZE,
         "--camera-resolutions", *camera_resolutions,
         "--behavior-version", version or entry.get("version", DEFAULT_BEHAVIOR_VERSION),
         "--image-history-pipeline", image_history_pipeline,
         "--output", str(output_path), "--out-of-band"]
  if model_type == "supercombo":
    cmd += ["--supercombo-onnx", str(files["supercombo"])]
  elif model_type == "vision_multi_policy":
    cmd += ["--vision-onnx", str(files["vision"]),
            "--on-policy-onnx", str(files["on_policy"]), "--off-policy-onnx", str(files["off_policy"])]
  else:
    cmd += ["--vision-onnx", str(files["vision"]), "--policy-onnx", str(files["policy"])]
  cmd += ["--frame-skip", str(frame_skip)]
  return cmd


def compile_local_source(entry: dict, *, root: Path | None = None, cache_root: Path | None = None,
                         version: str | None = None, dev: str = "CPU:LLVM", backend: str = "auto",
                         camera_resolutions: tuple[str, ...] = DEFAULT_CAMERA_RESOLUTIONS,
                         frame_skip: int = DEFAULT_FRAME_SKIP,
                         display_name: str | None = None, subprocess_runner=subprocess.run) -> dict:
  """Download/verify sources, compile to a new-runtime artifact and register it as ``local_<id>``.

  backend: "tinygrad" (tinygrad .pkl), "migraphx" (fused .mxr, single-file supercombo ONNX only),
  or "auto" (prefer MIGraphX on PC/AMD when available, fall back to tinygrad).
  """
  from openpilot.starpilot.models.manager import ROOT
  root = ROOT if root is None else Path(root)
  if backend not in ("auto", "migraphx", "tinygrad"):
    raise LocalSourceError(f"Unsupported compilation backend: {backend}")
  files = ensure_source_files(entry, cache_root)
  use_migraphx = False
  if entry["model_type"] == "supercombo" and backend != "tinygrad":
    from openpilot.selfdrive.modeld.migraphx_policy import migraphx_available
    if backend == "migraphx":
      if not migraphx_available():
        raise LocalSourceError("MIGraphX backend requested but the migraphx python module is unavailable")
      use_migraphx = True
    else:
      use_migraphx = migraphx_available()
  elif backend == "migraphx":
    raise LocalSourceError("MIGraphX backend supports single-file supercombo ONNX only")
  with tempfile.TemporaryDirectory(prefix=".local-model-compile-") as tmp:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(Path(BASEDIR)), str(Path(BASEDIR) / "tinygrad_repo"),
                                                     str(Path(BASEDIR) / "opendbc_repo"), str(Path(BASEDIR) / "msgq_repo"),
                                                     env.get("PYTHONPATH", "")) if p)
    env["GMMU"] = "0"
    env.setdefault("HOME", os.path.expanduser("~"))
    source_sha = {role: item.get("sha256", "") for role, item in entry["files"].items()}
    started = time.time()
    if use_migraphx:
      script = Path(BASEDIR) / "openpilot/selfdrive/modeld/compile_migraphx.py"
      # The MIGraphX fused graph and sidecar are only built for 1920x1080.
      resolutions = MIGRAPHX_CAMERA_RESOLUTIONS
      base = f"{entry['model_key']}_driving_migraphx"
      import importlib.util
      interpreter = sys.executable
      # compile_migraphx only needs onnx + migraphx + numpy; if the project venv pruned onnx
      # use the system python (which has the ROCm migraphx bindings installed).
      if importlib.util.find_spec("onnx") is None and Path("/usr/bin/python3").is_file():
        interpreter = "/usr/bin/python3"
      cmd = [interpreter, str(script), "--onnx", str(files["supercombo"]), "--output-dir", tmp,
             "--artifact-name", base, "--camera-resolutions", *resolutions,
             "--frame-skip", str(frame_skip), "--force"]
      result = subprocess_runner(cmd, cwd=str(Path(BASEDIR)), env=env)
      if getattr(result, "returncode", 0) != 0:
        raise LocalSourceError(f"MIGraphX compilation failed (rc={getattr(result, 'returncode', '?')})")
      output = Path(tmp) / f"{base}_{resolutions[0]}.mxr"
      if not output.is_file():
        raise LocalSourceError("MIGraphX compiler did not produce an artifact")
      row = register_local_mxr_artifact(root, output, display_name=display_name or entry.get("name") or entry["model_key"],
                                        model_id=entry["model_key"], version=version, source_kind="onnx",
                                        source_sha256=source_sha, uses_external_gpu=bool(entry.get("big")))
      row = dict(row)
      row["compile_seconds"] = round(time.time() - started, 2)
      return row
    resolved_version = version or entry.get("version", DEFAULT_BEHAVIOR_VERSION)
    output = Path(tmp) / f"{entry['model_key']}_driving_tinygrad.pkl"
    cmd = compile_command(entry, files, output, version=resolved_version, camera_resolutions=camera_resolutions,
                          frame_skip=frame_skip)
    env["DEV"] = dev
    result = subprocess_runner(cmd, cwd=str(Path(BASEDIR)), env=env)
    if getattr(result, "returncode", 0) != 0:
      raise LocalSourceError(f"Model compilation failed (rc={getattr(result, 'returncode', '?')})")
    if not output.is_file():
      raise LocalSourceError("Model compiler did not produce an artifact")
    row = register_local_artifact(root, output, display_name=display_name or entry.get("name") or entry["model_key"],
                                  model_id=entry["model_key"], version=resolved_version, source_kind="onnx",
                                  source_sha256=source_sha, uses_external_gpu=bool(entry.get("big")))
    row = dict(row)
    row["compile_seconds"] = round(time.time() - started, 2)
    return row


def install_local_artifact_file(root: Path, artifact_path: Path, *, display_name: str, version: str | None = None,
                                kind: str = "pkl", model_id: str | None = None) -> dict:
  """Install an already-compiled artifact (tinygrad .pkl or fused MIGraphX .mxr + sidecar)."""
  path = Path(artifact_path)
  if kind == "auto":
    kind = "mxr" if path.suffix == ".mxr" else "pkl"
  if kind == "mxr":
    return register_local_mxr_artifact(root, path, display_name=display_name, model_id=model_id,
                                       version=version, source_kind="mxr", source_sha256={})
  if kind != "pkl":
    raise LocalSourceError(f"Unsupported local artifact kind: {kind}")
  return register_local_artifact(root, path, display_name=display_name, model_id=model_id,
                                 version=version or DEFAULT_BEHAVIOR_VERSION, source_kind=kind, source_sha256={})


def _local_artifact_ready(root: Path, mid: str, row: dict) -> bool:
  """Cheap presence/size check used by sync to skip rebuilding up-to-date local models."""
  try:
    if row.get("artifact_format") == MIGRAPHX_FORMAT:
      filename = row.get("artifact_filename")
      if not isinstance(filename, str) or not filename.endswith(".mxr"):
        return False
      base = root / mid / filename
      sidecar = base.with_name(base.name + ".json")
      if base.is_symlink() or sidecar.is_symlink() or not base.is_file() or not sidecar.is_file():
        return False
      if base.stat().st_size != row.get("artifact_size"):
        return False
      if row.get("sidecar_size") is not None and sidecar.stat().st_size != row["sidecar_size"]:
        return False
      if row.get("sidecar_sha256") and sha256_file(sidecar) != row["sidecar_sha256"]:
        return False
      return True
    path = root / mid / f"{mid}_driving_tinygrad.pkl"
    return not path.is_symlink() and path.is_file() and path.stat().st_size == row.get("artifact_size")
  except OSError:
    return False


def ensure_shipped_ch3_mxr(*, model_dir: Path | None = None, subprocess_runner=subprocess.run) -> Path | None:
  """Build/refresh the PC built-in ch3 MIGraphX artifact from the tracked ONNX source."""
  import importlib.util
  model_dir = Path(BASEDIR) / "openpilot/selfdrive/modeld/models" if model_dir is None else Path(model_dir)
  onnx_path = model_dir / "ch3_driving_supercombo.onnx"
  mxr_path = model_dir / "ch3_driving_migraphx_1920x1080.mxr"
  sidecar_path = model_dir / "ch3_driving_migraphx_1920x1080.mxr.json"
  script = Path(BASEDIR) / "openpilot/selfdrive/modeld/compile_migraphx.py"
  if not onnx_path.is_file():
    return None
  try:
    newest_input = max(onnx_path.stat().st_mtime_ns, script.stat().st_mtime_ns)
    fresh = (mxr_path.is_file() and not mxr_path.is_symlink() and sidecar_path.is_file() and not sidecar_path.is_symlink() and
             mxr_path.stat().st_size > 0 and sidecar_path.stat().st_size > 0 and
             mxr_path.stat().st_mtime_ns >= newest_input and sidecar_path.stat().st_mtime_ns >= newest_input)
  except OSError:
    fresh = False
  if fresh:
    return mxr_path
  interpreter = (sys.executable if importlib.util.find_spec("onnx") is not None or
                 not Path("/usr/bin/python3").is_file() else "/usr/bin/python3")
  cmd = [interpreter, str(script), "--onnx", str(onnx_path), "--output-dir", str(model_dir),
         "--artifact-name", "ch3_driving_migraphx", "--camera-resolutions", "1920x1080",
         "--frame-skip", "4", "--force"]
  print("[local_models] compiling built-in ch3 driving model (MIGraphX) ...", flush=True)
  result = subprocess_runner(cmd, cwd=str(Path(BASEDIR)))
  if getattr(result, "returncode", 0) != 0:
    raise LocalSourceError(f"Built-in ch3 MIGraphX compilation failed (rc={getattr(result, 'returncode', '?')})")
  if not (mxr_path.is_file() and sidecar_path.is_file()):
    raise LocalSourceError("Built-in ch3 MIGraphX compiler did not produce the .mxr and sidecar")
  return mxr_path


def sync_local_models(root: Path | None = None, *, backend: str = "auto", dev: str = "CPU:LLVM",
                      camera_resolutions: tuple[str, ...] = DEFAULT_CAMERA_RESOLUTIONS,
                      frame_skip: int = DEFAULT_FRAME_SKIP, roots: list[Path] | None = None,
                      subprocess_runner=subprocess.run, stamp_path: Path | None = None) -> list[dict]:
  """Compile/register discovered local ONNX sources that are new or changed since the last sync.

  This is the incremental entry point used by `scons -u`; already registered sources whose
  checksums, backend and artifact still match are skipped without running the compiler.
  """
  from openpilot.starpilot.models.manager import ROOT
  from openpilot.starpilot.models.local_models import local_catalog
  root = ROOT if root is None else Path(root)
  if backend not in ("auto", "migraphx", "tinygrad"):
    raise LocalSourceError(f"Unsupported compilation backend: {backend}")
  entries = discover_sources(roots)
  results: list[dict] = []
  if entries:
    from openpilot.selfdrive.modeld.migraphx_policy import migraphx_available
    has_migraphx = migraphx_available()
    registered = local_catalog(root)

    def wants_migraphx(entry: dict) -> bool:
      if backend == "migraphx":
        return True
      if backend == "tinygrad":
        return False
      return entry["model_type"] == "supercombo" and has_migraphx

    for entry in entries:
      mid = local_model_id(entry["model_key"])
      want_mxr = wants_migraphx(entry)
      if want_mxr and entry["model_type"] != "supercombo":
        raise LocalSourceError(f"MIGraphX backend supports single-file supercombo ONNX only: {entry['name']}")
      source_sha = {role: item.get("sha256", "") for role, item in entry["files"].items()}
      row = registered.get(mid)
      reason = None
      if row is None:
        reason = "not registered"
      elif row.get("source_sha256") != source_sha:
        reason = "source changed"
      elif want_mxr and row.get("artifact_format") != MIGRAPHX_FORMAT:
        reason = "backend changed to MIGraphX"
      elif not want_mxr and row.get("artifact_format") == MIGRAPHX_FORMAT:
        reason = "backend changed to tinygrad"
      elif not _local_artifact_ready(root, mid, row):
        reason = "artifact missing or corrupt"
      if reason is None:
        results.append({"id": mid, "name": row["name"], "version": row["version"], "up_to_date": True})
        continue
      print(f"[local_models] {reason}: compiling {entry.get('name') or entry['model_key']} "
            f"({entry['model_type']}, {'migraphx' if want_mxr else 'tinygrad'})", flush=True)
      row = compile_local_source(entry, root=root, version=None, dev=dev,
                                 backend="migraphx" if want_mxr else "tinygrad",
                                 camera_resolutions=camera_resolutions, frame_skip=frame_skip,
                                 subprocess_runner=subprocess_runner)
      results.append(dict(row))
  if stamp_path is not None:
    stamp = Path(stamp_path)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text("ok\n", encoding="utf-8")
  return results
