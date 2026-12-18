"""Online ONNX source catalog for PC model compilation.

The StarPilot driving-model PKLs are built from archived ONNX files stored in the
HuggingFace bucket ``StarPilot-Driving/StarPilot-Resources`` under ``onnx/<source_id>/``.
``scripts/model_source_map_v26.json`` maps our project's model ids to each model's
``source_id`` / input layout.  The bucket inventory is fetched online on demand so the
model manager can show our own model names without shipping a built-in pointer list.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener, urlopen
import uuid

from openpilot.common.basedir import BASEDIR

BUCKET_URL = "https://huggingface.co/buckets/StarPilot-Driving/StarPilot-Resources"
INVENTORY_URL = "https://huggingface.co/api/buckets/StarPilot-Driving/StarPilot-Resources/tree?recursive=true&limit=1000"
SOURCE_MAP_PATH = Path(BASEDIR) / "scripts" / "model_source_map_v26.json"
CATALOG_PATH = Path(BASEDIR) / "openpilot/starpilot/models/catalog-v26.json"
INVENTORY_FILE = "onnx_inventory.json"
UPSTREAM_ONNX_FILE = "upstream_onnx.json"
SOURCES_DIRNAME = "onnx_sources"
JOB_FILE = ".onnx-job.json"
INVENTORY_TTL_SECONDS = 6 * 3600
UPSTREAM_TTL_SECONDS = 6 * 3600
UPSTREAM_MODEL_PREFIXES = ("openpilot/selfdrive/modeld/models", "selfdrive/modeld/models")
UPSTREAM_RAW_URL = "https://raw.githubusercontent.com/commaai/openpilot/{ref}/{path}"
UPSTREAM_MEDIA_URL = "https://media.githubusercontent.com/media/commaai/openpilot/{ref}/{path}"
COMMA_MODELS_INDEX_URL = "https://huggingface.co/api/models/commaai/openpilot_driving_models/tree/main?recursive=true&limit=1000"
COMMA_MODELS_RESOLVE_URL = "https://huggingface.co/commaai/openpilot_driving_models/resolve/main/{path}"
COMMA_ONNX_SUFFIX = "/big_driving_supercombo.onnx"
COMMIT_PATCH_URL = "https://github.com/commaai/openpilot/commit/{ref}.patch"
# 官方 commaai/openpilot_driving_models 仓库里按 export-id/step 存放的大模型 ONNX；
# 没有 source_sha256 的目录条目用此表对应导出目录（可由提交说明/发布记录核对）。
COMMA_ONNX_EXPORTS = {
  "impala": "c5a2b4de-7dd6-407d-bb01-051c67e1716e/24576",
  "impala-1-1": "3b61cf0d-354e-4e73-b2a1-2abb5df26500/24576",
  "impala-1-2": "0468a55e-bf03-45c9-a32e-e5d05f42b412/24576",
  "impala-7b28765f": "7b28765f-05db-4829-9f83-ad42645e1906/24576",
  "springbock": "96459b27-133d-440c-9c50-3eb0f95bcb58/32768",
  "warthog": "f835f455-7196-4230-b07e-b2108db6ffb5/24576",
  "behaviorconditioning": "2830994e-d7c2-4b46-83df-48d01d2efcd3/24576",
  "cdm": "1a421175-db71-4e3d-9d62-e2166421b02b/12864",
  "fairytale": "e0623b24-06b0-46e7-9f2b-79d38cfea203/32768",
  "fairytale-v1-1": "3f1a78e6-9a79-4d85-b796-1cd573bd5a3a/32768",
  "fairytale2": "2e54b310-8aec-4921-940d-050e97d73506/24576",
  "lightspeed": "f22b8b34-0983-4185-a453-a87b73798d61/16384",
  "lightspeed2": "ea2f516f-f758-42be-a245-913bb818a64f/32768",
  "flipflop": "1365126a-e71e-4778-be00-8ab92dc82c09/12864",
  "mountaindewv1": "870a4823-d2ec-4b9a-8015-b947e9901fc7/12864",
  "mountaindewv2": "8d736683-fed4-4e48-96fd-eae5d9d5bc56/12864",
  "traintrack": "6b5b705f-4a05-4f30-9c37-9c51b8dc5ffc/12800",
  "cinquev3": "f78ed37d-afad-4dbc-8050-40ea885eedde/12864",
  "cheddar": "26ada517-d522-4c97-b358-c91c34bf40b1/16384",
}
COMMA_URL_PREFIXES = ("https://huggingface.co/commaai/openpilot_driving_models/resolve/main/",)
SUNNYPILOT_LFS_URL = "https://huggingface.co/buckets/sunnypilot/sunnypilot-lfs/resolve/sha256/{sha256}"
SUNNYPILOT_URL_PREFIXES = ("https://huggingface.co/buckets/sunnypilot/sunnypilot-lfs/resolve/sha256/",)
# SunnyPilot 官方模型清单（gh-pages）：bundle 里记录每个模型的 sunnypilot 仓库提交 ref；
# ONNX 是该提交里的 Git LFS 指针，对象托管在 sunnypilot/sunnypilot-lfs 桶（按 sha256 路径）。
# 目录清单缺 source 字段的模型（如 Chronos）用它做动态回退，静态 SUNNY_ONNX_SOURCES 只是兜底。
SUNNY_MODELS_MANIFEST_URL = "https://raw.githubusercontent.com/sunnypilot/sunnypilot-models/gh-pages/docs/driving_models{suffix}"
SUNNYPILOT_RAW_URL = "https://raw.githubusercontent.com/sunnypilot/sunnypilot/{ref}/{path}"
SUNNYPILOT_POINTER_PATHS = ("openpilot/selfdrive/modeld/models/driving_supercombo.onnx",
                            "selfdrive/modeld/models/driving_supercombo.onnx")
_SUNNY_MANIFEST_SUFFIXES = tuple(f"_v{v}.json" for v in range(30, 23, -1)) + (".json",)
# SunnyPilot 自己的模型（例如 Chronos）ONNX 源：GitHub 提交里是 Git LFS 指针，实际对象托管在
# sunnypilot/sunnypilot-lfs 桶（按 sha256 路径）。Chronos 是 stateful supercombo（new_img + state_*），
# 仍可由 compile_migraphx.py 融合编译为 PC MIGraphX .mxr。
SUNNY_ONNX_SOURCES = {
  "chronos": {
    "ref": "89881bd50b7501f90ebb5b9626b9b1271ed05b3b",
    "export": "6d42b5fc5ac6292796a204ff2288fe04/6000",
    "sha256": "546ae4ccc03b1ef7cf08c971eb78a8ae46976d79078e5296e49a466736ed3773",
    "size": 89833676,
  },
  "chronos-1-1": {
    "ref": "cc2fd49db586d9d01ef97d90a0fb98cbe11f92c2",
    "export": "5a16ac510c4319f6a3c824e0459234da/6000",
    "sha256": "cb378ef6182cc184bce539bd3868f4e4cf537e90d7520b3be58919e6cf4f3de1",
    "size": 89835686,
  },
}
_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")
ONNX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_EXPORT_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_EXPORT_STEP = re.compile(r"^[0-9]+$")
_EXPORT_REF = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/([0-9]+)")
_COMPILE_LOCK = "/tmp/driving_model.lock"
_MODEL_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_CACHE: dict[str, object] = {}


class OnnxSourceError(RuntimeError):
  pass


_COMMON_PROXY_PORTS = (7897, 7890, 7899, 10809, 8080, 8118, 8888, 8889)


def _tcp_open(host: str, port: int, timeout: float = 0.2) -> bool:
  try:
    with socket.create_connection((host, port), timeout=timeout):
      return True
  except OSError:
    return False


def _run_quiet(args: list[str]) -> str:
  try:
    result = subprocess.run(args, capture_output=True, text=True, timeout=0.5)
    return result.stdout.strip() if result.returncode == 0 else ""
  except (OSError, subprocess.SubprocessError):
    return ""


def _clean_proxy_value(value: str) -> str:
  value = value.strip().strip("'\"").strip()
  if not value:
    return ""
  if value.startswith(("http://", "https://")):
    return value
  return ""


def _system_proxy_url() -> str:
  """Read desktop system-proxy settings (GNOME gsettings / KDE kioslaverc)."""
  mode = _run_quiet(["gsettings", "get", "org.gnome.system.proxy", "mode"]).strip("'\"").strip()
  if mode == "manual":
    for key in ("https", "http"):
      host = _run_quiet(["gsettings", "get", f"org.gnome.system.proxy.{key}", "host"]).strip("'\"").strip()
      port_text = _run_quiet(["gsettings", "get", f"org.gnome.system.proxy.{key}", "port"]).strip()
      if host and port_text.isdigit() and 1 <= int(port_text) <= 65535:
        if host in ("0.0.0.0", "::"):
          host = "127.0.0.1"
        return f"http://{host}:{int(port_text)}"
  for exe in ("kreadconfig6", "kreadconfig5"):
    for key in ("httpsProxy", "httpProxy"):
      value = _run_quiet([exe, "--file", "kioslaverc", "--group", "Proxy Settings", "--key", key])
      if not value or value.lower() in ("false", "true", "none", "default"):
        continue
      match = re.match(r"^(?:https?://)?([^\s]+?)(?::|\s+)(\d{1,5})$", value)
      if match and 1 <= int(match.group(2)) <= 65535:
        host = match.group(1).split("/")[0]
        if host in ("0.0.0.0", "::"):
          host = "127.0.0.1"
        return f"http://{host}:{int(match.group(2))}"
  return ""


def _configured_proxy_ports() -> list[int]:
  """Read local mixed-port/HTTP proxy ports from common Clash/Mihomo config files."""
  home = Path.home()
  candidates = [
    home / ".config/clash/config.yaml",
    home / ".config/clash/mihomo.yaml",
    home / ".config/mihomo/config.yaml",
    home / ".config/clash-verge/clash-verge.yaml",
    home / ".config/clash-verge-rev/clash-verge.yaml",
  ]
  for directory in (
    home / ".config/clash-verge-rev",
    home / ".local/share/io.github.clash-verge-rev.clash-verge-rev",
    home / ".config/clash-verge",
  ):
    try:
      candidates.extend(sorted(directory.glob("**/*.yaml"))[:8])
      candidates.extend(sorted(directory.glob("**/*.yml"))[:8])
    except OSError:
      pass
  ports: list[int] = []
  seen: set[str] = set()
  for path in candidates:
    key = str(path)
    if key in seen:
      continue
    seen.add(key)
    try:
      if path.stat().st_size > 1024 * 1024:
        continue
      text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
      continue
    for line in text.splitlines():
      match = re.match(r"^(?:mixed-port|port)\s*:\s*(\d{1,5})\s*(?:#.*)?$", line)
      if match and 1 <= int(match.group(1)) <= 65535:
        ports.append(int(match.group(1)))
  return list(dict.fromkeys(ports))


def resolve_proxy_url() -> str:
  """Pick a proxy for ONNX metadata/downloads.

  Precedence: explicit ``STARPILOT_ONNX_PROXY`` > standard env proxy > desktop
  system proxy (GNOME/KDE) > proxy ports found in local Clash/Mihomo configs >
  common local HTTP proxy ports that are actually listening.  If no proxy is
  found the request falls back to a direct connection.
  """
  for key in ("STARPILOT_ONNX_PROXY", "https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"):
    value = _clean_proxy_value(os.environ.get(key, ""))
    if value:
      return value
  for key in ("all_proxy", "ALL_PROXY"):
    value = _clean_proxy_value(os.environ.get(key, ""))
    if value:
      return value
  system = _system_proxy_url()
  if system:
    return system
  for port in _configured_proxy_ports() or ():
    if _tcp_open("127.0.0.1", port):
      return f"http://127.0.0.1:{port}"
  for port in _COMMON_PROXY_PORTS:
    if _tcp_open("127.0.0.1", port):
      return f"http://127.0.0.1:{port}"
  return ""


def open_url(url: str, timeout: int = 40):
  proxy = resolve_proxy_url()
  if not proxy:
    return urlopen(url, timeout=timeout)
  opener = build_opener(ProxyHandler({"http": proxy, "https": proxy}))
  return opener.open(url, timeout=timeout)


def _atomic_json(path: Path, value: dict) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
  try:
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
      json.dump(value, stream, indent=2)
      stream.write("\n")
    os.replace(temporary, path)
  except BaseException:
    try:
      os.unlink(temporary)
    except OSError:
      pass
    raise


def _load_json(path: Path):
  try:
    return json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return None


def load_source_map() -> dict:
  if "source_map" not in _CACHE:
    data = _load_json(SOURCE_MAP_PATH)
    _CACHE["source_map"] = data if isinstance(data, dict) else {}
  return _CACHE["source_map"]


def _upstream_ref(row: dict, src: dict | None) -> str:
  candidates = []
  if isinstance(src, dict):
    candidates.append(src.get("ref"))
  candidates.append(row.get("source_url"))
  for value in candidates:
    if not isinstance(value, str):
      continue
    value = value.strip()
    if _GIT_SHA.fullmatch(value):
      return value
    match = re.search(r"/commit/([0-9a-f]{40})\b", value)
    if match:
      return match.group(1)
  return ""


def _load_upstream_index(root: Path | None) -> dict | None:
  if root is None:
    return None
  path = Path(root) / UPSTREAM_ONNX_FILE
  try:
    stat = path.stat()
    if path.is_symlink() or not path.is_file():
      return None
    key = (str(path), stat.st_size, stat.st_mtime_ns)
  except OSError:
    return None
  cached = _CACHE.get("upstream_index")
  if isinstance(cached, tuple) and cached[0] == key:
    return cached[1]
  data = _load_json(path)
  result = None
  if isinstance(data, dict) and data.get("schemaVersion") == 1 and type(data.get("fetchedAt")) in (int, float) and isinstance(data.get("models"), dict):
    models = {}
    for mid, entry in data["models"].items():
      f = entry.get("file") if isinstance(entry, dict) else None
      if not isinstance(mid, str) or not _MODEL_ID.fullmatch(mid) or not isinstance(f, dict):
        continue
      name, item_path, size, sha, url = f.get("name"), f.get("path"), f.get("size"), f.get("sha256"), f.get("url")
      if (not isinstance(name, str) or "/" in name or "\\" in name or not name.endswith(".onnx") or
          not isinstance(item_path, str) or not item_path.startswith(f"onnx/{mid}/") or
          type(size) is not int or size <= 0 or not isinstance(sha, str) or not ONNX_SHA256.fullmatch(sha) or
          not isinstance(url, str) or not (url.startswith("https://media.githubusercontent.com/media/commaai/openpilot/") or
                                            url.startswith(COMMA_URL_PREFIXES) or url.startswith(SUNNYPILOT_URL_PREFIXES))):
        continue
      models[mid] = {"file": {"name": name, "path": item_path, "size": size, "sha256": sha, "url": url}}
    result = {"schemaVersion": 1, "fetchedAt": data["fetchedAt"], "models": models}
  _CACHE["upstream_index"] = (key, result)
  return result


def _parse_lfs_pointer(head: bytes) -> tuple[str, int] | None:
  try:
    text = head.decode("ascii")
  except UnicodeDecodeError:
    return None
  if not text.startswith("version https://git-lfs.github.com/spec/v1"):
    return None
  fields = {}
  for line in text.splitlines():
    if " " in line:
      key, value = line.split(" ", 1)
      fields[key] = value.strip()
  oid = fields.get("oid", "").removeprefix("sha256:")
  try:
    size = int(fields["size"])
  except (KeyError, ValueError):
    return None
  if not ONNX_SHA256.fullmatch(oid) or size <= 0:
    return None
  return oid, size


def _probe_upstream_onnx(opener, ref: str, filename: str, expected_sha256: set[str]) -> dict | None:
  for prefix in UPSTREAM_MODEL_PREFIXES:
    git_path = f"{prefix}/{filename}"
    raw_url = UPSTREAM_RAW_URL.format(ref=ref, path=git_path)
    head = None
    last_error: Exception | None = None
    for attempt in range(3):
      try:
        with opener(raw_url, timeout=15) as response:
          head = response.read(512)
        last_error = None
        break
      except HTTPError as error:
        if error.code == 404:
          head = None
          last_error = None
          break
        last_error = error
      except Exception as error:
        last_error = error
      if attempt < 2:
        time.sleep(0.5 * (attempt + 1))
    if last_error is not None:
      raise OnnxSourceError(f"Could not query upstream ONNX source: {last_error}") from last_error
    if head is None:
      continue
    pointer = _parse_lfs_pointer(head)
    if pointer is None:
      return None
    sha256, size = pointer
    if expected_sha256 and sha256 not in expected_sha256:
      return None
    return {"ref": ref, "upstream_path": git_path, "size": size, "sha256": sha256,
            "url": UPSTREAM_MEDIA_URL.format(ref=ref, path=git_path)}
  return None


def fetch_comma_driving_models(opener=None, *, retries: int = 3) -> dict[str, dict]:
  """Fetch the official commaai/openpilot_driving_models repository index (UUID/step/big_driving_supercombo.onnx)."""
  opener = open_url if opener is None else opener
  last_error: Exception | None = None
  for attempt in range(retries):
    try:
      with opener(COMMA_MODELS_INDEX_URL, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))
      if not isinstance(data, list):
        raise OnnxSourceError("Invalid official driving model index")
      files = {}
      for item in data:
        if not isinstance(item, dict) or item.get("type") != "file":
          continue
        path = item.get("path")
        if not isinstance(path, str) or not path.endswith(COMMA_ONNX_SUFFIX):
          continue
        parts = path.split("/")
        if len(parts) != 3 or not _EXPORT_UUID.fullmatch(parts[0]) or not _EXPORT_STEP.fullmatch(parts[1]):
          continue
        lfs = item.get("lfs")
        sha = lfs.get("oid") if isinstance(lfs, dict) else None
        size = item.get("size")
        if not isinstance(sha, str) or not ONNX_SHA256.fullmatch(sha) or type(size) is not int or size <= 0:
          continue
        files[path] = {"sha256": sha, "size": size}
      if not files:
        raise OnnxSourceError("Official driving model index has no ONNX sources")
      return files
    except Exception as error:
      last_error = error
      if attempt + 1 < retries:
        time.sleep(0.5 * (attempt + 1))
  raise OnnxSourceError(f"Could not fetch official driving model index: {last_error}") from last_error


def _comma_export_for(opener, row: dict, ref: str, comma_files: dict[str, dict]) -> str | None:
  """Resolve a catalog row to an official comma export path (UUID/step/big_driving_supercombo.onnx)."""
  mid = row.get("id")
  digests = row.get("source_sha256")
  expected = {value for value in digests.values() if isinstance(value, str)} if isinstance(digests, dict) else set()
  export = COMMA_ONNX_EXPORTS.get(mid) if isinstance(mid, str) else None
  if isinstance(export, str):
    candidate = f"{export}{COMMA_ONNX_SUFFIX}"
    meta = comma_files.get(candidate)
    if meta is not None and (not expected or meta["sha256"] in expected):
      return candidate
  if expected:
    for path, meta in comma_files.items():
      if meta["sha256"] in expected:
        return path
  if isinstance(ref, str) and row.get("source_url"):
    # 上游 comma 提交说明里记录了本次导出的 UUID/step，例如 "Impala model: <uuid>/24576"。
    try:
      with opener(COMMIT_PATCH_URL.format(ref=ref), timeout=20) as response:
        head = response.read(4096).decode("utf-8", errors="replace")
      match = _EXPORT_REF.search(head)
      if match:
        candidate = f"{match.group(1)}/{match.group(2)}{COMMA_ONNX_SUFFIX}"
        meta = comma_files.get(candidate)
        if meta is not None and (not expected or meta["sha256"] in expected):
          return candidate
    except Exception:
      pass
  return None


def _normalize_model_key(value) -> str:
  return re.sub(r"[^0-9a-z]+", " ", str(value or "").strip().lower()).strip()


def _sunnypilot_model_index(opener) -> list:
  """Fetch and merge SunnyPilot's official model manifests (all published versions).

  Newer manifest versions can drop older branches' bundles (e.g. Chronos only lives in
  v27), so every parsable version is merged instead of returning the first hit.
  """
  merged, seen, last_error = [], set(), None
  for suffix in _SUNNY_MANIFEST_SUFFIXES:
    url = SUNNY_MODELS_MANIFEST_URL.format(suffix=suffix)
    try:
      with opener(url, timeout=20) as response:
        data = json.loads(response.read().decode("utf-8"))
    except Exception as error:
      last_error = error
      continue
    bundles = data.get("bundles") if isinstance(data, dict) else None
    if not isinstance(bundles, list):
      continue
    for bundle in bundles:
      if not isinstance(bundle, dict):
        continue
      key = (bundle.get("short_name"), bundle.get("display_name"), bundle.get("ref"))
      if key in seen:
        continue
      seen.add(key)
      merged.append(bundle)
  if merged:
    return merged
  raise OnnxSourceError(f"Could not fetch SunnyPilot model manifest: {last_error}")


def _match_sunnypilot_bundle(row: dict, bundles: list) -> dict | None:
  """Match a catalog row to a SunnyPilot bundle by model name/id (exact first, then prefix)."""
  names = [key for key in (_normalize_model_key(row.get("name")), _normalize_model_key(row.get("id"))) if key]
  big = bool(row.get("uses_external_gpu"))
  best = best_len = None
  for bundle in bundles:
    if not isinstance(bundle, dict) or not _GIT_SHA.fullmatch(str(bundle.get("ref") or "")):
      continue
    if bool(bundle.get("is_big")) != big:
      continue
    for key in (bundle.get("display_name"), bundle.get("short_name"), bundle.get("id")):
      normalized = _normalize_model_key(key)
      if not normalized:
        continue
      if normalized in names:
        return bundle
      for name in names:
        if name and normalized.startswith(name + " ") and (best_len is None or len(normalized) < best_len):
          best, best_len = bundle, len(normalized)
  return best


def _sunnypilot_onnx_entry(opener, row: dict, state: dict) -> dict | None:
  """Resolve a manifest row to a SunnyPilot repo ONNX via its official model manifest."""
  if not state["loaded"]:
    state["loaded"] = True
    try:
      state["bundles"] = _sunnypilot_model_index(opener)
    except Exception as error:
      state["error"] = error
  if not isinstance(state.get("bundles"), list):
    return None
  bundle = _match_sunnypilot_bundle(row, state["bundles"])
  if bundle is None:
    return None
  ref = bundle["ref"]
  for path in SUNNYPILOT_POINTER_PATHS:
    url = SUNNYPILOT_RAW_URL.format(ref=ref, path=path)
    try:
      with opener(url, timeout=15) as response:
        head = response.read(512)
    except HTTPError as error:
      if error.code == 404:
        continue
      raise OnnxSourceError(f"Could not query SunnyPilot ONNX source: {error.code}") from error
    except Exception as error:
      raise OnnxSourceError(f"Could not query SunnyPilot ONNX source: {error}") from error
    pointer = _parse_lfs_pointer(head)
    if pointer is None:
      return None
    sha256, size = pointer
    mid = row.get("id")
    name = f"{mid}_driving_supercombo.onnx"
    return {"source": "sunny", "ref": ref, "bundle": bundle.get("display_name", ""),
            "file": {"name": name, "path": f"onnx/{mid}/{name}", "size": size, "sha256": sha256,
                     "url": SUNNYPILOT_LFS_URL.format(sha256=sha256)}}
  return None


def refresh_upstream_index(root: Path, *, opener=None, force: bool = False) -> dict:
  """Index official upstream ONNX sources for catalog models missing from the bucket archive.

  Sources:
  1. commaai/openpilot_driving_models (Hugging Face): official big driving ONNX exports
     stored as <uuid>/<step>/big_driving_supercombo.onnx (matched by manifest
     source_sha256, known export mapping, or the upstream commit's export id).
  2. Before 2026-09-16 commaai/openpilot also stored big_driving_supercombo.onnx in git;
     the PKL rebuild scripts map older models to a commit via model_source_map ``ref``.
  3. SunnyPilot's official model manifest (sunnypilot/sunnypilot-models) for models it
     publishes (e.g. Chronos) when the StarPilot manifest carries no source fields:
     match by model name, read the bundle's sunnypilot commit ref, then resolve the
     driving_supercombo.onnx LFS pointer in that commit (object lives in the
     sunnypilot/sunnypilot-lfs bucket).
  """
  root = Path(root)
  cached = _load_upstream_index(root)
  now = time.time()
  if not force and cached is not None and 0 <= now - cached["fetchedAt"] < UPSTREAM_TTL_SECONDS:
    return cached
  inventory = load_inventory(root)
  bucket_sources = (inventory or {}).get("sources", {}) if isinstance(inventory, dict) else {}
  source_map = load_source_map()
  from openpilot.starpilot.models.catalog import BUNDLED_CURRENT, DEFAULT_SMALL
  opener = open_url if opener is None else opener
  comma_files = fetch_comma_driving_models(opener)
  sunny_state = {"loaded": False, "bundles": None, "error": None}
  models = {}
  for row in load_catalog_rows(root):
    mid = row.get("id")
    if not isinstance(mid, str) or not _MODEL_ID.fullmatch(mid) or mid in (DEFAULT_SMALL, BUNDLED_CURRENT):
      continue
    src = source_map.get(mid)
    if isinstance(src, dict) and (src.get("input_format") or "supercombo") != "supercombo":
      continue
    source_id = src.get("source_id") if isinstance(src, dict) and isinstance(src.get("source_id"), str) else mid
    if bucket_sources.get(source_id):
      continue
    try:
      ref = _upstream_ref(row, src if isinstance(src, dict) else None)
      comma_path = _comma_export_for(opener, row, ref, comma_files)
      if comma_path is not None:
        meta = comma_files[comma_path]
        name = f"{mid}_driving_supercombo.onnx"
        models[mid] = {"source": "comma", "export": comma_path[:-len(COMMA_ONNX_SUFFIX)],
                       "file": {"name": name, "path": f"onnx/{mid}/{name}", "size": meta["size"],
                                "sha256": meta["sha256"], "url": COMMA_MODELS_RESOLVE_URL.format(path=comma_path)}}
        continue
      sunny = SUNNY_ONNX_SOURCES.get(mid)
      if isinstance(sunny, dict):
        name = f"{mid}_driving_supercombo.onnx"
        models[mid] = {"source": "sunny", "ref": sunny["ref"], "export": sunny["export"],
                       "file": {"name": name, "path": f"onnx/{mid}/{name}", "size": sunny["size"],
                                "sha256": sunny["sha256"], "url": SUNNYPILOT_LFS_URL.format(sha256=sunny["sha256"])}}
        continue
      sunny_entry = _sunnypilot_onnx_entry(opener, row, sunny_state)
      if sunny_entry is not None:
        models[mid] = sunny_entry
        continue
      if not ref:
        continue
      filename = "big_driving_supercombo.onnx" if row.get("uses_external_gpu") else "driving_supercombo.onnx"
      digests = row.get("source_sha256")
      expected = {value for value in digests.values() if isinstance(value, str)} if isinstance(digests, dict) else set()
      found = _probe_upstream_onnx(opener, ref, filename, expected)
      if found is None:
        continue
      name = f"{mid}_driving_supercombo.onnx"
      found["file"] = {"name": name, "path": f"onnx/{mid}/{name}", "size": found["size"],
                       "sha256": found["sha256"], "url": found["url"]}
      models[mid] = found
    except Exception as error:
      # 单个模型的上游解析失败（临时网络错误等）只跳过该模型，不拖累本轮其它模型。
      logging.warning("Could not resolve upstream ONNX for %s: %s", mid, error)
      continue
  index = {"schemaVersion": 1, "fetchedAt": int(now), "models": models}
  _atomic_json(root / UPSTREAM_ONNX_FILE, index)
  return index


def load_catalog_rows(root: Path | None = None) -> list[dict]:
  if "catalog" not in _CACHE:
    data = _load_json(CATALOG_PATH)
    rows = data.get("models") if isinstance(data, dict) else None
    _CACHE["catalog"] = rows if isinstance(rows, list) else []
  bundled = _CACHE["catalog"]
  if root is None:
    return bundled
  # Overlay the refreshed online catalog manifest (root/catalog.json) so newly released project
  # models (not present in the bundled catalog) are listed too.
  path = Path(root) / "catalog.json"
  try:
    stat = path.stat()
    if path.is_symlink() or not path.is_file():
      return bundled
    key = (str(path), stat.st_size, stat.st_mtime_ns)
  except OSError:
    return bundled
  cached = _CACHE.get("merged_catalog")
  if isinstance(cached, tuple) and cached[0] == key:
    return cached[1]
  rows = bundled
  try:
    from openpilot.starpilot.models.manager import validate_manifest
    remote = validate_manifest(_load_json(path))
    merged = {row["id"]: row for row in bundled if isinstance(row, dict) and isinstance(row.get("id"), str)}
    merged.update(remote)
    rows = list(merged.values())
  except (OSError, ValueError, TypeError, KeyError):
    rows = bundled
  _CACHE["merged_catalog"] = (key, rows)
  return rows


def _validate_inventory(data) -> dict | None:
  if not isinstance(data, dict) or data.get("schemaVersion") != 1 or not isinstance(data.get("sources"), dict):
    return None
  sources = {}
  for sid, files in data["sources"].items():
    if not isinstance(sid, str) or not isinstance(files, list):
      continue
    clean = []
    for item in files:
      if not isinstance(item, dict):
        continue
      name, path, size = item.get("name"), item.get("path"), item.get("size")
      if (not isinstance(name, str) or "/" in name or "\\" in name or not name.endswith(".onnx") or
          not isinstance(path, str) or not path.startswith(f"onnx/{sid}/") or
          type(size) is not int or size <= 0):
        continue
      clean.append({"name": name, "path": path, "size": size})
    if clean:
      sources[sid] = sorted(clean, key=lambda x: x["name"])
  return {"schemaVersion": 1, "fetchedAt": data.get("fetchedAt", 0), "sources": sources}


def load_inventory(root: Path) -> dict | None:
  return _validate_inventory(_load_json(Path(root) / INVENTORY_FILE))


def inventory_fresh(inventory: dict | None, *, now: float | None = None) -> bool:
  if not isinstance(inventory, dict):
    return False
  fetched = inventory.get("fetchedAt")
  now = time.time() if now is None else now
  return type(fetched) in (int, float) and 0 <= now - fetched < INVENTORY_TTL_SECONDS


def fetch_inventory(opener=None, *, max_pages: int = 40, retries: int = 3) -> list[dict]:
  """Fetch the recursive HuggingFace bucket inventory (paginated via Link headers)."""
  opener = open_url if opener is None else opener
  url, objects, pages = INVENTORY_URL, [], 0
  while url and pages < max_pages:
    pages += 1
    last_error: Exception | None = None
    link = ""
    for attempt in range(retries):
      try:
        with opener(url, timeout=40) as response:
          payload = response.read()
          link = response.headers.get("Link", "") if getattr(response, "headers", None) is not None else ""
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, list):
          raise OnnxSourceError("Invalid ONNX inventory response")
        last_error = None
        break
      except Exception as error:
        last_error = error
        if attempt + 1 < retries:
          time.sleep(0.5 * (attempt + 1))
    if last_error is not None:
      raise OnnxSourceError(f"Could not fetch online ONNX inventory: {last_error}") from last_error
    objects.extend(item for item in data if isinstance(item, dict))
    match = re.search(r'<([^>]+)>;\s*rel="next"', link)
    url = match.group(1) if match else None
  return objects


def refresh_inventory(root: Path, opener=None) -> dict:
  objects = fetch_inventory(open_url if opener is None else opener)
  sources: dict[str, list[dict]] = {}
  for obj in objects:
    path = obj.get("path")
    if obj.get("type") != "file" or not isinstance(path, str) or not path.endswith(".onnx") or not path.startswith("onnx/"):
      continue
    parts = path.split("/")
    if len(parts) != 3:
      continue
    sid, name = parts[1], parts[2]
    size = obj.get("size")
    if type(size) is not int or size <= 0:
      continue
    sources.setdefault(sid, []).append({"name": name, "path": path, "size": size})
  for files in sources.values():
    files.sort(key=lambda item: item["name"])
  inventory = {"schemaVersion": 1, "fetchedAt": int(time.time()), "sources": sources}
  _atomic_json(Path(root) / INVENTORY_FILE, inventory)
  return inventory


def _role_for(filename: str) -> str | None:
  lower = filename.lower()
  if "supercombo" in lower:
    return "supercombo"
  if "off_policy" in lower:
    return "off_policy"
  if "on_policy" in lower:
    return "on_policy"
  if "policy" in lower:
    return "policy"
  if "vision" in lower:
    return "vision"
  return None


def model_type_from_files(input_format: str, files: list[dict]) -> tuple[str | None, str]:
  roles = {_role_for(item["name"]) for item in files}
  if "supercombo" in roles:
    return "supercombo", ""
  if "vision" in roles and "on_policy" in roles and "off_policy" in roles:
    return "vision_multi_policy", ""
  if "vision" in roles and "policy" in roles:
    return "vision_policy", ""
  if input_format == "supercombo":
    return None, "ONNX source is not a single supercombo file"
  return None, "ONNX source layout is missing vision/policy components"


def _source_dir(root: Path, model_id: str) -> Path:
  if not isinstance(model_id, str) or not _MODEL_ID.fullmatch(model_id):
    raise OnnxSourceError("Invalid ONNX model id")
  return Path(root) / SOURCES_DIRNAME / model_id


def _download_state(root: Path, model_id: str, files: list[dict]) -> bool:
  if not files:
    return False
  directory = _source_dir(root, model_id)
  for item in files:
    path = directory / item["name"]
    try:
      if path.is_symlink() or not path.is_file() or path.stat().st_size != item["size"]:
        return False
    except OSError:
      return False
  return True


def build_entries(root: Path, *, inventory: dict | None = None, local_rows: dict | None = None) -> list[dict]:
  """Build ONNX source entry metadata for all project catalog models that map to a source_id."""
  inventory = load_inventory(root) if inventory is None else inventory
  sources = inventory.get("sources", {}) if isinstance(inventory, dict) else {}
  source_map = load_source_map()
  local_ids = set(local_rows or ())
  from openpilot.starpilot.models.catalog import BUNDLED_CURRENT, DEFAULT_SMALL
  from openpilot.starpilot.models.local_models import local_model_id
  entries = []
  for row in load_catalog_rows(root):
    model_id = row.get("id")
    if not isinstance(model_id, str) or not _MODEL_ID.fullmatch(model_id) or not isinstance(row.get("name"), str):
      continue
    if model_id in (DEFAULT_SMALL, BUNDLED_CURRENT):
      continue
    src = source_map.get(model_id)
    # Models not in the local source map (e.g. newly released online catalog models) map to a
    # source_id equal to their project id; infer the input layout from the archived files.
    source_id = src.get("source_id") if isinstance(src, dict) else model_id
    if not isinstance(source_id, str) or not _MODEL_ID.fullmatch(source_id):
      continue
    files = list(sources.get(source_id, []))
    if isinstance(src, dict):
      input_format = src.get("input_format") if src.get("input_format") in ("supercombo", "split") else "supercombo"
    else:
      roles = {_role_for(item["name"]) for item in files}
      input_format = "supercombo" if not files or "supercombo" in roles else "split"
    # Only single-file supercombo models are supported by the MIGraphX compile path.
    if input_format != "supercombo":
      continue
    if files:
      model_type, type_reason = model_type_from_files(input_format, files)
      available = model_type == "supercombo"
      reason = "" if available else (type_reason or "Only single-file supercombo ONNX is supported")
    else:
      upstream = _load_upstream_index(root)
      upstream_file = ((upstream or {}).get("models") or {}).get(model_id, {}).get("file")
      if isinstance(upstream_file, dict):
        files = [upstream_file]
        model_type, available, reason = "supercombo", True, ""
      else:
        model_type, available, reason = None, False, "ONNX source is not archived online"
    try:
      local_id = local_model_id(model_id)
      compiled = local_id in local_ids
    except Exception:
      local_id, compiled = "", False
    entries.append({
      "id": model_id,
      "name": row["name"],
      "version": row.get("version", ""),
      "series": row.get("series", ""),
      "released": row.get("released", ""),
      "big": bool(row.get("uses_external_gpu")),
      "source_id": source_id,
      "input_format": input_format,
      "model_type": model_type,
      "files": files,
      "available": available,
      "reason": reason,
      "size": sum(item["size"] for item in files),
      "downloaded": _download_state(root, model_id, files),
      "compiled_model_id": local_id,
      "compiled": compiled,
    })
  return entries


def source_url(path: str) -> str:
  return f"{BUCKET_URL}/resolve/{quote(path, safe='/')}"


def format_rate(rate: float) -> str:
  try:
    value = max(0.0, float(rate))
  except (TypeError, ValueError):
    return ""
  if value <= 0:
    return ""
  units = ("B/s", "KB/s", "MB/s", "GB/s")
  unit = 0
  while value >= 1024 and unit < len(units) - 1:
    value /= 1024
    unit += 1
  if unit == 0:
    return f"{value:.0f} B/s"
  return f"{value:.1f} {units[unit]}"


def download_source(root: Path, entry: dict, *, opener=None, on_progress=None, cancel=None) -> list[Path]:
  opener = open_url if opener is None else opener
  model_id = entry.get("id")
  files = entry.get("files") or []
  if not entry.get("available") or not files:
    raise OnnxSourceError(entry.get("reason") or "ONNX source is not available")
  directory = _source_dir(root, model_id)
  directory.mkdir(parents=True, exist_ok=True)
  total = sum(item["size"] for item in files)
  if shutil.disk_usage(root).free < total + 256 * 1024 * 1024:
    raise OnnxSourceError("Not enough storage for this ONNX source")
  received_total = 0
  results = []
  rate = 0.0
  sampled_at, sampled_bytes = time.monotonic(), 0
  for item in files:
    target = directory / item["name"]
    try:
      if target.is_file() and not target.is_symlink() and target.stat().st_size == item["size"]:
        received_total += item["size"]
        results.append(target)
        continue
    except OSError:
      pass
    part = target.with_name(f".{target.name}.part")
    error: Exception | None = None
    for attempt in range(3):
      try:
        with opener(item.get("url") or source_url(item["path"]), timeout=60) as response, part.open("wb") as sink:
          received = 0
          while data := response.read(1024 * 1024):
            if cancel is not None and cancel():
              raise OnnxSourceError("ONNX download cancelled")
            sink.write(data)
            received += len(data)
            if received > item["size"]:
              raise OnnxSourceError("ONNX source exceeds its declared size")
            now = time.monotonic()
            if now - sampled_at >= 0.5:
              current = received_total + received
              instant = (current - sampled_bytes) / (now - sampled_at)
              rate = instant if rate == 0 else rate * 0.7 + instant * 0.3
              sampled_at, sampled_bytes = now, current
            if on_progress is not None:
              on_progress({"phase": "downloading", "name": item["name"], "received": received_total + received,
                           "total": total, "rate": int(rate)})
        if part.stat().st_size != item["size"]:
          raise OnnxSourceError("ONNX source size mismatch")
        expected_sha = item.get("sha256")
        if isinstance(expected_sha, str) and expected_sha and _sha256(part) != expected_sha:
          raise OnnxSourceError("ONNX source hash mismatch")
        os.replace(part, target)
        error = None
        break
      except OnnxSourceError as exc:
        if str(exc) == "ONNX download cancelled":
          raise
        error = exc
      except Exception as exc:
        error = exc
      finally:
        try:
          part.unlink()
        except OSError:
          pass
      if attempt < 2:
        time.sleep(0.5 * (attempt + 1))
    if error is not None:
      raise OnnxSourceError(f"ONNX download failed: {error}") from error
    received_total += item["size"]
    results.append(target)
  if on_progress is not None:
    on_progress({"phase": "installing", "received": total, "total": total})
  return results


def delete_source(root: Path, model_id: str) -> bool:
  directory = _source_dir(root, model_id)
  try:
    if directory.is_symlink():
      directory.unlink()
      return True
    if directory.is_dir():
      shutil.rmtree(directory)
      return True
  except OSError as error:
    raise OnnxSourceError(f"Could not delete ONNX source: {error}") from error
  return False


def _sha256(path: Path) -> str:
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def compile_source(root: Path, model_id: str, *, on_progress=None, subprocess_runner=None) -> dict:
  """Compile a downloaded ONNX source with MIGraphX (supercombo) or tinygrad (split)."""
  entries = {entry["id"]: entry for entry in build_entries(root)}
  entry = entries.get(model_id)
  if entry is None:
    raise OnnxSourceError("Unknown ONNX model")
  if not entry["available"]:
    raise OnnxSourceError(entry.get("reason") or "ONNX source is not available")
  if not entry["downloaded"]:
    raise OnnxSourceError("Download the ONNX source first")
  if entry["model_type"] != "supercombo":
    raise OnnxSourceError(entry.get("reason") or "Only single-file supercombo ONNX is supported")
  directory = _source_dir(root, model_id)
  local_files: dict[str, dict] = {}
  for item in entry["files"]:
    role = _role_for(item["name"])
    if role is None:
      raise OnnxSourceError(f"Unsupported ONNX component: {item['name']}")
    if role in local_files:
      raise OnnxSourceError(f"Ambiguous ONNX component: {role}")
    path = directory / item["name"]
    if not path.is_file():
      raise OnnxSourceError("Download the ONNX source first")
    local_files[role] = {"kind": "local", "path": str(path), "sha256": _sha256(path), "size": item["size"]}
  source_entry = {
    "model_key": model_id,
    "name": entry["name"],
    "model_type": entry["model_type"],
    "version": entry["version"],
    "big": bool(entry.get("big")),
    "files": local_files,
    "source_root": str(directory),
    "needs_download": False,
  }
  backend = "migraphx"
  if on_progress is not None:
    on_progress({"phase": "compiling", "backend": backend})
  from openpilot.starpilot.models.local_sources import compile_local_source
  kwargs = {"subprocess_runner": subprocess_runner} if subprocess_runner is not None else {}
  with Path(_COMPILE_LOCK).open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
      return compile_local_source(source_entry, root=root, version=entry["version"], backend=backend,
                                  display_name=entry["name"], **kwargs)
    finally:
      fcntl.flock(lock, fcntl.LOCK_UN)


def read_job(root: Path) -> dict | None:
  data = _load_json(Path(root) / JOB_FILE)
  if (not isinstance(data, dict) or data.get("schemaVersion") != 1 or not isinstance(data.get("jobId"), str) or
      not re.fullmatch(r"[0-9a-f]{32}", data["jobId"]) or data.get("operation") not in ("download", "compile") or
      not isinstance(data.get("model"), str) or data.get("state") not in ("running", "completed", "failed", "interrupted")):
    return None
  return data


def write_job(root: Path, job: dict) -> None:
  _atomic_json(Path(root) / JOB_FILE, job)


def make_job(operation: str, model_id: str) -> dict:
  return {"schemaVersion": 1, "jobId": uuid.uuid4().hex, "operation": operation, "model": model_id,
          "state": "running", "progress": "", "detail": {}, "startedAt": time.time(), "finishedAt": 0, "error": ""}
