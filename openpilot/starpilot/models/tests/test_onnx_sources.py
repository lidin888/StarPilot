import io
import json
from pathlib import Path
import time

import pytest

from openpilot.starpilot.models import manager, onnx_sources
from openpilot.starpilot.ui import models_state


class _Response(io.BytesIO):
  def __init__(self, data: bytes, headers: dict | None = None):
    super().__init__(data)
    self.headers = headers or {}

  def __enter__(self):
    return self

  def __exit__(self, *args):
    return False


def _write_inventory(root: Path, sources: dict) -> None:
  inventory = {"schemaVersion": 1, "fetchedAt": int(time.time()), "sources": sources}
  (root / onnx_sources.INVENTORY_FILE).write_text(json.dumps(inventory))


def _source_entry(name: str, size: int, path: str) -> dict:
  return {"name": name, "path": path, "size": size}


def test_build_entries_maps_project_names_to_archived_onnx(tmp_path):
  _write_inventory(tmp_path, {
    "cinquev3": [_source_entry("cinquev3_driving_supercombo.onnx", 10, "onnx/cinquev3/cinquev3_driving_supercombo.onnx")],
    "tr1422": [_source_entry("tr1422_driving_vision.onnx", 4, "onnx/tr1422/tr1422_driving_vision.onnx"),
               _source_entry("tr1422_driving_policy.onnx", 5, "onnx/tr1422/tr1422_driving_policy.onnx")],
  })
  entries = {entry["id"]: entry for entry in onnx_sources.build_entries(tmp_path)}
  cinque = entries["cinquev3"]
  assert cinque["name"] == "Cinque v3 👀📡"
  assert cinque["version"] == "v16" and cinque["big"] is True
  assert cinque["input_format"] == "supercombo" and cinque["model_type"] == "supercombo"
  assert cinque["available"] and cinque["size"] == 10 and not cinque["downloaded"]
  assert cinque["compiled_model_id"] == "local_cinquev3"
  # Split vision/policy models are intentionally excluded: only single-file supercombo models are listed.
  assert "tr14223" not in entries
  assert all(entry["input_format"] == "supercombo" for entry in entries.values())
  # The anchor model is not in source_map (it is built in), so no source row is created for it.
  assert "ch3" not in entries
  # Models without an archived ONNX answer stay visible as unavailable.
  lebowski = entries["lebowski3"]
  assert not lebowski["available"] and "not archived" in lebowski["reason"]


def test_fetch_inventory_paginates_and_refresh_writes_cache(tmp_path):
  pages = [
    [{"type": "file", "path": "onnx/cinquev3/cinquev3_driving_supercombo.onnx", "size": 10},
     {"type": "file", "path": "models/v26/cinquev3/part.pkl", "size": 20}],
    [{"type": "directory", "path": "onnx/empty"},
     {"type": "file", "path": "onnx/tr1422/tr1422_driving_vision.onnx", "size": 4}],
  ]
  urls = []

  def opener(url, timeout=40):
    urls.append(url)
    index = 0 if url == onnx_sources.INVENTORY_URL else 1
    headers = {"Link": f'<{onnx_sources.INVENTORY_URL}&cursor={index + 1}>; rel="next"'} if index == 0 else {}
    return _Response(json.dumps(pages[index]).encode(), headers)

  inventory = onnx_sources.refresh_inventory(tmp_path, opener=opener)
  assert len(urls) == 2
  assert set(inventory["sources"]) == {"cinquev3", "tr1422"}
  assert inventory["sources"]["cinquev3"] == [
    {"name": "cinquev3_driving_supercombo.onnx", "path": "onnx/cinquev3/cinquev3_driving_supercombo.onnx", "size": 10}]
  cached = onnx_sources.load_inventory(tmp_path)
  assert cached is not None and set(cached["sources"]) == {"cinquev3", "tr1422"}


def test_download_and_delete_source(tmp_path):
  _write_inventory(tmp_path, {
    "cinquev3": [_source_entry("cinquev3_driving_supercombo.onnx", 10, "onnx/cinquev3/cinquev3_driving_supercombo.onnx")],
  })
  entry = next(item for item in onnx_sources.build_entries(tmp_path) if item["id"] == "cinquev3")
  seen_urls = []
  progress = []

  def opener(url, timeout=60):
    seen_urls.append(url)
    return _Response(b"0123456789")

  files = onnx_sources.download_source(tmp_path, entry, opener=opener, on_progress=progress.append)
  assert "rate" in progress[0]
  assert files == [tmp_path / "onnx_sources/cinquev3/cinquev3_driving_supercombo.onnx"]
  assert files[0].read_bytes() == b"0123456789"
  assert seen_urls == [onnx_sources.source_url("onnx/cinquev3/cinquev3_driving_supercombo.onnx")]
  assert progress and progress[-1]["phase"] == "installing"
  assert next(item for item in onnx_sources.build_entries(tmp_path) if item["id"] == "cinquev3")["downloaded"] is True
  assert onnx_sources.delete_source(tmp_path, "cinquev3") is True
  assert not (tmp_path / "onnx_sources/cinquev3").exists()
  assert onnx_sources.delete_source(tmp_path, "cinquev3") is False


def test_compile_source_builds_local_model_with_migraphx_for_supercombo(tmp_path, monkeypatch):
  _write_inventory(tmp_path, {
    "cinquev3": [_source_entry("cinquev3_driving_supercombo.onnx", 10, "onnx/cinquev3/cinquev3_driving_supercombo.onnx")],
  })
  directory = tmp_path / "onnx_sources" / "cinquev3"
  directory.mkdir(parents=True)
  (directory / "cinquev3_driving_supercombo.onnx").write_bytes(b"0123456789")
  calls = []

  def fake_compile(entry, *, root, version=None, backend=None, display_name=None, **kwargs):
    calls.append((entry, root, version, backend, display_name))
    return {"id": "local_" + entry["model_key"]}

  monkeypatch.setattr("openpilot.starpilot.models.local_sources.compile_local_source", fake_compile)
  onnx_sources.compile_source(tmp_path, "cinquev3", on_progress=lambda detail: None)
  assert calls[0][0]["model_key"] == "cinquev3" and calls[0][0]["model_type"] == "supercombo"
  assert calls[0][2] == "v16" and calls[0][3] == "migraphx" and calls[0][4] == "Cinque v3 👀📡"
  assert "supercombo" in calls[0][0]["files"]
  with pytest.raises(onnx_sources.OnnxSourceError, match="Unknown ONNX model"):
    onnx_sources.compile_source(tmp_path, "tr14223")


def test_manager_onnx_rows_ui_actions_download_and_delete(tmp_path):
  _write_inventory(tmp_path, {
    "cinquev3": [_source_entry("cinquev3_driving_supercombo.onnx", 10, "onnx/cinquev3/cinquev3_driving_supercombo.onnx")],
  })
  mgr = manager.ModelManager(root=tmp_path, parked=lambda: True, gpu_present=lambda: False, refresh_catalog=False)
  snap = mgr.snapshot()
  row = next(item for item in snap["models"] if item["value"] == "onnx:cinquev3")
  assert row["label"] == "Cinque v3 👀📡 (ONNX)"
  assert row["onnxAvailable"] and not row["onnxDownloaded"] and row["onnxBig"]
  assert snap["capabilities"]["download_onnx"] and snap["capabilities"]["compile_onnx"] and snap["capabilities"]["delete_onnx"]
  rows = {item.key: item for item in models_state.model_list_rows(snap, "", "all", "name")}
  ui_row = rows["model:onnx:cinquev3"]
  assert ui_row.value == "Not downloaded"
  assert ui_row.actions == (("Download ONNX", True),)
  assert models_state.model_row_intent(snap, "models:catalog", "model:onnx:cinquev3", 0) == (
    "Download ONNX", "download_onnx", "onnx:cinquev3", "")
  assert models_state.model_request(snap, "download_onnx", "onnx:cinquev3") == ("download_onnx", {"model": "cinquev3"})

  def opener(url, timeout=60):
    return _Response(b"0123456789")

  mgr.opener = opener
  message = mgr.action("download_onnx", {"model": "cinquev3"})
  assert message["message"] == "Downloading ONNX source"
  mgr.onnx_thread.join(5)
  assert not mgr.onnx_thread.is_alive()

  snap = mgr.snapshot()
  row = next(item for item in snap["models"] if item["value"] == "onnx:cinquev3")
  assert row["onnxDownloaded"] is True and row["onnxAvailable"] is True
  rows = {item.key: item for item in models_state.model_list_rows(snap, "", "all", "name")}
  assert rows["model:onnx:cinquev3"].actions == (("Delete", True), ("Compile", True))
  assert models_state.model_request(snap, "compile_onnx", "onnx:cinquev3") == ("compile_onnx", {"model": "cinquev3"})
  assert models_state.model_request(snap, "delete_onnx", "onnx:cinquev3") == ("delete_onnx", {"model": "cinquev3"})

  assert mgr.action("delete_onnx", {"model": "cinquev3"})["message"] == "ONNX source deleted"
  snap = mgr.snapshot()
  row = next(item for item in snap["models"] if item["value"] == "onnx:cinquev3")
  assert row["onnxDownloaded"] is False


def test_manager_compile_onnx_runs_background_job(tmp_path, monkeypatch):
  _write_inventory(tmp_path, {
    "cinquev3": [_source_entry("cinquev3_driving_supercombo.onnx", 10, "onnx/cinquev3/cinquev3_driving_supercombo.onnx")],
  })
  directory = tmp_path / "onnx_sources/cinquev3"
  directory.mkdir(parents=True)
  (directory / "cinquev3_driving_supercombo.onnx").write_bytes(b"0123456789")
  called = []

  def fake_compile(root, model_id, *, on_progress=None, subprocess_runner=None):
    called.append((root, model_id))
    if on_progress is not None:
      on_progress({"phase": "compiling", "backend": "migraphx"})
    return {"id": "local_cinquev3"}

  monkeypatch.setattr(onnx_sources, "compile_source", fake_compile)
  mgr = manager.ModelManager(root=tmp_path, parked=lambda: True, gpu_present=lambda: False, refresh_catalog=False)
  assert mgr.action("compile_onnx", {"model": "cinquev3"})["message"] == "Compiling ONNX source"
  mgr.onnx_thread.join(5)
  assert called == [(tmp_path, "cinquev3")]
  assert onnx_sources.read_job(tmp_path)["state"] == "completed"


@pytest.mark.parametrize("payload", [{"model": "bad/id"}, {"model": "../ch3"}, {}, {"model": "cinquev3", "extra": 1}])
def test_manager_rejects_invalid_onnx_requests(tmp_path, payload):
  mgr = manager.ModelManager(root=tmp_path, parked=lambda: True, gpu_present=lambda: False, refresh_catalog=False)
  with pytest.raises(manager.ModelError):
    mgr.action("download_onnx", payload)


def test_onnx_proxy_resolution_env_and_local_default(monkeypatch):
  for key in ("STARPILOT_ONNX_PROXY", "https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
    monkeypatch.delenv(key, raising=False)
  monkeypatch.setattr(onnx_sources, "_system_proxy_url", lambda: "")
  monkeypatch.setattr(onnx_sources, "_configured_proxy_ports", lambda: [])
  monkeypatch.setenv("STARPILOT_ONNX_PROXY", "http://127.0.0.1:8899")
  assert onnx_sources.resolve_proxy_url() == "http://127.0.0.1:8899"
  monkeypatch.delenv("STARPILOT_ONNX_PROXY", raising=False)
  monkeypatch.setenv("https_proxy", "http://127.0.0.1:7898")
  assert onnx_sources.resolve_proxy_url() == "http://127.0.0.1:7898"
  monkeypatch.delenv("https_proxy", raising=False)
  monkeypatch.setattr(onnx_sources, "_system_proxy_url", lambda: "http://127.0.0.1:8889")
  assert onnx_sources.resolve_proxy_url() == "http://127.0.0.1:8889"
  monkeypatch.setattr(onnx_sources, "_system_proxy_url", lambda: "")
  monkeypatch.setattr(onnx_sources, "_configured_proxy_ports", lambda: [7999])
  monkeypatch.setattr(onnx_sources, "_tcp_open", lambda host, port, timeout=0.2: host == "127.0.0.1" and port == 7999)
  assert onnx_sources.resolve_proxy_url() == "http://127.0.0.1:7999"
  monkeypatch.setattr(onnx_sources, "_configured_proxy_ports", lambda: [])
  monkeypatch.setattr(onnx_sources, "_tcp_open", lambda host, port, timeout=0.2: host == "127.0.0.1" and port == 7897)
  assert onnx_sources.resolve_proxy_url() == "http://127.0.0.1:7897"
  monkeypatch.setattr(onnx_sources, "_tcp_open", lambda host, port, timeout=0.2: False)
  assert onnx_sources.resolve_proxy_url() == ""


def test_upstream_index_resolves_sunnypilot_chronos_onnx(tmp_path, monkeypatch):
  comma_sha = "c" * 64
  comma_export = "0468a55e-bf03-45c9-a32e-e5d05f42b412/24576"
  comma_index = [{"type": "file", "path": f"{comma_export}/big_driving_supercombo.onnx", "size": 10,
                  "lfs": {"oid": comma_sha}}]
  monkeypatch.setattr(onnx_sources, "load_inventory", lambda root: {"sources": {}})
  monkeypatch.setattr(onnx_sources, "load_source_map", lambda: {})
  monkeypatch.setattr(onnx_sources, "load_catalog_rows",
                      lambda root=None: [{"id": "chronos", "name": "Chronos", "version": "v16", "model_size": "small"}])

  def opener(url, timeout=40):
    if url == onnx_sources.COMMA_MODELS_INDEX_URL:
      return _Response(json.dumps(comma_index).encode(), {})
    from urllib.error import HTTPError
    raise HTTPError(url, 404, "Not Found", {}, None)

  result = onnx_sources.refresh_upstream_index(tmp_path, opener=opener, force=True)
  chronos = result["models"]["chronos"]
  assert chronos["source"] == "sunny" and chronos["ref"] == onnx_sources.SUNNY_ONNX_SOURCES["chronos"]["ref"]
  assert chronos["file"]["size"] == onnx_sources.SUNNY_ONNX_SOURCES["chronos"]["size"]
  assert chronos["file"]["sha256"] == onnx_sources.SUNNY_ONNX_SOURCES["chronos"]["sha256"]
  assert chronos["file"]["url"] == onnx_sources.SUNNYPILOT_LFS_URL.format(
    sha256=onnx_sources.SUNNY_ONNX_SOURCES["chronos"]["sha256"])


def test_upstream_index_resolves_sunnypilot_manifest_fallback(tmp_path, monkeypatch):
  comma_index = [{"type": "file", "path": "0468a55e-bf03-45c9-a32e-e5d05f42b412/24576/big_driving_supercombo.onnx",
                  "size": 10, "lfs": {"oid": "b" * 64}}]
  sunny_ref = "d" * 40
  bundles = {"bundles": [
    {"short_name": "CHRONOS", "display_name": "Chronos (December 02, 2026)", "is_big": False, "ref": "e" * 40},
    {"short_name": "C1.2", "display_name": "Chronos 1.2 (December 02, 2026)", "is_big": False, "ref": sunny_ref},
  ]}
  pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"a" * 64 + b"\nsize 5\n"

  def opener(url, timeout=40):
    if url == onnx_sources.COMMA_MODELS_INDEX_URL:
      return _Response(json.dumps(comma_index).encode(), {})
    if url.endswith("driving_models_v27.json"):
      return _Response(json.dumps(bundles).encode(), {})
    if "sunnypilot/sunnypilot/" in url and url.endswith("driving_supercombo.onnx"):
      return _Response(pointer, {})
    from urllib.error import HTTPError
    raise HTTPError(url, 404, "Not Found", {}, None)

  monkeypatch.setattr(onnx_sources, "load_inventory", lambda root: {"sources": {}})
  monkeypatch.setattr(onnx_sources, "load_source_map", lambda: {})
  monkeypatch.setattr(onnx_sources, "load_catalog_rows",
                      lambda root=None: [{"id": "chronos-1-2", "name": "Chronos 1.2", "version": "v16",
                                          "model_size": "small"}])
  result = onnx_sources.refresh_upstream_index(tmp_path, opener=opener, force=True)
  entry = result["models"]["chronos-1-2"]
  assert entry["source"] == "sunny" and entry["ref"] == sunny_ref
  assert entry["file"]["sha256"] == "a" * 64 and entry["file"]["size"] == 5
  assert entry["file"]["url"] == onnx_sources.SUNNYPILOT_LFS_URL.format(sha256="a" * 64)


def test_manager_onnx_download_shows_percent(tmp_path, monkeypatch):
  _write_inventory(tmp_path, {
    "cinquev3": [_source_entry("cinquev3_driving_supercombo.onnx", 10, "onnx/cinquev3/cinquev3_driving_supercombo.onnx")],
  })
  mgr = manager.ModelManager(root=tmp_path, parked=lambda: True, gpu_present=lambda: False, refresh_catalog=False)
  job = {"schemaVersion": 1, "jobId": "a" * 32, "operation": "download", "model": "cinquev3", "state": "running",
         "progress": "Cinque v3 👀📡: 40% · 1.0 MB/s",
         "detail": {"phase": "downloading", "received": 4, "total": 10, "rate": 1048576},
         "startedAt": time.time(), "finishedAt": 0, "error": ""}
  monkeypatch.setattr(mgr, "_read_onnx_job", lambda: job)
  monkeypatch.setattr(mgr, "_onnx_job_busy", lambda: True)
  assert onnx_sources.format_rate(1048576) == "1.0 MB/s"
  assert onnx_sources.format_rate(2048) == "2.0 KB/s"
  snap = mgr.snapshot()
  row = next(item for item in snap["models"] if item["value"] == "onnx:cinquev3")
  assert row["onnxDownloading"] is True and row["onnxPercent"] == 40 and row["onnxRate"] == 1048576
  ui_rows = {item.key: item for item in models_state.model_list_rows(snap, "", "all", "name")}
  assert ui_rows["model:onnx:cinquev3"].value == "Downloading 40% · 1.0 MB/s"
  assert "40%" in ui_rows["model:onnx:cinquev3"].reason
  assert "1.0 MB/s" in ui_rows["model:onnx:cinquev3"].reason


def test_manager_refresh_manifest_fetches_online_onnx_inventory(tmp_path):
  page = [{"type": "file", "path": "onnx/cinquev3/cinquev3_driving_supercombo.onnx", "size": 10}]

  def opener(url, timeout=40):
    return _Response(json.dumps(page).encode(), {})

  mgr = manager.ModelManager(root=tmp_path, parked=lambda: True, gpu_present=lambda: False,
                             refresh_catalog=False, opener=opener)
  assert mgr.action("refresh_manifest", {})["message"] == "Refreshing online ONNX sources"
  mgr.onnx_refresh_thread.join(5)
  assert not mgr.onnx_refresh_thread.is_alive() and mgr.onnx_refresh_error == ""
  snap = mgr.snapshot()
  assert snap["capabilities"]["refresh"] is True
  assert any(row["value"] == "onnx:cinquev3" and row["onnxAvailable"] for row in snap["models"])


def test_upstream_index_resolves_official_comma_export(tmp_path):
  export = onnx_sources.COMMA_ONNX_EXPORTS["cdm"]
  comma_sha = "b" * 64
  index = [{"type": "file", "path": f"{export}/big_driving_supercombo.onnx", "size": 123,
            "lfs": {"oid": comma_sha}}]

  def opener(url, timeout=40):
    if url == onnx_sources.COMMA_MODELS_INDEX_URL:
      return _Response(json.dumps(index).encode(), {})
    from urllib.error import HTTPError
    raise HTTPError(url, 404, "Not Found", {}, None)

  result = onnx_sources.refresh_upstream_index(tmp_path, opener=opener, force=True)
  assert result["models"]["cdm"]["file"] == {
    "name": "cdm_driving_supercombo.onnx", "path": "onnx/cdm/cdm_driving_supercombo.onnx", "size": 123,
    "sha256": comma_sha,
    "url": f"https://huggingface.co/commaai/openpilot_driving_models/resolve/main/{export}/big_driving_supercombo.onnx"}
  entries = {entry["id"]: entry for entry in onnx_sources.build_entries(tmp_path, inventory={"sources": {}})}
  cdm = entries["cdm"]
  assert cdm["big"] and cdm["available"] and cdm["files"][0]["url"].endswith(f"{export}/big_driving_supercombo.onnx")
