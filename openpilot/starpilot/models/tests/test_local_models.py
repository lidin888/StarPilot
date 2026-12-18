import json
from pathlib import Path

import pytest

from openpilot.starpilot.models import local_models, local_sources


def test_slug_and_case_insensitive_ids():
  assert local_models.local_model_id("Rebellious Hope") == "local_rebellious_hope"
  assert local_models.local_model_id("local_Rebellious-Hope") == "local_rebellious_hope"
  assert local_models.is_local_id("local_x")
  assert not local_models.is_local_id("rebellious_hope")


def test_register_discover_and_case_insensitive_resolution(tmp_path):
  artifact = tmp_path / "compiled.pkl"
  artifact.write_bytes(b"not-a-real-pkl")
  root = tmp_path / "root"
  row = local_models.register_local_artifact(root, artifact, display_name="Rebellious Hope", model_id="Rebellious Hope",
                                             version="v16", source_kind="onnx", source_sha256={"policy": "a" * 64})
  assert row["id"] == "local_rebellious_hope"
  assert row["local"] is True
  stored = root / "local_rebellious_hope" / "local_rebellious_hope_driving_tinygrad.pkl"
  assert stored.is_file()
  assert row["artifact_sha256"] == local_models.sha256_file(stored)

  from openpilot.starpilot.models import catalog as catalog_mod
  entries = catalog_mod.model_entries(root)
  assert "local_rebellious_hope" in entries
  entry = catalog_mod.resolve_selection("LOCAL_REBELLIOUS_HOPE", root=root)
  assert entry.model_id == "local_rebellious_hope"
  entry = catalog_mod.resolve_selection(" local_rebellious_hope ", root=root)
  assert entry.model_id == "local_rebellious_hope"
  # Verified artifact lookup uses the same sha/size identity as official downloads.
  from openpilot.starpilot.models.manager import verified_artifact, catalog as manager_catalog
  rows = manager_catalog(root)
  assert verified_artifact("local_rebellious_hope", rows, root) == stored
  assert local_models.resolve_local_id(root, "rebellious-hope") == ["local_rebellious_hope"]
  assert local_models.remove_local_model(root, "local_rebellious_hope")
  assert not stored.exists()
  assert local_models.local_catalog(root) == {}


def test_local_catalog_rejects_invalid_rows(tmp_path):
  manifest = {"schema_version": 1, "models": {
    "local_bad": {"name": "Bad", "version": "v16", "artifact_sha256": "nope", "artifact_size": 1},
    "official_like": {"name": "X", "version": "v16", "artifact_sha256": "a" * 64, "artifact_size": 1},
  }}
  root = tmp_path / "root"
  root.mkdir()
  (root / local_models.LOCAL_MANIFEST).write_text(json.dumps(manifest))
  assert local_models.local_catalog(root) == {}


def _touch(path: Path, data: bytes = b"onnx"):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(data)


def test_discover_sources_naming_rules(tmp_path):
  # split vision+policy prefixed
  _touch(tmp_path / "opv7_vision.onnx")
  _touch(tmp_path / "opv7_policy.onnx")
  # multi policy
  _touch(tmp_path / "op11v3_driving_vision.onnx")
  _touch(tmp_path / "op11v3_driving_policy.onnx")
  _touch(tmp_path / "multi_vision.onnx")
  _touch(tmp_path / "multi_off_policy.onnx")
  _touch(tmp_path / "multi_on_policy.onnx")
  # supercombo subdir
  _touch(tmp_path / "BigV3" / "driving_supercombo.onnx")
  # pointer directory
  ptr = tmp_path / "RemoteModel"
  ptr.mkdir()
  (ptr / "ONNX_SOURCE.json").write_text(json.dumps({
    "file_name": "big.onnx", "url": "https://example.invalid/x", "sha256": "b" * 64, "size": 3,
    "needs_domain_fix": True, "what": "Remote model"}))

  sources = {s["model_key"]: s for s in local_sources.discover_sources([tmp_path])}
  assert sources["opv7"]["model_type"] == "vision_policy"
  assert set(sources["opv7"]["files"]) == {"vision", "policy"}
  assert sources["op11v3"]["model_type"] == "vision_policy"
  assert sources["multi"]["model_type"] == "vision_multi_policy"
  assert set(sources["multi"]["files"]) == {"vision", "on_policy", "off_policy"}
  assert sources["bigv3"]["model_type"] == "supercombo"
  remote = sources["remotemodel"]
  assert remote["needs_download"] is True
  assert remote["files"]["supercombo"]["kind"] == "pointer"


def test_compile_command_and_install_local_artifact(tmp_path):
  src = tmp_path / "src"
  _touch(src / "driving_vision.onnx")
  _touch(src / "driving_policy.onnx")
  entry = local_sources.discover_sources([src])[0]
  files = {role: Path(item["path"]) for role, item in entry["files"].items()}
  cmd = local_sources.compile_command(entry, files, tmp_path / "out.pkl")
  assert "--model-type" in cmd and "vision_policy" in cmd
  assert "--vision-onnx" in cmd and "--policy-onnx" in cmd
  assert "--behavior-version" in cmd and "v16" in cmd
  # already-compiled artifact install
  pkl = tmp_path / "model.pkl"
  pkl.write_bytes(b"compiled")
  root = tmp_path / "root"
  row = local_sources.install_local_artifact_file(root, pkl, display_name="My Model", version="v16", kind="pkl")
  assert row["id"] == "local_my_model"
  assert row["source_kind"] == "pkl"
  # MIGraphX artifact install (mxr + sidecar)
  mxr = tmp_path / "mymxr.mxr"
  mxr.write_bytes(b"compiled-mxr")
  sidecar = tmp_path / "mymxr.mxr.json"
  sidecar.write_text(json.dumps({"camera_resolution": [1920, 1080], "frame_skip": 4,
                                 "input_shapes": {"features_buffer": [1, 24, 512]},
                                 "output_slices": {"plan": [0, 990], "action": [990, 994]}}))
  mrow = local_sources.install_local_artifact_file(root, mxr, display_name="M Model", kind="auto")
  assert mrow["id"] == "local_m_model"
  assert mrow["artifact_format"] == "migraphx_fused_v1"
  assert mrow["version"] == "v15"
  assert mrow["artifact_filename"] == "local_m_model_driving_migraphx_1920x1080.mxr"
  assert (root / "local_m_model" / mrow["artifact_filename"]).is_file()
  assert (root / "local_m_model" / (mrow["artifact_filename"] + ".json")).is_file()
  # Missing sidecar is rejected
  lone = tmp_path / "lone.mxr"
  lone.write_bytes(b"x")
  with pytest.raises(ValueError):
    local_sources.install_local_artifact_file(root, lone, display_name="Lone", kind="mxr")


def test_local_mxr_visible_in_manager_snapshot_and_deletable(tmp_path):
  from openpilot.starpilot.models.local_models import register_local_mxr_artifact
  from openpilot.starpilot.models.manager import ModelManager, ModelError, verified_artifact, catalog
  class JetlinkStub:
    def snapshot(self):
      return {}
    def chooses_big(self, *args):
      return False
    def pick(self):
      return None
  root = tmp_path / "root"
  mxr = tmp_path / "x.mxr"
  mxr.write_bytes(b"mxr-model")
  (tmp_path / "x.mxr.json").write_text(json.dumps({"camera_resolution": [1920, 1080], "frame_skip": 4,
                                                    "input_shapes": {"features_buffer": [1, 32, 512]},
                                                    "output_slices": {"plan": [0, 990], "hidden_state": [990, 1502]}}))
  row = register_local_mxr_artifact(root, mxr, display_name="Mxr Model", model_id="Mxr Model")
  assert row["version"] == "v8"
  assert verified_artifact("local_mxr_model", catalog(root), root) == root / "local_mxr_model" / row["artifact_filename"]
  manager = ModelManager(root=root, parked=lambda: True, download_allowed=lambda: False,
                         gpu_present=lambda: False, jetlink=JetlinkStub())
  snap = manager.snapshot()
  rows = [r for r in snap["models"] if r["value"] == "local_mxr_model"]
  assert rows and rows[0]["installed"] and rows[0]["local"]
  result = manager.action("active", {"profile": "small", "model": "local_mxr_model"})
  assert result["activeSmallModel"] == "local_mxr_model"
  (root / "preferences.json").write_text('{"small": "ch3", "big": ""}')
  result = manager.action("delete", {"model": "local_mxr_model"})
  assert not (root / "local_mxr_model").exists()


def test_local_model_visible_in_manager_snapshot_and_deletable(tmp_path):
  from openpilot.starpilot.models.local_models import register_local_artifact
  from openpilot.starpilot.models.manager import ModelManager, ModelError
  class JetlinkStub:
    def snapshot(self):
      return {}
    def chooses_big(self, *args):
      return False
    def pick(self):
      return None
  root = tmp_path / "root"
  artifact = tmp_path / "x.pkl"
  artifact.write_bytes(b"compiled-model")
  row = register_local_artifact(root, artifact, display_name="Case Model", model_id="Case Model")
  assert row["id"] == "local_case_model"
  manager = ModelManager(root=root, parked=lambda: True, download_allowed=lambda: False,
                         gpu_present=lambda: False, jetlink=JetlinkStub())
  snap = manager.snapshot()
  local_rows = [r for r in snap["models"] if r["value"] == "local_case_model"]
  assert local_rows and local_rows[0]["installed"] and local_rows[0]["local"] and local_rows[0]["removable"]
  # Selecting a local small model writes preferences and works through the active action.
  result = manager.action("active", {"profile": "small", "model": "local_case_model"})
  assert result["activeSmallModel"] == "local_case_model"
  with pytest.raises(ModelError):
    manager.action("delete", {"model": "local_case_model"})
  # Switch selection back so the local model can be removed.
  (root / "preferences.json").write_text('{"small": "ch3", "big": ""}')
  result = manager.action("delete", {"model": "local_case_model"})
  assert result["message"] == "Downloaded model deleted"
  assert not (root / "local_case_model").exists()
