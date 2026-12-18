# Local driving models

Drop ONNX sources here (they are ignored by git; only manifests/docs should be committed) or point
`STARPILOT_LOCAL_MODEL_DIRS` at another directory, then run:

```bash
python3 scripts/local_model.py sources            # list discovered sources
python3 scripts/local_model.py compile <name>     # compile + register as local_<name>
python3 scripts/local_model.py sync               # incremental compile/register (scons -u runs this too)
python3 scripts/local_model.py list               # list registered local models
python3 scripts/local_model.py remove <name>      # remove a registered local model
```

On PC, `scons -u` automatically:
- compiles the tracked built-in `openpilot/selfdrive/modeld/models/ch3_driving_supercombo.onnx`
  into `ch3_driving_migraphx_1920x1080.mxr` + `.json` and uses it as the default model;
- runs `local_model.py sync`, compiling/registering only new or changed ONNX sources here
  (supercombos via MIGraphX `.mxr`, multi-policy models via tinygrad `.pkl`).

Supported layouts:

* `{id}_driving_supercombo.onnx` (or `driving_supercombo.onnx`) -> `supercombo`
* `{id}_driving_vision.onnx` + `{id}_driving_policy.onnx` -> `vision_policy`
* `{id}_vision.onnx` + `{id}_policy.onnx` -> `vision_policy`
* `{id}_vision.onnx` + `{id}_off_policy.onnx` + `{id}_on_policy.onnx` -> `vision_multi_policy`
* a directory with `ONNX_SOURCE.json` (`url`, `sha256`, `size`, `file_name`) is downloaded to the
  cache, checksum-verified and compiled.

Compilation backends (`--backend auto|migraphx|tinygrad`):

* `auto` prefers MIGraphX (`.mxr`) for single-file supercombo ONNX on PC/AMD when `migraphx` is importable,
  otherwise tinygrad (`.pkl`).
* `migraphx` builds a fused NV12-warp + model `.mxr` + `<name>.json` sidecar (`compile_migraphx.py`);
  only single-file supercombo ONNX is supported by the fused graph.
* `tinygrad` builds `<local_<id>_driving_tinygrad.pkl>` (split / multi-policy / supercombo).

Compiled models are stored under the model manager root (`<root>/local_<id>/<artifact>` +
`local_models.json` manifest); the signed catalog is never modified. Local models appear in the
model manager snapshot / Galaxy model list as `local:<slug>` entries, can be selected on the next
drive and deleted from the parked model manager. On PC the online model catalog is enabled by
default (single-file supercombo ONNX sources can be downloaded from it and compiled with
MIGraphX; device prebuilt artifacts are never downloaded). Set `SP_DISABLE_ONLINE_MODELS=1` to
hide the online catalog on PC.

Legacy ONNX sources exist in the old branch (`StarPilot-DEV:selfdrive/modeld/models`):
`OPv7`, `op11v3`, `RebelliousHope`, `TSFDO`, `TerrificSuperFantastic` (and the `Onnx Model History Bigv3`
pointer). Extract them into this directory to compile them, e.g.:

```bash
git archive StarPilot-DEV selfdrive/modeld/models/opv7_vision.onnx \
    selfdrive/modeld/models/opv7_policy.onnx | tar -x -C /tmp/legacy && ...
```
