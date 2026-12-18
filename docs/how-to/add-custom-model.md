# 如何添加本地驾驶模型（7.1.3+ 新模型管理器：tinygrad / MIGraphX）

> 适用：PC（AMD 显卡/APU）与设备端的最新模型栈。
> 新模型栈使用签名模型目录（`openpilot/starpilot/models/catalog.py`），不会在启动时扫描任意模型文件；
> 自定义模型通过独立的 `local_<slug>` 命名空间与 `local_models.json` 清单管理，**不修改签名目录**。

## PC 平台说明

- **PC 在线模型目录默认打开**：PC 上可以直接看到完整在线模型目录，但不会下载设备侧（QCOM）预编译产物；有 ONNX 源的在线模型（单文件 supercombo）点「Download ONNX」下载对应 ONNX 文件，再点「Compile」用 MIGraphX 在本地编译成 `.mxr`。旧的 split 模型（vision+policy / 多策略）在 PC 在线目录中直接隐藏（不支持下载/编译，PC 上只用单文件 supercombo + MIGraphX）。
  如需临时关闭在线目录：`SP_DISABLE_ONLINE_MODELS=1`。
- **PC 支持 MIGraphX `.mxr` 后端**：单文件 supercombo ONNX 可直接编译为融合图 `.mxr`（NV12 warp + 历史 + 模型），modeld 运行时完全走 MIGraphX，不加载 tinygrad pkl、也不初始化 tinygrad OpenCL。
- **PC 本地运行大模型**：从「大」列表下载并编译的大模型归入 Active Big，PC 用本机 GPU 运行（不依赖外接 Chestnut）；大模型运行期间 UI 的 EGPU/Chestnut 图标会自动点亮。
- 多件套 ONNX（`vision + policy` / `vision + on_policy + off_policy`）目前只能走 tinygrad `.pkl` 后端（`--backend tinygrad` 或 `auto` 回退）；MIGraphX 融合图仅支持单文件 `*_driving_supercombo.onnx`，且只编译 `1920x1080` 分辨率。

## 一、ONNX 源命名规则

支持三种布局（`{模型ID}` 保留大小写，会被归一化为本地模型 key）：

**① supercombo（单图；MIGraphX / tinygrad 均支持）**
```
{模型ID}_driving_supercombo.onnx     例：TSFDO_driving_supercombo.onnx
```

**② split 两件套（vision + policy；tinygrad）**
```
{模型ID}_driving_vision.onnx
{模型ID}_driving_policy.onnx
```
（也可以使用 `{模型ID}_vision.onnx` + `{模型ID}_policy.onnx`）

**③ multi-policy 三件套（vision + on/off policy，如 opv7 / op11v3；tinygrad）**
```
{模型ID}_vision.onnx
{模型ID}_on_policy.onnx
{模型ID}_off_policy.onnx
```

另外支持在子目录放 `ONNX_SOURCE.json` 指针文件（字段：`url`、`sha256`、`size`、`file_name`、可选 `display_name`/`version`/`needs_domain_fix`），
编译时下载到缓存并校验 sha256。

旧分支 `StarPilot-DEV` 的自定义模型源可这样提取到 `local_models/`（示例）：

```bash
cd ~/StarPilot
git archive StarPilot-DEV \
  selfdrive/modeld/models/RebelliousHope_driving_supercombo.onnx \
  selfdrive/modeld/models/TSFDO_driving_supercombo.onnx \
  selfdrive/modeld/models/TerrificSuperFantastic_driving_supercombo.onnx \
  | tar -x --strip-components=2 -C local_models
```

## 二、发现、编译与安装

```bash
cd ~/StarPilot
source .venv/bin/activate
python3 scripts/local_model.py sources                       # 列出发现的 ONNX 源
python3 scripts/local_model.py compile TSFDO                 # auto：supercombo 在 PC 上优先 MIGraphX
python3 scripts/local_model.py compile TSFDO --backend migraphx   # 强制 MIGraphX（.mxr）
python3 scripts/local_model.py compile opv7 --backend tinygrad    # 多件套走 tinygrad（.pkl）
python3 scripts/local_model.py list                          # 列出已注册的本地模型
python3 scripts/local_model.py remove local_tsfdo            # 删除本地模型
python3 scripts/local_model.py sync                          # 增量编译/注册 local_models/（scons -u 会自动调用）
```

### `scons -u` 自动编译（PC）

- 内置 ch3：仓库跟踪 `openpilot/selfdrive/modeld/models/ch3_driving_supercombo.onnx`（官方
  `commaai/openpilot` 提交 `8892f177...` 的 Git LFS 源，sha256 `962396e7...`），不再跟踪
  `ch3_driving_tinygrad.pkl.chunk*`。PC 上 `scons -u` 会自动用 MIGraphX 把它编成
  `ch3_driving_migraphx_1920x1080.mxr` + `.json`，模型管理器默认选中它（v16 stateful supercombo）。
- `local_models/`：`scons -u` 末尾会调用 `scripts/local_model.py sync --quiet`：
  - 未注册、源文件校验和变化、产物缺失/损坏时自动编译并注册；已是最新则直接跳过；
  - 单文件 supercombo ONNX 走 MIGraphX（`.mxr`），`vision + on/off policy` 多件套走 tinygrad（`.pkl`）；
  - 首次 `scons -u` 如果 `local_models/` 里有尚未编译的模型，会顺序编译（flock 串行，耗时较长）。

- `compile --backend auto`（默认）：单文件 supercombo 且系统可导入 `migraphx` 时走 MIGraphX；否则走 tinygrad。
- `compile --backend migraphx`：只支持 supercombo；产物是 `<tmp>/<id>_driving_migraphx_1920x1080.mxr` + 同名 `.json` sidecar，
  注册到 `<模型管理器根目录>/local_<id>/local_<id>_driving_migraphx_1920x1080.mxr`（+ `.json`），清单记录 mxr/sidecar 的 sha256/size。
- `compile --backend tinygrad`：`--dev CPU:LLVM` 默认（慢），PC 可加 `--dev CL` 用 GPU；产物是 tinygrad 单 arena `.pkl`。
- 版本（behavior_version）默认自动推断：输出里有 `action` 切片 → `v15`，否则 `v8`；也可以用 `--version` 显式指定。
- 已经编译好的产物可直接安装：
  ```bash
  python3 scripts/local_model.py install /path/to/model.mxr --name "My Model"   # 需要同目录的 model.mxr.json
  python3 scripts/local_model.py install /path/to/model.pkl --name "My Model"
  ```
  `.mxr` 的 sidecar 必须是 `<mxr路径>.json`（`camera_resolution`/`frame_skip`/`input_shapes`/`output_slices`）。

手动调用 MIGraphX 编译脚本（可选）：

```bash
python3 openpilot/selfdrive/modeld/compile_migraphx.py \
  --onnx local_models/TSFDO_driving_supercombo.onnx \
  --output-dir /tmp/mxr --artifact-name TSFDO_driving_migraphx \
  --camera-resolutions 1920x1080 --frame-skip 4 --force
```

说明：
- 若子进程/终端提示找不到 `opendbc` 或 `acados`，说明 `.venv` 的可编辑安装尚未按新目录刷新，先执行一次
  `tools/op.sh setup`（或设置 `PYTHONPATH="$PWD:$PWD/opendbc_repo"`）。
- `migraphx` Python 绑定默认来自系统 ROCm 目录（`/usr/lib/python3/dist-packages/MIGraphX.pth` 指向 `/opt/rocm-*/lib`），
  脚本会自动补路径；`.venv` 无需额外配置。
- 本地模型在模型管理器中以 `local:<slug>` 出现（`local: true`、`removable: true`），下次行车前可选，驻车时可删除；在用模型不能删除。
- MIGraphX 后端固定只编译 `1920x1080`；`compile_migraphx.py` 传入其他分辨率（如 `1344x760` / `1928x1208`）会直接报错，不会生成额外 `.mxr`。

## 三、常见问题

**Q：管理器里看不到本地模型？**
A：只放 ONNX 不会自动出现，需要先运行 `compile` 或 `install` 生成并在 `local_models.json` 注册；模型管理器在签名目录缓存失效后会刷新。

**Q：PC 上在线模型目录里有些模型显示不可用？**
A：正常，PC 只支持单文件 supercombo ONNX 的 MIGraphX 编译，旧的 split 模型（vision+policy / 多策略）在 PC 在线目录中会直接隐藏；带 `(ONNX)` 的行可以「Download ONNX」→「Compile」本地编译，编译后的 `local_*` 模型会出现在目录里可选。Chronos / Chronos 1.1 的 ONNX 源来自 SunnyPilot 官方仓库（`sunnypilot/sunnypilot` 提交 + `sunnypilot/sunnypilot-lfs` 桶），PC 上已支持 light warp 融合编译（编译脚本会自动对带 `light_tfm` 的模型禁用 MIGraphX multi-output fusion）；目前只有官方仓库也未归档 ONNX 的个别模型（如 TT Driving、Tee Time，以及尚未上传 ONNX 的 Impala 1.3）会显示不可用。若要关闭在线目录可设 `SP_DISABLE_ONLINE_MODELS=1`。

**Q：MIGraphX 编译很慢 / 中途黑屏？**
A：MIGraphX 是完整 GPU codegen，约几分钟/张图（大模型更久）；AMD APU 的 MES wedge 会导致内核 GPU reset，编译脚本用临时文件原子替换，旧 `.mxr` 不会被半残文件覆盖。

**Q：可以提交 ONNX / `.mxr` 进 git 吗？**
A：不建议。ONNX 源放 `local_models/`（已被 `.gitignore` 忽略）；`.mxr` 与 `.pkl` 产物同样不入库，模型管理器根目录在 `~/.comma/.../models/v26`。
