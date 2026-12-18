#!/usr/bin/env python3
"""Build the MIGraphX backend artifact: a fused ONNX (NV12 warp + optional frame-history ring +
the driving model) compiled to a .mxr.

Why fuse the warp in: the tinygrad pkl keeps the warp and the policy together, so a MIGraphX
policy would have to take `img`/`big_img` produced by tinygrad -- every frame would cross
tinygrad's device -> host -> MIGraphX's device, which measured far worse than leaving the policy
on tinygrad. With the warp inside the graph the only per-frame transfers are the raw camera
frames going in and the prediction coming out.

This is an OFFLINE tool. It needs `onnx` and `migraphx` importable, which the modeld venv does
not have, so run it with the system python. modeld itself only loads the resulting .mxr:

  USE_MIGRAPHX=1 ./modeld

Sources are described by migraphx_sources.json (a pointer list: in-repo path, or url + sha256
for models that are not committed). Typical use:

  python3 compile_migraphx.py --model driving_supercombo --output-dir models
  python3 compile_migraphx.py --list

Warp semantics are a direct transcription of compile_modeld.warp_perspective_tinygrad /
make_frame_prepare.
"""
import argparse
import codecs
import hashlib
import json
import os
import pickle
import re
import sys
import time
import urllib.request

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = os.path.join(HERE, 'migraphx_sources.json')
MODEL_W, MODEL_H = 512, 256
UV_SCALE = np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]], dtype=np.float32)
CUSTOM_DOMAINS = ('org.tinygrad',)


def _ensure_migraphx_importable() -> None:
  """Make the ROCm MIGraphX Python bindings importable when running from the project venv."""
  try:
    import migraphx  # noqa: F401
    return
  except Exception:
    pass
  candidates = []
  try:
    with open('/usr/lib/python3/dist-packages/MIGraphX.pth', encoding='utf-8') as stream:
      candidates.extend(line.strip() for line in stream if line.strip() and not line.startswith('#'))
  except OSError:
    pass
  import glob
  candidates.extend(sorted(glob.glob('/opt/rocm*/lib')))
  for path in candidates:
    if path and os.path.isdir(path) and path not in sys.path:
      sys.path.append(path)
  import migraphx  # noqa: F401


# --------------------------------------------------------------------------- graph helpers
def _c(nodes, name, arr):
  nodes.append(helper.make_node('Constant', [], [name], value=numpy_helper.from_array(np.asarray(arr))))


def _rs(nodes, src, out, shape, tag):
  _c(nodes, tag + '_shp', np.array(shape, np.int64))
  nodes.append(helper.make_node('Reshape', [src, tag + '_shp'], [out]))


def _sl(nodes, name, src, starts, ends, axes, steps, out):
  _c(nodes, name + 'S', np.array(starts, np.int64))
  _c(nodes, name + 'E', np.array(ends, np.int64))
  _c(nodes, name + 'A', np.array(axes, np.int64))
  _c(nodes, name + 'T', np.array(steps, np.int64))
  nodes.append(helper.make_node('Slice', [src, name + 'S', name + 'E', name + 'A', name + 'T'], [out]))


def _affine(nodes, pfx, mf_name, src, dst_w, dst_h, src_w, src_h, stride_pad, m_scale):
  """Perspective warp of flat `src`; returns the flat output name. `m_scale` scales M_inv."""
  _c(nodes, pfx + 'x', np.tile(np.arange(dst_w, dtype=np.float32), dst_h))
  _c(nodes, pfx + 'y', np.repeat(np.arange(dst_h, dtype=np.float32), dst_w))
  ms = np.ones(9, dtype=np.float32) if m_scale is None else np.asarray(m_scale, np.float32).reshape(9)
  coef = []
  for i in range(9):
    _c(nodes, '%smix%d' % (pfx, i), np.array([i], np.int64))    # the INDEX, not the scale
    _c(nodes, '%sms%d' % (pfx, i), ms[i:i + 1])
    nodes.append(helper.make_node('Gather', [mf_name, '%smix%d' % (pfx, i)], ['%sg%d' % (pfx, i)], axis=0))
    nodes.append(helper.make_node('Mul', ['%sg%d' % (pfx, i), '%sms%d' % (pfx, i)], ['%sm%d' % (pfx, i)]))
    coef.append('%sm%d' % (pfx, i))
  for i, out in ((0, 'sx'), (3, 'sy'), (6, 'sw')):
    nodes.append(helper.make_node('Mul', [pfx + 'x', coef[i]], ['%sa%s' % (pfx, out)]))
    nodes.append(helper.make_node('Mul', [pfx + 'y', coef[i + 1]], ['%sb%s' % (pfx, out)]))
    nodes.append(helper.make_node('Add', ['%sa%s' % (pfx, out), '%sb%s' % (pfx, out)], ['%sc%s' % (pfx, out)]))
    nodes.append(helper.make_node('Add', ['%sc%s' % (pfx, out), coef[i + 2]], [pfx + out]))
  nodes.append(helper.make_node('Div', [pfx + 'sx', pfx + 'sw'], [pfx + 'sxd']))
  nodes.append(helper.make_node('Div', [pfx + 'sy', pfx + 'sw'], [pfx + 'syd']))
  nodes.append(helper.make_node('Round', [pfx + 'sxd'], [pfx + 'xr']))
  nodes.append(helper.make_node('Round', [pfx + 'syd'], [pfx + 'yr']))
  _c(nodes, pfx + 'lo', np.float32(0))
  _c(nodes, pfx + 'hix', np.float32(src_w - 1))
  _c(nodes, pfx + 'hiy', np.float32(src_h - 1))
  nodes.append(helper.make_node('Clip', [pfx + 'xr', pfx + 'lo', pfx + 'hix'], [pfx + 'xc']))
  nodes.append(helper.make_node('Clip', [pfx + 'yr', pfx + 'lo', pfx + 'hiy'], [pfx + 'yc']))
  nodes.append(helper.make_node('Cast', [pfx + 'xc'], [pfx + 'xi'], to=TensorProto.INT64))
  nodes.append(helper.make_node('Cast', [pfx + 'yc'], [pfx + 'yi'], to=TensorProto.INT64))
  _c(nodes, pfx + 'stride', np.int64(src_w + stride_pad))
  nodes.append(helper.make_node('Mul', [pfx + 'yi', pfx + 'stride'], [pfx + 'yo']))
  nodes.append(helper.make_node('Add', [pfx + 'yo', pfx + 'xi'], [pfx + 'idx']))
  nodes.append(helper.make_node('Gather', [src, pfx + 'idx'], [pfx + 'gg'], axis=0))
  return pfx + 'gg'


def _nv12_layout(cam_h: int, stride: int) -> tuple[int, int, int]:
  """VENUS NV12 布局的 (y_len, uv_len, frame_len)。

  UV 平面的偏移是 stride*align(cam_h,32)，**不是** cam_h*stride —— 与 camerad
  (webcam/camerad.cc 的 nv_y_plane) 和 nv12_info.get_nv12_info() 同一口径。
  1080 高度时两者差 15,360 B = 8 行：按 cam_h*stride 切 UV 会让色度整体上移 8 行
  （顶部 8 行读到 Y 的 padding=0，并在色度通道里造出一道假边缘）。
  """
  y_height = ((cam_h + 31) // 32) * 32
  uv_h = cam_h // 2
  y_len = stride * y_height
  uv_len = stride * uv_h
  return y_len, uv_len, y_len + uv_len


def warp_flat(nodes, pfx, frame_name, m_name, cam_w, cam_h, stride, model_w, model_h):
  """NV12 flat frame + M_inv -> flat YUV (model_h*3//2 * model_w) uint8."""
  uv_h = cam_h // 2
  y_len, uv_len, _ = _nv12_layout(cam_h, stride)
  _rs(nodes, m_name, 'Mf' + pfx, [9], pfx + 'rM')
  _rs(nodes, frame_name, pfx + 'flat', [-1], pfx + 'rF')
  _sl(nodes, pfx + 'ys', pfx + 'flat', [0], [y_len], [0], [1], pfx + 'yflat')
  _sl(nodes, pfx + 'us', pfx + 'flat', [y_len], [y_len + uv_len], [0], [1], pfx + 'uvflat')
  _rs(nodes, pfx + 'uvflat', pfx + 'uv2d', [uv_h, stride], pfx + 'rU')
  for tag, st in (('u', 0), ('v', 1)):     # deinterleave the NV12 UV plane
    _sl(nodes, pfx + 'd' + tag, pfx + 'uv2d', [st], [cam_w], [1], [2], pfx + 'ch' + tag)
    _rs(nodes, pfx + 'ch' + tag, pfx + tag + 'flat', [-1], pfx + 'rC' + tag)
  y = _affine(nodes, pfx + 'Y', 'Mf' + pfx, pfx + 'yflat', model_w, model_h, cam_w, cam_h, stride - cam_w, None)
  u = _affine(nodes, pfx + 'U', 'Mf' + pfx, pfx + 'uflat', model_w // 2, model_h // 2, cam_w // 2, cam_h // 2, 0, UV_SCALE)
  v = _affine(nodes, pfx + 'V', 'Mf' + pfx, pfx + 'vflat', model_w // 2, model_h // 2, cam_w // 2, cam_h // 2, 0, UV_SCALE)
  # cat the three FLAT pieces, then reshape -- warp_perspective_tinygrad returns a flat tensor
  nodes.append(helper.make_node('Concat', [y, u, v], [pfx + 'uv3'], axis=0))
  H, W = model_h, model_w
  _rs(nodes, pfx + 'uv3', pfx + 'yuv', [H * 3 // 2, W], pfx + 'rY')
  # frames_to_tensor: Y split into 4 quadrant channels, then U, V
  _sl(nodes, pfx + 'ee', pfx + 'yuv', [0, 0], [H, W], [0, 1], [2, 2], pfx + 'yee')
  _sl(nodes, pfx + 'oe', pfx + 'yuv', [1, 0], [H, W], [0, 1], [2, 2], pfx + 'yoe')
  _sl(nodes, pfx + 'eo', pfx + 'yuv', [0, 1], [H, W], [0, 1], [2, 2], pfx + 'yeo')
  _sl(nodes, pfx + 'oo', pfx + 'yuv', [1, 1], [H, W], [0, 1], [2, 2], pfx + 'yoo')
  _sl(nodes, pfx + 'u2', pfx + 'yuv', [H], [H + H // 4], [0], [1], pfx + 'uu')
  _sl(nodes, pfx + 'v2', pfx + 'yuv', [H + H // 4], [H + H // 2], [0], [1], pfx + 'vv')
  for n in ('uu', 'vv'):
    _rs(nodes, pfx + n, pfx + n + 'r', [H // 2, W // 2], pfx + 'r' + n)
  nodes.append(helper.make_node('Concat', [pfx + x for x in ('yee', 'yoe', 'yeo', 'yoo', 'uur', 'vvr')],
                                [pfx + 'cat6'], axis=0))
  return pfx + 'cat6'


# --------------------------------------------------------------------------- source handling
def strip_custom_domains(m) -> int:
  """Drop nodes in custom domains (e.g. org.tinygrad), rewiring consumers to their input.

  The one such node in the big model is a no-op `Contiguous`; tinygrad's ONNX parser rejects the
  domain outright, and MIGraphX has no implementation for it either.
  """
  g = m.graph
  custom = [(i, n) for i, n in enumerate(g.node) if n.domain and n.domain not in ('', 'ai.onnx')]
  rename = {}
  for _, n in custom:
    if len(n.input) == 1 and len(n.output) == 1:
      rename[n.output[0]] = n.input[0]
  keep = [n for i, n in enumerate(g.node) if i not in {i for i, _ in custom}]
  for n in keep:
    for j, nm in enumerate(n.input):
      if nm in rename:
        n.input[j] = rename[nm]
  for o in g.output:
    if o.name in rename:
      o.name = rename[o.name]
  del g.node[:]
  g.node.extend(keep)
  kept = [o for o in m.opset_import if not o.domain or o.domain == 'ai.onnx']
  del m.opset_import[:]
  m.opset_import.extend(kept)
  return len(custom)


def _sha256(path: str) -> str:
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for block in iter(lambda: f.read(1 << 22), b''):
      h.update(block)
  return h.hexdigest()


def fetch_source(entry: dict, dest: str) -> str:
  """Return a local path to the source ONNX, downloading + verifying it when the entry is remote."""
  if 'onnx' in entry:
    path = os.path.join(HERE, entry['onnx'])
    if not os.path.exists(path):
      raise FileNotFoundError(f'{path} (entry uses an in-repo onnx)')
    print(f'  source: in-repo {path} ({os.path.getsize(path)/1e6:.1f} MB)', flush=True)
    return path

  url = entry['url']
  if os.path.exists(dest) and entry.get('sha256') and _sha256(dest) == entry['sha256']:
    print(f'  source: cached {dest} (sha256 verified)', flush=True)
    return dest
  os.makedirs(os.path.dirname(dest), exist_ok=True)
  print(f'  source: downloading {url}\n          -> {dest}', flush=True)
  # 走没走代理要看得见：scons 的 ENV 是白名单，漏了 http(s)_proxy 就会直连，
  # GitHub release 资产直连可能只有几十 KB/s（本机实测 60KB/s vs 走代理 6.2MB/s）。
  _px = os.environ.get('https_proxy') or os.environ.get('http_proxy') or os.environ.get('all_proxy')
  print(f'          proxy: {_px or "无（直连）——若极慢，检查 scons 是否透传了 http(s)_proxy"}', flush=True)
  tmp = dest + '.part'
  # HTTP/2 through a proxy stalls on large files; HTTP/1.1 is reliable here.
  req = urllib.request.Request(url, headers={'User-Agent': 'openpilot-compile-migraphx'})
  with urllib.request.urlopen(req) as r, open(tmp, 'wb') as f:
    total = int(r.headers.get('Content-Length') or 0)
    done = 0
    while chunk := r.read(1 << 22):
      f.write(chunk)
      done += len(chunk)
      if total:
        print('\r          %5.1f%% (%.0f/%.0f MB)' % (100 * done / total, done / 1e6, total / 1e6),
              end='', flush=True)
  print(flush=True)
  want = entry.get('sha256')
  if want and _sha256(tmp) != want:
    os.remove(tmp)
    raise RuntimeError(f'sha256 mismatch for {url}')
  if want:
    print('  source: sha256 verified', flush=True)
  os.replace(tmp, dest)
  return dest


# --------------------------------------------------------------------------- fusion
def build_fused_onnx(model_path, out_path, cam_w, cam_h, stride, frame_skip,
                     model_w=MODEL_W, model_h=MODEL_H, fix_domains=False):
  m = onnx.load(model_path, load_external_data=False)
  if fix_domains:
    n = strip_custom_domains(m)
    print(f'  stripped {n} custom-domain node(s)', flush=True)
  g = m.graph
  in_names = {i.name for i in g.input}
  new_nodes = []          # must come FIRST: the model's nodes consume their outputs

  for pfx, frame_in, m_in, tag in (('WR_', 'frame_road', 'tfm', 'road'),
                                   ('WW_', 'frame_wide', 'big_tfm', 'wide')):
    src = warp_flat(new_nodes, pfx, frame_in, m_in, cam_w, cam_h, stride, model_w, model_h)
    _rs(new_nodes, src, 'warp6_' + tag, [1, 6, model_h // 2, model_w // 2], 'r6' + tag)

  replacements = {}
  if 'new_img' in in_names:
    # history lives inside the model (SupercomboWithHistory): just stack the two warped cameras
    new_nodes.append(helper.make_node('Concat', ['warp6_road', 'warp6_wide'], ['new_img_new'], axis=0))
    replacements['new_img'] = 'new_img_new'
    extra_inputs, extra_outputs = [], []
  elif 'img' in in_names and 'big_img' in in_names:
    # the model's `img` is frame_skip-sampled from a ring, NOT two adjacent frames, so the ring
    # has to live in the graph (n_slots slots of 6 channels, sampled every frame_skip)
    n_slots = frame_skip * (12 // 6 - 1) + 1
    picks = list(range(0, n_slots, frame_skip))
    for tag in ('road', 'wide'):
      _sl(new_nodes, 'drop' + tag, 'ring_' + tag, [6], [n_slots * 6], [1], [1], 'ring_kept_' + tag)
      new_nodes.append(helper.make_node('Concat', ['ring_kept_' + tag, 'warp6_' + tag],
                                        ['ring_next_' + tag], axis=1))
      parts = []
      for i, slot in enumerate(picks):
        _sl(new_nodes, 'p%s%d' % (tag, i), 'ring_next_' + tag, [slot * 6], [(slot + 1) * 6],
            [1], [1], 'pk_%s_%d' % (tag, i))
        parts.append('pk_%s_%d' % (tag, i))
      new_nodes.append(helper.make_node('Concat', parts, ['img_new_' + tag], axis=1))
    replacements['img'] = 'img_new_road'
    replacements['big_img'] = 'img_new_wide'
    ring_shape = [1, n_slots * 6, model_h // 2, model_w // 2]
    extra_inputs = [helper.make_tensor_value_info('ring_road', TensorProto.UINT8, ring_shape),
                    helper.make_tensor_value_info('ring_wide', TensorProto.UINT8, ring_shape)]
    extra_outputs = [helper.make_tensor_value_info('ring_next_' + t, TensorProto.UINT8, ring_shape)
                     for t in ('road', 'wide')]
    print(f'  frame ring: {n_slots} slots, picks={picks}', flush=True)
  else:
    raise RuntimeError(f'unsupported model inputs: {sorted(in_names)}')

  # Chronos 还带一个 light_img（SunnyPilot 的红绿灯/灯光视角，diff 在于变换矩阵而不是目标尺寸）：
  # 用 main camera 帧 + light_tfm 做同样的 512x256 warp/frames_to_tensor，得到 [1,6,128,256] uint8，
  # 与 QCOM Chronos 包的 light warp 对齐（light_tfm 由 modeld 按 light_warp_matrix 计算传入）。
  if 'light_img' in in_names:
    src = warp_flat(new_nodes, 'WL_', 'frame_road', 'light_tfm', cam_w, cam_h, stride, model_w, model_h)
    _rs(new_nodes, src, 'light_img_new', [1, 6, model_h // 2, model_w // 2], 'r6light')
    replacements['light_img'] = 'light_img_new'
    extra_inputs = [*extra_inputs, helper.make_tensor_value_info('light_tfm', TensorProto.FLOAT, [3, 3])]

  orig = list(g.node)
  consumed_set = set(replacements)
  for nd in orig:                            # repoint the model's image inputs at the warps
    for i, nm in enumerate(nd.input):
      if nm in replacements:
        nd.input[i] = replacements[nm]
  del g.node[:]
  g.node.extend(new_nodes + orig)

  keep_in = [i for i in g.input if i.name not in consumed_set]
  del g.input[:]
  g.input.extend(keep_in)
  _, _, frame_len = _nv12_layout(cam_h, stride)
  g.input.extend([
    helper.make_tensor_value_info('frame_road', TensorProto.UINT8, [1, frame_len]),
    helper.make_tensor_value_info('frame_wide', TensorProto.UINT8, [1, frame_len]),
    helper.make_tensor_value_info('tfm', TensorProto.FLOAT, [3, 3]),
    helper.make_tensor_value_info('big_tfm', TensorProto.FLOAT, [3, 3]),
    *extra_inputs,
  ])
  outs = list(g.output)
  del g.output[:]
  g.output.extend(outs)
  g.output.extend(extra_outputs)

  m.ir_version = 10
  onnx.checker.check_model(m)
  onnx.save(m, out_path)
  print(f'  fused onnx: {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB, {len(g.node)} nodes, '
        f'{len(g.input)} in / {len(g.output)} out)', flush=True)
  return out_path


def _quantize_int8(prog, target, n_samples: int) -> None:
  """对 conv/dot 做 int8 量化（MIGRAPHX_INT8_CALIB=<n> 时启用）。

  校准先用 generate_argument 的随机输入把流程跑通，精度再和 fp16 版输出对比评估。
  """
  _ensure_migraphx_importable()
  import migraphx
  shapes = prog.get_parameter_shapes()
  calib = [{name: migraphx.generate_argument(s, i + 1) for name, s in shapes.items()}
           for i in range(n_samples)]
  migraphx.quantize_int8(prog, target, calib)
  print('    int8 quantized (conv/dot, %d calibration samples)' % n_samples, flush=True)


def compile_mxr(onnx_path, mxr_path):
  # 先读融合图输入/输出，并在 import migraphx 之前设置环境变量：若 MIGraphX 在库加载时读取
  # MIGRAPHX_DISABLE_MULTI_OUTPUT_FUSION，import 之后再设就无效了。
  # multi-output fusion 会把多个图输出 fuse 成返回 tuple 的 kernel，运行时 hip::copy 从 tuple
  # 元素拷贝到输出参数会触发 illegal memory access（Chronos 复现）；普通单/三输出模型不受影响。
  fused = onnx.load(onnx_path, load_external_data=False)
  if 'light_tfm' in {i.name for i in fused.graph.input} or len(fused.graph.output) > 3:
    os.environ['MIGRAPHX_DISABLE_MULTI_OUTPUT_FUSION'] = '1'
  del fused
  _ensure_migraphx_importable()
  import migraphx
  # 这两步都可能各跑一两分钟且中间没有输出，进度提示是必要的
  # （否则从外面看就像卡住了；CPU 满载、GPU 基本空闲是正常的：codegen 在 CPU 上）
  t = time.perf_counter()
  print('    parsing ...', flush=True)
  p = migraphx.parse_onnx(onnx_path)
  print('    parsing done (%.1fs), compiling on GPU target (CPU-bound, can take minutes) ...'
        % (time.perf_counter() - t), flush=True)
  target = migraphx.get_target('gpu')
  # 两个默认关闭的实验开关（不影响原行为）：
  #   MIGRAPHX_EXHAUSTIVE_TUNE=1  → 编译期穷举搜索最优 kernel（编译更慢，运行时可能更快）
  #   MIGRAPHX_INT8_CALIB=<n>     → conv/dot int8 量化（n 组随机输入校准；权重流量减半）
  exhaustive = os.getenv('MIGRAPHX_EXHAUSTIVE_TUNE', '0') == '1'
  calib_n = int(os.getenv('MIGRAPHX_INT8_CALIB', '0') or '0')
  if calib_n:
    _quantize_int8(p, target, calib_n)
  t = time.perf_counter()
  # offload_copy defaults to True in the python binding, and that implicit host->device path
  # faults on this target; the runtime moves parameters to the GPU itself instead.
  p.compile(target, offload_copy=False, exhaustive_tune=exhaustive)
  print('    compiled in %.1fs (exhaustive_tune=%s, int8_calib=%d), saving ...'
        % (time.perf_counter() - t, exhaustive, calib_n), flush=True)
  # 先写临时文件再原子替换：编译/save 中途挂掉（例如 GPU wedge）时，旧的 .mxr 保持完好，
  # 否则一次失败会把原本可用的产物覆盖成半残文件，只能重新拉源再编。
  # 临时名保留 .mxr 后缀，避免 migraphx.save 按扩展名挑格式。
  tmp_path = mxr_path[:-4] + '.tmp.mxr' if mxr_path.endswith('.mxr') else mxr_path + '.tmp.mxr'
  migraphx.save(p, tmp_path)
  os.replace(tmp_path, mxr_path)
  print(f'  mxr: {mxr_path} ({os.path.getsize(mxr_path)/1e6:.1f} MB)', flush=True)


def write_sidecar(mxr_path, model_path, cam_w, cam_h, frame_skip):
  """Write the metadata the runtime needs next to the .mxr.

  This is everything ModelState used to read out of the tinygrad pkl (the source model's
  input_shapes/output_slices plus the frame_skip the graph was built with), so an installation
  running this backend needs neither the pkl nor tinygrad at all.
  """
  # Read the ONNX's own metadata directly: get_model_metadata.py imports tinygrad's OnnxPBParser,
  # and this backend must stay free of that dependency (it only needs the `onnx` package).
  m = onnx.load(model_path, load_external_data=False)
  props = {p.key: p.value for p in m.metadata_props}
  if 'output_slices' not in props:
    raise RuntimeError(f'{model_path} carries no output_slices metadata; cannot write the sidecar')
  slices = pickle.loads(codecs.decode(props['output_slices'].encode(), 'base64'))
  input_shapes = {}
  for i in m.graph.input:
    dims = [int(d.dim_value) for d in i.type.tensor_type.shape.dim]
    if all(d > 0 for d in dims):
      input_shapes[i.name] = dims
  sidecar = {
    'source': os.path.basename(model_path),
    'camera_resolution': [cam_w, cam_h],
    'frame_skip': frame_skip,
    'input_shapes': input_shapes,
    # a slice endpoint may legitimately be None ('to the end'); JSON encodes that as null
    'output_slices': {k: [v.start, v.stop] for k, v in slices.items()},
  }
  path = mxr_path + '.json'   # named <mxr>.json so one gitignore rule covers both
  with open(path, 'w') as f:
    json.dump(sidecar, f, indent=1, sort_keys=True)
  print(f'  meta: {path} ({os.path.getsize(path)} bytes, {len(sidecar["output_slices"])} output slices)',
        flush=True)
  return path


# --------------------------------------------------------------------------- cli
def load_sources() -> dict:
  with open(SOURCES) as f:
    return json.load(f)['models']


def _modelinfo_dirs() -> list:
  """Where the model manager keeps its bundle descriptions (repo + downloaded)."""
  repo = os.path.abspath(os.path.join(HERE, '..', '..'))
  dirs = [os.path.join(repo, 'sunnypilot', 'modeld_v2', 'models')]
  try:
    sys.path.insert(0, repo)
    from openpilot.common.hardware.hw import Paths
    dirs.append(Paths.model_root())
  except Exception:
    pass
  return dirs


def slugify(name: str) -> str:
  """与 register_local_model.py / modeld_v2 SConscript 的 slug 规则保持一致。"""
  return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')


def artifact_name_for(folder: str):
  """Map an ONNX folder (e.g. 'Rebellious Hope') to the artifact the manager would download.

  'Rebellious Hope' -> rebellious_hope.modelinfo.json -> 'rebellious_hope_driving_tinygrad.pkl'.
  Using that name for the .mxr is what makes switching a bundle switch the compiled graph too.

  sidecar 不存在时（首次 clone 的常态：sidecar 是编译后由 register_local_model.py 生成的，
  且被 .gitignore 忽略）用 slug 兜底。不兜底就会死循环：没有 sidecar -> 无法命名 -> 跳过编译
  -> 永远不会有 sidecar，模型管理器里只剩内置默认模型和大模型。
  """
  key = slugify(os.path.basename(os.path.normpath(folder)))
  for d in _modelinfo_dirs():
    p = os.path.join(d, key + '.modelinfo.json')
    if os.path.exists(p):
      with open(p) as f:
        name = (json.load(f).get('artifact') or {}).get('file_name')
      if name:
        return name
  return f'{key}_driving_tinygrad.pkl'


def _script_newer_than(mxr: str) -> bool:
  """compile_migraphx.py 比 .mxr 新 → 脚本改过了，产物已过期，需要重编。

  这样"改了编译脚本"能自动触发重编，不必手动删产物；脚本没改时 scons 判 target 最新，
  整条命令都不会跑，零额外开销。MIGRAPHX_IGNORE_STALE=1 可临时关掉
  （临时加 print 调试脚本时不想触发 20~30 分钟的全量重编）。
  """
  if os.getenv('MIGRAPHX_IGNORE_STALE'):
    return False
  return os.path.exists(mxr) and os.path.getmtime(mxr) < os.path.getmtime(os.path.abspath(__file__))


def build_one(src, mxr, entry_fix_domains, cam_w, cam_h, stride, frame_skip, keep_onnx, force):
  fused = mxr[:-4] + '.onnx' if mxr.endswith('.mxr') else mxr + '.onnx'
  if os.path.exists(mxr) and not force and not _script_newer_than(mxr):
    print('    .mxr already built, skipping compile (use --force to rebuild)', flush=True)
  else:
    if os.path.exists(mxr) and not force:
      print('    compile_migraphx.py 比 .mxr 新 → 重编', flush=True)
    build_fused_onnx(src, fused, cam_w, cam_h, stride, frame_skip, fix_domains=entry_fix_domains)
    compile_mxr(fused, mxr)
    if not keep_onnx and os.path.exists(fused):
      os.remove(fused)
  write_sidecar(mxr, src, cam_w, cam_h, frame_skip)


def folder_pointer(folder: str):
  """ONNX_SOURCE.json in a model folder: how to fetch a model too big to commit."""
  p = os.path.join(folder, 'ONNX_SOURCE.json')
  if os.path.exists(p):
    with open(p) as f:
      return {k: v for k, v in json.load(f).items() if not k.startswith('_')}
  return None


def compile_tree(src_root, output_dir, resolutions, frame_skip, keep_onnx, force, only=None,
                 artifact_name=None) -> int:
  """Build every <src_root>/*/driving_supercombo.onnx, named after the bundle it belongs to.

  A folder may instead carry ONNX_SOURCE.json (url + sha256) for a model too large to commit
  (the 766 MB Onnx Model History Bigv3). Such folders are opt-in: a plain sweep skips them so
  nothing accidentally starts a multi-GB download / half-hour compile; build one explicitly with
  --only "<folder>" (the ONNX_SOURCE.json notes show the exact command).
  """
  subs = sorted(d for d in os.listdir(src_root) if os.path.isdir(os.path.join(src_root, d)))
  if only:
    want = [w.lower() for w in only]
    subs = [s for s in subs if any(w in s.lower() for w in want)]
  # 指针目录（大模型）排到最后编：它是这台机器最容易触发 GPU wedge 的操作，
  # 万一中途挂掉，排在它前面的模型已经编完落盘，不会连带半残。
  subs.sort(key=lambda s: os.path.isfile(os.path.join(src_root, s, 'ONNX_SOURCE.json')))
  built = 0
  for sub in subs:
    folder = os.path.join(src_root, sub)
    print(f'{sub}', flush=True)
    ptr = folder_pointer(folder)
    if ptr is not None and not only:
      print(f'    skip: source-pointer folder is opt-in (use --only "{sub}")', flush=True)
      continue
    onnx = os.path.join(folder, (ptr or {}).get('file_name') or 'driving_supercombo.onnx')
    if not os.path.exists(onnx) and ptr is None:
      print('    skip: no driving_supercombo.onnx and no ONNX_SOURCE.json', flush=True)
      continue
    art = artifact_name or artifact_name_for(sub) or (ptr or {}).get('artifact_name') or None
    if not art:
      print('    skip: cannot name the artifact -- no matching *.modelinfo.json and no '
            'artifact_name in ONNX_SOURCE.json. The runtime looks for '
            '<bundle artifact.file_name>_<W>x<H>.mxr, so it needs that name.', flush=True)
      continue
    base = art[:-4] if art.endswith('.pkl') else art
    jobs = []
    for res in resolutions:
      cam_w, cam_h = (int(x) for x in res.split('x'))
      jobs.append((cam_w, cam_h, os.path.join(output_dir, f'{base}_{cam_w}x{cam_h}.mxr')))
    if ptr is not None and not os.path.exists(onnx):
      # 源是远程的且本机没缓存：只有真要干活（缺 .mxr / 缺 sidecar / --force）才值得拉源，
      # 否则仅报状态直接跳过 —— 产物在位时不该为了"确认一次"把整个模型重新下下来。
      todo = (force or not all(os.path.exists(m) and os.path.exists(m + '.json') for _, _, m in jobs)
              or any(_script_newer_than(m) for _, _, m in jobs))
      if not todo:
        for cam_w, cam_h, mxr in jobs:
          print(f'  {cam_w}x{cam_h} -> {os.path.basename(mxr)}', flush=True)
          print('    .mxr + sidecar already in place, skipping without fetching the source', flush=True)
          built += 1
        continue
      src = fetch_source({'url': ptr['url'], 'sha256': ptr.get('sha256')}, onnx)
    else:
      src = onnx
    for cam_w, cam_h, mxr in jobs:
      print(f'  {cam_w}x{cam_h} -> {os.path.basename(mxr)}', flush=True)
      build_one(src, mxr, bool((ptr or {}).get('needs_domain_fix')), cam_w, cam_h, ((cam_w + 127) // 128) * 128,
                frame_skip, keep_onnx, force)
      built += 1
  return built


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--model', help='entry name in migraphx_sources.json')
  ap.add_argument('--onnx', help='single supercombo ONNX file to build directly (e.g. local_models/foo_driving_supercombo.onnx)')
  ap.add_argument('--compile-dir', help='build every <dir>/*/driving_supercombo.onnx, e.g. ONNX')
  ap.add_argument('--output-dir', default=os.path.join(HERE, 'models'))
  ap.add_argument('--camera-resolutions', nargs='+', help='only 1920x1080 is supported by the MIGraphX backend')
  ap.add_argument('--artifact-name', help='override the artifact base name; the runtime looks for '
                                          '<this>_<W>x<H>.mxr (e.g. driving_tinygrad for the stock chain)')
  ap.add_argument('--frame-skip', type=int, help='override (default 4)')
  ap.add_argument('--keep-onnx', action='store_true', help='keep the fused intermediate .onnx')
  ap.add_argument('--force', action='store_true', help='rebuild even if the .mxr exists')
  ap.add_argument('--only', action='append', nargs='+',
                  help='with --compile-dir: build only these sub-directories (repeatable)')
  ap.add_argument('--list', action='store_true', help='list the sources in migraphx_sources.json')
  args = ap.parse_args()

  if args.camera_resolutions and any(res != '1920x1080' for res in args.camera_resolutions):
    ap.error('MIGraphX backend only builds 1920x1080 artifacts')

  models = load_sources()
  if args.list or not (args.model or args.compile_dir or args.onnx):
    print('%-26s %-10s %s' % ('model', 'source', 'outputs'))
    for name, e in models.items():
      outs = ', '.join('driving_migraphx_%s.mxr' % r for r in e['camera_resolutions'])
      print('%-26s %-10s %s' % (name, 'in-repo' if 'onnx' in e else 'remote', outs))
    print('\n  --model <name>          build one source listed above')
    print('  --compile-dir <dir>     build every model under <dir> (e.g. ONNX/), named after the')
    print('                          model manager bundle it belongs to so the manager can switch')
    return 0

  os.makedirs(args.output_dir, exist_ok=True)

  if args.onnx:
    if not os.path.isfile(args.onnx):
      raise SystemExit(f'ONNX source not found: {args.onnx}')
    resolutions = ['1920x1080']
    frame_skip = args.frame_skip or 4
    base = args.artifact_name or os.path.splitext(os.path.basename(args.onnx))[0]
    for res in resolutions:
      cam_w, cam_h = (int(x) for x in res.split('x'))
      mxr = os.path.join(args.output_dir, f'{base}_{cam_w}x{cam_h}.mxr')
      print(f'  {cam_w}x{cam_h} -> {os.path.basename(mxr)} (frame_skip={frame_skip})', flush=True)
      build_one(args.onnx, mxr, True, cam_w, cam_h, ((cam_w + 127) // 128) * 128,
                frame_skip, args.keep_onnx, args.force)
    print('done', flush=True)
    return 0

  if args.compile_dir:
    resolutions = ['1920x1080']
    frame_skip = args.frame_skip or 4
    # --only 可重复传（scons 就是这么传的，每个模型一个 --only）：append+nargs 得到
    # [[..], [..]]，这里拍平成一维；不传时为 None，交给 compile_tree 走全量扫描。
    only = [name for group in (args.only or []) for name in group] or None
    print(f'compiling every model under {args.compile_dir} (frame_skip={frame_skip})', flush=True)
    n = compile_tree(args.compile_dir, args.output_dir, resolutions, frame_skip, args.keep_onnx,
                     args.force, only, args.artifact_name)
    print(f'done: {n} artifact(s) in {args.output_dir}', flush=True)
    return 0

  entry = models[args.model]
  resolutions = ['1920x1080']
  frame_skip = args.frame_skip or entry['frame_skip']
  cache = os.path.join(args.output_dir, os.path.basename(entry.get('url') or entry['onnx']))
  print(f'building {args.model}', flush=True)
  src = fetch_source(entry, cache)
  for res in resolutions:
    cam_w, cam_h = (int(x) for x in res.split('x'))
    mxr = os.path.join(args.output_dir, f'{args.artifact_name or "driving_migraphx"}_{cam_w}x{cam_h}.mxr')
    print(f'  {cam_w}x{cam_h} (stride={((cam_w + 127) // 128) * 128}, frame_skip={frame_skip})', flush=True)
    build_one(src, mxr, bool(entry.get('needs_domain_fix')), cam_w, cam_h, ((cam_w + 127) // 128) * 128,
              frame_skip, args.keep_onnx, args.force)
  print('done', flush=True)
  return 0


if __name__ == '__main__':
  sys.exit(main())
