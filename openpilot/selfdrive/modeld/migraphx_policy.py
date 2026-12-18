"""MIGraphX policy backend.

Runs a *fused* ONNX graph — NV12 perspective warp + frame-history ring + supercombo — that was
compiled offline into a `.mxr`, so the whole per-frame pipeline is a single MIGraphX run with
no tinygrad in the loop and no host round-trips for intermediate tensors.

Why the warp is inside the graph: `run_policy` used to take `img`/`big_img` that tinygrad's
separate warp produced. Keeping that split means every frame's warped image has to cross
tinygrad's device -> host -> MIGraphX's device, which measured *far* worse than just leaving the
policy on tinygrad. With the warp fused, the only per-frame transfers are the raw camera frames
going in and the prediction coming out.

Why the parameters are allocated once in host-visible memory: building them per frame with
`to_gpu(argument_from_pointer(...))` allocates a fresh device buffer for *every* parameter
(13 of them, 10 MB total, including two 983 kB ring buffers that only ever hold the graph's own
output) and measured 2.4 ms of the frame budget. Allocating host-visible arguments once and
writing through `data_ptr()` costs 0.57 ms instead, and lets the outputs be read straight out of
the same mapping. Wrapping the caller's buffer zero-copy is *not* an option: the GPU then reads
uncacheable memory and the frame takes 12 ms.

This backend is optional and AMD-only: `ModelState` keeps using the tinygrad pkl whenever this
module cannot load or the artifact is missing.

Graph contract (built by compile_migraphx.py):
  in : frame_road, frame_wide (1, N) u8 | tfm, big_tfm (3,3) f32
       features_buffer (1,24,512) f16 | desire_pulse (1,25,8) f16
       traffic_convention (1,2) f16 | action_t (1,2) f16
       ring_road, ring_wide (1, 30, 128, 256) u8          <- frame history, fed back each frame
  out: outputs (1,2576) f16 | ring_next_road, ring_next_wide (1, 30, 128, 256) u8
"""
import ctypes
import json
import os
import sys

import numpy as np

MGX2NP = {'float_type': np.float32, 'half_type': np.float16, 'uint8_type': np.uint8,
          'int8_type': np.int8, 'int32_type': np.int32, 'int64_type': np.int64,
          'uint16_type': np.uint16, 'uint32_type': np.uint32, 'uint64_type': np.uint64,
          'bool_type': np.bool_}


def _ensure_migraphx_importable() -> bool:
  """Import migraphx without requiring PYTHONPATH warnings in the modeld venv.

  The ROCm Python bindings live in the system dist-packages (MIGraphX.pth points at
  /opt/rocm-*/lib). The project venv does not read that .pth, so add its directory if
  the normal import fails.
  """
  try:
    import migraphx  # noqa: F401
    return True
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
  try:
    import migraphx  # noqa: F401
    return True
  except Exception:
    return False


def migraphx_available() -> bool:
  return _ensure_migraphx_importable()


class MIGraphXPolicy:
  """One fused graph, all parameters pre-allocated in host-visible GPU memory."""

  def __init__(self, mxr_path: str, frame_buf_size: int):
    if not _ensure_migraphx_importable():
      raise RuntimeError('migraphx python module is not available')
    import migraphx
    self._mx = migraphx
    self.p = migraphx.load(mxr_path)
    # load 内部的 hipMalloc/hipMemcpy 是异步的，必须等它们真正完成，
    # 否则后续操作可能与残留分配竞争，导致 GPU wedge 或 hipMalloc 段错误。
    self._mx.gpu_sync()
    if not self.p.is_compiled():
      raise RuntimeError(f'{mxr_path} is not a compiled .mxr')
    self.shapes = self.p.get_parameter_shapes()
    self.frame_buf_size = frame_buf_size

    # Metadata comes from the sidecar compile_migraphx.py writes next to the .mxr, so a runtime
    # using this backend needs neither the tinygrad pkl nor tinygrad itself.
    meta_path = mxr_path + '.json'   # named <mxr>.json so one gitignore rule covers both
    if not os.path.exists(meta_path):
      raise RuntimeError(f'{meta_path} is missing (compile_migraphx.py writes it next to the .mxr)')
    with open(meta_path) as f:
      meta = json.load(f)
    self.input_shapes = meta['input_shapes']
    self.output_slices = {k: slice(None if v[0] is None else int(v[0]),
                                None if v[1] is None else int(v[1]))
                          for k, v in meta['output_slices'].items()}
    self.frame_skip = int(meta['frame_skip'])

    # The parameters this graph shares with the source model must have kept their shapes; a
    # mismatch means the .mxr and its meta file came from different builds.
    for name, src_shape in self.input_shapes.items():
      if name in self.shapes:
        want = tuple(int(x) for x in self.shapes[name].lens())
        if tuple(src_shape) != want:
          raise RuntimeError(f'{os.path.basename(mxr_path)} expects {name}{want} but its meta file '
                             f'says {tuple(src_shape)}: the .mxr and its .json are out of sync')

    # Chronos 的 light warp：编译期融合了 light_img，但每帧的 light_tfm 由 modeld 按标定计算后传入
    self.use_light_tfm = 'light_tfm' in self.shapes

    # 大模型（SupercomboWithHistory）：历史在图的 state_* 里，没有 feat/desire 队列
    self.is_history = 'state_feat_q' in self.input_shapes
    if self.is_history:
      self.feat_steps = self.feat_dim = self.desire_steps = self.desire_dim = 0
    else:
      fb = self.input_shapes['features_buffer']  # (1, 24, 512) - past features only
      dp = self.input_shapes['desire_pulse']     # (1, 25, 8)
      self.feat_steps, self.feat_dim = int(fb[1]), int(fb[2])
      self.desire_steps, self.desire_dim = int(dp[1]), int(dp[2])
      # these two rings are maintained here (they are small); the *image* rings live in the graph
      self.feat_q = np.zeros((self.frame_skip * self.feat_steps, 1, self.feat_dim), dtype=np.float32)
      self.desire_q = np.zeros((self.frame_skip * self.desire_steps, 1, self.desire_dim), dtype=np.float32)

    # ---- allocate every parameter once, in host-visible memory, and keep writable views ----
    self.args, self.views = {}, {}
    for name, shape in self.shapes.items():
      arg = migraphx.allocate_gpu(shape, True)
      nbytes = int(np.prod(tuple(int(x) for x in shape.lens()))) * (
        np.dtype(next((v for k, v in MGX2NP.items() if k in str(shape)), np.float32)).itemsize)
      raw = np.frombuffer((ctypes.c_ubyte * nbytes).from_address(arg.data_ptr()), dtype=np.uint8)
      self.args[name] = arg
      # view while still flat, then reshape: viewing a (1,2576) u8 array as f16 would halve the
      # last axis instead of reinterpreting the bytes
      self.views[name] = raw.view(
        next((v for k, v in MGX2NP.items() if k in str(shape)), np.float32)
      ).reshape(tuple(int(x) for x in shape.lens()))

    # The graph's image ring alternates between two buffers, because one frame writes the next
    # value of the same ring it reads. Output order is the model's own outputs first, then
    # ring_next_road, ring_next_wide (see compile_migraphx.build_fused_onnx).
    self.ring_names = [n for n in self.shapes if n.startswith('ring_')]
    self.out_names = sorted(n for n in self.shapes if n.startswith('main:#output_'))
    if self.ring_names:
      ring_shape = tuple(int(x) for x in self.shapes[self.ring_names[0]].lens())
      ring_outs = [n for n in self.out_names if tuple(int(x) for x in self.shapes[n].lens()) == ring_shape]
      if len(ring_outs) != len(self.ring_names):
        raise RuntimeError(f'cannot pair {self.ring_names} with the graph outputs {self.out_names}')
      self.ring_pairs = []          # (in_name, out_name, buffer_a, buffer_b)
      for ring_in, ring_out in zip(self.ring_names, ring_outs):
        # one frame writes the same ring it reads, so it needs two buffers that swap roles
        self.ring_pairs.append((ring_in, ring_out, self.args[ring_in],
                                migraphx.allocate_gpu(self.shapes[ring_in], True)))
    else:
      self.ring_pairs = []
    # 图像 ring 与 state_* 共用同一个翻转位（见 run()）
    self.ring_flip = 0

    # SupercomboWithHistory（大模型）：帧/desire/feature 历史在图的 state_* 输入里，每帧吐
    # next_state_*。和图像 ring 同理，一帧里既读又写同一块 buffer 有 aliasing 风险 → 也 ping-pong，
    # 回写只是交换 args（零拷贝）。MIGraphX 把输出也当 parameter（main:#output_N，名字在编译后丢了），
    # 所以 state 配对只能按形状做。冷启动时两个 buffer 都清零。
    self.state_pairs = []
    if self.is_history:
      for state_in in sorted(n for n in self.shapes if n.startswith('state_')):
        st_shape = tuple(int(x) for x in self.shapes[state_in].lens())
        outs = [n for n in self.out_names if tuple(int(x) for x in self.shapes[n].lens()) == st_shape]
        if len(outs) != 1:
          raise RuntimeError(f'cannot pair {state_in}{st_shape} with the graph outputs {outs}')
        self.views[state_in][...] = 0
        self.state_pairs.append((state_in, outs[0], self.args[state_in],
                                 migraphx.allocate_gpu(self.shapes[state_in], True)))
    # policy 输出 = 没被 ring/state 配对掉的那个输出（不能假设 out_names[0]）
    _paired = {o for _, o, _, _ in self.ring_pairs + self.state_pairs}
    self.policy_out = next(n for n in self.out_names if n not in _paired)

  # ---- helpers -------------------------------------------------------------------------------
  def _src_view(self, ptr: int, nbytes: int) -> np.ndarray:
    return np.frombuffer((ctypes.c_ubyte * nbytes).from_address(ptr), dtype=np.uint8)

  # ---- per-frame -----------------------------------------------------------------------------
  def run(self, frame_road_ptr: int, frame_wide_ptr: int, tfm: np.ndarray, big_tfm: np.ndarray,
          desire: np.ndarray, traffic_convention: np.ndarray, action_t: np.ndarray,
          prev_feat: np.ndarray, light_tfm: np.ndarray | None = None) -> np.ndarray:
    """One frame. Rings and outputs live in our own buffers, so nothing round-trips through HIP."""
    # shift + sample the two small rings exactly like compile_modeld.shift_and_sample/sample_skip
    # （大模型没有这两个队列，历史由 state_* 承担）
    if not self.is_history:
      self.feat_q[:-1] = self.feat_q[1:]
      self.feat_q[-1] = prev_feat.reshape(1, self.feat_dim)
      self.desire_q[:-1] = self.desire_q[1:]
      self.desire_q[-1] = desire.reshape(1, self.desire_dim)

    for name, ptr in (('frame_road', frame_road_ptr), ('frame_wide', frame_wide_ptr)):
      self.views[name][...] = self._src_view(ptr, self.views[name].nbytes)
    self.views['tfm'][...] = tfm
    self.views['big_tfm'][...] = big_tfm
    if self.use_light_tfm:
      self.views['light_tfm'][...] = (np.eye(3, dtype=np.float32) if light_tfm is None
                                      else np.asarray(light_tfm, dtype=np.float32).reshape(3, 3))
    self.views['traffic_convention'][...] = traffic_convention.reshape(self.views['traffic_convention'].shape)
    self.views['action_t'][...] = action_t.reshape(self.views['action_t'].shape)
    if self.is_history:
      # 大模型：desire 逐帧直接喂（8,），采样/历史全由 state_* 承担
      self.views['desire'][...] = desire.reshape(self.views['desire'].shape)
    else:
      # sample_skip: buf[::frame_skip].flatten(0,1) -> (1, steps, dim)
      self.views['features_buffer'][...] = self.feat_q[::self.frame_skip].reshape(
        self.views['features_buffer'].shape)
      # sample_desire: reshape(-1, frame_skip, ...).max(1) -> max-pool over each frame_skip group
      pooled = self.desire_q.reshape(self.desire_steps, self.frame_skip, 1, self.desire_dim).max(1)
      self.views['desire_pulse'][...] = pooled.reshape(self.views['desire_pulse'].shape)

    run_args = dict(self.args)
    # ping-pong: this frame's output goes to the other buffer, the two swap for the next frame
    # （图像 ring 和 state_* 共用同一套逻辑，配对列表合起来处理）
    for in_name, out_name, buf_a, buf_b in self.ring_pairs + self.state_pairs:
      run_args[in_name], run_args[out_name] = (buf_b, buf_a) if self.ring_flip else (buf_a, buf_b)
    self.ring_flip ^= 1

    self.p.run(run_args)
    self._mx.gpu_sync()
    # the prediction is fp16 and lives in the mapping we already have: read it in place
    return self.views[self.policy_out].astype(np.float32).ravel()


def mxr_path_for_pkl(pkl_path, cam_w: int, cam_h: int) -> str:
  """The .mxr that belongs to a given model artifact.

  Derived from the model manager's active artifact file name, so switching a bundle in the model
  manager switches which compiled graph gets loaded -- the same way it used to switch the pkl.
  The camera resolution is part of the name because the warp baked into the graph is
  resolution specific (the pkl carried one warp JIT per resolution).
  """
  p = os.fspath(pkl_path)
  return (p[:-4] if p.endswith('.pkl') else p) + f'_{cam_w}x{cam_h}.mxr'
