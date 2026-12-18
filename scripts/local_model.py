#!/usr/bin/env python3
"""Manage local (user-supplied / ONNX-compiled) driving models.

Examples:
  python3 scripts/local_model.py sources --roots local_models
  python3 scripts/local_model.py compile my_model --roots local_models
  python3 scripts/local_model.py list
  python3 scripts/local_model.py remove local_my_model
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))
# 新仓库布局把子模块放在独立目录；裸跑脚本时手动补上，避免 ModuleNotFoundError: opendbc
for _name in ("opendbc_repo", "msgq_repo", "rednose_repo", "tinygrad_repo", "teleoprtc_repo", "jetlink_repo"):
  _path = REPO_ROOT / _name
  if _path.is_dir() and str(_path) not in sys.path:
    sys.path.insert(0, str(_path))


def _root(args) -> Path:
  if args.root:
    return Path(args.root)
  from openpilot.starpilot.models.manager import ROOT
  return ROOT


def _print(payload) -> None:
  print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def cmd_sources(args) -> int:
  from openpilot.starpilot.models.local_sources import discover_sources
  roots = [Path(p) for p in args.roots] if args.roots else None
  _print(discover_sources(roots))
  return 0


def _select_sources(args) -> list[dict]:
  from openpilot.starpilot.models.local_sources import discover_sources
  roots = [Path(p) for p in args.roots] if args.roots else None
  sources = discover_sources(roots)
  if args.name:
    wanted = args.name.lower()
    selected = [s for s in sources if s["model_key"].lower() == wanted or s["name"].lower() == wanted]
    if not selected:
      raise SystemExit(f"Unknown local model source: {args.name} (available: {', '.join(s['name'] for s in sources)})")
    return selected
  if not args.all:
    raise SystemExit("Pass a model name or --all")
  return sources


def cmd_compile(args) -> int:
  from openpilot.starpilot.models.local_sources import compile_local_source
  root = _root(args)
  rows = []
  for source in _select_sources(args):
    row = compile_local_source(source, root=root, version=args.version, dev=args.dev, backend=args.backend,
                               cache_root=Path(args.cache) if args.cache else None)
    rows.append({"id": row["id"], "name": row["name"], "version": row["version"],
                 "artifact_sha256": row["artifact_sha256"], "compile_seconds": row.get("compile_seconds")})
  _print(rows)
  return 0


def cmd_install(args) -> int:
  from openpilot.starpilot.models.local_sources import install_local_artifact_file
  row = install_local_artifact_file(_root(args), Path(args.path), display_name=args.name, version=args.version, kind=args.kind)
  _print({"id": row["id"], "name": row["name"], "version": row["version"], "artifact_sha256": row["artifact_sha256"]})
  return 0


def cmd_list(args) -> int:
  from openpilot.starpilot.models.local_models import local_catalog
  _print(local_catalog(_root(args)))
  return 0


def cmd_sync(args) -> int:
  from openpilot.starpilot.models.local_sources import ensure_shipped_ch3_mxr, sync_local_models
  if not getattr(args, "skip_builtin", False):
    ensure_shipped_ch3_mxr()
  roots = [Path(p) for p in args.roots] if args.roots else None
  rows = sync_local_models(_root(args), backend=args.backend, dev=args.dev, roots=roots,
                           stamp_path=Path(args.stamp) if args.stamp else None)
  if not args.quiet:
    _print(rows)
  return 0


def cmd_remove(args) -> int:
  from openpilot.starpilot.models.local_models import local_catalog, remove_local_model, resolve_local_id
  root = _root(args)
  matches = resolve_local_id(root, args.model)
  if len(matches) != 1:
    if not matches:
      # Also allow exact id without normalization.
      matches = [args.model] if args.model in local_catalog(root) else []
    if len(matches) != 1:
      raise SystemExit(f"Ambiguous or unknown local model: {args.model}")
  mid = matches[0]
  ok = remove_local_model(root, mid)
  _print({"removed": mid if ok else None})
  return 0 if ok else 1


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--root", help="Model manager root (default: runtime models/v26 directory)")
  sub = parser.add_subparsers(dest="command", required=True)

  p = sub.add_parser("sources", help="List discovered ONNX sources")
  p.add_argument("--roots", nargs="*", help="Source directories (default: STARPILOT_LOCAL_MODEL_DIRS or ./local_models)")
  p.set_defaults(func=cmd_sources)

  for name, func in (("compile", cmd_compile),):
    p = sub.add_parser(name, help="Compile ONNX source(s) and register them as local models")
    p.add_argument("name", nargs="?", help="Source name or model key")
    p.add_argument("--all", action="store_true", help="Compile all discovered sources")
    p.add_argument("--roots", nargs="*", help="Source directories")
    p.add_argument("--version", default=None, choices=[f"v{v}" for v in range(8, 17)],
                   help="Behavior version (default: inferred; v15 for action-head supercombo, v8 otherwise)")
    p.add_argument("--dev", default=os.environ.get("DEV", "CPU:LLVM"), help="tinygrad device used for compilation")
    p.add_argument("--backend", default="auto", choices=("auto", "migraphx", "tinygrad"),
                   help="auto prefers MIGraphX (.mxr) for supercombo ONNX on AMD/PC, else tinygrad (.pkl)")
    p.add_argument("--cache", help="Download cache directory for pointer sources")
    p.set_defaults(func=func)

  p = sub.add_parser("install", help="Install an already compiled artifact")
  p.add_argument("path")
  p.add_argument("--name", required=True)
  p.add_argument("--version", default=None, choices=[f"v{v}" for v in range(8, 17)])
  p.add_argument("--kind", default="auto", choices=("auto", "pkl", "mxr"))
  p.set_defaults(func=cmd_install)

  p = sub.add_parser("list", help="List registered local models")
  p.set_defaults(func=cmd_list)

  p = sub.add_parser("sync", help="Compile/register only new or changed ONNX sources (used by scons)")
  p.add_argument("--roots", nargs="*", help="Source directories")
  p.add_argument("--backend", default="auto", choices=("auto", "migraphx", "tinygrad"))
  p.add_argument("--dev", default=os.environ.get("DEV", "CPU:LLVM"), help="tinygrad device used for compilation")
  p.add_argument("--stamp", help="Write a stamp file after a successful sync")
  p.add_argument("--skip-builtin", action="store_true", help="Do not compile the tracked built-in ch3 ONNX")
  p.add_argument("--quiet", action="store_true", help="Do not print the sync result JSON")
  p.set_defaults(func=cmd_sync)

  p = sub.add_parser("remove", help="Remove a registered local model")
  p.add_argument("model")
  p.set_defaults(func=cmd_remove)

  args = parser.parse_args(argv)
  return args.func(args)


if __name__ == "__main__":
  raise SystemExit(main())
