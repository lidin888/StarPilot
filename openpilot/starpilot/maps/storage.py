import os
from pathlib import Path
import re

from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths


# On device offline map tiles live under /data/media/0; on PC use a writable location under comma home.
STORAGE_ANCHOR = Path(Paths.log_root()) / 'osm' if PC else Path('/data/media/0')


def offline_root(anchor: Path = STORAGE_ANCHOR) -> Path:
  prefix = os.environ.get('OPENPILOT_PREFIX', '')
  if prefix and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', prefix) is None:
    raise ValueError('Invalid map storage namespace')
  name = f'starpilot-{prefix}' if prefix else 'starpilot'
  return anchor / name / 'maps/offline'
