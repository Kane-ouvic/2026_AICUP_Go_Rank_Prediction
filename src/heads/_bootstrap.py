"""Put every code folder of this repository on sys.path (module names are unique across the folders)."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for _d in ('config', 'prepare', 'engine_features', 'finetune', 'heads', 'pipeline'):
    _p = str(SRC / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
