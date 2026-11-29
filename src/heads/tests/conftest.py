import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("T2H_SYNTHETIC", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
