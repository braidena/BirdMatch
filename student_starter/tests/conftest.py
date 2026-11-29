"""
Makes `import dtw`, `import search`, `import dataset_loader` work from the
tests folder. By default the tests check the code in the folder above this
one (your code). Set BIRDMATCH_IMPL=/path/to/folder to test another folder.
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
impl = Path(os.environ.get("BIRDMATCH_IMPL", HERE.parent)).resolve()
sys.path.insert(0, str(impl.parent / "blackbox"))   # repo layout; harmless otherwise
sys.path.insert(0, str(impl))
