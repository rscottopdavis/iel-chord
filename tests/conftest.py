import sys
from pathlib import Path

# Import this repository's chord package, not another installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
