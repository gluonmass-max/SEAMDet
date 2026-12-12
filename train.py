"""Run the ai4rs train entry point with SEAMDet on the import path."""
import runpy
import sys
from pathlib import Path


if __name__ == '__main__':
    root = Path(__file__).resolve().parent / 'ai4rs'
    script = root / 'tools' / 'train.py'
    if not script.is_file():
        raise SystemExit('Missing ai4rs/tools/train.py. Follow the setup instructions in README.md.')
    sys.path.insert(0, str(root))
    runpy.run_path(str(script), run_name='__main__')
