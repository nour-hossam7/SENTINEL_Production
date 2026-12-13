"""Backward-compatible root entry point for scripts.validate_setup."""
from pathlib import Path
from runpy import run_path


if __name__ == '__main__':
    run_path(str(Path(__file__).resolve().parent / 'scripts' / 'validate_setup.py'), run_name='__main__')
