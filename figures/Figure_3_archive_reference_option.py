"""Compatibility entry point: archived P26 is now the primary reference."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).with_name("Figure_3_left_right_panel.py")), run_name="__main__")
