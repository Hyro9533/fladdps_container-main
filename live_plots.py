from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).resolve().parent / "scripts" / "python" / "plots" / "live_plots.py"),
    run_name="__main__",
)
