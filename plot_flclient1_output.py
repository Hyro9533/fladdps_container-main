from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).resolve().parent / "scripts" / "python" / "plots" / "plot_flclient1_output.py"),
    run_name="__main__",
)
