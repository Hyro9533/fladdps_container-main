from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).resolve().parent / "scripts" / "python" / "analysis" / "plot_summary_stats.py"),
    run_name="__main__",
)
