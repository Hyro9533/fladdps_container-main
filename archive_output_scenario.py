from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).resolve().parent / "scripts" / "python" / "analysis" / "archive_output_scenario.py"),
    run_name="__main__",
)
