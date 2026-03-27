from __future__ import annotations

import os
import stat
import shutil
import sys
import time
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[3]
OUTPUT_DIR = BASE_DIR / "Output"
SCENARIOS_DIR = OUTPUT_DIR / "scenarios"
COMPONENTS = ["flclient-1", "flclient-2", "flclient-3", "flserver"]


def _rmtree_onerror(func, path, exc_info) -> None:
    # Windows/OneDrive can keep files read-only or briefly locked.
    # We try to unprotect, retry once, then re-raise.
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        raise exc_info[1]


def remove_tree_with_retries(path: Path, retries: int = 12, delay_seconds: float = 2.0) -> bool:
    if not path.exists():
        return True

    for attempt in range(1, retries + 1):
        try:
            shutil.rmtree(path, onerror=_rmtree_onerror)
            return True
        except PermissionError:
            if attempt < retries:
                time.sleep(delay_seconds)
                continue
            return False
    return False


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python archive_output_scenario.py <sync|safa|scenario_name|--clear-active>")
        sys.exit(1)

    scenario_name = sys.argv[1].strip().lower()
    if scenario_name == "--clear-active":
        clear_active_output()
        return

    if not scenario_name:
        print("Scenario name is empty.")
        sys.exit(1)

    target_dir = SCENARIOS_DIR / scenario_name
    target_dir.mkdir(parents=True, exist_ok=True)

    copied_components: list[str] = []
    for component in COMPONENTS:
        source = OUTPUT_DIR / component
        if not source.exists():
            print(f"Skipping missing component: {source}")
            continue

        destination = target_dir / component
        if destination.exists():
            if not remove_tree_with_retries(destination):
                print(
                    "Error: could not remove destination folder after multiple retries "
                    f"(still locked): {destination}"
                )
                sys.exit(1)
        shutil.copytree(source, destination)
        copied_components.append(component)

    print(f"Archived scenario '{scenario_name}' to: {target_dir}")
    if copied_components:
        print("Copied components:")
        for component in copied_components:
            print(f"- {component}")
    else:
        print("No output folders were copied.")


def clear_active_output() -> None:
    for component in COMPONENTS:
        active_dir = OUTPUT_DIR / component
        if active_dir.exists():
            if remove_tree_with_retries(active_dir):
                print(f"Removed active output folder: {active_dir}")
            else:
                print(
                    f"Warning: could not remove active output folder yet (still locked): {active_dir}"
                )


if __name__ == "__main__":
    main()
