from __future__ import annotations

import argparse
import csv
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


ALGO_LABELS = {
    "sync": "FedAvg",
    "safa": "SAFE",
}


@dataclass
class RunMetrics:
    testbed: str
    scenario: str
    algorithm: str
    run_index: int
    server_convergence_time_s: float | None
    server_avg_aggregation_wo_first_s: float | None
    server_first_aggregation_s: float | None
    server_total_rounds: float | None
    client1_avg_round_trip_s: float | None
    client2_avg_round_trip_s: float | None
    client1_anomaly_rate: float | None
    client2_anomaly_rate: float | None
    client1_avg_detected_mse: float | None
    client2_avg_detected_mse: float | None


def safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def parse_client_metrics(client_dir: Path) -> tuple[float | None, float | None, float | None]:
    anomaly_rows = read_csv_rows(client_dir / "anomaly_detection.csv")
    runtime_rows = read_json_rows(client_dir / "runtime_analysis_history.json")

    predictions = [
        1 if str(row.get("IS ANOMALY", "")).strip().lower() == "true" else 0
        for row in anomaly_rows
    ]
    anomaly_rate = (sum(predictions) / len(predictions)) if predictions else None

    detected_mse = [safe_float(row.get("DETECTED MSE")) for row in anomaly_rows]
    detected_mse = [v for v in detected_mse if v is not None]

    round_trip = [safe_float(row.get("model_round_trip")) for row in runtime_rows]
    round_trip = [v for v in round_trip if v is not None]

    return mean(round_trip), anomaly_rate, mean(detected_mse)


def parse_server_metrics(server_dir: Path) -> tuple[float | None, float | None, float | None, float | None]:
    server_rows = read_csv_rows(server_dir / "server_metrics.csv")
    convergence_time = None
    total_rounds = None
    if server_rows:
        times = [safe_float(row.get("training_time")) for row in server_rows]
        times = [v for v in times if v is not None]
        if times:
            convergence_time = times[-1]

        rounds = [safe_float(row.get("total_rounds")) for row in server_rows]
        rounds = [v for v in rounds if v is not None]
        if rounds:
            total_rounds = rounds[-1]

    aggregation_file = next(iter(sorted(server_dir.glob("aggregation_*.csv"))), None)
    aggregation_rows = read_csv_rows(aggregation_file) if aggregation_file else []
    agg_durations: list[float] = []
    for row in aggregation_rows:
        start = safe_float(row.get("start_aggregation"))
        end = safe_float(row.get("end_aggregation"))
        if start is None or end is None:
            continue
        agg_durations.append(end - start)

    first_agg = agg_durations[0] if agg_durations else None
    wo_first = agg_durations[1:] if len(agg_durations) > 1 else []
    avg_wo_first = mean(wo_first)

    return convergence_time, avg_wo_first, first_agg, total_rounds


def parse_run(testbed: str, scenario: str, run_dir: Path) -> RunMetrics:
    run_name = run_dir.name
    try:
        run_index = int(run_name.split("_")[-1])
    except Exception:
        run_index = 0

    scenario_root = run_dir / "scenario"
    server_dir = scenario_root / "flserver"
    client1_dir = scenario_root / "flclient-1"
    client2_dir = scenario_root / "flclient-2"

    server_convergence_time_s, server_avg_aggregation_wo_first_s, server_first_aggregation_s, server_total_rounds = (
        parse_server_metrics(server_dir)
    )
    client1_avg_round_trip_s, client1_anomaly_rate, client1_avg_detected_mse = parse_client_metrics(client1_dir)
    client2_avg_round_trip_s, client2_anomaly_rate, client2_avg_detected_mse = parse_client_metrics(client2_dir)

    return RunMetrics(
        testbed=testbed,
        scenario=scenario,
        algorithm=ALGO_LABELS.get(scenario, scenario),
        run_index=run_index,
        server_convergence_time_s=server_convergence_time_s,
        server_avg_aggregation_wo_first_s=server_avg_aggregation_wo_first_s,
        server_first_aggregation_s=server_first_aggregation_s,
        server_total_rounds=server_total_rounds,
        client1_avg_round_trip_s=client1_avg_round_trip_s,
        client2_avg_round_trip_s=client2_avg_round_trip_s,
        client1_anomaly_rate=client1_anomaly_rate,
        client2_anomaly_rate=client2_anomaly_rate,
        client1_avg_detected_mse=client1_avg_detected_mse,
        client2_avg_detected_mse=client2_avg_detected_mse,
    )


def discover_runs(input_root: Path) -> list[RunMetrics]:
    runs: list[RunMetrics] = []

    for testbed_dir in sorted([p for p in input_root.iterdir() if p.is_dir()]):
        testbed = testbed_dir.name
        for scenario_dir in sorted([p for p in testbed_dir.iterdir() if p.is_dir()]):
            scenario = scenario_dir.name.lower()
            for run_dir in sorted([p for p in scenario_dir.iterdir() if p.is_dir()]):
                scenario_folder = run_dir / "scenario"
                if not scenario_folder.exists():
                    continue
                runs.append(parse_run(testbed, scenario, run_dir))

    return runs


def metric_value(run: RunMetrics, metric_name: str) -> float | None:
    return getattr(run, metric_name)


def build_summary_rows(runs: list[RunMetrics], metrics: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    keys = sorted({(r.testbed, r.algorithm, r.scenario) for r in runs})

    for testbed, algorithm, scenario in keys:
        current = [r for r in runs if r.testbed == testbed and r.algorithm == algorithm and r.scenario == scenario]
        for metric_name in metrics:
            values = [metric_value(r, metric_name) for r in current]
            values = [v for v in values if v is not None]
            if not values:
                continue

            n = len(values)
            avg = statistics.mean(values)
            var = statistics.variance(values) if n > 1 else 0.0
            std = statistics.stdev(values) if n > 1 else 0.0
            rows.append(
                {
                    "testbed": testbed,
                    "algorithm": algorithm,
                    "scenario": scenario,
                    "metric": metric_name,
                    "n": str(n),
                    "mean": f"{avg:.8f}",
                    "variance": f"{var:.8f}",
                    "std_dev": f"{std:.8f}",
                    "min": f"{min(values):.8f}",
                    "max": f"{max(values):.8f}",
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_raw_metrics(path: Path, runs: list[RunMetrics]) -> None:
    rows: list[dict[str, str]] = []
    for r in runs:
        rows.append(
            {
                "testbed": r.testbed,
                "scenario": r.scenario,
                "algorithm": r.algorithm,
                "run_index": str(r.run_index),
                "server_convergence_time_s": f"{r.server_convergence_time_s:.8f}" if r.server_convergence_time_s is not None else "",
                "server_avg_aggregation_wo_first_s": f"{r.server_avg_aggregation_wo_first_s:.8f}" if r.server_avg_aggregation_wo_first_s is not None else "",
                "server_first_aggregation_s": f"{r.server_first_aggregation_s:.8f}" if r.server_first_aggregation_s is not None else "",
                "server_total_rounds": f"{r.server_total_rounds:.8f}" if r.server_total_rounds is not None else "",
                "client1_avg_round_trip_s": f"{r.client1_avg_round_trip_s:.8f}" if r.client1_avg_round_trip_s is not None else "",
                "client2_avg_round_trip_s": f"{r.client2_avg_round_trip_s:.8f}" if r.client2_avg_round_trip_s is not None else "",
                "client1_anomaly_rate": f"{r.client1_anomaly_rate:.8f}" if r.client1_anomaly_rate is not None else "",
                "client2_anomaly_rate": f"{r.client2_anomaly_rate:.8f}" if r.client2_anomaly_rate is not None else "",
                "client1_avg_detected_mse": f"{r.client1_avg_detected_mse:.8f}" if r.client1_avg_detected_mse is not None else "",
                "client2_avg_detected_mse": f"{r.client2_avg_detected_mse:.8f}" if r.client2_avg_detected_mse is not None else "",
            }
        )
    write_csv(path, rows)


def save_testbed_graphs(runs: list[RunMetrics], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("server_convergence_time_s", "Server convergence (s)"),
        ("server_avg_aggregation_wo_first_s", "Server aggregation avg w/o R1 (s)"),
        ("client1_avg_round_trip_s", "Client 1 avg round-trip (s)"),
        ("client2_avg_round_trip_s", "Client 2 avg round-trip (s)"),
    ]

    testbeds = sorted({r.testbed for r in runs})
    for testbed in testbeds:
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle(f"Consistency by run - {testbed}", fontsize=16, fontweight="bold")
        axes_flat = axes.flatten()

        for i, (metric_name, title) in enumerate(metrics):
            ax = axes_flat[i]
            for scenario, algo_name, color in [("sync", "FedAvg", "#1f77b4"), ("safa", "SAFE", "#ff7f0e")]:
                subset = [
                    r for r in runs if r.testbed == testbed and r.scenario == scenario and metric_value(r, metric_name) is not None
                ]
                subset = sorted(subset, key=lambda x: x.run_index)
                if not subset:
                    continue
                x = [r.run_index for r in subset]
                y = [metric_value(r, metric_name) for r in subset]
                ax.plot(x, y, marker="o", linewidth=1.5, label=algo_name, color=color)
            ax.set_title(title)
            ax.set_xlabel("Run")
            ax.grid(True, alpha=0.3)
            ax.legend()

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out_dir / f"{testbed}_consistency.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def write_text_summary(path: Path, summary_rows: list[dict[str, str]], expected_runs: int) -> None:
    lines: list[str] = []
    lines.append("Consistency summary")
    lines.append("=" * 80)
    lines.append(f"Expected runs per algorithm: {expected_runs}")
    lines.append("")
    lines.append("Columns: mean, variance, std_dev, min, max")
    lines.append("")

    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in summary_rows:
        key = (row["testbed"], row["algorithm"])
        grouped.setdefault(key, []).append(row)

    for key in sorted(grouped.keys()):
        testbed, algorithm = key
        lines.append(f"Testbed={testbed} | Algorithm={algorithm}")
        lines.append("-" * 80)
        for row in sorted(grouped[key], key=lambda r: r["metric"]):
            lines.append(
                f"{row['metric']}: n={row['n']}, mean={row['mean']}, variance={row['variance']}, "
                f"std_dev={row['std_dev']}, min={row['min']}, max={row['max']}"
            )
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute consistency stats over repeated SAFE/FedAvg testbed runs.")
    parser.add_argument("--input", required=True, type=Path, help="Root runs folder produced by run_consistency_benchmark.sh")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for CSV/TXT/graphs")
    parser.add_argument("--runs", required=False, type=int, default=10, help="Expected run count per algorithm")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root: Path = args.input
    output_root: Path = args.output
    if not input_root.exists():
        raise FileNotFoundError(f"Input folder not found: {input_root}")

    runs = discover_runs(input_root)
    if not runs:
        raise RuntimeError(f"No run found under: {input_root}")

    raw_csv = output_root / "raw_metrics.csv"
    summary_csv = output_root / "summary_stats.csv"
    summary_txt = output_root / "summary_stats.txt"
    graphs_dir = output_root / "graphs"

    write_raw_metrics(raw_csv, runs)

    metrics = [
        "server_convergence_time_s",
        "server_avg_aggregation_wo_first_s",
        "server_first_aggregation_s",
        "server_total_rounds",
        "client1_avg_round_trip_s",
        "client2_avg_round_trip_s",
        "client1_anomaly_rate",
        "client2_anomaly_rate",
        "client1_avg_detected_mse",
        "client2_avg_detected_mse",
    ]
    summary_rows = build_summary_rows(runs, metrics)
    write_csv(summary_csv, summary_rows)
    write_text_summary(summary_txt, summary_rows, args.runs)
    save_testbed_graphs(runs, graphs_dir)

    print(f"Raw metrics CSV: {raw_csv}")
    print(f"Summary stats CSV: {summary_csv}")
    print(f"Summary stats TXT: {summary_txt}")
    print(f"Graphs folder: {graphs_dir}")


if __name__ == "__main__":
    main()
