from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from math import pi
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import numpy as np


METRIC_LABELS = {
    "server_convergence_time_s": "Server convergence (s)",
    "server_avg_aggregation_wo_first_s": "Server aggregation avg w/o first (s)",
    "server_first_aggregation_s": "Server first aggregation (s)",
    "server_total_rounds": "Server total rounds",
    "client1_avg_round_trip_s": "Client 1 avg round trip (s)",
    "client2_avg_round_trip_s": "Client 2 avg round trip (s)",
    "client1_anomaly_rate": "Client 1 anomaly rate",
    "client2_anomaly_rate": "Client 2 anomaly rate",
    "client1_avg_detected_mse": "Client 1 avg detected MSE",
    "client2_avg_detected_mse": "Client 2 avg detected MSE",
}

LOWER_IS_BETTER = {
    "server_convergence_time_s",
    "server_avg_aggregation_wo_first_s",
    "server_first_aggregation_s",
    "client1_avg_round_trip_s",
    "client2_avg_round_trip_s",
    "client1_avg_detected_mse",
    "client2_avg_detected_mse",
}

COLORS = {
    "FedAvg": "#1f77b4",
    "SAFE": "#ff7f0e",
}


def read_summary_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def group_rows(rows: list[dict[str, str]]) -> tuple[str, dict[str, dict[str, dict[str, float]]]]:
    if not rows:
        raise ValueError("summary_stats.csv is empty")

    testbed = rows[0]["testbed"]
    grouped: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)

    for row in rows:
        algorithm = row["algorithm"]
        metric = row["metric"]
        grouped[algorithm][metric] = {
            "mean": float(row["mean"]),
            "std_dev": float(row["std_dev"]),
            "min": float(row["min"]),
            "max": float(row["max"]),
        }

    return testbed, grouped


def choose_metrics(grouped: dict[str, dict[str, dict[str, float]]]) -> list[str]:
    preferred = [
        "server_convergence_time_s",
        "server_avg_aggregation_wo_first_s",
        "server_first_aggregation_s",
        "client1_avg_round_trip_s",
        "client2_avg_round_trip_s",
        "client1_anomaly_rate",
        "client2_anomaly_rate",
        "client1_avg_detected_mse",
        "client2_avg_detected_mse",
    ]
    available = set()
    for metrics in grouped.values():
        available.update(metrics.keys())
    return [metric for metric in preferred if metric in available]


def plot_means(metrics: list[str], grouped: dict[str, dict[str, dict[str, float]]], out_path: Path, title_prefix: str) -> None:
    algorithms = list(grouped.keys())
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(16, 8))
    for idx, algorithm in enumerate(algorithms):
        means = [grouped[algorithm][metric]["mean"] for metric in metrics]
        stds = [grouped[algorithm][metric]["std_dev"] for metric in metrics]
        offset = (idx - (len(algorithms) - 1) / 2) * width
        ax.bar(
            x + offset,
            means,
            width=width,
            label=algorithm,
            color=COLORS.get(algorithm, None),
            yerr=stds,
            capsize=4,
            alpha=0.9,
        )

    ax.set_title(f"{title_prefix} - Means with standard deviation")
    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS.get(metric, metric) for metric in metrics], rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ranges(metrics: list[str], grouped: dict[str, dict[str, dict[str, float]]], out_path: Path, title_prefix: str) -> None:
    algorithms = list(grouped.keys())
    fig, axes = plt.subplots(len(metrics), 1, figsize=(13, max(14, len(metrics) * 1.55)), sharex=True)
    if len(metrics) == 1:
        axes = [axes]

    x = np.arange(len(algorithms))
    for ax, metric in zip(axes, metrics):
        mins = [grouped[algo][metric]["min"] for algo in algorithms]
        maxs = [grouped[algo][metric]["max"] for algo in algorithms]
        means = [grouped[algo][metric]["mean"] for algo in algorithms]
        lowers = [mean - low for mean, low in zip(means, mins)]
        uppers = [high - mean for mean, high in zip(means, maxs)]

        for idx, algo in enumerate(algorithms):
            ax.errorbar(
                x[idx],
                means[idx],
                yerr=np.array([[lowers[idx]], [uppers[idx]]]),
                fmt="o",
                color=COLORS.get(algo, "#333333"),
                capsize=5,
                markersize=7,
            )

        ax.set_title(
            "\n".join(textwrap.wrap(METRIC_LABELS.get(metric, metric), width=32)),
            fontsize=11,
            pad=8,
        )
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="y", labelsize=9)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(algorithms, fontsize=12)
    fig.suptitle(f"{title_prefix} - Mean and min/max interval", fontsize=14, fontweight="bold")
    fig.subplots_adjust(left=0.10, right=0.98, top=0.93, bottom=0.06, hspace=0.65)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def normalize_metric(metric: str, value: float, min_value: float, max_value: float) -> float:
    if max_value == min_value:
        return 1.0
    normalized = (value - min_value) / (max_value - min_value)
    if metric in LOWER_IS_BETTER:
        normalized = 1.0 - normalized
    return normalized


def plot_radar(metrics: list[str], grouped: dict[str, dict[str, dict[str, float]]], out_path: Path, title_prefix: str) -> None:
    algorithms = list(grouped.keys())
    angles = np.linspace(0, 2 * pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={"polar": True})

    for algorithm in algorithms:
        values = []
        for metric in metrics:
            metric_means = [grouped[algo][metric]["mean"] for algo in algorithms]
            score = normalize_metric(metric, grouped[algorithm][metric]["mean"], min(metric_means), max(metric_means))
            values.append(score)
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=algorithm, color=COLORS.get(algorithm, None))
        ax.fill(angles, values, alpha=0.15, color=COLORS.get(algorithm, None))

    ax.set_title(f"{title_prefix} - Normalized comparison", pad=20)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([METRIC_LABELS.get(metric, metric) for metric in metrics])
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", bbox_to_anchor=(1.15, 1.10))
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create matplotlib graphs from summary_stats.csv.")
    parser.add_argument("--summary-csv", required=True, type=Path, help="Path to summary_stats.csv")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory where PNG files will be written")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_summary_csv(args.summary_csv)
    testbed, grouped = group_rows(rows)
    metrics = choose_metrics(grouped)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_means(metrics, grouped, args.output_dir / "summary_means_std.png", testbed)
    plot_ranges(metrics, grouped, args.output_dir / "summary_min_mean_max.png", testbed)
    plot_radar(metrics, grouped, args.output_dir / "summary_radar_normalized.png", testbed)

    print(f"Graphs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
