from __future__ import annotations

import csv
import json
import math
import os
import statistics
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


BASE_DIR = Path(__file__).resolve().parents[3]
OUTPUT_DIR = BASE_DIR / "Output"
COMPARISON_DIR = OUTPUT_DIR / "comparison"
ENV_FILE = BASE_DIR / ".env"
REPORT_FILE = COMPARISON_DIR / "metrics_summary_report.txt"
CSV_REPORT_FILE = COMPARISON_DIR / "metrics_summary_report.csv"
SUMMARY_IMAGE_FILE = COMPARISON_DIR / "metrics_summary_card.png"
COMPARISON_GRAPH_FILE = COMPARISON_DIR / "scenario_comparison.png"
SCENARIO_RESULTS_ROOT = OUTPUT_DIR / "scenarios"


def should_show() -> bool:
    return "--no-show" not in sys.argv and os.getenv("FL_BATCH_MODE", "0") != "1"

# Optional manual ground-truth configuration.
# Fill this only if you know the real labels of the inference samples.
# Example:
# GROUND_TRUTH_CONFIG = {
#     "safa": {
#         "flclient-1": {"labels": [0, 0, 0, 1, 1]},
#         "flclient-2": {"normal_until_index": 60},
#     },
#     "sync": {
#         "flclient-1": {"ground_truth_csv": BASE_DIR / "Output" / "sync_truth_client1.csv"},
#     },
# }
GROUND_TRUTH_CONFIG: dict[str, dict[str, dict[str, Any]]] = {}


@dataclass
class ClientMetrics:
    scenario: str
    client_name: str
    sample_count: int
    anomaly_rate: float | None
    average_detected_mse: float | None
    average_threshold: float | None
    average_round_trip: float | None
    convergence_round: int | None
    convergence_value: float | None
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1_score: float | None
    notes: str


@dataclass
class ServerMetrics:
    scenario: str
    total_rounds: int | None
    convergence_time_seconds: float | None
    average_aggregation_time: float | None
    average_aggregation_time_without_first: float | None
    first_round_aggregation_time: float | None
    average_participants: float | None


def read_env_mode() -> str:
    if not ENV_FILE.exists():
        return "current"

    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("FED_CONFIG_M="):
            raw_value = line.split("=", 1)[1].strip()
            value = raw_value.split("#", 1)[0].strip().strip('"').strip("'")
            return value.lower() if value else "current"
    return "current"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_json_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def discover_scenarios() -> dict[str, Path]:
    scenarios: dict[str, Path] = {}

    scenarios_root = OUTPUT_DIR / "scenarios"
    if scenarios_root.exists():
        for child in scenarios_root.iterdir():
            if child.is_dir():
                scenarios[child.name.lower()] = child

    for candidate in BASE_DIR.glob("Output_*"):
        if candidate.is_dir():
            scenario_name = candidate.name.replace("Output_", "").lower()
            scenarios[scenario_name] = candidate

    current_mode = read_env_mode()
    if "flserver" in {child.name for child in OUTPUT_DIR.iterdir()} if OUTPUT_DIR.exists() else set():
        scenarios.setdefault(current_mode, OUTPUT_DIR)

    return scenarios


def get_ground_truth_labels(scenario: str, client_name: str, sample_count: int) -> tuple[list[int] | None, str]:
    scenario_cfg = GROUND_TRUTH_CONFIG.get(scenario, {})
    client_cfg = scenario_cfg.get(client_name, {})

    if not client_cfg:
        return infer_ground_truth_from_scenario(sample_count)

    if "labels" in client_cfg:
        labels = [int(x) for x in client_cfg["labels"]]
        if len(labels) != sample_count:
            labels = labels[:sample_count]
        return labels, "Ground truth loaded from inline labels."

    if "normal_until_index" in client_cfg:
        cutoff = int(client_cfg["normal_until_index"])
        labels = [0 if idx < cutoff else 1 for idx in range(sample_count)]
        return labels, f"Ground truth approximated from normal_until_index={cutoff}."

    if "ground_truth_csv" in client_cfg:
        gt_path = Path(client_cfg["ground_truth_csv"])
        rows = read_csv_rows(gt_path)
        labels: list[int] = []
        for row in rows:
            for key in ("label", "is_anomaly", "ground_truth", "y_true"):
                if key in row and row[key] not in ("", None):
                    labels.append(int(float(row[key])))
                    break
        if labels:
            return labels[:sample_count], f"Ground truth loaded from {gt_path.name}."

    inferred_labels, inferred_note = infer_ground_truth_from_scenario(sample_count)
    return inferred_labels, (
        "Configured ground truth could not be parsed. " + inferred_note
    )


def infer_ground_truth_from_scenario(sample_count: int) -> tuple[list[int] | None, str]:
    if sample_count <= 0:
        return None, "Classification metrics unavailable: empty inference stream."

    # Heuristic based on the datasource scenario:
    # - a long normal stream is sent first for training,
    # - then anomaly injections are produced in later phases.
    # In practice, inference outputs usually start near the end of training,
    # so we approximate the stream as:
    #   first 40% -> mostly normal residual traffic
    #   last 60%  -> anomaly-injection phase
    normal_cutoff = max(1, int(sample_count * 0.40))
    labels = [0 if idx < normal_cutoff else 1 for idx in range(sample_count)]
    note = (
        "Ground truth inferred from the datasource scenario: early inference window assumed normal, "
        "late window assumed anomaly phase. Accuracy/Precision/Recall/F1 are therefore estimated values."
    )
    return labels, note


def compute_classification_metrics(predictions: list[int], labels: list[int]) -> tuple[float, float, float, float]:
    aligned_size = min(len(predictions), len(labels))
    predictions = predictions[:aligned_size]
    labels = labels[:aligned_size]

    tp = sum(1 for pred, label in zip(predictions, labels) if pred == 1 and label == 1)
    tn = sum(1 for pred, label in zip(predictions, labels) if pred == 0 and label == 0)
    fp = sum(1 for pred, label in zip(predictions, labels) if pred == 1 and label == 0)
    fn = sum(1 for pred, label in zip(predictions, labels) if pred == 0 and label == 1)

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    return accuracy, precision, recall, f1_score


def estimate_convergence_round(runtime_rows: list[dict[str, Any]]) -> tuple[int | None, float | None]:
    if not runtime_rows:
        return None, None

    avg_mse_values = [safe_float(row.get("average_MSE")) for row in runtime_rows]
    avg_mse_values = [value for value in avg_mse_values if value is not None]
    if not avg_mse_values:
        return None, None

    final_value = avg_mse_values[-1]
    threshold = final_value * 1.10 if final_value != 0 else 0.005

    for index, value in enumerate(avg_mse_values, start=1):
        if value <= threshold:
            return index, value
    return len(avg_mse_values), avg_mse_values[-1]


def compute_client_metrics(scenario: str, scenario_dir: Path, client_name: str) -> ClientMetrics:
    client_dir = scenario_dir / client_name
    anomaly_rows = read_csv_rows(client_dir / "anomaly_detection.csv")
    runtime_rows = read_json_rows(client_dir / "runtime_analysis_history.json")

    detected_mse = [safe_float(row.get("DETECTED MSE")) for row in anomaly_rows]
    detected_mse = [value for value in detected_mse if value is not None]

    thresholds = [safe_float(row.get("MSE THRESHOLD")) for row in anomaly_rows]
    thresholds = [value for value in thresholds if value is not None]

    predictions = [
        1 if str(row.get("IS ANOMALY", "")).strip().lower() == "true" else 0
        for row in anomaly_rows
    ]

    round_trip = [safe_float(row.get("model_round_trip")) for row in runtime_rows]
    round_trip = [value for value in round_trip if value is not None]

    convergence_round, convergence_value = estimate_convergence_round(runtime_rows)

    labels, note = get_ground_truth_labels(scenario, client_name, len(predictions))
    accuracy = precision = recall = f1_score = None
    if labels is not None:
        accuracy, precision, recall, f1_score = compute_classification_metrics(predictions, labels)

    anomaly_rate = (sum(predictions) / len(predictions)) if predictions else None

    return ClientMetrics(
        scenario=scenario,
        client_name=client_name,
        sample_count=len(predictions),
        anomaly_rate=anomaly_rate,
        average_detected_mse=safe_mean(detected_mse),
        average_threshold=safe_mean(thresholds),
        average_round_trip=safe_mean(round_trip),
        convergence_round=convergence_round,
        convergence_value=convergence_value,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        notes=note,
    )


def compute_server_metrics(scenario: str, scenario_dir: Path) -> ServerMetrics:
    server_dir = scenario_dir / "flserver"
    server_rows = read_csv_rows(server_dir / "server_metrics.csv")

    convergence_time = None
    total_rounds = None
    participants: list[float] = []
    if server_rows:
        training_times = [safe_float(row.get("training_time")) for row in server_rows]
        training_times = [value for value in training_times if value is not None]
        convergence_time = training_times[-1] if training_times else None

        rounds = [safe_float(row.get("total_rounds")) for row in server_rows]
        rounds = [int(value) for value in rounds if value is not None]
        total_rounds = rounds[-1] if rounds else None

        participants = [safe_float(row.get("num_clients")) for row in server_rows]
        participants = [value for value in participants if value is not None]

    aggregation_file = next(iter(sorted(server_dir.glob("aggregation_*.csv"))), None)
    aggregation_rows = read_csv_rows(aggregation_file) if aggregation_file else []
    aggregation_durations: list[float] = []
    for row in aggregation_rows:
        start = safe_float(row.get("start_aggregation"))
        end = safe_float(row.get("end_aggregation"))
        if start is None or end is None:
            continue
        aggregation_durations.append(end - start)

    average_aggregation_time = safe_mean(aggregation_durations)
    first_round_aggregation_time = aggregation_durations[0] if aggregation_durations else None
    aggregation_wo_first = aggregation_durations[1:] if len(aggregation_durations) > 1 else []

    return ServerMetrics(
        scenario=scenario,
        total_rounds=total_rounds,
        convergence_time_seconds=convergence_time,
        average_aggregation_time=average_aggregation_time,
        average_aggregation_time_without_first=safe_mean(aggregation_wo_first),
        first_round_aggregation_time=first_round_aggregation_time,
        average_participants=safe_mean(participants),
    )


def format_metric(value: float | int | None, percentage: bool = False) -> str:
    if value is None:
        return "N/A"
    if percentage:
        return f"{value * 100:.2f}%"
    if isinstance(value, int):
        return str(value)
    if math.isfinite(value):
        return f"{value:.4f}"
    return "N/A"


def write_csv_report(rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    CSV_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CSV_REPORT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_presentation_blocks(
    scenario_server_metrics: dict[str, ServerMetrics],
    scenario_client_metrics: dict[str, list[ClientMetrics]],
) -> list[tuple[str, list[str]]]:
    blocks: list[tuple[str, list[str]]] = []

    for scenario_name in sorted(scenario_server_metrics):
        server_metrics = scenario_server_metrics[scenario_name]
        client_metrics = scenario_client_metrics[scenario_name]

        lines = [
            f"Scenario : {scenario_name.upper()}",
            f"Rounds : {format_metric(server_metrics.total_rounds)}",
            f"Temps convergence serveur : {format_metric(server_metrics.convergence_time_seconds)} s",
            f"Agregation moyenne : {format_metric(server_metrics.average_aggregation_time_without_first)} s",
            f"Participants moyens : {format_metric(server_metrics.average_participants)}",
        ]

        for metric in client_metrics:
            lines.extend(
                [
                    "",
                    f"{metric.client_name}",
                    f"Accuracy : {format_metric(metric.accuracy, percentage=True)}",
                    f"F1-score : {format_metric(metric.f1_score, percentage=True)}",
                    f"Round convergence : {format_metric(metric.convergence_round)}",
                    f"Round-trip moyen : {format_metric(metric.average_round_trip)} s",
                ]
            )

        blocks.append((scenario_name.upper(), lines))

    if "sync" in scenario_server_metrics and "safa" in scenario_server_metrics:
        sync_server = scenario_server_metrics["sync"]
        safa_server = scenario_server_metrics["safa"]

        sync_clients = {metric.client_name: metric for metric in scenario_client_metrics["sync"]}
        safa_clients = {metric.client_name: metric for metric in scenario_client_metrics["safa"]}

        def winner_text(label: str, sync_val: float | int | None, safa_val: float | int | None, lower_is_better: bool = False) -> str:
            if sync_val is None or safa_val is None:
                return f"{label} : N/A"
            if sync_val == safa_val:
                return f"{label} : egalite"
            if lower_is_better:
                winner = "SAFA" if safa_val < sync_val else "SYNC"
            else:
                winner = "SAFA" if safa_val > sync_val else "SYNC"
            return f"{label} : {winner}"

        comparison_lines = [
            "Comparaison SYNC vs SAFA",
            winner_text(
                "Temps convergence serveur",
                sync_server.convergence_time_seconds,
                safa_server.convergence_time_seconds,
                lower_is_better=True,
            ),
            winner_text(
                "Agregation moyenne serveur",
                sync_server.average_aggregation_time_without_first,
                safa_server.average_aggregation_time_without_first,
                lower_is_better=True,
            ),
            winner_text(
                "F1 flclient-1",
                sync_clients["flclient-1"].f1_score if "flclient-1" in sync_clients else None,
                safa_clients["flclient-1"].f1_score if "flclient-1" in safa_clients else None,
            ),
            winner_text(
                "F1 flclient-2",
                sync_clients["flclient-2"].f1_score if "flclient-2" in sync_clients else None,
                safa_clients["flclient-2"].f1_score if "flclient-2" in safa_clients else None,
            ),
            winner_text(
                "Round-trip flclient-1",
                sync_clients["flclient-1"].average_round_trip if "flclient-1" in sync_clients else None,
                safa_clients["flclient-1"].average_round_trip if "flclient-1" in safa_clients else None,
                lower_is_better=True,
            ),
            winner_text(
                "Round-trip flclient-2",
                sync_clients["flclient-2"].average_round_trip if "flclient-2" in sync_clients else None,
                safa_clients["flclient-2"].average_round_trip if "flclient-2" in safa_clients else None,
                lower_is_better=True,
            ),
            "",
            "Details complets : voir le rapport texte",
            "et le graphe scenario_comparison.png",
        ]
        blocks.append(("COMPARAISON", comparison_lines))

    return blocks


def wrap_lines(lines: list[str], width: int = 42) -> list[str]:
    wrapped: list[str] = []
    for line in lines:
        if not line:
            wrapped.append("")
            continue
        wrapped.extend(textwrap.wrap(line, width=width) or [""])
    return wrapped


def save_summary_card(
    scenario_server_metrics: dict[str, ServerMetrics],
    scenario_client_metrics: dict[str, list[ClientMetrics]],
) -> None:
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    blocks = build_presentation_blocks(scenario_server_metrics, scenario_client_metrics)

    fig = plt.figure(figsize=(14, 10), facecolor="#f7f3ed")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    fig.text(
        0.05,
        0.94,
        "Resume des metriques FL",
        fontsize=24,
        fontweight="bold",
        color="#2b2b2b",
    )
    fig.text(
        0.05,
        0.90,
        "Carte de synthese exploitable a l'oral ou en photo",
        fontsize=12,
        color="#555555",
    )

    palette = [
        ("#ffb347", "#fff3df"),
        ("#7cc6fe", "#eef8ff"),
        ("#98d8aa", "#effaf1"),
    ]

    positions = [
        (0.05, 0.52, 0.42, 0.30),
        (0.53, 0.52, 0.42, 0.30),
        (0.05, 0.14, 0.90, 0.22),
    ]

    for index, (title, lines) in enumerate(blocks[:3]):
        x, y, card_width, height = positions[index]
        header_color, body_color = palette[index % len(palette)]
        wrapped_lines = wrap_lines(lines, width=38 if index < 2 else 110)

        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                card_width,
                height,
                boxstyle="round,pad=0.012,rounding_size=0.02",
                linewidth=0,
                facecolor=body_color,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (x, y + height - 0.12),
                card_width,
                0.12,
                boxstyle="round,pad=0.012,rounding_size=0.02",
                linewidth=0,
                facecolor=header_color,
            )
        )
        fig.text(
            x + 0.02,
            y + height - 0.075,
            title,
            fontsize=18,
            fontweight="bold",
            color="#222222",
        )
        fig.text(
            x + 0.02,
            y + height - 0.15,
            "\n".join(wrapped_lines),
            fontsize=10.5 if index < 2 else 10.5,
            color="#222222",
            va="top",
            family="DejaVu Sans",
            linespacing=1.25,
        )

    fig.text(
        0.05,
        0.04,
        "Note : Accuracy / Precision / Recall / F1-score utilisent des labels reels si disponibles, "
        "sinon un terrain infere du scenario d'injection.",
        fontsize=10,
        color="#666666",
    )

    fig.savefig(SUMMARY_IMAGE_FILE, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def add_bar_labels(ax: plt.Axes, bars: Any, fmt: str = "{:.2f}") -> None:
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=9,
        )


def save_comparison_graphs(
    scenario_server_metrics: dict[str, ServerMetrics],
    scenario_client_metrics: dict[str, list[ClientMetrics]],
) -> None:
    if "sync" not in scenario_server_metrics or "safa" not in scenario_server_metrics:
        return

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    sync_server = scenario_server_metrics["sync"]
    safa_server = scenario_server_metrics["safa"]

    sync_clients = {metric.client_name: metric for metric in scenario_client_metrics["sync"]}
    safa_clients = {metric.client_name: metric for metric in scenario_client_metrics["safa"]}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Comparaison des scenarios SYNC vs SAFA", fontsize=18, fontweight="bold")

    server_labels = ["Temps convergence", "Agregation moyenne\n(hors round 1)"]
    sync_server_values = [
        sync_server.convergence_time_seconds or 0.0,
        sync_server.average_aggregation_time_without_first or 0.0,
    ]
    safa_server_values = [
        safa_server.convergence_time_seconds or 0.0,
        safa_server.average_aggregation_time_without_first or 0.0,
    ]
    x = range(len(server_labels))
    width = 0.35

    bars1 = axes[0, 0].bar([i - width / 2 for i in x], sync_server_values, width=width, label="SYNC", color="#4c78a8")
    bars2 = axes[0, 0].bar([i + width / 2 for i in x], safa_server_values, width=width, label="SAFA", color="#f58518")
    axes[0, 0].set_title("Metriques serveur (plus bas = mieux)")
    axes[0, 0].set_xticks(list(x), server_labels)
    axes[0, 0].set_ylabel("Secondes")
    axes[0, 0].legend()
    axes[0, 0].grid(axis="y", alpha=0.25)
    add_bar_labels(axes[0, 0], bars1)
    add_bar_labels(axes[0, 0], bars2)

    client_names = ["flclient-1", "flclient-2", "flclient-3"]
    sync_f1 = [((sync_clients.get(name).f1_score if sync_clients.get(name) else None) or 0.0) * 100 for name in client_names]
    safa_f1 = [((safa_clients.get(name).f1_score if safa_clients.get(name) else None) or 0.0) * 100 for name in client_names]
    x = range(len(client_names))
    bars1 = axes[0, 1].bar([i - width / 2 for i in x], sync_f1, width=width, label="SYNC", color="#4c78a8")
    bars2 = axes[0, 1].bar([i + width / 2 for i in x], safa_f1, width=width, label="SAFA", color="#f58518")
    axes[0, 1].set_title("F1-score par client (plus haut = mieux)")
    axes[0, 1].set_xticks(list(x), client_names)
    axes[0, 1].set_ylabel("Pourcentage")
    axes[0, 1].set_ylim(0, max(sync_f1 + safa_f1) * 1.15 if (sync_f1 + safa_f1) else 100)
    axes[0, 1].legend()
    axes[0, 1].grid(axis="y", alpha=0.25)
    add_bar_labels(axes[0, 1], bars1)
    add_bar_labels(axes[0, 1], bars2)

    sync_rtt = [((sync_clients.get(name).average_round_trip if sync_clients.get(name) else None) or 0.0) for name in client_names]
    safa_rtt = [((safa_clients.get(name).average_round_trip if safa_clients.get(name) else None) or 0.0) for name in client_names]
    x = range(len(client_names))
    bars1 = axes[1, 0].bar([i - width / 2 for i in x], sync_rtt, width=width, label="SYNC", color="#4c78a8")
    bars2 = axes[1, 0].bar([i + width / 2 for i in x], safa_rtt, width=width, label="SAFA", color="#f58518")
    axes[1, 0].set_title("Temps de communication moyen (plus bas = mieux)")
    axes[1, 0].set_xticks(list(x), client_names)
    axes[1, 0].set_ylabel("Secondes")
    axes[1, 0].legend()
    axes[1, 0].grid(axis="y", alpha=0.25)
    add_bar_labels(axes[1, 0], bars1)
    add_bar_labels(axes[1, 0], bars2)

    sync_conv = [((sync_clients.get(name).convergence_round if sync_clients.get(name) else None) or 0) for name in client_names]
    safa_conv = [((safa_clients.get(name).convergence_round if safa_clients.get(name) else None) or 0) for name in client_names]
    x = range(len(client_names))
    bars1 = axes[1, 1].bar([i - width / 2 for i in x], sync_conv, width=width, label="SYNC", color="#4c78a8")
    bars2 = axes[1, 1].bar([i + width / 2 for i in x], safa_conv, width=width, label="SAFA", color="#f58518")
    axes[1, 1].set_title("Round de convergence estime (plus bas = mieux)")
    axes[1, 1].set_xticks(list(x), client_names)
    axes[1, 1].set_ylabel("Round")
    axes[1, 1].legend()
    axes[1, 1].grid(axis="y", alpha=0.25)
    add_bar_labels(axes[1, 1], bars1, "{:.0f}")
    add_bar_labels(axes[1, 1], bars2, "{:.0f}")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(COMPARISON_GRAPH_FILE, dpi=180, bbox_inches="tight")
    plt.close(fig)


def show_summary_card() -> None:
    if not SUMMARY_IMAGE_FILE.exists():
        return
    if not should_show():
        return

    image = plt.imread(SUMMARY_IMAGE_FILE)
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image)
    ax.set_axis_off()
    try:
        fig.canvas.manager.set_window_title("Resume des metriques FL")
    except Exception:
        pass
    plt.show()


def open_summary_image_file() -> None:
    if not SUMMARY_IMAGE_FILE.exists():
        return
    if not should_show():
        return
    try:
        os.startfile(str(SUMMARY_IMAGE_FILE))
    except Exception:
        pass


def main() -> None:
    scenarios = discover_scenarios()
    if not scenarios:
        print("No scenario results found in Output.")
        return

    lines: list[str] = []
    csv_rows: list[dict[str, str]] = []

    lines.append("FL metrics summary")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Important note:")
    lines.append(
        "- Accuracy / Precision / Recall / F1-score require ground-truth labels."
    )
    lines.append(
        "- If no labels are configured in GROUND_TRUTH_CONFIG, an inferred scenario-based ground truth is used."
    )
    lines.append(
        "- These classification metrics should therefore be presented as estimated values until real labels are provided."
    )
    lines.append("")

    scenario_server_metrics: dict[str, ServerMetrics] = {}
    scenario_client_metrics: dict[str, list[ClientMetrics]] = {}

    for scenario_name, scenario_dir in sorted(scenarios.items()):
        server_metrics = compute_server_metrics(scenario_name, scenario_dir)
        client_metrics = [
            compute_client_metrics(scenario_name, scenario_dir, "flclient-1"),
            compute_client_metrics(scenario_name, scenario_dir, "flclient-2"),
            compute_client_metrics(scenario_name, scenario_dir, "flclient-3"),
        ]

        scenario_server_metrics[scenario_name] = server_metrics
        scenario_client_metrics[scenario_name] = client_metrics

        lines.append(f"Scenario: {scenario_name}")
        lines.append("-" * 80)
        lines.append(
            f"Server: total_rounds={format_metric(server_metrics.total_rounds)}, "
            f"convergence_time={format_metric(server_metrics.convergence_time_seconds)} s, "
            f"avg_aggregation={format_metric(server_metrics.average_aggregation_time)} s, "
            f"avg_aggregation_wo_first={format_metric(server_metrics.average_aggregation_time_without_first)} s, "
            f"first_round_aggregation={format_metric(server_metrics.first_round_aggregation_time)} s, "
            f"avg_participants={format_metric(server_metrics.average_participants)}"
        )

        for metric in client_metrics:
            lines.append(
                f"{metric.client_name}: "
                f"samples={metric.sample_count}, "
                f"anomaly_rate={format_metric(metric.anomaly_rate, percentage=True)}, "
                f"avg_detected_mse={format_metric(metric.average_detected_mse)}, "
                f"avg_threshold={format_metric(metric.average_threshold)}, "
                f"avg_round_trip={format_metric(metric.average_round_trip)} s, "
                f"convergence_round={format_metric(metric.convergence_round)}, "
                f"accuracy={format_metric(metric.accuracy, percentage=True)}, "
                f"precision={format_metric(metric.precision, percentage=True)}, "
                f"recall={format_metric(metric.recall, percentage=True)}, "
                f"f1={format_metric(metric.f1_score, percentage=True)}"
            )
            lines.append(f"  note: {metric.notes}")

            csv_rows.append(
                {
                    "scenario": metric.scenario,
                    "client": metric.client_name,
                    "samples": str(metric.sample_count),
                    "anomaly_rate": format_metric(metric.anomaly_rate, percentage=True),
                    "avg_detected_mse": format_metric(metric.average_detected_mse),
                    "avg_threshold": format_metric(metric.average_threshold),
                    "avg_round_trip_s": format_metric(metric.average_round_trip),
                    "convergence_round": format_metric(metric.convergence_round),
                    "convergence_value": format_metric(metric.convergence_value),
                    "accuracy": format_metric(metric.accuracy, percentage=True),
                    "precision": format_metric(metric.precision, percentage=True),
                    "recall": format_metric(metric.recall, percentage=True),
                    "f1_score": format_metric(metric.f1_score, percentage=True),
                    "server_total_rounds": format_metric(server_metrics.total_rounds),
                    "server_convergence_time_s": format_metric(server_metrics.convergence_time_seconds),
                    "server_avg_aggregation_s": format_metric(server_metrics.average_aggregation_time),
                    "server_avg_aggregation_wo_first_s": format_metric(server_metrics.average_aggregation_time_without_first),
                    "server_first_round_aggregation_s": format_metric(server_metrics.first_round_aggregation_time),
                    "server_avg_participants": format_metric(server_metrics.average_participants),
                    "note": metric.notes,
                }
            )

        lines.append("")

    if "sync" in scenario_server_metrics and "safa" in scenario_server_metrics:
        lines.append("Scenario comparison: sync vs safa")
        lines.append("-" * 80)
        sync_server = scenario_server_metrics["sync"]
        safa_server = scenario_server_metrics["safa"]

        def compare_line(label: str, sync_val: float | int | None, safa_val: float | int | None, lower_is_better: bool = False) -> str:
            winner = "N/A"
            if sync_val is not None and safa_val is not None:
                if sync_val == safa_val:
                    winner = "equal"
                elif lower_is_better:
                    winner = "safa" if safa_val < sync_val else "sync"
                else:
                    winner = "safa" if safa_val > sync_val else "sync"
            return (
                f"{label}: sync={format_metric(sync_val)} | "
                f"safa={format_metric(safa_val)} | winner={winner}"
            )

        lines.append(compare_line("Server convergence time (s)", sync_server.convergence_time_seconds, safa_server.convergence_time_seconds, lower_is_better=True))
        lines.append(compare_line("Server avg aggregation without first round (s)", sync_server.average_aggregation_time_without_first, safa_server.average_aggregation_time_without_first, lower_is_better=True))

        for client_name in ("flclient-1", "flclient-2", "flclient-3"):
            sync_client = next((metric for metric in scenario_client_metrics["sync"] if metric.client_name == client_name), None)
            safa_client = next((metric for metric in scenario_client_metrics["safa"] if metric.client_name == client_name), None)
            if sync_client is None or safa_client is None:
                continue
            lines.append(compare_line(f"{client_name} accuracy", sync_client.accuracy, safa_client.accuracy))
            lines.append(compare_line(f"{client_name} precision", sync_client.precision, safa_client.precision))
            lines.append(compare_line(f"{client_name} recall", sync_client.recall, safa_client.recall))
            lines.append(compare_line(f"{client_name} f1-score", sync_client.f1_score, safa_client.f1_score))
            lines.append(compare_line(f"{client_name} avg round trip (s)", sync_client.average_round_trip, safa_client.average_round_trip, lower_is_better=True))
            lines.append(compare_line(f"{client_name} convergence round", sync_client.convergence_round, safa_client.convergence_round, lower_is_better=True))
        lines.append("")
    else:
        lines.append("Scenario comparison: sync vs safa")
        lines.append("-" * 80)
        lines.append(
            "Comparison not available yet. To enable it, keep separate result folders for both scenarios,"
        )
        lines.append(
            "for example: Output/scenarios/sync/... and Output/scenarios/safa/..."
        )
        lines.append("")

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    write_csv_report(csv_rows)
    save_summary_card(scenario_server_metrics, scenario_client_metrics)
    save_comparison_graphs(scenario_server_metrics, scenario_client_metrics)

    print(f"Summary card saved to: {SUMMARY_IMAGE_FILE}")
    print(f"Comparison graph saved to: {COMPARISON_GRAPH_FILE}")
    print(f"Text report saved to: {REPORT_FILE}")
    print(f"CSV report saved to: {CSV_REPORT_FILE}")
    open_summary_image_file()
    show_summary_card()


if __name__ == "__main__":
    main()
