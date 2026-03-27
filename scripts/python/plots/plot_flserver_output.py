from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[3]
OUTPUT_DIR = BASE_DIR / "Output" / "flserver"
SERVER_METRICS_FILE = OUTPUT_DIR / "server_metrics.csv"
AGGREGATION_FILE = next(iter(sorted(OUTPUT_DIR.glob("aggregation_*.csv"))), None)
OUTPUT_PNG = OUTPUT_DIR / "flserver_analysis.png"


def should_show() -> bool:
    return "--no-show" not in sys.argv and os.getenv("FL_BATCH_MODE", "0") != "1"


def read_csv_rows(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def to_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def build_aggregation_series(rows: list[dict[str, str]]) -> tuple[list[int], list[float], list[int]]:
    rounds: list[int] = []
    durations: list[float] = []
    participants: list[int] = []

    for row in rows:
        current_round = to_float(row.get("current_round"))
        start_aggregation = to_float(row.get("start_aggregation"))
        end_aggregation = to_float(row.get("end_aggregation"))
        participant_count = to_float(row.get("participant_count"))

        if current_round is None or start_aggregation is None or end_aggregation is None:
            continue

        rounds.append(int(current_round))
        durations.append(end_aggregation - start_aggregation)
        if participant_count is not None:
            participants.append(int(participant_count))

    return rounds, durations, participants


def build_client_mapping(rows: list[dict[str, str]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    counter = 1

    for row in rows:
        for field in ("sampled_clients", "all_participants", "registered_clients", "stragglers"):
            values = row.get(field, "")
            if not values:
                continue

            if values.startswith("[") and values.endswith("]"):
                values = values.strip("[]").replace("'", "").replace('"', "")

            for client_id in [c.strip() for c in values.split(";") if c.strip()] or [c.strip() for c in values.split(",") if c.strip()]:
                if client_id not in mapping:
                    mapping[client_id] = f"C{counter}"
                    counter += 1

    return mapping


def build_straggler_series(
    rows: list[dict[str, str]],
    client_map: dict[str, str],
) -> tuple[list[int], list[str], dict[str, list[int]]]:
    if not rows or "stragglers" not in rows[0]:
        return [], [], {}

    rounds: list[int] = []
    client_order: list[str] = []

    for row in rows:
        current_round = to_float(row.get("current_round"))
        if current_round is None:
            continue
        rounds.append(int(current_round))

        stragglers = row.get("stragglers", "")
        for client_id in [c.strip() for c in stragglers.split(";") if c.strip()]:
            if client_id not in client_order:
                client_order.append(client_id)

    series = {client_id: [] for client_id in client_order}

    for row in rows:
        current_round = to_float(row.get("current_round"))
        if current_round is None:
            continue

        current_stragglers = {c.strip() for c in row.get("stragglers", "").split(";") if c.strip()}
        for client_id in client_order:
            series[client_id].append(1 if client_id in current_stragglers else 0)

    labels = [client_map.get(client_id, client_id) for client_id in client_order]
    mapped_series = {client_map.get(client_id, client_id): values for client_id, values in series.items()}
    return rounds, labels, mapped_series


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    server_rows = read_csv_rows(SERVER_METRICS_FILE)
    aggregation_rows = read_csv_rows(AGGREGATION_FILE)

    rounds = [int(value) for value in (to_float(row.get("round")) for row in server_rows) if value is not None]
    training_time = [value for value in (to_float(row.get("training_time")) for row in server_rows) if value is not None]
    num_clients = [int(value) for value in (to_float(row.get("num_clients")) for row in server_rows) if value is not None]

    client_map = build_client_mapping(aggregation_rows)
    aggregation_rounds, aggregation_duration, participant_count = build_aggregation_series(aggregation_rows)
    straggler_rounds, straggler_clients, straggler_series = build_straggler_series(aggregation_rows, client_map)

    fig, axes = plt.subplots(4, 1, figsize=(13, 14))
    fig.suptitle("Analyse des sorties FL Server", fontsize=16)

    if rounds and training_time:
        axes[0].plot(rounds, training_time, marker="o", linewidth=2, color="#1f77b4")
        axes[0].set_title("Temps d'entrainement cumule par round")
        axes[0].set_xlabel("Round")
        axes[0].set_ylabel("Temps d'entrainement (s)")
        axes[0].grid(True, alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, "Aucune metrique serveur disponible", ha="center", va="center")
        axes[0].set_axis_off()

    if aggregation_rounds and aggregation_duration:
        axes[1].bar(aggregation_rounds, aggregation_duration, color="#ff7f0e")
        axes[1].set_title("Duree d'agregation par round")
        axes[1].set_xlabel("Round")
        axes[1].set_ylabel("Duree d'agregation (s)")
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "Aucun CSV d'agregation trouve", ha="center", va="center")
        axes[1].set_axis_off()

    if aggregation_rounds and participant_count:
        axes[2].plot(
            aggregation_rounds[: len(participant_count)],
            participant_count,
            marker="s",
            linewidth=2,
            color="#2ca02c",
        )
        axes[2].set_title("Nombre de participants par round")
        axes[2].set_xlabel("Round")
        axes[2].set_ylabel("Participants")
        axes[2].grid(True, alpha=0.3)
    elif rounds and num_clients:
        axes[2].plot(rounds, num_clients, marker="s", linewidth=2, color="#2ca02c")
        axes[2].set_title("Nombre de participants par round")
        axes[2].set_xlabel("Round")
        axes[2].set_ylabel("Participants")
        axes[2].grid(True, alpha=0.3)
    else:
        axes[2].text(0.5, 0.5, "Aucune donnee de participants disponible", ha="center", va="center")
        axes[2].set_axis_off()

    if straggler_clients:
        data = np.array([straggler_series[client] for client in straggler_clients])
        im = axes[3].imshow(data, aspect="auto", cmap="Reds", interpolation="nearest")
        axes[3].set_yticks(range(len(straggler_clients)))
        axes[3].set_yticklabels(straggler_clients)
        axes[3].set_xticks(range(len(straggler_rounds)))
        axes[3].set_xticklabels(straggler_rounds)
        axes[3].set_xlabel("Round")
        axes[3].set_title("Stragglers par client (0=ok, 1=lent)")
        fig.colorbar(im, ax=axes[3], label="Straggler")
    else:
        axes[3].text(0.5, 0.5, "Aucune donnee de stragglers disponible", ha="center", va="center")
        axes[3].set_axis_off()

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")

    if should_show():
        plt.show()
    else:
        plt.close(fig)

    print(f"Graph saved to: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
