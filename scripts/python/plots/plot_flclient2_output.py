from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[3]
OUTPUT_DIR = BASE_DIR / "Output" / "flclient-2"
ANOMALY_FILE = OUTPUT_DIR / "anomaly_detection.csv"
RUNTIME_FILE = OUTPUT_DIR / "runtime_analysis_history.json"


def should_show() -> bool:
    return "--no-show" not in sys.argv and os.getenv("FL_BATCH_MODE", "0") != "1"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_json_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def render_placeholder(ax, message: str) -> None:
    ax.text(0.5, 0.5, message, ha="center", va="center")
    ax.set_axis_off()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    anomaly_rows = read_csv_rows(ANOMALY_FILE)
    runtime_rows = read_json_rows(RUNTIME_FILE)

    sample_index = list(range(1, len(anomaly_rows) + 1))
    detected_mse = [float(row["DETECTED MSE"]) for row in anomaly_rows if row.get("DETECTED MSE") not in (None, "")]
    mse_threshold = [float(row["MSE THRESHOLD"]) for row in anomaly_rows if row.get("MSE THRESHOLD") not in (None, "")]
    anomaly_flags = [1 if str(row.get("IS ANOMALY", "")).lower() == "true" else 0 for row in anomaly_rows]

    rounds = [int(row["round_no"]) for row in runtime_rows if row.get("round_no") not in (None, "")]
    avg_mse = [float(row["average_MSE"]) for row in runtime_rows if row.get("average_MSE") not in (None, "")]
    round_threshold = [float(row["round_threshold"]) for row in runtime_rows if row.get("round_threshold") not in (None, "")]
    round_trip = [float(row["model_round_trip"]) for row in runtime_rows if row.get("model_round_trip") not in (None, "")]

    fig, axes = plt.subplots(4, 1, figsize=(13, 15))
    fig.suptitle("Analyse des sorties FL Client 2", fontsize=16)

    if sample_index and detected_mse and mse_threshold:
        axes[0].plot(sample_index, detected_mse, label="Detected MSE", color="#1f77b4", linewidth=1.5)
        axes[0].plot(sample_index, mse_threshold, label="MSE threshold", color="#d62728", linestyle="--", linewidth=1.5)
        axes[0].set_title("Flux d'inference : erreur detectee vs seuil")
        axes[0].set_xlabel("Index des echantillons")
        axes[0].set_ylabel("MSE")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
    else:
        render_placeholder(axes[0], "Aucune donnee d'inference disponible")

    if rounds and avg_mse and round_threshold:
        axes[1].plot(rounds, avg_mse, marker="o", label="Average MSE", color="#2ca02c")
        axes[1].plot(rounds, round_threshold, marker="s", label="Round threshold", color="#ff7f0e")
        axes[1].set_title("Apprentissage par round")
        axes[1].set_xlabel("Round")
        axes[1].set_ylabel("Valeur")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    else:
        render_placeholder(axes[1], "Aucune donnee d'apprentissage disponible")

    if rounds and round_trip:
        axes[2].plot(rounds, round_trip, marker="^", color="#8c564b", label="Model round trip (s)")
        axes[2].set_title("Cout de communication par round")
        axes[2].set_xlabel("Round")
        axes[2].set_ylabel("Temps aller-retour (s)")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    else:
        render_placeholder(axes[2], "Aucune donnee de communication disponible")

    if sample_index and anomaly_flags:
        axes[3].step(sample_index, anomaly_flags, where="post", color="#9467bd", linewidth=1.5)
        axes[3].set_title("Detection d'anomalies dans le flux")
        axes[3].set_xlabel("Index des echantillons")
        axes[3].set_ylabel("Anomalie (0/1)")
        axes[3].set_ylim(-0.05, 1.05)
        axes[3].grid(True, alpha=0.3)
        anomaly_ratio = (sum(anomaly_flags) / len(anomaly_flags)) * 100 if anomaly_flags else 0.0
        axes[3].text(
            0.01,
            0.92,
            f"Taux d'anomalies detectees : {anomaly_ratio:.1f}%",
            transform=axes[3].transAxes,
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#cccccc"},
        )
    else:
        render_placeholder(axes[3], "Aucune donnee d'anomalie disponible")

    fig.tight_layout(rect=(0, 0, 1, 0.97))

    output_png = OUTPUT_DIR / "flclient2_analysis.png"
    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    if should_show():
        plt.show()
    else:
        plt.close(fig)
    print(f"Graph saved to: {output_png}")


if __name__ == "__main__":
    main()
