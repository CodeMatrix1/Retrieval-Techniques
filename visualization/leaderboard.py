"""Generate leaderboard visualizations from benchmark results."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def plot_leaderboard(leaderboard_path: Path, output_path: Path) -> None:
    """
    Create a 2x2 comparison chart from leaderboard CSV results.

    Charts:
        1. Faithfulness Comparison
        2. Context Precision Comparison
        3. Context Recall Comparison
        4. Latency Comparison (Retrieval + End-to-End)
    """
    df = pd.read_csv(leaderboard_path)
    methods = df["Method"].tolist()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("RAG Retrieval Strategy Benchmark — Scifact-2018", fontsize=14, fontweight="bold")

    metric_configs = [
        ("Faithfulness", "Faithfulness Comparison", "#2ecc71"),
        ("Context Precision", "Context Precision Comparison", "#3498db"),
        ("Context Recall", "Context Recall Comparison", "#9b59b6"),
    ]

    for ax, (column, title, color) in zip(axes.flat[:3], metric_configs):
        values = df[column].tolist()
        bars = ax.bar(methods, values, color=color, edgecolor="white", linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=15)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax_latency = axes[1, 1]
    x = range(len(methods))
    width = 0.35
    retrieval = df["Retrieval Latency"].tolist()
    e2e = df["End-to-End Latency"].tolist()

    ax_latency.bar(
        [i - width / 2 for i in x],
        retrieval,
        width,
        label="Retrieval Latency",
        color="#e67e22",
        edgecolor="white",
    )
    ax_latency.bar(
        [i + width / 2 for i in x],
        e2e,
        width,
        label="End-to-End Latency",
        color="#e74c3c",
        edgecolor="white",
    )
    ax_latency.set_title("Latency Comparison", fontsize=11, fontweight="bold")
    ax_latency.set_ylabel("Seconds")
    ax_latency.set_xticks(list(x))
    ax_latency.set_xticklabels(methods, rotation=15)
    ax_latency.legend(loc="upper right", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved leaderboard visualization to %s", output_path)
