"""Latency measurement utilities."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LatencyTracker:
    """Track retrieval and end-to-end latency across experiment runs."""

    retrieval_latencies: list[float] = field(default_factory=list)
    total_latencies: list[float] = field(default_factory=list)

    def record(self, retrieval_latency: float, total_latency: float) -> None:
        """Record latency measurements for a single query."""
        self.retrieval_latencies.append(retrieval_latency)
        self.total_latencies.append(total_latency)

    @property
    def avg_retrieval_latency(self) -> float:
        """Average retrieval latency in seconds."""
        if not self.retrieval_latencies:
            return 0.0
        return sum(self.retrieval_latencies) / len(self.retrieval_latencies)

    @property
    def avg_total_latency(self) -> float:
        """Average end-to-end latency in seconds."""
        if not self.total_latencies:
            return 0.0
        return sum(self.total_latencies) / len(self.total_latencies)

    def summary(self) -> dict[str, float]:
        """Return aggregated latency metrics."""
        return {
            "retrieval_latency": self.avg_retrieval_latency,
            "total_latency": self.avg_total_latency,
        }
