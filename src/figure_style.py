"""Shared visual conventions for BRCA and CRC IMGF figures."""
from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path


_PALETTE_FILE = Path(__file__).resolve().parents[1] / "config/cohort_cluster_colors.json"
COHORT_CLUSTER_COLORS: dict[str, dict[int, str]] = {
    cohort: {int(label): color for label, color in colors.items()}
    for cohort, colors in json.loads(_PALETTE_FILE.read_text(encoding="utf-8")).items()
}


def normalize_cluster(value: object) -> int:
    """Return a numeric cluster label from integer-like input."""
    return int(float(str(value).strip().replace("Cluster", "").strip()))


def cluster_color(cohort: str, value: object) -> str:
    """Return the fixed color for one cohort-specific IMGF cluster."""
    cohort = cohort.upper()
    if cohort not in COHORT_CLUSTER_COLORS:
        raise ValueError(f"No project cluster palette is defined for {cohort}")
    cluster = normalize_cluster(value)
    colors = COHORT_CLUSTER_COLORS[cohort]
    if cluster not in colors:
        raise ValueError(
            f"No {cohort} color is defined for Cluster {cluster}; "
            f"defined clusters are {sorted(colors)}"
        )
    return colors[cluster]


def cluster_color_map(cohort: str, values: Iterable[object]) -> dict[object, str]:
    """Build a mapping while preserving the original label representation."""
    return {value: cluster_color(cohort, value) for value in values}
