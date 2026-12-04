"""The GPUs that were measured.

The label is the directory name under results/raw/ and the `gpu` column of every table. The order
here is the order in tables and figures, and a GPU keeps its colour in every figure. Hourly prices are
in configs/pricing.yaml: a GPU without a price there (a card of a shared cluster, which is not rented by
the hour) gets throughput and latency figures but no cost.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# Colours: the first six slots of a categorical palette checked for colour-blind separation in this
# order. Figures also label the lines or use a second marker shape, so colour never stands alone.
GPUS: dict[str, dict] = {
    "l4":   {"short": "L4",   "name": "L4 24 GB (g6.xlarge)",    "color": "#2a78d6"},
    "a10g": {"short": "A10G", "name": "A10G 24 GB (g5.xlarge)",  "color": "#eb6834"},
    "l40s": {"short": "L40S", "name": "L40S 48 GB (g6e.xlarge)", "color": "#1baf7a"},
    "a40":  {"short": "A40",  "name": "A40 48 GB (cluster)",     "color": "#eda100"},
    "a100": {"short": "A100", "name": "A100 40 GB (cluster)",    "color": "#e87ba4"},
    "h200": {"short": "H200", "name": "H200 141 GB (cluster)",   "color": "#008300"},
}
ORDER = {label: i for i, label in enumerate(GPUS)}
SHORT = {label: g["short"] for label, g in GPUS.items()}
NAME = {label: g["name"] for label, g in GPUS.items()}
COLOR = {label: g["color"] for label, g in GPUS.items()}


def priced() -> set[str]:
    """Labels of the GPUs that have an hourly price."""
    cfg = yaml.safe_load((ROOT / "configs" / "pricing.yaml").read_text())
    return {v["gpu_label"] for v in cfg["instances"].values() if v.get("usd_per_hour")}
