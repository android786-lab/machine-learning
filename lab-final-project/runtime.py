"""Shared helpers for the Python-file version of the lab."""

import os
import pickle

import matplotlib.pyplot as plt
import pandas as pd

from config import FIGURE_DIR, OUTPUT_DIR, STATE_PATH

_figure_count = 0


def show_table(frame, digits=None):
    """Print a table in the terminal. Jupyter display() is not used."""
    if digits is not None and hasattr(frame, "round"):
        frame = frame.round(digits)
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    print(frame.to_string())
    print()


def finish_plot(fig, name):
    """Save the chart, and show it when a single lab file is run."""
    global _figure_count
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _figure_count += 1
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name))[:60]
    path = FIGURE_DIR / f"{_figure_count:02d}_{safe}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    if os.environ.get("LAB_SHOW_PLOTS", "1") != "0":
        plt.show()
    plt.close(fig)


def reset_figures():
    global _figure_count
    _figure_count = 0
    if FIGURE_DIR.exists():
        for path in FIGURE_DIR.glob("*.png"):
            path.unlink()


def save_state(state):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with STATE_PATH.open("wb") as handle:
        pickle.dump(state, handle)


def load_state():
    if not STATE_PATH.exists():
        return {}
    with STATE_PATH.open("rb") as handle:
        return pickle.load(handle)


def require_state(state, *keys):
    missing = [key for key in keys if key not in state]
    if missing:
        needed = ", ".join(missing)
        raise SystemExit(
            "Run the previous Python file first, or run main.py. "
            f"Missing saved result: {needed}"
        )
