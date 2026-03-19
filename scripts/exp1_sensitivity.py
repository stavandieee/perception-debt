"""
Experiment 1: Controlled Sensitivity Study

Same synthetic error signal, two deployment contexts (open room vs narrow corridor).
Shows that identical snapshot perception can produce divergent DMR trajectories.

Dholakia et al. (2026)
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from dmr_core import compute_dmr, find_threshold_crossing, summary_table


# ── Parameters ──────────────────────────────────────────────
DURATION = 120.0      # seconds
DT = 0.1             # timestep
N = int(DURATION / DT)
D_MAX = 1.0
SEED = 42

# Safety sensitivity components
#                    ||J_P||   K_c    omega_e   total
OPEN_ROOM  = dict(jp=1.0,   kc=1.0, we=1.0)   # omega = 1.0
CORRIDOR   = dict(jp=2.5,   kc=1.0, we=2.0)   # omega = 5.0


def make_error_signal(N: int, dt: float, seed: int = SEED) -> np.ndarray:
    """
    Synthetic bounded error: e(t) = 0.015 + 0.005*sin(0.12*t) + 0.002*noise
    Units: meters. Stays in [~0.008, ~0.022] range.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(N) * dt
    e = 0.015 + 0.005 * np.sin(0.12 * t) + 0.002 * rng.standard_normal(N)
    e = np.clip(e, 0.0, None)  # error is non-negative
    return e


def run_experiment():
    t = np.arange(N) * DT
    error = make_error_signal(N, DT)

    omega_open = OPEN_ROOM["jp"] * OPEN_ROOM["kc"] * OPEN_ROOM["we"]
    omega_corr = CORRIDOR["jp"] * CORRIDOR["kc"] * CORRIDOR["we"]

    debt_open, dmr_open = compute_dmr(error, DT, omega_open, D_MAX)
    debt_corr, dmr_corr = compute_dmr(error, DT, omega_corr, D_MAX)

    # ── Summary table ───────────────────────────────────────
    conditions = ["Open room", "Corridor"]
    dmr_results = {"Open room": dmr_open, "Corridor": dmr_corr}
    table = summary_table(conditions, error, t, dmr_results)
    print("\n=== Experiment 1: Controlled Sensitivity Study ===\n")
    print(table)

    # Threshold crossings for reporting
    t_08_open = find_threshold_crossing(dmr_open, t, 0.8)
    t_10_open = find_threshold_crossing(dmr_open, t, 1.0)
    t_08_corr = find_threshold_crossing(dmr_corr, t, 0.8)
    t_10_corr = find_threshold_crossing(dmr_corr, t, 1.0)

    print(f"\nOpen room:  DMR=0.8 at {t_08_open or 'never'}, DMR=1.0 at {t_10_open or 'never'}")
    print(f"Corridor:   DMR=0.8 at {t_08_corr or 'never'}, DMR=1.0 at {t_10_corr or 'never'}")

    # ── Figure ──────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2]})

    # Top: error signal
    ax0 = axes[0]
    ax0.plot(t, error * 100, color="#2b2b2b", linewidth=0.6, alpha=0.85)
    ax0.set_ylabel("Error [cm]")
    ax0.set_title("Identical perception error in both conditions", fontsize=10)
    ax0.set_ylim(0, 3.0)
    ax0.grid(True, alpha=0.3)

    # Bottom: DMR
    ax1 = axes[1]
    ax1.plot(t, dmr_open, color="#1f77b4", linewidth=1.5, label=r"Open room ($\omega=1.0$)")
    ax1.plot(t, dmr_corr, color="#d62728", linewidth=1.5, label=r"Corridor ($\omega=5.0$)")

    # Threshold lines
    for thresh, style, lbl in [(0.5, ":", "Elevated"), (0.8, "--", "Critical"), (1.0, "-", "Violation")]:
        ax1.axhline(thresh, color="gray", linestyle=style, linewidth=0.8, alpha=0.6)
        ax1.text(DURATION * 1.01, thresh, lbl, fontsize=7, va="center", color="gray")

    ax1.set_ylabel("DMR(t)")
    ax1.set_xlabel("Time [s]")
    ax1.set_title("Same error, different safety-margin consumption", fontsize=10)
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("../figures", exist_ok=True)
    fig.savefig("../figures/exp1_sensitivity_study.pdf", bbox_inches="tight", dpi=300)
    fig.savefig("../figures/exp1_sensitivity_study.png", bbox_inches="tight", dpi=300)
    print("\nFigure saved to ../figures/exp1_sensitivity_study.pdf")
    plt.close()

    return {
        "t": t, "error": error,
        "dmr_open": dmr_open, "dmr_corr": dmr_corr,
        "omega_open": omega_open, "omega_corr": omega_corr,
    }


if __name__ == "__main__":
    run_experiment()
