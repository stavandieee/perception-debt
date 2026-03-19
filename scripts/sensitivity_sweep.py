"""
Sensitivity Sweep: omega vs Time-to-DMR=1.0

Varies omega from low to high on the same error trace.
Shows that time-to-violation is not hand-picked but follows
a smooth, predictable curve.

Dholakia et al. (2026)
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from dmr_core import compute_dmr, find_threshold_crossing
from exp1_sensitivity import make_error_signal, DURATION, DT, N, D_MAX


def run_sweep():
    t = np.arange(N) * DT
    error = make_error_signal(N, DT)

    # Sweep omega from 0.5 to 10.0
    omegas = np.linspace(0.5, 10.0, 40)
    t_08 = []
    t_10 = []

    for omega in omegas:
        _, dmr = compute_dmr(error, DT, omega, D_MAX)
        crossing_08 = find_threshold_crossing(dmr, t, 0.8)
        crossing_10 = find_threshold_crossing(dmr, t, 1.0)
        t_08.append(crossing_08 if crossing_08 is not None else DURATION)
        t_10.append(crossing_10 if crossing_10 is not None else DURATION)

    t_08 = np.array(t_08)
    t_10 = np.array(t_10)

    # Theoretical bound from Proposition 1: T* = D_max / (omega * mean_error)
    mean_e = np.mean(error)
    t_theory = D_MAX / (omegas * mean_e)
    t_theory = np.clip(t_theory, 0, DURATION)

    # ── Figure ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 3.5))

    ax.plot(omegas, t_10, "o-", color="#d62728", markersize=3, linewidth=1.2,
            label="Empirical $t$(DMR=1.0)")
    ax.plot(omegas, t_08, "s-", color="#1f77b4", markersize=3, linewidth=1.0,
            label="Empirical $t$(DMR=0.8)", alpha=0.7)
    ax.plot(omegas, t_theory, "--", color="gray", linewidth=1.0,
            label=r"Prop. 1 bound: $D_{\max}/(\omega \cdot \bar{e})$")

    # Mark the two case study omega values
    ax.axvline(1.0, color="#1f77b4", linestyle=":", alpha=0.5)
    ax.axvline(5.0, color="#d62728", linestyle=":", alpha=0.5)
    ax.text(1.05, DURATION * 0.92, "Open\nroom", fontsize=7, color="#1f77b4")
    ax.text(5.05, DURATION * 0.92, "Corridor", fontsize=7, color="#d62728")

    ax.set_xlabel(r"Safety sensitivity $\omega$")
    ax.set_ylabel("Time to threshold [s]")
    ax.set_title("Sensitivity sweep: higher $\\omega$ accelerates margin exhaustion", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, DURATION * 1.05)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("../figures", exist_ok=True)
    fig.savefig("../figures/sensitivity_sweep.pdf", bbox_inches="tight", dpi=300)
    fig.savefig("../figures/sensitivity_sweep.png", bbox_inches="tight", dpi=300)
    print("Figure saved to ../figures/sensitivity_sweep.pdf")
    plt.close()

    # Print table
    print("\nomega   t(DMR=0.8)  t(DMR=1.0)  Prop.1 bound")
    print("-" * 48)
    for i in range(0, len(omegas), 4):
        w = omegas[i]
        print(f"{w:5.1f}   {t_08[i]:8.1f}s   {t_10[i]:8.1f}s   {t_theory[i]:8.1f}s")


if __name__ == "__main__":
    run_sweep()
