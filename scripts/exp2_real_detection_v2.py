"""
Experiment 2: PTZ Perturbation Study on Temporal Detection Outputs

Yahboom ROSMASTER M1, Jetson Nano B01, YOLOv5n
90-second observation: 0-30s stable (Phase A), 30-60s PTZ nudge, 60-90s stable (Phase B)

Four tracked anchors with label-flicker-aware matching.
Phase-specific reference centers. Miss and false-positive penalties.
Normalized error. DMR under two criticality assumptions.

Dholakia et al. (2026)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmr_core import find_threshold_crossing

# ── Anchor definitions ──────────────────────────────────────
ANCHORS = {
    "Bottle": {
        "allowed_labels": {"fire hydrant", "bottle", "vase"},
        "ref_A": (920.9, 387.9),   # from Phase A median
        "ref_B": (918.9, 188.0),   # from Phase B median
    },
    "Shoe": {
        "allowed_labels": {"bird", "skateboard", "cat"},
        "ref_A": (1181.9, 470.8),  # from Phase A median
        "ref_B": (1235.0, 370.0),  # from Phase B median (bird+skateboard avg)
    },
    "Remote": {
        "allowed_labels": {"remote"},
        "ref_A": (1257.5, 616.5),  # from Phase A median
        "ref_B": (1257.5, 616.5),  # same (not visible in Phase B, will be missed)
    },
    "Book": {
        "allowed_labels": {"book"},
        "ref_A": (645.1, 610.9),   # from Phase A (single detection)
        "ref_B": (645.1, 610.9),   # same (not visible in Phase B, will be missed)
    },
}

N_ANCHORS = len(ANCHORS)
MISS_PENALTY = 150.0       # pixels, for undetected anchor
IMAGE_WIDTH = 1920.0        # for normalization
D_MAX = 3.0                 # normalized
OMEGA_LOW = 1.0
OMEGA_HIGH = 5.0


def get_phase(t):
    """Return phase label and reference key."""
    if t < 30.0:
        return "A", "ref_A"
    elif t < 45.0:
        return "disturbance", "ref_A"   # use nearest stable ref
    elif t <= 60.0:
        return "disturbance", "ref_B"
    else:
        return "B", "ref_B"


def run_analysis(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df["class"] = df["class"].str.strip()

    frames = sorted(df["frame"].unique())
    print(f"Total frames: {len(frames)}")
    print(f"Time range: {df['timestamp'].min():.1f}s to {df['timestamp'].max():.1f}s")

    # ── Build per-frame detection sets ──────────────────────
    frame_data = {}
    for fid in frames:
        fdf = df[df["frame"] == fid]
        t = float(fdf["timestamp"].iloc[0])
        dets = []
        for _, row in fdf.iterrows():
            dets.append({
                "cls": row["class"],
                "cx": float(row["cx"]),
                "cy": float(row["cy"]),
                "conf": float(row["confidence"]),
            })
        frame_data[fid] = {"t": t, "dets": dets}

    # ── Per-frame error computation ─────────────────────────
    timestamps = []
    errors_raw = []       # raw pixel error per frame
    errors_norm = []      # normalized error per frame
    anchor_miss_counts = {a: 0 for a in ANCHORS}
    anchor_det_counts = {a: 0 for a in ANCHORS}
    fp_total = 0

    for fid in frames:
        t = frame_data[fid]["t"]
        dets = frame_data[fid]["dets"]
        phase_label, ref_key = get_phase(t)

        frame_errors = []
        used_det_indices = set()

        for anchor_name, anchor_def in ANCHORS.items():
            ref_center = anchor_def[ref_key]
            allowed = anchor_def["allowed_labels"]

            # Find candidate detections for this anchor
            candidates = []
            for idx, d in enumerate(dets):
                if d["cls"] in allowed and idx not in used_det_indices:
                    dist = np.sqrt((d["cx"] - ref_center[0])**2 +
                                   (d["cy"] - ref_center[1])**2)
                    candidates.append((idx, dist, d))

            if candidates:
                # Pick closest to reference
                best_idx, best_dist, best_det = min(candidates, key=lambda x: x[1])
                used_det_indices.add(best_idx)
                frame_errors.append(best_dist)
                anchor_det_counts[anchor_name] += 1
            else:
                # Miss
                frame_errors.append(MISS_PENALTY)
                anchor_miss_counts[anchor_name] += 1

        # Count false positives (unmatched detections)
        n_fp = len(dets) - len(used_det_indices)
        fp_total += n_fp

        # Frame-level scalar error (mean over anchors)
        e_raw = np.mean(frame_errors)
        e_norm = e_raw / IMAGE_WIDTH

        timestamps.append(t)
        errors_raw.append(e_raw)
        errors_norm.append(e_norm)

    t_arr = np.array(timestamps)
    e_raw_arr = np.array(errors_raw)
    e_norm_arr = np.array(errors_norm)

    # ── Print statistics ────────────────────────────────────
    print(f"\nAnchor detection rates (out of {len(frames)} frames):")
    for a in ANCHORS:
        det = anchor_det_counts[a]
        miss = anchor_miss_counts[a]
        rate = det / (det + miss) * 100
        print(f"  {a:8s}: detected {det:3d}, missed {miss:3d} ({rate:.0f}% detection rate)")
    print(f"  Total false positives: {fp_total}")

    print(f"\nNormalized error statistics:")
    print(f"  Mean: {np.mean(e_norm_arr):.4f}")
    print(f"  Std:  {np.std(e_norm_arr):.4f}")
    print(f"  P95:  {np.percentile(e_norm_arr, 95):.4f}")
    print(f"  Max:  {np.max(e_norm_arr):.4f}")

    # Phase breakdown
    mask_A = t_arr < 30
    mask_D = (t_arr >= 30) & (t_arr <= 60)
    mask_B = t_arr > 60
    print(f"\nPhase breakdown (mean normalized error):")
    if mask_A.sum() > 0: print(f"  Phase A (0-30s):    {np.mean(e_norm_arr[mask_A]):.4f}")
    if mask_D.sum() > 0: print(f"  Disturbance (30-60s): {np.mean(e_norm_arr[mask_D]):.4f}")
    if mask_B.sum() > 0: print(f"  Phase B (60-90s):   {np.mean(e_norm_arr[mask_B]):.4f}")

    # ── Compute DMR ─────────────────────────────────────────
    MAX_DT = 1.0  # cap dt to avoid CUDA warmup gap artifact
    dmr_low = np.zeros(len(t_arr))
    dmr_high = np.zeros(len(t_arr))

    for k in range(1, len(t_arr)):
        dt = min(t_arr[k] - t_arr[k-1], MAX_DT)
        dmr_low[k] = dmr_low[k-1] + OMEGA_LOW * e_norm_arr[k] * dt
        dmr_high[k] = dmr_high[k-1] + OMEGA_HIGH * e_norm_arr[k] * dt

    dmr_low /= D_MAX
    dmr_high /= D_MAX

    # ── Threshold crossings ─────────────────────────────────
    t08_low = find_threshold_crossing(dmr_low, t_arr, 0.8)
    t10_low = find_threshold_crossing(dmr_low, t_arr, 1.0)
    t08_high = find_threshold_crossing(dmr_high, t_arr, 0.8)
    t10_high = find_threshold_crossing(dmr_high, t_arr, 1.0)

    print(f"\nDMR Results (D_max = {D_MAX}):")
    print(f"  Open layout  (w={OMEGA_LOW}):  DMR=0.8 at {f'{t08_low:.1f}s' if t08_low else 'never'}, "
          f"DMR=1.0 at {f'{t10_low:.1f}s' if t10_low else 'never'}, final={dmr_low[-1]:.3f}")
    print(f"  Tight layout (w={OMEGA_HIGH}): DMR=0.8 at {f'{t08_high:.1f}s' if t08_high else 'never'}, "
          f"DMR=1.0 at {f'{t10_high:.1f}s' if t10_high else 'never'}, final={dmr_high[-1]:.3f}")

    if t10_low and t10_high:
        print(f"  Ratio: {t10_low/t10_high:.1f}x faster exhaustion in tight layout")

    # ── Figure ──────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2]})

    # Top: normalized error
    ax0 = axes[0]
    ax0.plot(t_arr, e_norm_arr, color="#2b2b2b", linewidth=0.6, alpha=0.8)
    ax0.axvspan(30, 60, alpha=0.08, color="orange", label="PTZ perturbation")
    ax0.set_ylabel("Normalized error")
    ax0.set_title("Per-frame detection error (YOLOv5n on Yahboom ROSMASTER M1)",
                  fontsize=9)
    ax0.legend(fontsize=7, loc="upper left")
    ax0.grid(True, alpha=0.3)

    # Bottom: DMR
    ax1 = axes[1]
    ax1.plot(t_arr, dmr_low, color="#1f77b4", linewidth=1.5,
             label=rf"Open layout ($\omega={OMEGA_LOW:.0f}$)")
    ax1.plot(t_arr, dmr_high, color="#d62728", linewidth=1.5,
             label=rf"Tight layout ($\omega={OMEGA_HIGH:.0f}$)")
    ax1.axvspan(30, 60, alpha=0.08, color="orange")

    # Threshold lines
    ymax = min(max(dmr_high[-1] * 1.1, 1.5), dmr_high[-1] * 1.15)
    for thresh, style, lbl in [(0.5, ":", "Elevated"),
                                (0.8, "--", "Critical"),
                                (1.0, "-", "Violation")]:
        if thresh < ymax:
            ax1.axhline(thresh, color="gray", linestyle=style,
                        linewidth=0.8, alpha=0.6)
            ax1.text(t_arr[-1] * 1.01, thresh, lbl, fontsize=7,
                    va="center", color="gray")

    ax1.set_ylabel("DMR(t)")
    ax1.set_xlabel("Time [s]")
    ax1.set_title("Same detections, different safety-margin consumption",
                  fontsize=9)
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, "exp2_real_detection.pdf"),
                bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(outdir, "exp2_real_detection.png"),
                bbox_inches="tight", dpi=300)
    print(f"\nFigure saved.")
    plt.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="detections.csv")
    args = parser.parse_args()
    run_analysis(args.csv)
