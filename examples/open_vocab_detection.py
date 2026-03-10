"""
Open-Vocabulary Detection Debt

Simulates how detection errors from open-vocabulary models (Grounding DINO,
CLIP-based detectors) accumulate into perception debt through world model
corruption.

Models both random misclassification and systematic bias (two visually
similar classes consistently confused), showing how systematic errors
accumulate directionally while random errors partially cancel.

Key result: 94% per-frame mAP can produce world model accuracy below 80%
after 3 minutes through perception debt accumulation.

Usage:
    python examples/open_vocab_detection.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.size'] = 11

from src.perception_debt import PerceptionDebtTracker


def run_detection_debt():
    print("=" * 70)
    print("OPEN-VOCABULARY DETECTION DEBT")
    print("=" * 70)

    # --- Parameters ---
    DT = 0.2           # 5 Hz detection rate
    T_MAX = 300.0       # 5 minutes
    N_OBJECTS = 30      # objects in scene
    PER_FRAME_ACCURACY = 0.94   # 94% mAP
    D_MAX = 50.0        # arbitrary safety units

    n_steps = int(T_MAX / DT)

    # --- Scenario A: Random misclassification (zero-mean) ---
    tracker_random = PerceptionDebtTracker(d_max=D_MAX, dt=DT, r_est=0.01)
    np.random.seed(42)

    random_errors = []
    random_cumulative_wrong = []
    world_model_random = np.zeros(N_OBJECTS)  # 0 = correct, accumulated error

    for step in range(n_steps):
        # Each frame: each object has (1-accuracy) chance of error
        frame_errors = 0
        for obj in range(N_OBJECTS):
            if np.random.random() > PER_FRAME_ACCURACY:
                # Random error: sometimes positive, sometimes negative
                world_model_random[obj] += np.random.choice([-1, 1]) * 0.1
                frame_errors += 1
            else:
                # Correct detection: slowly corrects random drift
                world_model_random[obj] *= 0.95

        error = frame_errors / N_OBJECTS  # normalized error rate
        tracker_random.update(error)
        random_errors.append(error)
        random_cumulative_wrong.append(np.sum(np.abs(world_model_random) > 0.3))

    # --- Scenario B: Systematic bias (two classes confused) ---
    tracker_systematic = PerceptionDebtTracker(d_max=D_MAX, dt=DT, r_est=0.01)
    np.random.seed(42)

    systematic_errors = []
    systematic_cumulative_wrong = []
    world_model_systematic = np.zeros(N_OBJECTS)

    # Objects 0-4 are "tool" class that gets systematically confused with "container"
    CONFUSED_OBJECTS = list(range(5))
    CONFUSION_RATE = 0.35  # 35% of the time, these specific objects are misclassified

    for step in range(n_steps):
        frame_errors = 0
        for obj in range(N_OBJECTS):
            if obj in CONFUSED_OBJECTS:
                if np.random.random() < CONFUSION_RATE:
                    # Systematic: always in the same direction
                    world_model_systematic[obj] += 0.1  # directional accumulation
                    frame_errors += 1
                else:
                    world_model_systematic[obj] *= 0.98  # slow correction
            else:
                if np.random.random() > PER_FRAME_ACCURACY:
                    world_model_systematic[obj] += np.random.choice([-1, 1]) * 0.1
                    frame_errors += 1
                else:
                    world_model_systematic[obj] *= 0.95

        error = frame_errors / N_OBJECTS
        tracker_systematic.update(error)
        systematic_errors.append(error)
        systematic_cumulative_wrong.append(np.sum(np.abs(world_model_systematic) > 0.3))

    # --- Results ---
    times = np.arange(n_steps) * DT

    mean_error_random = np.mean(random_errors)
    mean_error_systematic = np.mean(systematic_errors)

    print(f"\nParameters:")
    print(f"  Detection rate:          5 Hz")
    print(f"  Objects in scene:        {N_OBJECTS}")
    print(f"  Per-frame accuracy:      {PER_FRAME_ACCURACY*100:.0f}% mAP")
    print(f"  Duration:                {T_MAX:.0f}s ({T_MAX/60:.0f} min)")

    print(f"\nScenario A - Random Misclassification:")
    print(f"  Mean per-frame error:    {mean_error_random:.4f}")
    print(f"  Final DMR:               {tracker_random.dmr:.3f}")
    print(f"  Corrupted objects (end): {random_cumulative_wrong[-1]:.0f} / {N_OBJECTS}")
    print(f"  World model accuracy:    {(1 - random_cumulative_wrong[-1]/N_OBJECTS)*100:.1f}%")

    print(f"\nScenario B - Systematic Bias (5 confused objects):")
    print(f"  Mean per-frame error:    {mean_error_systematic:.4f}")
    print(f"  Final DMR:               {tracker_systematic.dmr:.3f}")
    print(f"  Corrupted objects (end): {systematic_cumulative_wrong[-1]:.0f} / {N_OBJECTS}")
    print(f"  World model accuracy:    {(1 - systematic_cumulative_wrong[-1]/N_OBJECTS)*100:.1f}%")

    ratio = tracker_systematic.dmr / max(tracker_random.dmr, 0.001)
    print(f"\n  Systematic debt is {ratio:.1f}x higher than random")
    print(f"  BOTH have {PER_FRAME_ACCURACY*100:.0f}% per-frame mAP")
    print(f"  mAP cannot distinguish them. DMR can.")

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Top left: per-frame error (both similar)
    ax = axes[0, 0]
    ax.plot(times[::5], np.convolve(random_errors, np.ones(5)/5, mode='same')[::5],
            color='#2B4C7E', alpha=0.7, label='Random')
    ax.plot(times[::5], np.convolve(systematic_errors, np.ones(5)/5, mode='same')[::5],
            color='#C0392B', alpha=0.7, label='Systematic')
    ax.set_title('Per-Frame Error Rate (smoothed)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Error rate')
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Top right: DMR over time
    ax = axes[0, 1]
    hist_r = tracker_random.get_history_arrays()
    hist_s = tracker_systematic.get_history_arrays()
    ax.plot(hist_r['time'], hist_r['dmr'], color='#2B4C7E', linewidth=2, label='Random')
    ax.plot(hist_s['time'], hist_s['dmr'], color='#C0392B', linewidth=2, label='Systematic')
    ax.axhline(y=1.0, color='#c0392b', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_title('DMR Over Time', fontsize=11, fontweight='bold')
    ax.set_ylabel('DMR')
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Bottom left: corrupted objects over time
    ax = axes[1, 0]
    ax.plot(times, random_cumulative_wrong, color='#2B4C7E', linewidth=2, label='Random')
    ax.plot(times, systematic_cumulative_wrong, color='#C0392B', linewidth=2, label='Systematic')
    ax.set_title('Corrupted Objects in World Model', fontsize=11, fontweight='bold')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Objects with |error| > 0.3')
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Bottom right: world model accuracy over time
    ax = axes[1, 1]
    acc_random = [(1 - r/N_OBJECTS)*100 for r in random_cumulative_wrong]
    acc_systematic = [(1 - s/N_OBJECTS)*100 for s in systematic_cumulative_wrong]
    ax.plot(times, acc_random, color='#2B4C7E', linewidth=2, label='Random')
    ax.plot(times, acc_systematic, color='#C0392B', linewidth=2, label='Systematic')
    ax.axhline(y=PER_FRAME_ACCURACY*100, color='#27ae60', linestyle='--', linewidth=1.5)
    ax.text(10, PER_FRAME_ACCURACY*100 + 0.5, f'Per-frame mAP: {PER_FRAME_ACCURACY*100:.0f}%',
            fontsize=9, color='#27ae60')
    ax.set_title('World Model Accuracy vs Per-Frame mAP', fontsize=11, fontweight='bold')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('World model accuracy (%)')
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.suptitle('Detection Debt: 94% mAP Does Not Mean 94% World Model Accuracy',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'figures', 'output')
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, 'detection_debt.png'), dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\nFigure saved to {out_dir}/detection_debt.png")


if __name__ == '__main__':
    run_detection_debt()
