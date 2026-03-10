"""
Synthetic Validation: System A vs System B

Reproduces Section 7 of:
    Dholakia (2026), "Perception Debt: A Safety-Centric Theory of
    Accumulated Perceptual Error"

Two systems with identical per-frame perception error (1.0 cm)
but different pipeline coupling exhibit radically different
debt trajectories and safety outcomes.

System A: Uncoupled pipeline (r = 0)
System B: Coupled pipeline (r = 0.12/s)

Usage:
    python examples/synthetic_validation.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.size'] = 12

from src.perception_debt import PerceptionDebtTracker, closed_form_debt
from src.metrics import proposition1_time_bound


def run_synthetic_validation():
    """Run the synthetic validation and generate Table 3 + Figure 2."""
    
    # === Parameters (from Paper Section 7.1) ===
    D_MAX = 300.0       # Safety debt ceiling (cm·s)
    E_CONST = 1.0       # Constant perception error (cm)
    OMEGA = 1.0         # Constant safety sensitivity
    T_MAX = 300.0       # Maximum simulation time (s)
    DT = 1.0 / 30.0     # 30 Hz
    
    # System A: uncoupled
    R_A = 0.0
    
    # System B: coupled (warehouse mobile manipulator representative values)
    R_EST = 0.09    # From EKF with ||F|| = 1.003 at 30 Hz
    R_PLAN = 0.02   # MPC with 1.0s horizon, 0.5s replan
    R_CTRL = 0.01   # PID with K_i = 0.01
    R_B = R_EST + R_PLAN + R_CTRL  # = 0.12
    
    print("=" * 70)
    print("PERCEPTION DEBT: Synthetic Validation (Paper Section 7)")
    print("=" * 70)
    print(f"\nParameters:")
    print(f"  D_max     = {D_MAX} cm·s")
    print(f"  e(t)      = {E_CONST} cm (constant, within spec)")
    print(f"  omega(t)  = {OMEGA} (constant)")
    print(f"  System A: r = {R_A} (uncoupled)")
    print(f"  System B: r = {R_B} (coupled: r_est={R_EST}, r_plan={R_PLAN}, r_ctrl={R_CTRL})")
    
    # === Run both trackers ===
    tracker_a = PerceptionDebtTracker(d_max=D_MAX, omega_p=OMEGA, dt=DT)
    tracker_b = PerceptionDebtTracker(
        d_max=D_MAX, omega_p=OMEGA, dt=DT,
        r_est=R_EST, r_plan=R_PLAN, r_ctrl=R_CTRL,
    )
    
    n_steps = int(T_MAX / DT)
    for _ in range(n_steps):
        tracker_a.update(E_CONST)
        tracker_b.update(E_CONST)
    
    # === Extract histories ===
    hist_a = tracker_a.get_history_arrays()
    hist_b = tracker_b.get_history_arrays()
    
    # === Analytical solutions for comparison ===
    t_analytical = np.linspace(0, T_MAX, 1000)
    D_A_analytical = closed_form_debt(t_analytical, OMEGA, E_CONST, R_A)
    D_B_analytical = closed_form_debt(t_analytical, OMEGA, E_CONST, R_B)
    
    # === Proposition 1 bound ===
    T_star = proposition1_time_bound(D_MAX, OMEGA, E_CONST)
    
    # === Find crossing times ===
    t_cross_a = D_MAX / (OMEGA * E_CONST)
    t_cross_b = (1.0 / R_B) * np.log(1 + R_B * D_MAX / (OMEGA * E_CONST))
    
    # === Print Table 3 ===
    print(f"\n{'=' * 70}")
    print("TABLE 3: Synthetic Comparison")
    print(f"{'=' * 70}")
    print(f"{'Property':<35} {'System A (r=0)':>15} {'System B (r=0.12)':>17} {'Ratio B/A':>10}")
    print(f"{'-' * 77}")
    
    # Values at specific times
    for t_eval in [30, 60, 120]:
        d_a = OMEGA * E_CONST * t_eval
        d_b = (OMEGA * E_CONST / R_B) * (np.exp(R_B * t_eval) - 1)
        ratio = d_b / d_a if d_a > 0 else float('inf')
        print(f"  D(t) at t = {t_eval}s{'':<18} {d_a:>12.1f} cm·s {d_b:>14.1f} cm·s {ratio:>9.1f}x")
    
    print(f"  {'Time to DMR = 1.0':<33} {t_cross_a:>13.0f} s {t_cross_b:>15.0f} s {t_cross_a/t_cross_b:>9.1f}x")
    print(f"  {'Proposition 1 bound T*':<33} {T_star:>13.0f} s {'(linear bound)':>17}")
    
    # DMR at t=120
    dmr_a_120 = (OMEGA * E_CONST * 120) / D_MAX
    dmr_b_120 = ((OMEGA * E_CONST / R_B) * (np.exp(R_B * 120) - 1)) / D_MAX
    print(f"  {'DMR at t = 120s':<33} {dmr_a_120:>15.2f} {dmr_b_120:>17.1f}")
    
    print(f"\n  Result: System B reaches safety ceiling {t_cross_a/t_cross_b:.0f}x faster than System A")
    print(f"  Both systems have IDENTICAL per-frame perception error ({E_CONST} cm)")
    print(f"  The difference is entirely due to pipeline coupling (r = {R_B})")
    
    # === Reports ===
    print(f"\n{'=' * 70}")
    print("FULL REPORTS")
    print(f"{'=' * 70}")
    
    for name, tracker in [("System A (uncoupled)", tracker_a), ("System B (coupled)", tracker_b)]:
        r = tracker.report()
        print(f"\n  {name}:")
        print(f"    Final debt:      {r['debt']:.1f} cm·s")
        print(f"    DMR:             {r['dmr']:.3f}")
        print(f"    Peak debt rate:  {r['peak_debt_rate']:.3f} cm·s/s")
        print(f"    In default:      {r['in_default']}")
        if r['default_time']:
            print(f"    Default time:    {r['default_time']:.1f} s")
    
    # === Generate Figure 2 ===
    print(f"\nGenerating Figure 2...")
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), gridspec_kw={'height_ratios': [1, 2.5]})
    
    # Top: identical error
    ax0 = axes[0]
    ax0.plot(hist_a['time'], hist_a['error'], color='#2B4C7E', linewidth=2.0, label='System A & B (identical)')
    ax0.axhline(y=2.0, color='#888888', linestyle='--', linewidth=1.2, alpha=0.7)
    ax0.text(255, 2.1, '$e_{max} = 2.0$ cm', fontsize=10, color='#888888')
    ax0.set_ylabel('Instantaneous Error\n$e(t)$ [cm]', fontsize=11)
    ax0.set_xlim(0, T_MAX)
    ax0.set_ylim(0, 3.0)
    ax0.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax0.set_title('Both systems have identical per-frame perception error', fontsize=12, fontweight='bold')
    ax0.tick_params(labelbottom=False)
    ax0.spines['top'].set_visible(False)
    ax0.spines['right'].set_visible(False)
    
    # Bottom: divergent debt
    ax1 = axes[1]
    D_B_clipped = np.clip(D_B_analytical, 0, 500)
    
    ax1.plot(t_analytical, D_A_analytical, color='#2B4C7E', linewidth=2.5, 
             label=f'System A (uncoupled, $r = 0$)', zorder=3)
    ax1.plot(t_analytical, D_B_clipped, color='#C0392B', linewidth=2.5,
             label=f'System B (coupled, $r = {R_B}$/s)', zorder=3)
    ax1.axhline(y=D_MAX, color='#E67E22', linestyle='--', linewidth=2.0, alpha=0.9, zorder=2)
    ax1.text(160, 315, f'$D_{{max}} = {D_MAX:.0f}$ cm$\\cdot$s  (Safety Debt Ceiling)', 
             fontsize=11, color='#E67E22', fontweight='bold')
    
    ax1.plot(t_cross_a, D_MAX, 'o', color='#2B4C7E', markersize=10, zorder=5)
    ax1.plot(t_cross_b, D_MAX, 'o', color='#C0392B', markersize=10, zorder=5)
    
    ax1.annotate(f'System A: $t = {t_cross_a:.0f}$s', 
                 xy=(t_cross_a, D_MAX), xytext=(220, 220),
                 fontsize=10, color='#2B4C7E', fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='#2B4C7E', lw=1.5))
    ax1.annotate(f'System B: $t \\approx {t_cross_b:.0f}$s', 
                 xy=(t_cross_b, D_MAX), xytext=(80, 400),
                 fontsize=10, color='#C0392B', fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.5))
    
    ax1.fill_between(t_analytical, D_MAX, 500, alpha=0.08, color='#C0392B', zorder=1)
    ax1.text(5, 460, 'SAFETY VIOLATION ZONE', fontsize=10, color='#C0392B', alpha=0.5, fontweight='bold')
    
    ax1.set_xlabel('Time [seconds]', fontsize=12)
    ax1.set_ylabel('Perception Debt\n$D(t)$ [cm$\\cdot$s]', fontsize=11)
    ax1.set_xlim(0, T_MAX)
    ax1.set_ylim(0, 500)
    ax1.legend(loc='center right', fontsize=10, framealpha=0.9)
    ax1.set_title('Same perception error, radically different safety outcomes', fontsize=12, fontweight='bold')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    plt.tight_layout(h_pad=1.5)
    
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'figures', 'output')
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, 'figure2_debt_trajectories.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(os.path.join(out_dir, 'figure2_debt_trajectories.pdf'), bbox_inches='tight', facecolor='white')
    print(f"  Saved to {out_dir}/figure2_debt_trajectories.[png|pdf]")
    
    print(f"\nDone.")


if __name__ == '__main__':
    run_synthetic_validation()
