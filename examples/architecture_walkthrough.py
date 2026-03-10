"""
Warehouse Architecture Walkthrough

Concrete architecture case study for Paper Section 6.1.
Walks through exactly how perception debt propagates in a
real VIO → planner → controller pipeline.

This is the worked example reviewers asked for.

Usage:
    python examples/architecture_walkthrough.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.perception_debt import PerceptionDebtTracker, closed_form_debt, proposition1_bound
from src.interest_rate import PipelineArchitecture


def walkthrough():
    print("=" * 70)
    print("ARCHITECTURE WALKTHROUGH: Warehouse Mobile Manipulator")
    print("=" * 70)

    print("""
System Description
------------------
  Platform:     Mobile manipulator on warehouse floor
  Localization: Visual-Inertial Odometry (stereo camera + IMU)
  Planner:      Model Predictive Control (MPC)
  Controller:   PID position controller
  Environment:  Cyclic transit/pick/narrow-gap zones

Pipeline:
  Camera + IMU  →  VIO EKF  →  World Model  →  MPC Planner  →  PID Controller  →  Actuators
       ↑              ↑
    sensors     recursive state
                estimation (feedback)
""")

    # Define architecture
    arch = PipelineArchitecture(
        ekf_jacobian_norm=1.003,     # Measured from EKF implementation
        estimation_rate_hz=30.0,     # 30 Hz VIO
        planning_horizon_s=1.0,      # MPC looks 1 second ahead
        replan_interval_s=0.5,       # Replans every 500 ms
        planner_jacobian_norm=0.015, # Normalized sensitivity in constrained env
        integral_gain=0.01,          # PID integral term
    )

    r = arch.report()
    print("Interest Rate Decomposition")
    print("---------------------------")
    print(f"  r_est  = (||F|| - 1) / dt = ({arch.ekf_jacobian_norm} - 1) / {1/arch.estimation_rate_hz:.4f}")
    print(f"         = {r['r_est']:.4f} /s")
    print(f"         Source: EKF state transition Jacobian ||F|| = {arch.ekf_jacobian_norm}")
    print(f"         Meaning: Each VIO update amplifies prior error by {(arch.ekf_jacobian_norm-1)*100:.1f}%")
    print()
    print(f"  r_plan = ||J_P|| * H / T_replan = {arch.planner_jacobian_norm} * {arch.planning_horizon_s} / {arch.replan_interval_s}")
    print(f"         = {r['r_plan']:.4f} /s")
    print(f"         Source: MPC horizon ({arch.planning_horizon_s}s) and replan rate ({arch.replan_interval_s}s)")
    print(f"         Meaning: Planner commits {arch.planning_horizon_s/arch.replan_interval_s:.0f} future steps to current (drifted) perception")
    print()
    print(f"  r_ctrl = K_i = {arch.integral_gain}")
    print(f"         = {r['r_ctrl']:.4f} /s")
    print(f"         Source: PID integral gain")
    print(f"         Meaning: Integrator accumulates corrections based on drifted setpoint")
    print()
    print(f"  r_total = {r['r_total']:.4f} /s")
    print(f"  Dominant source: {r['dominant_source']}")
    print()

    # Compute time bounds
    omega = 1.0
    e = 1.0  # 1 cm constant error (within spec)
    D_max_values = [30, 100, 300]

    print("Time-to-Violation Analysis")
    print("--------------------------")
    print(f"  Constant perception error: e = {e} cm (well within 5 cm ATE spec)")
    print(f"  Safety sensitivity: omega = {omega}")
    print()
    print(f"  {'D_max (cm·s)':<15} {'T* linear (Prop 1)':<22} {'T* exponential (Cor 1)':<25} {'Overestimate'}")
    print(f"  {'-'*70}")

    for d_max in D_max_values:
        t_linear = proposition1_bound(d_max, omega, e)
        t_exp = (1.0 / r['r_total']) * np.log(1 + r['r_total'] * d_max / (omega * e))
        ratio = t_linear / t_exp
        print(f"  {d_max:<15} {t_linear:<20.0f}s {t_exp:<23.1f}s {ratio:.1f}x")

    print()
    print("Interpretation")
    print("--------------")
    print(f"  For D_max = 30 cm·s (tight pick aisle):")
    t_exp_30 = (1.0 / r['r_total']) * np.log(1 + r['r_total'] * 30 / (omega * e))
    print(f"    Safety guarantee expires in {t_exp_30:.1f} seconds")
    print(f"    That is {t_exp_30/60:.1f} minutes")
    print(f"    The system passes its VIO benchmark at every timestep")
    print(f"    DMR reaches 1.0 in under half a minute")
    print()
    print(f"  For D_max = 300 cm·s (wide transit aisle):")
    t_exp_300 = (1.0 / r['r_total']) * np.log(1 + r['r_total'] * 300 / (omega * e))
    print(f"    Safety guarantee expires in {t_exp_300:.1f} seconds")
    print(f"    That is {t_exp_300/60:.1f} minutes")
    print()
    print(f"  A designer who ignores compounding (uses Prop 1) would predict")
    print(f"  the system is safe for {300/(omega*e):.0f} seconds in the wide aisle.")
    print(f"  Corollary 1 says it is actually safe for {t_exp_300:.0f} seconds.")
    print(f"  That is a {300/(omega*e)/t_exp_300:.0f}x overestimate of safe operating time.")

    # Relocalization scheduling
    print()
    print("Relocalization Scheduling (DMR-driven)")
    print("--------------------------------------")
    for target_dmr in [0.5, 0.8]:
        d_target = target_dmr * 30  # using tight D_max
        t_reloc = (1.0 / r['r_total']) * np.log(1 + r['r_total'] * d_target / (omega * e))
        print(f"  Relocalize at DMR = {target_dmr}: every {t_reloc:.1f}s ({t_reloc/60:.1f} min)")

    print()
    print("=" * 70)
    print("CONCLUSION: This system needs relocalization every ~10-15 seconds")
    print("in tight aisles to maintain DMR < 0.8. Current practice: relocalize")
    print("once at shift start. The gap between practice and necessity is")
    print("exactly what DMR makes visible.")
    print("=" * 70)


if __name__ == '__main__':
    walkthrough()
