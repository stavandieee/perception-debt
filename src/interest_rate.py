"""
Interest Rate Computation for Perception Debt

Computes the perception debt interest rate r(t) from measurable
architectural properties of the perception-planning-control pipeline.

r(t) = r_est + r_plan + r_ctrl

Reference: Dholakia (2026), Section 4.1
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class PipelineArchitecture:
    """
    Characterizes a perception-planning-control pipeline for interest rate computation.
    
    Args:
        ekf_jacobian_norm: ||F|| - operator norm of the EKF state transition Jacobian.
            Values > 1.0 indicate error amplification per step.
        estimation_rate_hz: Rate at which the state estimator runs (Hz).
        planning_horizon_s: Planning horizon duration (seconds).
        replan_interval_s: How often the planner replans (seconds).
        planner_jacobian_norm: ||J_P|| - planner output sensitivity to state input.
        integral_gain: K_i - integral gain of the controller. 0 if PD-only.
    """
    ekf_jacobian_norm: float = 1.0
    estimation_rate_hz: float = 30.0
    planning_horizon_s: float = 1.0
    replan_interval_s: float = 0.5
    planner_jacobian_norm: float = 1.0
    integral_gain: float = 0.0
    
    @property
    def r_est(self) -> float:
        """
        Interest rate from recursive state estimation feedback.
        
        r_est = (||F|| - 1) / dt
        
        When ||F|| > 1, each estimation step amplifies existing error.
        """
        dt = 1.0 / self.estimation_rate_hz
        return max(0.0, (self.ekf_jacobian_norm - 1.0) / dt)
    
    @property
    def r_plan(self) -> float:
        """
        Interest rate from planning-horizon coupling.
        
        r_plan = ||J_P|| * H / T_replan
        
        Longer horizons with infrequent replanning amplify perception debt.
        """
        if self.replan_interval_s <= 0:
            return 0.0
        return self.planner_jacobian_norm * self.planning_horizon_s / self.replan_interval_s
    
    @property
    def r_ctrl(self) -> float:
        """
        Interest rate from controller integral feedback.
        
        r_ctrl = K_i
        
        Integral controllers accumulate error corrections that overshoot
        when the underlying perception drift is corrected.
        """
        return max(0.0, self.integral_gain)
    
    @property
    def total_interest_rate(self) -> float:
        """Composite interest rate r(t) = r_est + r_plan + r_ctrl."""
        return self.r_est + self.r_plan + self.r_ctrl
    
    def report(self) -> dict:
        """Return a breakdown of interest rate contributions."""
        return {
            'r_est': self.r_est,
            'r_plan': self.r_plan,
            'r_ctrl': self.r_ctrl,
            'r_total': self.total_interest_rate,
            'dominant_source': max(
                [('estimation', self.r_est), ('planning', self.r_plan), ('control', self.r_ctrl)],
                key=lambda x: x[1]
            )[0],
        }


# Pre-defined pipeline archetypes for common systems

WAREHOUSE_MOBILE_MANIPULATOR = PipelineArchitecture(
    ekf_jacobian_norm=1.003,
    estimation_rate_hz=30.0,
    planning_horizon_s=1.0,
    replan_interval_s=0.5,
    planner_jacobian_norm=0.015,
    integral_gain=0.01,
)

REACTIVE_DRONE = PipelineArchitecture(
    ekf_jacobian_norm=1.001,
    estimation_rate_hz=200.0,
    planning_horizon_s=0.2,
    replan_interval_s=0.05,
    planner_jacobian_norm=0.01,
    integral_gain=0.0,
)

UNDERWATER_ROV = PipelineArchitecture(
    ekf_jacobian_norm=1.008,
    estimation_rate_hz=15.0,
    planning_horizon_s=3.0,
    replan_interval_s=2.0,
    planner_jacobian_norm=0.015,
    integral_gain=0.02,
)

AR_HEADSET = PipelineArchitecture(
    ekf_jacobian_norm=1.002,
    estimation_rate_hz=60.0,
    planning_horizon_s=0.0,  # No planner; direct overlay
    replan_interval_s=1.0,
    planner_jacobian_norm=0.0,
    integral_gain=0.0,
)
