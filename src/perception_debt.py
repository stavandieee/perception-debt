"""
Perception Debt: Core Tracker

Reference implementation for the Perception Debt framework.
See: Dholakia (2026), "Perception Debt: A Safety-Centric Theory of
Accumulated Perceptual Error"

Usage:
    tracker = PerceptionDebtTracker(d_max=300.0, r_est=0.09)
    for each timestep:
        tracker.update(perception_error, omega_p, omega_c, omega_e)
    report = tracker.report()
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict


@dataclass
class DebtSnapshot:
    """Single timestep record of perception debt state."""
    time: float
    error: float
    omega: float
    debt: float
    debt_rate: float
    dmr: float
    interest_contribution: float


class PerceptionDebtTracker:
    """
    Tracks perception debt accumulation over time.
    
    Implements the perception debt ODE:
        dD/dt = omega(t) * e(t) + r(t) * D(t)
    
    where:
        - e(t) is instantaneous perception error
        - omega(t) = omega_p * omega_c * omega_e is safety sensitivity
        - r(t) is the interest rate from pipeline coupling
        - D(t) is accumulated perception debt
    
    Args:
        d_max: Safety debt ceiling. Maximum tolerable accumulated debt.
        omega_p: Planner sensitivity (default). Can be overridden per-step.
        omega_c: Controller sensitivity (default). Can be overridden per-step.
        omega_e: Environmental criticality (default). Can be overridden per-step.
        r_est: Interest rate from recursive state estimation feedback.
        r_plan: Interest rate from planning-horizon coupling.
        r_ctrl: Interest rate from controller integral feedback.
        dt: Timestep duration in seconds.
    """
    
    def __init__(
        self,
        d_max: float = 300.0,
        omega_p: float = 1.0,
        omega_c: float = 1.0,
        omega_e: float = 1.0,
        r_est: float = 0.0,
        r_plan: float = 0.0,
        r_ctrl: float = 0.0,
        dt: float = 1.0 / 30.0,
    ):
        self.d_max = d_max
        self.default_omega_p = omega_p
        self.default_omega_c = omega_c
        self.default_omega_e = omega_e
        self.r_est = r_est
        self.r_plan = r_plan
        self.r_ctrl = r_ctrl
        self.dt = dt
        
        # State
        self._debt = 0.0
        self._time = 0.0
        self._step = 0
        self._history: List[DebtSnapshot] = []
        
        # Running statistics
        self._peak_debt = 0.0
        self._peak_dmr = 0.0
        self._peak_debt_rate = 0.0
        self._total_error = 0.0
        self._default_crossed = False
        self._default_time: Optional[float] = None
    
    @property
    def interest_rate(self) -> float:
        """Composite interest rate from all architectural sources."""
        return self.r_est + self.r_plan + self.r_ctrl
    
    @property
    def debt(self) -> float:
        """Current perception debt D(t)."""
        return self._debt
    
    @property
    def dmr(self) -> float:
        """Current Debt-to-Margin Ratio."""
        return self._debt / self.d_max if self.d_max > 0 else float('inf')
    
    @property
    def time(self) -> float:
        """Current elapsed time in seconds."""
        return self._time
    
    @property
    def in_default(self) -> bool:
        """Whether the system has crossed the debt default boundary."""
        return self._default_crossed
    
    def update(
        self,
        error: float,
        omega_p: Optional[float] = None,
        omega_c: Optional[float] = None,
        omega_e: Optional[float] = None,
    ) -> DebtSnapshot:
        """
        Process one timestep of perception error.
        
        Args:
            error: Instantaneous perception error e(t). Must be >= 0.
            omega_p: Planner sensitivity at this timestep (optional override).
            omega_c: Controller sensitivity at this timestep (optional override).
            omega_e: Environmental criticality at this timestep (optional override).
        
        Returns:
            DebtSnapshot with current state.
        """
        if error < 0:
            raise ValueError(f"Perception error must be non-negative, got {error}")
        
        # Compute safety sensitivity
        wp = omega_p if omega_p is not None else self.default_omega_p
        wc = omega_c if omega_c is not None else self.default_omega_c
        we = omega_e if omega_e is not None else self.default_omega_e
        omega = wp * wc * we
        
        # Compute debt dynamics: dD/dt = omega * e + r * D
        r = self.interest_rate
        new_debt = omega * error  # New debt from current error
        interest = r * self._debt  # Interest on existing debt
        debt_rate = new_debt + interest
        
        # Euler integration
        self._debt += debt_rate * self.dt
        self._time += self.dt
        self._step += 1
        self._total_error += error
        
        # Track peaks
        self._peak_debt = max(self._peak_debt, self._debt)
        self._peak_dmr = max(self._peak_dmr, self.dmr)
        self._peak_debt_rate = max(self._peak_debt_rate, debt_rate)
        
        # Check for default
        if not self._default_crossed and self._debt >= self.d_max:
            self._default_crossed = True
            self._default_time = self._time
        
        snapshot = DebtSnapshot(
            time=self._time,
            error=error,
            omega=omega,
            debt=self._debt,
            debt_rate=debt_rate,
            dmr=self.dmr,
            interest_contribution=interest,
        )
        self._history.append(snapshot)
        return snapshot
    
    def time_to_default(self) -> float:
        """
        Estimate time until DMR reaches 1.0 based on current state.
        
        Uses the closed-form solution of the debt ODE:
            t_d = (1/r) * ln(1 + r * D_max / (omega_bar * e_bar)) - t_current
        
        For r ≈ 0, falls back to linear estimate:
            t_d = (D_max - D(t)) / (omega_bar * e_bar)
        
        Returns:
            Estimated seconds until default. float('inf') if debt is decreasing.
        """
        if self._default_crossed:
            return 0.0
        
        if len(self._history) < 2:
            return float('inf')
        
        # Use recent debt rate
        recent = self._history[-min(30, len(self._history)):]
        avg_debt_rate = np.mean([s.debt_rate for s in recent])
        
        if avg_debt_rate <= 0:
            return float('inf')
        
        remaining = self.d_max - self._debt
        if remaining <= 0:
            return 0.0
        
        r = self.interest_rate
        if abs(r) < 1e-10:
            # Linear case
            return remaining / avg_debt_rate
        else:
            # Exponential case: solve D_max = D(t) * e^(r * t_d) + (rate/r)(e^(r*t_d) - 1)
            # Simplified estimate using current rate
            avg_new_debt = np.mean([s.omega * s.error for s in recent])
            if avg_new_debt <= 0:
                return float('inf')
            t_total = (1.0 / r) * np.log(1 + r * self.d_max / avg_new_debt)
            return max(0, t_total - self._time)
    
    def service_debt(self, reduction: float):
        """
        Reduce accumulated debt (e.g., after relocalization).
        
        Args:
            reduction: Amount of debt to reduce. Clamped to [0, current debt].
        """
        reduction = max(0, min(reduction, self._debt))
        self._debt -= reduction
    
    def reset(self):
        """Reset tracker to initial state (e.g., after full relocalization)."""
        self._debt = 0.0
        self._time = 0.0
        self._step = 0
        self._history.clear()
        self._peak_debt = 0.0
        self._peak_dmr = 0.0
        self._peak_debt_rate = 0.0
        self._total_error = 0.0
        self._default_crossed = False
        self._default_time = None
    
    def report(self) -> Dict:
        """
        Generate a full perception debt report.
        
        Returns:
            Dictionary with all tracked quantities.
        """
        n = len(self._history)
        return {
            'time': self._time,
            'steps': self._step,
            'debt': self._debt,
            'dmr': self.dmr,
            'peak_debt': self._peak_debt,
            'peak_dmr': self._peak_dmr,
            'peak_debt_rate': self._peak_debt_rate,
            'mean_error': self._total_error / n if n > 0 else 0.0,
            'interest_rate': self.interest_rate,
            'time_to_default': self.time_to_default(),
            'in_default': self._default_crossed,
            'default_time': self._default_time,
            'd_max': self.d_max,
        }
    
    def get_history_arrays(self) -> Dict[str, np.ndarray]:
        """Return history as numpy arrays for plotting."""
        if not self._history:
            return {}
        return {
            'time': np.array([s.time for s in self._history]),
            'error': np.array([s.error for s in self._history]),
            'omega': np.array([s.omega for s in self._history]),
            'debt': np.array([s.debt for s in self._history]),
            'debt_rate': np.array([s.debt_rate for s in self._history]),
            'dmr': np.array([s.dmr for s in self._history]),
            'interest': np.array([s.interest_contribution for s in self._history]),
        }


def proposition1_bound(d_max: float, omega_min: float, epsilon: float, gamma: float = 1.0) -> float:
    """
    Compute the time bound from Proposition 1.
    
    Any system with persistent error >= epsilon over fraction gamma of
    the operating horizon, with safety sensitivity >= omega_min,
    will exceed D_max by time T*.
    
    Args:
        d_max: Safety debt ceiling.
        omega_min: Minimum safety sensitivity.
        epsilon: Lower bound on perception error.
        gamma: Fraction of time with active error (default 1.0).
    
    Returns:
        T*: Upper bound on time to safety violation.
    """
    if omega_min <= 0 or epsilon <= 0 or gamma <= 0:
        return float('inf')
    return d_max / (omega_min * epsilon * gamma)


def closed_form_debt(t: np.ndarray, omega: float, e: float, r: float) -> np.ndarray:
    """
    Closed-form solution for constant omega, e, r.
    
    D(t) = (omega * e / r) * (exp(r*t) - 1)  for r > 0
    D(t) = omega * e * t                       for r = 0
    
    Args:
        t: Time array.
        omega: Constant safety sensitivity.
        e: Constant perception error.
        r: Constant interest rate.
    
    Returns:
        Perception debt array D(t).
    """
    if abs(r) < 1e-12:
        return omega * e * t
    return (omega * e / r) * (np.exp(r * t) - 1)
