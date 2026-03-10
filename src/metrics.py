"""
Perception Debt Metrics

Runtime-monitorable safety metrics derived from the Perception Debt framework.

Reference: Dholakia (2026), Section 5
"""

import numpy as np
from typing import Optional


def debt_to_margin_ratio(debt: float, d_max: float) -> float:
    """
    Debt-to-Margin Ratio (DMR).
    
    The fraction of the system's safety budget consumed by
    accumulated perception error.
    
    DMR(t) = D(t) / D_max
    
    Interpretation:
        DMR < 0.5:  Nominal operation
        0.5-0.8:    Heightened monitoring
        0.8-1.0:    Critical zone, reduce tempo
        >= 1.0:     Safety threshold exceeded
    
    Args:
        debt: Current perception debt D(t).
        d_max: Safety debt ceiling D_max.
    
    Returns:
        DMR value (dimensionless).
    """
    if d_max <= 0:
        return float('inf')
    return debt / d_max


def dmr_severity(dmr: float) -> str:
    """Human-readable severity classification from DMR value."""
    if dmr < 0.5:
        return "NOMINAL"
    elif dmr < 0.8:
        return "ELEVATED"
    elif dmr < 1.0:
        return "CRITICAL"
    else:
        return "VIOLATION"


def time_to_default_linear(
    current_debt: float,
    d_max: float,
    debt_rate: float,
) -> float:
    """
    Estimated time to default assuming linear debt growth.
    
    t_d = (D_max - D(t)) / (dD/dt)
    
    Args:
        current_debt: Current perception debt.
        d_max: Safety debt ceiling.
        debt_rate: Current rate of debt accumulation (dD/dt).
    
    Returns:
        Estimated seconds until default. inf if debt is not growing.
    """
    remaining = d_max - current_debt
    if remaining <= 0:
        return 0.0
    if debt_rate <= 0:
        return float('inf')
    return remaining / debt_rate


def time_to_default_exponential(
    current_debt: float,
    d_max: float,
    omega_e_bar: float,
    r: float,
    current_time: float = 0.0,
) -> float:
    """
    Estimated time to default with exponential debt growth.
    
    From closed-form solution:
        t_d = (1/r) * ln(1 + r * D_max / (omega_bar * e_bar)) - t_current
    
    Args:
        current_debt: Current perception debt.
        d_max: Safety debt ceiling.
        omega_e_bar: Average omega * e product.
        r: Interest rate.
        current_time: Current elapsed time.
    
    Returns:
        Estimated seconds until default.
    """
    if current_debt >= d_max:
        return 0.0
    if omega_e_bar <= 0:
        return float('inf')
    if abs(r) < 1e-12:
        return time_to_default_linear(current_debt, d_max, omega_e_bar)
    
    t_total = (1.0 / r) * np.log(1.0 + r * d_max / omega_e_bar)
    return max(0.0, t_total - current_time)


def proposition1_time_bound(
    d_max: float,
    omega_min: float,
    epsilon: float,
    gamma: float = 1.0,
) -> float:
    """
    Proposition 1 time bound.
    
    Any system with persistent error >= epsilon, safety sensitivity
    >= omega_min for fraction gamma of the horizon, will exceed
    D_max by time:
    
        T* <= D_max / (omega_min * epsilon * gamma)
    
    Args:
        d_max: Safety debt ceiling.
        omega_min: Minimum safety sensitivity.
        epsilon: Minimum persistent perception error.
        gamma: Fraction of time with active error.
    
    Returns:
        T*: Upper bound on time to safety violation (seconds).
    """
    denominator = omega_min * epsilon * gamma
    if denominator <= 0:
        return float('inf')
    return d_max / denominator
