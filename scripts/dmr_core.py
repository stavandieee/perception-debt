"""
Perception Debt: Core DMR Computation

Reusable functions for computing Debt-to-Margin Ratio from
error traces, sensitivity profiles, and safety ceilings.

Dholakia et al. (2026)
"""

import numpy as np
from typing import Tuple, Optional, Dict


def compute_dmr(
    error: np.ndarray,
    dt: float,
    omega: np.ndarray | float,
    d_max: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute perception debt and DMR from an error trace.

    Args:
        error: Array of instantaneous perception errors e(t), shape (N,).
        dt: Timestep duration in seconds.
        omega: Safety sensitivity. Scalar (constant) or array shape (N,).
        d_max: Safety debt ceiling.

    Returns:
        debt: Accumulated perception debt D(t), shape (N,).
        dmr: Debt-to-Margin Ratio D(t)/D_max, shape (N,).
    """
    N = len(error)
    if isinstance(omega, (int, float)):
        omega = np.full(N, omega)

    debt = np.zeros(N)
    for k in range(1, N):
        debt[k] = debt[k - 1] + omega[k] * error[k] * dt
    dmr = debt / d_max
    return debt, dmr


def find_threshold_crossing(
    dmr: np.ndarray,
    times: np.ndarray,
    threshold: float,
) -> Optional[float]:
    """
    Find the first time DMR crosses a threshold.

    Args:
        dmr: DMR array, shape (N,).
        times: Time array, shape (N,).
        threshold: DMR threshold to detect.

    Returns:
        Time of first crossing, or None if never crossed.
    """
    indices = np.where(dmr >= threshold)[0]
    if len(indices) == 0:
        return None
    return float(times[indices[0]])


def summary_table(
    conditions: list,
    error: np.ndarray,
    times: np.ndarray,
    dmr_results: Dict[str, np.ndarray],
) -> str:
    """
    Generate a summary table comparing conditions.

    Args:
        conditions: List of condition name strings.
        error: Shared error trace, shape (N,).
        times: Time array, shape (N,).
        dmr_results: Dict mapping condition name to DMR array.

    Returns:
        Formatted table string.
    """
    header = f"{'Condition':<20} {'Mean e':<10} {'Max e':<10} {'Final DMR':<12} {'t(DMR=0.8)':<12} {'t(DMR=1.0)':<12}"
    sep = "-" * len(header)
    rows = [header, sep]

    for cond in conditions:
        dmr = dmr_results[cond]
        t_08 = find_threshold_crossing(dmr, times, 0.8)
        t_10 = find_threshold_crossing(dmr, times, 1.0)
        row = (
            f"{cond:<20} "
            f"{np.mean(error):<10.4f} "
            f"{np.max(error):<10.4f} "
            f"{dmr[-1]:<12.3f} "
            f"{(f'{t_08:.1f}s' if t_08 else 'never'):<12} "
            f"{(f'{t_10:.1f}s' if t_10 else 'never'):<12}"
        )
        rows.append(row)

    return "\n".join(rows)


def summary_table_with_percentile(
    conditions: list,
    error: np.ndarray,
    times: np.ndarray,
    dmr_results: Dict[str, np.ndarray],
) -> str:
    """
    Summary table with 95th percentile error (for replay experiment).
    """
    header = f"{'Condition':<20} {'Mean e':<10} {'P95 e':<10} {'Final DMR':<12} {'t(DMR=0.8)':<12} {'t(DMR=1.0)':<12}"
    sep = "-" * len(header)
    rows = [header, sep]

    for cond in conditions:
        dmr = dmr_results[cond]
        t_08 = find_threshold_crossing(dmr, times, 0.8)
        t_10 = find_threshold_crossing(dmr, times, 1.0)
        row = (
            f"{cond:<20} "
            f"{np.mean(error):<10.4f} "
            f"{np.percentile(error, 95):<10.4f} "
            f"{dmr[-1]:<12.3f} "
            f"{(f'{t_08:.1f}s' if t_08 else 'never'):<12} "
            f"{(f'{t_10:.1f}s' if t_10 else 'never'):<12}"
        )
        rows.append(row)

    return "\n".join(rows)
