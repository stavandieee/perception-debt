"""
Tests for Perception Debt framework.

Validates:
- Debt accumulation matches analytical solutions
- Proposition 1 time bounds
- DMR computation
- Interest rate effects
- Debt servicing
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.perception_debt import PerceptionDebtTracker, proposition1_bound, closed_form_debt
from src.interest_rate import PipelineArchitecture, WAREHOUSE_MOBILE_MANIPULATOR
from src.metrics import debt_to_margin_ratio, dmr_severity, proposition1_time_bound


class TestPerceptionDebtTracker:
    """Tests for the core PerceptionDebtTracker."""
    
    def test_linear_accumulation(self):
        """With r=0, debt grows linearly: D(t) = omega * e * t."""
        tracker = PerceptionDebtTracker(d_max=1000, omega_p=1.0, dt=1.0)
        for _ in range(100):
            tracker.update(1.0)
        # D(100) should be approximately 100
        assert abs(tracker.debt - 100.0) < 0.1
    
    def test_exponential_accumulation(self):
        """With r>0, debt grows exponentially."""
        r = 0.1
        tracker = PerceptionDebtTracker(d_max=10000, omega_p=1.0, r_est=r, dt=1.0)
        for _ in range(50):
            tracker.update(1.0)
        
        # Compare to analytical: D(t) = (1/r)(e^(rt) - 1)
        expected = (1.0 / r) * (np.exp(r * 50) - 1)
        # Euler integration at dt=1.0 diverges from continuous analytical solution.
        # At higher rates (30 Hz), the match is much tighter. Allow 25% for this
        # coarse-dt test; the key property is that debt grows faster than linear.
        assert abs(tracker.debt - expected) / expected < 0.25
        # Verify superlinear: debt should exceed linear projection
        linear_debt = 1.0 * 50  # omega * e * t
        assert tracker.debt > linear_debt * 2
    
    def test_zero_error_no_debt(self):
        """Zero perception error produces zero debt."""
        tracker = PerceptionDebtTracker(d_max=100, omega_p=1.0, dt=0.1)
        for _ in range(1000):
            tracker.update(0.0)
        assert tracker.debt == 0.0
    
    def test_dmr_computation(self):
        """DMR = D(t) / D_max."""
        tracker = PerceptionDebtTracker(d_max=100, omega_p=1.0, dt=1.0)
        for _ in range(50):
            tracker.update(1.0)
        assert abs(tracker.dmr - 0.5) < 0.01
    
    def test_default_detection(self):
        """System detects when debt exceeds D_max."""
        tracker = PerceptionDebtTracker(d_max=10, omega_p=1.0, dt=1.0)
        for _ in range(20):
            tracker.update(1.0)
        assert tracker.in_default is True
        assert tracker.report()['default_time'] is not None
    
    def test_debt_servicing(self):
        """Debt service reduces accumulated debt."""
        tracker = PerceptionDebtTracker(d_max=1000, omega_p=1.0, dt=1.0)
        for _ in range(100):
            tracker.update(1.0)
        
        debt_before = tracker.debt
        tracker.service_debt(50.0)
        assert abs(tracker.debt - (debt_before - 50.0)) < 0.01
    
    def test_service_clamp(self):
        """Cannot service more debt than exists."""
        tracker = PerceptionDebtTracker(d_max=1000, omega_p=1.0, dt=1.0)
        for _ in range(10):
            tracker.update(1.0)
        tracker.service_debt(99999)
        assert tracker.debt == 0.0
    
    def test_negative_error_rejected(self):
        """Negative perception errors raise ValueError."""
        tracker = PerceptionDebtTracker(d_max=100)
        with pytest.raises(ValueError):
            tracker.update(-1.0)
    
    def test_sensitivity_override(self):
        """Per-step sensitivity overrides work."""
        tracker = PerceptionDebtTracker(d_max=1000, omega_p=1.0, omega_c=1.0, omega_e=1.0, dt=1.0)
        tracker.update(1.0, omega_p=5.0)
        # omega = 5 * 1 * 1 = 5, debt = 5 * 1 * 1 = 5
        assert abs(tracker.debt - 5.0) < 0.01
    
    def test_reset(self):
        """Reset clears all state."""
        tracker = PerceptionDebtTracker(d_max=100, omega_p=1.0, dt=1.0)
        for _ in range(50):
            tracker.update(1.0)
        tracker.reset()
        assert tracker.debt == 0.0
        assert tracker.time == 0.0
        assert tracker.dmr == 0.0
    
    def test_history_arrays(self):
        """History arrays have correct length and keys."""
        tracker = PerceptionDebtTracker(d_max=100, omega_p=1.0, dt=1.0)
        for _ in range(10):
            tracker.update(1.0)
        hist = tracker.get_history_arrays()
        assert len(hist['time']) == 10
        assert len(hist['debt']) == 10
        assert len(hist['dmr']) == 10


class TestProposition1:
    """Tests for Proposition 1 time bound."""
    
    def test_basic_bound(self):
        """T* = D_max / (omega_min * epsilon)."""
        T_star = proposition1_bound(d_max=300, omega_min=1.0, epsilon=0.5)
        assert abs(T_star - 600.0) < 0.01
    
    def test_with_gamma(self):
        """T* = D_max / (omega_min * epsilon * gamma)."""
        T_star = proposition1_bound(d_max=300, omega_min=1.0, epsilon=0.5, gamma=0.5)
        assert abs(T_star - 1200.0) < 0.01
    
    def test_simulation_validates_bound(self):
        """Simulated debt crosses D_max before T*."""
        d_max = 300.0
        omega = 1.0
        e = 0.5
        T_star = proposition1_bound(d_max, omega, e)
        
        tracker = PerceptionDebtTracker(d_max=d_max, omega_p=omega, dt=1.0)
        for _ in range(int(T_star) + 10):
            tracker.update(e)
        
        assert tracker.in_default is True
        assert tracker.report()['default_time'] <= T_star + 2.0  # +2 for discretization


class TestClosedFormDebt:
    """Tests for analytical debt solutions."""
    
    def test_linear_case(self):
        """r=0 gives linear growth."""
        t = np.array([0, 10, 20, 50, 100])
        D = closed_form_debt(t, omega=1.0, e=2.0, r=0.0)
        np.testing.assert_allclose(D, [0, 20, 40, 100, 200])
    
    def test_exponential_case(self):
        """r>0 gives exponential growth."""
        t = np.array([0.0, 10.0])
        D = closed_form_debt(t, omega=1.0, e=1.0, r=0.1)
        expected = (1.0 / 0.1) * (np.exp(0.1 * t) - 1)
        np.testing.assert_allclose(D, expected, rtol=1e-10)


class TestInterestRate:
    """Tests for interest rate computation from architecture."""
    
    def test_uncoupled_system(self):
        """Uncoupled system has r = 0."""
        arch = PipelineArchitecture(
            ekf_jacobian_norm=1.0,
            planning_horizon_s=0.0,
            integral_gain=0.0,
        )
        assert arch.total_interest_rate == 0.0
    
    def test_warehouse_archetype(self):
        """Warehouse archetype has expected interest rate."""
        arch = WAREHOUSE_MOBILE_MANIPULATOR
        assert arch.total_interest_rate > 0.1
        assert arch.r_est > 0
        assert arch.r_plan > 0
        assert arch.r_ctrl > 0
    
    def test_report(self):
        """Report includes all components."""
        arch = WAREHOUSE_MOBILE_MANIPULATOR
        r = arch.report()
        assert 'r_est' in r
        assert 'r_plan' in r
        assert 'r_ctrl' in r
        assert 'r_total' in r
        assert 'dominant_source' in r


class TestMetrics:
    """Tests for standalone metric functions."""
    
    def test_dmr(self):
        assert debt_to_margin_ratio(150, 300) == 0.5
        assert debt_to_margin_ratio(300, 300) == 1.0
        assert debt_to_margin_ratio(0, 300) == 0.0
    
    def test_dmr_severity(self):
        assert dmr_severity(0.3) == "NOMINAL"
        assert dmr_severity(0.6) == "ELEVATED"
        assert dmr_severity(0.9) == "CRITICAL"
        assert dmr_severity(1.5) == "VIOLATION"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
