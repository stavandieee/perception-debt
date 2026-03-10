"""Perception Debt: A Safety-Centric Theory of Accumulated Perceptual Error."""

from .perception_debt import PerceptionDebtTracker, proposition1_bound, closed_form_debt
from .interest_rate import PipelineArchitecture
from .metrics import debt_to_margin_ratio, dmr_severity, proposition1_time_bound

__version__ = "0.1.0"
__author__ = "Stavan Dholakia"
