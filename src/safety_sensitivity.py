"""
Safety Sensitivity Function Components

Computes omega(t) = omega_p(t) * omega_c(t) * omega_e(t)

Each component is derived from measurable system properties,
not assumed or tuned.

Reference: Dholakia (2026), Section 3.4
"""

import numpy as np


def planner_sensitivity_from_clearance(
    clearance: float,
    robot_width: float,
    max_sensitivity: float = 10.0,
) -> float:
    """
    Estimate planner sensitivity from obstacle clearance.
    
    In constrained environments, the planner's output is highly
    sensitive to perception error because small state changes can
    flip trajectory feasibility. In open environments, the planner
    is insensitive because many trajectories are equally valid.
    
    Args:
        clearance: Minimum distance to nearest obstacle (meters).
        robot_width: Robot footprint width (meters).
        max_sensitivity: Cap on sensitivity to prevent singularity.
    
    Returns:
        omega_p: Planner sensitivity estimate.
    """
    available = clearance - robot_width / 2
    if available <= 0:
        return max_sensitivity
    # Sensitivity scales inversely with available margin
    return min(max_sensitivity, 1.0 / available)


def controller_sensitivity_pd(kp: float) -> float:
    """
    Controller sensitivity for a PD position controller.
    
    A 1 cm perception error produces kp Newtons of corrective force.
    
    Args:
        kp: Proportional gain (N/m or equivalent).
    
    Returns:
        omega_c: Controller sensitivity.
    """
    return abs(kp)


def controller_sensitivity_impedance(stiffness: float) -> float:
    """
    Controller sensitivity for an impedance controller.
    
    Args:
        stiffness: Cartesian stiffness (N/m).
    
    Returns:
        omega_c: Controller sensitivity.
    """
    return abs(stiffness)


def environmental_criticality_hri(
    distance_to_human: float,
    robot_mass_kg: float,
    robot_velocity_ms: float,
    force_limit_n: float = 150.0,
) -> float:
    """
    Environmental criticality for human-robot interaction.
    
    Based on ISO/TS 15066 transient contact force limits.
    Criticality increases as the robot approaches a human
    and as kinetic energy increases.
    
    Args:
        distance_to_human: Distance to nearest human (meters).
        robot_mass_kg: Effective robot mass at contact point.
        robot_velocity_ms: Current end-effector velocity (m/s).
        force_limit_n: ISO/TS 15066 force limit for body region.
    
    Returns:
        omega_e: Environmental criticality.
    """
    if distance_to_human <= 0:
        return 10.0  # Capped maximum
    
    kinetic_energy = 0.5 * robot_mass_kg * robot_velocity_ms ** 2
    # Criticality: ratio of potential impact force to allowable limit
    # Using simplified impact model: F = sqrt(2 * K * E) where K is contact stiffness
    # Approximation: criticality scales with KE and inversely with distance
    return min(10.0, (kinetic_energy / force_limit_n) / distance_to_human)


def environmental_criticality_navigation(
    velocity_ms: float,
    robot_mass_kg: float,
    obstacle_fragility: float = 1.0,
) -> float:
    """
    Environmental criticality for navigation (collision energy).
    
    Args:
        velocity_ms: Current robot velocity (m/s).
        robot_mass_kg: Robot mass (kg).
        obstacle_fragility: Multiplier for fragile environments (default 1.0).
    
    Returns:
        omega_e: Environmental criticality.
    """
    kinetic_energy = 0.5 * robot_mass_kg * velocity_ms ** 2
    return kinetic_energy * obstacle_fragility


def composite_sensitivity(omega_p: float, omega_c: float, omega_e: float) -> float:
    """
    Composite safety sensitivity function.
    
    omega(t) = omega_p(t) * omega_c(t) * omega_e(t)
    
    Returns:
        omega: Composite safety sensitivity.
    """
    return omega_p * omega_c * omega_e
