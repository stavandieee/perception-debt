# Perception Debt

**A Safety-Centric Theory of Accumulated Perceptual Error in Embodied AI**

[![Paper](https://img.shields.io/badge/arXiv-2026.XXXXX-b31b1b.svg)](https://arxiv.org/abs/2026.XXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

This repository provides the reference implementation for **Perception Debt**, a formal framework for modeling how individually tolerable perceptual errors accumulate over time, propagate through downstream planning and control dependencies, and compound nonlinearly until embodied systems cross safety-critical thresholds.

## Key Concepts

| Concept | What It Measures |
|---------|-----------------|
| **Perception Debt D(t)** | Time-integrated, safety-weighted state estimation divergence |
| **Debt-to-Margin Ratio (DMR)** | Fraction of safety budget consumed by accumulated perception error |
| **Interest Rate r(t)** | Rate at which existing debt generates additional debt through pipeline feedback |
| **Time to Default** | Estimated time until DMR reaches 1.0 (safety threshold) |

## Core Equation

```
dD/dt = ω(t) · e(t) + r(t) · D(t)
```

Where:
- `e(t)` is instantaneous perception error
- `ω(t) = ω_p(t) · ω_c(t) · ω_e(t)` is the safety sensitivity function (planner Jacobian × controller gain × environmental criticality)
- `r(t) = r_est + r_plan + r_ctrl` is the interest rate from architectural coupling

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/perception-debt.git
cd perception-debt
pip install -r requirements.txt
```

## Quick Start

```python
from src.perception_debt import PerceptionDebtTracker

# Initialize tracker with system parameters
tracker = PerceptionDebtTracker(
    d_max=300.0,           # Safety debt ceiling (cm·s)
    omega_p=1.0,           # Planner sensitivity
    omega_c=1.0,           # Controller sensitivity  
    omega_e=1.0,           # Environmental criticality
    r_est=0.09,            # Estimation feedback interest
    r_plan=0.02,           # Planning horizon interest
    r_ctrl=0.01,           # Controller integral interest
    dt=1/30                # Timestep (30 Hz)
)

# Feed perception errors over time
for t in range(18000):  # 10 minutes at 30 Hz
    error = get_perception_error(t)  # Your perception pipeline
    tracker.update(error)
    
    if tracker.dmr > 0.8:
        print(f"WARNING: DMR = {tracker.dmr:.2f} at t = {tracker.time:.1f}s")
        trigger_relocalization()

# Get full report
report = tracker.report()
print(f"Final DMR: {report['dmr']:.3f}")
print(f"Time to Default: {report['time_to_default']:.1f}s")
print(f"Peak Debt Rate: {report['peak_debt_rate']:.3f} cm·s/s")
```

## Repository Structure

```
perception-debt/
├── src/
│   ├── perception_debt.py       # Core PerceptionDebtTracker class
│   ├── interest_rate.py         # Interest rate from architecture (4 archetypes)
│   ├── safety_sensitivity.py    # Safety sensitivity function components
│   └── metrics.py               # DMR, time-to-default, debt rate
├── examples/
│   ├── synthetic_validation.py  # Paper Section 5: System A vs System B (Table 2, Figure 2)
│   ├── architecture_walkthrough.py  # Concrete VIO→MPC→PID pipeline analysis
│   ├── warehouse_navigation.py  # 8-hour shift DMR analysis with/without relocalization
│   ├── vio_debt_analysis.py     # 4 deployment scenarios: warehouse, ROV, AR, drone
│   └── open_vocab_detection.py  # Detection debt: 94% mAP ≠ 94% world model accuracy
├── figures/
│   ├── paper/                   # Pre-generated paper figures (PNG + PDF)
│   ├── generate_figure1.py      # Systems diagram
│   └── generate_figure2.py      # Debt trajectory comparison
├── tests/
│   └── test_debt_tracker.py     # Unit tests
├── requirements.txt
├── LICENSE
└── README.md
```

## Paper Figures

Pre-generated figures for the paper are in `figures/paper/`:

**Figure 1: Perception-to-Safety Pipeline**
![Figure 1](figures/paper/figure1_systems_diagram.png)
*The safety sensitivity function ω(t) is derived from measurable Jacobians and gains along the perception-planning-control pipeline.*

**Figure 2: Same Perception Error, Divergent Safety Outcomes**
![Figure 2](figures/paper/figure2_debt_trajectories.png)
*Two systems with identical per-frame perception error exhibit 10x difference in time-to-safety-violation due to pipeline coupling alone.*

## Reproducing Paper Results

### Synthetic Validation (Section 7, Table 3, Figure 2)

```bash
python examples/synthetic_validation.py
```

This reproduces the core result: two systems with identical per-frame perception error (1.0 cm) but different pipeline coupling exhibit radically different debt trajectories. System A (uncoupled, r=0) reaches the safety ceiling in 300s. System B (coupled, r=0.12/s) reaches it in ~30s.

### Generate All Figures

```bash
python figures/generate_figure1.py   # Systems diagram (Figure 1)
python figures/generate_figure2.py   # Debt trajectory plot (Figure 2)
```

### Additional Numerical Examples

```bash
# Concrete VIO→MPC→PID architecture walkthrough with interest rate decomposition
python examples/architecture_walkthrough.py

# Full warehouse shift: DMR with and without relocalization
python examples/warehouse_navigation.py

# Four deployment scenarios: warehouse, ROV, AR headset, drone
python examples/vio_debt_analysis.py

# Open-vocabulary detection: 94% mAP ≠ 94% world model accuracy
python examples/open_vocab_detection.py
```

### Run Tests

```bash
python -m pytest tests/ -v
```

## Connecting to Your System

The framework is designed to be system-agnostic. To apply it to your robot:

1. **Characterize your perception error** `e(t)`: Use your existing benchmarking pipeline (ATE for VIO, mAP for detection, etc.) but log per-timestep values rather than summary statistics.

2. **Compute your safety sensitivity** `ω(t)`: 
   - `ω_p`: Planner Jacobian norm (or empirically: perturb perception input, measure output change)
   - `ω_c`: Controller gain (read from your PID/impedance config)
   - `ω_e`: Task-specific consequence severity

3. **Compute your interest rate** `r(t)`:
   - `r_est`: From your EKF/filter's state transition Jacobian
   - `r_plan`: Planning horizon / replanning interval
   - `r_ctrl`: Integral gain (0 if no integral term)

4. **Set your safety ceiling** `D_max`: Derived from your physical safety margins and controller error-absorption capacity.

## Related Work

This framework is part of a broader research program on safety for embodied AI:

- **TRiX** (Dholakia et al., 2025): Neuro-symbolic safety governors for foundation model agents in robotic disassembly. *Nature Machine Intelligence* (submitted).
- **Silent VIO Failure** (Dholakia, 2026): Safety-aware evaluation of visual-inertial odometry via SESR and CSE metrics.
- **OVAC** (Dholakia, 2026): Open-vocabulary aerial perception via student-teacher distillation.

## Citation

```bibtex
@article{dholakia2026perception,
  title={Perception Debt: A Safety-Centric Theory of Accumulated Perceptual Error},
  author={Dholakia, Stavan},
  journal={arXiv preprint arXiv:2026.XXXXX},
  year={2026}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
