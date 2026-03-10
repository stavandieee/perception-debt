import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'

fig, ax = plt.subplots(1, 1, figsize=(14, 5.5))
ax.set_xlim(-0.5, 14.5)
ax.set_ylim(-2.0, 4.5)
ax.axis('off')

# Color palette
colors = {
    'perception': '#2B4C7E',
    'planner': '#3E7CB1', 
    'controller': '#5DA5DA',
    'environment': '#C0392B',
    'feedback': '#888888',
    'debt': '#E67E22',
}

# Box positions: x_center, y_center, width, height
boxes = [
    (1.5, 2.0, 2.2, 1.6, 'Perception\nModule', colors['perception'], '$\\hat{x}(t)$'),
    (5.0, 2.0, 2.2, 1.6, 'Planner', colors['planner'], '$a(t) = P(\\hat{x})$'),
    (8.5, 2.0, 2.2, 1.6, 'Controller', colors['controller'], '$u(t) = K(a)$'),
    (12.0, 2.0, 2.2, 1.6, 'Environment\n& Safety', colors['environment'], 'consequence'),
]

for (cx, cy, w, h, label, color, sublabel) in boxes:
    box = FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                          boxstyle="round,pad=0.15", 
                          facecolor=color, edgecolor='white',
                          alpha=0.9, linewidth=2, zorder=3)
    ax.add_patch(box)
    ax.text(cx, cy + 0.2, label, ha='center', va='center', fontsize=11,
            fontweight='bold', color='white', zorder=4)
    ax.text(cx, cy - 0.45, sublabel, ha='center', va='center', fontsize=9,
            color='#DDDDDD', style='italic', zorder=4)

# Forward arrows between boxes
arrow_props = dict(arrowstyle='->', color='#333333', lw=2.0, 
                   connectionstyle='arc3,rad=0')

# Perception -> Planner
ax.annotate('', xy=(3.9, 2.0), xytext=(2.7, 2.0),
            arrowprops=arrow_props, zorder=2)
# Planner -> Controller  
ax.annotate('', xy=(7.3, 2.0), xytext=(6.2, 2.0),
            arrowprops=arrow_props, zorder=2)
# Controller -> Environment
ax.annotate('', xy=(10.8, 2.0), xytext=(9.7, 2.0),
            arrowprops=arrow_props, zorder=2)

# Sensitivity labels on arrows
ax.text(3.3, 2.55, '$\\omega_p(t) = \\|J_P\\|$', ha='center', fontsize=10,
        color=colors['planner'], fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=colors['planner'], alpha=0.9))

ax.text(6.75, 2.55, '$\\omega_c(t) = K_c$', ha='center', fontsize=10,
        color=colors['controller'], fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=colors['controller'], alpha=0.9))

ax.text(10.25, 2.55, '$\\omega_e(t)$', ha='center', fontsize=10,
        color=colors['environment'], fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=colors['environment'], alpha=0.9))

# Error amplification indicators below the pipeline
ax.text(1.5, -0.2, '$e(t)$\nperception\nerror', ha='center', fontsize=9, color=colors['perception'],
        fontweight='bold')
ax.text(5.0, -0.2, '$\\omega_p \\cdot e(t)$\namplified by\nplanner sensitivity', ha='center', fontsize=9, 
        color=colors['planner'], fontweight='bold')
ax.text(8.5, -0.2, '$\\omega_p \\cdot \\omega_c \\cdot e(t)$\nfurther amplified\nby controller gain', ha='center', fontsize=9, 
        color=colors['controller'], fontweight='bold')
ax.text(12.0, -0.2, '$\\omega_p \\cdot \\omega_c \\cdot \\omega_e \\cdot e(t)$\nsafety-weighted\nconsequence', ha='center', fontsize=9, 
        color=colors['environment'], fontweight='bold')

# Vertical dashed lines from boxes to error labels
for x in [1.5, 5.0, 8.5, 12.0]:
    ax.plot([x, x], [1.2, 0.35], '--', color='#AAAAAA', linewidth=1.0, zorder=1)

# Growing error bar visualization
bar_heights = [0.3, 0.6, 1.0, 1.5]
bar_colors = [colors['perception'], colors['planner'], colors['controller'], colors['environment']]
bar_xs = [1.5, 5.0, 8.5, 12.0]
bar_width = 0.4
for x, h, c in zip(bar_xs, bar_heights, bar_colors):
    ax.bar(x, h, width=bar_width, bottom=-1.5, color=c, alpha=0.3, edgecolor=c, linewidth=1.5, zorder=2)

# Feedback loop (recursive estimation)
ax.annotate('', xy=(0.6, 1.2), xytext=(2.4, 1.2),
            arrowprops=dict(arrowstyle='->', color=colors['feedback'], lw=1.5,
                           connectionstyle='arc3,rad=-0.5'), zorder=2)
ax.text(1.5, 0.55, 'recursive feedback\n$r_{est}$: interest on debt', ha='center', fontsize=8,
        color=colors['feedback'], style='italic')

# Top: Debt accumulation label
ax.text(7.0, 4.0, 
        '$\\omega(t) = \\omega_p(t) \\cdot \\omega_c(t) \\cdot \\omega_e(t)$   '
        '$\\longrightarrow$   '  
        '$D(T) = \\int_0^T \\omega(t) \\cdot e(t)\\, dt$',
        ha='center', fontsize=12, fontweight='bold', color=colors['debt'],
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#FFF8F0', edgecolor=colors['debt'], linewidth=2))

# Input arrow
ax.annotate('', xy=(0.3, 2.0), xytext=(-0.3, 2.0),
            arrowprops=dict(arrowstyle='->', color='#333333', lw=2.0), zorder=2)
ax.text(-0.3, 2.5, 'sensors\n$z(t)$', ha='center', fontsize=9, color='#666666')

plt.tight_layout()
plt.savefig('/home/claude/figure1_systems_diagram.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('/home/claude/figure1_systems_diagram.pdf', bbox_inches='tight', facecolor='white')
print("Figure 1 generated.")
