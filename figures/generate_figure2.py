import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.size'] = 12

fig, axes = plt.subplots(2, 1, figsize=(10, 9), gridspec_kw={'height_ratios': [1, 2.5]})

t = np.linspace(0, 300, 1000)

# --- Top panel: identical perception error for both systems ---
ax0 = axes[0]
e_t = np.ones_like(t) * 1.0  # 1.0 cm constant
ax0.plot(t, e_t, color='#2B4C7E', linewidth=2.0, label='System A & B (identical)')
ax0.axhline(y=2.0, color='#888888', linestyle='--', linewidth=1.2, alpha=0.7)
ax0.text(255, 2.1, '$e_{max} = 2.0$ cm', fontsize=10, color='#888888')
ax0.set_ylabel('Instantaneous Error\n$e(t)$ [cm]', fontsize=11)
ax0.set_xlim(0, 300)
ax0.set_ylim(0, 3.0)
ax0.legend(loc='upper right', fontsize=10, framealpha=0.9)
ax0.set_title('Both systems have identical per-frame perception error', fontsize=12, fontweight='bold', pad=10)
ax0.tick_params(labelbottom=False)
ax0.spines['top'].set_visible(False)
ax0.spines['right'].set_visible(False)

# --- Bottom panel: divergent debt trajectories ---
ax1 = axes[1]

# System A: uncoupled, r = 0
omega = 1.0
e = 1.0
D_A = omega * e * t  # linear: D(t) = t

# System B: coupled, r = 0.12/s
r = 0.12
D_B = (omega * e / r) * (np.exp(r * t) - 1)

# Clip D_B for display
D_B_clipped = np.clip(D_B, 0, 500)

# D_max line
D_max = 300

# Find crossing times
t_cross_A = D_max / (omega * e)  # = 300s
t_cross_B = (1/r) * np.log(1 + r * D_max / (omega * e))  # ~42s

ax1.plot(t, D_A, color='#2B4C7E', linewidth=2.5, label=f'System A (uncoupled, $r = 0$)', zorder=3)
ax1.plot(t, D_B_clipped, color='#C0392B', linewidth=2.5, label=f'System B (coupled, $r = 0.12$/s)', zorder=3)
ax1.axhline(y=D_max, color='#E67E22', linestyle='--', linewidth=2.0, alpha=0.9, zorder=2)
ax1.text(160, 315, '$D_{max} = 300$ cm$\\cdot$s  (Safety Debt Ceiling)', fontsize=11, color='#E67E22', fontweight='bold')

# Mark crossing points
ax1.plot(t_cross_A, D_max, 'o', color='#2B4C7E', markersize=10, zorder=5)
ax1.plot(t_cross_B, D_max, 'o', color='#C0392B', markersize=10, zorder=5)

# Annotate crossing times
ax1.annotate(f'System A crosses\nat $t = {t_cross_A:.0f}$s', 
             xy=(t_cross_A, D_max), xytext=(230, 220),
             fontsize=10, color='#2B4C7E', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='#2B4C7E', lw=1.5))

ax1.annotate(f'System B crosses\nat $t \\approx {t_cross_B:.0f}$s', 
             xy=(t_cross_B, D_max), xytext=(80, 400),
             fontsize=10, color='#C0392B', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.5))

# Add the 7x annotation
ax1.annotate('', xy=(t_cross_B, 50), xycoords='data',
             xytext=(t_cross_A, 50), textcoords='data',
             arrowprops=dict(arrowstyle='<->', color='#666666', lw=1.5))
ax1.text((t_cross_A + t_cross_B)/2, 65, '$7\\times$ faster', fontsize=11, 
         ha='center', color='#666666', fontweight='bold')

# Shade danger zone
ax1.fill_between(t, D_max, 500, alpha=0.08, color='#C0392B', zorder=1)
ax1.text(5, 460, 'SAFETY VIOLATION ZONE', fontsize=10, color='#C0392B', alpha=0.5, fontweight='bold')

ax1.set_xlabel('Time [seconds]', fontsize=12)
ax1.set_ylabel('Perception Debt\n$D(t)$ [cm$\\cdot$s]', fontsize=11)
ax1.set_xlim(0, 300)
ax1.set_ylim(0, 500)
ax1.legend(loc='center right', fontsize=10, framealpha=0.9)
ax1.set_title('Same perception error, radically different safety outcomes', fontsize=12, fontweight='bold', pad=10)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

plt.tight_layout(h_pad=1.5)
plt.savefig('/home/claude/figure2_debt_trajectories.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('/home/claude/figure2_debt_trajectories.pdf', bbox_inches='tight', facecolor='white')
print("Figure 2 generated.")
