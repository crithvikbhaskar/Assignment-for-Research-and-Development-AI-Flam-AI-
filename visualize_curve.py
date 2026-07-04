import sys
sys.stdout.reconfigure(encoding='utf-8')

"""Visualize the fitted curve against the data points."""

import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─── Load data ──────────────────────────────────────────────────────
data = []
with open(r'g:\Flam Ai\xy_data.csv', 'r') as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        if row and len(row) == 2:
            data.append((float(row[0]), float(row[1])))

data = np.array(data)
x_data, y_data = data[:, 0], data[:, 1]

# ─── Best-fit parameters ───────────────────────────────────────────
theta = np.deg2rad(30.0)  # 30 degrees
M = 0.03
X = 55.0

# ─── Generate curve ────────────────────────────────────────────────
t = np.linspace(6, 60, 5000)
cos_t = np.cos(theta)
sin_t = np.sin(theta)
exp_term = np.exp(M * np.abs(t))
sin_03t = np.sin(0.3 * t)

x_curve = t * cos_t - exp_term * sin_03t * sin_t + X
y_curve = 42.0 + t * sin_t + exp_term * sin_03t * cos_t

# ─── Plot ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Plot 1: Overlay
ax1 = axes[0]
ax1.scatter(x_data, y_data, c='#FF6B6B', s=5, alpha=0.5, label='Data Points (xy_data.csv)', zorder=2)
ax1.plot(x_curve, y_curve, c='#4ECDC4', linewidth=1.5, label='Fitted Curve', zorder=3)
ax1.set_xlabel('x', fontsize=12)
ax1.set_ylabel('y', fontsize=12)
ax1.set_title('Fitted Parametric Curve vs Data Points', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# Plot 2: Residuals
cos_theta = np.cos(theta)
sin_theta = np.sin(theta)
dx = x_data - X
dy = y_data - 42.0
t_recovered = dx * cos_theta + dy * sin_theta
B_recovered = -dx * sin_theta + dy * cos_theta
B_expected = np.exp(M * np.abs(t_recovered)) * np.sin(0.3 * t_recovered)
residuals = B_recovered - B_expected

ax2 = axes[1]
ax2.scatter(t_recovered, residuals, c='#45B7D1', s=5, alpha=0.5)
ax2.axhline(y=0, color='#FF6B6B', linewidth=1, linestyle='--')
ax2.set_xlabel('t (recovered)', fontsize=12)
ax2.set_ylabel('Residual (B_recovered - B_expected)', fontsize=12)
ax2.set_title(f'Residuals (RMS = {np.sqrt(np.mean(residuals**2)):.2e})', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r'g:\Flam Ai\curve_fit_results.png', dpi=150, bbox_inches='tight')
print("Saved: curve_fit_results.png")

# ─── Plot 3: Just the curve colored by t ───────────────────────────
fig2, ax3 = plt.subplots(1, 1, figsize=(10, 7))
scatter = ax3.scatter(x_curve, y_curve, c=t, cmap='viridis', s=2, zorder=3)
ax3.scatter(x_data, y_data, c='red', s=3, alpha=0.15, label='Data', zorder=2)
plt.colorbar(scatter, label='t parameter')
ax3.set_xlabel('x', fontsize=12)
ax3.set_ylabel('y', fontsize=12)
ax3.set_title('Parametric Curve colored by t\ntheta=30deg, M=0.03, X=55', fontsize=14, fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'g:\Flam Ai\curve_colored_by_t.png', dpi=150, bbox_inches='tight')
print("Saved: curve_colored_by_t.png")

print("\nDone!")
