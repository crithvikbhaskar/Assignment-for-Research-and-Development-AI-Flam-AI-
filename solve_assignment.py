import sys
sys.stdout.reconfigure(encoding='utf-8')

"""
Solve for unknown parameters theta, M, X in the parametric curve:
    x = t*cos(theta) - e^(M|t|) * sin(0.3t) * sin(theta) + X
    y = 42 + t*sin(θ) + e^(M|t|) * sin(0.3t) * cos(θ)

Given:
    - 0° < θ < 50° (we work in radians internally)
    - -0.05 < M < 0.05
    - 0 < X < 100
    - 6 < t < 60
    - xy_data.csv with 1501 (x, y) points on the curve for 6 < t < 60
"""

import numpy as np
import csv
from scipy.optimize import differential_evolution, minimize, least_squares

# ─── Load data ───────────────────────────────────────────────────────────────
data = []
with open(r'g:\Flam Ai\xy_data.csv', 'r') as f:
    reader = csv.reader(f)
    header = next(reader)  # skip header
    for row in reader:
        if row and len(row) == 2:
            data.append((float(row[0]), float(row[1])))

data = np.array(data)
x_data = data[:, 0]
y_data = data[:, 1]
print(f"Loaded {len(data)} data points")
print(f"x range: [{x_data.min():.4f}, {x_data.max():.4f}]")
print(f"y range: [{y_data.min():.4f}, {y_data.max():.4f}]")

# ─── Parametric model ───────────────────────────────────────────────────────
def curve_xy(t, theta, M, X):
    """Return (x, y) for given t and parameters."""
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    exp_term = np.exp(M * np.abs(t))
    sin_03t = np.sin(0.3 * t)
    
    x = t * cos_theta - exp_term * sin_03t * sin_theta + X
    y = 42.0 + t * sin_theta + exp_term * sin_03t * cos_theta
    return x, y

# ─── Strategy: For each data point (x_i, y_i), find the best t_i, then ────
# ─── minimize the total residual over θ, M, X ─────────────────────────────

def find_best_t_for_point(xi, yi, theta, M, X, t_range=(6.0, 60.0), n_samples=500):
    """Find the t value that produces the closest point on the curve to (xi, yi)."""
    t_candidates = np.linspace(t_range[0], t_range[1], n_samples)
    x_curve, y_curve = curve_xy(t_candidates, theta, M, X)
    distances = (x_curve - xi)**2 + (y_curve - yi)**2
    best_idx = np.argmin(distances)
    return t_candidates[best_idx], distances[best_idx]

def total_residual(params):
    """Compute total L2 distance from all data points to nearest curve point."""
    theta, M, X = params
    
    # Generate dense curve points
    t_vals = np.linspace(6.0, 60.0, 2000)
    x_curve, y_curve = curve_xy(t_vals, theta, M, X)
    
    # For each data point, find minimum distance to curve
    total_dist = 0.0
    for i in range(len(x_data)):
        dists = (x_curve - x_data[i])**2 + (y_curve - y_data[i])**2
        total_dist += np.min(dists)
    
    return total_dist

def total_residual_vectorized(params):
    """Vectorized version: compute total min-distance from data to curve."""
    theta, M, X = params
    
    # Generate dense curve points
    t_vals = np.linspace(6.0, 60.0, 3000)
    x_curve, y_curve = curve_xy(t_vals, theta, M, X)
    
    # Vectorized: compute distance from each data point to all curve points
    # x_data: (N,), x_curve: (M,) -> broadcast to (N, M)
    dx = x_data[:, np.newaxis] - x_curve[np.newaxis, :]  # (N, M)
    dy = y_data[:, np.newaxis] - y_curve[np.newaxis, :]  # (N, M)
    dists_sq = dx**2 + dy**2  # (N, M)
    
    min_dists = np.min(dists_sq, axis=1)  # (N,)
    return np.sum(min_dists)

# ─── Alternative approach: eliminate t using the relationship between x and y
# From the equations:
#   x - X = t*cos(θ) - e^(M|t|)*sin(0.3t)*sin(θ)
#   y - 42 = t*sin(θ) + e^(M|t|)*sin(0.3t)*cos(θ)
#
# Let A = t, B = e^(M|t|)*sin(0.3t)
# Then:
#   x - X = A*cos(θ) - B*sin(θ)
#   y - 42 = A*sin(θ) + B*cos(θ)
#
# This is a rotation! Inverse rotation gives:
#   A = (x-X)*cos(θ) + (y-42)*sin(θ)
#   B = -(x-X)*sin(θ) + (y-42)*cos(θ)
#
# So: t = A = (x-X)*cos(θ) + (y-42)*sin(θ)
# And: e^(M|t|)*sin(0.3t) = B = -(x-X)*sin(θ) + (y-42)*cos(θ)
#
# For valid solution: 6 < t < 60 and B should equal e^(M|t|)*sin(0.3t)

def residual_rotation(params):
    """
    Use the rotation insight to solve directly.
    For each (x_i, y_i) and given θ, X:
        t_i = (x_i - X)*cos(θ) + (y_i - 42)*sin(θ)
        B_i = -(x_i - X)*sin(θ) + (y_i - 42)*cos(θ)
    Then B_i should equal e^(M*|t_i|)*sin(0.3*t_i)
    """
    theta, M, X = params
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    
    dx = x_data - X
    dy = y_data - 42.0
    
    # Inverse rotation to get t and B
    t_recovered = dx * cos_theta + dy * sin_theta
    B_recovered = -dx * sin_theta + dy * cos_theta
    
    # Expected B from the model
    B_expected = np.exp(M * np.abs(t_recovered)) * np.sin(0.3 * t_recovered)
    
    # Residuals
    residuals = B_recovered - B_expected
    
    # Also penalize t values outside range
    t_penalty = np.sum(np.maximum(0, 6.0 - t_recovered)**2) + np.sum(np.maximum(0, t_recovered - 60.0)**2)
    
    return np.sum(residuals**2) + t_penalty * 1000

def residual_rotation_for_lsq(params):
    """Return residual vector for least_squares."""
    theta, M, X = params
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    
    dx = x_data - X
    dy = y_data - 42.0
    
    t_recovered = dx * cos_theta + dy * sin_theta
    B_recovered = -dx * sin_theta + dy * cos_theta
    B_expected = np.exp(M * np.abs(t_recovered)) * np.sin(0.3 * t_recovered)
    
    return B_recovered - B_expected

# ─── Solve ──────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PHASE 1: Global optimization with differential_evolution")
print("="*70)

# Bounds: θ in radians (0° to 50°), M, X
theta_bounds = (np.deg2rad(0.1), np.deg2rad(49.9))
M_bounds = (-0.049, 0.049)
X_bounds = (0.1, 99.9)
bounds = [theta_bounds, M_bounds, X_bounds]

result_de = differential_evolution(
    residual_rotation, 
    bounds, 
    seed=42, 
    maxiter=2000, 
    tol=1e-15,
    atol=1e-15,
    popsize=30,
    mutation=(0.5, 1.5),
    recombination=0.9,
    polish=True
)

theta_est, M_est, X_est = result_de.x
print(f"\nDifferential Evolution result:")
print(f"  θ = {np.rad2deg(theta_est):.6f}° ({theta_est:.8f} rad)")
print(f"  M = {M_est:.8f}")
print(f"  X = {X_est:.8f}")
print(f"  Cost = {result_de.fun:.10f}")
print(f"  Success: {result_de.success}")

# ─── PHASE 2: Refine with least_squares ────────────────────────────────────
print("\n" + "="*70)
print("PHASE 2: Refinement with least_squares (Levenberg-Marquardt)")
print("="*70)

result_lsq = least_squares(
    residual_rotation_for_lsq,
    x0=[theta_est, M_est, X_est],
    bounds=([theta_bounds[0], M_bounds[0], X_bounds[0]], 
            [theta_bounds[1], M_bounds[1], X_bounds[1]]),
    method='trf',
    ftol=1e-15,
    xtol=1e-15,
    gtol=1e-15,
    max_nfev=10000
)

theta_final, M_final, X_final = result_lsq.x
print(f"\nLeast Squares result:")
print(f"  θ = {np.rad2deg(theta_final):.6f}° ({theta_final:.8f} rad)")
print(f"  M = {M_final:.8f}")
print(f"  X = {X_final:.8f}")
print(f"  Cost = {result_lsq.cost:.10f}")
print(f"  Success: {result_lsq.success}")

# ─── Validation ────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("VALIDATION")
print("="*70)

cos_theta = np.cos(theta_final)
sin_theta = np.sin(theta_final)
dx = x_data - X_final
dy = y_data - 42.0

t_recovered = dx * cos_theta + dy * sin_theta
B_recovered = -dx * sin_theta + dy * cos_theta
B_expected = np.exp(M_final * np.abs(t_recovered)) * np.sin(0.3 * t_recovered)

residuals = B_recovered - B_expected
print(f"  t range: [{t_recovered.min():.4f}, {t_recovered.max():.4f}]")
print(f"  Mean absolute residual: {np.mean(np.abs(residuals)):.10f}")
print(f"  Max absolute residual: {np.max(np.abs(residuals)):.10f}")
print(f"  RMS residual: {np.sqrt(np.mean(residuals**2)):.10f}")

# Compute L1 distance for curve comparison
t_uniform = np.linspace(6, 60, 1000)
x_pred, y_pred = curve_xy(t_uniform, theta_final, M_final, X_final)

# For each predicted point, find nearest data point distance
# (This is an approximation of the L1 distance metric mentioned in assessment)
print(f"\n  Predicted curve sample points:")
print(f"    x range: [{x_pred.min():.4f}, {x_pred.max():.4f}]")
print(f"    y range: [{y_pred.min():.4f}, {y_pred.max():.4f}]")

# ─── Final Answer ──────────────────────────────────────────────────────────
print("\n" + "="*70)
print("FINAL ANSWER")
print("="*70)
print(f"  θ (theta) = {np.rad2deg(theta_final):.6f}° = {theta_final:.8f} rad")
print(f"  M         = {M_final:.8f}")
print(f"  X         = {X_final:.8f}")

# Desmos-compatible LaTeX format
print(f"\n  Desmos LaTeX format:")
print(f'  "\\left(t*\\cos({theta_final:.6f})-e^{{{M_final:.6f}\\left|t\\right|}}\\cdot\\sin(0.3t)\\sin({theta_final:.6f})')
print(f'  +{X_final:.6f},42+\\')
print(f'  t*\\sin({theta_final:.6f})+e^{{{M_final:.6f}\\left|t\\right|}}\\cdot\\sin(0.3t)\\cos({theta_final:.6f})\\right)"')

# Full LaTeX string for submission
theta_deg = np.rad2deg(theta_final)
latex_str = (
    f"\\left(t*\\cos({theta_final:.6f})-e^{{{M_final:.6f}\\left|t\\right|}}"
    f"\\cdot\\sin(0.3t)\\sin({theta_final:.6f})"
    f"+{X_final:.6f},42+\\"
    f"t*\\sin({theta_final:.6f})+e^{{{M_final:.6f}\\left|t\\right|}}"
    f"\\cdot\\sin(0.3t)\\cos({theta_final:.6f})\\right)"
)
print(f"\n  Full LaTeX submission string:")
print(f'  "{latex_str}"')

# ─── Additional: Multi-start verification ──────────────────────────────────
print("\n" + "="*70)
print("PHASE 3: Multi-start verification")
print("="*70)

best_cost = result_lsq.cost
best_params = result_lsq.x.copy()

np.random.seed(123)
for trial in range(20):
    theta0 = np.random.uniform(*theta_bounds)
    M0 = np.random.uniform(*M_bounds)
    X0 = np.random.uniform(*X_bounds)
    
    try:
        res = least_squares(
            residual_rotation_for_lsq,
            x0=[theta0, M0, X0],
            bounds=([theta_bounds[0], M_bounds[0], X_bounds[0]], 
                    [theta_bounds[1], M_bounds[1], X_bounds[1]]),
            method='trf',
            ftol=1e-15,
            xtol=1e-15,
            gtol=1e-15,
            max_nfev=10000
        )
        if res.cost < best_cost:
            best_cost = res.cost
            best_params = res.x.copy()
            print(f"  Trial {trial}: IMPROVED! Cost={res.cost:.10f}, "
                  f"θ={np.rad2deg(res.x[0]):.4f}°, M={res.x[1]:.6f}, X={res.x[2]:.4f}")
        else:
            print(f"  Trial {trial}: Cost={res.cost:.10f} (no improvement)")
    except Exception as e:
        print(f"  Trial {trial}: Failed - {e}")

theta_best, M_best, X_best = best_params
print(f"\n{'='*70}")
print(f"BEST RESULT AFTER ALL PHASES:")
print(f"{'='*70}")
print(f"  θ (theta) = {np.rad2deg(theta_best):.6f}° = {theta_best:.8f} rad")
print(f"  M         = {M_best:.8f}")
print(f"  X         = {X_best:.8f}")
print(f"  Cost      = {best_cost:.10f}")

# Recompute LaTeX with best params
latex_final = (
    f"\\left(t*\\cos({theta_best:.6f})-e^{{{M_best:.6f}\\left|t\\right|}}"
    f"\\cdot\\sin(0.3t)\\sin({theta_best:.6f})"
    f"+{X_best:.6f},42+\\"
    f"t*\\sin({theta_best:.6f})+e^{{{M_best:.6f}\\left|t\\right|}}"
    f"\\cdot\\sin(0.3t)\\cos({theta_best:.6f})\\right)"
)
print(f"\n  Final LaTeX submission string:")
print(f'  "{latex_final}"')
