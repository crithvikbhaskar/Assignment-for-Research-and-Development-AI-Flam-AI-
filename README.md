# AI R&D Assignment — Parametric Curve Fitting

## Solution: Unknown Variable Values

| Parameter | Value | Unit |
|-----------|-------|------|
| **θ (theta)** | **30°** | degrees |
| **M** | **0.03** | — |
| **X** | **55** | — |

### LaTeX Submission (Desmos-compatible)

```
\left(t*\cos(0.5236)-e^{0.03\left|t\right|}\cdot\sin(0.3t)\sin(0.5236)+55,42+\t*\sin(0.5236)+e^{0.03\left|t\right|}\cdot\sin(0.3t)\cos(0.5236)\right)
```

### Parametric Equations (with solved values)

```
x = t·cos(30°) − e^(0.03|t|)·sin(0.3t)·sin(30°) + 55

y = 42 + t·sin(30°) + e^(0.03|t|)·sin(0.3t)·cos(30°)
```

for `6 < t < 60`

---

## Approach and Methodology

### Step 1: Mathematical Insight — Recognizing the Rotation Structure

The key insight is that the parametric equations have a **rotation structure**. Rewriting:

```
x − X = t·cos(θ) − B·sin(θ)
y − 42 = t·sin(θ) + B·cos(θ)
```

where `B = e^(M|t|)·sin(0.3t)`.

This is a **2D rotation matrix** applied to the vector `(t, B)`:

```
| x − X  |   | cos(θ)  −sin(θ) |   | t |
| y − 42 | = | sin(θ)   cos(θ) | × | B |
```

### Step 2: Inverse Rotation to Recover t and B

By applying the **inverse rotation** (transpose of rotation matrix), we can recover `t` and `B` from any data point `(x_i, y_i)`:

```
t_i = (x_i − X)·cos(θ) + (y_i − 42)·sin(θ)
B_i = −(x_i − X)·sin(θ) + (y_i − 42)·cos(θ)
```

### Step 3: Formulating the Optimization Problem

For the correct values of `θ`, `M`, and `X`, the recovered `B_i` should satisfy:

```
B_i = e^(M·|t_i|)·sin(0.3·t_i)
```

So the optimization minimizes:

```
minimize Σ (B_recovered_i − B_expected_i)²
```

over `θ, M, X` within the given bounds.

### Step 4: Solving with Scipy

1. **Global Search** — `scipy.optimize.differential_evolution` with population size 30, 2000 max iterations, and aggressive tolerances (`1e-15`).
2. **Local Refinement** — `scipy.optimize.least_squares` (Trust Region Reflective) for precision.
3. **Multi-start Verification** — 20 random starting points to confirm uniqueness.

### Results

- **All 20 multi-start trials converge to the same solution**
- **RMS residual: 3.49 × 10⁻⁶** (essentially zero — numerical noise level)
- **Recovered t range: [6.05, 60.00]** — matches the expected `6 < t < 60`
- The parameters are clean round numbers: `θ = 30°`, `M = 0.03`, `X = 55`

---

## Files

| File | Description |
|------|-------------|
| `solve_assignment.py` | Main solver script (differential evolution + least squares) |
| `visualize_curve.py` | Generates visualization plots |
| `xy_data.csv` | Input data (1500 points) |
| `curve_fit_results.png` | Fitted curve overlay + residual plot |
| `curve_colored_by_t.png` | Curve colored by parameter t |

## How to Run

```bash
pip install numpy scipy matplotlib
python solve_assignment.py
python visualize_curve.py
```

## Dependencies

- Python 3.8+
- NumPy
- SciPy
- Matplotlib (for visualization only)

##DESMOS LINK 
https://www.desmos.com/calculator/c5e7ltapjj
