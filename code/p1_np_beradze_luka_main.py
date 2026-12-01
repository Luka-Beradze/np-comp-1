"""
Numerical Programming — Project 1
Title: Detecting Drowsy and Erratic Driving from Sparse Steering-Wheel Sensor Data:
       Trajectory Reconstruction by Spline Interpolation, Steering Rate by
       Numerical Differentiation, and K-Means Clustering
Author: Luka Beradze
"""

import os
import time
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, PchipInterpolator


# ==============================================================================
# 0. DIRECTORY SETUP & DETERMINISTIC SEED
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "code" else SCRIPT_DIR
DATA_DIR = os.path.join(ROOT_DIR, "data")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42


# ==============================================================================
# 1. ANALYTICAL GROUND-TRUTH STEERING MODEL (120-SECOND DRIVE)
# ==============================================================================
# Three distinct driving regimes (8 windows of 5s each = 24 windows total):
#   0  - 40 s : Regime 0 -> Smooth Highway Cruising (low angle, low rate)
#   40 - 80 s : Regime 1 -> Normal Smooth Turning   (high angle, moderate rate)
#   80 - 120s : Regime 2 -> Drowsy / Erratic Jerks  (high angle, very high rate)
#
# Exact mathematical model (C-infinity smooth):
#   theta(t)  = 2.0 * sin(0.2 * t) + sum_k A_k * exp(-(t - t_k)^2 / (2 * w_k^2))
#   theta'(t) = 0.4 * cos(0.2 * t) - sum_k A_k * ((t - t_k) / w_k^2) * exp(...)

EVENTS = [
    # Normal smooth turns in [40, 80]s: (center t_k, amplitude A_k [deg], width w_k [s])
    (42.5,  14.0, 2.0),
    (47.5, -16.5, 2.1),
    (52.5,  13.0, 1.9),
    (57.5, -15.0, 2.2),
    (62.5,  17.0, 2.0),
    (67.5, -14.5, 2.1),
    (72.5,  15.5, 1.8),
    (77.5, -13.5, 2.0),
    # Drowsy micro-corrections (sharp jerks) in [80, 120]s: narrow width w_k
    (82.5,  12.5, 0.36),
    (87.5, -14.0, 0.34),
    (92.5,  11.5, 0.38),
    (97.5, -13.0, 0.33),
    (102.5, 15.0, 0.35),
    (107.5,-12.0, 0.37),
    (112.5, 13.5, 0.32),
    (117.5,-11.0, 0.36),
]


def true_steering_angle(t, dtype=np.float64):
    """Exact analytical steering wheel angle theta(t) in degrees."""
    t = np.asarray(t, dtype=dtype)
    angle = dtype(2.0) * np.sin(dtype(0.2) * t)
    for t_k, A_k, w_k in EVENTS:
        dt = t - dtype(t_k)
        angle = angle + dtype(A_k) * np.exp(-(dt * dt) / (dtype(2.0) * dtype(w_k) * dtype(w_k)))
    return angle


def true_steering_rate(t, dtype=np.float64):
    """Exact analytical steering wheel angular velocity d(theta)/dt in deg/s."""
    t = np.asarray(t, dtype=dtype)
    rate = dtype(0.4) * np.cos(dtype(0.2) * t)
    for t_k, A_k, w_k in EVENTS:
        dt = t - dtype(t_k)
        w2 = dtype(w_k) * dtype(w_k)
        rate = rate - dtype(A_k) * (dt / w2) * np.exp(-(dt * dt) / (dtype(2.0) * w2))
    return rate


def generate_sparse_noisy_data(t_full, dropout_rate=0.30, noise_std=0.15, seed=SEED):
    """Simulate a sparse, noisy OBD-II / CAN-bus steering angle sensor."""
    rng = np.random.default_rng(seed)
    n = len(t_full)
    # Always keep the first and last endpoints to avoid extrapolation
    interior_idx = np.arange(1, n - 1)
    n_keep = int(round((1.0 - dropout_rate) * len(interior_idx)))
    kept_interior = np.sort(rng.choice(interior_idx, size=n_keep, replace=False))
    kept_idx = np.concatenate(([0], kept_interior, [n - 1]))

    t_obs = t_full[kept_idx]
    y_clean = true_steering_angle(t_obs)
    y_obs = y_clean + rng.normal(0.0, noise_std, size=len(t_obs))
    return t_obs, y_obs, kept_idx


# ==============================================================================
# 2. COURSE ALGORITHM 1: NATURAL CUBIC SPLINE VIA THOMAS ALGORITHM (O(n))
# ==============================================================================
def thomas_solve(a, b, c, d, dtype=np.float64):
    """
    Solve tridiagonal system a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]
    in O(n) operations (Lecture 6.4, Algorithm 6.11).
    """
    n = len(d)
    cp = np.zeros(n, dtype=dtype)
    dp = np.zeros(n, dtype=dtype)

    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]

    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den

    x = np.zeros(n, dtype=dtype)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def natural_cubic_spline_coeffs(x, y, dtype=np.float64):
    """Compute second derivatives M_0..M_n for a natural cubic spline (M_0 = M_n = 0)."""
    x = np.asarray(x, dtype=dtype)
    y = np.asarray(y, dtype=dtype)
    n = len(x)
    h = np.diff(x)

    a = np.zeros(n, dtype=dtype)
    b = np.ones(n, dtype=dtype)
    c = np.zeros(n, dtype=dtype)
    d = np.zeros(n, dtype=dtype)

    for i in range(1, n - 1):
        a[i] = h[i - 1] / dtype(6.0)
        b[i] = (h[i - 1] + h[i]) / dtype(3.0)
        c[i] = h[i] / dtype(6.0)
        d[i] = (y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]

    M = thomas_solve(a, b, c, d, dtype=dtype)
    return M


def eval_natural_cubic_spline(x, y, M, t_eval, dtype=np.float64):
    """Evaluate natural cubic spline on query points t_eval (Lecture 6.4, Prop 6.7)."""
    x = np.asarray(x, dtype=dtype)
    y = np.asarray(y, dtype=dtype)
    M = np.asarray(M, dtype=dtype)
    t_eval = np.asarray(t_eval, dtype=dtype)

    idx = np.clip(np.searchsorted(x, t_eval, side="right") - 1, 0, len(x) - 2)
    xi = x[idx]
    xi1 = x[idx + 1]
    hi = xi1 - xi
    yi = y[idx]
    yi1 = y[idx + 1]
    Mi = M[idx]
    Mi1 = M[idx + 1]

    dx_r = xi1 - t_eval
    dx_l = t_eval - xi

    val = (
        Mi * (dx_r ** 3) / (dtype(6.0) * hi)
        + Mi1 * (dx_l ** 3) / (dtype(6.0) * hi)
        + (yi / hi - Mi * hi / dtype(6.0)) * dx_r
        + (yi1 / hi - Mi1 * hi / dtype(6.0)) * dx_l
    )
    return val


# ==============================================================================
# 3. SUPPORTING CONCEPT 1: NUMERICAL DIFFERENTIATION (FINITE DIFFERENCES)
# ==============================================================================
def fd_forward(y, h):
    """First-order forward finite difference O(h) on uniform grid."""
    dy = np.empty_like(y)
    dy[:-1] = (y[1:] - y[:-1]) / h
    dy[-1] = (y[-1] - y[-2]) / h
    return dy


def fd_central_2nd(y, h):
    """Second-order central finite difference O(h^2) on uniform grid."""
    dy = np.empty_like(y)
    dy[1:-1] = (y[2:] - y[:-2]) / (2.0 * h)
    # Second-order one-sided differences at boundaries
    dy[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * h)
    dy[-1] = (3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * h)
    return dy


def fd_central_4th(y, h):
    """Fourth-order central finite difference O(h^4) on uniform grid."""
    dy = np.empty_like(y)
    dy[2:-2] = (-y[4:] + 8.0 * y[3:-1] - 8.0 * y[1:-3] + y[:-4]) / (12.0 * h)
    # Fallback to 2nd order near boundaries
    dy[1] = (y[2] - y[0]) / (2.0 * h)
    dy[-2] = (y[-1] - y[-3]) / (2.0 * h)
    dy[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * h)
    dy[-1] = (3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * h)
    return dy


# ==============================================================================
# 4. COURSE ALGORITHM 2: K-MEANS CLUSTERING (FROM SCRATCH, L2 & L1 NORMS)
# ==============================================================================
def kmeans_clustering(X, k=3, norm_order=2, n_init=20, max_iters=200, seed=SEED):
    """
    K-Means clustering algorithm (Lecture 2) with multiple deterministic restarts.
    Minimizes J = sum_i ||x_i - z_{c(i)}||_p.
    """
    rng = np.random.default_rng(seed)
    m, d = X.shape
    best_cost = np.inf
    best_labels = None
    best_centroids = None

    for _ in range(n_init):
        init_idx = rng.choice(m, size=k, replace=False)
        centroids = X[init_idx].copy()

        for _ in range(max_iters):
            # Partition step using chosen vector norm (L2 or L1)
            diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
            dists = np.linalg.norm(diff, ord=norm_order, axis=2)
            labels = np.argmin(dists, axis=1)

            # Update step
            new_centroids = centroids.copy()
            for j in range(k):
                pts = X[labels == j]
                if len(pts) > 0:
                    new_centroids[j] = np.mean(pts, axis=0)

            if np.allclose(centroids, new_centroids, atol=1e-10):
                centroids = new_centroids
                break
            centroids = new_centroids

        final_dists = np.linalg.norm(X[:, np.newaxis, :] - centroids[np.newaxis, :, :], ord=norm_order, axis=2)
        cost = np.sum(np.min(final_dists, axis=1))
        if cost < best_cost:
            best_cost = cost
            best_labels = labels.copy()
            best_centroids = centroids.copy()

    return best_labels, best_centroids, best_cost


def extract_window_features(t_grid, angle_est, rate_est, window_sec=5.0):
    """
    Split drive into fixed time windows and extract:
      Feature 0: L_inf norm of angle in window  (max |theta(t)|)
      Feature 1: L_inf norm of rate in window   (max |theta'(t)|)
    """
    t_end = t_grid[-1]
    n_windows = int(round(t_end / window_sec))
    features = np.zeros((n_windows, 2))
    true_labels = np.zeros(n_windows, dtype=int)

    for w in range(n_windows):
        t0 = w * window_sec
        t1 = (w + 1) * window_sec
        mask = (t_grid >= t0) & (t_grid <= t1)
        features[w, 0] = np.linalg.norm(angle_est[mask], ord=np.inf)
        features[w, 1] = np.linalg.norm(rate_est[mask], ord=np.inf)

        t_mid = 0.5 * (t0 + t1)
        if t_mid < 40.0:
            true_labels[w] = 0  # Cruising
        elif t_mid < 80.0:
            true_labels[w] = 1  # Normal Turning
        else:
            true_labels[w] = 2  # Drowsy / Erratic

    return features, true_labels


def align_cluster_labels(labels, raw_features):
    """
    Deterministically map cluster IDs to physical regimes:
      0 = Cruising       (lowest mean max-rate)
      1 = Normal Turning (middle mean max-rate)
      2 = Drowsy/Erratic (highest mean max-rate)
    """
    means = []
    for c in range(3):
        pts = raw_features[labels == c]
        means.append(np.mean(pts[:, 1]) if len(pts) > 0 else np.inf)
    order = np.argsort(means)
    mapping = {old_id: new_id for new_id, old_id in enumerate(order)}
    return np.array([mapping[l] for l in labels], dtype=int)


# ==============================================================================
# 5. SUPPORTING CONCEPT 2: VECTOR NORM ERROR METRICS
# ==============================================================================
def vector_norm_errors(y_est, y_true):
    """Compute absolute and relative L2 and L_inf norm errors."""
    err = y_est - y_true
    l2_abs = np.linalg.norm(err, ord=2)
    l2_rel = l2_abs / np.linalg.norm(y_true, ord=2)
    linf_abs = np.linalg.norm(err, ord=np.inf)
    linf_rel = linf_abs / np.linalg.norm(y_true, ord=np.inf)
    return l2_abs, l2_rel, linf_abs, linf_rel


# ==============================================================================
# 6. MAIN PIPELINE, EXPERIMENTS & PLOTTING
# ==============================================================================
def main():
    t_start = time.perf_counter()
    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    log("=" * 78)
    log("NUMERICAL PROGRAMMING — PROJECT 1 EXECUTION LOG")
    log("Author: Luka Beradze | Seed: 42")
    log("=" * 78)

    # --------------------------------------------------------------------------
    # A. Baseline Scenario (10 Hz sensor, 30% packet dropout, 0.15 deg noise)
    # --------------------------------------------------------------------------
    dt_sensor = 0.1  # 10 Hz base sensor sampling rate
    t_sensor_full = np.arange(0.0, 120.0 + 1e-12, dt_sensor)
    t_obs, y_obs, _ = generate_sparse_noisy_data(
        t_sensor_full, dropout_rate=0.30, noise_std=0.15, seed=SEED
    )

    # Save generated sparse noisy dataset to data/
    csv_path = os.path.join(DATA_DIR, "p1_np_beradze_luka_steering_data.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_sec", "observed_angle_deg", "true_angle_deg", "true_rate_deg_per_sec"])
        y_obs_true = true_steering_angle(t_obs)
        r_obs_true = true_steering_rate(t_obs)
        for ti, yi, yt, rt in zip(t_obs, y_obs, y_obs_true, r_obs_true):
            writer.writerow([f"{ti:.4f}", f"{yi:.6f}", f"{yt:.6f}", f"{rt:.6f}"])

    # Fine uniform evaluation grid (h = 0.05 s -> 2401 points)
    h_eval = 0.05
    t_fine = np.arange(0.0, 120.0 + 1e-12, h_eval)
    y_true_fine = true_steering_angle(t_fine)
    r_true_fine = true_steering_rate(t_fine)

    log(f"\n[1] BASELINE DATASET SUMMARY")
    log(f"    Drive duration: 120.0 s | Base sensor rate: 10 Hz ({len(t_sensor_full)} pts)")
    log(f"    Observed sparse points (30% dropout): {len(t_obs)} pts | Noise std: 0.15 deg")
    log(f"    Evaluation uniform grid: h = {h_eval} s ({len(t_fine)} pts)")
    log(f"    Saved CSV: {csv_path}")

    # --------------------------------------------------------------------------
    # B. Verification: Custom Thomas Natural Cubic Spline vs SciPy CubicSpline
    # --------------------------------------------------------------------------
    M_custom = natural_cubic_spline_coeffs(t_obs, y_obs)
    y_nat_custom = eval_natural_cubic_spline(t_obs, y_obs, M_custom, t_fine)
    y_nat_scipy = CubicSpline(t_obs, y_obs, bc_type="natural")(t_fine)
    max_diff_scipy = np.linalg.norm(y_nat_custom - y_nat_scipy, ord=np.inf)

    y_lin = np.interp(t_fine, t_obs, y_obs)
    y_pchip = PchipInterpolator(t_obs, y_obs)(t_fine)
    y_nak = CubicSpline(t_obs, y_obs, bc_type="not-a-knot")(t_fine)

    log(f"\n[2] INTERPOLATION VERIFICATION & BASELINE COMPARISON")
    log(f"    Max |Custom Thomas Spline - SciPy Natural Spline| = {max_diff_scipy:.3e} deg")
    log(f"    {'Method':<22} {'Rel L2 Err':>12} {'Abs L_inf Err (deg)':>22}")
    log("    " + "-" * 58)
    for name, y_est in [
        ("Piecewise Linear", y_lin),
        ("PCHIP (Monotone)", y_pchip),
        ("Natural Cubic Spline", y_nat_custom),
        ("Not-a-Knot Spline", y_nak),
    ]:
        _, l2_rel, linf_abs, _ = vector_norm_errors(y_est, y_true_fine)
        log(f"    {name:<22} {l2_rel:>12.5f} {linf_abs:>22.5f}")

    # --------------------------------------------------------------------------
    # C. Numerical Differentiation Comparison on Reconstructed Spline
    # --------------------------------------------------------------------------
    r_fwd = fd_forward(y_nat_custom, h_eval)
    r_cen2 = fd_central_2nd(y_nat_custom, h_eval)
    r_cen4 = fd_central_4th(y_nat_custom, h_eval)

    log(f"\n[3] NUMERICAL DIFFERENTIATION (STEERING RATE d(theta)/dt)")
    log(f"    {'FD Formula':<24} {'Rel L2 Err':>12} {'Abs L_inf Err (deg/s)':>24}")
    log("    " + "-" * 62)
    for name, r_est in [
        ("Forward FD  O(h)", r_fwd),
        ("Central FD  O(h^2)", r_cen2),
        ("Central FD  O(h^4)", r_cen4),
    ]:
        _, l2_rel, linf_abs, _ = vector_norm_errors(r_est, r_true_fine)
        log(f"    {name:<24} {l2_rel:>12.5f} {linf_abs:>24.5f}")

    # --------------------------------------------------------------------------
    # D. K-Means Clustering of 5-Second Driving Windows
    # --------------------------------------------------------------------------
    features, true_win_labels = extract_window_features(t_fine, y_nat_custom, r_cen2, window_sec=5.0)
    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0)
    features_norm = (features - feat_mean) / feat_std

    raw_labels_l2, centroids_norm_l2, cost_l2 = kmeans_clustering(features_norm, k=3, norm_order=2, seed=SEED)
    pred_labels_l2 = align_cluster_labels(raw_labels_l2, features)
    acc_l2 = 100.0 * np.mean(pred_labels_l2 == true_win_labels)

    raw_labels_l1, _, cost_l1 = kmeans_clustering(features_norm, k=3, norm_order=1, seed=SEED)
    pred_labels_l1 = align_cluster_labels(raw_labels_l1, features)
    acc_l1 = 100.0 * np.mean(pred_labels_l1 == true_win_labels)

    log(f"\n[4] K-MEANS CLUSTERING RESULTS (24 windows x 5s)")
    log(f"    L2-norm K-Means Accuracy: {acc_l2:.2f}% ({np.sum(pred_labels_l2 == true_win_labels)}/24) | Cost J = {cost_l2:.4f}")
    log(f"    L1-norm K-Means Accuracy: {acc_l1:.2f}% ({np.sum(pred_labels_l1 == true_win_labels)}/24) | Cost J = {cost_l1:.4f}")
    regime_names = ["Cruising (0)", "Normal Turning (1)", "Drowsy/Erratic (2)"]
    log(f"    {'Regime':<22} {'Mean Max |Angle|':>18} {'Mean Max |Rate|':>18} {'Count':>8}")
    log("    " + "-" * 68)
    for c in range(3):
        pts = features[pred_labels_l2 == c]
        log(f"    {regime_names[c]:<22} {pts[:,0].mean():>15.2f} deg {pts[:,1].mean():>14.2f} deg/s {len(pts):>6}")

    # --------------------------------------------------------------------------
    # E. SENSITIVITY ANALYSIS 1: PACKET DROPOUT (SPARSITY)
    # --------------------------------------------------------------------------
    dropouts = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    err_lin_drop, err_pchip_drop, err_nat_drop = [], [], []

    log(f"\n[5] SENSITIVITY STUDY 1: PACKET DROPOUT (NOISE-FREE, RELATIVE L2 ERROR)")
    log(f"    {'Dropout':>8} {'Linear':>14} {'PCHIP':>14} {'Natural Spline':>16}")
    log("    " + "-" * 54)
    for dr in dropouts:
        t_d, y_d, _ = generate_sparse_noisy_data(t_sensor_full, dropout_rate=dr, noise_std=0.0, seed=SEED)
        e_lin = vector_norm_errors(np.interp(t_fine, t_d, y_d), y_true_fine)[1]
        e_pchip = vector_norm_errors(PchipInterpolator(t_d, y_d)(t_fine), y_true_fine)[1]
        M_d = natural_cubic_spline_coeffs(t_d, y_d)
        e_nat = vector_norm_errors(eval_natural_cubic_spline(t_d, y_d, M_d, t_fine), y_true_fine)[1]

        err_lin_drop.append(e_lin)
        err_pchip_drop.append(e_pchip)
        err_nat_drop.append(e_nat)
        log(f"    {int(dr*100):>7}% {e_lin:>14.6f} {e_pchip:>14.6f} {e_nat:>16.6f}")

    # --------------------------------------------------------------------------
    # F. SENSITIVITY ANALYSIS 2: STEP SIZE h & FLOATING-POINT PRECISION (FP64 vs FP32)
    # --------------------------------------------------------------------------
    # Evaluate derivative at t0 = 82.2 s (steep slope of a drowsy micro-correction)
    t0 = 82.2
    exact_rate_t0 = float(true_steering_rate(t0, dtype=np.float64))
    hs = np.logspace(-7, -1, 25)
    err_fwd_64, err_cen_64, err_cen_32 = [], [], []

    for h_val in hs:
        # float64 forward & central
        h64 = np.float64(h_val)
        t64 = np.float64(t0)
        df_fwd64 = (true_steering_angle(t64 + h64, np.float64) - true_steering_angle(t64, np.float64)) / h64
        df_cen64 = (true_steering_angle(t64 + h64, np.float64) - true_steering_angle(t64 - h64, np.float64)) / (2.0 * h64)
        err_fwd_64.append(abs(df_fwd64 - exact_rate_t0))
        err_cen_64.append(abs(df_cen64 - exact_rate_t0))

        # float32 central
        h32 = np.float32(h_val)
        t32 = np.float32(t0)
        df_cen32 = (true_steering_angle(t32 + h32, np.float32) - true_steering_angle(t32 - h32, np.float32)) / (np.float32(2.0) * h32)
        err_cen_32.append(abs(float(df_cen32) - exact_rate_t0))

    best_idx_64 = int(np.argmin(err_cen_64))
    best_idx_32 = int(np.argmin(err_cen_32))

    # Also test Thomas spline solver precision: float64 vs float32
    M_f32 = natural_cubic_spline_coeffs(t_obs, y_obs, dtype=np.float32)
    y_nat_f32 = eval_natural_cubic_spline(t_obs, y_obs, M_f32, t_fine, dtype=np.float32)
    fp_spline_diff = np.linalg.norm(y_nat_custom - y_nat_f32.astype(np.float64), ord=2) / np.linalg.norm(y_nat_custom, ord=2)

    log(f"\n[6] SENSITIVITY STUDY 2: STEP SIZE h & PRECISION (float64 vs float32)")
    log(f"    Test point t0 = {t0} s | Exact analytical rate = {exact_rate_t0:.6f} deg/s")
    log(f"    Central FD (float64): Optimal h = {hs[best_idx_64]:.2e} s | Min abs error = {err_cen_64[best_idx_64]:.3e} deg/s")
    log(f"    Central FD (float32): Optimal h = {hs[best_idx_32]:.2e} s | Min abs error = {err_cen_32[best_idx_32]:.3e} deg/s")
    log(f"    Spline Thomas Solve Rel L2 difference (float64 vs float32): {fp_spline_diff:.3e}")

    # --------------------------------------------------------------------------
    # G. SENSITIVITY ANALYSIS 3: SENSOR NOISE ON FULL PIPELINE & CLUSTERING
    # --------------------------------------------------------------------------
    noise_levels = [0.0, 0.05, 0.15, 0.30, 0.50, 0.80, 1.20]
    noise_angle_err, noise_rate_err, noise_acc = [], [], []

    log(f"\n[7] SENSITIVITY STUDY 3: SENSOR NOISE PERTURBATION (AT 30% DROPOUT)")
    log(f"    {'Noise std (deg)':>15} {'Angle Rel L2':>15} {'Rate Rel L2':>15} {'K-Means Acc':>15}")
    log("    " + "-" * 62)
    for sigma in noise_levels:
        t_n, y_n, _ = generate_sparse_noisy_data(t_sensor_full, dropout_rate=0.30, noise_std=sigma, seed=SEED)
        M_n = natural_cubic_spline_coeffs(t_n, y_n)
        y_rec = eval_natural_cubic_spline(t_n, y_n, M_n, t_fine)
        r_rec = fd_central_2nd(y_rec, h_eval)

        e_ang = vector_norm_errors(y_rec, y_true_fine)[1]
        e_rat = vector_norm_errors(r_rec, r_true_fine)[1]

        feat_n, true_l = extract_window_features(t_fine, y_rec, r_rec, window_sec=5.0)
        feat_n_norm = (feat_n - feat_n.mean(axis=0)) / feat_n.std(axis=0)
        pred_raw, _, _ = kmeans_clustering(feat_n_norm, k=3, norm_order=2, seed=SEED)
        pred_l = align_cluster_labels(pred_raw, feat_n)
        acc = 100.0 * np.mean(pred_l == true_l)

        noise_angle_err.append(e_ang)
        noise_rate_err.append(e_rat)
        noise_acc.append(acc)
        log(f"    {sigma:>15.2f} {e_ang:>15.5f} {e_rat:>15.5f} {acc:>14.1f}%")

    # ==========================================================================
    # 7. GENERATE PUBLICATION-QUALITY PLOTS
    # ==========================================================================
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # --- Figure 1: Full Drive & Zoomed Reconstruction ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5))
    ax1.axvspan(0, 40, color="green", alpha=0.06, label="Regime 0: Cruising")
    ax1.axvspan(40, 80, color="blue", alpha=0.06, label="Regime 1: Normal Turning")
    ax1.axvspan(80, 120, color="red", alpha=0.06, label="Regime 2: Drowsy/Erratic")
    ax1.plot(t_fine, y_true_fine, "k--", lw=1.2, label="True Angle $\\theta(t)$")
    ax1.plot(t_fine, y_nat_custom, color="#1f77b4", lw=1.3, label="Natural Cubic Spline")
    ax1.scatter(t_obs[::3], y_obs[::3], s=8, color="crimson", alpha=0.5, label="Sparse Noisy Samples (subsampled)")
    ax1.set_title("Full 120-Second Drive: Steering Angle Reconstruction (30% Dropout, $\\sigma=0.15^\\circ$)")
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel("Steering Angle $\\theta$ (deg)")
    ax1.legend(loc="upper left", ncol=3, fontsize=8.5)

    # Zoomed view on a drowsy jerk (80 to 90 s)
    zm = (t_fine >= 81.0) & (t_fine <= 89.0)
    zm_obs = (t_obs >= 81.0) & (t_obs <= 89.0)
    ax2.plot(t_fine[zm], y_true_fine[zm], "k--", lw=1.6, label="Ground Truth")
    ax2.plot(t_fine[zm], y_lin[zm], color="orange", lw=1.3, label="Piecewise Linear")
    ax2.plot(t_fine[zm], y_nat_custom[zm], color="#1f77b4", lw=1.6, label="Natural Cubic Spline (Thomas)")
    ax2.scatter(t_obs[zm_obs], y_obs[zm_obs], s=28, color="crimson", zorder=5, label="Observed Sensor Points")
    ax2.set_title("Zoomed View (81–89 s): Drowsy Micro-Corrections (Spline vs. Piecewise Linear)")
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel("Steering Angle $\\theta$ (deg)")
    ax2.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    fig1_path = os.path.join(RESULTS_DIR, "p1_np_beradze_luka_fig1_reconstruction.png")
    plt.savefig(fig1_path, dpi=200)
    plt.close()

    # --- Figure 2: Steering Rate (Numerical Differentiation) ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.0), sharex=True)
    ax1.plot(t_fine, r_true_fine, "k--", lw=1.2, label="Exact Analytical Rate $\\theta'(t)$")
    ax1.plot(t_fine, r_cen2, color="#d62728", lw=1.1, alpha=0.85, label="Central FD $O(h^2)$ on Spline")
    ax1.set_title("Steering Angular Velocity $d\\theta/dt$ via Numerical Differentiation")
    ax1.set_ylabel("Steering Rate (deg/s)")
    ax1.legend(loc="upper left")

    ax2.plot(t_fine, np.abs(r_fwd - r_true_fine), color="gray", lw=0.9, alpha=0.7, label="Forward FD $O(h)$ Error")
    ax2.plot(t_fine, np.abs(r_cen2 - r_true_fine), color="#1f77b4", lw=1.1, label="Central FD $O(h^2)$ Error")
    ax2.set_title("Pointwise Absolute Differentiation Error $|\\hat{\\theta}'(t) - \\theta'(t)|$")
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel("Abs. Error (deg/s)")
    ax2.legend(loc="upper left")
    plt.tight_layout()
    fig2_path = os.path.join(RESULTS_DIR, "p1_np_beradze_luka_fig2_differentiation.png")
    plt.savefig(fig2_path, dpi=200)
    plt.close()

    # --- Figure 3: K-Means Clustering Feature Space ---
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = ["#2ca02c", "#1f77b4", "#d62728"]
    markers = ["o", "s", "^"]
    for c in range(3):
        pts = features[pred_labels_l2 == c]
        ax.scatter(
            pts[:, 0], pts[:, 1], c=colors[c], marker=markers[c],
            s=85, edgecolor="black", alpha=0.85, label=regime_names[c]
        )
    # Plot centroids mapped back to original feature scale
    centroids_orig = centroids_norm_l2 * feat_std + feat_mean
    ax.scatter(
        centroids_orig[:, 0], centroids_orig[:, 1],
        c="gold", marker="*", s=260, edgecolor="black", linewidth=1.2, zorder=10, label="K-Means Centroids"
    )
    ax.set_title(f"K-Means Clustering of 5-Second Driving Windows (Accuracy = {acc_l2:.1f}%)")
    ax.set_xlabel("Window Max Steering Angle $\\|\\theta\\|_\\infty$ (deg)")
    ax.set_ylabel("Window Max Steering Rate $\\|\\theta'\\|_\\infty$ (deg/s)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig3_path = os.path.join(RESULTS_DIR, "p1_np_beradze_luka_fig3_clustering.png")
    plt.savefig(fig3_path, dpi=200)
    plt.close()

    # --- Figure 4: Quantitative Sensitivity Analysis (3 Panels) ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # Panel A: Dropout Sparsity
    axes[0].plot([d * 100 for d in dropouts], err_lin_drop, "o-", label="Piecewise Linear")
    axes[0].plot([d * 100 for d in dropouts], err_pchip_drop, "s-", label="PCHIP")
    axes[0].plot([d * 100 for d in dropouts], err_nat_drop, "^-", label="Natural Spline")
    axes[0].set_yscale("log")
    axes[0].set_title("(a) Sparsity Sensitivity (Noise-Free)")
    axes[0].set_xlabel("Packet Dropout (%)")
    axes[0].set_ylabel("Relative $L_2$ Angle Error")
    axes[0].legend(fontsize=8.5)

    # Panel B: Step Size h & Precision (float64 vs float32)
    axes[1].loglog(hs, err_fwd_64, "o--", ms=4, label="Forward FD (float64)")
    axes[1].loglog(hs, err_cen_64, "s-", ms=4, label="Central FD (float64)")
    axes[1].loglog(hs, err_cen_32, "^-", ms=4, label="Central FD (float32)")
    axes[1].set_title("(b) Step-Size $h$ & Precision Trade-off")
    axes[1].set_xlabel("Step Size $h$ (s)")
    axes[1].set_ylabel("Absolute Derivative Error (deg/s)")
    axes[1].legend(fontsize=8.5)

    # Panel C: Sensor Noise Sensitivity
    ax_c = axes[2]
    ax_c.plot(noise_levels, noise_angle_err, "o-", color="#1f77b4", label="Angle Rel $L_2$ Error")
    ax_c.plot(noise_levels, noise_rate_err, "s-", color="#d62728", label="Rate Rel $L_2$ Error")
    ax_c.set_title("(c) Noise Sensitivity (30% Dropout)")
    ax_c.set_xlabel("Sensor Noise $\\sigma$ (deg)")
    ax_c.set_ylabel("Relative $L_2$ Error")
    ax_c2 = ax_c.twinx()
    ax_c2.plot(noise_levels, noise_acc, "^--", color="#2ca02c", label="K-Means Accuracy (%)")
    ax_c2.set_ylabel("Clustering Accuracy (%)", color="#2ca02c")
    ax_c2.set_ylim(40, 105)
    ax_c2.grid(False)
    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)

    plt.tight_layout()
    fig4_path = os.path.join(RESULTS_DIR, "p1_np_beradze_luka_fig4_sensitivity.png")
    plt.savefig(fig4_path, dpi=200)
    plt.close()

    elapsed = time.perf_counter() - t_start
    log(f"\n[8] GENERATED FILES & EXECUTION TIME")
    log(f"    Figure 1: {fig1_path}")
    log(f"    Figure 2: {fig2_path}")
    log(f"    Figure 3: {fig3_path}")
    log(f"    Figure 4: {fig4_path}")
    log(f"    Total runtime: {elapsed:.2f} seconds")
    log("=" * 78)

    log_path = os.path.join(RESULTS_DIR, "p1_np_beradze_luka_results_log.txt")
    with open(log_path, "w") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()