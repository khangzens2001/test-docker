import contextlib
import ctypes
import logging
import math
import os
import threading
import numpy as np

logger = logging.getLogger(__name__)

# Configure Numba disk cache directory to persistent /tmp/numba_cache
NUMBA_CACHE_DIR = "/tmp/numba_cache"
os.environ["NUMBA_CACHE_DIR"] = NUMBA_CACHE_DIR
os.makedirs(NUMBA_CACHE_DIR, exist_ok=True)

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

    # Fallback dummy decorator if numba is unavailable: kernels run as plain numpy.
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

# True when kernels actually run compiled. NUMBA_DISABLE_JIT=1 keeps numba importable but turns every
# @njit function into plain Python, where a double loop would be far slower than numpy.
JIT_ENABLED = HAVE_NUMBA and os.environ.get("NUMBA_DISABLE_JIT", "0").strip() != "1"

@njit(cache=True, fastmath=True)
def fast_vector_norm(vec: np.ndarray) -> float:
    """Compute L2 norm of a 1D vector with Numba JIT compilation."""
    acc = 0.0
    for i in range(vec.shape[0]):
        acc += vec[i] * vec[i]
    return np.sqrt(acc)

@njit(cache=True, fastmath=True)
def fast_quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Perform quaternion multiplication q1 * q2 [x, y, z, w]."""
    x1, y1, z1, w1 = q1[0], q1[1], q1[2], q1[3]
    x2, y2, z2, w2 = q2[0], q2[1], q2[2], q2[3]
    
    out = np.empty(4, dtype=np.float64)
    out[0] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    out[1] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    out[2] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    out[3] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    return out

@njit(cache=True, fastmath=True)
def fast_imu_step_integration(p: np.ndarray, v: np.ndarray, a: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Integrate IMU acceleration step p_next = p + v*dt + 0.5*a*dt^2, v_next = v + a*dt."""
    p_next = np.empty(3, dtype=np.float64)
    v_next = np.empty(3, dtype=np.float64)
    for i in range(3):
        p_next[i] = p[i] + v[i] * dt + 0.5 * a[i] * dt * dt
        v_next[i] = v[i] + a[i] * dt
    return p_next, v_next


# ---------------------------------------------------------------------------
# SO(3) twins of math_utils (no fastmath: outputs must match numpy to 1e-12)
# ---------------------------------------------------------------------------

@njit(cache=True)
def nb_skew(v):
    K = np.zeros((3, 3))
    K[0, 1] = -v[2]
    K[0, 2] = v[1]
    K[1, 0] = v[2]
    K[1, 2] = -v[0]
    K[2, 0] = -v[1]
    K[2, 1] = v[0]
    return K


@njit(cache=True)
def nb_so3_exp(phi):
    for i in range(3):
        if not np.isfinite(phi[i]):
            return np.eye(3)
    angle = np.linalg.norm(phi)
    if angle < 1e-8:
        return np.eye(3) + nb_skew(phi)
    axis = phi / angle
    K = nb_skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


@njit(cache=True)
def nb_so3_log(R):
    for i in range(3):
        for j in range(3):
            if not np.isfinite(R[i, j]):
                return np.zeros(3)
    tr = (R[0, 0] + R[1, 1] + R[2, 2] - 1.0) / 2.0
    if tr > 1.0:
        tr = 1.0
    if tr < -1.0:
        tr = -1.0
    angle = np.arccos(tr)
    diff = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-8:
        return diff * 0.5
    if abs(angle - np.pi) < 1e-4:
        k = 0
        if R[1, 1] > R[k, k]:
            k = 1
        if R[2, 2] > R[k, k]:
            k = 2
        u = R[:, k].copy()
        u[k] += 1.0
        u = u / np.linalg.norm(u)
        if np.dot(u, diff) < 0:
            u = -u
        return u * angle
    axis = diff / (2.0 * np.sin(angle))
    return axis * angle


@njit(cache=True)
def nb_right_jacobian_so3(phi):
    angle = np.linalg.norm(phi)
    if angle < 1e-8:
        return np.eye(3) - 0.5 * nb_skew(phi)
    axis = phi / angle
    K = nb_skew(axis)
    return np.eye(3) - ((1.0 - np.cos(angle)) / angle) * K + ((angle - np.sin(angle)) / angle) * (K @ K)


# ---------------------------------------------------------------------------
# ANMS-SSC suppression radii (feature_selector.select_anms_ssc inner loop)
# ---------------------------------------------------------------------------

@njit(cache=True)
def anms_radii_nb(sorted_kps, sorted_resp, thr):
    """radii[i] = min distance to an earlier point j < i with resp_j > thr_i (inf when none).

    Arithmetic stays in the input dtype (float32 for FAST keypoints), exactly like
    np.linalg.norm(candidates - kps[i], axis=1) did: sqrt(dx*dx + dy*dy), no contraction."""
    n = sorted_kps.shape[0]
    radii = np.full(n, np.inf)
    for i in range(1, n):
        xi = sorted_kps[i, 0]
        yi = sorted_kps[i, 1]
        best = np.inf
        found = False
        for j in range(i):
            if sorted_resp[j] > thr[i]:
                dx = sorted_kps[j, 0] - xi
                dy = sorted_kps[j, 1] - yi
                d = np.sqrt(dx * dx + dy * dy)
                if (not found) or d < best:
                    best = d
                    found = True
        if found:
            radii[i] = best
    return radii


# ---------------------------------------------------------------------------
# IMU preintegration step (ImuPreintegration.integrate body, pure arrays)
# ---------------------------------------------------------------------------

@njit(cache=True)
def preint_step(delta_R, delta_v, delta_p, cov, J_ba, J_bg, accel, gyro, dt, ba, bg,
                sigma_a, sigma_g, prev_accel, prev_gyro, has_prev):
    """One ImuPreintegration.integrate step. Returns new arrays; expression order mirrors the
    original numpy code so results agree to the last few ulps."""
    inflation_factor = 1.0
    inflated = False
    if dt > 0.1:
        inflated = True
        inflation_factor = (dt / 0.005) ** 2

    a_corr = accel - ba
    w_corr = gyro - bg
    if has_prev:
        a_mid = 0.5 * (prev_accel + a_corr)
        w_mid = 0.5 * (prev_gyro + w_corr)
    else:
        a_mid = a_corr
        w_mid = w_corr

    phi = w_mid * dt
    Jr = nb_right_jacobian_so3(phi)
    dR_step = nb_so3_exp(phi)
    acc_world = delta_R @ a_mid
    acc_skew = nb_skew(acc_world)
    dt2 = dt ** 2

    J_bg_R_prev = J_bg[6:9, :].copy()
    J_ba_v_prev = J_ba[3:6, :].copy()
    J_bg_v_prev = J_bg[3:6, :].copy()

    J_ba_new = J_ba.copy()
    J_bg_new = J_bg.copy()
    J_bg_new[6:9, :] = dR_step.T @ J_bg_R_prev - Jr * dt
    J_ba_new[3:6, :] = J_ba[3:6, :] - delta_R * dt
    J_bg_new[3:6, :] = J_bg[3:6, :] - acc_skew @ J_bg_R_prev * dt
    J_ba_new[0:3, :] = J_ba[0:3, :] + J_ba_v_prev * dt - 0.5 * delta_R * dt2
    J_bg_new[0:3, :] = J_bg[0:3, :] + J_bg_v_prev * dt - 0.5 * acc_skew @ J_bg_R_prev * dt2

    F = np.eye(9)
    F[0:3, 3:6] = np.eye(3) * dt
    F[0:3, 6:9] = -0.5 * acc_skew * dt2
    F[3:6, 6:9] = -acc_skew * dt
    F[6:9, 6:9] = dR_step.T

    G = np.zeros((9, 6))
    G[0:3, 0:3] = 0.5 * delta_R * dt2
    G[3:6, 0:3] = delta_R * dt
    G[6:9, 3:6] = Jr * dt

    Q_d = np.zeros((6, 6))
    for i in range(3):
        Q_d[i, i] = sigma_a ** 2 * inflation_factor
        Q_d[3 + i, 3 + i] = sigma_g ** 2 * inflation_factor

    cov_new = F @ cov @ F.T + G @ Q_d @ G.T

    delta_p_new = delta_p + (delta_v * dt + 0.5 * acc_world * dt2)
    delta_v_new = delta_v + acc_world * dt
    delta_R_new = delta_R @ dR_step
    return delta_R_new, delta_v_new, delta_p_new, cov_new, J_ba_new, J_bg_new, a_corr, w_corr, inflated


# ---------------------------------------------------------------------------
# SR-ESKF prediction (SRESKF.predict_imu body, pure arrays). QR via LAPACK dgeqrf,
# the same routine scipy.linalg.qr used before.
# ---------------------------------------------------------------------------

@njit(cache=True)
def eskf_predict(p, v, R, g, S_P, delta_R, delta_v, delta_p, J_ba, J_bg, dt, Q_sqrt, q_scale):
    R_prev = R.copy()
    p_new = p + (v * dt + 0.5 * g * dt ** 2 + R_prev @ delta_p)
    v_new = v + (g * dt + R_prev @ delta_v)
    R_new = R_prev @ delta_R

    F = np.eye(23)
    F[0:3, 3:6] = np.eye(3) * dt                       # POS <- VEL
    F[0:3, 6:9] = -R_prev @ nb_skew(delta_p)           # POS <- ORI
    F[3:6, 6:9] = -R_prev @ nb_skew(delta_v)           # VEL <- ORI
    F[6:9, 6:9] = delta_R.T                            # ORI <- ORI
    F[0:3, 18:21] = 0.5 * np.eye(3) * dt ** 2          # POS <- GRAV
    F[3:6, 18:21] = np.eye(3) * dt                     # VEL <- GRAV
    F[0:3, 9:12] = R_prev @ J_ba[0:3, :]               # POS <- BA
    F[3:6, 9:12] = R_prev @ J_ba[3:6, :]               # VEL <- BA
    F[0:3, 12:15] = R_prev @ J_bg[0:3, :]              # POS <- BG
    F[3:6, 12:15] = R_prev @ J_bg[3:6, :]              # VEL <- BG
    F[6:9, 12:15] = J_bg[6:9, :]                       # ORI <- BG

    M = np.hstack((F @ S_P, Q_sqrt * np.sqrt(dt) * q_scale))   # (23, 46)
    Mt = np.ascontiguousarray(M.T)                                # (46, 23)
    _, R_qr = np.linalg.qr(Mt)                                    # reduced: R_qr is (23, 23)
    S_P_new = np.ascontiguousarray(R_qr[0:23, 0:23].T)
    return p_new, v_new, R_new, F, S_P_new


# ---------------------------------------------------------------------------
# RTS backward recursion over packed state arrays
# x layout (20): p 0:3, v 3:6, ba 6:9, bg 9:12, bg_hub 12:15, g 15:18, td 18, sl 19
# error-state layout (23): POS 0:3, VEL 3:6, ORI 6:9, BA 9:12, BG 12:15, BG_HUB 15:18, GRAV 18:21, TD 21, SL 22
# ---------------------------------------------------------------------------

@njit(cache=True)
def rts_backward_chunk(C, x_s, R_s, x_pred, R_pred, pred_offset, k0, k1):
    """Apply smoother gains C[k - k0] for k = k1-1 down to k0, in place on (x_s, R_s).

    x_pred/R_pred hold the prediction used for step k at index k + pred_offset
    (pred_offset = 0 for an explicit pred_states list, 1 when states[k+1] is used)."""
    for k in range(k1 - 1, k0 - 1, -1):
        kp = k + pred_offset
        dx_next = np.zeros(23)
        lin = x_s[k + 1] - x_pred[kp]
        dx_next[0:6] = lin[0:6]
        dx_next[6:9] = nb_so3_log(R_pred[kp].T @ R_s[k + 1])
        dx_next[9:23] = lin[6:20]

        dx_k = C[k - k0] @ dx_next

        x_s[k, 0:6] += dx_k[0:6]
        R_s[k] = R_s[k] @ nb_so3_exp(dx_k[6:9])
        x_s[k, 6:20] += dx_k[9:23]


@njit(cache=True)
def nb_gyro_rot_window(
    gyro_t: np.ndarray,
    gyro_w: np.ndarray,
    i0: int,
    i1: int,
    bg0: np.ndarray,
) -> np.ndarray:
    """Integrate gyro delta rotation across sample indices [max(i0, 1), i1)."""
    dR = np.eye(3)
    start = i0 if i0 >= 1 else 1
    for i in range(start, i1):
        dt_i = float(gyro_t[i] - gyro_t[i - 1])
        if dt_i <= 0.0:
            continue
        phi = (gyro_w[i] - bg0) * dt_i
        dR = dR @ nb_so3_exp(phi)
    return dR


@njit(cache=True)
def nb_klt_greedy_match(
    pts_prev: np.ndarray,
    track_uvs: np.ndarray,
    thresh_sq: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Find 1-to-1 greedy closest-first matches with squared distance <= thresh_sq."""
    m = pts_prev.shape[0]
    n = track_uvs.shape[0]
    if m == 0 or n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    thresh = np.sqrt(thresh_sq) + 1e-9
    order_x = np.argsort(track_uvs[:, 0])
    sorted_x = track_uvs[order_x, 0]

    # Pre-count candidate pairs within 1D x-slab and radius^2 <= thresh_sq
    cap = 0
    for i in range(m):
        px = pts_prev[i, 0]
        py = pts_prev[i, 1]
        lo = int(np.searchsorted(sorted_x, px - thresh, side="left"))
        hi = int(np.searchsorted(sorted_x, px + thresh, side="right"))
        for pos in range(lo, hi):
            j = order_x[pos]
            dx = px - track_uvs[j, 0]
            dy = py - track_uvs[j, 1]
            if dx * dx + dy * dy <= thresh_sq:
                cap += 1

    if cap == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    cand_i = np.empty(cap, dtype=np.int64)
    cand_j = np.empty(cap, dtype=np.int64)
    cand_d2 = np.empty(cap, dtype=np.float64)
    k = 0
    for i in range(m):
        px = pts_prev[i, 0]
        py = pts_prev[i, 1]
        lo = int(np.searchsorted(sorted_x, px - thresh, side="left"))
        hi = int(np.searchsorted(sorted_x, px + thresh, side="right"))
        for pos in range(lo, hi):
            j = order_x[pos]
            dx = px - track_uvs[j, 0]
            dy = py - track_uvs[j, 1]
            d2 = dx * dx + dy * dy
            if d2 <= thresh_sq:
                cand_i[k] = i
                cand_j[k] = j
                cand_d2[k] = d2
                k += 1

    order = np.argsort(cand_d2)
    used_p = np.zeros(m, dtype=np.uint8)
    used_t = np.zeros(n, dtype=np.uint8)
    out_max = m if m < n else n
    out_i = np.empty(out_max, dtype=np.int64)
    out_j = np.empty(out_max, dtype=np.int64)
    cnt = 0
    for idx in range(cap):
        c = order[idx]
        ii = cand_i[c]
        jj = cand_j[c]
        if used_p[ii] == 0 and used_t[jj] == 0:
            used_p[ii] = 1
            used_t[jj] = 1
            out_i[cnt] = ii
            out_j[cnt] = jj
            cnt += 1
    return out_i[:cnt], out_j[:cnt]


# ---------------------------------------------------------------------------
# SR-ESKF Potter QR Measurement Update & State Injection (m == 1, m == 3)
# ---------------------------------------------------------------------------

@njit(cache=True)
def nb_qr_r_inplace(A: np.ndarray) -> np.ndarray:
    """Householder QR returning upper-triangular R (exact R.T @ R == A.T @ A)."""
    m, n = A.shape
    R = A.copy()
    kmax = m - 1 if m - 1 < n else n
    for k in range(kmax):
        s = 0.0
        for i in range(k, m):
            v = R[i, k]
            s += v * v
        norm_x = np.sqrt(s)
        if norm_x == 0.0:
            continue
        x0 = R[k, k]
        alpha = -norm_x if x0 >= 0.0 else norm_x
        v0 = x0 - alpha
        R[k, k] = v0
        v_sq = s - x0 * x0 + v0 * v0
        if v_sq == 0.0:
            R[k, k] = alpha
            continue
        tau = 2.0 / v_sq
        for j in range(k + 1, n):
            dot = v0 * R[k, j]
            for i in range(k + 1, m):
                dot += R[i, k] * R[i, j]
            scale = tau * dot
            R[k, j] -= scale * v0
            for i in range(k + 1, m):
                R[i, j] -= scale * R[i, k]
        R[k, k] = alpha
        for i in range(k + 1, m):
            R[i, k] = 0.0
    return R[:n, :n]


@njit(cache=True)
def nb_state_inject_inplace(
    dx: np.ndarray,
    p: np.ndarray,
    v: np.ndarray,
    R: np.ndarray,
    ba: np.ndarray,
    bg: np.ndarray,
    bg_hub: np.ndarray,
    g: np.ndarray,
) -> tuple[float, float]:
    """In-place ESKF error-state injection; returns (dx_td, dx_sl)."""
    for k in range(3):
        p[k] += dx[k]
        v[k] += dx[3 + k]
        ba[k] += dx[9 + k]
        bg[k] += dx[12 + k]
        bg_hub[k] += dx[15 + k]
        g[k] += dx[18 + k]
    dR = nb_so3_exp(dx[6:9])
    R_new = R @ dR
    for r in range(3):
        for c in range(3):
            R[r, c] = R_new[r, c]
    return float(dx[21]), float(dx[22])


@njit(cache=True)
def nb_eskf_update_m1(
    p: np.ndarray,
    v: np.ndarray,
    R: np.ndarray,
    ba: np.ndarray,
    bg: np.ndarray,
    bg_hub: np.ndarray,
    g: np.ndarray,
    S_P: np.ndarray,
    mt_T: np.ndarray,
    H: np.ndarray,
    y0: float,
    r00: float,
    chi2_lim: float,
) -> tuple[bool, float, float]:
    """JIT fast path for 1D SR-ESKF Potter QR update."""
    h_sp = np.empty(23, dtype=np.float64)
    s_h = 0.0
    for c in range(23):
        acc = 0.0
        for j in range(23):
            acc += H[0, j] * S_P[j, c]
        h_sp[c] = acc
        s_h += acc * acc
    s0 = s_h + r00
    if (not np.isfinite(s0)) or s0 <= 1e-18:
        return False, 0.0, 0.0
    d2 = (y0 * y0) / s0
    if d2 > chi2_lim:
        return False, 0.0, 0.0
    gain_scale = y0 / s0
    dx = np.empty(23, dtype=np.float64)
    for r in range(23):
        acc = 0.0
        for c in range(23):
            acc += S_P[r, c] * h_sp[c]
        dx[r] = acc * gain_scale
    d_td, d_sl = nb_state_inject_inplace(dx, p, v, R, ba, bg, bg_hub, g)

    r_diag = r00 if r00 > 1e-12 else 1e-12
    mt_T[0, 0] = np.sqrt(r_diag)
    for c in range(1, 24):
        mt_T[0, c] = 0.0
    for r in range(23):
        mt_T[1 + r, 0] = h_sp[r]
        for c in range(23):
            mt_T[1 + r, 1 + c] = S_P[c, r]
    R_qr = nb_qr_r_inplace(mt_T)
    for r in range(23):
        for c in range(23):
            S_P[r, c] = R_qr[1 + c, 1 + r]
    return True, d_td, d_sl


@njit(cache=True)
def nb_eskf_update_m3(
    p: np.ndarray,
    v: np.ndarray,
    R: np.ndarray,
    ba: np.ndarray,
    bg: np.ndarray,
    bg_hub: np.ndarray,
    g: np.ndarray,
    S_P: np.ndarray,
    mt_T: np.ndarray,
    H: np.ndarray,
    y: np.ndarray,
    R_cov: np.ndarray,
    chi2_lim: float,
) -> tuple[bool, float, float]:
    """JIT fast path for 3D SR-ESKF Potter QR update."""
    H_SP = H @ S_P
    S_meas = H_SP @ H_SP.T + R_cov
    a00 = S_meas[0, 0]
    a01 = S_meas[0, 1]
    a02 = S_meas[0, 2]
    a10 = S_meas[1, 0]
    a11 = S_meas[1, 1]
    a12 = S_meas[1, 2]
    a20 = S_meas[2, 0]
    a21 = S_meas[2, 1]
    a22 = S_meas[2, 2]
    c00 = a11 * a22 - a12 * a21
    c01 = a12 * a20 - a10 * a22
    c02 = a10 * a21 - a11 * a20
    det = a00 * c00 + a01 * c01 + a02 * c02
    if (not np.isfinite(det)) or det <= 1e-18:
        return False, 0.0, 0.0
    inv_det = 1.0 / det
    y0 = y[0]
    y1 = y[1]
    y2 = y[2]
    is0 = (c00 * y0 + (a02 * a21 - a01 * a22) * y1 + (a01 * a12 - a02 * a11) * y2) * inv_det
    is1 = (c01 * y0 + (a00 * a22 - a02 * a20) * y1 + (a02 * a10 - a00 * a12) * y2) * inv_det
    is2 = (c02 * y0 + (a01 * a20 - a00 * a21) * y1 + (a00 * a11 - a01 * a10) * y2) * inv_det
    d2 = y0 * is0 + y1 * is1 + y2 * is2
    if (not np.isfinite(d2)) or d2 > chi2_lim:
        return False, 0.0, 0.0

    # Prepare upper-left 3x3 Cholesky factor L^T before injecting state (safe on non-PD R_cov)
    for r in range(3):
        for c in range(26):
            mt_T[r, c] = 0.0
    if (
        abs(R_cov[0, 1]) <= 1e-15
        and abs(R_cov[0, 2]) <= 1e-15
        and abs(R_cov[1, 0]) <= 1e-15
        and abs(R_cov[1, 2]) <= 1e-15
        and abs(R_cov[2, 0]) <= 1e-15
        and abs(R_cov[2, 1]) <= 1e-15
        and R_cov[0, 0] > 0.0
        and R_cov[1, 1] > 0.0
        and R_cov[2, 2] > 0.0
    ):
        mt_T[0, 0] = np.sqrt(R_cov[0, 0])
        mt_T[1, 1] = np.sqrt(R_cov[1, 1])
        mt_T[2, 2] = np.sqrt(R_cov[2, 2])
    else:
        r00 = R_cov[0, 0]
        if (not np.isfinite(r00)) or r00 <= 0.0:
            return False, 0.0, 0.0
        l00 = np.sqrt(r00)
        l10 = R_cov[1, 0] / l00
        d11 = R_cov[1, 1] - l10 * l10
        if (not np.isfinite(d11)) or d11 <= 0.0:
            return False, 0.0, 0.0
        l11 = np.sqrt(d11)
        l20 = R_cov[2, 0] / l00
        l21 = (R_cov[2, 1] - l20 * l10) / l11
        d22 = R_cov[2, 2] - l20 * l20 - l21 * l21
        if (not np.isfinite(d22)) or d22 <= 0.0:
            return False, 0.0, 0.0
        l22 = np.sqrt(d22)
        mt_T[0, 0] = l00
        mt_T[0, 1] = l10
        mt_T[0, 2] = l20
        mt_T[1, 1] = l11
        mt_T[1, 2] = l21
        mt_T[2, 2] = l22

    # dx = S_P @ (H_SP.T @ invS_y)
    ht_y = np.empty(23, dtype=np.float64)
    for c in range(23):
        ht_y[c] = H_SP[0, c] * is0 + H_SP[1, c] * is1 + H_SP[2, c] * is2
    dx = np.empty(23, dtype=np.float64)
    for r in range(23):
        acc = 0.0
        for c in range(23):
            acc += S_P[r, c] * ht_y[c]
        dx[r] = acc

    d_td, d_sl = nb_state_inject_inplace(dx, p, v, R, ba, bg, bg_hub, g)

    for r in range(23):
        mt_T[3 + r, 0] = H_SP[0, r]
        mt_T[3 + r, 1] = H_SP[1, r]
        mt_T[3 + r, 2] = H_SP[2, r]
        for c in range(23):
            mt_T[3 + r, 3 + c] = S_P[c, r]
    R_qr = nb_qr_r_inplace(mt_T)
    for r in range(23):
        for c in range(23):
            S_P[r, c] = R_qr[3 + c, 3 + r]
    return True, d_td, d_sl


# ---------------------------------------------------------------------------
# SE(3) Pose Graph Optimization Kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def nb_inverse_right_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    """Inverse of SO(3) Right Jacobian Jr_inv(phi)."""
    angle = np.sqrt(phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2])
    if angle < 1e-8:
        return np.eye(3) + 0.5 * nb_skew(phi)
    axis = phi / angle
    K = nb_skew(axis)
    cot_half = 1.0 / np.tan(angle * 0.5)
    c = (angle * 0.5) * cot_half
    return c * np.eye(3) + 0.5 * K + (1.0 - c) * np.outer(axis, axis)


@njit(cache=True)
def nb_pgo_cost(
    R_nodes: np.ndarray,
    t_nodes: np.ndarray,
    e_i: np.ndarray,
    e_j: np.ndarray,
    e_Rm: np.ndarray,
    e_tm: np.ndarray,
    e_Om: np.ndarray,
    e_is_loop: np.ndarray,
    delta_huber: float,
    has_prior0: bool,
    idx0: int,
    R0p: np.ndarray,
    t0p: np.ndarray,
    Om0: np.ndarray,
) -> float:
    """Evaluate total SE(3) Pose Graph Optimization cost with Huber loop weighting."""
    total_c = 0.0
    n_edges = e_i.shape[0]
    e_vec = np.empty(6, dtype=np.float64)
    for e in range(n_edges):
        ii = e_i[e]
        jj = e_j[e]
        R_ie = R_nodes[ii]
        t_ie = t_nodes[ii]
        R_je = R_nodes[jj]
        t_je = t_nodes[jj]
        R_m = e_Rm[e]
        R_er = R_m.T @ (R_ie.T @ R_je)
        t_er = R_m.T @ (R_ie.T @ (t_je - t_ie) - e_tm[e])
        phi_er = nb_so3_log(R_er)
        e_vec[0] = t_er[0]
        e_vec[1] = t_er[1]
        e_vec[2] = t_er[2]
        e_vec[3] = phi_er[0]
        e_vec[4] = phi_er[1]
        e_vec[5] = phi_er[2]
        wh = 1.0
        if e_is_loop[e] != 0:
            en = np.sqrt(
                e_vec[0] * e_vec[0]
                + e_vec[1] * e_vec[1]
                + e_vec[2] * e_vec[2]
                + e_vec[3] * e_vec[3]
                + e_vec[4] * e_vec[4]
                + e_vec[5] * e_vec[5]
            )
            if en < 1e-9:
                en = 1e-9
            r = delta_huber / en
            if r < 1.0:
                wh = r
        Om = e_Om[e]
        quad = 0.0
        for a in range(6):
            row_dot = 0.0
            for b in range(6):
                row_dot += Om[a, b] * e_vec[b]
            quad += e_vec[a] * row_dot
        total_c += 0.5 * wh * quad

    if has_prior0:
        R_0c = R_nodes[idx0]
        t_0c = t_nodes[idx0]
        phi_0 = nb_so3_log(R0p.T @ R_0c)
        e0 = np.empty(6, dtype=np.float64)
        e0[0] = t_0c[0] - t0p[0]
        e0[1] = t_0c[1] - t0p[1]
        e0[2] = t_0c[2] - t0p[2]
        e0[3] = phi_0[0]
        e0[4] = phi_0[1]
        e0[5] = phi_0[2]
        quad0 = 0.0
        for a in range(6):
            row_dot = 0.0
            for b in range(6):
                row_dot += Om0[a, b] * e0[b]
            quad0 += e0[a] * row_dot
        total_c += 0.5 * quad0
    return total_c


@njit(cache=True)
def nb_pgo_build_system(
    R_nodes: np.ndarray,
    t_nodes: np.ndarray,
    e_i: np.ndarray,
    e_j: np.ndarray,
    e_Rm: np.ndarray,
    e_tm: np.ndarray,
    e_Om: np.ndarray,
    e_is_loop: np.ndarray,
    delta_huber: float,
    has_prior0: bool,
    idx0: int,
    R0p: np.ndarray,
    t0p: np.ndarray,
    Om0: np.ndarray,
    use_dense: bool,
    H_dense: np.ndarray,
    coo_rows: np.ndarray,
    coo_cols: np.ndarray,
    coo_vals: np.ndarray,
    b_out: np.ndarray,
) -> int:
    """Assemble normal equations H dx = -b for one LM step; returns COO fill count."""
    b_out.fill(0.0)
    if use_dense:
        H_dense.fill(0.0)

    n_edges = e_i.shape[0]
    cursor = 0
    e_ij = np.empty(6, dtype=np.float64)
    J_i = np.zeros((6, 6), dtype=np.float64)
    J_j = np.zeros((6, 6), dtype=np.float64)

    for e in range(n_edges):
        ii = e_i[e]
        jj = e_j[e]
        idx_i = 6 * ii
        idx_j = 6 * jj
        R_i = R_nodes[ii]
        t_i = t_nodes[ii]
        R_j = R_nodes[jj]
        t_j = t_nodes[jj]
        R_m = e_Rm[e]
        t_m = e_tm[e]
        Om = e_Om[e]

        R_err = R_m.T @ (R_i.T @ R_j)
        dt_loc = R_i.T @ (t_j - t_i)
        t_err = R_m.T @ (dt_loc - t_m)
        phi_err = nb_so3_log(R_err)

        e_ij[0] = t_err[0]
        e_ij[1] = t_err[1]
        e_ij[2] = t_err[2]
        e_ij[3] = phi_err[0]
        e_ij[4] = phi_err[1]
        e_ij[5] = phi_err[2]

        Jr_inv = nb_inverse_right_jacobian_so3(phi_err)
        Jl_inv = Jr_inv.T
        RmT_RiT = R_m.T @ R_i.T
        RmT_sk = R_m.T @ nb_skew(dt_loc)
        minus_Jli_RmT = -(Jl_inv @ R_m.T)

        for r in range(3):
            for c in range(3):
                val = RmT_RiT[r, c]
                J_j[r, c] = val
                J_j[3 + r, 3 + c] = Jr_inv[r, c]
                J_i[r, c] = -val
                J_i[r, 3 + c] = RmT_sk[r, c]
                J_i[3 + r, 3 + c] = minus_Jli_RmT[r, c]

        wh = 1.0
        if e_is_loop[e] != 0:
            en = np.sqrt(
                e_ij[0] * e_ij[0]
                + e_ij[1] * e_ij[1]
                + e_ij[2] * e_ij[2]
                + e_ij[3] * e_ij[3]
                + e_ij[4] * e_ij[4]
                + e_ij[5] * e_ij[5]
            )
            if en < 1e-9:
                en = 1e-9
            rw = delta_huber / en
            if rw < 1.0:
                wh = rw

        Omega_eff = Om * wh
        JtO_i = J_i.T @ Omega_eff
        JtO_j = J_j.T @ Omega_eff
        bi = JtO_i @ e_ij
        bj = JtO_j @ e_ij
        for r in range(6):
            b_out[idx_i + r] += bi[r]
            b_out[idx_j + r] += bj[r]

        H_ii = JtO_i @ J_i
        H_ij = JtO_i @ J_j
        H_ji = JtO_j @ J_i
        H_jj = JtO_j @ J_j
        if use_dense:
            for r in range(6):
                for c in range(6):
                    H_dense[idx_i + r, idx_i + c] += H_ii[r, c]
                    H_dense[idx_i + r, idx_j + c] += H_ij[r, c]
                    H_dense[idx_j + r, idx_i + c] += H_ji[r, c]
                    H_dense[idx_j + r, idx_j + c] += H_jj[r, c]
        else:
            for r in range(6):
                for c in range(6):
                    coo_rows[cursor] = idx_i + r
                    coo_cols[cursor] = idx_i + c
                    coo_vals[cursor] = H_ii[r, c]
                    cursor += 1
            for r in range(6):
                for c in range(6):
                    coo_rows[cursor] = idx_i + r
                    coo_cols[cursor] = idx_j + c
                    coo_vals[cursor] = H_ij[r, c]
                    cursor += 1
            for r in range(6):
                for c in range(6):
                    coo_rows[cursor] = idx_j + r
                    coo_cols[cursor] = idx_i + c
                    coo_vals[cursor] = H_ji[r, c]
                    cursor += 1
            for r in range(6):
                for c in range(6):
                    coo_rows[cursor] = idx_j + r
                    coo_cols[cursor] = idx_j + c
                    coo_vals[cursor] = H_jj[r, c]
                    cursor += 1

    if has_prior0:
        idx_0 = 6 * idx0
        R_0c = R_nodes[idx0]
        t_0c = t_nodes[idx0]
        phi_0 = nb_so3_log(R0p.T @ R_0c)
        e0 = np.empty(6, dtype=np.float64)
        e0[0] = t_0c[0] - t0p[0]
        e0[1] = t_0c[1] - t0p[1]
        e0[2] = t_0c[2] - t0p[2]
        e0[3] = phi_0[0]
        e0[4] = phi_0[1]
        e0[5] = phi_0[2]
        b0 = Om0 @ e0
        for r in range(6):
            b_out[idx_0 + r] += b0[r]
        if use_dense:
            for r in range(6):
                for c in range(6):
                    H_dense[idx_0 + r, idx_0 + c] += Om0[r, c]
        else:
            for r in range(6):
                for c in range(6):
                    coo_rows[cursor] = idx_0 + r
                    coo_cols[cursor] = idx_0 + c
                    coo_vals[cursor] = Om0[r, c]
                    cursor += 1
    return cursor


@njit(cache=True)
def nb_pgo_update_nodes(R_nodes: np.ndarray, t_nodes: np.ndarray, dx: np.ndarray) -> None:
    """In-place SE(3) manifold update for packed (N, 3, 3), (N, 3) nodes."""
    n = R_nodes.shape[0]
    for k in range(n):
        idx = 6 * k
        dp = dx[idx : idx + 3]
        dphi = dx[idx + 3 : idx + 6]
        if not (np.all(np.isfinite(dp)) and np.all(np.isfinite(dphi))):
            continue
        t_up0 = t_nodes[k, 0] + dp[0]
        t_up1 = t_nodes[k, 1] + dp[1]
        t_up2 = t_nodes[k, 2] + dp[2]
        R_up = R_nodes[k] @ nb_so3_exp(dphi)
        if np.isfinite(t_up0) and np.isfinite(t_up1) and np.isfinite(t_up2) and np.all(np.isfinite(R_up)):
            t_nodes[k, 0] = t_up0
            t_nodes[k, 1] = t_up1
            t_nodes[k, 2] = t_up2
            for r in range(3):
                for c in range(3):
                    R_nodes[k, r, c] = R_up[r, c]



@njit(nogil=True, fastmath=True, cache=True)
def nb_bilateral_log_scale_grid(
    ys: np.ndarray,
    xs: np.ndarray,
    log_rel_sub: np.ndarray,
    rs_f: np.ndarray,
    cs_f: np.ndarray,
    log_rel_pts: np.ndarray,
    w_pts: np.ndarray,
    val_pts: np.ndarray,
    inv_2sxy2: float,
    inv_2sd2: float,
    prior_num: float,
    w_prior: float,
) -> np.ndarray:
    """Evaluate bilateral log-scale correction grid without 3D (gh, gw, N) allocations."""
    gh, gw = log_rel_sub.shape
    n_pts = rs_f.shape[0]
    inv_sxy2 = np.float32(inv_2sxy2)
    inv_sd2 = np.float32(inv_2sd2)
    Ey = np.empty((gh, n_pts), dtype=np.float32)
    for iy in range(gh):
        y = ys[iy]
        for k in range(n_pts):
            dy = y - rs_f[k]
            Ey[iy, k] = math.exp(-dy * dy * inv_sxy2)
    Ex_w = np.empty((gw, n_pts), dtype=np.float32)
    for ix in range(gw):
        x = xs[ix]
        for k in range(n_pts):
            dx = x - cs_f[k]
            Ex_w[ix, k] = math.exp(-dx * dx * inv_sxy2) * w_pts[k]

    lut_n = 4096
    scale = np.float32(lut_n / 30.0)
    lut = np.empty(lut_n + 2, dtype=np.float32)
    for i in range(lut_n + 2):
        t = 30.0 if (i / float(scale)) > 30.0 else (i / float(scale))
        lut[i] = math.exp(-t)

    out = np.empty((gh, gw), dtype=np.float32)
    p_num = np.float32(prior_num)
    p_den = np.float32(w_prior)
    for iy in range(gh):
        ey_row = Ey[iy]
        for ix in range(gw):
            ex_row = Ex_w[ix]
            lr = log_rel_sub[iy, ix]
            num = p_num
            den = p_den
            for k in range(n_pts):
                w_xy = ey_row[k] * ex_row[k]
                if w_xy < np.float32(1e-8):
                    continue
                dd = lr - log_rel_pts[k]
                d2d = dd * dd * inv_sd2
                if d2d >= np.float32(30.0):
                    continue
                u = d2d * scale
                ui = int(u)
                frac = u - np.float32(ui)
                ed = lut[ui] + frac * (lut[ui + 1] - lut[ui])
                w = w_xy * ed
                num += w * val_pts[k]
                den += w
            out[iy, ix] = num / den
    return out


KERNEL_STATUS: dict[str, bool] = {}

# Module-level names rebound to their pure-Python twin when a kernel fails to compile at warmup.
_KERNEL_GROUPS: dict[str, tuple[str, ...]] = {
    "so3": ("nb_skew", "nb_so3_exp", "nb_so3_log", "nb_right_jacobian_so3"),
    "preint_step": ("preint_step",),
    "eskf_predict": ("eskf_predict",),
    "anms_radii": ("anms_radii_nb",),
    "rts_backward_chunk": ("rts_backward_chunk",),
    "gyro_rot_window": ("nb_gyro_rot_window",),
    "klt_greedy_match": ("nb_klt_greedy_match",),
    "eskf_update": ("nb_qr_r_inplace", "nb_state_inject_inplace", "nb_eskf_update_m1", "nb_eskf_update_m3"),
    "pgo": ("nb_inverse_right_jacobian_so3", "nb_pgo_cost", "nb_pgo_build_system", "nb_pgo_update_nodes"),
}


def _install_python_fallback(group: str) -> None:
    """Rebind every kernel in `group` to its `.py_func` (the undecorated Python body).

    Callers reference kernels through this module (`numba_accelerated.eskf_predict(...)`), so the
    rebinding takes effect for them. The Python twins are written in numpy-array style and run at
    roughly the pre-acceleration speed (measured: whole session ≈63 s with NUMBA_DISABLE_JIT=1)."""
    g = globals()
    for name in _KERNEL_GROUPS[group]:
        py = getattr(g[name], "py_func", None)
        if py is not None:
            g[name] = py
            logger.warning("numba kernel %s replaced by its pure-Python fallback", name)


def warmup_numba_jit() -> None:
    """Compile every JIT function with dummy arrays so the disk cache is populated at worker start.

    Each kernel is compiled independently; a failure is logged, recorded in KERNEL_STATUS, and the
    kernel is replaced by its pure-Python twin (spec §6: "verified at warmup, otherwise the fallback
    path is used"), so a numba/LAPACK binding problem degrades VIO to the pre-acceleration speed
    instead of failing every session open."""
    dummy_vec = np.array([3.0, 4.0, 0.0], dtype=np.float64)
    _ = fast_vector_norm(dummy_vec)

    q1 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q2 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    _ = fast_quaternion_multiply(q1, q2)

    p = np.zeros(3, dtype=np.float64)
    v = np.zeros(3, dtype=np.float64)
    a = np.array([0.0, 0.0, 9.81], dtype=np.float64)
    _ = fast_imu_step_integration(p, v, a, 0.01)

    try:
        _ys_w = np.array([0.0, 8.0], dtype=np.float32)
        _xs_w = np.array([0.0, 8.0], dtype=np.float32)
        _lrs_w = np.zeros((2, 2), dtype=np.float32)
        _pts_w = np.ones(2, dtype=np.float32)
        _ = nb_bilateral_log_scale_grid(
            _ys_w, _xs_w, _lrs_w, _pts_w, _pts_w, _pts_w, _pts_w, _pts_w,
            1e-4, 1.0, 0.0, 0.2,
        )
    except Exception:
        pass

    eye3 = np.eye(3)
    z3 = np.zeros(3)
    phi = np.array([0.01, -0.02, 0.03])

    def _try(name, fn):
        try:
            fn()
            KERNEL_STATUS[name] = True
        except Exception as exc:  # numba TypingError / LAPACK binding problems
            KERNEL_STATUS[name] = False
            logger.warning("numba warmup failed for %s: %s", name, exc)
            _install_python_fallback(name)

    _try("so3", lambda: (nb_skew(phi), nb_so3_exp(phi), nb_so3_log(nb_so3_exp(phi)), nb_right_jacobian_so3(phi)))
    _try("preint_step", lambda: preint_step(
        eye3, z3, z3, np.zeros((9, 9)), np.zeros((9, 3)), np.zeros((9, 3)),
        a, z3, 0.005, z3, z3, 0.01, 0.001, z3, z3, False))
    _try("eskf_predict", lambda: eskf_predict(
        z3.copy(), z3.copy(), eye3, np.array([0.0, 0.0, -9.81]), np.eye(23) * 0.1,
        eye3, z3, z3, np.zeros((9, 3)), np.zeros((9, 3)), 0.005, np.eye(23) * 1e-3, 1.0))
    kps32 = np.array([[1.0, 2.0], [3.0, 5.0], [8.0, 1.0]], dtype=np.float32)
    resp32 = np.array([9.0, 7.0, 5.0], dtype=np.float32)
    _try("anms_radii", lambda: (
        anms_radii_nb(kps32, resp32, (0.9 * resp32).astype(np.float32)),
        anms_radii_nb(kps32.astype(np.float64), resp32.astype(np.float64), 0.9 * resp32.astype(np.float64)),
    ))
    _try("rts_backward_chunk", lambda: rts_backward_chunk(
        np.zeros((1, 23, 23)), np.zeros((2, 20)), np.stack([eye3, eye3]),
        np.zeros((1, 20)), np.stack([eye3]), 0, 0, 1))
    _try("gyro_rot_window", lambda: nb_gyro_rot_window(
        np.array([0.0, 0.005], dtype=np.float64),
        np.zeros((2, 3), dtype=np.float64), 0, 2, z3))
    _try("klt_greedy_match", lambda: nb_klt_greedy_match(
        np.array([[10.0, 20.0]], dtype=np.float64),
        np.array([[10.1, 20.1]], dtype=np.float64), 1.0))
    _sp_w = np.eye(23, dtype=np.float64) * 0.1
    _mt1_w = np.zeros((24, 24), dtype=np.float64)
    _mt3_w = np.zeros((26, 26), dtype=np.float64)
    _H1_w = np.zeros((1, 23), dtype=np.float64)
    _H1_w[0, 2] = 1.0
    _H3_w = np.zeros((3, 23), dtype=np.float64)
    _H3_w[:, 3:6] = eye3
    _try("eskf_update", lambda: (
        nb_eskf_update_m1(
            z3.copy(), z3.copy(), eye3.copy(), z3.copy(), z3.copy(), z3.copy(),
            np.array([0.0, 0.0, -9.81]), _sp_w.copy(), _mt1_w, _H1_w, 0.01, 0.01, 10.0),
        nb_eskf_update_m3(
            z3.copy(), z3.copy(), eye3.copy(), z3.copy(), z3.copy(), z3.copy(),
            np.array([0.0, 0.0, -9.81]), _sp_w.copy(), _mt3_w, _H3_w, z3.copy(), eye3 * 0.01, 10.0),
    ))
    _R_n_w = np.stack([eye3, eye3])
    _t_n_w = np.zeros((2, 3), dtype=np.float64)
    _ei_w = np.array([0], dtype=np.int64)
    _ej_w = np.array([1], dtype=np.int64)
    _eRm_w = eye3[None, :, :].copy()
    _etm_w = np.zeros((1, 3), dtype=np.float64)
    _eOm_w = np.eye(6, dtype=np.float64)[None, :, :]
    _e_loop_w = np.zeros(1, dtype=np.uint8)
    _Om0_w = np.eye(6, dtype=np.float64)
    _b_w = np.zeros(12, dtype=np.float64)
    _Hd_w = np.zeros((12, 12), dtype=np.float64)
    _cr_w = np.zeros(180, dtype=np.int32)
    _cc_w = np.zeros(180, dtype=np.int32)
    _cv_w = np.zeros(180, dtype=np.float64)
    _try("pgo", lambda: (
        nb_inverse_right_jacobian_so3(phi),
        nb_pgo_cost(_R_n_w, _t_n_w, _ei_w, _ej_w, _eRm_w, _etm_w, _eOm_w, _e_loop_w, 1.5, True, 0, eye3, z3, _Om0_w),
        nb_pgo_build_system(_R_n_w, _t_n_w, _ei_w, _ej_w, _eRm_w, _etm_w, _eOm_w, _e_loop_w, 1.5, True, 0, eye3, z3, _Om0_w, True, _Hd_w, _cr_w, _cc_w, _cv_w, _b_w),
        nb_pgo_update_nodes(_R_n_w.copy(), _t_n_w.copy(), _b_w),
    ))


def _discover_openblas_thread_handles() -> list[tuple[object, object]]:
    """Find (set_num_threads, get_num_threads) ctypes handles for mapped OpenBLAS libs."""
    handles: list[tuple[object, object]] = []
    if not os.path.exists("/proc/self/maps"):
        return handles
    seen_paths: set[str] = set()
    try:
        with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                low = line.lower()
                if "openblas" not in low or ".so" not in low:
                    continue
                path = line.strip().split()[-1]
                if path in seen_paths or not path.startswith("/"):
                    continue
                seen_paths.add(path)
                try:
                    lib = ctypes.CDLL(path)
                except OSError:
                    continue
                for prefix in ("openblas_", "scipy_openblas_", "scipy_openblas64_"):
                    get_fn = getattr(lib, prefix + "get_num_threads64_", None) or getattr(
                        lib, prefix + "get_num_threads", None
                    )
                    set_fn = getattr(lib, prefix + "set_num_threads64_", None) or getattr(
                        lib, prefix + "set_num_threads", None
                    )
                    if get_fn is not None and set_fn is not None:
                        get_fn.argtypes = []
                        get_fn.restype = ctypes.c_int
                        set_fn.argtypes = [ctypes.c_int]
                        set_fn.restype = None
                        handles.append((set_fn, get_fn))
    except OSError:
        pass
    return handles


_OPENBLAS_LOCK = threading.Lock()
_OPENBLAS_REFCOUNT = 0
_OPENBLAS_SAVED: list[tuple[object, int]] = []


@contextlib.contextmanager
def single_thread_openblas():
    """Reference-counted single-thread OpenBLAS guard safe for concurrent threads."""
    global _OPENBLAS_REFCOUNT, _OPENBLAS_SAVED
    with _OPENBLAS_LOCK:
        if _OPENBLAS_REFCOUNT == 0:
            saved: list[tuple[object, int]] = []
            for set_fn, get_fn in _discover_openblas_thread_handles():
                try:
                    prev = int(get_fn())
                    if prev != 1:
                        set_fn(1)
                        saved.append((set_fn, prev))
                except Exception:
                    continue
            _OPENBLAS_SAVED = saved
        _OPENBLAS_REFCOUNT += 1
    try:
        yield
    finally:
        with _OPENBLAS_LOCK:
            _OPENBLAS_REFCOUNT = max(0, _OPENBLAS_REFCOUNT - 1)
            if _OPENBLAS_REFCOUNT == 0:
                saved_to_restore = _OPENBLAS_SAVED
                _OPENBLAS_SAVED = []
                for set_fn, prev in saved_to_restore:
                    try:
                        set_fn(prev)
                    except Exception:
                        pass


