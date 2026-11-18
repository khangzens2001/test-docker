"""Square-Root ESKF 23D Core Engine with Potter QR Updates & Chi-Square Gating."""

import numpy as np
from app.services.vio_core import numba_accelerated as _nba
from app.services.vio_core.state import NominalState, StateIndex as I


class SRESKF:
    """Square-Root Error State Kalman Filter (23D) engine."""

    CHI2_THRESHOLD_3D = 7.815

    def __init__(self) -> None:
        self.state = NominalState()
        self.S_P = np.diag([
            *([0.1] * 3),     # POS
            *([0.1] * 3),     # VEL
            *([0.01] * 3),    # ORI
            *([0.1] * 3),     # BA: 0.1 m/s^2 uncertainty
            *([0.005] * 3),   # BG
            *([0.005] * 3),   # BG_HUB
            *([0.001] * 3),   # GRAV: well-known magnitude/direction
            0.001,            # TD
            0.01,             # SL
        ])
        self.Q_sqrt = np.diag([
            *([0.005] * 3),   # POS
            *([0.005] * 3),   # VEL
            *([0.001] * 3),   # ORI
            *([1e-4] * 3),    # BA
            *([1e-5] * 3),    # BG
            *([1e-5] * 3),    # BG_HUB
            *([1e-7] * 3),    # GRAV: nearly zero process noise
            1e-6,             # TD
            1e-5,             # SL
        ])
        self._eye23 = np.eye(I.DIM, dtype=np.float64)
        self._eye3 = np.eye(3, dtype=np.float64)
        self._mt_m1 = np.zeros((1 + I.DIM, 1 + I.DIM), dtype=np.float64)
        self._mt_m3 = np.zeros((3 + I.DIM, 3 + I.DIM), dtype=np.float64)
        self._mt_high = np.zeros((2 * I.DIM, 2 * I.DIM), dtype=np.float64)
        self._H_zupt = np.zeros((3, I.DIM), dtype=np.float64)
        self._H_zupt[:, I.VEL] = self._eye3
        self._H_floor = np.zeros((1, I.DIM), dtype=np.float64)
        self._H_floor[0, I.POS.start + 2] = 1.0
        self._H_grav = np.zeros((3, I.DIM), dtype=np.float64)
        self._H_grav[:, I.BA] = self._eye3
        self._R_zupt = np.zeros((3, 3), dtype=np.float64)
        self._R_floor = np.zeros((1, 1), dtype=np.float64)
        self._R_grav = np.zeros((3, 3), dtype=np.float64)
        self._y_zupt = np.zeros(3, dtype=np.float64)
        self._y_floor = np.zeros(1, dtype=np.float64)
        self._y_grav = np.zeros(3, dtype=np.float64)

    def predict(self, accel: np.ndarray, gyro: np.ndarray, dt: float) -> np.ndarray:
        """Predict nominal state and propagate covariance using a single IMU measurement."""
        from app.services.vio_core.imu_preintegration import ImuPreintegration

        preint = ImuPreintegration(self.state.ba, self.state.bg, {})
        preint.integrate(accel, gyro, dt)
        return self.predict_imu(preint)

    def predict_imu(self, preint) -> np.ndarray:
        """Predict nominal state and propagate covariance square root using IMU preintegration."""
        dt = float(preint.delta_t)
        s = self.state

        # Jacobians with respect to Accel Bias (ba) and Gyro Bias (bg); legacy fallback when the
        # preintegration object carries none (first-order constant-rate model).
        J_ba = getattr(preint, "J_ba", None)
        J_bg = getattr(preint, "J_bg", None)
        if J_ba is None:
            J_ba = np.zeros((9, 3), dtype=np.float64)
            J_ba[0:3, :] = -0.5 * np.eye(3) * (dt**2)
            J_ba[3:6, :] = -np.eye(3) * dt
        if J_bg is None:
            J_bg = np.zeros((9, 3), dtype=np.float64)
            J_bg[6:9, :] = -np.eye(3) * dt

        q_scale = 5.0 if getattr(preint, "is_inflated", False) else 1.0

        p_new, v_new, R_new, F, S_P_new = _nba.eskf_predict(
            np.ascontiguousarray(s.p, dtype=np.float64),
            np.ascontiguousarray(s.v, dtype=np.float64),
            np.ascontiguousarray(s.R, dtype=np.float64),
            np.ascontiguousarray(s.g, dtype=np.float64),
            np.ascontiguousarray(self.S_P, dtype=np.float64),
            np.ascontiguousarray(preint.delta_R, dtype=np.float64),
            np.ascontiguousarray(preint.delta_v, dtype=np.float64),
            np.ascontiguousarray(preint.delta_p, dtype=np.float64),
            np.ascontiguousarray(J_ba, dtype=np.float64),
            np.ascontiguousarray(J_bg, dtype=np.float64),
            dt,
            np.ascontiguousarray(self.Q_sqrt, dtype=np.float64),
            float(q_scale),
        )
        s.p[:] = p_new
        s.v[:] = v_new
        s.R = R_new
        self.S_P = S_P_new
        return F

    def update_zupt(self, sigma_vel: float = 0.02, chi2_mult: float = 100.0) -> bool:
        """Zero-Velocity Update (ZUPT). Constrains linear velocity to 0."""
        min_v_std = 2.5 * float(sigma_vel)
        s_vel = self.S_P[I.VEL, :]
        row_norms = np.sqrt(np.sum(s_vel * s_vel, axis=1, keepdims=True))
        s_vel *= np.maximum(1.0, min_v_std / np.maximum(row_norms, 1e-12))
        np.negative(self.state.v, out=self._y_zupt)
        r_var = float(sigma_vel) ** 2
        self._R_zupt[0, 0] = r_var
        self._R_zupt[1, 1] = r_var
        self._R_zupt[2, 2] = r_var
        return self.update_measurement(self._y_zupt, self._H_zupt, self._R_zupt, chi2_mult=float(chi2_mult))

    def update_floor_distance(self, p_z_meas: float, sigma_z: float = 0.03) -> bool:
        """Direct 1D metric floor distance constraint to lock vertical position p_z."""
        self._y_floor[0] = float(p_z_meas) - float(self.state.p[2])
        self._R_floor[0, 0] = float(sigma_z) ** 2
        return self.update_measurement(self._y_floor, self._H_floor, self._R_floor, chi2_mult=3.0)

    def update_gravity_tilt(self, accel_body: np.ndarray, sigma_acc: float = 0.25) -> bool:
        """Constrain roll/pitch tilt using body-frame specific force during low dynamic acceleration."""
        a_unbiased = np.asarray(accel_body, dtype=np.float64) - self.state.ba
        g_w = self.state.g
        g_norm = float(np.sqrt(float(np.dot(g_w, g_w))))
        a_norm = float(np.sqrt(float(np.dot(a_unbiased, a_unbiased))))
        if abs(a_norm - g_norm) > 0.6 or a_norm < 1e-3:
            return False
        g_body = self.state.R.T @ g_w
        np.add(a_unbiased, g_body, out=self._y_grav)
        gx, gy, gz = float(g_body[0]), float(g_body[1]), float(g_body[2])
        H_g = self._H_grav
        H_g[0, 7] = gz
        H_g[0, 8] = -gy
        H_g[1, 6] = -gz
        H_g[1, 8] = gx
        H_g[2, 6] = gy
        H_g[2, 7] = -gx
        r_var = float(sigma_acc) ** 2
        self._R_grav[0, 0] = r_var
        self._R_grav[1, 1] = r_var
        self._R_grav[2, 2] = r_var
        return self.update_measurement(self._y_grav, H_g, self._R_grav, chi2_mult=3.0)

    def update_measurement(
        self, innovation: np.ndarray, H: np.ndarray, R_cov: np.ndarray, chi2_mult: float = 1.0
    ) -> bool:
        """Update state using measurement innovation with Potter QR update and Chi-square gating.

        When m > I.DIM (23), applies whitening and measurement compression via thin QR to reduce
        the measurement to 23D, turning O(m^3) matrix inversions and large QR updates into fast
        O(m * n^2) operations with mathematical equivalence.

        Returns:
            bool: True if measurement was accepted and updated; False if rejected by gating.
        """
        m = len(innovation)
        S_P = self.S_P
        use_jit = _nba.JIT_ENABLED and _nba.KERNEL_STATUS.get("eskf_update", True)

        if m > I.DIM:
            try:
                # Fast vectorized 2x2 block Cholesky whitening if block-diagonal structure (visual updates)
                if m % 2 == 0 and R_cov.shape == (m, m):
                    diag0 = R_cov.diagonal()
                    sub1 = R_cov.diagonal(-1)
                    L00 = np.sqrt(np.maximum(1e-12, diag0[0::2]))
                    L10 = sub1[0::2] / L00
                    L11 = np.sqrt(np.maximum(1e-12, diag0[1::2] - L10 * L10))

                    yb = innovation.reshape(-1, 2)
                    yw0 = yb[:, 0] / L00
                    yw1 = (yb[:, 1] - L10 * yw0) / L11
                    y_white = np.empty(m, dtype=np.float64)
                    y_white[0::2] = yw0
                    y_white[1::2] = yw1

                    Hw0 = H[0::2] / L00[:, None]
                    Hw1 = (H[1::2] - L10[:, None] * Hw0) / L11[:, None]
                    H_white = np.empty((m, I.DIM), dtype=np.float64)
                    H_white[0::2] = Hw0
                    H_white[1::2] = Hw1
                else:
                    # Fast path if R_cov is diagonal (e.g. odd-sized point/landmark batch)
                    if np.count_nonzero(R_cov) <= m:
                        inv_std = 1.0 / np.sqrt(np.maximum(1e-12, np.diag(R_cov)))
                        H_white = H * inv_std[:, None]
                        y_white = innovation * inv_std
                    else:
                        S_R = np.linalg.cholesky(R_cov)
                        H_white = np.linalg.solve(S_R, H)
                        y_white = np.linalg.solve(S_R, innovation)

                Q1, T_H = np.linalg.qr(H_white, mode="reduced")
                k = T_H.shape[0]  # min(m, I.DIM) == 23
                z1 = Q1.T @ y_white
                z2_sq = float(np.dot(y_white, y_white) - np.dot(z1, z1))

                T_H_SP = T_H @ S_P
                S_meas_comp = T_H_SP @ T_H_SP.T
                S_meas_comp.flat[:: k + 1] += 1.0
                inv_S_z1 = np.linalg.solve(S_meas_comp, z1)
                d_mahalanobis2 = float(z1.T @ inv_S_z1) + max(0.0, z2_sq)

                if d_mahalanobis2 > self.CHI2_THRESHOLD_3D * (m / 3.0) * chi2_mult:
                    return False

                dx = S_P @ (T_H_SP.T @ inv_S_z1)
                self.state.inject(dx)

                if k == I.DIM:
                    mt_T = self._mt_high
                    mt_T[:k, :k] = self._eye23
                    mt_T[:k, k:].fill(0.0)
                else:
                    mt_T = np.zeros((k + I.DIM, k + I.DIM), dtype=np.float64)
                    mt_T[:k, :k] = np.eye(k)
                mt_T[k:, :k] = T_H_SP.T
                mt_T[k:, k:] = S_P.T
                if use_jit and k == I.DIM:
                    R_qr = _nba.nb_qr_r_inplace(mt_T)
                else:
                    R_qr = np.linalg.qr(mt_T, mode="r")
                self.S_P = np.ascontiguousarray(R_qr[k:, k:].T)
                return True
            except (np.linalg.LinAlgError, ValueError):
                return False

        # Low-dimensional measurement (m <= 23, e.g. ZUPT m=3, floor distance m=1, Hub IMU m=3)
        s = self.state
        if use_jit and type(s) is NominalState and (m == 1 or m == 3):
            if S_P.dtype != np.float64 or not S_P.flags.c_contiguous:
                S_P = np.ascontiguousarray(S_P, dtype=np.float64)
                self.S_P = S_P
            if s.R.dtype != np.float64 or not s.R.flags.c_contiguous:
                s.R = np.ascontiguousarray(s.R, dtype=np.float64)
            H_c = (
                H
                if (isinstance(H, np.ndarray) and H.dtype == np.float64 and H.flags.c_contiguous and H.shape == (m, I.DIM))
                else np.ascontiguousarray(H, dtype=np.float64).reshape(m, I.DIM)
            )
            if m == 1:
                accepted, d_td, d_sl = _nba.nb_eskf_update_m1(
                    s.p,
                    s.v,
                    s.R,
                    s.ba,
                    s.bg,
                    s.bg_hub,
                    s.g,
                    S_P,
                    self._mt_m1,
                    H_c,
                    float(innovation[0]),
                    float(R_cov[0, 0]),
                    self.CHI2_THRESHOLD_3D * (1.0 / 3.0) * chi2_mult,
                )
                if accepted:
                    s.td += d_td
                    s.sl += d_sl
                return accepted

            y_c = (
                innovation
                if (
                    isinstance(innovation, np.ndarray)
                    and innovation.dtype == np.float64
                    and innovation.flags.c_contiguous
                    and innovation.shape == (3,)
                )
                else np.ascontiguousarray(innovation, dtype=np.float64).reshape(3)
            )
            R_c = (
                R_cov
                if (
                    isinstance(R_cov, np.ndarray)
                    and R_cov.dtype == np.float64
                    and R_cov.flags.c_contiguous
                    and R_cov.shape == (3, 3)
                )
                else np.ascontiguousarray(R_cov, dtype=np.float64).reshape(3, 3)
            )
            accepted, d_td, d_sl = _nba.nb_eskf_update_m3(
                s.p,
                s.v,
                s.R,
                s.ba,
                s.bg,
                s.bg_hub,
                s.g,
                S_P,
                self._mt_m3,
                H_c,
                y_c,
                R_c,
                self.CHI2_THRESHOLD_3D * chi2_mult,
            )
            if accepted:
                s.td += d_td
                s.sl += d_sl
            return accepted

        H_SP = H @ S_P
        try:
            if m == 1:
                h_sp = H_SP.ravel()
                r00 = float(R_cov[0, 0])
                s0 = float(np.dot(h_sp, h_sp)) + r00
                if not np.isfinite(s0) or s0 <= 1e-18:
                    return False
                y0 = float(innovation[0])
                d_mahalanobis2 = (y0 * y0) / s0
                if d_mahalanobis2 > self.CHI2_THRESHOLD_3D * (1.0 / 3.0) * chi2_mult:
                    return False
                dx = (S_P @ h_sp) * (y0 / s0)
                self.state.inject(dx)

                mt_T = self._mt_m1
                mt_T[0, 0] = np.sqrt(max(r00, 1e-12))
                mt_T[1:, 0] = h_sp
                mt_T[1:, 1:] = S_P.T
                R_qr = np.linalg.qr(mt_T, mode="r")
                self.S_P = R_qr[1:, 1:].T
                return True

            S_meas = H_SP @ H_SP.T + R_cov
            if m == 3:
                a00, a01, a02 = float(S_meas[0, 0]), float(S_meas[0, 1]), float(S_meas[0, 2])
                a10, a11, a12 = float(S_meas[1, 0]), float(S_meas[1, 1]), float(S_meas[1, 2])
                a20, a21, a22 = float(S_meas[2, 0]), float(S_meas[2, 1]), float(S_meas[2, 2])
                c00 = a11 * a22 - a12 * a21
                c01 = a12 * a20 - a10 * a22
                c02 = a10 * a21 - a11 * a20
                det = a00 * c00 + a01 * c01 + a02 * c02
                if not np.isfinite(det) or det <= 1e-18:
                    return False
                inv_det = 1.0 / det
                S_inv = np.array(
                    [
                        [c00 * inv_det, (a02 * a21 - a01 * a22) * inv_det, (a01 * a12 - a02 * a11) * inv_det],
                        [c01 * inv_det, (a00 * a22 - a02 * a20) * inv_det, (a02 * a10 - a00 * a12) * inv_det],
                        [c02 * inv_det, (a01 * a20 - a00 * a21) * inv_det, (a00 * a11 - a01 * a10) * inv_det],
                    ],
                    dtype=np.float64,
                )
                invS_y = S_inv @ innovation
                d_mahalanobis2 = float(innovation @ invS_y)
                if d_mahalanobis2 > self.CHI2_THRESHOLD_3D * chi2_mult:
                    return False
                dx = S_P @ (H_SP.T @ invS_y)
                self.state.inject(dx)

                mt_T = self._mt_m3
                if (
                    abs(float(R_cov[0, 1])) <= 1e-15
                    and abs(float(R_cov[0, 2])) <= 1e-15
                    and abs(float(R_cov[1, 0])) <= 1e-15
                    and abs(float(R_cov[1, 2])) <= 1e-15
                    and abs(float(R_cov[2, 0])) <= 1e-15
                    and abs(float(R_cov[2, 1])) <= 1e-15
                    and float(R_cov[0, 0]) > 0.0
                    and float(R_cov[1, 1]) > 0.0
                    and float(R_cov[2, 2]) > 0.0
                ):
                    mt_T[:3, :3].fill(0.0)
                    mt_T[0, 0] = np.sqrt(float(R_cov[0, 0]))
                    mt_T[1, 1] = np.sqrt(float(R_cov[1, 1]))
                    mt_T[2, 2] = np.sqrt(float(R_cov[2, 2]))
                else:
                    mt_T[:3, :3] = np.linalg.cholesky(R_cov).T
                mt_T[3:, :3] = H_SP.T
                mt_T[3:, 3:] = S_P.T
                R_qr = np.linalg.qr(mt_T, mode="r")
                self.S_P = R_qr[3:, 3:].T
                return True

            invS_y = np.linalg.solve(S_meas, innovation)
            d_mahalanobis2 = float(innovation @ invS_y)
            if d_mahalanobis2 > self.CHI2_THRESHOLD_3D * (m / 3.0) * chi2_mult:
                return False
            dx = S_P @ (H_SP.T @ invS_y)
            self.state.inject(dx)

            mt_T = np.zeros((I.DIM + m, I.DIM + m), dtype=np.float64)
            mt_T[:m, :m] = np.linalg.cholesky(R_cov).T
            mt_T[m:, :m] = H_SP.T
            mt_T[m:, m:] = S_P.T
            R_qr = np.linalg.qr(mt_T, mode="r")
            self.S_P = R_qr[m:, m:].T
            return True
        except (np.linalg.LinAlgError, ValueError):
            return False

    @property
    def P(self) -> np.ndarray:
        return self.S_P @ self.S_P.T

    def update_visual(self, innovation: np.ndarray, H: np.ndarray, R_cov: np.ndarray) -> bool:
        return self.update_measurement(innovation, H, R_cov)

    def update_lidar(self, innovation: np.ndarray, H: np.ndarray, R_cov: np.ndarray) -> bool:
        return self.update_measurement(innovation, H, R_cov)

    def update_hub_imu(self, innovation: np.ndarray, H: np.ndarray, R_cov: np.ndarray) -> bool:
        return self.update_measurement(innovation, H, R_cov)

    def get_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.state.p.copy(), self.state.q


ESKF = SRESKF

