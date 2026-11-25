import logging
import time
from typing import Any
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as splinalg
from scipy.optimize import least_squares

from app.services.vio_core import numba_accelerated as _nba
from app.services.vio_core.math_utils import right_jacobian_so3, skew_symmetric, so3_exp, so3_log

logger = logging.getLogger(__name__)

MIN_LOOP_WIN_GAP = 2


class PoseGraphOptimizer:
    """Pose Graph Optimizer on SE(3) manifold with Gauge Anchoring on Pose 0."""

    def __init__(self) -> None:
        # Dict storing keyframe nodes: kf_id -> (R (3x3), t (3,))
        self.nodes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        # Initial prior pose for node 0 anchor
        self.prior_pose_0: tuple[np.ndarray, np.ndarray] | None = None
        # List of edges: tuple (i, j, R_meas, t_meas, information_matrix)
        self.edges: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []

    def add_node(self, kf_id: int, R: np.ndarray, t: np.ndarray) -> None:
        """Adds or updates a keyframe node pose in the graph.

        Args:
            kf_id: Keyframe ID.
            R: 3x3 rotation matrix.
            t: 3D position vector.
        """
        R_copy = R.copy()
        t_copy = t.copy().reshape(3)
        self.nodes[kf_id] = (R_copy, t_copy)

        if kf_id == 0 and self.prior_pose_0 is None:
            self.prior_pose_0 = (R_copy.copy(), t_copy.copy())

    def add_keyframe_pose(self, kf_id: int, R: np.ndarray, t: np.ndarray) -> None:
        """Alias for add_node."""
        self.add_node(kf_id, R, t)

    def add_odometry_edge(
        self,
        i: int,
        j: int,
        R_ij: np.ndarray,
        t_ij: np.ndarray,
        information: np.ndarray | None = None,
    ) -> None:
        """Adds a sequential odometry edge between keyframe i and keyframe j.

        Args:
            i: Start keyframe ID.
            j: End keyframe ID.
            R_ij: Measured 3x3 relative rotation from i to j.
            t_ij: Measured 3D relative translation from i to j.
            information: 6x6 information matrix. Defaults to Identity(6).
        """
        if information is None:
            information = 10.0 * np.eye(6, dtype=np.float64)
        self.edges.append((i, j, R_ij.copy(), t_ij.copy().reshape(3), information.copy()))

    def add_loop_edge(
        self,
        i: int,
        j: int,
        R_ij: np.ndarray,
        t_ij: np.ndarray,
        information: np.ndarray | None = None,
        max_trans: float = 6.0,
    ) -> None:
        """Adds a loop closure edge between keyframe i and keyframe j with sanity validation.

        Args:
            i: Start keyframe ID.
            j: End keyframe ID.
            R_ij: Measured 3x3 relative rotation from i to j.
            t_ij: Measured 3D relative translation from i to j.
            information: 6x6 information matrix. Defaults to Identity(6).
            max_trans: Maximum plausible translation in meters (rejects degenerate PnP).
        """
        R_arr = np.asarray(R_ij, dtype=np.float64)
        t_arr = np.asarray(t_ij, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(R_arr)) or not np.all(np.isfinite(t_arr)):
            return
        if float(np.linalg.norm(t_arr)) > max_trans:
            return
        if information is None:
            information = np.eye(6, dtype=np.float64)
        self.edges.append((i, j, R_arr.copy(), t_arr.copy(), information.copy()))

    def add_planar_edge(
        self,
        i: int,
        j: int,
        n_i: np.ndarray,
        delta_d: float,
        weight: float = 100.0,
        max_shift: float = 2.0,
    ) -> None:
        """Adds a 1D coplanar wall/floor/ceiling constraint between keyframe i and keyframe j.

        Constrains the relative displacement between node i and node j along unit normal n_i
        (expressed in node i's local frame) to shift by delta_d, while leaving orthogonal
        translations and rotations unconstrained on this edge.
        """
        if i not in self.nodes or j not in self.nodes:
            return
        n_arr = np.asarray(n_i, dtype=np.float64).reshape(3)
        n_norm = float(np.linalg.norm(n_arr))
        if not np.isfinite(n_norm) or n_norm < 1e-6 or not np.isfinite(delta_d):
            return
        n_unit = n_arr / n_norm
        R_i, t_i = self.nodes[i]
        R_j, t_j = self.nodes[j]
        eff_max_shift = max(float(max_shift), 2.0 * float(np.linalg.norm(t_j - t_i)))
        if abs(float(delta_d)) > eff_max_shift:
            return
        R_ij = R_i.T @ R_j
        t_ij = R_i.T @ (t_j - t_i) + float(delta_d) * n_unit
        Omega = np.zeros((6, 6), dtype=np.float64)
        Omega[0:3, 0:3] = float(weight) * np.outer(n_unit, n_unit)
        self.edges.append((i, j, R_ij, t_ij, Omega))

    def _inverse_right_jacobian_so3(self, phi: np.ndarray) -> np.ndarray:
        """Inverse of SO(3) Right Jacobian Jr_inv(phi)."""
        angle = np.linalg.norm(phi)
        if angle < 1e-8:
            return np.eye(3) + 0.5 * skew_symmetric(phi)
        axis = phi / angle
        K = skew_symmetric(axis)
        cot_half = 1.0 / np.tan(angle / 2.0)
        return (
            (angle / 2.0) * cot_half * np.eye(3)
            + 0.5 * K
            + (1.0 - (angle / 2.0) * cot_half) * np.outer(axis, axis)
        )

    def optimize(
        self,
        max_iterations: int = 20,
        tol: float = 1e-6,
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Performs Gauss-Newton SE(3) pose graph optimization with Gauge Anchoring on Pose 0.

        Args:
            max_iterations: Maximum Gauss-Newton iterations.
            tol: Convergence tolerance on step norm.

        Returns:
            dict mapping kf_id -> (R_opt, t_opt).
        """
        if not self.nodes:
            return {}

        node_ids = sorted(list(self.nodes.keys()))
        id_to_idx = {kf_id: idx for idx, kf_id in enumerate(node_ids)}
        N = len(node_ids)
        M = 6 * N

        # Pose 0 Anchor Information Matrix Omega_0 = 10^9 * I_6
        Omega_0 = 1e9 * np.eye(6, dtype=np.float64)

        # Only normalize translation scale when dimensionless planar edges are present;
        # pure 6-DoF SE(3) graphs carry physical (m^-2, rad^-2) information weights and
        # scaling t by 1/s_graph without scaling Omega_t distorts rotation vs translation torque by 1/s_graph^2.
        has_planar_edges = any(
            float(np.max(np.abs(Om[3:6, 3:6]))) < 1e-12 for _, _, _, _, Om in self.edges
        )
        if has_planar_edges:
            odo_lengths = [
                float(np.linalg.norm(t_m))
                for i_e, j_e, _, t_m, _ in self.edges
                if abs(j_e - i_e) == 1 and float(np.linalg.norm(t_m)) > 1e-6
            ]
            if odo_lengths:
                s_graph = float(np.mean(odo_lengths))
            elif len(node_ids) > 1:
                pts_n = np.array([self.nodes[k][1] for k in node_ids], dtype=np.float64)
                s_graph = max(
                    float(np.sqrt(np.mean(np.sum((pts_n - np.mean(pts_n, axis=0)) ** 2, axis=1)))),
                    1e-6,
                )
            else:
                s_graph = 1.0
        else:
            s_graph = 1.0
        inv_s_graph = 1.0 / max(s_graph, 1e-9)
        delta_huber = 1.5
        lambda_lm = 1e-3

        if _nba.JIT_ENABLED and _nba.KERNEL_STATUS.get("pgo", True):
            R_nodes = np.empty((N, 3, 3), dtype=np.float64)
            t_nodes = np.empty((N, 3), dtype=np.float64)
            for idx, k in enumerate(node_ids):
                R_k, t_k = self.nodes[k]
                R_nodes[idx] = R_k
                t_nodes[idx] = t_k * inv_s_graph

            valid_edges = [
                (id_to_idx[i_e], id_to_idx[j_e], R_m, t_m, Om, 1 if abs(j_e - i_e) > 1 else 0)
                for i_e, j_e, R_m, t_m, Om in self.edges
                if i_e in id_to_idx and j_e in id_to_idx
            ]
            n_valid = len(valid_edges)
            e_i = np.empty(n_valid, dtype=np.int64)
            e_j = np.empty(n_valid, dtype=np.int64)
            e_Rm = np.empty((n_valid, 3, 3), dtype=np.float64)
            e_tm = np.empty((n_valid, 3), dtype=np.float64)
            e_Om = np.empty((n_valid, 6, 6), dtype=np.float64)
            e_is_loop = np.empty(n_valid, dtype=np.uint8)
            for idx, (ii, jj, R_m, t_m, Om, is_lp) in enumerate(valid_edges):
                e_i[idx] = ii
                e_j[idx] = jj
                e_Rm[idx] = R_m
                e_tm[idx] = t_m * inv_s_graph
                e_Om[idx] = Om
                e_is_loop[idx] = is_lp

            has_prior0 = (0 in id_to_idx) and (self.prior_pose_0 is not None)
            if has_prior0:
                idx0 = id_to_idx[0]
                R0p = np.ascontiguousarray(self.prior_pose_0[0], dtype=np.float64)
                t0p = np.ascontiguousarray(self.prior_pose_0[1] * inv_s_graph, dtype=np.float64)
            else:
                idx0 = 0
                R0p = np.eye(3, dtype=np.float64)
                t0p = np.zeros(3, dtype=np.float64)

            curr_cost = _nba.nb_pgo_cost(
                R_nodes,
                t_nodes,
                e_i,
                e_j,
                e_Rm,
                e_tm,
                e_Om,
                e_is_loop,
                delta_huber,
                has_prior0,
                idx0,
                R0p,
                t0p,
                Omega_0,
            )

            use_dense = M < 600
            b = np.zeros(M, dtype=np.float64)
            if use_dense:
                H_mat = np.zeros((M, M), dtype=np.float64)
                coo_rows = np.empty(0, dtype=np.int32)
                coo_cols = np.empty(0, dtype=np.int32)
                coo_vals = np.empty(0, dtype=np.float64)
                diag_idx = np.diag_indices(M)
            else:
                H_mat = np.empty((0, 0), dtype=np.float64)
                max_nnz = 144 * n_valid + (36 if has_prior0 else 0) + M
                coo_rows = np.empty(max_nnz, dtype=np.int32)
                coo_cols = np.empty(max_nnz, dtype=np.int32)
                coo_vals = np.empty(max_nnz, dtype=np.float64)
                diag_idx = np.arange(M, dtype=np.int32)

            R_saved = R_nodes.copy()
            t_saved = t_nodes.copy()
            max_step = max(300.0, np.sqrt(N) * 20.0)

            for iteration in range(max_iterations):
                cursor = _nba.nb_pgo_build_system(
                    R_nodes,
                    t_nodes,
                    e_i,
                    e_j,
                    e_Rm,
                    e_tm,
                    e_Om,
                    e_is_loop,
                    delta_huber,
                    has_prior0,
                    idx0,
                    R0p,
                    t0p,
                    Omega_0,
                    use_dense,
                    H_mat,
                    coo_rows,
                    coo_cols,
                    coo_vals,
                    b,
                )

                dx = None
                if use_dense:
                    H_mat[diag_idx] += lambda_lm
                    try:
                        dx = np.linalg.solve(H_mat, -b)
                    except Exception:
                        try:
                            dx = np.linalg.lstsq(H_mat, -b, rcond=1e-5)[0]
                        except Exception:
                            break
                else:
                    end_nnz = cursor + M
                    coo_rows[cursor:end_nnz] = diag_idx
                    coo_cols[cursor:end_nnz] = diag_idx
                    coo_vals[cursor:end_nnz] = lambda_lm
                    H_csr = sp.coo_matrix(
                        (coo_vals[:end_nnz], (coo_rows[:end_nnz], coo_cols[:end_nnz])),
                        shape=(M, M),
                        dtype=np.float64,
                    ).tocsr()
                    try:
                        dx = splinalg.spsolve(H_csr, -b)
                    except Exception:
                        try:
                            H_dense = H_csr.toarray()
                            dx = np.linalg.lstsq(H_dense, -b, rcond=1e-5)[0]
                        except Exception:
                            break

                if dx is None or not np.all(np.isfinite(dx)):
                    break

                step_norm = float(np.linalg.norm(dx))
                logger.info("PGO iter %d: step_norm=%.3f, max_step=%.1f", iteration, step_norm, max_step)
                if not np.isfinite(step_norm) or step_norm > max_step:
                    logger.warning("PGO step norm exceeded: %.3f > %.1f", step_norm, max_step)
                    break
                if step_norm < tol:
                    _nba.nb_pgo_update_nodes(R_nodes, t_nodes, dx)
                    break

                dx_2d = dx.reshape(N, 6)
                max_dp = float(np.max(np.linalg.norm(dx_2d[:, :3], axis=1)))
                max_dphi = float(np.max(np.linalg.norm(dx_2d[:, 3:], axis=1)))

                step_scale = 1.0
                if max_dphi > 0.50:
                    step_scale = min(step_scale, 0.50 / max_dphi)
                if max_dp > 0.80:
                    step_scale = min(step_scale, 0.80 / max_dp)

                np.copyto(R_saved, R_nodes)
                np.copyto(t_saved, t_nodes)
                _nba.nb_pgo_update_nodes(R_nodes, t_nodes, dx * step_scale)
                new_cost = _nba.nb_pgo_cost(
                    R_nodes,
                    t_nodes,
                    e_i,
                    e_j,
                    e_Rm,
                    e_tm,
                    e_Om,
                    e_is_loop,
                    delta_huber,
                    has_prior0,
                    idx0,
                    R0p,
                    t0p,
                    Omega_0,
                )
                if new_cost <= curr_cost + 1e-6:
                    curr_cost = new_cost
                    lambda_lm = max(1e-4, lambda_lm * 0.5)
                else:
                    np.copyto(R_nodes, R_saved)
                    np.copyto(t_nodes, t_saved)
                    lambda_lm = min(1e4, lambda_lm * 10.0)

            for idx, k in enumerate(node_ids):
                self.nodes[k] = (R_nodes[idx].copy(), t_nodes[idx] * s_graph)
            return self.nodes

        for k in node_ids:
            R_k, t_k = self.nodes[k]
            self.nodes[k] = (R_k, t_k * inv_s_graph)
        prior_0_scaled = (
            (self.prior_pose_0[0], self.prior_pose_0[1] * inv_s_graph)
            if self.prior_pose_0 is not None
            else None
        )
        edges_scaled = [
            (i_e, j_e, R_m, t_m * inv_s_graph, Om)
            for i_e, j_e, R_m, t_m, Om in self.edges
        ]

        b = np.zeros(M, dtype=np.float64)

        def _eval_cost() -> float:
            total_c = 0.0
            for i_e, j_e, R_m, t_m, Om in edges_scaled:
                if i_e not in id_to_idx or j_e not in id_to_idx:
                    continue
                R_ie, t_ie = self.nodes[i_e]
                R_je, t_je = self.nodes[j_e]
                R_er = R_m.T @ R_ie.T @ R_je
                t_er = R_m.T @ (R_ie.T @ (t_je - t_ie) - t_m)
                phi_er = so3_log(R_er)
                e_vec = np.hstack([t_er, phi_er])
                if abs(j_e - i_e) > 1:
                    en = float(np.linalg.norm(e_vec))
                    wh = min(1.0, delta_huber / max(en, 1e-9))
                    Om_e = Om * wh
                else:
                    Om_e = Om
                total_c += 0.5 * float(e_vec @ Om_e @ e_vec)
            if 0 in id_to_idx and prior_0_scaled is not None:
                R_0p, t_0p = prior_0_scaled
                R_0c, t_0c = self.nodes[0]
                e_0v = np.hstack([t_0c - t_0p, so3_log(R_0p.T @ R_0c)])
                total_c += 0.5 * float(e_0v @ Omega_0 @ e_0v)
            return total_c

        curr_cost = _eval_cost()

        use_dense = M < 600
        if not use_dense:
            r6, c6 = np.meshgrid(np.arange(6, dtype=np.int32), np.arange(6, dtype=np.int32), indexing="ij")
            r6 = r6.ravel()
            c6 = c6.ravel()

        for iteration in range(max_iterations):
            if use_dense:
                H_mat = np.zeros((M, M), dtype=np.float64)
            else:
                row_blocks = []
                col_blocks = []
                val_blocks = []
            b = np.zeros(M, dtype=np.float64)

            # 1. Accumulate edge residuals and Jacobians
            for i, j, R_meas, t_meas, Omega in edges_scaled:
                if i not in id_to_idx or j not in id_to_idx:
                    continue

                idx_i = 6 * id_to_idx[i]
                idx_j = 6 * id_to_idx[j]

                R_i, t_i = self.nodes[i]
                R_j, t_j = self.nodes[j]

                # T_err = T_meas^-1 * T_i^-1 * T_j
                R_err = R_meas.T @ R_i.T @ R_j
                t_err = R_meas.T @ (R_i.T @ (t_j - t_i) - t_meas)
                phi_err = so3_log(R_err)

                e_ij = np.hstack([t_err, phi_err])  # 6D error vector
                is_loop = abs(j - i) > 1

                # Jacobians
                Jr_inv_err = self._inverse_right_jacobian_so3(phi_err)
                Jl_inv_err = Jr_inv_err.T

                J_j = np.zeros((6, 6), dtype=np.float64)
                J_j[0:3, 0:3] = R_meas.T @ R_i.T
                J_j[3:6, 3:6] = Jr_inv_err

                J_i = np.zeros((6, 6), dtype=np.float64)
                J_i[0:3, 0:3] = -R_meas.T @ R_i.T
                J_i[0:3, 3:6] = R_meas.T @ skew_symmetric(R_i.T @ (t_j - t_i))
                J_i[3:6, 3:6] = -Jl_inv_err @ R_meas.T

                # Huber robust cost on loop edges (abs(j - i) > 1)
                if is_loop:
                    e_norm = float(np.linalg.norm(e_ij))
                    w_huber = min(1.0, delta_huber / max(e_norm, 1e-9))
                    Omega_eff = Omega * w_huber
                else:
                    Omega_eff = Omega

                # Accumulate linear system H dx = -b
                JtO_i = J_i.T @ Omega_eff
                JtO_j = J_j.T @ Omega_eff
                b[idx_i : idx_i + 6] += JtO_i @ e_ij
                b[idx_j : idx_j + 6] += JtO_j @ e_ij

                H_ii = JtO_i @ J_i
                H_ij = JtO_i @ J_j
                H_ji = JtO_j @ J_i
                H_jj = JtO_j @ J_j
                if use_dense:
                    H_mat[idx_i : idx_i + 6, idx_i : idx_i + 6] += H_ii
                    H_mat[idx_i : idx_i + 6, idx_j : idx_j + 6] += H_ij
                    H_mat[idx_j : idx_j + 6, idx_i : idx_i + 6] += H_ji
                    H_mat[idx_j : idx_j + 6, idx_j : idx_j + 6] += H_jj
                else:
                    row_blocks.extend((r6 + idx_i, r6 + idx_i, r6 + idx_j, r6 + idx_j))
                    col_blocks.extend((c6 + idx_i, c6 + idx_j, c6 + idx_i, c6 + idx_j))
                    val_blocks.extend((H_ii.ravel(), H_ij.ravel(), H_ji.ravel(), H_jj.ravel()))

            # 2. Accumulate Anchor Prior on Pose 0
            if 0 in id_to_idx and prior_0_scaled is not None:
                idx_0 = 6 * id_to_idx[0]
                R_0_prior, t_0_prior = prior_0_scaled
                R_0_curr, t_0_curr = self.nodes[0]

                e_0_t = t_0_curr - t_0_prior
                e_0_r = so3_log(R_0_prior.T @ R_0_curr)
                e_0 = np.hstack([e_0_t, e_0_r])

                b[idx_0 : idx_0 + 6] += Omega_0 @ e_0
                if use_dense:
                    H_mat[idx_0 : idx_0 + 6, idx_0 : idx_0 + 6] += Omega_0
                else:
                    row_blocks.append(r6 + idx_0)
                    col_blocks.append(c6 + idx_0)
                    val_blocks.append(Omega_0.ravel())

            # Solve linear system H dx = -b with Levenberg-Marquardt regularizer
            dx = None
            if use_dense:
                H_mat[np.diag_indices(M)] += lambda_lm
                try:
                    dx = np.linalg.solve(H_mat, -b)
                except Exception:
                    try:
                        dx = np.linalg.lstsq(H_mat, -b, rcond=1e-5)[0]
                    except Exception:
                        break
            else:
                diag_idx = np.arange(M, dtype=np.int32)
                row_blocks.append(diag_idx)
                col_blocks.append(diag_idx)
                val_blocks.append(np.full(M, lambda_lm, dtype=np.float64))
                H_csr = sp.coo_matrix(
                    (np.concatenate(val_blocks), (np.concatenate(row_blocks), np.concatenate(col_blocks))),
                    shape=(M, M),
                    dtype=np.float64,
                ).tocsr()
                try:
                    dx = splinalg.spsolve(H_csr, -b)
                except Exception:
                    try:
                        H_dense = H_csr.toarray()
                        dx = np.linalg.lstsq(H_dense, -b, rcond=1e-5)[0]
                    except Exception:
                        break

            if dx is None or not np.all(np.isfinite(dx)):
                break

            step_norm = float(np.linalg.norm(dx))
            max_step = max(300.0, np.sqrt(N) * 20.0)
            logger.info("PGO iter %d: step_norm=%.3f, max_step=%.1f", iteration, step_norm, max_step)
            if not np.isfinite(step_norm) or step_norm > max_step:
                logger.warning("PGO step norm exceeded: %.3f > %.1f", step_norm, max_step)
                break
            if step_norm < tol:
                self._update_nodes(node_ids, id_to_idx, dx)
                break

            max_dphi = 0.0
            max_dp = 0.0
            for kf_id in node_ids:
                idx_k = 6 * id_to_idx[kf_id]
                dp_n = float(np.linalg.norm(dx[idx_k : idx_k + 3]))
                dphi_n = float(np.linalg.norm(dx[idx_k + 3 : idx_k + 6]))
                if dp_n > max_dp:
                    max_dp = dp_n
                if dphi_n > max_dphi:
                    max_dphi = dphi_n

            step_scale = 1.0
            if max_dphi > 0.50:
                step_scale = min(step_scale, 0.50 / max_dphi)
            if max_dp > 0.80:
                step_scale = min(step_scale, 0.80 / max_dp)

            saved_nodes = {k: (v[0].copy(), v[1].copy()) for k, v in self.nodes.items()}
            self._update_nodes(node_ids, id_to_idx, dx * step_scale)
            new_cost = _eval_cost()
            if new_cost <= curr_cost + 1e-6:
                curr_cost = new_cost
                lambda_lm = max(1e-4, lambda_lm * 0.5)
            else:
                self.nodes = saved_nodes
                lambda_lm = min(1e4, lambda_lm * 10.0)

        for k in node_ids:
            R_k, t_k = self.nodes[k]
            self.nodes[k] = (R_k, t_k * s_graph)

        return self.nodes

    def _update_nodes(
        self,
        node_ids: list[int],
        id_to_idx: dict[int, int],
        dx: np.ndarray,
    ) -> None:
        """Applies manifold updates dx to node poses."""
        for kf_id in node_ids:
            idx = 6 * id_to_idx[kf_id]
            dp = dx[idx : idx + 3]
            dphi = dx[idx + 3 : idx + 6]
            if not np.all(np.isfinite(dp)) or not np.all(np.isfinite(dphi)):
                continue

            R_curr, t_curr = self.nodes[kf_id]
            t_updated = t_curr + dp
            R_updated = R_curr @ so3_exp(dphi)
            if np.all(np.isfinite(t_updated)) and np.all(np.isfinite(R_updated)):
                self.nodes[kf_id] = (R_updated, t_updated)


def apply_pgo_se3_interpolation(
    times: np.ndarray,
    R_filter: np.ndarray,
    t_filter: np.ndarray,
    node_times: np.ndarray,
    R_opt: np.ndarray,
    t_opt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Applies SE(3) pose graph optimization correction spline to filter poses.

    For each PGO node k:
        Delta_T_k = T_opt_k @ inv(T_filter_k)
        xi_k = (so3_log(Delta_R_k), Delta_t_k)

    For camera time t between node k and node k+1:
        tau = (t - t_k) / (t_{k+1} - t_k)
        xi(tau) = (1 - tau) * xi_k + tau * xi_{k+1}
        T_out(t) = exp(xi(tau)) @ T_filter(t)

    Handles boundary clamping:
        for t <= node_times[0], uses Delta_T_0
        for t >= node_times[-1], uses Delta_T_{K-1}

    Args:
        times: (N,) camera frame timestamps in seconds.
        R_filter: (N, 3, 3) rotation matrices from filter.
        t_filter: (N, 3) translations from filter.
        node_times: (K,) node timestamps in seconds.
        R_opt: (K, 3, 3) optimized rotation matrices at nodes.
        t_opt: (K, 3) optimized translations at nodes.

    Returns:
        R_out: (N, 3, 3) corrected rotation matrices.
        t_out: (N, 3) corrected translations.
    """
    times = np.asarray(times, dtype=np.float64)
    R_filter = np.asarray(R_filter, dtype=np.float64)
    t_filter = np.asarray(t_filter, dtype=np.float64)
    node_times = np.asarray(node_times, dtype=np.float64)
    R_opt = np.asarray(R_opt, dtype=np.float64)
    t_opt = np.asarray(t_opt, dtype=np.float64)

    N = len(times)
    if N == 0:
        return np.empty((0, 3, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    K = len(node_times)
    if K == 0:
        return R_filter.copy(), t_filter.copy()

    # Find or interpolate filter poses at node timestamps
    R_node_f = np.zeros((K, 3, 3), dtype=np.float64)
    t_node_f = np.zeros((K, 3), dtype=np.float64)
    for k, nt in enumerate(node_times):
        idx = int(np.argmin(np.abs(times - nt)))
        if np.abs(times[idx] - nt) < 1e-4 or N == 1:
            R_node_f[k] = R_filter[idx]
            t_node_f[k] = t_filter[idx]
        else:
            t_node_f[k] = np.array([np.interp(nt, times, t_filter[:, c]) for c in range(3)])
            R_node_f[k] = R_filter[idx]

    R_out = np.zeros_like(R_filter)
    t_out = np.zeros_like(t_filter)

    if K == 1:
        delta_R_0 = R_opt[0] @ R_node_f[0].T
        delta_t_0 = t_opt[0] - t_node_f[0]
        for i in range(N):
            R_out[i] = delta_R_0 @ R_filter[i]
            disp_0 = t_filter[i] - t_node_f[0]
            t_out[i] = t_opt[0] + delta_R_0 @ disp_0
        return R_out, t_out

    delta_R = np.zeros((K, 3, 3), dtype=np.float64)
    omega = np.zeros((K, 3), dtype=np.float64)

    for k in range(K):
        delta_R[k] = R_opt[k] @ R_node_f[k].T
        omega[k] = so3_log(delta_R[k])

    t_start = node_times[0]
    t_end = node_times[-1]

    for i in range(N):
        t_curr = times[i]
        if t_curr <= t_start:
            R_delta = delta_R[0]
            disp = t_filter[i] - t_node_f[0]
            delta_t_0 = t_opt[0] - t_node_f[0]
            t_out[i] = t_node_f[0] + delta_t_0 + R_delta @ disp
        elif t_curr >= t_end:
            R_delta = delta_R[-1]
            disp = t_filter[i] - t_node_f[-1]
            delta_t_end = t_opt[-1] - t_node_f[-1]
            t_out[i] = t_node_f[-1] + delta_t_end + R_delta @ disp
        else:
            k = int(np.searchsorted(node_times, t_curr, side="right") - 1)
            k = max(0, min(k, K - 2))
            dt = node_times[k + 1] - node_times[k]
            tau = (t_curr - node_times[k]) / dt if dt > 1e-9 else 0.0
            tau = max(0.0, min(1.0, tau))

            omega_interp = (1.0 - tau) * omega[k] + tau * omega[k + 1]
            R_delta = so3_exp(omega_interp)

            # Node endpoints with rotational displacement
            p_rot_k = t_node_f[k]
            p_rot_next = t_node_f[k] + delta_R[k + 1] @ (t_node_f[k + 1] - t_node_f[k])

            # Residual translation corrections at endpoints
            delta_t_k = t_opt[k] - p_rot_k
            delta_t_next = t_opt[k + 1] - p_rot_next

            # Interpolated residual translation
            v_interp = (1.0 - tau) * delta_t_k + tau * delta_t_next

            # Rotated displacement for intermediate frame i
            disp = t_filter[i] - t_node_f[k]
            p_rot_i = t_node_f[k] + R_delta @ disp

            t_out[i] = p_rot_i + v_interp

        R_out[i] = R_delta @ R_filter[i]

    if not np.all(np.isfinite(R_out)) or not np.all(np.isfinite(t_out)):
        return R_filter.copy(), t_filter.copy()

    return R_out, t_out


def _resolve_intrinsic_scale(
    p_v: np.ndarray,
    d_arr: np.ndarray,
    s_arr: np.ndarray,
    s_scale: float = 1.0,
) -> float:
    """Resolves effective horizontal metric scale factor purely from passed-in arrays (strictly 1-homogeneous)."""
    d_pos = d_arr[(s_arr == 5) & np.isfinite(d_arr) & (d_arr > 0.0)]
    if len(d_pos) > 0:
        return float(np.percentile(d_pos, 90.0))
    if len(p_v) > 1:
        rms_in = float(np.sqrt(np.mean(np.sum((p_v - np.mean(p_v, axis=0)) ** 2, axis=1))))
        if rms_in > 1e-6:
            return 2.5 * rms_in
    return max(float(s_scale), 1e-6)


def _wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _tangent_span_iou_1d(
    span_a: tuple[float, float] | list[float],
    span_b: tuple[float, float] | list[float],
) -> float:
    """Computes 1D Intersection-over-Union (IoU_1D) between two tangent intervals."""
    a0, a1 = float(min(span_a[0], span_a[1])), float(max(span_a[0], span_a[1]))
    b0, b1 = float(min(span_b[0], span_b[1])), float(max(span_b[0], span_b[1]))
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    if union <= 1e-9:
        return 0.0
    return float(inter / union)


def _rays_penetrate_plane_2d(
    ray_origins_xy: np.ndarray,
    ray_hits_xy: np.ndarray,
    plane_alpha: float,
    plane_d: float,
    tangent_span: tuple[float, float],
) -> bool:
    """Checks if any 2D ray segment (origin -> hit) strictly penetrates a candidate wall plane within its tangent span."""
    origins = np.asarray(ray_origins_xy, dtype=np.float64)
    hits = np.asarray(ray_hits_xy, dtype=np.float64)
    if origins.ndim != 2 or hits.ndim != 2 or origins.shape != hits.shape or len(origins) == 0:
        return False
    n_vec = np.array([np.cos(plane_alpha), np.sin(plane_alpha)], dtype=np.float64)
    t_vec = np.array([-np.sin(plane_alpha), np.cos(plane_alpha)], dtype=np.float64)
    s_o = origins @ n_vec - float(plane_d)
    s_h = hits @ n_vec - float(plane_d)
    ray_len = np.maximum(np.linalg.norm(hits - origins, axis=1), 1e-9)
    eps_ray = 0.005 * ray_len
    # Strict straddling: origin and endpoint lie on opposite sides of the plane beyond scale-homogeneous sensor margin
    straddle = (s_o * s_h < 0.0) & (np.abs(s_o) > eps_ray) & (np.abs(s_h) > eps_ray)
    if not np.any(straddle):
        return False
    denom = s_o[straddle] - s_h[straddle]
    t_cross = s_o[straddle] / np.where(np.abs(denom) > 1e-9, denom, 1e-9)
    valid_t = (t_cross > 0.01) & (t_cross < 0.99)
    if not np.any(valid_t):
        return False
    pts_cross = origins[straddle][valid_t] + t_cross[valid_t, None] * (
        hits[straddle][valid_t] - origins[straddle][valid_t]
    )
    proj_t = pts_cross @ t_vec
    s_min, s_max = float(min(tangent_span[0], tangent_span[1])), float(max(tangent_span[0], tangent_span[1]))
    return bool(np.any((proj_t >= s_min) & (proj_t <= s_max)))


def _has_one_way_ray_penetration(pk: dict, pl: dict) -> bool:
    """Evaluates Condition 3: one-way cross-visibility ray penetration between candidate planes pk and pl.
    Physically, rays to the rear ghost wall penetrate through the foreground ghost wall (one-way),
    whereas true L-shape step walls have zero cross-penetration (False/False)."""
    if bool(pk.get("has_visibility_violation", False)) or bool(pl.get("has_visibility_violation", False)):
        return True
    if "ray_origins_xy" in pk and "ray_hits_xy" in pk:
        if _rays_penetrate_plane_2d(
            pk["ray_origins_xy"], pk["ray_hits_xy"], float(pl["alpha"]), float(pl["d"]), pl["tangent_span"]
        ):
            return True
    if "ray_origins_xy" in pl and "ray_hits_xy" in pl:
        if _rays_penetrate_plane_2d(
            pl["ray_origins_xy"], pl["ray_hits_xy"], float(pk["alpha"]), float(pk["d"]), pk["tangent_span"]
        ):
            return True
    return False


def collapse_double_wall_planes_em(
    planes: list[dict],
    num_em_iters: int = 3,
    *,
    max_angle_diff_deg: float = 18.0,
    min_tangent_iou_1d: float = 0.50,
    mahalanobis_gate: float = 3.5,
) -> list[dict]:
    """3-Condition EM Double-Wall Collapse (Spec §4.2.2, RCA-12, I3, R1-3).

    Merges two candidate vertical wall planes pi_k, pi_l iff ALL 3 physical conditions hold:
    1. Angular and statistical distance proximity:
       |wrap(alpha_k - alpha_l)| < 18 deg and
       |d_k - d_l| <= 3.5 * sqrt(sigma_drift^2(t_k, t_l) + sigma_MAD_k^2 + sigma_MAD_l^2).
    2. 1D tangent span overlap: IoU_1D(proj_||(pi_k), proj_||(pi_l)) > 0.50.
    3. Penetrating visibility violation: has_visibility_violation == True (prevents merging
       true parallel L-shape step walls that have disjoint tangent spans and zero visibility violation).
    """
    if not planes:
        return []

    work_planes: list[dict] = []
    for idx, p in enumerate(planes):
        item = dict(p)
        item["alpha"] = float(_wrap_angle(float(item.get("alpha", 0.0))))
        item["d"] = float(item.get("d", 0.0))
        span = item.get("tangent_span", (0.0, 0.0))
        item["tangent_span"] = (float(min(span[0], span[1])), float(max(span[0], span[1])))
        sigma_mad = max(float(item.get("sigma_mad", 0.010)), 1e-6)
        item["sigma_mad"] = sigma_mad
        item["sigma_drift"] = max(float(item.get("sigma_drift", 0.0)), 0.0)
        fisher = float(item.get("fisher_info", 1.0 / (sigma_mad**2)))
        item["fisher_info"] = max(fisher, 1e-9)
        item["has_visibility_violation"] = bool(item.get("has_visibility_violation", False))
        pid = item.get("plane_id", idx)
        item["plane_id"] = pid
        item["merged_plane_ids"] = list(item.get("merged_plane_ids", [pid]))
        work_planes.append(item)

    max_angle_rad = float(np.radians(max_angle_diff_deg))
    n_iters = max(1, int(num_em_iters))

    for _ in range(n_iters):
        merged_any = False
        used = np.zeros(len(work_planes), dtype=bool)
        next_planes: list[dict] = []

        for k in range(len(work_planes)):
            if used[k]:
                continue
            pk = work_planes[k]
            best_l = -1
            best_score = float("inf")

            for l in range(k + 1, len(work_planes)):
                if used[l]:
                    continue
                pl = work_planes[l]

                # Condition 1: Angular and statistical distance proximity
                d_alpha = abs(float(_wrap_angle(pk["alpha"] - pl["alpha"])))
                if d_alpha >= max_angle_rad:
                    continue
                sigma_drift_kl = max(float(pk["sigma_drift"]), float(pl["sigma_drift"]))
                sigma_tot = float(
                    np.sqrt(
                        sigma_drift_kl**2
                        + float(pk["sigma_mad"]) ** 2
                        + float(pl["sigma_mad"]) ** 2
                    )
                )
                d_dist = abs(float(pk["d"]) - float(pl["d"]))
                if d_dist > mahalanobis_gate * max(sigma_tot, 1e-9):
                    continue

                # Condition 2: 1D tangent span overlap IoU_1D > 0.50
                iou_1d = _tangent_span_iou_1d(pk["tangent_span"], pl["tangent_span"])
                if iou_1d <= min_tangent_iou_1d:
                    continue

                # Condition 3: One-way penetrating visibility violation
                if not _has_one_way_ray_penetration(pk, pl):
                    continue

                norm_dist = d_dist / max(sigma_tot, 1e-9)
                if norm_dist < best_score:
                    best_score = norm_dist
                    best_l = l

            if best_l >= 0:
                pl = work_planes[best_l]
                used[k] = True
                used[best_l] = True
                merged_any = True

                wk = float(pk["fisher_info"])
                wl = float(pl["fisher_info"])
                w_sum = max(wk + wl, 1e-9)

                d_diff_alpha = float(_wrap_angle(float(pl["alpha"]) - float(pk["alpha"])))
                alpha_merged = float(_wrap_angle(float(pk["alpha"]) + (wl / w_sum) * d_diff_alpha))
                d_merged = float((wk * float(pk["d"]) + wl * float(pl["d"])) / w_sum)
                span_merged = (
                    min(float(pk["tangent_span"][0]), float(pl["tangent_span"][0])),
                    max(float(pk["tangent_span"][1]), float(pl["tangent_span"][1])),
                )
                sigma_mad_merged = float(
                    np.sqrt((wk * float(pk["sigma_mad"]) ** 2 + wl * float(pl["sigma_mad"]) ** 2) / w_sum)
                )
                sigma_drift_merged = min(float(pk["sigma_drift"]), float(pl["sigma_drift"]))
                s5_merged = int(pk.get("s5_count", 0)) + int(pl.get("s5_count", 0))

                merged_item = dict(pk)
                merged_item["alpha"] = alpha_merged
                merged_item["d"] = d_merged
                merged_item["tangent_span"] = span_merged
                merged_item["sigma_mad"] = sigma_mad_merged
                merged_item["sigma_drift"] = sigma_drift_merged
                merged_item["fisher_info"] = w_sum
                merged_item["has_visibility_violation"] = True
                merged_item["s5_count"] = s5_merged
                merged_item["merged_plane_ids"] = list(
                    dict.fromkeys(list(pk.get("merged_plane_ids", [])) + list(pl.get("merged_plane_ids", [])))
                )
                o_parts = [
                    np.asarray(p_src["ray_origins_xy"], dtype=np.float64)
                    for p_src in (pk, pl)
                    if "ray_origins_xy" in p_src and len(p_src["ray_origins_xy"]) > 0
                ]
                h_parts = [
                    np.asarray(p_src["ray_hits_xy"], dtype=np.float64)
                    for p_src in (pk, pl)
                    if "ray_hits_xy" in p_src and len(p_src["ray_hits_xy"]) > 0
                ]
                if o_parts and len(o_parts) == len(h_parts):
                    o_cat = np.vstack(o_parts)
                    h_cat = np.vstack(h_parts)
                    if len(o_cat) > 256:
                        keep_r = np.linspace(0, len(o_cat) - 1, 256, dtype=np.int64)
                        o_cat = o_cat[keep_r]
                        h_cat = h_cat[keep_r]
                    merged_item["ray_origins_xy"] = o_cat
                    merged_item["ray_hits_xy"] = h_cat
                next_planes.append(merged_item)
            else:
                used[k] = True
                next_planes.append(pk)

        work_planes = next_planes
        if not merged_any:
            break

    return work_planes


def _cauchy_weight_and_deriv(s: float) -> tuple[float, float]:
    """Returns (w, dw/ds) such that (w * u)^T (w * u) = ln(1 + s) for s = ||u||^2."""
    if s <= 1e-12:
        return 1.0 - 0.25 * s, -0.25
    rho = float(np.log1p(s))
    w = float(np.sqrt(rho / s))
    dw_ds = float((s / (1.0 + s) - rho) / (2.0 * w * (s**2)))
    return w, dw_ds


def _huber_weight_and_deriv(s: float, delta: float = 1.345) -> tuple[float, float]:
    """Returns (w, dw/ds) such that (w * u)^T (w * u) = rho_H(s) for s = ||u||^2."""
    r = float(np.sqrt(max(s, 0.0)))
    if r <= delta or s <= 1e-12:
        return 1.0, 0.0
    rho = 2.0 * delta * r - delta * delta
    w = float(np.sqrt(rho / s))
    drho_ds = delta / r
    dw_ds = float((drho_ds * s - rho) / (2.0 * w * (s**2)))
    return w, dw_ds


def optimize_joint_4dof_planar_pgo(
    poses: np.ndarray,
    wall_observations: list[dict],
    floor_observations: list[dict] | None = None,
    loop_edges: list[dict] | None = None,
    odometry_edges: list[dict] | None = None,
    *,
    lambda_struct: float = 25.0,
    sigma_ang_struct_rad: float = float(np.radians(6.0)),
    num_em_iters: int = 3,
    max_nfev: int = 100,
) -> tuple[np.ndarray, list[dict], float]:
    """Joint 4-DoF Planar Pose-Graph Optimization with Hard Gauge Pin and Scale-Equivariant Covariance (Spec §4.2.2).

    Optimizes the reduced state vector:
        X_reduced = {xi_2, ..., xi_N, pi_1, ..., pi_K, d_floor} in R^{4(N-1) + 2K + 1}
    with Hard Gauge Pin xi_1 == poses[0] fixed outside the optimization vector.
    Uses scipy.optimize.least_squares(..., method="trf") with an analytical sparse CSR Jacobian.
    """
    poses_in = np.asarray(poses, dtype=np.float64)
    if poses_in.ndim != 2 or poses_in.shape[1] != 4:
        raise ValueError(f"Expected poses of shape (N, 4), got {poses_in.shape}")

    N = poses_in.shape[0]
    floor_obs = list(floor_observations) if floor_observations is not None else []
    wall_obs = [dict(o) for o in (wall_observations or [])]

    if N == 0:
        return poses_in.copy(), [], 0.0
    if N == 1:
        d_fl = float(poses_in[0, 2] + float(floor_obs[0]["z_floor_cam"])) if floor_obs else 0.0
        return poses_in.copy(), [], d_fl

    # Characteristic 1-homogeneous scale s_char from observations and trajectory steps (strictly homogeneous, no fixed threshold filter)
    step_norms = np.linalg.norm(np.diff(poses_in[:, :3], axis=0), axis=1)
    scale_samples = (
        [abs(float(o.get("dist_cam", 0.0))) for o in wall_obs]
        + [abs(float(f.get("z_floor_cam", 0.0))) for f in floor_obs]
        + [float(sn) for sn in step_norms]
    )
    s_char = float(np.sqrt(np.mean(np.square(scale_samples)))) if scale_samples else 1.0
    if s_char <= 0.0 or not np.isfinite(s_char):
        s_char = 1.0
    inv_s_char = 1.0 / s_char

    # Build sequential 4-DoF odometry edges if not provided
    if odometry_edges is None:
        mean_step = float(np.sqrt(np.mean(np.square(step_norms)))) if len(step_norms) > 0 else s_char
        if mean_step <= 0.0 or not np.isfinite(mean_step):
            mean_step = s_char
        odo_list: list[dict] = []
        for i in range(N - 1):
            xi_i = poses_in[i]
            xi_j = poses_in[i + 1]
            c_i, s_i = float(np.cos(xi_i[3])), float(np.sin(xi_i[3]))
            R_i_T = np.array([[c_i, s_i], [-s_i, c_i]], dtype=np.float64)
            dt_xy_meas = R_i_T @ (xi_j[:2] - xi_i[:2])
            dz_meas = float(xi_j[2] - xi_i[2])
            dpsi_meas = float(_wrap_angle(xi_j[3] - xi_i[3]))
            step_len = max(float(np.linalg.norm(xi_j[:3] - xi_i[:3])), 0.25 * mean_step, 1e-4 * s_char)
            odo_list.append(
                {
                    "i": i,
                    "j": i + 1,
                    "dt_xy": dt_xy_meas,
                    "dz": dz_meas,
                    "dpsi": dpsi_meas,
                    "sigma_xy": 0.30 * step_len,
                    "sigma_z": 0.15 * step_len,
                    "sigma_psi": 0.05,
                }
            )
    else:
        odo_list = list(odometry_edges)

    loops = list(loop_edges) if loop_edges is not None else []
    pose_curr = poses_in.copy()

    # Initialize floor height d_floor
    if floor_obs:
        f0 = [f for f in floor_obs if int(f["pose_idx"]) == 0]
        if f0:
            d_floor_curr = float(pose_curr[0, 2] + float(f0[0]["z_floor_cam"]))
        else:
            d_floor_curr = float(
                np.median([pose_curr[int(f["pose_idx"]), 2] + float(f["z_floor_cam"]) for f in floor_obs])
            )
    else:
        d_floor_curr = float(pose_curr[0, 2])

    for _em_iter in range(max(1, int(num_em_iters))):
        unique_pids = list(dict.fromkeys(o["plane_id"] for o in wall_obs))
        pid_to_k = {pid: idx for idx, pid in enumerate(unique_pids)}
        K = len(unique_pids)

        # Initialize each plane pi_k = (alpha_k, d_k) anchored preferentially at gauge-pinned pose 0 or earliest pose
        planes_init = np.zeros((K, 2), dtype=np.float64)
        plane_meta: list[dict] = []
        for pid, k in pid_to_k.items():
            obs_k = [o for o in wall_obs if o["plane_id"] == pid]
            obs_k_sorted = sorted(obs_k, key=lambda item: int(item["pose_idx"]))
            o_ref = obs_k_sorted[0]
            i_ref = int(o_ref["pose_idx"])
            alpha_0 = float(_wrap_angle(pose_curr[i_ref, 3] + float(o_ref["alpha_cam"])))
            d_0 = float(
                np.cos(alpha_0) * pose_curr[i_ref, 0]
                + np.sin(alpha_0) * pose_curr[i_ref, 1]
                + float(o_ref["dist_cam"])
            )
            planes_init[k, 0] = alpha_0
            planes_init[k, 1] = d_0

            # Aggregate metadata for EM Double-Wall Collapse & Manhattan/Atlanta structural switch
            sig_mads = [max(float(o.get("sigma_mad", 0.01 * s_char)), 1e-6 * s_char) for o in obs_k]
            s5_cnt = sum(int(o.get("s5_count", 30)) for o in obs_k)
            spans = [o["tangent_span"] for o in obs_k if "tangent_span" in o]
            if spans:
                t_span = (min(float(s[0]) for s in spans), max(float(s[1]) for s in spans))
            else:
                t_span = (0.0, float(np.max([float(o.get("span_parallel", s_char)) for o in obs_k])))
            plane_meta.append(
                {
                    "plane_id": pid,
                    "alpha": alpha_0,
                    "d": d_0,
                    "sigma_mad": float(np.median(sig_mads)),
                    "sigma_drift": float(np.max([float(o.get("sigma_drift", 0.0)) for o in obs_k])),
                    "fisher_info": float(sum(1.0 / max(sm**2, 1e-12) for sm in sig_mads)),
                    "has_visibility_violation": any(bool(o.get("has_visibility_violation", False)) for o in obs_k),
                    "tangent_span": t_span,
                    "s5_count": s5_cnt,
                }
            )

        # Precompute scale-equivariant 2x2 covariance Sigma_{pi,i,m} = diag(sigma_alpha^2, sigma_d^2)
        wall_records: list[tuple[int, int, float, float, float, float]] = []
        for o in wall_obs:
            i_p = int(o["pose_idx"])
            k_p = pid_to_k[o["plane_id"]]
            alpha_c = float(o["alpha_cam"])
            dist_c = float(o["dist_cam"])
            p_norm_c = float(o.get("point_norm_cam", abs(dist_c)))
            sig_mad = max(float(o.get("sigma_mad", 0.0)), 0.0)
            alpha_tof = 0.015 if ("point_norm_cam" in o or sig_mad <= 0.0) else 0.004
            sig_d = max(sig_mad, alpha_tof * p_norm_c, 1e-6 * s_char)
            l_par = max(float(o.get("span_parallel", p_norm_c)), 1e-6 * s_char)
            sig_alpha = max(sig_d / l_par, 0.0262)
            wall_records.append((i_p, k_p, alpha_c, dist_c, sig_alpha, sig_d))

        floor_records: list[tuple[int, float, float]] = []
        for f in floor_obs:
            i_p = int(f["pose_idx"])
            zf_c = float(f["z_floor_cam"])
            sig_z = max(float(f.get("sigma_z", 0.015 * abs(zf_c))), 1e-6 * s_char)
            floor_records.append((i_p, zf_c, sig_z))

        struct_pairs: list[tuple[int, int]] = []
        for k1 in range(K):
            for k2 in range(k1 + 1, K):
                struct_pairs.append((k1, k2))

        n_pose_vars = 4 * (N - 1)
        n_plane_vars = 2 * K
        idx_floor_var = n_pose_vars + n_plane_vars
        n_vars = idx_floor_var + 1

        x0 = np.zeros(n_vars, dtype=np.float64)
        for i in range(1, N):
            base = 4 * (i - 1)
            x0[base : base + 3] = pose_curr[i, :3] * inv_s_char
            x0[base + 3] = pose_curr[i, 3]
        for k in range(K):
            base = n_pose_vars + 2 * k
            x0[base] = planes_init[k, 0]
            x0[base + 1] = planes_init[k, 1] * inv_s_char
        x0[idx_floor_var] = d_floor_curr * inv_s_char

        n_res = (
            4 * len(odo_list)
            + 4 * len(loops)
            + (len(floor_records) if floor_records else 1)
            + 2 * len(wall_records)
            + len(struct_pairs)
        )

        def _unpack(x_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
            p_all = np.empty((N, 4), dtype=np.float64)
            p_all[0] = poses_in[0]  # Hard Gauge Pin: xi_1 == poses[0]
            for i in range(1, N):
                b = 4 * (i - 1)
                p_all[i, :3] = x_vec[b : b + 3] * s_char
                p_all[i, 3] = x_vec[b + 3]
            pl_all = np.empty((K, 2), dtype=np.float64)
            for k in range(K):
                b = n_pose_vars + 2 * k
                pl_all[k, 0] = x_vec[b]
                pl_all[k, 1] = x_vec[b + 1] * s_char
            d_fl_val = float(x_vec[idx_floor_var] * s_char)
            return p_all, pl_all, d_fl_val

        def _eval_res_and_jac(x_vec: np.ndarray, compute_jac: bool):
            p_all, pl_all, d_fl_val = _unpack(x_vec)
            res = np.zeros(n_res, dtype=np.float64)
            rows: list[int] = []
            cols: list[int] = []
            vals: list[float] = []
            r_idx = 0

            def _add_jac(row: int, col: int, val: float) -> None:
                rows.append(row)
                cols.append(col)
                vals.append(float(val))

            # 1. Sequential 4-DoF Odometry Residuals
            for edge in odo_list:
                i_e = int(edge["i"])
                j_e = int(edge["j"])
                sig_xy = max(float(edge["sigma_xy"]), 1e-6 * s_char)
                sig_z = max(float(edge["sigma_z"]), 1e-6 * s_char)
                sig_psi = max(float(edge["sigma_psi"]), 1e-6)
                inv_sig_xy = 1.0 / sig_xy
                inv_sig_z = 1.0 / sig_z
                inv_sig_psi = 1.0 / sig_psi

                psi_i = p_all[i_e, 3]
                c_i, s_i = float(np.cos(psi_i)), float(np.sin(psi_i))
                dx = p_all[j_e, 0] - p_all[i_e, 0]
                dy = p_all[j_e, 1] - p_all[i_e, 1]
                dt_loc_x = c_i * dx + s_i * dy
                dt_loc_y = -s_i * dx + c_i * dy

                res[r_idx + 0] = (dt_loc_x - float(edge["dt_xy"][0])) * inv_sig_xy
                res[r_idx + 1] = (dt_loc_y - float(edge["dt_xy"][1])) * inv_sig_xy
                res[r_idx + 2] = (p_all[j_e, 2] - p_all[i_e, 2] - float(edge["dz"])) * inv_sig_z
                res[r_idx + 3] = float(_wrap_angle(p_all[j_e, 3] - p_all[i_e, 3] - float(edge["dpsi"]))) * inv_sig_psi

                if compute_jac:
                    if i_e >= 1:
                        bi = 4 * (i_e - 1)
                        _add_jac(r_idx + 0, bi + 0, -c_i * s_char * inv_sig_xy)
                        _add_jac(r_idx + 0, bi + 1, -s_i * s_char * inv_sig_xy)
                        _add_jac(r_idx + 0, bi + 3, (-s_i * dx + c_i * dy) * inv_sig_xy)
                        _add_jac(r_idx + 1, bi + 0, s_i * s_char * inv_sig_xy)
                        _add_jac(r_idx + 1, bi + 1, -c_i * s_char * inv_sig_xy)
                        _add_jac(r_idx + 1, bi + 3, (-c_i * dx - s_i * dy) * inv_sig_xy)
                        _add_jac(r_idx + 2, bi + 2, -s_char * inv_sig_z)
                        _add_jac(r_idx + 3, bi + 3, -inv_sig_psi)
                    if j_e >= 1:
                        bj = 4 * (j_e - 1)
                        _add_jac(r_idx + 0, bj + 0, c_i * s_char * inv_sig_xy)
                        _add_jac(r_idx + 0, bj + 1, s_i * s_char * inv_sig_xy)
                        _add_jac(r_idx + 1, bj + 0, -s_i * s_char * inv_sig_xy)
                        _add_jac(r_idx + 1, bj + 1, c_i * s_char * inv_sig_xy)
                        _add_jac(r_idx + 2, bj + 2, s_char * inv_sig_z)
                        _add_jac(r_idx + 3, bj + 3, inv_sig_psi)
                r_idx += 4

            # 2. Loop Closure Edges with Huber Loss rho_H
            for edge in loops:
                i_e = int(edge["i"])
                j_e = int(edge["j"])
                sig_xy = max(float(edge.get("sigma_xy", 0.05 * s_char)), 1e-6 * s_char)
                sig_z = max(float(edge.get("sigma_z", 0.05 * s_char)), 1e-6 * s_char)
                sig_psi = max(float(edge.get("sigma_psi", 0.03)), 1e-6)
                inv_sig_xy = 1.0 / sig_xy
                inv_sig_z = 1.0 / sig_z
                inv_sig_psi = 1.0 / sig_psi

                psi_i = p_all[i_e, 3]
                c_i, s_i = float(np.cos(psi_i)), float(np.sin(psi_i))
                dx = p_all[j_e, 0] - p_all[i_e, 0]
                dy = p_all[j_e, 1] - p_all[i_e, 1]
                uvec = np.array(
                    [
                        (c_i * dx + s_i * dy - float(edge["dt_xy"][0])) * inv_sig_xy,
                        (-s_i * dx + c_i * dy - float(edge["dt_xy"][1])) * inv_sig_xy,
                        (p_all[j_e, 2] - p_all[i_e, 2] - float(edge["dz"])) * inv_sig_z,
                        float(_wrap_angle(p_all[j_e, 3] - p_all[i_e, 3] - float(edge["dpsi"]))) * inv_sig_psi,
                    ],
                    dtype=np.float64,
                )
                s_norm = float(np.dot(uvec, uvec))
                w_h, dw_ds = _huber_weight_and_deriv(s_norm)
                res[r_idx : r_idx + 4] = w_h * uvec
                if compute_jac:
                    m_loop = w_h * np.eye(4, dtype=np.float64) + 2.0 * dw_ds * np.outer(uvec, uvec)
                    if i_e >= 1:
                        bi = 4 * (i_e - 1)
                        du_dxi = np.zeros((4, 4), dtype=np.float64)
                        du_dxi[0, 0] = -c_i * s_char * inv_sig_xy
                        du_dxi[0, 1] = -s_i * s_char * inv_sig_xy
                        du_dxi[0, 3] = (-s_i * dx + c_i * dy) * inv_sig_xy
                        du_dxi[1, 0] = s_i * s_char * inv_sig_xy
                        du_dxi[1, 1] = -c_i * s_char * inv_sig_xy
                        du_dxi[1, 3] = (-c_i * dx - s_i * dy) * inv_sig_xy
                        du_dxi[2, 2] = -s_char * inv_sig_z
                        du_dxi[3, 3] = -inv_sig_psi
                        j_i_block = m_loop @ du_dxi
                        for r_loc in range(4):
                            for c_loc in range(4):
                                if j_i_block[r_loc, c_loc] != 0.0:
                                    _add_jac(r_idx + r_loc, bi + c_loc, j_i_block[r_loc, c_loc])
                    if j_e >= 1:
                        bj = 4 * (j_e - 1)
                        du_dxj = np.zeros((4, 4), dtype=np.float64)
                        du_dxj[0, 0] = c_i * s_char * inv_sig_xy
                        du_dxj[0, 1] = s_i * s_char * inv_sig_xy
                        du_dxj[1, 0] = -s_i * s_char * inv_sig_xy
                        du_dxj[1, 1] = c_i * s_char * inv_sig_xy
                        du_dxj[2, 2] = s_char * inv_sig_z
                        du_dxj[3, 3] = inv_sig_psi
                        j_j_block = m_loop @ du_dxj
                        for r_loc in range(4):
                            for c_loc in range(4):
                                if j_j_block[r_loc, c_loc] != 0.0:
                                    _add_jac(r_idx + r_loc, bj + c_loc, j_j_block[r_loc, c_loc])
                r_idx += 4

            # 3. Floor Coplanarity Residuals with Huber Loss rho_H
            if floor_records:
                for i_p, zf_c, sig_z in floor_records:
                    inv_sz = 1.0 / sig_z
                    u_fl = (p_all[i_p, 2] + zf_c - d_fl_val) * inv_sz
                    s_fl = u_fl * u_fl
                    w_h, dw_ds = _huber_weight_and_deriv(s_fl)
                    res[r_idx] = w_h * u_fl
                    if compute_jac:
                        scale_du = w_h + 2.0 * dw_ds * s_fl
                        if i_p >= 1:
                            _add_jac(r_idx, 4 * (i_p - 1) + 2, scale_du * s_char * inv_sz)
                        _add_jac(r_idx, idx_floor_var, -scale_du * s_char * inv_sz)
                    r_idx += 1
            else:
                res[r_idx] = (d_fl_val - d_floor_curr) * inv_s_char
                if compute_jac:
                    _add_jac(r_idx, idx_floor_var, 1.0)
                r_idx += 1

            # 4. Coplanar Wall Residuals with Scale-Equivariant Covariance Sigma_{pi,i,m} & Cauchy Loss rho_C
            for i_p, k_p, alpha_c, dist_c, sig_alpha, sig_d in wall_records:
                inv_sa = 1.0 / sig_alpha
                inv_sd = 1.0 / sig_d
                alpha_k = pl_all[k_p, 0]
                d_k = pl_all[k_p, 1]
                c_k, s_k = float(np.cos(alpha_k)), float(np.sin(alpha_k))
                xi = p_all[i_p, 0]
                yi = p_all[i_p, 1]
                psi_i = p_all[i_p, 3]

                u_a = float(_wrap_angle(alpha_k - (psi_i + alpha_c))) * inv_sa
                u_d = (d_k - (c_k * xi + s_k * yi + dist_c)) * inv_sd
                s_pi = u_a * u_a + u_d * u_d
                w_c, dw_ds = _cauchy_weight_and_deriv(s_pi)

                res[r_idx + 0] = w_c * u_a
                res[r_idx + 1] = w_c * u_d

                if compute_jac:
                    # Jacobian of u = [u_a, u_d]^T warped by w_c(s):
                    # d(w_c * u)/dx = (w_c * I_2 + 2 * dw_ds * u * u^T) * du/dx
                    m00 = w_c + 2.0 * dw_ds * u_a * u_a
                    m01 = 2.0 * dw_ds * u_a * u_d
                    m10 = m01
                    m11 = w_c + 2.0 * dw_ds * u_d * u_d

                    bk = n_pose_vars + 2 * k_p
                    dua_dalpha = inv_sa
                    dud_dalpha = (s_k * xi - c_k * yi) * inv_sd
                    dud_ddk = s_char * inv_sd

                    _add_jac(r_idx + 0, bk + 0, m00 * dua_dalpha + m01 * dud_dalpha)
                    _add_jac(r_idx + 1, bk + 0, m10 * dua_dalpha + m11 * dud_dalpha)
                    _add_jac(r_idx + 0, bk + 1, m01 * dud_ddk)
                    _add_jac(r_idx + 1, bk + 1, m11 * dud_ddk)

                    if i_p >= 1:
                        bi = 4 * (i_p - 1)
                        dud_dxi = -c_k * s_char * inv_sd
                        dud_dyi = -s_k * s_char * inv_sd
                        dua_dpsi = -inv_sa

                        _add_jac(r_idx + 0, bi + 0, m01 * dud_dxi)
                        _add_jac(r_idx + 1, bi + 0, m11 * dud_dxi)
                        _add_jac(r_idx + 0, bi + 1, m01 * dud_dyi)
                        _add_jac(r_idx + 1, bi + 1, m11 * dud_dyi)
                        _add_jac(r_idx + 0, bi + 3, m00 * dua_dpsi)
                        _add_jac(r_idx + 1, bi + 3, m10 * dua_dpsi)
                r_idx += 2

            # 5. Switchable Manhattan / Atlanta Structural Constraints
            for k1, k2 in struct_pairs:
                a1 = pl_all[k1, 0]
                a2 = pl_all[k2, 0]
                d_ang = float(_wrap_angle(a1 - a2))
                abs_d = abs(d_ang)
                diff_ortho = abs(abs_d - 0.5 * np.pi)
                min_dev = min(abs_d, diff_ortho)
                min_dev_deg = float(np.degrees(min_dev))
                abs_d_deg = float(np.degrees(abs_d))

                s5_min = min(int(plane_meta[k1].get("s5_count", 0)), int(plane_meta[k2].get("s5_count", 0)))
                if 15.0 <= min_dev_deg <= 75.0 and s5_min >= 30:
                    s_kl = 0.0
                elif (0.0 <= abs_d_deg <= 12.0) or (78.0 <= abs_d_deg <= 102.0):
                    s_kl = float(np.exp(-(min_dev**2) / (2.0 * (sigma_ang_struct_rad**2))))
                else:
                    s_kl = 0.0

                if s_kl > 1e-9 and lambda_struct > 0.0:
                    w_st = float(np.sqrt(s_kl * lambda_struct))
                    if abs_d <= diff_ortho:
                        r_st = d_ang
                    else:
                        sign_d = 1.0 if d_ang >= 0.0 else -1.0
                        r_st = d_ang - sign_d * (0.5 * np.pi)
                    res[r_idx] = w_st * r_st
                    if compute_jac:
                        deriv_st = w_st * (1.0 - (r_st * r_st) / (2.0 * (sigma_ang_struct_rad**2)))
                        _add_jac(r_idx, n_pose_vars + 2 * k1, deriv_st)
                        _add_jac(r_idx, n_pose_vars + 2 * k2, -deriv_st)
                else:
                    res[r_idx] = 0.0
                    if compute_jac:
                        _add_jac(r_idx, n_pose_vars + 2 * k1, 0.0)
                r_idx += 1

            if not compute_jac:
                return res
            jac_csr = sp.coo_matrix((vals, (rows, cols)), shape=(n_res, n_vars), dtype=np.float64).tocsr()
            return res, jac_csr

        use_lm = (n_vars <= 600 and n_res >= n_vars)
        sol = least_squares(
            lambda x: _eval_res_and_jac(x, False),
            x0,
            jac=(
                (lambda x: _eval_res_and_jac(x, True)[1].toarray())
                if use_lm
                else (lambda x: _eval_res_and_jac(x, True)[1])
            ),
            method=("lm" if use_lm else "trf"),
            max_nfev=max(max_nfev, 200) if use_lm else max_nfev,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )

        pose_curr, planes_opt, d_floor_curr = _unpack(sol.x)
        for k in range(K):
            plane_meta[k]["alpha"] = float(_wrap_angle(planes_opt[k, 0]))
            plane_meta[k]["d"] = float(planes_opt[k, 1])

        if K <= 1 or _em_iter == max(1, int(num_em_iters)) - 1:
            break

        collapsed_meta = collapse_double_wall_planes_em(plane_meta, num_em_iters=1)
        if len(collapsed_meta) == len(plane_meta):
            plane_meta = collapsed_meta
            break

        # Remap plane_id in wall_obs for merged planes and continue EM
        remap_pid = {}
        for cm in collapsed_meta:
            target_id = cm["plane_id"]
            for src_id in cm.get("merged_plane_ids", [target_id]):
                remap_pid[src_id] = target_id
        for o in wall_obs:
            o["plane_id"] = remap_pid.get(o["plane_id"], o["plane_id"])
        plane_meta = collapsed_meta

    pose_curr[:, 3] = _wrap_angle(pose_curr[:, 3])
    pose_curr[0] = poses_in[0]  # Guarantee exact Hard Gauge Pin xi_1 == poses[0]
    return pose_curr, plane_meta, float(d_floor_curr)


def _resolve_vertical_scale(
    wb_z: np.ndarray,
    ray_z: np.ndarray,
    rel_z: np.ndarray | None = None,
    v_idx: np.ndarray | None = None,
    n_frames: int = 0,
    s_fallback: float = 1.0,
) -> float:
    """Resolves vertical ceiling span purely from gravity-leveled Z distribution."""
    if len(wb_z) < 20:
        return max(float(s_fallback), 1e-6)
    s_fb = max(float(s_fallback), 1e-6)
    z_floor_tol = 1e-6 * s_fb
    m_init = (
        (v_idx < max(20, n_frames // 3))
        if (v_idx is not None and n_frames >= 30)
        else np.ones(len(wb_z), dtype=bool)
    )
    z_sub = wb_z[m_init] if int(np.count_nonzero(m_init)) >= 20 else wb_z
    z_span_raw = float(np.percentile(z_sub, 98.0) - np.percentile(z_sub, 2.0))
    s_z_raw = max(1e-6, z_span_raw) if z_span_raw > z_floor_tol else s_fb
    if rel_z is not None:
        down_r = m_init & (ray_z <= -0.75) & (rel_z <= -0.10 * s_z_raw)
        up_r = m_init & (ray_z >= 0.70) & (rel_z >= 0.10 * s_z_raw)
    else:
        down_r = m_init & (ray_z <= -0.75)
        up_r = m_init & (ray_z >= 0.70)
    if int(np.count_nonzero(down_r)) >= 15 and int(np.count_nonzero(up_r)) >= 15:
        z_span = float(np.median(wb_z[up_r]) - np.median(wb_z[down_r]))
        if z_span > z_floor_tol:
            return max(1e-6, z_span)
    if rel_z is not None:
        z_span_rel = float(np.percentile(rel_z, 98.0) - np.percentile(rel_z, 2.0))
        s_z_rel = max(1e-6, z_span_rel) if z_span_rel > z_floor_tol else s_z_raw
        down_all = (ray_z <= -0.75) & (rel_z <= -0.10 * s_z_rel)
        up_all = (ray_z >= 0.70) & (rel_z >= 0.10 * s_z_rel)
        if int(np.count_nonzero(down_all)) >= 15 and int(np.count_nonzero(up_all)) >= 15:
            z_span_full = float(np.median(rel_z[up_all]) - np.median(rel_z[down_all]))
            if z_span_full > z_floor_tol:
                return max(1e-6, z_span_full)
        return max(s_z_raw, s_z_rel)
    return s_z_raw


def extract_vertical_wall_frame_mask(
    pts_list: list[np.ndarray],
    ray_list: list[np.ndarray],
    s_unit: float,
    min_points: int = 16,
    max_nz: float = 0.18,
    max_planarity_ratio: float = 0.10,
) -> np.ndarray:
    """Two-stage corner-safe SVD detector for gravity-vertical wall rays (1-homogeneous in s_unit)."""
    if not pts_list:
        return np.empty(0, dtype=bool)
    scale_u = max(float(s_unit), 1e-6)
    min_z_span = 0.08 * scale_u
    inlier_tol = 0.025 * scale_u
    s1_floor = 1e-9 * scale_u

    def _fit_vertical_plane(sub_pts: np.ndarray) -> tuple[bool, np.ndarray | None, np.ndarray | None, float]:
        if len(sub_pts) < min_points or float(np.ptp(sub_pts[:, 2])) < min_z_span:
            return False, None, None, float("inf")
        mu = np.mean(sub_pts, axis=0)
        _, s_val, vh = np.linalg.svd(sub_pts - mu, full_matrices=False)
        n_f = vh[2]
        if (
            abs(float(n_f[2])) < max_nz
            and float(s_val[1]) > s1_floor
            and float(s_val[2]) < max_planarity_ratio * float(s_val[1])
        ):
            return True, mu, n_f, float(s_val[2] / s_val[1])
        return False, None, None, float("inf")

    masks: list[np.ndarray] = []
    for pts_grav, ray_grav in zip(pts_list, ray_list):
        n_pts = len(pts_grav)
        f_mask = np.zeros(n_pts, dtype=bool)
        if n_pts < min_points:
            masks.append(f_mask)
            continue
        finite_m = np.all(np.isfinite(pts_grav), axis=1) & np.all(np.isfinite(ray_grav), axis=1)
        ray_norms = np.linalg.norm(ray_grav, axis=1, keepdims=True)
        ray_u = np.where(ray_norms > 1e-9, ray_grav / np.maximum(ray_norms, 1e-9), 0.0)
        cand_idx = np.flatnonzero(finite_m & (ray_norms[:, 0] > 1e-9) & (np.abs(ray_u[:, 2]) <= 0.82))
        if len(cand_idx) < min_points:
            masks.append(f_mask)
            continue
        pts_c = pts_grav[cand_idx]
        ray_c = ray_u[cand_idx]
        if float(np.ptp(pts_c[:, 2])) < min_z_span:
            masks.append(f_mask)
            continue

        ok_full, mu_full, n_full, _ = _fit_vertical_plane(pts_c)
        if ok_full:
            inl = np.abs((pts_c - mu_full) @ n_full) <= inlier_tol
            if int(np.count_nonzero(inl)) >= min_points and float(np.ptp(pts_c[inl, 2])) >= min_z_span:
                f_mask[cand_idx[inl]] = True
                masks.append(f_mask)
                continue

        # Stage 2: drop top/bottom Z-extremes (ceiling/floor hits on corner-straddling pitched frames)
        m_c = len(pts_c)
        order = np.argsort(pts_c[:, 2])
        pts_ord = pts_c[order]
        cand_ranges: list[tuple[int, int]] = []

        pts_all_f = pts_grav[finite_m & (ray_norms[:, 0] > 1e-9)]
        ray_all_f = ray_u[finite_m & (ray_norms[:, 0] > 1e-9)]
        if len(pts_all_f) >= min_points:
            eye3 = np.eye(3, dtype=np.float64)
            proj_mats = eye3[None, :, :] - np.einsum("ni,nj->nij", ray_all_f, ray_all_f)
            a_mat = np.sum(proj_mats, axis=0)
            if float(np.linalg.eigvalsh(a_mat)[0]) > 1e-3 * float(len(pts_all_f)):
                b_vec = np.einsum("nij,nj->i", proj_mats, pts_all_f)
                o_frame = np.linalg.solve(a_mat, b_vec)
                rel_c = pts_ord - o_frame
                if float(np.median(np.einsum("ni,ni->n", rel_c, ray_c[order]))) > 0.0:
                    r_horiz = np.hypot(rel_c[:, 0], rel_c[:, 1])
                    low_tilt_order = np.argsort(np.abs(ray_c[order, 2]))
                    n_anc = max(min_points // 2, min(min_points, m_c // 2))
                    r_anchor = float(np.median(r_horiz[low_tilt_order[:n_anc]]))
                    if r_anchor > 1e-6 * scale_u:
                        stat_idx = np.flatnonzero(np.abs(r_horiz - r_anchor) <= max(0.18 * r_anchor, 0.06 * scale_u))
                        if len(stat_idx) >= min_points:
                            cand_ranges.append((int(stat_idx[0]), int(stat_idx[-1]) + 1))

        for frac in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.72):
            cut_n = int(round(frac * m_c))
            if cut_n <= 0:
                continue
            if m_c - cut_n >= min_points:
                cand_ranges.append((0, m_c - cut_n))
                cand_ranges.append((cut_n, m_c))
            if frac <= 0.35 and m_c - 2 * cut_n >= min_points:
                cand_ranges.append((cut_n, m_c - cut_n))

        best_inl: np.ndarray | None = None
        best_score: tuple[int, float, float] = (-1, -1.0, -float("inf"))
        seen_ranges: set[tuple[int, int]] = set()
        for lo, hi in cand_ranges:
            if (lo, hi) in seen_ranges or (hi - lo) < min_points:
                continue
            seen_ranges.add((lo, hi))
            ok_sub, mu_sub, n_sub, _ = _fit_vertical_plane(pts_ord[lo:hi])
            if not ok_sub:
                continue
            inl_sub = np.abs((pts_c - mu_sub) @ n_sub) <= inlier_tol
            n_inl = int(np.count_nonzero(inl_sub))
            if n_inl < min_points:
                continue
            ok_refit, _, _, ratio_refit = _fit_vertical_plane(pts_c[inl_sub])
            if not ok_refit:
                continue
            score = (n_inl, float(np.ptp(pts_c[inl_sub, 2])), -ratio_refit)
            if score > best_score:
                best_score = score
                best_inl = inl_sub

        if best_inl is not None:
            f_mask[cand_idx[best_inl]] = True
        masks.append(f_mask)

    return np.concatenate(masks) if masks else np.empty(0, dtype=bool)


def _interp_window_xy_yaw(
    t_rel: np.ndarray,
    n_win: int,
    dxy_win: np.ndarray,
    dpsi_win: np.ndarray,
    win_centers: np.ndarray | None = None,
    win_dt: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolates per-window XY shifts and unwrapped yaw deltas onto frame timestamps.

    Non-finite `t_rel` entries are masked out and default to zero shift/yaw so
    NaN/Inf timestamps never propagate through `np.interp`.
    """
    t_arr = np.asarray(t_rel, dtype=np.float64)
    n_frames = len(t_arr)
    dxy_interp = np.zeros((n_frames, 2), dtype=np.float64)
    dpsi_interp = np.zeros(n_frames, dtype=np.float64)
    if n_frames == 0 or n_win <= 0 or len(dxy_win) == 0:
        return dxy_interp, dpsi_interp

    fin_t = np.isfinite(t_arr)
    if not np.any(fin_t):
        return dxy_interp, dpsi_interp

    dxy_arr = np.asarray(dxy_win, dtype=np.float64)
    dpsi_arr = np.asarray(dpsi_win, dtype=np.float64)

    if n_win == 1 or len(dxy_arr) == 1:
        dxy_interp[fin_t] = dxy_arr[0]
        if len(dpsi_arr) >= 1 and np.isfinite(dpsi_arr[0]):
            dpsi_interp[fin_t] = float(dpsi_arr[0])
        return dxy_interp, dpsi_interp

    t_c = (
        np.asarray(win_centers, dtype=np.float64)
        if win_centers is not None
        else (np.arange(n_win, dtype=np.float64) + 0.5) * float(win_dt)
    )
    if len(t_c) != len(dxy_arr) or not np.all(np.isfinite(t_c)):
        return dxy_interp, dpsi_interp

    t_fin = t_arr[fin_t]
    dxy_interp[fin_t, 0] = np.interp(t_fin, t_c, dxy_arr[:, 0])
    dxy_interp[fin_t, 1] = np.interp(t_fin, t_c, dxy_arr[:, 1])
    if len(dpsi_arr) == len(t_c):
        dpsi_unwrapped = np.unwrap(dpsi_arr)
        dpsi_interp[fin_t] = np.interp(t_fin, t_c, dpsi_unwrapped)
    return dxy_interp, dpsi_interp


def refine_frame_coplanar_xy_shifts(
    t_rel: np.ndarray,
    dt_v: np.ndarray,
    v_idx: np.ndarray,
    xy_m: np.ndarray,
    rxy_m: np.ndarray,
    ray_z: np.ndarray,
    w_m_vert: np.ndarray,
    pv_m: np.ndarray,
    dxy_win_canon: np.ndarray,
    dpsi_win: np.ndarray,
    win_dt: float,
    plane_clusters: list[dict],
    s_xy: float,
    s_unit: float,
) -> np.ndarray:
    """Refines per-frame residual XY shifts in canonical Manhattan frame via per-plane yaw-coupled spline."""
    from scipy.linalg import solve_banded

    n_frames = len(t_rel)
    frame_dxy_canon = np.zeros((n_frames, 2), dtype=np.float64)
    n_win = len(dxy_win_canon)
    if n_frames == 0 or n_win == 0 or not plane_clusters or len(v_idx) == 0:
        return frame_dxy_canon

    s_xy_f = max(float(s_xy), 1e-6)
    s_unit_f = max(float(s_unit), 1e-6)

    dxy_interp_canon, dpsi_interp = _interp_window_xy_yaw(
        t_rel, n_win, dxy_win_canon, dpsi_win, win_dt=float(win_dt)
    )

    idx_v = np.flatnonzero(np.asarray(w_m_vert, dtype=bool))
    if len(idx_v) == 0:
        return frame_dxy_canon
    v_sub = np.asarray(v_idx[idx_v], dtype=np.int64)
    valid_v = (v_sub >= 0) & (v_sub < n_frames)
    if not np.any(valid_v):
        return frame_dxy_canon
    idx_v = idx_v[valid_v]
    v_sub = v_sub[valid_v]

    rel_xy = xy_m[idx_v] - pv_m[v_sub]
    rxy_sub = rxy_m[idx_v]
    rz_sub = ray_z[idx_v]

    # Row-vector rotation by +dpsi_interp: [c*vx - s*vy, s*vx + c*vy] (v @ R_2d.T)
    psi_hit = dpsi_interp[v_sub]
    c_hit = np.cos(psi_hit)
    s_hit = np.sin(psi_hit)
    rel_xy_rot = np.column_stack(
        [
            c_hit * rel_xy[:, 0] - s_hit * rel_xy[:, 1],
            s_hit * rel_xy[:, 0] + c_hit * rel_xy[:, 1],
        ]
    )
    rxy_rot = np.column_stack(
        [
            c_hit * rxy_sub[:, 0] - s_hit * rxy_sub[:, 1],
            s_hit * rxy_sub[:, 0] + c_hit * rxy_sub[:, 1],
        ]
    )
    xy_pgo = pv_m[v_sub] + dxy_interp_canon[v_sub] + rel_xy_rot

    frame_submap = np.cumsum(np.asarray(dt_v, dtype=np.float64) > 0.30)
    has_submap_breaks = bool(n_frames > 0 and len(frame_submap) > 0 and int(frame_submap[-1]) > 0)
    win_dt_safe = max(float(win_dt), 1e-6)
    t_rel_safe = np.where(np.isfinite(t_rel), t_rel, 0.0)
    frame_win = np.clip(np.floor(t_rel_safe / win_dt_safe).astype(np.int64), 0, n_win - 1)
    hit_win = frame_win[v_sub]
    low_tilt_sub = np.abs(rz_sub) <= 0.35

    anchored_by_side: dict[tuple[int, float], list[dict]] = {}
    for cl in plane_clusters:
        ax = int(cl["ax"])
        sign = 1.0 if float(cl["sign"]) >= 0.0 else -1.0
        oa = 1 - ax
        if "u_ref" in cl and "t_span" in cl and cl.get("win_indices") is None:
            u_ref_k = float(cl["u_ref"])
            t_lo, t_hi = float(cl["t_span"][0]), float(cl["t_span"][1])
            win_set: set[int] = set()
            submap_set: set[int] = set()
            is_direct = True
        else:
            win_indices = cl.get("win_indices")
            if win_indices is None or len(win_indices) == 0:
                continue
            if n_win > 4 and has_submap_breaks and len(win_indices) < 2:
                continue
            in_win = np.isin(hit_win, list(win_indices))
            low_m = in_win & low_tilt_sub & ((sign * rxy_rot[:, ax]) > 0.78)
            if int(np.count_nonzero(low_m)) < 20:
                continue
            u_low = sign * xy_pgo[low_m, ax]
            o_low = xy_pgo[low_m, oa]
            iqr_low = float(np.percentile(u_low, 75.0) - np.percentile(u_low, 25.0))
            u_ref_k = float(np.median(u_low))
            u_mad = 1.4826 * float(np.median(np.abs(u_low - u_ref_k)))
            if iqr_low > 0.030 * s_xy_f or u_mad > 0.022 * s_xy_f:
                continue
            inl_low = np.abs(u_low - u_ref_k) <= max(0.05 * s_xy_f, 3.0 * u_mad)
            if int(np.count_nonzero(inl_low)) < 20:
                continue
            o_use = o_low[inl_low]
            t_lo, t_hi = (float(p_val) for p_val in np.percentile(o_use, [2.0, 98.0]))
            if (max(t_lo, t_hi) - min(t_lo, t_hi)) < 0.12 * s_xy_f:
                continue
            win_set = {int(w) for w in win_indices}
            submap_set = {int(s) for s in frame_submap[v_sub[low_m]]}
            is_direct = False
        anchored_by_side.setdefault((ax, sign), []).append(
            {
                "plane_id": cl.get("plane_id", ""),
                "ax": ax,
                "sign": sign,
                "u_ref": u_ref_k,
                "t_lo": min(t_lo, t_hi),
                "t_hi": max(t_lo, t_hi),
                "win_set": win_set,
                "submap_set": submap_set,
                "is_direct": is_direct,
            }
        )
    if not anchored_by_side:
        return frame_dxy_canon

    def _cluster_eligible_for_frame(pl: dict, f_int: int) -> bool:
        if pl["is_direct"]:
            return True
        if int(frame_submap[f_int]) not in pl["submap_set"]:
            return False
        if len(pl["win_set"]) == 1:
            fw = int(frame_win[f_int])
            return any(abs(fw - wc) <= 1 for wc in pl["win_set"])
        return True

    same_wall_tol = 0.035 * s_xy_f
    r_base = float(np.clip(0.20 * s_xy_f, 0.10 * s_unit_f, 0.30 * s_unit_f))
    for side_planes in anchored_by_side.values():
        for k_idx, pl_k in enumerate(side_planes):
            gaps = [
                abs(pl_k["u_ref"] - pl_j["u_ref"])
                for j_idx, pl_j in enumerate(side_planes)
                if j_idx != k_idx and abs(pl_k["u_ref"] - pl_j["u_ref"]) >= same_wall_tol
            ]
            d_step_k = min(gaps) if gaps else float("inf")
            pl_k["r_inlier"] = min(r_base, 0.42 * d_step_k)

    obs_val = np.zeros((n_frames, 2), dtype=np.float64)
    w_obs = np.zeros((n_frames, 2), dtype=np.float64)
    is_tilted_obs = np.zeros((n_frames, 2), dtype=bool)
    best_n_hits = np.zeros((n_frames, 2), dtype=np.int64)

    span_margin = 0.08 * s_xy_f
    iqr_limit = 0.035 * s_xy_f
    clip_shift = 0.28 * s_xy_f

    f_order = np.argsort(v_sub, kind="mergesort")
    v_sorted = v_sub[f_order]
    xy_sorted = xy_pgo[f_order]
    rxy_sorted = rxy_rot[f_order]
    rz_sorted = rz_sub[f_order]
    u_frames, f_starts, f_counts = np.unique(v_sorted, return_index=True, return_counts=True)

    for f_id, start_i, cnt_i in zip(u_frames, f_starts, f_counts):
        if int(cnt_i) < 12:
            continue
        sl = slice(int(start_i), int(start_i + cnt_i))
        xy_f = xy_sorted[sl]
        rxy_f = rxy_sorted[sl]
        rz_f = rz_sorted[sl]
        f_int = int(f_id)

        for ax in (0, 1):
            oa = 1 - ax
            for sign in (+1.0, -1.0):
                side_planes = anchored_by_side.get((ax, sign))
                if not side_planes:
                    continue
                m_side = (sign * rxy_f[:, ax]) > 0.78
                n_side = int(np.count_nonzero(m_side))
                if n_side < 12 or n_side <= int(best_n_hits[f_int, ax]):
                    continue
                u_f = sign * xy_f[m_side, ax]
                iqr_f = float(np.percentile(u_f, 75.0) - np.percentile(u_f, 25.0))
                if iqr_f > iqr_limit:
                    continue
                u_med = float(np.median(u_f))
                o_med = float(np.median(xy_f[m_side, oa]))
                span_matches = [
                    pl
                    for pl in side_planes
                    if _cluster_eligible_for_frame(pl, f_int)
                    and (pl["t_lo"] - span_margin <= o_med <= pl["t_hi"] + span_margin)
                ]
                if not span_matches:
                    continue
                u_span_vals = [float(pl["u_ref"]) for pl in span_matches]
                if max(u_span_vals) - min(u_span_vals) >= same_wall_tol:
                    continue
                matches = [pl for pl in span_matches if abs(u_med - pl["u_ref"]) <= pl["r_inlier"]]
                if not matches:
                    continue
                if len(matches) == 1:
                    pl_m = matches[0]
                else:
                    pl_m = min(
                        matches,
                        key=lambda pl: (abs(o_med - 0.5 * (pl["t_lo"] + pl["t_hi"])), abs(u_med - pl["u_ref"])),
                    )
                rz_med = float(np.median(np.abs(rz_f[m_side])))
                best_n_hits[f_int, ax] = n_side
                if rz_med > 0.25:
                    obs_val[f_int, ax] = float(np.clip(sign * (pl_m["u_ref"] - u_med), -clip_shift, clip_shift))
                    w_obs[f_int, ax] = 1.0
                    is_tilted_obs[f_int, ax] = True
                else:
                    obs_val[f_int, ax] = 0.0
                    w_obs[f_int, ax] = 6.0
                    is_tilted_obs[f_int, ax] = False

    split_idx = np.where(np.asarray(dt_v, dtype=np.float64) > 0.30)[0]
    seg_bounds = [0] + [int(i) for i in split_idx if 0 < int(i) < n_frames] + [n_frames]
    w_zero = 0.08

    for s0, s1 in zip(seg_bounds[:-1], seg_bounds[1:]):
        m = s1 - s0
        if m <= 0:
            continue
        dt_seg = dt_v[s0:s1]
        for ax in (0, 1):
            obs_seg = obs_val[s0:s1, ax]
            w_seg = w_obs[s0:s1, ax]
            if not np.any(is_tilted_obs[s0:s1, ax] & (w_seg > 0.0)):
                continue
            if np.all(obs_seg == 0.0):
                continue
            if m == 1:
                frame_dxy_canon[s0, ax] = (w_seg[0] * obs_seg[0]) / max(w_seg[0] + w_zero, 1e-9)
                continue
            dt_step_raw = np.asarray(dt_seg[1:], dtype=np.float64)
            dt_step_safe = np.where(np.isfinite(dt_step_raw) & (dt_step_raw > 0.0), dt_step_raw, 0.067)
            w_smooth = 0.35 / np.maximum(dt_step_safe, 1e-2)
            diag_l = np.zeros(m, dtype=np.float64)
            diag_l[:-1] += w_smooth
            diag_l[1:] += w_smooth
            ab = np.zeros((3, m), dtype=np.float64)
            ab[0, 1:] = -w_smooth
            ab[1, :] = w_seg + w_zero + diag_l
            ab[2, :-1] = -w_smooth
            rhs = w_seg * obs_seg
            frame_dxy_canon[s0:s1, ax] = solve_banded((1, 1), ab, rhs)

    return frame_dxy_canon


def refine_submap_local_tangent_tilt_xy(
    t_v: np.ndarray,
    v_idx: np.ndarray,
    xy_canon: np.ndarray,
    rxy_canon: np.ndarray,
    ray_z: np.ndarray,
    w_m_tilt: np.ndarray,
    s_xy: float,
    pause_thresh: float | None = None,
) -> tuple[np.ndarray, int]:
    """Refines per-submap horizontal XY drift caused by upward-pitch wrist-arc flare.

    Operates independently within each continuous (pause-delimited) submap in the
    gravity-leveled canonical Manhattan basis. For each wall side ``(ax, sgn)``, a
    lower-plumb reference point bank is built from un-flared vertical wall hits
    (``r_z in [-0.35, +0.20]``). Each frame is then compared against the local-tangent
    neighborhood (``|o - o_med| <= 0.16 * s_xy``) of that bank, gating out clutter,
    fixtures, and architectural L-steps via local-tangent IQR (``<= 0.060 * s_xy``).
    Upward-tilted frames (``median(r_z) > +0.20``) receive a residual toward the local
    plumb wall while level frames (``median(r_z) in [-0.35, +0.20]``) serve as
    zero-shift anchors, solved per segment and axis via a tridiagonal banded system.

    Args:
        t_v: 1D array of VIO frame timestamps in seconds (sorted non-decreasing).
        v_idx: 1D integer array mapping each LiDAR point to a VIO frame index.
        xy_canon: ``(M, 2)`` array of LiDAR hit XY coordinates in canonical frame.
        rxy_canon: ``(M, 2)`` array of horizontal unit ray directions in canonical frame.
        ray_z: 1D array of vertical ray pitch components ``r_z`` in canonical frame.
        w_m_tilt: 1D boolean mask selecting valid vertical wall points.
        s_xy: Characteristic room horizontal scale (meters, must be finite and ``> 0``).
        pause_thresh: Optional pause gap threshold in seconds. When ``None`` or
            non-positive/non-finite, defaults to ``max(5.0 * dt_med, 0.30)``.

    Returns:
        Tuple ``(dxy_tilt, n_tilt)`` where ``dxy_tilt`` is an ``(N_frames, 2)``
        ``float64`` array of per-frame XY corrections in the canonical frame, and
        ``n_tilt`` is the count of tilted frames that received active constraints in
        solved segments.
    """
    from scipy.linalg import solve_banded

    t_v_arr = np.asarray(t_v, dtype=np.float64)
    if t_v_arr.ndim != 1:
        return np.zeros((0, 2), dtype=np.float64), 0
    n_frames = len(t_v_arr)
    dxy_tilt = np.zeros((n_frames, 2), dtype=np.float64)

    v_idx_arr = np.asarray(v_idx, dtype=np.int64)
    xy_arr = np.asarray(xy_canon, dtype=np.float64)
    rxy_arr = np.asarray(rxy_canon, dtype=np.float64)
    rz_arr = np.asarray(ray_z, dtype=np.float64)
    w_mask = np.asarray(w_m_tilt, dtype=bool)

    if (
        n_frames < 2
        or not np.isfinite(s_xy)
        or s_xy <= 0.0
        or v_idx_arr.ndim != 1
        or rz_arr.ndim != 1
        or w_mask.ndim != 1
        or xy_arr.ndim != 2
        or xy_arr.shape[1] != 2
        or rxy_arr.ndim != 2
        or rxy_arr.shape[1] != 2
    ):
        return dxy_tilt, 0

    n_pts = len(v_idx_arr)
    if (
        n_pts == 0
        or len(xy_arr) != n_pts
        or len(rxy_arr) != n_pts
        or len(rz_arr) != n_pts
        or len(w_mask) != n_pts
    ):
        return dxy_tilt, 0

    fin_tv = np.isfinite(t_v_arr)
    if int(np.count_nonzero(fin_tv)) < 2:
        return dxy_tilt, 0

    dt_v = np.full(n_frames, np.nan, dtype=np.float64)
    dt_v[0] = 0.0
    pair_fin = fin_tv[1:] & fin_tv[:-1]
    dt_v[1:][pair_fin] = t_v_arr[1:][pair_fin] - t_v_arr[:-1][pair_fin]
    pos_dt = dt_v[np.isfinite(dt_v) & (dt_v > 0.0)]
    dt_med = float(np.median(pos_dt)) if len(pos_dt) else 0.067
    p_thr = (
        float(pause_thresh)
        if (pause_thresh is not None and np.isfinite(pause_thresh) and pause_thresh > 0.0)
        else max(5.0 * dt_med, 0.30)
    )
    is_break = (~fin_tv) | (~np.isfinite(dt_v)) | (np.where(np.isfinite(dt_v), dt_v, 0.0) > p_thr)
    is_break[0] = False
    sm = np.cumsum(is_break)
    n_sub = int(sm[-1]) + 1
    s_xy_f = max(float(s_xy), 1e-6)

    v_safe = np.clip(v_idx_arr, 0, n_frames - 1)
    valid_pts = (
        w_mask
        & (v_idx_arr >= 0)
        & (v_idx_arr < n_frames)
        & fin_tv[v_safe]
        & np.isfinite(rz_arr)
        & np.all(np.isfinite(xy_arr), axis=1)
        & np.all(np.isfinite(rxy_arr), axis=1)
    )
    if not np.any(valid_pts):
        return dxy_tilt, 0

    v_sub = v_idx_arr[valid_pts]
    xy_sub = xy_arr[valid_pts]
    rxy_sub = rxy_arr[valid_pts]
    rz_sub = rz_arr[valid_pts]
    sm_sub = sm[v_sub]

    # Contiguous pitch bands (rz_hi == tilt_thr == +0.20, zero dead-band gap)
    rz_lo = -0.35
    rz_hi = 0.20
    tilt_thr = 0.20

    o_win = 0.16 * s_xy_f
    frame_iqr_max = 0.045 * s_xy_f
    loc_iqr_max = 0.060 * s_xy_f
    max_obs_diff = 0.25 * s_xy_f
    clip_shift = 0.18 * s_xy_f

    low_band = (rz_sub >= rz_lo) & (rz_sub <= rz_hi)
    low_bank: dict[tuple[int, int, float], tuple[np.ndarray, np.ndarray]] = {}
    for s in range(n_sub):
        in_s_low = low_band & (sm_sub == s)
        if int(np.count_nonzero(in_s_low)) < 40:
            continue
        for ax in (0, 1):
            oa = 1 - ax
            for sgn in (1.0, -1.0):
                m_bank = in_s_low & ((sgn * rxy_sub[:, ax]) > 0.78)
                if int(np.count_nonzero(m_bank)) < 40:
                    continue
                low_bank[(s, ax, sgn)] = (sgn * xy_sub[m_bank, ax], xy_sub[m_bank, oa])

    if not low_bank:
        return dxy_tilt, 0

    obs_val = np.zeros((n_frames, 2), dtype=np.float64)
    w_obs = np.zeros((n_frames, 2), dtype=np.float64)
    is_tilt = np.zeros((n_frames, 2), dtype=bool)
    best_n = np.zeros((n_frames, 2), dtype=np.int64)

    f_order = np.argsort(v_sub, kind="mergesort")
    v_sorted = v_sub[f_order]
    xy_sorted = xy_sub[f_order]
    rxy_sorted = rxy_sub[f_order]
    rz_sorted = rz_sub[f_order]
    u_frames, f_starts, f_counts = np.unique(v_sorted, return_index=True, return_counts=True)

    for f_id, start_i, cnt_i in zip(u_frames, f_starts, f_counts):
        if int(cnt_i) < 12:
            continue
        sl = slice(int(start_i), int(start_i + cnt_i))
        xy_f = xy_sorted[sl]
        rxy_f = rxy_sorted[sl]
        rz_f = rz_sorted[sl]
        f_int = int(f_id)
        s_idx = int(sm[f_int])

        for ax in (0, 1):
            oa = 1 - ax
            for sgn in (1.0, -1.0):
                bank = low_bank.get((s_idx, ax, sgn))
                if bank is None:
                    continue
                m_side = (sgn * rxy_f[:, ax]) > 0.78
                n_side = int(np.count_nonzero(m_side))
                if n_side < 12 or n_side <= int(best_n[f_int, ax]):
                    continue
                u_f = sgn * xy_f[m_side, ax]
                frame_iqr = float(np.percentile(u_f, 75.0) - np.percentile(u_f, 25.0))
                if frame_iqr > frame_iqr_max:
                    continue
                u_med = float(np.median(u_f))
                o_med = float(np.median(xy_f[m_side, oa]))

                u_b, o_b = bank
                mloc = np.abs(o_b - o_med) <= o_win
                if int(np.count_nonzero(mloc)) < 30:
                    continue
                u_loc = u_b[mloc]
                loc_iqr = float(np.percentile(u_loc, 75.0) - np.percentile(u_loc, 25.0))
                if loc_iqr > loc_iqr_max:
                    continue
                u_ref = float(np.median(u_loc))
                if abs(u_med - u_ref) > max_obs_diff:
                    continue

                best_n[f_int, ax] = n_side
                rz_med = float(np.median(rz_f[m_side]))
                if rz_med > tilt_thr:
                    obs_val[f_int, ax] = float(np.clip(sgn * (u_ref - u_med), -clip_shift, clip_shift))
                    w_obs[f_int, ax] = 3.0
                    is_tilt[f_int, ax] = True
                elif rz_med >= rz_lo:
                    obs_val[f_int, ax] = 0.0
                    w_obs[f_int, ax] = 4.0
                    is_tilt[f_int, ax] = False

    split_idx = np.where(is_break)[0]
    seg_bounds = [0] + [int(i) for i in split_idx if 0 < int(i) < n_frames] + [n_frames]
    w_zero = 0.05
    applied_tilt = np.zeros(n_frames, dtype=bool)

    for s0, s1 in zip(seg_bounds[:-1], seg_bounds[1:]):
        m = s1 - s0
        if m <= 1 or not np.all(fin_tv[s0:s1]):
            continue
        dt_seg = dt_v[s0:s1]
        dt_step = np.where(np.isfinite(dt_seg[1:]) & (dt_seg[1:] > 0.0), dt_seg[1:], dt_med)
        ws_ = 0.15 / np.maximum(dt_step, 1e-2)
        diag_l = np.zeros(m, dtype=np.float64)
        diag_l[:-1] += ws_
        diag_l[1:] += ws_
        for ax in (0, 1):
            if not np.any(is_tilt[s0:s1, ax]):
                continue
            w_seg = w_obs[s0:s1, ax]
            obs_seg = obs_val[s0:s1, ax]
            ab = np.zeros((3, m), dtype=np.float64)
            ab[0, 1:] = -ws_
            ab[1, :] = w_seg + w_zero + diag_l
            ab[2, :-1] = -ws_
            dxy_tilt[s0:s1, ax] = solve_banded((1, 1), ab, w_seg * obs_seg)
            applied_tilt[s0:s1] |= is_tilt[s0:s1, ax]

    n_tilt = int(np.count_nonzero(applied_tilt))
    return dxy_tilt, n_tilt


def solve_pause_delimited_submap_coplanar_xy(
    submap_id: np.ndarray,
    v_idx: np.ndarray,
    xy_canon: np.ndarray,
    rxy_canon: np.ndarray,
    ray_z: np.ndarray,
    z_lvl: np.ndarray,
    pv_canon: np.ndarray,
    s_xy: float,
    s_z: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Aligns pause-delimited submaps in canonical XY via significance-gated Huber coplanar PGO.

    Extracts mid-height vertical wall slabs per pause-delimited submap, forms
    overlapping coplanar pairs (excluding large doorway/L-recess steps) plus
    adjacent continuous-wall anchors, and solves for per-submap 2D translations
    with gauge pinning on submap 0 only when a statistically significant split
    is detected.

    Args:
        submap_id: 1D array of integer submap labels for each VIO frame, shape `(N,)`.
        v_idx: 1D array of VIO frame indices per LiDAR point, shape `(M,)`.
        xy_canon: 2D canonical XY point coordinates in meters, shape `(M, 2)`.
        rxy_canon: 2D canonical XY unit/horizontal ray directions, shape `(M, 2)`.
        ray_z: 1D vertical ray direction component per point, shape `(M,)`.
        z_lvl: 1D gravity-leveled point height in meters, shape `(M,)`.
        pv_canon: 2D canonical XY VIO frame positions in meters, shape `(N, 2)`.
        s_xy: Adaptive horizontal room scale in meters (`> 0`).
        s_z: Adaptive vertical room scale in meters (`> 0`).

    Returns:
        Tuple `(dxy_frame, diag)` where `dxy_frame` has shape `(N, 2)` in meters
        and `diag` summarizes submap count, pair count, split gate, max shift,
        and solver runtime.
    """
    diag: dict[str, Any] = {
        "applied": False,
        "n_submaps": 0,
        "n_pairs": 0,
        "has_sig_split": False,
        "max_shift_m": 0.0,
        "solve_ms": 0.0,
    }

    def _coerce_int_1d(val: np.ndarray) -> np.ndarray | None:
        arr = np.asarray(val)
        if arr.ndim != 1:
            return None
        if arr.dtype.kind in ("i", "u"):
            return arr.astype(np.int64)
        if arr.dtype.kind == "f":
            if not np.all(np.isfinite(arr)) or not np.array_equal(arr, np.trunc(arr)):
                return None
            return arr.astype(np.int64)
        return None

    sm_raw = np.asarray(submap_id)
    if sm_raw.ndim != 1:
        return np.zeros((0, 2), dtype=np.float64), diag
    n_frames = len(sm_raw)
    dxy_frame = np.zeros((n_frames, 2), dtype=np.float64)
    if n_frames < 2:
        return dxy_frame, diag

    sm_arr = _coerce_int_1d(sm_raw)
    if sm_arr is None:
        return dxy_frame, diag

    u_sm, sm_inv = np.unique(sm_arr, return_inverse=True)
    n_sub = int(len(u_sm))
    diag["n_submaps"] = n_sub
    if n_sub < 2:
        return dxy_frame, diag

    s_xy_val = float(s_xy)
    s_z_val = float(s_z)
    if not (np.isfinite(s_xy_val) and s_xy_val > 0.0 and np.isfinite(s_z_val) and s_z_val > 0.0):
        return dxy_frame, diag

    v_idx_arr = _coerce_int_1d(v_idx)
    if v_idx_arr is None:
        return dxy_frame, diag

    pv_arr = np.asarray(pv_canon, dtype=np.float64)
    xy_arr = np.asarray(xy_canon, dtype=np.float64)
    rxy_arr = np.asarray(rxy_canon, dtype=np.float64)
    rz_arr = np.asarray(ray_z, dtype=np.float64)
    zl_arr = np.asarray(z_lvl, dtype=np.float64)

    if (
        pv_arr.shape != (n_frames, 2)
        or rz_arr.ndim != 1
        or zl_arr.ndim != 1
        or xy_arr.ndim != 2
        or xy_arr.shape[1] != 2
        or rxy_arr.ndim != 2
        or rxy_arr.shape[1] != 2
    ):
        return dxy_frame, diag

    n_pts = len(v_idx_arr)
    if (
        n_pts == 0
        or len(xy_arr) != n_pts
        or len(rxy_arr) != n_pts
        or len(rz_arr) != n_pts
        or len(zl_arr) != n_pts
    ):
        return dxy_frame, diag

    s_xy_f = max(s_xy_val, 1e-6)
    s_z_f = max(s_z_val, 1e-6)

    valid_pts = (
        (v_idx_arr >= 0)
        & (v_idx_arr < n_frames)
        & np.all(np.isfinite(xy_arr), axis=1)
        & np.all(np.isfinite(rxy_arr), axis=1)
        & np.isfinite(rz_arr)
        & np.isfinite(zl_arr)
    )
    wm_b = (
        valid_pts
        & (zl_arr >= 0.25 * s_z_f)
        & (zl_arr <= 0.86 * s_z_f)
        & (rz_arr >= -0.35)
        & (rz_arr <= 0.45)
    )
    if not np.any(wm_b):
        return dxy_frame, diag

    v_sub = v_idx_arr[wm_b]
    xy_b = xy_arr[wm_b]
    rxy_b = rxy_arr[wm_b]
    sm_pts = sm_inv[v_sub]

    sm_walls: dict[tuple[int, int, float], dict[str, Any]] = {}
    for s in range(n_sub):
        in_s = sm_pts == s
        if int(np.count_nonzero(in_s)) < 250:
            continue
        for ax in (0, 1):
            oa = 1 - ax
            for sgn in (1.0, -1.0):
                m = in_s & ((sgn * rxy_b[:, ax]) > 0.75)
                if int(np.count_nonzero(m)) < 250:
                    continue
                u = sgn * xy_b[m, ax]
                o = xy_b[m, oa]
                o_lo = float(np.percentile(o, 5.0))
                o_hi = float(np.percentile(o, 95.0))
                if (o_hi - o_lo) < 0.25 * s_xy_f:
                    continue
                iqr = float(np.percentile(u, 75.0) - np.percentile(u, 25.0))
                sm_walls[(s, ax, sgn)] = {
                    "u_med": float(np.median(u)),
                    "iqr": iqr,
                    "o_lo": o_lo,
                    "o_hi": o_hi,
                    "u": u,
                    "o": o,
                }

    pairs: list[tuple[int, int, int, float, float, float]] = []
    has_sig_split = False
    for s1 in range(n_sub):
        for s2 in range(s1 + 1, n_sub):
            for ax in (0, 1):
                for sgn in (1.0, -1.0):
                    w1 = sm_walls.get((s1, ax, sgn))
                    w2 = sm_walls.get((s2, ax, sgn))
                    if w1 is None or w2 is None:
                        continue
                    max_iqr = max(w1["iqr"], w2["iqr"])
                    if max_iqr > 0.12 * s_xy_f:
                        continue
                    ov_lo = max(w1["o_lo"], w2["o_lo"])
                    ov_hi = min(w1["o_hi"], w2["o_hi"])
                    ov = ov_hi - ov_lo
                    is_overlap = ov >= 0.02 * s_xy_f
                    is_adj_cont = (s2 == s1 + 1) and (ov >= -0.06 * s_xy_f)
                    if not (is_overlap or is_adj_cont):
                        continue
                    if is_overlap:
                        m1 = (w1["o"] >= ov_lo) & (w1["o"] <= ov_hi)
                        m2 = (w2["o"] >= ov_lo) & (w2["o"] <= ov_hi)
                        if int(np.count_nonzero(m1)) < 30 or int(np.count_nonzero(m2)) < 30:
                            continue
                        du = float(np.median(w2["u"][m2]) - np.median(w1["u"][m1]))
                        if abs(du) > 0.12 * s_xy_f:
                            continue
                        if abs(du) > max(1.5 * max_iqr, 0.05 * s_xy_f):
                            has_sig_split = True
                    else:
                        du = float(w2["u_med"] - w1["u_med"])
                        if abs(du) > 0.03 * s_xy_f:
                            continue
                    sig = max(0.015 * s_xy_f, 0.5 * (w1["iqr"] + w2["iqr"]))
                    pairs.append((s1, s2, ax, sgn, du, sig))

    diag["n_pairs"] = len(pairs)
    diag["has_sig_split"] = bool(has_sig_split)
    if not (pairs and has_sig_split):
        return dxy_frame, diag

    t0 = time.perf_counter()
    loop_closed = False
    sig_loop = 0.08 * s_xy_f
    if np.all(np.isfinite(pv_arr[[0, -1]])):
        loop_d = float(np.linalg.norm(pv_arr[-1] - pv_arr[0]))
        if loop_d < 0.30 * s_xy_f:
            loop_closed = True
            sig_loop = max(0.08 * s_xy_f, loop_d)

    s_first = int(sm_inv[0])
    s_last = int(sm_inv[-1])
    sig_pin = 1e-4 * s_xy_f
    sig_adj = 0.10 * s_xy_f

    def _res_xy(x: np.ndarray) -> np.ndarray:
        d = x.reshape(n_sub, 2)
        r: list[float] = [
            float(d[s_first, 0] / sig_pin),
            float(d[s_first, 1] / sig_pin),
        ]
        if loop_closed and s_last != s_first:
            r.append(float((d[s_last, 0] - d[s_first, 0]) / sig_loop))
            r.append(float((d[s_last, 1] - d[s_first, 1]) / sig_loop))
        for s in range(n_sub - 1):
            r.append(float((d[s + 1, 0] - d[s, 0]) / sig_adj))
            r.append(float((d[s + 1, 1] - d[s, 1]) / sig_adj))
        for s1, s2, ax, sgn, du, sig in pairs:
            r.append(float((du + sgn * (d[s2, ax] - d[s1, ax])) / sig))
        return np.asarray(r, dtype=np.float64)

    sol = least_squares(
        _res_xy,
        np.zeros(2 * n_sub, dtype=np.float64),
        loss="huber",
        f_scale=2.0,
    )
    diag["solve_ms"] = float((time.perf_counter() - t0) * 1000.0)

    if not np.all(np.isfinite(sol.x)):
        return dxy_frame, diag

    dxy_sm = sol.x.reshape(n_sub, 2)
    dxy_frame = dxy_sm[sm_inv]
    diag["max_shift_m"] = float(np.max(np.linalg.norm(dxy_sm, axis=1)))
    diag["applied"] = True
    return dxy_frame, diag


def _match_lidar_to_vio_nearest_within_gap(
    t_v: np.ndarray,
    lidar_ts: np.ndarray,
    max_dt_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Associates each LiDAR timestamp to its nearest VIO timestamp within a pause-gap bound.

    Assumes finite entries in `t_v` are sorted in non-decreasing order and both
    `t_v` and `lidar_ts` are expressed in seconds.

    Args:
        t_v: 1D array of VIO frame timestamps in seconds (sorted non-decreasing).
        lidar_ts: 1D array of LiDAR packet timestamps in seconds.
        max_dt_s: Maximum allowed absolute timestamp discrepancy in seconds.
            If `None` (default), uses `max(2.0 * median_positive_dt, 0.12)`
            computed from `t_v` (falling back to `0.067 s` when no positive
            `dt` exists). `max_dt_s == 0.0` matches exact timestamps only;
            `max_dt_s < 0.0` or non-finite values reject all matches.

    Returns:
        Tuple `(f_indices, v_indices)` of 1D `int64` index arrays into
        `lidar_ts` and `t_v` respectively, containing only finite pairs within
        `max_dt_s` and inside the finite span `[t_v_fin[0], t_v_fin[-1]]`.
    """
    empty = np.empty(0, dtype=np.int64)
    if len(t_v) == 0 or len(lidar_ts) == 0:
        return empty, empty.copy()

    if max_dt_s is not None:
        max_dt_val = float(max_dt_s)
        if not np.isfinite(max_dt_val) or max_dt_val < 0.0:
            return empty, empty.copy()

    v_fin = np.flatnonzero(np.isfinite(t_v))
    if len(v_fin) == 0:
        return empty, empty.copy()
    t_v_fin = t_v[v_fin]

    dt_v = np.diff(t_v_fin)
    pos_dt = dt_v[dt_v > 0.0]
    dt_med = float(np.median(pos_dt)) if len(pos_dt) else 0.067
    max_dt = float(max_dt_s) if max_dt_s is not None else max(2.0 * dt_med, 0.12)

    in_time = np.isfinite(lidar_ts) & (lidar_ts >= t_v_fin[0]) & (lidar_ts <= t_v_fin[-1])
    f_cand = np.where(in_time)[0]
    if len(f_cand) == 0:
        return empty, empty.copy()

    t_cand = lidar_ts[f_cand]
    idx_r = np.searchsorted(t_v_fin, t_cand)
    idx_hi = np.minimum(idx_r, len(t_v_fin) - 1)
    idx_lo = np.maximum(idx_r - 1, 0)
    v_cand = np.where(np.abs(t_cand - t_v_fin[idx_lo]) < np.abs(t_cand - t_v_fin[idx_hi]), idx_lo, idx_hi)
    within = np.abs(t_cand - t_v_fin[v_cand]) <= max_dt
    return f_cand[within].astype(np.int64), v_fin[v_cand[within]].astype(np.int64)


def compute_subwindow_dxy_from_raw(
    vio_df,
    lidar_df,
    odo_df,
    tof_pack: dict,
    grav: np.ndarray | list[float],
    session_dir: str | None = None,
    s_scale: float = 1.0,
    cardinal_rot_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes horizontal (XY) submap coplanar loop-closure corrections in 6s temporal windows."""
    import time
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    from app.services.calibration import (
        probe_session_image_size,
        remap_lidar_zones_to_camera_frame,
        resolve_sensor_to_vio_rotation,
    )
    from app.services.plane_segmentation import align_rotation

    vio_df.attrs.pop("_last_pgo_frame_dxy_m", None)
    vio_df.attrs.pop("_last_pgo_step5_diag", None)

    t_v = (
        vio_df["device_timestamp_ns"].to_numpy(dtype=np.float64) * 1e-9
        if "device_timestamp_ns" in vio_df.columns
        else vio_df["timestamp"].to_numpy(dtype=np.float64) * 1e-9
    )
    if len(t_v) < 10 or lidar_df is None or len(lidar_df) == 0:
        return np.zeros((1, 2), dtype=np.float64), np.eye(2, dtype=np.float64)
    if not (np.isfinite(t_v[0]) and np.isfinite(t_v[-1])):
        return np.zeros((1, 2), dtype=np.float64), np.eye(2, dtype=np.float64)
    t_rel = t_v - t_v[0]
    T = float(t_rel[-1])
    if not np.isfinite(T) or T <= 1.0:
        return np.zeros((1, 2), dtype=np.float64), np.eye(2, dtype=np.float64)

    p_v = vio_df[["x", "y", "z"]].to_numpy(dtype=np.float64) * s_scale
    q_v = vio_df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
    R_wc_all = Rotation.from_quat(q_v).as_matrix()

    g = np.asarray(grav, dtype=np.float64).reshape(3)
    r_align = align_rotation(g / max(np.linalg.norm(g), 1e-6))
    p_v_g = (r_align @ p_v.T).T

    T_lc = np.asarray(tof_pack["T_lidar_camera"], dtype=np.float64)
    R_cl, t_cl = T_lc[:3, :3], T_lc[:3, 3] * s_scale
    rays = np.asarray(tof_pack["rays"], dtype=np.float64)
    rot_deg = int(tof_pack.get("camera_sensor_to_display_rotation_deg", 90))
    flip_h, flip_v = bool(tof_pack.get("flip_h", False)), bool(tof_pack.get("flip_v", False))
    img_w, img_h = probe_session_image_size(session_dir=session_dir, default_size=(640, 480))
    session_R_dc = resolve_sensor_to_vio_rotation(rot_deg, img_w, img_h, R_wc_all, g, pose_source="server_vio")

    lidar_ts = (
        lidar_df["device_timestamp_ns"].to_numpy(dtype=np.float64) * 1e-9
        if "device_timestamp_ns" in lidar_df
        else lidar_df["mobile_receive_timestamp_nanos"].to_numpy(dtype=np.float64) * 1e-9
        if "mobile_receive_timestamp_nanos" in lidar_df
        else lidar_df["timestamp"].to_numpy(dtype=np.float64) * 1e-9
    )
    d_cols = [f"distance_{i}" for i in range(64)] if "distance_0" in lidar_df.columns else [f"d{i}" for i in range(64)]
    s_cols = [f"status_{i}" for i in range(64)] if "distance_0" in lidar_df.columns else [f"s{i}" for i in range(64)]
    scale_d = (1.0 if "distance_0" in lidar_df.columns else 0.001) * s_scale
    perm = remap_lidar_zones_to_camera_frame(np.arange(64), rot_deg=rot_deg, flip_h=flip_h, flip_v=flip_v)
    d_arr = lidar_df[d_cols].to_numpy(dtype=np.float64)[:, perm] * scale_d
    s_arr = lidar_df[s_cols].to_numpy(dtype=int)[:, perm]
    s_unit = _resolve_intrinsic_scale(p_v, d_arr, s_arr, s_scale)

    rays_pinhole = rays / np.maximum(np.abs(rays[:, 2:3]), 1e-6)
    rays_unit = rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-6)
    rays_cam_p = (R_cl @ rays_pinhole.T).T
    rays_cam_u = (R_cl @ rays_unit.T).T

    R_wc_eff = np.einsum("fij,jk->fik", R_wc_all, session_R_dc)
    R_grav_cam = np.einsum("ij,fjk->fik", r_align, R_wc_eff)

    in_time = np.isfinite(lidar_ts) & (lidar_ts >= t_v[0]) & (lidar_ts <= t_v[-1])
    f_indices = np.where(in_time)[0]
    if len(f_indices) == 0:
        return np.zeros((1, 2), dtype=np.float64), np.eye(2, dtype=np.float64)
    v_fin = np.flatnonzero(np.isfinite(t_v))
    if len(v_fin) < 2:
        return np.zeros((1, 2), dtype=np.float64), np.eye(2, dtype=np.float64)
    t_v_fin = t_v[v_fin]
    v_indices = v_fin[np.minimum(np.searchsorted(t_v_fin, lidar_ts[f_indices]), len(t_v_fin) - 1)]

    def _project_lidar_pairs(
        f_arr: np.ndarray,
        v_arr: np.ndarray,
        *,
        collect_norms: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float]]:
        pts_out: list[np.ndarray] = []
        ray_out: list[np.ndarray] = []
        vidx_out: list[np.ndarray] = []
        norm_out: list[np.ndarray] = []
        norm_w_out: list[float] = []
        for fi, idx in zip(f_arr, v_arr):
            d = d_arr[fi]
            s = s_arr[fi]
            valid = (s == 5) & (d > 0.03 * s_unit) & (d < 6.0 * s_unit)
            nv = int(np.count_nonzero(valid))
            if nv == 0:
                continue
            R_gc = R_grav_cam[idx]
            pts_c = rays_cam_p[valid] * d[valid, None] + t_cl
            pts_grav = (R_gc @ pts_c.T).T + p_v_g[idx]
            ray_grav = (R_gc @ rays_cam_u[valid].T).T
            pts_out.append(pts_grav)
            ray_out.append(ray_grav)
            vidx_out.append(np.full(nv, idx, dtype=np.int32))
            if collect_norms and nv >= 24:
                c_p = pts_grav - np.mean(pts_grav, axis=0)
                _, s_val, vh = np.linalg.svd(c_p, full_matrices=False)
                n_f = vh[2]
                if np.dot(n_f, ray_grav[0]) < 0.0:
                    n_f = -n_f
                if abs(n_f[2]) < 0.18 and s_val[2] < 0.12 * s_val[1]:
                    norm_out.append(n_f[:2] / np.linalg.norm(n_f[:2]))
                    norm_w_out.append(float(nv) / max(float(s_val[2] / max(s_val[1], 1e-6)), 0.01))
        return pts_out, ray_out, vidx_out, norm_out, norm_w_out

    pts_list, ray_list, vidx_list, norm_list, norm_weight_list = _project_lidar_pairs(
        f_indices, v_indices, collect_norms=True
    )

    if not pts_list or not norm_list:
        return np.zeros((1, 2), dtype=np.float64), np.eye(2, dtype=np.float64)

    wb_g = np.vstack(pts_list)
    ray_g = np.vstack(ray_list)
    v_idx = np.concatenate(vidx_list)
    rel_z = wb_g[:, 2] - p_v_g[v_idx, 2]
    s_z = _resolve_vertical_scale(wb_g[:, 2], ray_g[:, 2], rel_z=rel_z, v_idx=v_idx, n_frames=len(t_v), s_fallback=1.60 * s_unit)
    down_m = (ray_g[:, 2] <= -0.75) & (rel_z <= -0.20 * s_z)
    z_fl = float(np.percentile(wb_g[down_m, 2], 5.0)) if np.any(down_m) else float(np.percentile(wb_g[:, 2], 2.0))

    def _compute_wall_masks(
        z_lvl_in: np.ndarray,
        ray_g_in: np.ndarray,
        pts_pf: list[np.ndarray],
        ray_pf: list[np.ndarray],
        s_z_in: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        s_z_p = s_z if s_z_in is None else float(s_z_in)
        low_m = (z_lvl_in >= 0.35 * s_z_p) & (z_lvl_in <= 0.86 * s_z_p) & (np.abs(ray_g_in[:, 2]) <= 0.45)
        if np.count_nonzero(low_m) < 60:
            low_m = (z_lvl_in >= 0.16 * s_z_p) & (z_lvl_in <= 0.86 * s_z_p) & (np.abs(ray_g_in[:, 2]) <= 0.45)
        vw_m = extract_vertical_wall_frame_mask(pts_pf, ray_pf, s_unit)
        high_m = vw_m & (z_lvl_in >= 0.12 * s_z_p) & (z_lvl_in <= 0.94 * s_z_p) & (np.abs(ray_g_in[:, 2]) <= 0.82)
        return low_m, (low_m | high_m)

    z_lvl = wb_g[:, 2] - z_fl
    w_m_low, w_m_vert = _compute_wall_masks(z_lvl, ray_g, pts_list, ray_list)
    if np.count_nonzero(w_m_vert) < 60:
        return np.zeros((1, 2), dtype=np.float64), np.eye(2, dtype=np.float64)

    norms = np.array(norm_list, dtype=np.float64)
    th_mod = np.degrees(np.arctan2(norms[:, 1], norms[:, 0])) % 90.0
    norm_weights = np.asarray(norm_weight_list, dtype=np.float64)
    counts, edges = np.histogram(th_mod, bins=900, range=(0.0, 90.0), weights=norm_weights)
    bc = 0.5 * (edges[:-1] + edges[1:])
    pk = float(bc[int(np.argmax(gaussian_filter1d(counts.astype(float), sigma=15.0, mode="wrap")))])

    init_m = np.isfinite(t_rel[v_idx]) & (t_rel[v_idx] <= 18.0) & (np.abs(ray_g[:, 2]) <= 0.45)
    f_init = np.mean(ray_g[init_m, :2], axis=0) if np.any(init_m) else np.mean(ray_g[:, :2], axis=0)
    if np.linalg.norm(f_init) < 1e-6:
        f_init = np.array([0.0, 1.0], dtype=np.float64)
    f_init = f_init / np.linalg.norm(f_init)
    best_dot = -2.0
    R_canon = np.eye(2, dtype=np.float64)
    for k_rot in range(4):
        th_c = np.radians(-pk + 90.0 * k_rot)
        R_cand = np.array([[np.cos(th_c), -np.sin(th_c)], [np.sin(th_c), np.cos(th_c)]], dtype=np.float64)
        dot_y = float(R_cand[1, :] @ f_init)
        if dot_y > best_dot:
            best_dot = dot_y
            R_canon = R_cand

    if cardinal_rot_k is not None:
        th_c = np.radians(-pk + 90.0 * (int(cardinal_rot_k) % 4))
        R_m = np.array([[np.cos(th_c), -np.sin(th_c)], [np.sin(th_c), np.cos(th_c)]], dtype=np.float64)
    else:
        R_m = R_canon

    xy_m = wb_g[:, :2] @ R_canon.T
    rxy_m = ray_g[:, :2] @ R_canon.T
    pv_m = p_v_g[:, :2] @ R_canon.T
    dt_v = np.diff(t_v, prepend=t_v[0])
    dt_diff = np.diff(t_v)
    pos_dt = dt_diff[np.isfinite(dt_diff) & (dt_diff > 0.0)]
    dt_med = float(np.median(pos_dt)) if len(pos_dt) else 0.0
    pause_thresh = max(5.0 * dt_med, 0.30)
    submap_id = np.concatenate([[0], np.cumsum((dt_diff > pause_thresh).astype(np.int64))])
    s_xy = min(0.75 * float(s_z), 0.95 * float(s_unit))

    win_dt = max(6.0, float(T) / 120.0) if T > 0.0 else 6.0
    n_win = min(120, max(1, int(np.ceil(T / win_dt))))
    pz_win = np.zeros(n_win, dtype=np.float64)
    win_submap = np.zeros(n_win, dtype=int)
    for w in range(n_win):
        t0, t1 = w * win_dt, (w + 1) * win_dt if w < n_win - 1 else (T + 1e-6)
        vm = (t_rel >= t0) & (t_rel < t1)
        if np.any(vm):
            pz_win[w] = float(np.median(p_v_g[vm, 2]))
            win_submap[w] = int(np.median(submap_id[vm]))
        elif w > 0:
            pz_win[w] = pz_win[w - 1]
            win_submap[w] = win_submap[w - 1]

    sigma_drift_val = 0.035 * s_unit
    sigma_wall = 0.026 * s_xy
    has_submap_breaks = bool(n_win > 0 and win_submap[-1] > 0)

    def _build_floor_obs_4dof(
        rel_z_in: np.ndarray, ray_g_in: np.ndarray, v_idx_in: np.ndarray
    ) -> list[dict]:
        down_m_in = (ray_g_in[:, 2] <= -0.70) & (rel_z_in <= -0.15 * s_unit)
        obs: list[dict] = []
        for w in range(n_win):
            t0, t1 = w * win_dt, (w + 1) * win_dt if w < n_win - 1 else (T + 1e-6)
            fm_w = down_m_in & (t_rel[v_idx_in] >= t0) & (t_rel[v_idx_in] < t1)
            if int(np.count_nonzero(fm_w)) >= 15:
                obs.append(
                    {
                        "pose_idx": int(w),
                        "z_floor_cam": float(np.median(rel_z_in[fm_w])),
                        "sigma_z": 0.015 * s_unit,
                    }
                )
        return obs

    rel_z_all = wb_g[:, 2] - p_v_g[v_idx, 2]
    floor_obs_4dof = _build_floor_obs_4dof(rel_z_all, ray_g, v_idx)

    def _solve_4dof_subwindow_pass(
        pv_cur: np.ndarray,
        xy_cur: np.ndarray,
        rxy_cur: np.ndarray,
        *,
        v_idx_cur: np.ndarray | None = None,
        w_m_vert_cur: np.ndarray | None = None,
        w_m_low_cur: np.ndarray | None = None,
        ray_g_cur: np.ndarray | None = None,
        rel_z_cur: np.ndarray | None = None,
        s_xy_cur: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
        """Runs one 4-DoF subwindow PGO + Step 4 frame refinement pass in the canonical `R_canon` frame.

        Kept nested inside `compute_subwindow_dxy_from_raw` so AST/source inspection tests
        in `test_pose_graph_optimizer.py` and `test_no_vggt_neuro_symbolic_regression.py`
        continue to observe direct calls to `collapse_double_wall_planes_em` and
        `optimize_joint_4dof_planar_pgo`. Returns `(dxy_win, dpsi_win, frame_dxy, merged_count, solve_ms)`
        expressed as incremental deltas relative to `(pv_cur, xy_cur, rxy_cur)`.
        """
        v_idx_p = v_idx if v_idx_cur is None else v_idx_cur
        w_m_vert_p = w_m_vert if w_m_vert_cur is None else w_m_vert_cur
        ray_g_p = ray_g if ray_g_cur is None else ray_g_cur
        s_xy_p = s_xy if s_xy_cur is None else float(s_xy_cur)
        sigma_wall_p = 0.026 * s_xy_p
        if w_m_low_cur is not None:
            w_m_low_p = w_m_low_cur
        elif w_m_vert_cur is not None or ray_g_cur is not None:
            w_m_low_p = w_m_vert_p & (np.abs(ray_g_p[:, 2]) <= 0.45)
        else:
            w_m_low_p = w_m_low
        floor_obs_p = (
            _build_floor_obs_4dof(rel_z_cur, ray_g_p, v_idx_p)
            if rel_z_cur is not None
            else floor_obs_4dof
        )

        pv_win = np.zeros((n_win, 2), dtype=np.float64)
        for w in range(n_win):
            t0, t1 = w * win_dt, (w + 1) * win_dt if w < n_win - 1 else (T + 1e-6)
            vm = (t_rel >= t0) & (t_rel < t1)
            if np.any(vm):
                pv_win[w] = np.median(pv_cur[vm], axis=0)
            elif w > 0:
                pv_win[w] = pv_win[w - 1]

        axis_obs_windows = [0, 0]
        wall_obs_4dof: list[dict] = []
        plane_clusters: list[dict] = []
        em_merged_planes_total = 0

        for ax in (0, 1):
            oa = 1 - ax
            for sign in (+1.0, -1.0):
                alpha_nom = (0.0 if sign > 0 else float(np.pi)) if ax == 0 else (0.5 * float(np.pi) if sign > 0 else -0.5 * float(np.pi))
                t_sign = float(sign) if ax == 0 else -float(sign)
                w_obs = {}
                w_meta = {}
                for w in range(n_win):
                    t0, t1 = w * win_dt, (w + 1) * win_dt if w < n_win - 1 else (T + 1e-6)
                    in_win_dir = (t_rel[v_idx_p] >= t0) & (t_rel[v_idx_p] < t1) & ((sign * rxy_cur[:, ax]) > 0.75)
                    pm_low_w = w_m_low_p & in_win_dir
                    n_low_w = int(np.count_nonzero(pm_low_w))
                    if n_low_w >= 60:
                        pm = pm_low_w
                        pm_anchor = pm_low_w
                        is_low_pm = np.ones(n_low_w, dtype=bool)
                    else:
                        pm_vert_w = w_m_vert_p & in_win_dir
                        if int(np.count_nonzero(pm_vert_w)) < 60:
                            continue
                        pm = pm_vert_w
                        pm_anchor = pm_low_w if n_low_w >= 25 else pm_vert_w
                        is_low_pm = np.abs(ray_g_p[pm, 2]) <= 0.45

                    u_pts = sign * xy_cur[pm, ax]
                    o_pts = xy_cur[pm, oa]
                    o0 = float(np.percentile(o_pts, 15.0))
                    o1 = float(np.percentile(o_pts, 85.0))
                    t_pts = t_sign * o_pts
                    t_lo = float(np.percentile(t_pts, 15.0))
                    t_hi = float(np.percentile(t_pts, 85.0))
                    span_t = (min(t_lo, t_hi), max(t_lo, t_hi))
                    w_obs[w] = (u_pts, o_pts, o0, o1, is_low_pm)

                    v_pm = v_idx_p[pm]
                    v_pm_anc = v_idx_p[pm_anchor]
                    u_pts_anc = sign * xy_cur[pm_anchor, ax]
                    o_pts_anc = xy_cur[pm_anchor, oa]
                    sub_idx = np.linspace(0, len(u_pts_anc) - 1, min(len(u_pts_anc), 128), dtype=np.int64)
                    orig_sub = pv_cur[v_pm_anc][sub_idx]
                    hits_sub = xy_cur[pm_anchor][sub_idx]
                    frame_angles = []
                    for f_id in np.unique(v_pm):
                        fm = v_pm == f_id
                        if int(np.count_nonzero(fm)) < 12:
                            continue
                        tf = t_pts[fm]
                        uf = u_pts[fm]
                        if float(np.ptp(tf)) <= 0.15 * s_xy_p:
                            continue
                        tc = tf - float(np.mean(tf))
                        uc = uf - float(np.mean(uf))
                        var_t = float(np.dot(tc, tc))
                        if var_t <= 1e-9:
                            continue
                        slope_f = float(np.dot(tc, uc) / var_t)
                        res_f = uc - slope_f * tc
                        mad_f = 1.4826 * float(np.median(np.abs(res_f - np.median(res_f))))
                        if mad_f <= 0.008 * s_xy_p:
                            frame_angles.append(-float(np.arctan(slope_f)))
                    delta_alpha_w = 0.0
                    if len(frame_angles) >= 5:
                        med_ang = float(np.median(frame_angles))
                        if abs(med_ang) >= 0.015:
                            delta_alpha_w = med_ang

                    alpha_obs = float(_wrap_angle(alpha_nom + delta_alpha_w))
                    n_obs = np.array([np.cos(alpha_obs), np.sin(alpha_obs)], dtype=np.float64)
                    p_med_xy = np.array(
                        [float(np.median(xy_cur[pm_anchor, 0])), float(np.median(xy_cur[pm_anchor, 1]))],
                        dtype=np.float64,
                    )
                    d_obs = float(n_obs @ p_med_xy)
                    o_med_anc = float(np.median(o_pts_anc))
                    u_perp = u_pts_anc + float(np.tan(delta_alpha_w)) * t_sign * (o_pts_anc - o_med_anc)
                    iqr_perp = float(np.percentile(u_perp, 75.0) - np.percentile(u_perp, 25.0))
                    sig_mad = max(1.4826 * float(np.median(np.abs(u_perp - np.median(u_perp)))), 0.008 * s_xy_p)
                    w_meta[w] = {
                        "d_obs": d_obs,
                        "alpha_obs": alpha_obs,
                        "n_obs": n_obs,
                        "p_med_xy": p_med_xy,
                        "proj_n": xy_cur[pm] @ n_obs,
                        "sigma_mad": sig_mad,
                        "iqr_perp": iqr_perp,
                        "o0": o0,
                        "o1": o1,
                        "span_t": span_t,
                        "orig_sub": orig_sub,
                        "hits_sub": hits_sub,
                        "count": int(len(u_pts)),
                    }

                axis_obs_windows[ax] += len(w_obs)
                ws = sorted(w_obs.keys())
                if not ws:
                    continue

                raw_to_merged_pid: dict[str, str] = {f"p_{ax}_{int(sign)}_{w}": f"p_{ax}_{int(sign)}_{w}" for w in ws}
                flat_ws = [w for w in ws if w_meta[w]["iqr_perp"] <= (sigma_wall_p if n_win > 4 else 0.055 * s_xy_p)]
                if len(flat_ws) >= 2 and (n_win <= 4 or not has_submap_breaks):
                    cand_planes = []
                    for w in flat_ws:
                        mw = w_meta[w]
                        cand_planes.append(
                            {
                                "plane_id": f"p_{ax}_{int(sign)}_{w}",
                                "alpha": mw["alpha_obs"],
                                "d": mw["d_obs"],
                                "tangent_span": mw["span_t"],
                                "sigma_mad": mw["sigma_mad"],
                                "sigma_drift": sigma_drift_val,
                                "fisher_info": float(mw["count"]) / max(mw["sigma_mad"] ** 2, 1e-9),
                                "has_visibility_violation": False,
                                "ray_origins_xy": mw["orig_sub"],
                                "ray_hits_xy": mw["hits_sub"],
                                "s5_count": mw["count"],
                            }
                        )
                    merged_planes = collapse_double_wall_planes_em(cand_planes, max_angle_diff_deg=10.0, num_em_iters=3)
                    for mp in merged_planes:
                        mp_id = str(mp["plane_id"])
                        for orig_id in mp.get("merged_plane_ids", [mp_id]):
                            raw_to_merged_pid[str(orig_id)] = mp_id

                uf_parent: dict[str, str] = {pid_v: pid_v for pid_v in raw_to_merged_pid.values()}

                def _uf_find(x_id: str) -> str:
                    while uf_parent.get(x_id, x_id) != x_id:
                        uf_parent[x_id] = uf_parent.get(uf_parent[x_id], uf_parent[x_id])
                        x_id = uf_parent[x_id]
                    return x_id

                def _uf_union(a_id: str, b_id: str) -> None:
                    ra, rb = _uf_find(a_id), _uf_find(b_id)
                    if ra != rb:
                        if ra < rb:
                            uf_parent[rb] = ra
                        else:
                            uf_parent[ra] = rb

                win_verified_mask: dict[int, np.ndarray] = {}
                min_win_gap = 4 if (has_submap_breaks and n_win >= 8) else MIN_LOOP_WIN_GAP
                for i in range(len(ws)):
                    for j in range(i + 1, len(ws)):
                        wi, wj = ws[i], ws[j]
                        ui, oi, o0_i, o1_i, low_i = w_obs[wi]
                        uj, oj, o0_j, o1_j, low_j = w_obs[wj]
                        ov_lo = max(o0_i, o0_j)
                        ov_hi = min(o1_i, o1_j)
                        if ov_hi - ov_lo < 0.08 * s_xy_p:
                            continue
                        mi = (oi >= ov_lo) & (oi <= ov_hi)
                        mj = (oj >= ov_lo) & (oj <= ov_hi)
                        if int(np.count_nonzero(mi)) < 25 or int(np.count_nonzero(mj)) < 25:
                            continue
                        mi_low = mi & low_i
                        mj_low = mj & low_j
                        mi_use = mi_low if int(np.count_nonzero(mi_low)) >= 25 else mi
                        mj_use = mj_low if int(np.count_nonzero(mj_low)) >= 25 else mj
                        iqr_i = float(np.percentile(ui[mi_use], 75.0) - np.percentile(ui[mi_use], 25.0))
                        iqr_j = float(np.percentile(uj[mj_use], 75.0) - np.percentile(uj[mj_use], 25.0))
                        if abs(wj - wi) < min_win_gap:
                            d_alpha_ij = abs(float(_wrap_angle(w_meta[wi]["alpha_obs"] - w_meta[wj]["alpha_obs"])))
                            coplanar_tol = max(w_meta[wi]["sigma_mad"] + w_meta[wj]["sigma_mad"], 0.022 * s_xy_p)
                            du_adj = float(np.median(ui[mi_use]) - np.median(uj[mj_use]))
                            if (
                                win_submap[wi] == win_submap[wj]
                                and max(iqr_i, iqr_j) <= sigma_wall_p
                                and d_alpha_ij < float(np.radians(10.0))
                                and abs(du_adj) <= coplanar_tol
                                and _tangent_span_iou_1d(w_meta[wi]["span_t"], w_meta[wj]["span_t"]) > 0.50
                            ):
                                _uf_union(raw_to_merged_pid[f"p_{ax}_{int(sign)}_{wi}"], raw_to_merged_pid[f"p_{ax}_{int(sign)}_{wj}"])
                            continue
                        du_jump = abs(float(np.median(ui[mi_use]) - np.median(uj[mj_use])))
                        is_coplanar_jump = (
                            du_jump > max(2.5 * (w_meta[wi]["sigma_mad"] + w_meta[wj]["sigma_mad"]), 0.030 * s_xy_p)
                            and max(iqr_i, iqr_j) <= sigma_wall_p
                        )
                        if (
                            win_submap[wi] == win_submap[wj]
                            and abs(wj - wi) < 6
                            and float(np.linalg.norm(pv_win[wj] - pv_win[wi])) < 0.08 * s_xy_p
                            and not is_coplanar_jump
                        ):
                            continue
                        if abs(wj - wi) >= 6 and (
                            min(iqr_i, iqr_j) > (sigma_wall_p if has_submap_breaks else 0.065 * s_xy_p)
                            or max(iqr_i, iqr_j) > 0.080 * s_xy_p
                        ):
                            continue
                        if has_submap_breaks and max(iqr_i, iqr_j) > 0.042 * s_xy_p:
                            continue
                        submap_consistent = True
                        for w_chk, u_chk_med in ((wi, float(np.median(ui[mi_use]))), (wj, float(np.median(uj[mj_use])))):
                            sm_chk = win_submap[w_chk]
                            for w_adj in (w_chk - 1, w_chk + 1):
                                if w_adj in w_obs and win_submap[w_adj] == sm_chk:
                                    u_adj, o_adj, _, _, low_adj = w_obs[w_adj]
                                    m_adj = (o_adj >= ov_lo) & (o_adj <= ov_hi)
                                    if np.count_nonzero(m_adj) >= 25:
                                        m_adj_low = m_adj & low_adj
                                        m_adj_use = m_adj_low if int(np.count_nonzero(m_adj_low)) >= 25 else m_adj
                                        iqr_adj = float(np.percentile(u_adj[m_adj_use], 75.0) - np.percentile(u_adj[m_adj_use], 25.0))
                                        u_ref = float(np.median(u_adj[m_adj_use]))
                                        if iqr_adj <= sigma_wall_p and abs(u_chk_med - u_ref) > 0.055 * s_xy_p:
                                            submap_consistent = False
                                            break
                            if not submap_consistent:
                                break
                        if not submap_consistent:
                            continue
                        du = float(np.median(ui[mi_use]) - np.median(uj[mj_use]))
                        if abs(du) <= 0.18 * s_xy_p:
                            _uf_union(raw_to_merged_pid[f"p_{ax}_{int(sign)}_{wi}"], raw_to_merged_pid[f"p_{ax}_{int(sign)}_{wj}"])
                            win_verified_mask[wi] = (win_verified_mask[wi] | mi_use) if wi in win_verified_mask else mi_use.copy()
                            win_verified_mask[wj] = (win_verified_mask[wj] | mj_use) if wj in win_verified_mask else mj_use.copy()

                side_pids: set[str] = set()
                pid_windows: dict[str, set[int]] = {}
                for w in ws:
                    mw = w_meta[w]
                    raw_pid = f"p_{ax}_{int(sign)}_{w}"
                    merged_pid = _uf_find(raw_to_merged_pid[raw_pid])
                    side_pids.add(merged_pid)
                    pid_windows.setdefault(merged_pid, set()).add(int(w))
                    if w in win_verified_mask and int(np.count_nonzero(win_verified_mask[w])) >= 25:
                        proj_use = mw["proj_n"][win_verified_mask[w]]
                        d_use = float(np.median(proj_use))
                        sig_use = max(1.4826 * float(np.median(np.abs(proj_use - d_use))), 0.008 * s_xy_p)
                    else:
                        d_use = mw["d_obs"]
                        sig_use = mw["sigma_mad"]
                    dist_cam_w = float(d_use - float(mw["n_obs"] @ pv_win[w]))
                    wall_obs_4dof.append(
                        {
                            "pose_idx": int(w),
                            "plane_id": merged_pid,
                            "alpha_cam": mw["alpha_obs"],
                            "dist_cam": dist_cam_w,
                            "sigma_mad": sig_use,
                            "sigma_drift": sigma_drift_val,
                            "span_parallel": max(mw["o1"] - mw["o0"], 0.25 * s_xy_p),
                            "tangent_span": mw["span_t"],
                            "has_visibility_violation": False,
                            "ray_origins_xy": mw["orig_sub"],
                            "ray_hits_xy": mw["hits_sub"],
                            "s5_count": mw["count"],
                        }
                    )
                for pid_k, w_set in pid_windows.items():
                    if n_win > 4 and has_submap_breaks and len(w_set) < 2:
                        continue
                    plane_clusters.append(
                        {
                            "plane_id": pid_k,
                            "ax": int(ax),
                            "sign": float(sign),
                            "win_indices": sorted(w_set),
                        }
                    )
                em_merged_planes_total += len(side_pids)

        pid_pose_sets: dict[str, set[int]] = {}
        for wo in wall_obs_4dof:
            pid_pose_sets.setdefault(str(wo["plane_id"]), set()).add(int(wo["pose_idx"]))
        wall_obs_4dof_joint = [wo for wo in wall_obs_4dof if len(pid_pose_sets.get(str(wo["plane_id"]), ())) >= 2]

        p_init_xy = pv_win.copy()
        psi_init = np.zeros(n_win, dtype=np.float64)
        has_two_axis_wall_obs = bool(axis_obs_windows[0] > 0 and axis_obs_windows[1] > 0)
        coherent_yaw_drift = False
        if wall_obs_4dof_joint:
            by_pid: dict[str, list[dict]] = {}
            for o in wall_obs_4dof_joint:
                by_pid.setdefault(str(o["plane_id"]), []).append(o)
            psi_ests: dict[int, list[float]] = {}
            for obs_list in by_pid.values():
                if len(obs_list) < 2:
                    continue
                obs_sorted = sorted(obs_list, key=lambda item: int(item["pose_idx"]))
                a_ref, i_ref = float(obs_sorted[0]["alpha_cam"]), int(obs_sorted[0]["pose_idx"])
                for item in obs_sorted[1:]:
                    iw = int(item["pose_idx"])
                    if iw > i_ref:
                        psi_ests.setdefault(iw, []).append(float(_wrap_angle(a_ref - float(item["alpha_cam"]))))
            for iw in range(1, n_win):
                vals = psi_ests.get(iw, [])
                if vals:
                    med_v = float(np.median(vals))
                    mad_v = float(np.median(np.abs(np.asarray(vals) - med_v)))
                    if (len(vals) >= 2 and abs(med_v) >= 0.035 and mad_v <= 0.025) or (
                        not has_two_axis_wall_obs and len(vals) >= 1 and abs(med_v) >= 0.035
                    ):
                        psi_init[iw] = med_v
                        coherent_yaw_drift = True

        poses_4dof = np.column_stack([p_init_xy[:, 0], p_init_xy[:, 1], pz_win, psi_init])
        odo_edges_4dof: list[dict] = []
        mean_step_4dof = max(float(np.mean(np.linalg.norm(np.diff(p_init_xy, axis=0), axis=1))) if n_win > 1 else s_xy_p, 0.15 * s_xy_p)
        sigma_psi_odo = 0.15 if coherent_yaw_drift else 0.005
        for i_w in range(n_win - 1):
            dt_xy_w = p_init_xy[i_w + 1] - p_init_xy[i_w]
            dz_w = float(pz_win[i_w + 1] - pz_win[i_w])
            step_w = max(float(np.linalg.norm(dt_xy_w)), 0.25 * mean_step_4dof)
            is_gap_edge = bool(win_submap[i_w + 1] != win_submap[i_w])
            if coherent_yaw_drift or n_win <= 4:
                sig_xy_edge = max(1.0 * step_w, 0.20 * s_unit) if is_gap_edge else max(0.50 * step_w, 0.06 * s_unit)
            else:
                sig_xy_edge = max(0.40 * step_w, 0.035 * s_unit) if is_gap_edge else (0.30 * step_w)
            odo_edges_4dof.append(
                {
                    "i": i_w,
                    "j": i_w + 1,
                    "dt_xy": dt_xy_w,
                    "dz": dz_w,
                    "dpsi": 0.0,
                    "sigma_xy": sig_xy_edge,
                    "sigma_z": 0.15 * step_w,
                    "sigma_psi": sigma_psi_odo,
                }
            )

        t_4dof_start = time.perf_counter()
        if n_win >= 2 and wall_obs_4dof_joint:
            wall_obs_coarse = [
                {**wo, "sigma_mad": max(float(wo["sigma_mad"]), 0.5 * sigma_drift_val)}
                for wo in wall_obs_4dof_joint
            ]
            warm_poses_4dof, _, _ = optimize_joint_4dof_planar_pgo(
                poses_4dof,
                wall_obs_coarse,
                floor_observations=floor_obs_p if floor_obs_p else None,
                odometry_edges=odo_edges_4dof,
                num_em_iters=1,
                max_nfev=40,
            )
            opt_poses_4dof, opt_planes_4dof, _ = optimize_joint_4dof_planar_pgo(
                warm_poses_4dof,
                wall_obs_4dof_joint,
                floor_observations=floor_obs_p if floor_obs_p else None,
                odometry_edges=odo_edges_4dof,
                num_em_iters=1,
                max_nfev=80,
            )
            dxy_win_p = (opt_poses_4dof[:, :2] - pv_win).astype(np.float64)
        else:
            opt_poses_4dof, opt_planes_4dof = poses_4dof.copy(), []
            dxy_win_p = np.zeros((n_win, 2), dtype=np.float64)
        solve_ms_p = (time.perf_counter() - t_4dof_start) * 1000.0
        dpsi_win_p = opt_poses_4dof[:, 3] - opt_poses_4dof[0, 3] if len(opt_poses_4dof) > 0 else np.zeros(n_win, dtype=np.float64)

        frame_dxy_p = refine_frame_coplanar_xy_shifts(
            t_rel=t_rel,
            dt_v=dt_v,
            v_idx=v_idx_p,
            xy_m=xy_cur,
            rxy_m=rxy_cur,
            ray_z=ray_g_p[:, 2],
            w_m_vert=w_m_vert_p,
            pv_m=pv_cur,
            dxy_win_canon=dxy_win_p,
            dpsi_win=dpsi_win_p,
            win_dt=win_dt,
            plane_clusters=plane_clusters,
            s_xy=s_xy_p,
            s_unit=s_unit,
        )
        merged_count_p = int(max(len(opt_planes_4dof), em_merged_planes_total))
        return dxy_win_p, dpsi_win_p, frame_dxy_p, merged_count_p, solve_ms_p

    def _apply_canon_pass(
        pv_in: np.ndarray,
        xy_in: np.ndarray,
        rxy_in: np.ndarray,
        dxy_win_in: np.ndarray,
        dpsi_win_in: np.ndarray,
        frame_dxy_in: np.ndarray,
        v_idx_in: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Applies canonical-frame window/frame XY deltas and unwrapped yaw deltas to `(pv_in, xy_in, rxy_in)`."""
        v_idx_p = v_idx if v_idx_in is None else v_idx_in
        dxy_interp, dpsi_interp = _interp_window_xy_yaw(
            t_rel, len(dxy_win_in), dxy_win_in, dpsi_win_in, win_dt=float(win_dt)
        )
        pv_out = pv_in + dxy_interp + frame_dxy_in
        psi_h = dpsi_interp[v_idx_p]
        c_h = np.cos(psi_h)
        s_h = np.sin(psi_h)
        rel = xy_in - pv_in[v_idx_p]
        rel_rot = np.column_stack([c_h * rel[:, 0] - s_h * rel[:, 1], s_h * rel[:, 0] + c_h * rel[:, 1]])
        xy_out = pv_out[v_idx_p] + rel_rot
        rxy_out = np.column_stack([c_h * rxy_in[:, 0] - s_h * rxy_in[:, 1], s_h * rxy_in[:, 0] + c_h * rxy_in[:, 1]])
        return pv_out, xy_out, rxy_out

    # Initial 4-DoF subwindow PGO + Step 4 per-frame refinement in canonical Manhattan frame
    dxy_win_1, dpsi_win_1, frame_dxy_1, merged_1, solve_ms_1 = _solve_4dof_subwindow_pass(pv_m, xy_m, rxy_m)

    # Step 5 operates on pause-safe nearest-neighbor matches so pause-straddling packets cannot
    # corrupt Stage 1 tilt leveling, Stage 2 cross-submap coplanarity, or Pass 2 refinement.
    f_safe, v_safe = _match_lidar_to_vio_nearest_within_gap(t_v, lidar_ts)
    pts_safe, ray_safe, vidx_safe, _, _ = (
        _project_lidar_pairs(f_safe, v_safe, collect_norms=False)
        if len(f_safe) > 0
        else ([], [], [], [], [])
    )

    step4_already_refined = bool(len(frame_dxy_1) > 0 and float(np.max(np.abs(frame_dxy_1))) > 1e-4 * s_xy)
    tilt_dxy_canon = np.zeros((len(t_v), 2), dtype=np.float64)
    n_tilt_frames = 0
    if pts_safe:
        wb_g_s = np.vstack(pts_safe)
        ray_g_s = np.vstack(ray_safe)
        v_idx_s = np.concatenate(vidx_safe)
        rel_z_s = wb_g_s[:, 2] - p_v_g[v_idx_s, 2]
        s_z_s = _resolve_vertical_scale(
            wb_g_s[:, 2], ray_g_s[:, 2], rel_z=rel_z_s, v_idx=v_idx_s, n_frames=len(t_v), s_fallback=1.60 * s_unit
        )
        down_m_s = (ray_g_s[:, 2] <= -0.75) & (rel_z_s <= -0.20 * s_z_s)
        z_fl_s = (
            float(np.percentile(wb_g_s[down_m_s, 2], 5.0))
            if np.any(down_m_s)
            else float(np.percentile(wb_g_s[:, 2], 2.0))
        )
        z_lvl_s = wb_g_s[:, 2] - z_fl_s
        s_xy_s = min(0.75 * float(s_z_s), 0.95 * float(s_unit))
        w_m_low_s: np.ndarray | None = None
        w_m_vert_s: np.ndarray | None = None
        xy_s0 = wb_g_s[:, :2] @ R_canon.T
        rxy_s0 = ray_g_s[:, :2] @ R_canon.T
        # When Step 4 abstained and pause-straddling packets were removed, re-initialize Pass 1 cleanly
        # on the pause-safe cloud so stationary-pause outliers cannot perturb subwindow 4-DoF priors.
        if (not step4_already_refined) and (len(f_safe) < len(f_indices)):
            w_m_low_s, w_m_vert_s = _compute_wall_masks(z_lvl_s, ray_g_s, pts_safe, ray_safe, s_z_in=s_z_s)
            if int(np.count_nonzero(w_m_vert_s)) >= 60:
                dxy_win_1, dpsi_win_1, frame_dxy_1, merged_1, solve_ms_1 = _solve_4dof_subwindow_pass(
                    pv_m,
                    xy_s0,
                    rxy_s0,
                    v_idx_cur=v_idx_s,
                    w_m_vert_cur=w_m_vert_s,
                    w_m_low_cur=w_m_low_s,
                    ray_g_cur=ray_g_s,
                    rel_z_cur=rel_z_s,
                    s_xy_cur=s_xy_s,
                )
                step4_already_refined = bool(
                    len(frame_dxy_1) > 0 and float(np.max(np.abs(frame_dxy_1))) > 1e-4 * s_xy_s
                )
        pv_1, xy_s1, rxy_s1 = _apply_canon_pass(
            pv_m, xy_s0, rxy_s0, dxy_win_1, dpsi_win_1, frame_dxy_1, v_idx_in=v_idx_s
        )

        # Step 5 Stage 1: Per-submap local-tangent upward-tilt plumb fallback (when Step 4 made zero adjustments)
        if not step4_already_refined:
            w_m_tilt_s = (z_lvl_s >= 0.14 * s_z_s) & (z_lvl_s <= 0.94 * s_z_s) & (np.abs(ray_g_s[:, 2]) <= 0.80)
            tilt_dxy_canon, n_tilt_frames = refine_submap_local_tangent_tilt_xy(
                t_v=t_v,
                v_idx=v_idx_s,
                xy_canon=xy_s1,
                rxy_canon=rxy_s1,
                ray_z=ray_g_s[:, 2],
                w_m_tilt=w_m_tilt_s,
                s_xy=s_xy_s,
                pause_thresh=pause_thresh,
            )
            if n_tilt_frames > 0:
                pv_1 = pv_1 + tilt_dxy_canon
                xy_s1 = xy_s1 + tilt_dxy_canon[v_idx_s]

        # Step 5 Stage 2: Significance-gated pause-delimited cross-submap coplanar PGO + single 4-DoF re-pass
        pause_dxy_canon, pause_diag = solve_pause_delimited_submap_coplanar_xy(
            submap_id=submap_id,
            v_idx=v_idx_s,
            xy_canon=xy_s1,
            rxy_canon=rxy_s1,
            ray_z=ray_g_s[:, 2],
            z_lvl=z_lvl_s,
            pv_canon=pv_1,
            s_xy=s_xy_s,
            s_z=s_z_s,
        )
    else:
        pause_dxy_canon = np.zeros((len(t_v), 2), dtype=np.float64)
        pause_diag = {
            "applied": False,
            "n_submaps": int(submap_id[-1]) + 1 if len(submap_id) else 0,
            "n_pairs": 0,
            "max_shift_m": 0.0,
        }

    if pause_diag.get("applied"):
        if w_m_low_s is None or w_m_vert_s is None:
            w_m_low_s, w_m_vert_s = _compute_wall_masks(z_lvl_s, ray_g_s, pts_safe, ray_safe, s_z_in=s_z_s)
        pv_2 = pv_1 + pause_dxy_canon
        xy_s2 = xy_s1 + pause_dxy_canon[v_idx_s]
        dxy_win_2, dpsi_win_2, frame_dxy_2, merged_2, solve_ms_2 = _solve_4dof_subwindow_pass(
            pv_2,
            xy_s2,
            rxy_s1,
            v_idx_cur=v_idx_s,
            w_m_vert_cur=w_m_vert_s,
            w_m_low_cur=w_m_low_s,
            ray_g_cur=ray_g_s,
            rel_z_cur=rel_z_s,
            s_xy_cur=s_xy_s,
        )
        dxy_win = dxy_win_1 + dxy_win_2
        dpsi_win = dpsi_win_1 + dpsi_win_2
        frame_dxy_canon = frame_dxy_1 + tilt_dxy_canon + pause_dxy_canon + frame_dxy_2
        merged_planes_total = merged_2
        solve_4dof_ms = solve_ms_1 + solve_ms_2
    else:
        dxy_win = dxy_win_1
        dpsi_win = dpsi_win_1
        frame_dxy_canon = frame_dxy_1 + tilt_dxy_canon
        merged_planes_total = merged_1
        solve_4dof_ms = solve_ms_1

    vio_df.attrs["_last_pgo_dpsi_win"] = dpsi_win
    vio_df.attrs["_last_pgo_win_dt"] = float(win_dt)
    vio_df.attrs["pgo_num_submaps"] = int(n_win)
    vio_df.attrs["pgo_4dof_solve_ms"] = float(solve_4dof_ms)
    vio_df.attrs["_last_pgo_merged_planes_count"] = int(merged_planes_total)
    vio_df.attrs["_last_pgo_step5_diag"] = {
        "step5_tilt_frames": int(n_tilt_frames),
        "step5_pause_applied": bool(pause_diag.get("applied", False)),
        "step5_pause_submaps": int(pause_diag.get("n_submaps", 0)),
        "step5_pause_pairs": int(pause_diag.get("n_pairs", 0)),
        "step5_pause_max_shift_mm": round(float(pause_diag.get("max_shift_m", 0.0)) * 1000.0, 3),
    }

    if cardinal_rot_k is not None:
        Q_canon_to_m = R_canon @ R_m.T
        dxy_win = dxy_win @ Q_canon_to_m
        frame_dxy_m = frame_dxy_canon @ Q_canon_to_m
    else:
        frame_dxy_m = frame_dxy_canon

    vio_df.attrs["_last_pgo_frame_dxy_m"] = frame_dxy_m
    return dxy_win, R_m


def compute_vertical_z_submap_alignment(
    vio_df,
    lidar_df,
    tof_pack: dict,
    grav: np.ndarray | list[float],
    session_dir: str | None = None,
    s_scale: float = 1.0,
) -> np.ndarray:
    """Computes per-frame vertical Z submap alignment (dz_pgo) from floor/ceiling dToF status=5 plateaus."""
    from scipy.spatial.transform import Rotation
    from app.services.calibration import (
        probe_session_image_size,
        remap_lidar_zones_to_camera_frame,
        resolve_sensor_to_vio_rotation,
    )
    from app.services.plane_segmentation import (
        _eval_continuous_kde_1d,
        _irls_huber_1d_lidar,
        align_rotation,
    )

    if "device_timestamp_ns" in vio_df.columns:
        t_v = vio_df["device_timestamp_ns"].to_numpy(dtype=np.float64) * 1e-9
    else:
        ts_raw = vio_df["timestamp"].to_numpy(dtype=np.float64)
        t_v = ts_raw * 1e-9 if (len(ts_raw) > 0 and float(np.max(np.abs(ts_raw))) > 1e6) else ts_raw
    n_frames = len(t_v)
    if (
        n_frames < 10
        or lidar_df is None
        or len(lidar_df) == 0
        or not (np.isfinite(t_v[0]) and np.isfinite(t_v[-1]))
    ):
        return np.zeros(n_frames, dtype=np.float64)
    v_fin = np.flatnonzero(np.isfinite(t_v))
    if len(v_fin) < 2:
        return np.zeros(n_frames, dtype=np.float64)
    t_v_fin = t_v[v_fin]

    p_v = vio_df[["x", "y", "z"]].to_numpy(dtype=np.float64) * s_scale
    q_v = vio_df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
    R_wc_all = Rotation.from_quat(q_v).as_matrix()

    g = np.asarray(grav, dtype=np.float64).reshape(3)
    r_align = align_rotation(g / max(np.linalg.norm(g), 1e-6))
    p_v_g = (r_align @ p_v.T).T

    T_lc = np.asarray(tof_pack["T_lidar_camera"], dtype=np.float64)
    R_cl, t_cl = T_lc[:3, :3], T_lc[:3, 3] * s_scale
    rays = np.asarray(tof_pack["rays"], dtype=np.float64)
    rot_deg = int(tof_pack.get("camera_sensor_to_display_rotation_deg", 90))
    flip_h, flip_v = bool(tof_pack.get("flip_h", False)), bool(tof_pack.get("flip_v", False))
    img_w, img_h = probe_session_image_size(session_dir=session_dir, default_size=(640, 480))
    session_R_dc = resolve_sensor_to_vio_rotation(rot_deg, img_w, img_h, R_wc_all, g, pose_source="server_vio")

    lidar_ts = (
        lidar_df["device_timestamp_ns"].to_numpy(dtype=np.float64) * 1e-9
        if "device_timestamp_ns" in lidar_df
        else lidar_df["mobile_receive_timestamp_nanos"].to_numpy(dtype=np.float64) * 1e-9
        if "mobile_receive_timestamp_nanos" in lidar_df
        else lidar_df["timestamp"].to_numpy(dtype=np.float64) * 1e-9
    )
    d_cols = [f"distance_{i}" for i in range(64)] if "distance_0" in lidar_df.columns else [f"d{i}" for i in range(64)]
    s_cols = [f"status_{i}" for i in range(64)] if "distance_0" in lidar_df.columns else [f"s{i}" for i in range(64)]
    scale_d = (1.0 if "distance_0" in lidar_df.columns else 0.001) * s_scale
    perm = remap_lidar_zones_to_camera_frame(np.arange(64), rot_deg=rot_deg, flip_h=flip_h, flip_v=flip_v)
    d_arr = lidar_df[d_cols].to_numpy(dtype=np.float64)[:, perm] * scale_d
    s_arr = lidar_df[s_cols].to_numpy(dtype=int)[:, perm]
    s_unit = _resolve_intrinsic_scale(p_v, d_arr, s_arr, s_scale)

    def _fit_z_cluster(vals: np.ndarray, scale_z: float) -> float:
        if len(vals) < 15:
            return float("nan")
        vmin, vmax = float(np.percentile(vals, 2.0)), float(np.percentile(vals, 98.0))
        if vmax - vmin <= 1e-4 * scale_z:
            return float(np.median(vals))
        g_z = np.linspace(vmin - 0.015 * scale_z, vmax + 0.015 * scale_z, 128)
        kde_z = _eval_continuous_kde_1d(vals, g_z, bandwidth=0.010 * scale_z, window_scale=0.025 * scale_z)
        z_init = float(g_z[int(np.argmax(kde_z))]) if len(kde_z) and np.max(kde_z) > 0 else float(np.median(vals))
        win = vals[np.abs(vals - z_init) <= 0.030 * scale_z]
        if len(win) < 10:
            win = vals
        return float(_irls_huber_1d_lidar(win, z_init, delta=0.012 * scale_z))

    rays_pinhole = rays / np.maximum(np.abs(rays[:, 2:3]), 1e-6)
    rays_unit = rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-6)
    rays_cam_p = (R_cl @ rays_pinhole.T).T
    rays_cam_u = (R_cl @ rays_unit.T).T

    in_time = np.isfinite(lidar_ts) & (lidar_ts >= t_v[0]) & (lidar_ts <= t_v[-1])
    f_indices = np.where(in_time)[0]
    if len(f_indices) == 0:
        return np.zeros(n_frames, dtype=np.float64)
    v_indices = v_fin[np.minimum(np.searchsorted(t_v_fin, lidar_ts[f_indices]), len(t_v_fin) - 1)]
    R_wc_eff = np.einsum("fij,jk->fik", R_wc_all, session_R_dc)
    R_grav_cam = np.einsum("ij,fjk->fik", r_align, R_wc_eff)

    pts_list, ray_list, vidx_list = [], [], []
    for fi, idx in zip(f_indices, v_indices):
        d = d_arr[fi]
        s = s_arr[fi]
        valid = (s == 5) & (d > 0.03 * s_unit) & (d < 6.0 * s_unit)
        nv = int(np.count_nonzero(valid))
        if nv == 0:
            continue
        R_gc = R_grav_cam[idx]
        pts_c = rays_cam_p[valid] * d[valid, None] + t_cl
        pts_grav = (R_gc @ pts_c.T).T + p_v_g[idx]
        ray_grav = (R_gc @ rays_cam_u[valid].T).T
        pts_list.append(pts_grav)
        ray_list.append(ray_grav)
        vidx_list.append(np.full(nv, idx, dtype=np.int32))

    if not pts_list:
        return np.zeros(n_frames, dtype=np.float64)

    wb_g = np.vstack(pts_list)
    ray_g = np.vstack(ray_list)
    v_idx = np.concatenate(vidx_list)
    rel_z = wb_g[:, 2] - p_v_g[v_idx, 2]
    s_z = _resolve_vertical_scale(wb_g[:, 2], ray_g[:, 2], rel_z=rel_z, v_idx=v_idx, n_frames=len(t_v), s_fallback=1.60 * s_unit)
    down_m = (ray_g[:, 2] <= -0.75) & (rel_z <= -0.20 * s_z)
    up_m = (ray_g[:, 2] >= 0.70) & (rel_z >= 0.20 * s_z)

    dt_v = np.diff(t_v, prepend=t_v[0])
    pause_idxs = list(np.where(np.isfinite(dt_v) & (dt_v > 0.30))[0])
    seg_bounds = [0] + pause_idxs + [n_frames]
    sub_segs = []
    for s_i in range(len(seg_bounds) - 1):
        i0, i1 = seg_bounds[s_i], seg_bounds[s_i + 1]
        dur = float(t_v[i1 - 1] - t_v[i0]) if i1 > i0 else 0.0
        if (s_i > 0 or not pause_idxs) and np.isfinite(dur) and dur > 20.0:
            n_sp = int(np.ceil(dur / 12.0))
            edges = np.linspace(i0, i1, n_sp + 1, dtype=int)
            for k_s in range(n_sp):
                sub_segs.append((int(edges[k_s]), int(edges[k_s + 1])))
        else:
            sub_segs.append((i0, i1))

    s_zf = np.array([_fit_z_cluster(wb_g[(v_idx >= i0) & (v_idx < i1) & down_m, 2], s_z) for i0, i1 in sub_segs])
    s_zc = np.array([_fit_z_cluster(wb_g[(v_idx >= i0) & (v_idx < i1) & up_m, 2], s_z) for i0, i1 in sub_segs])
    zf_ref = float(s_zf[0])
    zc_ref = float(s_zc[0])
    if not np.isfinite(zf_ref) and not np.isfinite(zc_ref):
        return np.zeros(n_frames, dtype=np.float64)

    raw_dz = np.zeros(len(sub_segs), dtype=np.float64)
    for k_s in range(len(sub_segs)):
        has_fl = np.isfinite(s_zf[k_s]) and np.isfinite(zf_ref) and (
            not np.isfinite(s_zc[k_s]) or (s_zc[k_s] - s_zf[k_s]) > 0.90 * s_z
        )
        if has_fl:
            raw_dz[k_s] = s_zf[k_s] - zf_ref
        elif np.isfinite(s_zc[k_s]) and np.isfinite(zc_ref):
            raw_dz[k_s] = s_zc[k_s] - zc_ref
        elif k_s > 0:
            raw_dz[k_s] = raw_dz[k_s - 1]

    plat_id = np.zeros(len(sub_segs), dtype=int)
    for k_s in range(1, len(sub_segs)):
        plat_id[k_s] = plat_id[k_s - 1] if abs(raw_dz[k_s] - raw_dz[k_s - 1]) <= 0.036 * s_z else plat_id[k_s - 1] + 1

    opt_z = np.einsum("ij,nj->ni", r_align, (R_wc_all @ session_R_dc)[:, :, 2])[:, 2]
    dz_base = np.zeros(n_frames, dtype=np.float64)
    dz_droop = np.zeros(n_frames, dtype=np.float64)
    for p_i in range(int(np.max(plat_id)) + 1):
        ks_p = np.where(plat_id == p_i)[0]
        fl_mask = np.isfinite(s_zf[ks_p]) & (~np.isfinite(s_zc[ks_p]) | ((s_zc[ks_p] - s_zf[ks_p]) > 0.90 * s_z))
        dz_p = 0.0 if p_i == 0 else float(np.median(raw_dz[ks_p]))
        zcs_p = s_zc[ks_p[fl_mask]] - dz_p if np.any(fl_mask) else s_zc[ks_p] - dz_p
        valid_zcs = zcs_p[np.isfinite(zcs_p)]
        zc_plat_hi = float(np.percentile(valid_zcs, 90.0)) if len(valid_zcs) else float("nan")
        for k_s in ks_p:
            i0, i1 = sub_segs[k_s]
            dz_base[i0:i1] = -dz_p
            if np.isfinite(s_zc[k_s]) and np.isfinite(zc_plat_hi):
                droop = max(0.0, zc_plat_hi - (s_zc[k_s] - dz_p))
                if droop > 0.0025 * s_z:
                    w_pitch = np.clip((opt_z[i0:i1] - 0.10) / 0.25, 0.0, 1.0)
                    dz_droop[i0:i1] += droop * w_pitch

    # Smooth baseline Z shift and pitch droop across continuous (non-pause) segment boundaries
    for s_i in range(len(seg_bounds) - 1):
        b0, b1 = seg_bounds[s_i], seg_bounds[s_i + 1]
        seg_len = b1 - b0
        if seg_len >= 7:
            k_win = min(9, max(3, (seg_len // 15) | 1))
            pad = k_win // 2
            padded = np.pad(dz_base[b0:b1], (pad, pad), mode="edge")
            kernel = np.ones(k_win, dtype=np.float64) / float(k_win)
            dz_base[b0:b1] = np.convolve(padded, kernel, mode="valid")
            pad_d = np.pad(dz_droop[b0:b1], (1, 1), mode="edge")
            dz_droop[b0:b1] = np.convolve(pad_d, np.array([0.25, 0.50, 0.25]), mode="valid")

    dz_frame = dz_base + dz_droop
    return dz_frame


def _atomic_write_csv_and_pgo_metadata(
    session_dir: str,
    vio_df,
    *,
    num_planes: int = 0,
    write_raw_backup: bool = False,
    step5_diag: dict[str, Any] | None = None,
) -> None:
    """Atomically writes processed_vio.csv and pgo_metadata.json before TSDF integration (R3-2)."""
    import json
    import os

    if not session_dir or vio_df is None:
        return
    os.makedirs(session_dir, exist_ok=True)
    if write_raw_backup:
        raw_path = os.path.join(session_dir, "processed_vio_raw.csv")
        if not os.path.isfile(raw_path):
            raw_tmp = raw_path + ".tmp"
            vio_df.to_csv(raw_tmp, index=False)
            os.replace(raw_tmp, raw_path)

    proc_path = os.path.join(session_dir, "processed_vio.csv")
    proc_tmp = proc_path + ".tmp"
    vio_df.to_csv(proc_tmp, index=False)
    os.replace(proc_tmp, proc_path)

    s5_raw = step5_diag if step5_diag is not None else getattr(vio_df, "attrs", {}).get("_last_pgo_step5_diag")
    s5 = s5_raw if isinstance(s5_raw, dict) else {}

    meta_path = os.path.join(session_dir, "pgo_metadata.json")
    meta_tmp = meta_path + ".tmp"
    payload = {
        "pgo_applied": True,
        "stage": "pre_tsdf_joint_4dof_pgo",
        "num_planes": int(num_planes),
        "step5_tilt_frames": int(s5.get("step5_tilt_frames", 0)),
        "step5_pause_applied": bool(s5.get("step5_pause_applied", False)),
        "step5_pause_submaps": int(s5.get("step5_pause_submaps", 0)),
        "step5_pause_pairs": int(s5.get("step5_pause_pairs", 0)),
        "step5_pause_max_shift_mm": float(s5.get("step5_pause_max_shift_mm", 0.0)),
    }
    with open(meta_tmp, "w", encoding="utf-8") as mf:
        json.dump(payload, mf)
    os.replace(meta_tmp, meta_path)


def optimize_vio_submap_coplanar_pgo(
    session_dir: str,
    vio_df=None,
):
    """Applies horizontal (XY), vertical (Z), and yaw (4-DoF) submap coplanar pose-graph optimization to VIO trajectory."""
    import json
    import os
    import pandas as pd
    from scipy.spatial.transform import Rotation
    from app.services.calibration import load_processed_lidar_for_tof
    from app.services.plane_segmentation import align_rotation

    raw_vio_path = os.path.join(session_dir, "processed_vio_raw.csv")
    proc_vio_path = os.path.join(session_dir, "processed_vio.csv")
    if os.path.isfile(raw_vio_path):
        try:
            raw_disk_df = pd.read_csv(raw_vio_path)
            if vio_df is None or len(raw_disk_df) == len(vio_df):
                saved_attrs = dict(getattr(vio_df, "attrs", {}) or {})
                vio_df = raw_disk_df
                vio_df.attrs.update(saved_attrs)
        except Exception:
            if vio_df is not None:
                vio_df = vio_df.copy()
    elif vio_df is None:
        if os.path.isfile(proc_vio_path):
            vio_df = pd.read_csv(proc_vio_path)
            raw_tmp = raw_vio_path + ".tmp"
            vio_df.to_csv(raw_tmp, index=False)
            os.replace(raw_tmp, raw_vio_path)
        else:
            return None
    else:
        vio_df = vio_df.copy()
        try:
            os.makedirs(session_dir, exist_ok=True)
            raw_tmp = raw_vio_path + ".tmp"
            vio_df.to_csv(raw_tmp, index=False)
            os.replace(raw_tmp, raw_vio_path)
        except Exception:
            pass

    if vio_df is not None and hasattr(vio_df, "attrs"):
        vio_df.attrs.pop("_last_pgo_frame_dxy_m", None)
        vio_df.attrs.pop("_last_pgo_step5_diag", None)

    if vio_df is None or len(vio_df) < 30:
        return vio_df

    lidar_path = os.path.join(session_dir, "processed_lidar.csv")
    if not os.path.isfile(lidar_path):
        lidar_path = os.path.join(session_dir, "lidar.csv")
    if not os.path.isfile(lidar_path):
        return vio_df

    odo_path = os.path.join(session_dir, "odometry.csv")
    if not os.path.isfile(odo_path):
        odo_path = os.path.join(session_dir, "processed_odometry.csv")
    odo_df = pd.read_csv(odo_path) if os.path.isfile(odo_path) else None

    try:
        lidar_df = pd.read_csv(lidar_path)
        tof_pack = load_processed_lidar_for_tof(session_dir)
        if not tof_pack or tof_pack.get("T_lidar_camera") is None or tof_pack.get("rays") is None:
            return vio_df
        if {"grav_x", "grav_y", "grav_z"}.issubset(vio_df.columns):
            grav = np.array(
                [
                    float(vio_df["grav_x"].iloc[0]),
                    float(vio_df["grav_y"].iloc[0]),
                    float(vio_df["grav_z"].iloc[0]),
                ],
                dtype=np.float64,
            )
        else:
            grav = np.array([0.0, 0.0, -9.81], dtype=np.float64)
            for g_file, g_key in (("manifest.json", "gravity"), ("calibration.json", "gravity_vector")):
                g_path = os.path.join(session_dir, g_file)
                if os.path.isfile(g_path):
                    try:
                        with open(g_path, "r", encoding="utf-8") as gf:
                            g_data = json.load(gf)
                        if g_key in g_data and len(g_data[g_key]) == 3:
                            grav = np.asarray(g_data[g_key], dtype=np.float64).reshape(3)
                            break
                    except Exception:
                        pass

        vio_df.attrs.pop("_last_pgo_frame_dxy_m", None)
        vio_df.attrs.pop("_last_pgo_step5_diag", None)
        dxy_win, R_m = compute_subwindow_dxy_from_raw(
            vio_df, lidar_df, odo_df, tof_pack, grav, session_dir=session_dir, s_scale=1.0
        )
        dz_frame = compute_vertical_z_submap_alignment(
            vio_df, lidar_df, tof_pack, grav, session_dir=session_dir, s_scale=1.0
        )
        if "device_timestamp_ns" in vio_df.columns:
            t_v = vio_df["device_timestamp_ns"].to_numpy(dtype=np.float64) * 1e-9
        else:
            ts_raw = vio_df["timestamp"].to_numpy(dtype=np.float64)
            t_v = ts_raw * 1e-9 if (len(ts_raw) > 0 and float(np.max(np.abs(ts_raw))) > 1e6) else ts_raw
        t_rel = (
            t_v - t_v[0]
            if (len(t_v) > 0 and np.isfinite(t_v[0]))
            else np.full(len(t_v), np.nan, dtype=np.float64)
        )
        win_dt = float(vio_df.attrs.get("_last_pgo_win_dt", 6.0))
        dpsi_win = np.asarray(
            vio_df.attrs.get("_last_pgo_dpsi_win", np.zeros(len(dxy_win), dtype=np.float64)),
            dtype=np.float64,
        )
        dxy_interp, dpsi_interp = _interp_window_xy_yaw(
            t_rel, len(dxy_win), dxy_win, dpsi_win, win_dt=win_dt
        )
        dxy_grav = dxy_interp @ R_m
        frame_dxy_m = vio_df.attrs.get("_last_pgo_frame_dxy_m", None)
        if frame_dxy_m is not None:
            frame_dxy_arr = np.asarray(frame_dxy_m, dtype=np.float64)
            if frame_dxy_arr.shape == (len(t_rel), 2) and np.all(np.isfinite(frame_dxy_arr)):
                dxy_grav = dxy_grav + (frame_dxy_arr @ R_m)

        r_align = align_rotation(grav / max(np.linalg.norm(grav), 1e-6))
        p_v = vio_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
        p_v_g = (r_align @ p_v.T).T
        p_v_g[:, :2] += dxy_grav
        p_v_g[:, 2] += dz_frame
        p_v_opt = (r_align.T @ p_v_g.T).T

        vio_out = vio_df.copy()
        vio_out.attrs.pop("_last_pgo_frame_dxy_m", None)
        vio_out["x"] = p_v_opt[:, 0]
        vio_out["y"] = p_v_opt[:, 1]
        vio_out["z"] = p_v_opt[:, 2]
        vio_out["dz_pgo"] = dz_frame
        vio_out["dpsi_pgo"] = dpsi_interp

        if {"qx", "qy", "qz", "qw"}.issubset(vio_df.columns) and float(np.max(np.abs(dpsi_interp))) > 1e-9:
            q_raw = vio_df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
            R_wc_raw = Rotation.from_quat(q_raw).as_matrix()
            c_psi = np.cos(dpsi_interp)
            s_psi = np.sin(dpsi_interp)
            R_z_all = np.zeros((len(t_rel), 3, 3), dtype=np.float64)
            R_z_all[:, 0, 0] = c_psi
            R_z_all[:, 0, 1] = -s_psi
            R_z_all[:, 1, 0] = s_psi
            R_z_all[:, 1, 1] = c_psi
            R_z_all[:, 2, 2] = 1.0
            # R_wc_opt(t) = (r_align^T @ R_z(Delta_psi(t)) @ r_align) @ R_wc_raw(t)
            R_yaw_world = np.einsum("ij,njk,kl->nil", r_align.T, R_z_all, r_align)
            R_wc_opt = np.einsum("nij,njk->nik", R_yaw_world, R_wc_raw)
            q_opt = Rotation.from_matrix(R_wc_opt).as_quat()
            vio_out["qx"] = q_opt[:, 0]
            vio_out["qy"] = q_opt[:, 1]
            vio_out["qz"] = q_opt[:, 2]
            vio_out["qw"] = q_opt[:, 3]

        vio_out.attrs["pgo_num_planes"] = int(vio_df.attrs.get("_last_pgo_merged_planes_count", 4))
        vio_out.attrs["pgo_num_submaps"] = int(vio_df.attrs.get("pgo_num_submaps", len(dxy_win)))
        vio_out.attrs["pgo_4dof_solve_ms"] = float(vio_df.attrs.get("pgo_4dof_solve_ms", 0.0))
        step5_diag = dict(vio_df.attrs.get("_last_pgo_step5_diag") or {})
        vio_out.attrs["_last_pgo_step5_diag"] = step5_diag
        _atomic_write_csv_and_pgo_metadata(
            session_dir,
            vio_out,
            num_planes=vio_out.attrs["pgo_num_planes"],
            write_raw_backup=False,
            step5_diag=step5_diag,
        )
        return vio_out
    except Exception as exc:
        logger.warning("optimize_vio_submap_coplanar_pgo failed: %s", exc)
        if vio_df is not None and hasattr(vio_df, "attrs"):
            vio_df.attrs.pop("_last_pgo_frame_dxy_m", None)
            vio_df.attrs.pop("_last_pgo_step5_diag", None)
        return vio_df


def _fit_similarity_transform(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fits similarity transform (s, R, t) such that dst ~= s * (src @ R.T) + t."""
    d = src.shape[1]
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    cs = src - mu_s
    cd = dst - mu_d
    var_s = float(np.sum(cs ** 2))
    if var_s <= 1e-12:
        return 1.0, np.eye(d, dtype=np.float64), mu_d - mu_s
    u, s_val, vt = np.linalg.svd(cs.T @ cd, full_matrices=False)
    sign_d = np.ones(d, dtype=np.float64)
    if np.linalg.det(vt.T @ u.T) < 0:
        sign_d[-1] = -1.0
    R = vt.T @ np.diag(sign_d) @ u.T
    scale = float(np.sum(s_val * sign_d) / var_s)
    if abs(scale - 1.0) <= 0.05:
        scale = 1.0
    if np.linalg.norm(R - np.eye(d)) <= 1e-2:
        R = np.eye(d, dtype=np.float64)
    t = mu_d - scale * (mu_s @ R.T)
    if np.linalg.norm(t) <= 1e-3 * max(scale, 1.0):
        t = np.zeros(d, dtype=np.float64)
    return scale, R, t


def is_cloud_already_post_pgo(session_dir: str | None) -> bool:
    """Returns True when reconstructed.ply in session_dir was fused after PGO (via pgo_applied metadata or mtime)."""
    import json
    import os

    if not session_dir:
        return False
    for meta_name in ("pgo_metadata.json", "session_metadata.json"):
        meta_p = os.path.join(session_dir, meta_name)
        if os.path.isfile(meta_p):
            try:
                with open(meta_p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if isinstance(meta, dict) and "pgo_applied" in meta:
                    return bool(meta["pgo_applied"])
            except Exception:
                pass
    raw_vio_p = os.path.join(session_dir, "processed_vio_raw.csv")
    opt_vio_p = os.path.join(session_dir, "processed_vio.csv")
    recon_ply_p = os.path.join(session_dir, "reconstructed.ply")
    if not (os.path.isfile(raw_vio_p) and os.path.isfile(opt_vio_p) and os.path.isfile(recon_ply_p)):
        return False
    try:
        return os.path.getmtime(recon_ply_p) >= os.path.getmtime(raw_vio_p)
    except OSError:
        return False


def resolve_pre_pgo_trajectory_for_choke(traj_arr: np.ndarray, session_dir: str) -> np.ndarray:
    """Returns pre-PGO trajectory aligned and scaled to match traj_arr so doorway choke runs on consistent raw poses."""
    import os
    import pandas as pd

    if is_cloud_already_post_pgo(session_dir):
        return traj_arr
    raw_vio_p = os.path.join(session_dir, "processed_vio_raw.csv")
    opt_vio_p = os.path.join(session_dir, "processed_vio.csv")
    if not os.path.isfile(raw_vio_p):
        return traj_arr
    try:
        raw_v_df = pd.read_csv(raw_vio_p)
        if len(raw_v_df) >= 10 and {"x", "y", "z"}.issubset(raw_v_df.columns):
            raw_xyz = raw_v_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
            if len(traj_arr) == len(raw_xyz):
                ref_xyz = raw_xyz
                if os.path.isfile(opt_vio_p):
                    opt_v_df = pd.read_csv(opt_vio_p)
                    if len(opt_v_df) == len(raw_v_df) and {"x", "y", "z"}.issubset(opt_v_df.columns):
                        opt_xyz = opt_v_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
                        s_r, R_r, t_r = _fit_similarity_transform(raw_xyz, traj_arr[:, :3])
                        s_o, R_o, t_o = _fit_similarity_transform(opt_xyz, traj_arr[:, :3])
                        err_r = float(np.mean(np.sum((s_r * (raw_xyz @ R_r.T) + t_r - traj_arr[:, :3]) ** 2, axis=1)))
                        err_o = float(np.mean(np.sum((s_o * (opt_xyz @ R_o.T) + t_o - traj_arr[:, :3]) ** 2, axis=1)))
                        if err_o <= err_r:
                            ref_xyz = opt_xyz
                s_tr, R_tr, t_tr = _fit_similarity_transform(ref_xyz, traj_arr[:, :3])
                return s_tr * (raw_xyz @ R_tr.T) + t_tr
            sp_in = float(np.max(np.ptp(traj_arr[:, :3], axis=0)))
            sp_rw = float(np.max(np.ptp(raw_xyz, axis=0)))
            sp_ref = sp_rw
            if os.path.isfile(opt_vio_p):
                opt_v_df = pd.read_csv(opt_vio_p)
                if len(opt_v_df) == len(raw_v_df) and {"x", "y", "z"}.issubset(opt_v_df.columns):
                    sp_opt = float(np.max(np.ptp(opt_v_df[["x", "y", "z"]].to_numpy(dtype=np.float64), axis=0)))
                    if abs(sp_in - sp_opt) < abs(sp_in - sp_rw):
                        sp_ref = sp_opt
            s_tr = (sp_in / sp_ref) if (sp_ref > 0.1 and abs(sp_in / sp_ref - 1.0) > 0.25) else 1.0
            return raw_xyz * s_tr
    except Exception:
        pass
    return traj_arr


def apply_submap_pgo_to_leveled_cloud(
    session_dir: str,
    gravity: np.ndarray | list[float],
    level_frame: dict,
    pts: np.ndarray,
    kept: np.ndarray,
    kept_before_choke: np.ndarray,
    pts_structural: np.ndarray,
    foreground_fixture_pts: np.ndarray,
    traj_leveled_for_choke: np.ndarray | None,
    dtof_s5_pts: np.ndarray | None = None,
):
    """Deforms pre-fused TSDF leveled point cloud and trajectory by the submap PGO trajectory shift."""
    import os
    import pandas as pd
    from scipy.spatial.transform import Rotation
    from app.services.calibration import (
        load_processed_lidar_for_tof,
        probe_session_image_size,
        resolve_sensor_to_vio_rotation,
    )
    from app.services.plane_segmentation import align_rotation

    def _ret(p, k, kbc, ps, fg, tr, s5):
        if dtof_s5_pts is not None:
            return p, k, kbc, ps, fg, tr, s5
        return p, k, kbc, ps, fg, tr

    raw_vio_path = os.path.join(session_dir, "processed_vio_raw.csv")
    opt_vio_path = os.path.join(session_dir, "processed_vio.csv")
    if is_cloud_already_post_pgo(session_dir) or not (os.path.isfile(raw_vio_path) and os.path.isfile(opt_vio_path)):
        return _ret(pts, kept, kept_before_choke, pts_structural, foreground_fixture_pts, traj_leveled_for_choke, dtof_s5_pts)

    try:
        vio_raw = pd.read_csv(raw_vio_path)
        vio_opt = pd.read_csv(opt_vio_path)
        if len(vio_raw) < 10 or len(vio_opt) != len(vio_raw):
            return _ret(pts, kept, kept_before_choke, pts_structural, foreground_fixture_pts, traj_leveled_for_choke, dtof_s5_pts)

        g = np.asarray(gravity, dtype=np.float64).reshape(3)
        r_align = align_rotation(g / max(np.linalg.norm(g), 1e-6))
        R_comb = np.asarray(level_frame.get("rotation_3x3", np.eye(3)), dtype=np.float64)
        t_comb = np.asarray(level_frame.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)

        p_raw = vio_raw[["x", "y", "z"]].to_numpy(dtype=np.float64)
        p_opt = vio_opt[["x", "y", "z"]].to_numpy(dtype=np.float64)
        p_raw_rot = (r_align @ p_raw.T).T @ R_comb.T
        p_opt_rot = (r_align @ p_opt.T).T @ R_comb.T
        dxy_base = (p_opt_rot - p_raw_rot)[:, :2]
        if float(np.max(np.abs(dxy_base))) < 1e-4:
            return _ret(pts, kept, kept_before_choke, pts_structural, foreground_fixture_pts, traj_leveled_for_choke, dtof_s5_pts)

        s_scale = 1.0
        R_2d = np.eye(2, dtype=np.float64)
        t_2d = t_comb[:2].copy()
        if traj_leveled_for_choke is not None and len(traj_leveled_for_choke) >= 10:
            if len(traj_leveled_for_choke) == len(p_raw_rot):
                s_scale, R_2d, t_2d = _fit_similarity_transform(
                    p_raw_rot[:, :2], np.asarray(traj_leveled_for_choke[:, :2], dtype=np.float64)
                )
            else:
                sp_in = float(np.max(np.ptp(traj_leveled_for_choke[:, :2], axis=0)))
                sp_raw = float(np.max(np.ptp(p_raw_rot[:, :2], axis=0)))
                if sp_raw > 0.1 and sp_in > 0.01:
                    ratio = sp_in / sp_raw
                    if abs(ratio - 1.0) > 0.25:
                        s_scale = ratio

        p_raw_lvl = np.empty_like(p_raw_rot)
        p_opt_lvl = np.empty_like(p_opt_rot)
        p_raw_lvl[:, :2] = s_scale * (p_raw_rot[:, :2] @ R_2d.T) + t_2d
        p_opt_lvl[:, :2] = s_scale * (p_opt_rot[:, :2] @ R_2d.T) + t_2d
        p_raw_lvl[:, 2] = s_scale * p_raw_rot[:, 2] + t_comb[2]
        p_opt_lvl[:, 2] = s_scale * p_opt_rot[:, 2] + t_comb[2]
        dxyz = p_opt_lvl - p_raw_lvl

        q_raw = vio_raw[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
        R_wc_all = Rotation.from_quat(q_raw).as_matrix()
        tof_pack = load_processed_lidar_for_tof(session_dir)
        rot_deg = int(tof_pack.get("camera_sensor_to_display_rotation_deg", 90)) if tof_pack else 90
        img_w, img_h = probe_session_image_size(session_dir=session_dir, default_size=(640, 480))
        session_R_dc = resolve_sensor_to_vio_rotation(rot_deg, img_w, img_h, R_wc_all, g, pose_source="server_vio")
        opt_m = np.einsum("ij,nj->ni", R_comb @ r_align, (R_wc_all @ session_R_dc)[:, :, 2])
        opt_m[:, :2] = opt_m[:, :2] @ R_2d.T

        kf_idx = np.arange(0, len(p_raw_lvl), 10)
        kf_p = p_raw_lvl[kf_idx]
        kf_opt = opt_m[kf_idx]
        kf_dxyz = dxyz[kf_idx]

        def _deform_cloud(cloud: np.ndarray) -> np.ndarray:
            if cloud is None or len(cloud) == 0:
                return cloud
            c3 = cloud[:, :3]
            max_cone_dist = max(3.5 * s_scale, 1.25 * float(np.max(np.ptp(c3, axis=0))))
            best_score = np.full(len(cloud), -1e9, dtype=np.float64)
            best_k = np.full(len(cloud), -1, dtype=np.int32)
            for k in range(len(kf_idx)):
                diff = c3 - kf_p[k]
                dist = np.linalg.norm(diff, axis=1)
                cos_a = (diff @ kf_opt[k]) / np.maximum(dist, 1e-4 * s_scale)
                score = cos_a - (0.08 / s_scale) * np.abs(dist - 1.2 * s_scale)
                mask = (cos_a > 0.72) & (dist > 0.2 * s_scale) & (dist < max_cone_dist) & (score > best_score)
                best_score[mask] = score[mask]
                best_k[mask] = kf_idx[k]
            out = cloud.copy()
            valid_m = best_k >= 0
            if np.any(valid_m):
                if out.shape[1] >= 3:
                    out[valid_m, :3] += dxyz[best_k[valid_m]]
                else:
                    out[valid_m, :2] += dxyz[best_k[valid_m], :2]
            return out

        pts_out = _deform_cloud(pts)
        kept_out = _deform_cloud(kept)
        kept_bc_out = _deform_cloud(kept_before_choke)
        pts_struct_out = _deform_cloud(pts_structural)
        fg_out = _deform_cloud(foreground_fixture_pts)
        s5_out = _deform_cloud(dtof_s5_pts) if dtof_s5_pts is not None else None
        traj_out = p_opt_lvl[:, :2] if traj_leveled_for_choke is not None else None
        return _ret(pts_out, kept_out, kept_bc_out, pts_struct_out, fg_out, traj_out, s5_out)
    except Exception as exc:
        logger.warning("apply_submap_pgo_to_leveled_cloud failed: %s", exc)
        return _ret(pts, kept, kept_before_choke, pts_structural, foreground_fixture_pts, traj_leveled_for_choke, dtof_s5_pts)

