"""Visual measurement update for SR-ESKF with Huber weighting and Chi-square gating."""

from dataclasses import dataclass, field
import numpy as np
from scipy.linalg import block_diag

from app.services.vio_core import numba_accelerated as _nba
from app.services.vio_core.math_utils import skew_symmetric
from app.services.vio_core.state import NominalState, StateIndex as I
from app.services.vio_core.triangulation import triangulate_dlt_batch

_COLS_SPAD = np.array([0, 1, 2, 6, 7, 8, 21, 22], dtype=np.int64)
_COLS_DLT = np.array([0, 1, 2, 6, 7, 8, 21], dtype=np.int64)
_IX_SPAD = np.ix_(_COLS_SPAD, _COLS_SPAD)
_IX_DLT = np.ix_(_COLS_DLT, _COLS_DLT)
_ZERO3 = np.zeros(3, dtype=np.float64)
_ZERO3.setflags(write=False)

CHI2_VIS_2 = 5.99
HUBER_DELTA_PX = 2.0
SIGMA_PIX = 1.0
N_MAX_TRACKS = 60
MIN_PARALLAX_DEG = 1.5
MISS_RETIRE = 3

ORIGIN_SPAD = "spad"
ORIGIN_DLT = "dlt"

STATUS_CANDIDATE = "CANDIDATE"
STATUS_ACTIVE = "ACTIVE"
STATUS_RETIRED = "RETIRED"


@dataclass(slots=True)
class LandmarkTrack:
    track_id: int
    status: str
    origin: str
    uv: np.ndarray
    u_cam: np.ndarray | None = None
    Z_spad: float | None = None
    R_host: np.ndarray | None = None
    p_host: np.ndarray | None = None
    p_w: np.ndarray | None = None
    Sigma_pf: np.ndarray | None = None
    misses: int = 0
    uv_host: np.ndarray | None = None
    _u_host_w: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _u_host_w_R: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _u_host_w_u: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)


def camera_pose_from_body(state: NominalState, T_bc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute camera pose in world frame from IMU body state and T_bc extrinsics.

    Args:
        state: Nominal state containing body position p, velocity v, orientation R, time offset td.
        T_bc: 4x4 rigid transformation mapping camera frame to IMU body frame.

    Returns:
        (R_wc, p_wc): Camera orientation matrix (3x3) and camera position vector (3,).
    """
    R_bc = T_bc[:3, :3]
    t_bc = T_bc[:3, 3]
    R_wc = state.R @ R_bc
    p_wc = state.p + state.v * state.td + state.R @ t_bc
    return R_wc, p_wc


def relative_camera_rotation(R_prev: np.ndarray, R_now: np.ndarray) -> np.ndarray:
    """Compute relative camera rotation R_prev_curr = R_now.T @ R_prev.

    Transforms vectors from previous camera frame to current camera frame: v_curr = R_prev_curr @ v_prev.

    Args:
        R_prev: 3x3 orientation matrix of previous camera frame in world frame.
        R_now: 3x3 orientation matrix of current camera frame in world frame.

    Returns:
        3x3 relative rotation matrix R_prev_curr = R_now.T @ R_prev.
    """
    return R_now.T @ R_prev


def spad_world_point(track: LandmarkTrack, s_L: float) -> np.ndarray:
    """Compute 3D landmark position in world frame from SPAD ray+depth anchor.

    p_w(s_L) = p_host + R_host @ (s_L * Z_spad * u_cam)

    Args:
        track: SPAD LandmarkTrack with host pose and camera ray.
        s_L: LiDAR scale factor from nominal state.

    Returns:
        3D world coordinate array of shape (3,).
    """
    return track.p_host + track.R_host @ (s_L * track.Z_spad * track.u_cam)


def build_visual_measurement(
    state: NominalState,
    tracks: list[LandmarkTrack],
    K: np.ndarray,
    T_bc: np.ndarray,
    P: np.ndarray,
    image_size: tuple[int, int] | None = None,
    max_depth: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build stacked visual measurement residual, Jacobian, and effective covariance.

    Applies Huber robust weighting and per-track chi-square (2 DOF) pre-gating.
    Limits measurement to at most N_MAX_TRACKS, prioritizing SPAD-anchored tracks.

    Args:
        state: Current nominal state.
        tracks: List of landmark tracks to evaluate.
        K: 3x3 camera intrinsic matrix.
        T_bc: 4x4 camera-to-body extrinsics.
        P: 23x23 error-state covariance matrix.
        image_size: Optional (width, height) of camera image.

    Returns:
        tuple (y, H, R_cov) or None if no tracks pass pre-gating:
            y: Stacked residual vector of shape (2N,).
            H: Stacked measurement Jacobian of shape (2N, 23).
            R_cov: Block-diagonal effective measurement covariance of shape (2N, 2N).
    """
    R_bc = T_bc[:3, :3]
    t_bc = T_bc[:3, 3]
    R_wc, p_wc = camera_pose_from_body(state, T_bc)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    if image_size is not None:
        img_w, img_h = float(image_size[0]), float(image_size[1])
    else:
        img_w, img_h = float(2.0 * cx), float(2.0 * cy)

    # Prioritize SPAD tracks, then DLT, capped at N_MAX_TRACKS (stable order matching sorted key)
    spad_tracks: list[LandmarkTrack] = []
    other_tracks: list[LandmarkTrack] = []
    for tr_cand in tracks:
        if tr_cand.origin == ORIGIN_SPAD:
            spad_tracks.append(tr_cand)
            if len(spad_tracks) >= N_MAX_TRACKS:
                break
        else:
            other_tracks.append(tr_cand)
    if len(spad_tracks) >= N_MAX_TRACKS:
        tracks_to_process = spad_tracks
    else:
        tracks_to_process = spad_tracks + other_tracks[: N_MAX_TRACKS - len(spad_tracks)]

    valid_tracks: list[LandmarkTrack] = []
    p_w_list: list[np.ndarray] = []
    is_spad_list: list[bool] = []
    u_host_w_list: list[np.ndarray] = []
    z_spad_list: list[float] = []
    sigma_pf_list: list[np.ndarray | None] = []
    has_any_sigma_pf = False

    for tr in tracks_to_process:
        if tr.status != STATUS_ACTIVE:
            continue
        if tr.origin == ORIGIN_SPAD:
            if tr.Z_spad is None or tr.u_cam is None or tr.p_host is None or tr.R_host is None:
                continue
            u_hw = getattr(tr, "_u_host_w", None)
            if (
                u_hw is None
                or getattr(tr, "_u_host_w_R", None) is not tr.R_host
                or getattr(tr, "_u_host_w_u", None) is not tr.u_cam
            ):
                u_hw = tr.R_host @ tr.u_cam
                tr._u_host_w = u_hw
                tr._u_host_w_R = tr.R_host
                tr._u_host_w_u = tr.u_cam
            p_w = tr.p_host + (state.sl * float(tr.Z_spad)) * u_hw
            valid_tracks.append(tr)
            p_w_list.append(p_w)
            is_spad_list.append(True)
            u_host_w_list.append(u_hw)
            z_spad_list.append(float(tr.Z_spad))
            sigma_pf_list.append(tr.Sigma_pf)
            if tr.Sigma_pf is not None:
                has_any_sigma_pf = True
        elif tr.origin == ORIGIN_DLT:
            if tr.p_w is None:
                continue
            valid_tracks.append(tr)
            p_w_list.append(tr.p_w)
            is_spad_list.append(False)
            u_host_w_list.append(_ZERO3)
            z_spad_list.append(0.0)
            sigma_pf_list.append(tr.Sigma_pf)
            if tr.Sigma_pf is not None:
                has_any_sigma_pf = True

    if not valid_tracks:
        return None

    p_w_arr = np.asarray(p_w_list, dtype=np.float64)
    uv_arr = np.array([tr.uv for tr in valid_tracks], dtype=np.float64)
    is_spad_arr = np.asarray(is_spad_list, dtype=bool)
    u_host_w_arr = np.asarray(u_host_w_list, dtype=np.float64)
    z_spad_arr = np.asarray(z_spad_list, dtype=np.float64)

    p_c_arr = (p_w_arr - p_wc) @ R_wc
    X = p_c_arr[:, 0]
    Y = p_c_arr[:, 1]
    Z = p_c_arr[:, 2]

    margin = 20.0
    in_bounds = Z > 0.2
    if max_depth is not None and max_depth > 0:
        in_bounds &= Z <= max_depth
    Z_safe = np.where(in_bounds, Z, 1.0)
    u_proj = fx * (X / Z_safe) + cx
    v_proj = fy * (Y / Z_safe) + cy
    in_bounds &= (
        (u_proj >= -margin)
        & (u_proj <= img_w + margin)
        & (v_proj >= -margin)
        & (v_proj <= img_h + margin)
        & (uv_arr[:, 0] >= -margin)
        & (uv_arr[:, 0] <= img_w + margin)
        & (uv_arr[:, 1] >= -margin)
        & (uv_arr[:, 1] <= img_h + margin)
    )
    if not np.any(in_bounds):
        return None

    p_c_arr = p_c_arr[in_bounds]
    X = X[in_bounds]
    Y = Y[in_bounds]
    Z = Z[in_bounds]
    u_proj = u_proj[in_bounds]
    v_proj = v_proj[in_bounds]
    uv_arr = uv_arr[in_bounds]
    is_spad_arr = is_spad_arr[in_bounds]
    u_host_w_arr = u_host_w_arr[in_bounds]
    z_spad_arr = z_spad_arr[in_bounds]
    if has_any_sigma_pf:
        kept_sigmas = [s for s, k in zip(sigma_pf_list, in_bounds) if k]

    m_cand = len(X)
    y_all = uv_arr - np.column_stack([u_proj, v_proj])
    r_norm = np.linalg.norm(y_all, axis=1)

    inv_Z = 1.0 / Z
    inv_Z2 = inv_Z * inv_Z
    J_pi = np.zeros((m_cand, 2, 3), dtype=np.float64)
    J_pi[:, 0, 0] = fx * inv_Z
    J_pi[:, 0, 2] = -fx * X * inv_Z2
    J_pi[:, 1, 1] = fy * inv_Z
    J_pi[:, 1, 2] = -fy * Y * inv_Z2

    J_b = J_pi @ R_bc.T
    R_state_T = state.R.T
    J_R = J_b @ R_state_T

    p_b = p_c_arr @ R_bc.T + t_bc
    skew_pb = np.zeros((m_cand, 3, 3), dtype=np.float64)
    skew_pb[:, 0, 1] = -p_b[:, 2]
    skew_pb[:, 0, 2] = p_b[:, 1]
    skew_pb[:, 1, 0] = p_b[:, 2]
    skew_pb[:, 1, 2] = -p_b[:, 0]
    skew_pb[:, 2, 0] = -p_b[:, 1]
    skew_pb[:, 2, 1] = p_b[:, 0]

    H_all = np.zeros((m_cand, 2, 23), dtype=np.float64)
    H_all[:, :, I.POS] = -J_R
    H_all[:, :, I.ORI] = J_b @ skew_pb
    H_all[:, :, I.TD] = -(J_R @ state.v)[..., None]
    if np.any(is_spad_arr):
        sl_term = np.sum(J_R[is_spad_arr] * u_host_w_arr[is_spad_arr][:, None, :], axis=2) * z_spad_arr[is_spad_arr, None]
        H_all[is_spad_arr, :, I.SL] = sl_term[..., None]

    R_geom = np.zeros((m_cand, 2, 2), dtype=np.float64)
    R_geom[:, 0, 0] = SIGMA_PIX ** 2
    R_geom[:, 1, 1] = SIGMA_PIX ** 2
    if has_any_sigma_pf:
        sp_idx = [k for k, spf in enumerate(kept_sigmas) if spf is not None]
        if sp_idx:
            spf_arr = np.asarray([kept_sigmas[k] for k in sp_idx], dtype=np.float64)
            JR_sub = J_R[sp_idx]
            R_geom[sp_idx] += (JR_sub @ spf_arr) @ JR_sub.transpose(0, 2, 1)

    w = np.minimum(1.0, HUBER_DELTA_PX / np.maximum(r_norm, 1e-9))
    R_eff = (1.0 / w)[:, None, None] * R_geom

    P_spad = P[_IX_SPAD]
    P_dlt = P[_IX_DLT]

    S_all = R_eff.copy()
    if np.any(is_spad_arr):
        H_sub_s = H_all[is_spad_arr][:, :, _COLS_SPAD]
        S_all[is_spad_arr] += (H_sub_s @ P_spad) @ H_sub_s.transpose(0, 2, 1)
    dlt_arr = ~is_spad_arr
    if np.any(dlt_arr):
        H_sub_d = H_all[dlt_arr][:, :, _COLS_DLT]
        S_all[dlt_arr] += (H_sub_d @ P_dlt) @ H_sub_d.transpose(0, 2, 1)

    det_S = S_all[:, 0, 0] * S_all[:, 1, 1] - S_all[:, 0, 1] * S_all[:, 1, 0]
    valid_det = det_S > 1e-12
    inv_det = np.where(valid_det, 1.0 / np.where(valid_det, det_S, 1.0), 0.0)
    y0 = y_all[:, 0]
    y1 = y_all[:, 1]
    d2 = (
        y0 * (S_all[:, 1, 1] * y0 - S_all[:, 0, 1] * y1)
        + y1 * (-S_all[:, 1, 0] * y0 + S_all[:, 0, 0] * y1)
    ) * inv_det
    keep = valid_det & (d2 < CHI2_VIS_2)
    if not np.any(keep):
        return None

    y_kept = y_all[keep]
    H_kept = H_all[keep]
    R_kept = R_eff[keep]
    n_meas = len(y_kept)
    y_stacked = y_kept.reshape(-1)
    H_stacked = H_kept.reshape(2 * n_meas, 23)
    R_stacked = np.zeros((2 * n_meas, 2 * n_meas), dtype=np.float64)
    bi = np.arange(n_meas)
    R_stacked[2 * bi, 2 * bi] = R_kept[:, 0, 0]
    R_stacked[2 * bi, 2 * bi + 1] = R_kept[:, 0, 1]
    R_stacked[2 * bi + 1, 2 * bi] = R_kept[:, 1, 0]
    R_stacked[2 * bi + 1, 2 * bi + 1] = R_kept[:, 1, 1]
    return y_stacked, H_stacked, R_stacked


class LandmarkTrackMap:
    """Manages visual landmark feature tracks across camera frames with SPAD-first DLT lifecycle."""

    def __init__(self, K: np.ndarray | None = None) -> None:
        self.tracks_by_id: dict[int, LandmarkTrack] = {}
        self._next_id: int = 1
        self.K: np.ndarray | None = K

    def sync_klt(
        self,
        matched_pts_prev: np.ndarray,
        matched_pts_curr: np.ndarray,
        new_uv: np.ndarray,
        image_size: tuple[int, int] | None = None,
    ) -> None:
        """Synchronize tracks with visual frontend KLT tracking output.

        Matches matched_pts_prev to stored uv (nearest, <= 1 px), updates uv for survivors,
        increments misses for unobserved alive tracks (retiring at MISS_RETIRE), and
        registers new_uv with monotonic track IDs as CANDIDATE.
        """
        pts_prev = np.asarray(matched_pts_prev, dtype=float).reshape(-1, 2)
        pts_curr = np.asarray(matched_pts_curr, dtype=float).reshape(-1, 2)
        new_pts = np.asarray(new_uv, dtype=float).reshape(-1, 2)

        w_bound = None
        h_bound = None
        if image_size is not None:
            w_bound, h_bound = float(image_size[0]), float(image_size[1])
        elif self.K is not None:
            w_bound, h_bound = float(2.0 * self.K[0, 2]), float(2.0 * self.K[1, 2])

        alive_tracks = [t for t in self.tracks_by_id.values() if t.status != STATUS_RETIRED]
        matched_track_ids: set[int] = set()

        if len(pts_prev) > 0 and len(alive_tracks) > 0:
            track_uvs = np.array([t.uv for t in alive_tracks], dtype=np.float64)
            thresh_sq = (1.0 + 1e-4) ** 2
            if _nba.JIT_ENABLED:
                m_idx, t_idx = _nba.nb_klt_greedy_match(
                    np.ascontiguousarray(pts_prev, dtype=np.float64),
                    track_uvs,
                    thresh_sq,
                )
                for i, j in zip(m_idx.tolist(), t_idx.tolist()):
                    t = alive_tracks[j]
                    t.uv = pts_curr[i].copy()
                    t.misses = 0
                    if w_bound is not None and h_bound is not None:
                        if t.uv[0] < 0.0 or t.uv[0] >= w_bound or t.uv[1] < 0.0 or t.uv[1] >= h_bound:
                            t.status = STATUS_RETIRED
                    matched_track_ids.add(t.track_id)
            else:
                diff = pts_prev[:, None, :] - track_uvs[None, :, :]
                dists_sq = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2

                i_indices, j_indices = np.where(dists_sq <= thresh_sq)
                if len(i_indices) > 0:
                    dist_vals = dists_sq[i_indices, j_indices]
                    order = np.argsort(dist_vals)
                    used_prev = set()
                    used_tracks = set()
                    for idx in order:
                        i = int(i_indices[idx])
                        j = int(j_indices[idx])
                        if i not in used_prev and j not in used_tracks:
                            used_prev.add(i)
                            used_tracks.add(j)
                            t = alive_tracks[j]
                            t.uv = pts_curr[i].copy()
                            t.misses = 0
                            if w_bound is not None and h_bound is not None:
                                if t.uv[0] < 0.0 or t.uv[0] >= w_bound or t.uv[1] < 0.0 or t.uv[1] >= h_bound:
                                    t.status = STATUS_RETIRED
                            matched_track_ids.add(t.track_id)

        # Increment misses for unobserved alive tracks and retire if misses >= MISS_RETIRE
        for t in alive_tracks:
            if t.track_id not in matched_track_ids:
                t.misses += 1
                if t.misses >= MISS_RETIRE:
                    t.status = STATUS_RETIRED

        # Prune retired tracks when track map grows to prevent memory and triangulation slowdown
        if len(self.tracks_by_id) > 200:
            self.tracks_by_id = {
                tid: tr for tid, tr in self.tracks_by_id.items()
                if tr.status != STATUS_RETIRED
            }

        # Register new UV points
        for pt in new_pts:
            if w_bound is not None and h_bound is not None:
                if pt[0] < 0.0 or pt[0] >= w_bound or pt[1] < 0.0 or pt[1] >= h_bound:
                    continue
            tid = self._next_id
            self._next_id += 1
            t = LandmarkTrack(
                track_id=tid,
                status=STATUS_CANDIDATE,
                origin=ORIGIN_DLT,
                uv=pt.copy(),
                uv_host=pt.copy(),
                misses=0,
            )
            self.tracks_by_id[tid] = t

    def ingest_spad(
        self,
        depths: np.ndarray,
        validity: np.ndarray,
        variances: np.ndarray,
        R_wc: np.ndarray,
        p_wc: np.ndarray,
        s_L: float,
        K: np.ndarray | None = None,
    ) -> None:
        """Promote candidate tracks with valid SPAD associations to ACTIVE SPAD tracks."""
        if K is not None:
            self.K = K

        depths_arr = np.asarray(depths, dtype=float)
        valid_arr = np.asarray(validity, dtype=bool)
        var_arr = np.asarray(variances, dtype=float)

        candidates = [t for t in self.tracks_by_id.values() if t.status == STATUS_CANDIDATE]
        alive = [t for t in self.tracks_by_id.values() if t.status != STATUS_RETIRED]

        if len(depths_arr) == len(candidates):
            target_tracks = candidates
        elif len(depths_arr) == len(alive):
            target_tracks = alive
        elif len(depths_arr) == len(self.tracks_by_id):
            target_tracks = list(self.tracks_by_id.values())
        else:
            target_tracks = candidates[: len(depths_arr)]

        K_use = self.K
        fx, fy, cx, cy = (K_use[0, 0], K_use[1, 1], K_use[0, 2], K_use[1, 2]) if K_use is not None else (None, None, None, None)
        tan_sigma_sq = float(np.tan(np.deg2rad(1.0)) ** 2)

        for i, t in enumerate(target_tracks):
            if i >= len(depths_arr):
                break
            if t.status != STATUS_CANDIDATE:
                continue
            if not valid_arr[i] or depths_arr[i] <= 0:
                continue

            t.status = STATUS_ACTIVE
            t.origin = ORIGIN_SPAD
            t.Z_spad = float(depths_arr[i])
            t.R_host = R_wc.copy()
            t.p_host = p_wc.copy()

            if fx is not None:
                u, v = t.uv[0], t.uv[1]
                t.u_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=float)
            elif t.u_cam is None:
                t.u_cam = np.array([0.0, 0.0, 1.0], dtype=float)

            var_val = float(var_arr[i]) if (i < len(var_arr) and np.isfinite(var_arr[i])) else 0.01
            u_norm_sq = float(t.u_cam[0] ** 2 + t.u_cam[1] ** 2 + t.u_cam[2] ** 2)
            if u_norm_sq > 1e-12:
                u_dir = t.u_cam / np.sqrt(u_norm_sq)
            else:
                u_dir = np.array([0.0, 0.0, 1.0])
            var_ang = (t.Z_spad ** 2) * tan_sigma_sq
            u_world = t.R_host @ u_dir
            t.Sigma_pf = var_ang * np.eye(3) + (var_val - var_ang) * np.outer(u_world, u_world)

    def try_promote_dlt(
        self,
        R_wc: np.ndarray,
        p_wc: np.ndarray,
        K: np.ndarray,
        max_depth: float | None = None,
    ) -> None:
        """Triangulate candidate tracks against host pose and promote if parallax >= 1.5 deg.

        Tracks without a host pose get the current pose as host. All remaining candidates are
        triangulated in one stacked DLT call (numerically identical to the per-track version).
        """
        self.K = K

        batch_tracks: list[LandmarkTrack] = []
        for t in list(self.tracks_by_id.values()):
            if t.status != STATUS_CANDIDATE:
                continue
            if t.R_host is None or t.p_host is None:
                t.R_host = R_wc.copy()
                t.p_host = p_wc.copy()
                t.uv_host = t.uv.copy()
                continue
            batch_tracks.append(t)

        if not batch_tracks:
            return

        uv1 = np.array([t.uv_host if t.uv_host is not None else t.uv for t in batch_tracks], dtype=np.float64).reshape(-1, 2)
        uv2 = np.array([t.uv for t in batch_tracks], dtype=np.float64).reshape(-1, 2)
        R1 = np.stack([t.R_host for t in batch_tracks]).astype(np.float64)
        t1 = np.stack([t.p_host for t in batch_tracks]).astype(np.float64)

        res = triangulate_dlt_batch(uv1, uv2, R1, t1, R_wc, p_wc, K, min_parallax_deg=MIN_PARALLAX_DEG, max_depth=max_depth)

        for i in np.flatnonzero(res.valid):
            t = batch_tracks[int(i)]
            t.status = STATUS_ACTIVE
            t.origin = ORIGIN_DLT
            t.p_w = res.point_3d[i].copy()
            sin_px = np.sin(np.radians(max(float(res.parallax_deg[i]), 0.1)))
            var_dlt = float(np.clip((0.05 / sin_px) ** 2, 1e-4, 1.0))
            t.Sigma_pf = np.eye(3) * var_dlt

    def select_for_update(self, image_size: tuple[int, int]) -> list[LandmarkTrack]:
        """Select up to N_MAX_TRACKS active tracks, prioritizing SPAD with 8x6 grid distribution."""
        active = [t for t in self.tracks_by_id.values() if t.status == STATUS_ACTIVE]
        spad_tracks = [t for t in active if t.origin == ORIGIN_SPAD]
        dlt_tracks = [t for t in active if t.origin == ORIGIN_DLT]

        if len(spad_tracks) >= N_MAX_TRACKS:
            return spad_tracks[:N_MAX_TRACKS]

        chosen: list[LandmarkTrack] = list(spad_tracks)
        remaining_slots = N_MAX_TRACKS - len(chosen)

        if remaining_slots > 0 and dlt_tracks:
            w, h = image_size
            w_cell = max(w / 8.0, 1e-6)
            h_cell = max(h / 6.0, 1e-6)

            cell_counts: dict[tuple[int, int], int] = {}
            remaining_dlt: list[LandmarkTrack] = []

            for t in dlt_tracks:
                c = int(np.clip(t.uv[0] // w_cell, 0, 7))
                r = int(np.clip(t.uv[1] // h_cell, 0, 5))
                cell = (c, r)
                if cell_counts.get(cell, 0) < 1:
                    chosen.append(t)
                    cell_counts[cell] = cell_counts.get(cell, 0) + 1
                    if len(chosen) == N_MAX_TRACKS:
                        return chosen
                else:
                    remaining_dlt.append(t)

            for t in remaining_dlt:
                if len(chosen) >= N_MAX_TRACKS:
                    break
                chosen.append(t)

        return chosen

    def camera_points_for_loop(
        self,
        R_wc: np.ndarray,
        p_wc: np.ndarray,
        s_L: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return 3D landmark points in current camera frame p_c and their uv coordinates."""
        p_c_list: list[np.ndarray] = []
        uv_list: list[np.ndarray] = []

        for t in self.tracks_by_id.values():
            if t.status != STATUS_ACTIVE:
                continue

            if t.origin == ORIGIN_SPAD:
                if t.p_host is None or t.R_host is None or t.Z_spad is None or t.u_cam is None:
                    continue
                p_w = spad_world_point(t, s_L)
            elif t.origin == ORIGIN_DLT:
                if t.p_w is None:
                    continue
                p_w = t.p_w
            else:
                continue

            p_c = R_wc.T @ (p_w - p_wc)
            if p_c[2] > 0.1 and p_c[2] <= 3.0:
                p_c_list.append(p_c)
                uv_list.append(t.uv)

        if not p_c_list:
            return np.empty((0, 3), dtype=float), np.empty((0, 2), dtype=float)

        return np.array(p_c_list, dtype=float), np.array(uv_list, dtype=float)

