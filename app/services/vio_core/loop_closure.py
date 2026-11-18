"""BoW & PnP RANSAC Loop Detection Module (Task 10A)."""

import math

import numpy as np
import cv2


def _lsh_words_uint8(descriptors: np.ndarray) -> np.ndarray:
    """Vectorized 4-band 12-bit LSH word IDs for uint8 descriptors of shape (N, >=26)."""
    d = descriptors.astype(np.int64, copy=False)
    w = np.empty((len(d), 4), dtype=np.int64)
    w[:, 0] = d[:, 0] | ((d[:, 1] & 0x0F) << 8)
    w[:, 1] = (d[:, 8] | ((d[:, 9] & 0x0F) << 8)) | (1 << 12)
    w[:, 2] = (d[:, 16] | ((d[:, 17] & 0x0F) << 8)) | (2 << 12)
    w[:, 3] = (d[:, 24] | ((d[:, 25] & 0x0F) << 8)) | (3 << 12)
    return w


class LoopDetector:
    """Loop Closure Detector using Bag of Words / Inverted Index & PnP RANSAC geometric verification."""

    def __init__(
        self,
        min_inliers: int = 12,
        min_kf_diff: int = 10,
        max_hamming_dist: int = 64,
        ratio_thresh: float = 0.8,
        *,
        max_spatial_dist_m: float = 1.5,
        max_angle_diff_deg: float = 45.0,
    ) -> None:
        """Initializes the Loop Detector.

        Args:
            min_inliers: Minimum number of PnP RANSAC inliers to confirm a loop closure.
            min_kf_diff: Minimum keyframe ID difference to consider candidate loops.
            max_hamming_dist: Maximum Hamming distance for descriptor matching.
            ratio_thresh: Lowe's ratio test threshold.
            max_spatial_dist_m: Maximum 3D spatial distance (m) between loop candidates.
            max_angle_diff_deg: Maximum viewing direction angle difference (degrees) between loop candidates.
        """
        self.min_inliers = min_inliers
        self.min_kf_diff = min_kf_diff
        self.max_hamming_dist = max_hamming_dist
        self.ratio_thresh = ratio_thresh
        self.max_spatial_dist_m = float(max_spatial_dist_m)
        self.max_angle_diff_deg = float(max_angle_diff_deg)

        # Keyframe database: kf_id -> dict with 'descriptors', 'kps_3d', 'K', 'kps_2d', 'position_w', 'view_dir_w'
        self.db: dict[int, dict] = {}
        self.keyframes: dict[int, dict] = self.db
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        # Inverted index for feature retrieval: word_id -> list of (kf_id, feature_idx)
        self.inverted_index: dict[int, list[tuple[int, int]]] = {}
        # Fast lookup set mapping word_id -> set of kf_ids containing that word
        self._word_to_kfs: dict[int, set[int]] = {}
        self.last_match_info: dict = {}
        self._cum_path_m: float = 0.0
        self._last_pos_w: np.ndarray | None = None

    def _hash_descriptor(self, desc: np.ndarray) -> int:
        """Simple visual word hash from top 16 bits of descriptor for inverted index lookup."""
        if desc.dtype == np.uint8:
            return int(desc[0]) | (int(desc[1]) << 8)
        else:
            return int(hash(desc.tobytes()) & 0xFFFF)

    def _lsh_hashes(self, desc: np.ndarray) -> tuple[int, ...]:
        """Multi-band 12-bit LSH hashes across descriptor bytes for robust cross-pass retrieval."""
        if desc.dtype == np.uint8 and len(desc) >= 26:
            h0 = (int(desc[0]) | ((int(desc[1]) & 0x0F) << 8))
            h1 = (int(desc[8]) | ((int(desc[9]) & 0x0F) << 8)) | (1 << 12)
            h2 = (int(desc[16]) | ((int(desc[17]) & 0x0F) << 8)) | (2 << 12)
            h3 = (int(desc[24]) | ((int(desc[25]) & 0x0F) << 8)) | (3 << 12)
            return (h0, h1, h2, h3)
        return (self._hash_descriptor(desc),)

    def add_keyframe(
        self,
        kf_id: int,
        descriptors: np.ndarray,
        kps_3d: np.ndarray,
        K: np.ndarray,
        kps_2d: np.ndarray | None = None,
        *,
        position_w: np.ndarray | None = None,
        view_dir_w: np.ndarray | None = None,
    ) -> None:
        """Adds a keyframe to the descriptor database and inverted index.

        Args:
            kf_id: Keyframe ID.
            descriptors: (N, D) array of feature descriptors.
            kps_3d: (N, 3) 3D landmark positions in keyframe camera frame.
            K: 3x3 camera intrinsic matrix.
            kps_2d: Optional (N, 2) keypoint image coordinates.
            position_w: Optional (3,) camera position in world coordinates.
            view_dir_w: Optional (3,) camera viewing direction in world coordinates.
        """
        if descriptors is None or len(descriptors) == 0:
            return

        pos_arr = (
            np.asarray(position_w, dtype=np.float64).reshape(3).copy()
            if position_w is not None
            else None
        )
        if pos_arr is not None:
            if self._last_pos_w is not None:
                self._cum_path_m += float(np.linalg.norm(pos_arr - self._last_pos_w))
            self._last_pos_w = pos_arr.copy()
        vdir_arr = None
        if view_dir_w is not None:
            vdir_raw = np.asarray(view_dir_w, dtype=np.float64).reshape(3)
            vnorm = float(np.linalg.norm(vdir_raw))
            if vnorm > 1e-9:
                vdir_arr = (vdir_raw / vnorm).copy()

        self.db[kf_id] = {
            "descriptors": descriptors.copy(),
            "kps_3d": kps_3d.copy() if kps_3d is not None and len(kps_3d) > 0 else np.empty((0, 3), dtype=np.float64),
            "K": K.copy(),
            "kps_2d": kps_2d.copy() if kps_2d is not None else None,
            "position_w": pos_arr,
            "view_dir_w": vdir_arr,
            "cum_path_m": float(self._cum_path_m),
        }

        # Index descriptors into multi-band LSH inverted index
        inv = self.inverted_index
        w2k = self._word_to_kfs
        if descriptors.dtype == np.uint8 and descriptors.ndim == 2 and descriptors.shape[1] >= 26:
            words_arr = _lsh_words_uint8(descriptors)
            for idx, row in enumerate(words_arr.tolist()):
                for word_id in row:
                    bucket = inv.get(word_id)
                    if bucket is None:
                        inv[word_id] = [(kf_id, idx)]
                    else:
                        bucket.append((kf_id, idx))
            for word_id in np.unique(words_arr).tolist():
                kf_set = w2k.get(word_id)
                if kf_set is None:
                    w2k[word_id] = {kf_id}
                else:
                    kf_set.add(kf_id)
        else:
            for idx, desc in enumerate(descriptors):
                for word_id in self._lsh_hashes(desc):
                    bucket = inv.get(word_id)
                    if bucket is None:
                        inv[word_id] = [(kf_id, idx)]
                    else:
                        bucket.append((kf_id, idx))
                    kf_set = w2k.get(word_id)
                    if kf_set is None:
                        w2k[word_id] = {kf_id}
                    else:
                        kf_set.add(kf_id)

    def get_cached_features(self, kf_id: int) -> dict | None:
        """Return cached keyframe feature record if present."""
        return self.keyframes.get(kf_id)

    def detect_loop(
        self,
        query_kf_id: int,
        query_descriptors: np.ndarray,
        query_kps_2d: np.ndarray,
        K: np.ndarray,
        min_kf_diff: int | None = None,
        *,
        query_position_w: np.ndarray | None = None,
        query_view_dir_w: np.ndarray | None = None,
    ) -> tuple[int, int, np.ndarray, np.ndarray, int] | None:
        """Detects loop closure candidates and performs PnP RANSAC geometric verification.

        Args:
            query_kf_id: Query keyframe ID.
            query_descriptors: (M, D) array of query feature descriptors.
            query_kps_2d: (M, 2) query 2D keypoint projections.
            K: 3x3 camera intrinsic matrix.
            min_kf_diff: Optional override for min keyframe ID difference.
            query_position_w: Optional (3,) query camera position in world coordinates.
            query_view_dir_w: Optional (3,) query camera viewing direction in world coordinates.

        Returns:
            tuple (keyframe_i, keyframe_j, R_ij, t_ij, inlier_count) if a loop is detected,
            or None if no candidate satisfies geometric verification.
        """
        self.last_match_info = {}
        diff_threshold = min_kf_diff if min_kf_diff is not None else self.min_kf_diff

        if query_descriptors is None or len(query_descriptors) == 0:
            return None

        q_pos = (
            np.asarray(query_position_w, dtype=np.float64).reshape(3)
            if query_position_w is not None
            else None
        )
        q_dir = None
        if query_view_dir_w is not None:
            q_dir_raw = np.asarray(query_view_dir_w, dtype=np.float64).reshape(3)
            q_dir_norm = float(np.linalg.norm(q_dir_raw))
            if q_dir_norm > 1e-9:
                q_dir = q_dir_raw / q_dir_norm

        eligible_kf_ids: set[int] = set()
        q_px, q_py, q_pz = (
            (float(q_pos[0]), float(q_pos[1]), float(q_pos[2]))
            if q_pos is not None
            else (0.0, 0.0, 0.0)
        )
        q_dx, q_dy, q_dz = (
            (float(q_dir[0]), float(q_dir[1]), float(q_dir[2]))
            if q_dir is not None
            else (0.0, 0.0, 0.0)
        )
        max_dist = self.max_spatial_dist_m
        max_ang = self.max_angle_diff_deg
        min_cos_ang = math.cos(math.radians(max_ang)) if 0.0 <= max_ang <= 180.0 else (-2.0 if max_ang > 180.0 else 2.0)
        query_cum_path = self._cum_path_m + (
            float(np.linalg.norm(q_pos - self._last_pos_w))
            if (q_pos is not None and self._last_pos_w is not None)
            else 0.0
        )
        for past_kf_id, past_kf in self.db.items():
            if abs(query_kf_id - past_kf_id) < diff_threshold:
                continue
            if q_pos is not None:
                p_w = past_kf.get("position_w")
                if p_w is not None and max_dist >= 0.0:
                    dx_w = q_px - float(p_w[0])
                    dy_w = q_py - float(p_w[1])
                    dz_w = q_pz - float(p_w[2])
                    path_since = max(0.0, query_cum_path - float(past_kf.get("cum_path_m", query_cum_path)))
                    eff_dist = max_dist + max(0.0, 0.04 * (path_since - 30.0))
                    if (dx_w * dx_w + dy_w * dy_w + dz_w * dz_w) > (eff_dist * eff_dist):
                        continue
            if q_dir is not None:
                v_w = past_kf.get("view_dir_w")
                if v_w is not None:
                    cos_ang = max(-1.0, min(1.0, q_dx * float(v_w[0]) + q_dy * float(v_w[1]) + q_dz * float(v_w[2])))
                    if cos_ang < min_cos_ang:
                        continue
            eligible_kf_ids.add(past_kf_id)

        if not eligible_kf_ids:
            return None

        # Query inverted index for candidate past keyframes sharing visual words
        word_votes: dict[int, int] = {}
        w2k = self._word_to_kfs
        if query_descriptors.dtype == np.uint8 and query_descriptors.ndim == 2 and query_descriptors.shape[1] >= 26:
            for w0, w1, w2, w3 in _lsh_words_uint8(query_descriptors).tolist():
                s: set[int] = set()
                ks = w2k.get(w0)
                if ks is not None:
                    s |= ks
                ks = w2k.get(w1)
                if ks is not None:
                    s |= ks
                ks = w2k.get(w2)
                if ks is not None:
                    s |= ks
                ks = w2k.get(w3)
                if ks is not None:
                    s |= ks
                if s:
                    for past_kf_id in s & eligible_kf_ids:
                        word_votes[past_kf_id] = word_votes.get(past_kf_id, 0) + 1
        else:
            for desc in query_descriptors:
                s_fb: set[int] = set()
                for word_id in self._lsh_hashes(desc):
                    ks = w2k.get(word_id)
                    if ks is not None:
                        s_fb |= ks
                if s_fb:
                    for past_kf_id in s_fb & eligible_kf_ids:
                        word_votes[past_kf_id] = word_votes.get(past_kf_id, 0) + 1

        min_votes = max(8, int(self.min_inliers * 0.6))
        sorted_votes = [
            (kf_id, votes)
            for kf_id, votes in sorted(word_votes.items(), key=lambda item: item[1], reverse=True)
            if votes >= min_votes
        ]
        short_candidates = [kf_id for kf_id, _ in sorted_votes[:5]]
        long_diff = max(80, diff_threshold * 2)
        long_candidates = [
            kf_id for kf_id, _ in sorted_votes
            if abs(query_kf_id - kf_id) >= long_diff and kf_id not in short_candidates
        ][:6]
        # Prioritize long-range cross-pass loop closures first so multi-pass drift is anchored globally
        candidate_ids = long_candidates + short_candidates

        if not candidate_ids:
            return None

        is_binary = query_descriptors.dtype == np.uint8
        matcher = self.bf if is_binary else cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        best_result = None
        max_inliers = 0

        for past_kf_id in candidate_ids:
            past_kf = self.db[past_kf_id]
            past_desc = past_kf["descriptors"]
            past_3d = past_kf["kps_3d"]
            past_2d = past_kf.get("kps_2d")

            if len(past_desc) < self.min_inliers:
                continue

            # Match features between past keyframe descriptors and query descriptors
            try:
                knn_matches = matcher.knnMatch(past_desc, query_descriptors, k=2)
            except cv2.error:
                continue

            good_matches = []
            for match_pair in knn_matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < self.ratio_thresh * n.distance:
                        if not is_binary or m.distance <= self.max_hamming_dist:
                            good_matches.append(m)
                elif len(match_pair) == 1:
                    m = match_pair[0]
                    if not is_binary or m.distance <= self.max_hamming_dist:
                        good_matches.append(m)

            if len(good_matches) >= self.min_inliers:
                by_train: dict[int, cv2.DMatch] = {}
                for m in good_matches:
                    if m.trainIdx not in by_train or m.distance < by_train[m.trainIdx].distance:
                        by_train[m.trainIdx] = m
                if len(by_train) >= self.min_inliers or len(query_descriptors) >= 40:
                    good_matches = list(by_train.values())

            if len(good_matches) < self.min_inliers:
                continue

            used_pnp = False
            # 1. 3D-2D PnP RANSAC geometric verification when 3D landmarks are available
            if len(past_3d) >= self.min_inliers:
                valid_3d = [
                    m for m in good_matches
                    if m.queryIdx < len(past_3d) and past_3d[m.queryIdx, 2] > 0.05 and m.trainIdx < len(query_kps_2d)
                ]
                if len(valid_3d) >= self.min_inliers:
                    obj_pts = np.array([past_3d[m.queryIdx] for m in valid_3d], dtype=np.float64)
                    img_pts = np.array([query_kps_2d[m.trainIdx] for m in valid_3d], dtype=np.float64)

                    success, rvec, tvec, inliers = cv2.solvePnPRansac(
                        objectPoints=obj_pts,
                        imagePoints=img_pts,
                        cameraMatrix=K.astype(np.float64),
                        distCoeffs=None,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                        reprojectionError=4.0,
                        confidence=0.99,
                        iterationsCount=50,
                    )

                    if success and inliers is not None and len(inliers) >= self.min_inliers:
                        num_inliers = len(inliers)
                        if np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec)):
                            inlier_ratio = float(num_inliers / max(len(valid_3d), 1))
                            if inlier_ratio >= 0.25:
                                R_ji, _ = cv2.Rodrigues(rvec)
                                t_ji = tvec.reshape(3, 1)
                                R_ij = R_ji.T
                                t_ij = (-R_ji.T @ t_ji).reshape(3)

                                inlier_idx = inliers.ravel()
                                z_med_pnp = float(np.median(obj_pts[inlier_idx, 2]))
                                tan_half_fov = float(
                                    max(
                                        K[0, 2] / max(K[0, 0], 1e-6),
                                        K[1, 2] / max(K[1, 1], 1e-6),
                                        0.45,
                                    )
                                )
                                frustum_baseline_max = float(
                                    max(0.50, 2.0 * z_med_pnp * tan_half_fov * (2.0 / 3.0))
                                )
                                inlier_pts_2d = img_pts[inlier_idx]
                                W_img = max(2.0 * float(K[0, 2]), 1.0)
                                H_img = max(2.0 * float(K[1, 2]), 1.0)
                                spread_ok = bool(
                                    max(
                                        np.std(inlier_pts_2d[:, 0]) / W_img,
                                        np.std(inlier_pts_2d[:, 1]) / H_img,
                                    )
                                    >= 0.08
                                    or (
                                        (np.ptp(inlier_pts_2d[:, 0]) * np.ptp(inlier_pts_2d[:, 1]))
                                        / (W_img * H_img)
                                    )
                                    >= 0.04
                                )

                                t_norm = float(np.linalg.norm(t_ij))
                                rot_norm = float(np.linalg.norm(rvec))
                                if (
                                    np.isfinite(t_norm)
                                    and t_norm <= frustum_baseline_max
                                    and np.isfinite(rot_norm)
                                    and rot_norm <= np.pi + 0.1
                                ):
                                    used_pnp = True
                                    if num_inliers > max_inliers:
                                        max_inliers = num_inliers
                                        best_result = (past_kf_id, query_kf_id, R_ij, t_ij, num_inliers)
                                        self.last_match_info = {
                                            "used_pnp": True,
                                            "z_med_pnp": z_med_pnp,
                                            "inlier_ratio": inlier_ratio,
                                            "spread_ok": spread_ok,
                                            "frustum_baseline_max": frustum_baseline_max,
                                        }
                                        if num_inliers >= 35:
                                            break

            # 2. 2D-2D Essential Matrix verification when 3D points are lacking (zero parallax at start/end)
            has_sufficient_3d = (
                past_3d is not None
                and len(past_3d) >= self.min_inliers
                and int(np.count_nonzero(past_3d[:, 2] > 0.05)) >= self.min_inliers
            )
            if (
                not used_pnp
                and not has_sufficient_3d
                and past_2d is not None
                and len(past_2d) >= max(8, self.min_inliers)
                and query_kps_2d is not None
                and len(query_kps_2d) >= self.min_inliers
            ):
                valid_2d = [m for m in good_matches if m.queryIdx < len(past_2d) and m.trainIdx < len(query_kps_2d)]
                if len(valid_2d) >= self.min_inliers:
                    pts1 = np.array([past_2d[m.queryIdx] for m in valid_2d], dtype=np.float64)
                    pts2 = np.array([query_kps_2d[m.trainIdx] for m in valid_2d], dtype=np.float64)
                    E, mask = cv2.findEssentialMat(
                        pts1, pts2, K.astype(np.float64), method=cv2.RANSAC, prob=0.999, threshold=2.0
                    )
                    if mask is not None and np.sum(mask) >= self.min_inliers:
                        retval, R_loop_rel, t_loop_rel, pose_mask = cv2.recoverPose(
                            E, pts1, pts2, K.astype(np.float64), mask=mask
                        )
                        num_inliers = int(np.sum(pose_mask > 0)) if pose_mask is not None else int(np.sum(mask))
                        inlier_ratio_2d = float(num_inliers / max(len(valid_2d), 1))
                        if num_inliers >= self.min_inliers and inlier_ratio_2d >= 0.25:
                            R_ij = R_loop_rel.T
                            t_unit = (-R_loop_rel.T @ t_loop_rel).reshape(3)
                            t_unit_norm = float(np.linalg.norm(t_unit))
                            if t_unit_norm > 1e-6:
                                t_unit = t_unit / t_unit_norm
                            if num_inliers > max_inliers:
                                max_inliers = num_inliers
                                best_result = (past_kf_id, query_kf_id, R_ij, t_unit, num_inliers)
                                self.last_match_info = {
                                    "used_pnp": False,
                                    "z_med_pnp": 1.0,
                                    "inlier_ratio": inlier_ratio_2d,
                                    "spread_ok": True,
                                    "frustum_baseline_max": 0.50,
                                }
                                if num_inliers >= 20:
                                    break

        return best_result


# Alias for backward compatibility / specification naming
LoopClosure = LoopDetector
LoopClosureDetector = LoopDetector

