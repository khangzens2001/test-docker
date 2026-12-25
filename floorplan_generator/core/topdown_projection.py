import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _dominant_wall_angle_deg(p2d_mm: np.ndarray) -> float:
    """
    Finds the dominant Manhattan orientation (in [-45, 45) deg) of 2D points
    using a fast histogram of local edge/PCA tangents or minimum-spread projection.
    """
    if len(p2d_mm) < 30:
        return 0.0

    pts = p2d_mm
    if len(pts) > 60_000:
        rng = np.random.default_rng(7)
        pts = pts[rng.choice(len(pts), 60_000, replace=False)]

    center = pts.mean(axis=0)
    centered = pts - center

    # Score candidate angles in [-45, 45) by sharpness of 1D X & Y density histograms
    # (Manhattan walls produce sharp peaks when projected onto X and Y axes).
    best_angle = 0.0
    best_score = -1.0
    for angle in np.linspace(-45.0, 44.5, 180):
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        rx = centered[:, 0] * c - centered[:, 1] * s
        ry = centered[:, 0] * s + centered[:, 1] * c
        hx, _ = np.histogram(rx, bins=80)
        hy, _ = np.histogram(ry, bins=80)
        # L2 energy of histogram peaks rewards crisp axis-aligned walls
        score = float(np.sum(hx.astype(np.float64) ** 2) + np.sum(hy.astype(np.float64) ** 2))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    # Fine refinement pass (0.05 deg resolution) around coarse best_angle
    fine_best = best_angle
    fine_score = -1.0
    for angle in np.linspace(best_angle - 1.5, best_angle + 1.5, 61):
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        rx = centered[:, 0] * c - centered[:, 1] * s
        ry = centered[:, 0] * s + centered[:, 1] * c
        hx, _ = np.histogram(rx, bins=120)
        hy, _ = np.histogram(ry, bins=120)
        score = float(np.sum(hx.astype(np.float64) ** 2) + np.sum(hy.astype(np.float64) ** 2))
        if score > fine_score:
            fine_score = score
            fine_best = float(angle)

    return fine_best


def _rotate_points_2d(pts: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-6:
        return pts
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return pts @ rot.T


def _snap_and_simplify_polygon(
    pts_mm: np.ndarray,
    ortho_tol_deg: float = 28.0,
    min_edge_mm: float = 90.0,
) -> Tuple[List[List[float]], np.ndarray]:
    """
    Converts a 2D contour into a strictly rectilinear (90-degree Manhattan)
    polygon by classifying edges as H or V, merging consecutive same-axis
    edges, absorbing steps shorter than `min_edge_mm`, and computing every
    corner from exact H/V line intersections.
    """
    if len(pts_mm) < 3:
        return [[float(x), float(y)] for x, y in pts_mm], np.zeros(2, dtype=np.float64)

    n = len(pts_mm)
    edges = []  # list of [axis ('H'|'V'), coord_val, length_weight]
    for i in range(n):
        p1 = pts_mm[i]
        p2 = pts_mm[(i + 1) % n]
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        seg_len = math.hypot(dx, dy)
        if seg_len < 1.0:
            continue
        axis = "H" if abs(dx) >= abs(dy) else "V"
        coord = 0.5 * (p1[1] + p2[1]) if axis == "H" else 0.5 * (p1[0] + p2[0])
        edges.append([axis, float(coord), float(seg_len)])

    if len(edges) < 4:
        return [[float(x), float(y)] for x, y in pts_mm], np.zeros(2, dtype=np.float64)

    def _merge_same_axis(edge_list):
        changed = True
        while changed and len(edge_list) >= 4:
            changed = False
            out = []
            for e in edge_list:
                if out and out[-1][0] == e[0]:
                    w1, w2 = out[-1][2], e[2]
                    out[-1][1] = (out[-1][1] * w1 + e[1] * w2) / max(w1 + w2, 1e-6)
                    out[-1][2] = w1 + w2
                    changed = True
                else:
                    out.append(list(e))
            if len(out) > 1 and out[0][0] == out[-1][0]:
                w1, w2 = out[0][2], out[-1][2]
                out[0][1] = (out[0][1] * w1 + out[-1][1] * w2) / max(w1 + w2, 1e-6)
                out[0][2] = w1 + w2
                out.pop()
                changed = True
            edge_list = out
        return edge_list

    edges = _merge_same_axis(edges)

    # Absorb short micro-steps (< min_edge_mm) while keeping >= 4 alternating edges
    while len(edges) > 4:
        # Compute actual corner-to-corner lengths of current H/V lines
        m = len(edges)
        corners = []
        for i in range(m):
            prev_e = edges[i - 1]
            curr_e = edges[i]
            x = curr_e[1] if curr_e[0] == "V" else prev_e[1]
            y = curr_e[1] if curr_e[0] == "H" else prev_e[1]
            corners.append((x, y))
        actual_lens = [
            math.hypot(
                corners[(i + 1) % m][0] - corners[i][0],
                corners[(i + 1) % m][1] - corners[i][1],
            )
            for i in range(m)
        ]
        min_idx = int(np.argmin(actual_lens))
        if actual_lens[min_idx] >= min_edge_mm:
            break
        edges.pop(min_idx)
        edges = _merge_same_axis(edges)

    m = len(edges)
    verts = []
    for i in range(m):
        prev_e = edges[i - 1]
        curr_e = edges[i]
        x = curr_e[1] if curr_e[0] == "V" else prev_e[1]
        y = curr_e[1] if curr_e[0] == "H" else prev_e[1]
        verts.append([x, y])

    arr = np.asarray(verts, dtype=np.float64)
    min_xy = arr.min(axis=0)
    arr -= min_xy
    return [[round(float(x), 1), round(float(y), 1)] for x, y in arr], min_xy


def extract_topdown_floorplan_polygon(
    points_3d_m: np.ndarray,
    normals_3d: Optional[np.ndarray] = None,
    slice_min_ratio: float = 0.18,
    slice_max_ratio: float = 0.80,
    grid_res_mm: float = 10.0,
) -> Tuple[List[List[float]], np.ndarray, Dict]:
    """
    Scale-adaptive top-down floorplan projection & rectilinear polygon extraction
    from a Z-up 3D point cloud (in meters).

    Uses proportional morphological kernels (based on room span rather than fixed
    180mm constants) so concave L-shape/alcove notches are preserved accurately
    even on non-metric VGGT reconstructions.
    """
    if len(points_3d_m) < 50:
        raise RuntimeError("Point cloud has too few points for top-down projection")

    z = points_3d_m[:, 2]
    z_floor = float(np.percentile(z, 2))
    z_ceil = float(np.percentile(z, 98))
    height_m = max(z_ceil - z_floor, 0.5)
    height_mm = height_m * 1000.0

    # 1. Wall slice for crisp Manhattan orientation
    z_low = z_floor + height_m * slice_min_ratio
    z_high = z_floor + height_m * slice_max_ratio
    wall_mask = (z >= z_low) & (z <= z_high)
    if normals_3d is not None and len(normals_3d) == len(points_3d_m):
        vert_mask = np.abs(normals_3d[:, 2]) < 0.55
        if int((wall_mask & vert_mask).sum()) >= 300:
            wall_mask = wall_mask & vert_mask

    wall_pts = points_3d_m[wall_mask]
    if len(wall_pts) < 300:
        wall_pts = points_3d_m

    # 2. Project floor + walls (exclude top 6% ceiling edge overhang while keeping
    #    upper-wall points above lower-wall glare/fixture holes)
    body_z_mask = (z >= z_floor - 0.04) & (z <= z_floor + 0.94 * height_m)
    footprint_pts = points_3d_m[body_z_mask] if int(body_z_mask.sum()) >= 300 else points_3d_m

    p2d_mm = footprint_pts[:, :2].astype(np.float64) * 1000.0
    wall_2d_mm = wall_pts[:, :2].astype(np.float64) * 1000.0

    # Gentle outlier trim (0.3%..99.7%)
    for axis in (0, 1):
        lo, hi = np.percentile(p2d_mm[:, axis], [0.3, 99.7])
        if hi > lo:
            keep = (p2d_mm[:, axis] >= lo) & (p2d_mm[:, axis] <= hi)
            if int(keep.sum()) >= 200:
                p2d_mm = p2d_mm[keep]

    # 3. Align to dominant Manhattan wall orientation
    yaw_deg = _dominant_wall_angle_deg(wall_2d_mm)
    p2d_aligned = _rotate_points_2d(p2d_mm, yaw_deg)

    # 4. Rasterize with scale-adaptive resolution & morphology
    margin_px = 24
    x_min, y_min = p2d_aligned.min(axis=0)
    x_max, y_max = p2d_aligned.max(axis=0)
    span_x = max(x_max - x_min, 500.0)
    span_y = max(y_max - y_min, 500.0)
    room_span = min(span_x, span_y)

    eff_res = max(5.0, min(grid_res_mm, room_span / 200.0))
    w = int(math.ceil(span_x / eff_res)) + 2 * margin_px
    h = int(math.ceil(span_y / eff_res)) + 2 * margin_px

    ix = np.clip(
        np.floor((p2d_aligned[:, 0] - x_min) / eff_res).astype(np.int32) + margin_px,
        0,
        w - 1,
    )
    iy = np.clip(
        np.floor((p2d_aligned[:, 1] - y_min) / eff_res).astype(np.int32) + margin_px,
        0,
        h - 1,
    )

    density = np.zeros((h, w), dtype=np.int32)
    np.add.at(density, (iy, ix), 1)

    occ = ((density >= 1).astype(np.uint8)) * 255

    # Proportional kernels (~6% of room width, capped 45..110mm) bridge small glare/wall gaps
    # while keeping real L-notches (>= 250mm) open.
    close_mm = max(45.0, min(110.0, room_span * 0.06))
    close_px = max(3, int(round(close_mm / eff_res)) | 1)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, close_px))
    room_mask = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, k_close)

    speck_mm = max(20.0, min(55.0, room_span * 0.020))
    speck_px = max(3, int(round(speck_mm / eff_res)) | 1)
    k_speck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (speck_px, speck_px))
    room_mask = cv2.morphologyEx(room_mask, cv2.MORPH_OPEN, k_speck)

    # Fill enclosed interior holes only (flood-fill from outside keeps concave L-notches open)
    flood = room_mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 128)
    interior = np.where(flood == 0, 255, 0).astype(np.uint8)
    room_mask = cv2.bitwise_or(room_mask, interior)

    # Prune narrow open-doorway spill-out tails (e.g. 200-350mm hallway leaks)
    # without touching the PLY or rounding real room corners:
    # 1) Open with a ~360mm kernel to erase narrow tails.
    # 2) Dilate the core back and intersect with original room_mask to restore sharp corners.
    neck_mm = max(220.0, min(360.0, room_span * 0.16))
    neck_px = max(5, int(round(neck_mm / eff_res)) | 1)
    k_neck = cv2.getStructuringElement(cv2.MORPH_RECT, (neck_px, neck_px))
    core_mask = cv2.morphologyEx(room_mask, cv2.MORPH_OPEN, k_neck)
    if int(np.count_nonzero(core_mask)) >= 100:
        restore_px = neck_px + max(2, int(round(40.0 / eff_res)))
        k_restore = cv2.getStructuringElement(cv2.MORPH_RECT, (restore_px, restore_px))
        dilated_core = cv2.dilate(core_mask, k_restore)
        pruned = cv2.bitwise_and(room_mask, dilated_core)
        if int(np.count_nonzero(pruned)) >= 100:
            room_mask = pruned

    contours, _ = cv2.findContours(room_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No room contour found in top-down projection")

    largest = max(contours, key=cv2.contourArea)
    eps_mm = max(15.0, min(45.0, room_span * 0.018))
    eps_px = max(1.5, eps_mm / eff_res)
    approx = cv2.approxPolyDP(largest, eps_px, True).reshape(-1, 2)

    if len(approx) < 3:
        x, y, bw, bh = cv2.boundingRect(largest)
        approx = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]])

    pts_mm = np.column_stack([
        (approx[:, 0].astype(np.float64) - margin_px) * eff_res + x_min,
        (approx[:, 1].astype(np.float64) - margin_px) * eff_res + y_min,
    ])

    min_edge_mm = max(140.0, min(220.0, room_span * 0.11))
    verts_mm, min_xy = _snap_and_simplify_polygon(
        pts_mm, ortho_tol_deg=28.0, min_edge_mm=min_edge_mm
    )
    verts_aligned_mm = np.asarray(verts_mm, dtype=np.float64) + min_xy
    verts_world_m = (_rotate_points_2d(verts_aligned_mm, -yaw_deg) / 1000.0).tolist()

    info = {
        "method": "topdown_full_footprint",
        "height_mm": float(height_mm),
        "wall_points_used": int(len(p2d_mm)),
        "yaw_alignment_deg": float(yaw_deg),
        "grid_resolution_mm": float(eff_res),
        "used_flood_fill": True,
        "vertices_count": len(verts_mm),
        "vertices_world_m": verts_world_m,
    }
    return verts_mm, p2d_aligned, info
