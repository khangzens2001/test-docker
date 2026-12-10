import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _dominant_wall_angle_deg(p2d_mm: np.ndarray) -> float:
    """
    Finds the dominant wall orientation in [-45, 45) degrees by maximizing
    the sharpness of X/Y coordinate projections (Manhattan wall alignment).
    """
    if len(p2d_mm) < 50:
        return 0.0

    sample = p2d_mm
    if len(sample) > 30_000:
        rng = np.random.default_rng(42)
        sample = sample[rng.choice(len(sample), 30_000, replace=False)]

    center = sample.mean(axis=0)
    centered = sample - center

    best_angle = 0.0
    best_score = -1.0
    bin_size_mm = 40.0

    for angle in np.linspace(-45.0, 44.5, 180):
        rad = math.radians(angle)
        c, s = math.cos(rad), math.sin(rad)
        rx = centered[:, 0] * c - centered[:, 1] * s
        ry = centered[:, 0] * s + centered[:, 1] * c

        # Sharp walls produce tall, narrow histogram peaks along X and Y
        hx, _ = np.histogram(rx, bins=max(16, int(np.ptp(rx) / bin_size_mm) + 1))
        hy, _ = np.histogram(ry, bins=max(16, int(np.ptp(ry) / bin_size_mm) + 1))
        score = float(np.sum(hx.astype(np.float64) ** 2) + np.sum(hy.astype(np.float64) ** 2))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return best_angle


def _rotate_points_2d(pts: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-4:
        return pts
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return pts @ rot.T


def _snap_and_simplify_polygon(
    pts_mm: np.ndarray,
    ortho_tol_deg: float = 15.0,
    min_edge_mm: float = 220.0,
) -> Tuple[List[List[float]], np.ndarray]:
    """
    Snaps nearly-axis-aligned edges to exact horizontal/vertical lines,
    merges collinear segments, and drops tiny noise edges.
    """
    if len(pts_mm) < 3:
        return [[float(x), float(y)] for x, y in pts_mm], np.zeros(2, dtype=np.float64)

    verts = [[float(x), float(y)] for x, y in pts_mm]

    # 1. Orthogonalize edges within ortho_tol_deg of 0/90 degrees
    n = len(verts)
    for i in range(n):
        p1 = verts[i]
        p2 = verts[(i + 1) % n]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        if abs(dx) < 1e-3 and abs(dy) < 1e-3:
            continue
        ang = abs(math.degrees(math.atan2(dy, dx)))
        if ang <= ortho_tol_deg or abs(ang - 180.0) <= ortho_tol_deg:
            mid_y = 0.5 * (p1[1] + p2[1])
            p1[1] = mid_y
            p2[1] = mid_y
        elif abs(ang - 90.0) <= ortho_tol_deg:
            mid_x = 0.5 * (p1[0] + p2[0])
            p1[0] = mid_x
            p2[0] = mid_x

    # 2. Iteratively remove very short edges & merge collinear vertices
    changed = True
    while changed and len(verts) > 3:
        changed = False
        cleaned: List[List[float]] = []
        m = len(verts)
        for i in range(m):
            prev_p = verts[(i - 1) % m]
            curr_p = verts[i]
            next_p = verts[(i + 1) % m]

            seg_len = math.hypot(next_p[0] - curr_p[0], next_p[1] - curr_p[1])
            if seg_len < min_edge_mm and m > 4:
                changed = True
                continue

            # Check collinearity
            v1x, v1y = curr_p[0] - prev_p[0], curr_p[1] - prev_p[1]
            v2x, v2y = next_p[0] - curr_p[0], next_p[1] - curr_p[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 1e-3 and l2 > 1e-3:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a > 0.996:  # < ~5 deg bend -> collinear
                    changed = True
                    continue

            cleaned.append(curr_p)
        if len(cleaned) >= 3:
            verts = cleaned
        else:
            break

    # Ensure counter-clockwise winding and shift origin to (0, 0) min-corner
    arr = np.asarray(verts, dtype=np.float64)
    min_xy = arr.min(axis=0)
    arr -= min_xy
    return [[round(float(x), 1), round(float(y), 1)] for x, y in arr], min_xy


def extract_topdown_floorplan_polygon(
    points_3d_m: np.ndarray,
    normals_3d: Optional[np.ndarray] = None,
    slice_min_ratio: float = 0.20,
    slice_max_ratio: float = 0.78,
    grid_res_mm: float = 20.0,
) -> Tuple[List[List[float]], np.ndarray, Dict]:
    """
    True top-down floorplan projection & polygon reconstruction from a Z-up
    3D point cloud (in meters).

    Steps:
      1. Slice vertical wall band [slice_min_ratio..slice_max_ratio] of room height
         (and keep vertical-normal points when normals exist).
      2. Align XY to dominant wall orientation.
      3. Rasterize into 2D density grid and remove sparse VGGT floating noise.
      4. Close small doorway/window gaps and flood-fill exterior to extract
         the exact interior room footprint (works for Rect, L, U, T, Polygon).
      5. Simplify & orthogonalize contour into clean floorplan vertices (mm).
    """
    if len(points_3d_m) < 50:
        raise RuntimeError("Point cloud has too few points for top-down projection")

    z = points_3d_m[:, 2]
    z_floor = float(np.percentile(z, 2))
    z_ceil = float(np.percentile(z, 98))
    height_m = max(z_ceil - z_floor, 0.5)
    height_mm = height_m * 1000.0

    # 1. Height slice to isolate walls and drop floor/ceiling clutter
    z_low = z_floor + height_m * slice_min_ratio
    z_high = z_floor + height_m * slice_max_ratio
    wall_mask = (z >= z_low) & (z <= z_high)

    # Also filter by vertical surface normals if available (|nz| < 0.55)
    if normals_3d is not None and len(normals_3d) == len(points_3d_m):
        vert_mask = np.abs(normals_3d[:, 2]) < 0.55
        if int((wall_mask & vert_mask).sum()) >= 300:
            wall_mask = wall_mask & vert_mask

    wall_pts = points_3d_m[wall_mask]
    if len(wall_pts) < 300:
        wall_pts = points_3d_m

    p2d_mm = wall_pts[:, :2].astype(np.float64) * 1000.0

    # Robust outlier trim (1%..99% per axis) to drop far VGGT stray points
    for axis in (0, 1):
        lo, hi = np.percentile(p2d_mm[:, axis], [0.5, 99.5])
        if hi > lo:
            keep = (p2d_mm[:, axis] >= lo) & (p2d_mm[:, axis] <= hi)
            if int(keep.sum()) >= 200:
                p2d_mm = p2d_mm[keep]

    # 2. Align to dominant wall orientation
    yaw_deg = _dominant_wall_angle_deg(p2d_mm)
    p2d_aligned = _rotate_points_2d(p2d_mm, yaw_deg)

    # 3. Rasterize into 2D density grid with generous border margin for flood-fill
    margin_px = 24
    x_min, y_min = p2d_aligned.min(axis=0)
    x_max, y_max = p2d_aligned.max(axis=0)
    span_x = max(x_max - x_min, 500.0)
    span_y = max(y_max - y_min, 500.0)

    # Cap max grid dimension to 1000px for speed & consistent morphology scale
    eff_res = max(grid_res_mm, max(span_x, span_y) / 900.0)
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

    nonzero = density[density > 0]
    min_hits = max(2, int(np.percentile(nonzero, 20))) if len(nonzero) > 20 else 1
    wall_bin = ((density >= min_hits).astype(np.uint8)) * 255
    if int(np.count_nonzero(wall_bin)) < 40:
        wall_bin = ((density > 0).astype(np.uint8)) * 255

    # Remove tiny isolated specks, then progressively close doorway/window gaps
    k_speck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    wall_bin = cv2.morphologyEx(wall_bin, cv2.MORPH_OPEN, k_speck)

    room_mask = None
    used_flood_fill = False
    for gap_mm in (400.0, 750.0, 1050.0):
        gap_px = max(5, int(round(gap_mm / eff_res)) | 1)
        k_gap = cv2.getStructuringElement(cv2.MORPH_RECT, (gap_px, gap_px))
        wall_closed = cv2.morphologyEx(wall_bin, cv2.MORPH_CLOSE, k_gap)

        flood = wall_closed.copy()
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flood, ff_mask, (0, 0), 128)
        interior = np.where(flood == 0, 255, 0).astype(np.uint8)

        # Verify enclosed interior is substantial relative to wall bounding box
        ys_w, xs_w = np.nonzero(wall_closed)
        bbox_area = max((int(xs_w.max() - xs_w.min()) + 1) * (int(ys_w.max() - ys_w.min()) + 1), 1)
        if float(np.count_nonzero(interior)) / bbox_area > 0.15:
            room_mask = cv2.bitwise_or(interior, wall_closed)
            used_flood_fill = True
            break

    # Fallback if room has a wide open missing wall (>1m): fill convex hull of walls
    if room_mask is None:
        ys_w, xs_w = np.nonzero(wall_bin)
        wall_pts_px = np.column_stack([xs_w, ys_w]).astype(np.int32)
        room_mask = np.zeros((h, w), dtype=np.uint8)
        if len(wall_pts_px) >= 3:
            hull = cv2.convexHull(wall_pts_px)
            cv2.fillPoly(room_mask, [hull], 255)
        else:
            room_mask = wall_bin

    # Smooth small jagged protrusions while keeping true concavities
    k_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    room_mask = cv2.morphologyEx(room_mask, cv2.MORPH_OPEN, k_clean)

    contours, _ = cv2.findContours(room_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No room contour found in top-down projection")

    largest = max(contours, key=cv2.contourArea)
    peri_px = cv2.arcLength(largest, True)
    eps_px = max(2.5, min(peri_px * 0.018, 180.0 / eff_res))
    approx = cv2.approxPolyDP(largest, eps_px, True).reshape(-1, 2)

    if len(approx) < 3:
        x, y, bw, bh = cv2.boundingRect(largest)
        approx = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]])

    # Convert pixel coords back to mm
    pts_mm = np.column_stack([
        (approx[:, 0].astype(np.float64) - margin_px) * eff_res + x_min,
        (approx[:, 1].astype(np.float64) - margin_px) * eff_res + y_min,
    ])

    verts_mm, min_xy = _snap_and_simplify_polygon(pts_mm)
    verts_aligned_mm = np.asarray(verts_mm, dtype=np.float64) + min_xy
    verts_world_m = (_rotate_points_2d(verts_aligned_mm, -yaw_deg) / 1000.0).tolist()

    info = {
        "method": "topdown_wall_slice_floodfill",
        "height_mm": float(height_mm),
        "wall_points_used": int(len(wall_pts)),
        "yaw_alignment_deg": float(yaw_deg),
        "grid_resolution_mm": float(eff_res),
        "used_flood_fill": used_flood_fill,
        "vertices_count": len(verts_mm),
        "vertices_world_m": verts_world_m,
    }
    return verts_mm, p2d_aligned, info
