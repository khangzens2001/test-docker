"""
Lightweight, zero-dependency binary glTF 2.0 (.glb) mesh exporter.
Converts Z-up room meshes into Y-up glTF 2.0 with vertex colors (COLOR_0)
and double-sided matte PBR material so Three.js / ply_viewer renders smooth,
upright 3D rooms from both inside and outside.
"""

import json
import struct
from typing import Optional

import numpy as np


def _z_up_to_gltf_y_up(pts: np.ndarray) -> np.ndarray:
    """Converts Z-up (x, y, z) to glTF Y-up (x, z, -y)."""
    out = np.empty((len(pts), 3), dtype=np.float32)
    out[:, 0] = pts[:, 0]
    out[:, 1] = pts[:, 2]
    out[:, 2] = -pts[:, 1]
    return out


def write_glb(
    glb_path: str,
    vertices_z_up: np.ndarray,
    colors_rgb: np.ndarray,
    triangles: np.ndarray,
) -> dict:
    """
    Writes a binary glTF 2.0 (.glb) file with POSITION, COLOR_0, and uint32 indices.
    """
    if len(vertices_z_up) == 0 or len(triangles) == 0:
        raise ValueError("Cannot write empty GLB mesh")

    pos = _z_up_to_gltf_y_up(np.asarray(vertices_z_up, dtype=np.float32))
    col = np.clip(np.asarray(colors_rgb, dtype=np.float32), 0.0, 1.0)
    idx = np.asarray(triangles, dtype=np.uint32).reshape(-1)

    pos_bytes = pos.tobytes()
    col_bytes = col.tobytes()
    idx_bytes = idx.tobytes()

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    pos_offset = 0
    col_offset = len(pos_bytes)
    idx_offset = col_offset + len(col_bytes)
    bin_chunk = _pad4(pos_bytes + col_bytes + idx_bytes)

    pos_min = [float(v) for v in pos.min(axis=0)]
    pos_max = [float(v) for v in pos.max(axis=0)]

    gltf = {
        "asset": {"version": "2.0", "generator": "vggt-room3d-glb-exporter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "materials": [
            {
                "name": "RoomMatte",
                "doubleSided": True,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.92,
                },
            }
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "COLOR_0": 1},
                        "indices": 2,
                        "material": 0,
                        "mode": 4,
                    }
                ]
            }
        ],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": pos_offset, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": col_offset, "byteLength": len(col_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": idx_offset, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(len(pos)),
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(len(col)),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": int(len(idx)),
                "type": "SCALAR",
            },
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    rem = len(json_bytes) % 4
    if rem != 0:
        json_bytes += b" " * (4 - rem)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunk)
    with open(glb_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_chunk), 0x004E4942))
        f.write(bin_chunk)

    return {
        "glb_path": glb_path,
        "vertices": int(len(pos)),
        "triangles": int(len(idx) // 3),
    }


def pointcloud_to_glb(
    ply_path: str,
    glb_path: str,
    poisson_depth: int = 8,
    max_mesh_triangles: int = 250_000,
) -> Optional[dict]:
    """
    Reconstructs a smooth vertex-colored triangle mesh (.glb) from a point cloud
    using Open3D Poisson Surface Reconstruction + density trimming.
    """
    import open3d as o3d
    from scipy.spatial import cKDTree

    pcd = o3d.io.read_point_cloud(ply_path)
    if pcd.is_empty() or len(pcd.points) < 200:
        return None

    pts = np.asarray(pcd.points, dtype=np.float64)
    cols = (
        np.asarray(pcd.colors, dtype=np.float64)
        if pcd.has_colors()
        else np.full((len(pts), 3), 0.85, dtype=np.float64)
    )

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(25)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth
    )
    densities = np.asarray(densities)
    if len(densities) > 0:
        remove_mask = densities < np.quantile(densities, 0.05)
        mesh.remove_vertices_by_mask(remove_mask)

    if len(mesh.triangles) > max_mesh_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_mesh_triangles)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.uint32)
    if len(verts) == 0 or len(tris) == 0:
        return None

    # Transfer crisp RGB colors from original point cloud to Poisson vertices
    _, nn_idx = cKDTree(pts).query(verts, k=1, workers=-1)
    v_cols = cols[nn_idx]
    return write_glb(glb_path, verts, v_cols, tris)
