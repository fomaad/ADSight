
import json
import math
import sys
import threading
from pathlib import Path

import numpy as np
import customtkinter as ctk
import matplotlib

try:
    from geometry_accel_wrapper import batch_process_frames as _cpp_batch
    _HAS_CPP_ACCEL = True
except ImportError:
    _HAS_CPP_ACCEL = False

matplotlib.use("TkAgg")
matplotlib.rcParams["font.family"] = ["DejaVu Sans Mono", "Noto Sans CJK JP",
                                       "monospace"]
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Polygon as MplPolygon, FancyArrow
from matplotlib.collections import PatchCollection
import matplotlib.patches as mpatches

DEFAULT_SETTINGS = {
    "GRID_STEP": 200,
    "KEEP_EVERY": 1,
    "MAX_FRAMES": 1000,
    "TRAIL_LEN": None,
    "LINE_WIDTH_2D": 0.6,
    "TOPDOWN_EXTRA_PAD_M": 20.0,
    "TOPDOWN_AUTO_PAD_FRAC": 0.10,
    "TOPDOWN_PAD_MIN": 5.0,
    "TOPDOWN_SIZE_MIN": 30.0,
    "TOPDOWN_ZOOM_FACTOR": 0.6,
    "PLANNING_MATCH_THRESH": 1.0,
    "PREDICT_MAX_STEPS": 20,
    "PREDICT_MARKER_SIZE": 3,
    "TTC_DANGER_THRESH": 2.0,
    "TTC_WARNING_THRESH": 5.0,
    "TTC_CLOSING_SPEED_MIN": 0.1,
    "PHANTOM_MAX_DECEL": 8.33,
    "PHANTOM_MAX_JERK": 83.3,
    "PHANTOM_MIN_SPEED": 0.5,
    "PHANTOM_NPC_AHEAD_MIN": 1.0,
    "PHANTOM_T_ENTER_MAX": 3.0,
    "DECEL_ONSET_THRESH": -0.5,
}

NPC_NAMES = ["npc1", "npc2", "npc3"]
NPC_COLORS = {"npc1": "red", "npc2": "orange", "npc3": "purple"}
NPC_DEFAULT_SIZE = (4.02, 1.94, 1.64)
NPC_DEFAULT_CENTER = (1.43, 0.0, 0.85)

ZONE_ORDER = ["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8"]
ZONE_FILL_COLOR = (0.47, 0.47, 0.47, 0.10)

PREDICT_PALETTE = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    (188, 189, 34), (23, 190, 207),
]


def deg2rad(d):
    return d * math.pi / 180.0


def rot_matrix_from_rpy(roll_deg, pitch_deg, yaw_deg, order="zyx"):
    rx, ry, rz = map(deg2rad, (roll_deg, pitch_deg, yaw_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    mats = {"x": Rx, "y": Ry, "z": Rz}
    R = np.eye(3)
    for ch in order.lower():
        R = mats[ch] @ R
    return R


def unwrap_deg(seq):
    arr = np.array(seq, dtype=float)
    rad_u = np.unwrap(np.deg2rad(arr))
    return np.rad2deg(rad_u).tolist()


def ffill_list(seq, fill=0.0):
    out, last = [], None
    for v in seq:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            out.append(last if last is not None else fill)
        else:
            last = v
            out.append(v)
    return out


def nearest_index(sorted_list, value):
    arr = np.asarray(sorted_list)
    i = np.searchsorted(arr, value, side="left")
    if i == 0:
        return 0
    if i == len(arr):
        return len(arr) - 1
    return i - 1 if abs(value - arr[i - 1]) <= abs(arr[i] - value) else i


def make_box_vertices_world(origin_xyz, size_xyz, center_xyz, rpy_deg, order="zyx"):
    sx, sy, sz = size_xyz
    cx, cy, cz = center_xyz
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    V_local = np.array(
        [[cx + dx, cy + dy, cz + dz]
         for dx in (-hx, hx) for dy in (-hy, hy) for dz in (-hz, hz)],
        dtype=float,
    )
    R = rot_matrix_from_rpy(*rpy_deg, order=order)
    V_world = (R @ V_local.T).T + np.array(origin_xyz, dtype=float)
    return V_world


def ego_zone_polygons(origin_xyz, rpy_deg, size_xyz, center_xyz):
    R = rot_matrix_from_rpy(*rpy_deg, order="zyx")
    origin = np.array(origin_xyz, dtype=float)
    center_local = np.array(center_xyz, dtype=float)
    center_world = origin + R @ center_local
    sx, sy = size_xyz[0], size_xyz[1]
    x_edges = (-1.5 * sx, -0.5 * sx, 0.5 * sx, 1.5 * sx)
    y_edges = (-1.5 * sy, -0.5 * sy, 0.5 * sy, 1.5 * sy)

    def cell(ix, iy):
        x0, x1 = x_edges[ix], x_edges[ix + 1]
        y0, y1 = y_edges[iy], y_edges[iy + 1]
        pts_local = np.array(
            [[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0], [x0, y0, 0]],
            dtype=float,
        )
        pts_world = (R @ pts_local.T).T + center_world
        return pts_world[:, :2].tolist()

    idxs = {
        "V1": (0, 0), "V2": (0, 1), "V3": (0, 2),
        "V4": (1, 0), "ego": (1, 1), "V5": (1, 2),
        "V6": (2, 0), "V7": (2, 1), "V8": (2, 2),
    }
    return {name: cell(*ij) for name, ij in idxs.items()}


def polygon_area(poly_xy):
    if len(poly_xy) < 3:
        return 0.0
    area = 0.0
    n = len(poly_xy)
    for i in range(n):
        x1, y1 = poly_xy[i]
        x2, y2 = poly_xy[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def ensure_ccw(poly_xy):
    if len(poly_xy) < 3:
        return poly_xy
    return poly_xy if polygon_area(poly_xy) > 0 else list(reversed(poly_xy))


def _intersect_segment(p1, p2, a, b):
    x1, y1 = p1; x2, y2 = p2
    x3, y3 = a; x4, y4 = b
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return p2
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (px, py)


def convex_clip(subject, clipper):
    if not subject or not clipper:
        return []
    output = subject
    for i in range(len(clipper)):
        a = clipper[i]
        b = clipper[(i + 1) % len(clipper)]
        input_list = output
        output = []
        if not input_list:
            break
        edge_dx, edge_dy = b[0] - a[0], b[1] - a[1]

        def inside(p, _dx=edge_dx, _dy=edge_dy, _a=a):
            return _dx * (p[1] - _a[1]) - _dy * (p[0] - _a[0]) >= 0

        for j in range(len(input_list)):
            p1 = input_list[j]
            p2 = input_list[(j + 1) % len(input_list)]
            i1, i2 = inside(p1), inside(p2)
            if i1 and i2:
                output.append(p2)
            elif i1 and not i2:
                output.append(_intersect_segment(p1, p2, a, b))
            elif not i1 and i2:
                output.append(_intersect_segment(p1, p2, a, b))
                output.append(p2)
    return output


def footprint_from_verts_bottom(verts):
    if verts is None:
        return None
    idx = [0, 2, 6, 4]
    return [(verts[i, 0], verts[i, 1]) for i in idx]


def zone_areas_minus_boxes(zones, vehicle_polys):
    areas = {}
    for name, poly in zones.items():
        poly_ccw = ensure_ccw(poly)
        base = abs(polygon_area(poly_ccw))
        overlap = 0.0
        for vp in vehicle_polys:
            if vp:
                vp_ccw = ensure_ccw(vp)
                inter = convex_clip(poly_ccw, vp_ccw)
                if len(inter) >= 3:
                    overlap += abs(polygon_area(inter))
        areas[name] = max(0.0, base - overlap)
    return areas


def area_to_color(ratio):
    ratio = max(0.0, min(1.0, ratio))
    g = int(165 * ratio) / 255.0
    fill = (1.0, g, 0.0, 0.35)
    line = (1.0, g, 0.0, 1.0)
    return fill, line


def compute_ttc(ego_pos, ego_vel, ego_size, ego_center, ego_rpy,
                npc_pos, npc_vel, npc_size, npc_center, npc_rpy, settings):
    if npc_pos is None or npc_vel is None:
        return float('inf')
    ego_p = np.array(ego_pos[:2], dtype=float)
    npc_p = np.array(npc_pos[:2], dtype=float)
    ego_v = np.array(ego_vel[:2], dtype=float)
    npc_v = np.array(npc_vel[:2], dtype=float)
    diff = npc_p - ego_p
    center_dist = np.linalg.norm(diff)
    if center_dist < 1e-6:
        return 0.0
    unit_dir = diff / center_dist

    def projected_half_extent(size_xyz, rpy_deg):
        R = rot_matrix_from_rpy(*rpy_deg, order="zyx")
        hx, hy = size_xyz[0] / 2.0, size_xyz[1] / 2.0
        local_x = R[:2, 0]
        local_y = R[:2, 1]
        return abs(np.dot(local_x, unit_dir)) * hx + abs(np.dot(local_y, unit_dir)) * hy

    ego_half = projected_half_extent(ego_size, ego_rpy)
    npc_half = projected_half_extent(npc_size, npc_rpy)
    surface_dist = max(0.0, center_dist - ego_half - npc_half)
    rel_vel = npc_v - ego_v
    closing_speed = -np.dot(rel_vel, unit_dir)
    if closing_speed < settings["TTC_CLOSING_SPEED_MIN"]:
        return float('inf')
    return surface_dist / closing_speed


def compute_jerk_limited_braking(v0, a_max, j_max):
    if v0 <= 0:
        return 0.0, 0.0
    t1_full = a_max / j_max
    v1_full = v0 - 0.5 * j_max * t1_full ** 2
    if v1_full <= 0:
        t_stop = math.sqrt(2.0 * v0 / j_max)
        d_stop = v0 * t_stop - (1.0 / 6.0) * j_max * t_stop ** 3
        return d_stop, t_stop
    d1 = v0 * t1_full - (1.0 / 6.0) * j_max * t1_full ** 3
    v1 = v1_full
    t2 = v1 / a_max
    d2 = v1 * t2 - 0.5 * a_max * t2 ** 2
    return d1 + d2, t1_full + t2


def compute_phantom_ego_position(ego_pos, ego_vel, ego_rpy,
                                  ego_size, ego_center,
                                  npc_pos, npc_vel, npc_size, npc_center, npc_rpy,
                                  settings):
    if npc_pos is None or npc_vel is None:
        return None, None, None, None
    yaw_rad = deg2rad(ego_rpy[2])
    heading = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=float)
    lateral = np.array([-math.sin(yaw_rad), math.cos(yaw_rad)], dtype=float)
    ego_v2d = np.array(ego_vel[:2], dtype=float)
    v_ego = np.dot(ego_v2d, heading)
    if v_ego < settings["PHANTOM_MIN_SPEED"]:
        return None, None, None, None
    ego_p = np.array(ego_pos[:2], dtype=float)
    npc_p = np.array(npc_pos[:2], dtype=float)
    npc_v = np.array(npc_vel[:2], dtype=float)
    R_ego = rot_matrix_from_rpy(*ego_rpy, order="zyx")
    ego_half_lat = (abs(np.dot(R_ego[:2, 0], lateral)) * ego_size[0] / 2.0
                    + abs(np.dot(R_ego[:2, 1], lateral)) * ego_size[1] / 2.0)
    npc_verts = make_box_vertices_world(npc_pos, npc_size, npc_center, npc_rpy, order="zyx")
    bottom_idx = [0, 2, 6, 4]
    npc_corners = [npc_verts[i, :2] for i in bottom_idx]
    lat_vel = np.dot(npc_v, lateral)
    t_enter = None
    for corner in npc_corners:
        lat_c = np.dot(corner - ego_p, lateral)
        if abs(lat_c) <= ego_half_lat:
            t_enter = 0.0
            break
        if abs(lat_vel) < 1e-6:
            continue
        t1 = (ego_half_lat - lat_c) / lat_vel
        t2 = (-ego_half_lat - lat_c) / lat_vel
        for t in (t1, t2):
            if t > 0 and (t_enter is None or t < t_enter):
                t_enter = t
    if t_enter is None or t_enter > settings["PHANTOM_T_ENTER_MAX"]:
        return None, None, None, None
    npc_at_enter = npc_p + npc_v * t_enter
    along_at_enter = np.dot(npc_at_enter - ego_p, heading)
    if along_at_enter < settings["PHANTOM_NPC_AHEAD_MIN"]:
        return None, None, None, None
    ego_half_along = (abs(np.dot(R_ego[:2, 0], heading)) * ego_size[0] / 2.0
                      + abs(np.dot(R_ego[:2, 1], heading)) * ego_size[1] / 2.0)
    R_npc = rot_matrix_from_rpy(*npc_rpy, order="zyx")
    npc_half_along = (abs(np.dot(R_npc[:2, 0], heading)) * npc_size[0] / 2.0
                      + abs(np.dot(R_npc[:2, 1], heading)) * npc_size[1] / 2.0)
    enter_along = along_at_enter - ego_half_along - npc_half_along
    enter_2d = ego_p + heading * enter_along
    enter_pos = (float(enter_2d[0]), float(enter_2d[1]), float(ego_pos[2]))
    D_brake, _ = compute_jerk_limited_braking(v_ego, settings["PHANTOM_MAX_DECEL"], settings["PHANTOM_MAX_JERK"])
    phantom_2d = enter_2d - heading * D_brake
    phantom_pos = (float(phantom_2d[0]), float(phantom_2d[1]), float(ego_pos[2]))
    limit_distance = np.dot(phantom_2d - ego_p, heading)
    return phantom_pos, limit_distance, enter_pos, t_enter


def steering_to_angle(val, s_abs):
    if s_abs <= 0:
        return 0.0
    r = max(-1.0, min(1.0, val / s_abs))
    return r * 3.0 * math.pi / 4.0


def _finite(vals):
    return [v for v in vals if v is not None and np.isfinite(v)]


def predict_color_rgba(obj_id, color_map, alpha):
    if obj_id not in color_map:
        color_map[obj_id] = len(color_map) % len(PREDICT_PALETTE)
    r, g, b = PREDICT_PALETTE[color_map[obj_id]]
    a = max(0.0, min(1.0, float(alpha)))
    return (r / 255.0, g / 255.0, b / 255.0, a)


def lookup_size_center(gs, name, default_size, default_center):
    for item in gs.get("vehicle_sizes", []):
        if item.get("name") == name:
            s = item.get("size", {}); c = item.get("center", {})
            sx = float(s.get("x", default_size[0]))
            sy = float(s.get("y", default_size[1]))
            sz = float(s.get("z", default_size[2]))
            cx = float(c.get("x", default_center[0]))
            cy = float(c.get("y", default_center[1]))
            cz = float(c.get("z", default_center[2]))
            return (sx, sy, sz), (cx, cy, cz)
    return default_size, default_center


class ScenarioData:

    def __init__(self, json_path: Path, settings: dict):
        self.json_path = json_path
        self.settings = settings
        self.name = json_path.stem
        self.valid = False
        self._load()

    def _load(self):
        with open(self.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "groundtruth_kinematic" not in data:
            return

        self.valid = True
        S = self.settings

        gt = data["groundtruth_kinematic"]
        T = len(gt)
        timestamps = [float(e["timestamp"]) for e in gt]

        est = data.get("ego_estimated_kinematic", [])
        est_T = len(est)
        est_ts = [float(e["timestamp"]) for e in est]

        gs = data.get("groundtruth_size", {})
        self.ego_size, self.ego_center = lookup_size_center(
            gs, "ego", (4.886, 2.186, 1.421), (1.424, 0.0, 0.973))
        self.npc_size, self.npc_center = {}, {}
        for n in NPC_NAMES:
            self.npc_size[n], self.npc_center[n] = lookup_size_center(
                gs, n, NPC_DEFAULT_SIZE, NPC_DEFAULT_CENTER)

        ego_pos, ego_rpy, ego_vel = [], [], []
        npc_pos = {n: [] for n in NPC_NAMES}
        npc_rpy = {n: [] for n in NPC_NAMES}
        npc_vel = {n: [] for n in NPC_NAMES}
        for i in range(T):
            epose = gt[i]["groundtruth_ego"]["pose"]
            epos = epose["position"]; erot = epose["rotation"]
            ego_pos.append((float(epos["x"]), float(epos["y"]), float(epos["z"])))
            ego_rpy.append((float(erot["x"]), float(erot["y"]), float(erot["z"])))
            etwist = gt[i]["groundtruth_ego"].get("twist", {}).get("linear", {})
            ego_vel.append((float(etwist.get("x", 0.0)), float(etwist.get("y", 0.0)),
                            float(etwist.get("z", 0.0))))
            tmp_pos = {n: None for n in NPC_NAMES}
            tmp_rpy = {n: None for n in NPC_NAMES}
            tmp_vel = {n: None for n in NPC_NAMES}
            for v in gt[i].get("groundtruth_vehicles", []):
                vname = v.get("name")
                if vname in tmp_pos:
                    p = v["pose"]["position"]; r = v["pose"]["rotation"]
                    tmp_pos[vname] = (float(p["x"]), float(p["y"]), float(p["z"]))
                    tmp_rpy[vname] = (float(r["x"]), float(r["y"]), float(r["z"]))
                    tw = v.get("twist", {}).get("linear", {})
                    tmp_vel[vname] = (float(tw.get("x", 0.0)), float(tw.get("y", 0.0)),
                                      float(tw.get("z", 0.0)))
            for n in NPC_NAMES:
                npc_pos[n].append(tmp_pos[n])
                npc_rpy[n].append(tmp_rpy[n])
                npc_vel[n].append(tmp_vel[n])

        est_pos, est_rpy, est_accel_lin = [], [], []
        for i in range(est_T):
            p = est[i]["pose"]["position"]; r = est[i]["pose"]["rotation"]
            est_pos.append((float(p["x"]), float(p["y"]), float(p["z"])))
            est_rpy.append((float(r["x"]), float(r["y"]), float(r["z"])))
            acc = est[i].get("acceleration", {}).get("linear", {})
            est_accel_lin.append((float(acc.get("x", np.nan)), float(acc.get("y", np.nan)),
                                  float(acc.get("z", np.nan))))

        KEEP_EVERY = S["KEEP_EVERY"]
        MAX_FRAMES = S["MAX_FRAMES"]
        idxs = list(range(0, T, max(1, int(KEEP_EVERY))))
        if len(idxs) > MAX_FRAMES:
            sel = np.linspace(0, len(idxs) - 1, MAX_FRAMES).astype(int)
            idxs = [idxs[i] for i in sel]

        self.ts_d = [timestamps[i] for i in idxs]
        self.ego_pos_d = [ego_pos[i] for i in idxs]
        self.ego_rpy_d = [ego_rpy[i] for i in idxs]
        self.ego_vel_d = [ego_vel[i] for i in idxs]
        self.npc_pos_d = {n: [npc_pos[n][i] for i in idxs] for n in NPC_NAMES}
        self.npc_rpy_d = {n: [npc_rpy[n][i] for i in idxs] for n in NPC_NAMES}
        self.npc_vel_d = {n: [npc_vel[n][i] for i in idxs] for n in NPC_NAMES}
        self.Td = len(idxs)

        if est_T > 0:
            self.est_pos_d = [est_pos[nearest_index(est_ts, t)] for t in self.ts_d]
            self.est_rpy_d = [est_rpy[nearest_index(est_ts, t)] for t in self.ts_d]
            self.est_accel_lin_d = [est_accel_lin[nearest_index(est_ts, t)] for t in self.ts_d]
        else:
            self.est_pos_d = [None] * self.Td
            self.est_rpy_d = [None] * self.Td
            self.est_accel_lin_d = [(np.nan, np.nan, np.nan)] * self.Td

        ego_roll = unwrap_deg([r[0] for r in self.ego_rpy_d])
        ego_pitch = unwrap_deg([r[1] for r in self.ego_rpy_d])
        ego_yaw = unwrap_deg([r[2] for r in self.ego_rpy_d])
        self.ego_rpy_d = list(zip(ego_roll, ego_pitch, ego_yaw))
        for _n in NPC_NAMES:
            if any(r is not None for r in self.npc_rpy_d[_n]):
                rx_raw = [r[0] if r else None for r in self.npc_rpy_d[_n]]
                ry_raw = [r[1] if r else None for r in self.npc_rpy_d[_n]]
                rz_raw = [r[2] if r else None for r in self.npc_rpy_d[_n]]
                rx = unwrap_deg(ffill_list(rx_raw))
                ry = unwrap_deg(ffill_list(ry_raw))
                rz = unwrap_deg(ffill_list(rz_raw))
                self.npc_rpy_d[_n] = [
                    (rx[i], ry[i], rz[i]) if self.npc_pos_d[_n][i] is not None else None
                    for i in range(self.Td)]
        if any(r is not None for r in self.est_rpy_d):
            erx = unwrap_deg([r[0] for r in self.est_rpy_d])
            ery = unwrap_deg([r[1] for r in self.est_rpy_d])
            erz = unwrap_deg([r[2] for r in self.est_rpy_d])
            self.est_rpy_d = list(zip(erx, ery, erz))

        self.ego_xd = [p[0] for p in self.ego_pos_d]
        self.ego_yd = [p[1] for p in self.ego_pos_d]
        self.npc_xd = {n: [p[0] if p else None for p in self.npc_pos_d[n]] for n in NPC_NAMES}
        self.npc_yd = {n: [p[1] if p else None for p in self.npc_pos_d[n]] for n in NPC_NAMES}
        self.est_xd = [p[0] if p else None for p in self.est_pos_d]
        self.est_yd = [p[1] if p else None for p in self.est_pos_d]

        planning_raw = data.get("planning_trajectory", [])
        self.planning_lines = []
        plan_xs_all, plan_ys_all = [], []
        for i, traj in enumerate(planning_raw):
            xs, ys, zs = [], [], []
            for pt in traj.get("points", []):
                pos = pt.get("pose", {}).get("position", {})
                x = pos.get("x"); y = pos.get("y"); z = pos.get("z")
                if x is None or y is None or z is None:
                    continue
                xs.append(float(x)); ys.append(float(y)); zs.append(float(z))
            if xs:
                self.planning_lines.append({
                    "name": f"planning #{i+1}", "xs": xs, "ys": ys, "zs": zs,
                    "timestamp": float(traj.get("timestamp", np.nan))
                })
                plan_xs_all += xs; plan_ys_all += ys

        perception_raw = data.get("perception_objects", [])
        self.perception_entries = []
        self.perception_ts = []
        pred_xs_all, pred_ys_all = [], []
        for entry in perception_raw:
            t = entry.get("timestamp", None)
            if t is None or not np.isfinite(t):
                continue
            objs = entry.get("objects", []) or []
            self.perception_entries.append({"timestamp": float(t), "objects": objs})
            self.perception_ts.append(float(t))
            for obj in objs:
                for path in obj.get("predict_paths", []) or []:
                    for pt in (path.get("path", []) or [])[:S["PREDICT_MAX_STEPS"]]:
                        pos = pt.get("position", {})
                        x = pos.get("x"); y = pos.get("y")
                        if x is not None and y is not None:
                            pred_xs_all.append(float(x))
                            pred_ys_all.append(float(y))

        self.perception_color_map = {}

        ctrl = data.get("control_cmds", [])
        ctrl_ts = [float(e.get("timestamp", np.nan)) for e in ctrl]
        ctrl_acc = [float(e.get("longitudinal", {}).get("acceleration", np.nan)) for e in ctrl]
        ctrl_ste = [float(e.get("lateral", {}).get("steering_tire_angle", np.nan)) for e in ctrl]
        ctrl_valid = [(t, a, s) for t, a, s in zip(ctrl_ts, ctrl_acc, ctrl_ste)
                      if np.isfinite(t) and np.isfinite(a) and np.isfinite(s)]
        if ctrl_valid:
            self.ctrl_ts, self.ctrl_acc, self.ctrl_ste = map(list, zip(*ctrl_valid))
        else:
            self.ctrl_ts, self.ctrl_acc, self.ctrl_ste = [], [], []

        self.accel_d, self.steer_d = [], []
        if self.ctrl_ts:
            for t in self.ts_d:
                j = nearest_index(self.ctrl_ts, t)
                self.accel_d.append(self.ctrl_acc[j])
                self.steer_d.append(self.ctrl_ste[j])
        else:
            self.accel_d = [np.nan] * self.Td
            self.steer_d = [np.nan] * self.Td

        if self.ctrl_ste:
            self.s_abs = max(abs(min(self.ctrl_ste)), abs(max(self.ctrl_ste)), 1e-3)
        else:
            self.s_abs = 0.3

        xs_all = (_finite(self.ego_xd)
                  + sum((_finite(self.npc_xd[n]) for n in NPC_NAMES), []))
        ys_all = (_finite(self.ego_yd)
                  + sum((_finite(self.npc_yd[n]) for n in NPC_NAMES), []))
        if xs_all and ys_all:
            x_min, x_max = float(min(xs_all)), float(max(xs_all))
            y_min, y_max = float(min(ys_all)), float(max(ys_all))
            span_x = max(1e-6, x_max - x_min)
            span_y = max(1e-6, y_max - y_min)
            pad_x = max(S["TOPDOWN_PAD_MIN"], S["TOPDOWN_AUTO_PAD_FRAC"] * span_x)
            pad_y = max(S["TOPDOWN_PAD_MIN"], S["TOPDOWN_AUTO_PAD_FRAC"] * span_y)
            pad_x = min(pad_x, S["TOPDOWN_EXTRA_PAD_M"])
            pad_y = min(pad_y, S["TOPDOWN_EXTRA_PAD_M"])
            size_x = span_x + 2 * pad_x
            size_y = span_y + 2 * pad_y
            size = max(size_x, size_y, S["TOPDOWN_SIZE_MIN"]) * S["TOPDOWN_ZOOM_FACTOR"]
            cx = 0.5 * (x_min + x_max)
            cy = 0.5 * (y_min + y_max)
            self.topdown_range = {"x": [cx - size / 2, cx + size / 2],
                                  "y": [cy - size / 2, cy + size / 2]}
        else:
            self.topdown_range = {"x": [0.0, 200.0], "y": [0.0, 200.0]}

        self.phantom_pos_all = []
        for _k in range(self.Td):
            _ph = None
            _bt = float('inf')
            for _n in NPC_NAMES:
                if self.npc_pos_d[_n][_k] is None:
                    continue
                _pp, _ld, _ep, _te = compute_phantom_ego_position(
                    self.ego_pos_d[_k], self.ego_vel_d[_k], self.ego_rpy_d[_k],
                    self.ego_size, self.ego_center,
                    self.npc_pos_d[_n][_k], self.npc_vel_d[_n][_k],
                    self.npc_size[_n], self.npc_center[_n], self.npc_rpy_d[_n][_k],
                    S)
                if _pp is not None and _te < _bt:
                    _ph, _bt = _pp, _te
            self.phantom_pos_all.append(_ph)

        self.decel_onset_k = None
        for _k in range(self.Td):
            _v_ego = np.linalg.norm(np.array(self.ego_vel_d[_k][:2]))
            if (_v_ego >= S["PHANTOM_MIN_SPEED"]
                    and np.isfinite(self.est_accel_lin_d[_k][0])
                    and self.est_accel_lin_d[_k][0] < S["DECEL_ONSET_THRESH"]):
                self.decel_onset_k = _k
                break

        self.decel_actual_pos = self.ego_pos_d[self.decel_onset_k] if self.decel_onset_k is not None else None
        self.decel_phantom_pos_onset = None
        if self.decel_onset_k is not None:
            for _k in range(self.decel_onset_k, -1, -1):
                if self.phantom_pos_all[_k] is not None:
                    self.decel_phantom_pos_onset = self.phantom_pos_all[_k]
                    break

        self.decel_predict_snapshot = []
        if self.decel_onset_k is not None and self.perception_entries:
            snap_t = self.ts_d[self.decel_onset_k]
            snap_idx = nearest_index(self.perception_ts, float(snap_t))
            snap_entry = self.perception_entries[snap_idx]
            for obj in snap_entry["objects"]:
                obj_id = obj.get("id", "unknown")
                for path in (obj.get("predict_paths", []) or []):
                    conf = float(path.get("confidence", 1.0))
                    alpha = (0.5 + 0.5 * max(0.0, min(1.0, conf))) * 0.75
                    color = predict_color_rgba(obj_id, self.perception_color_map, alpha)
                    pts = path.get("path", []) or []
                    xs, ys = [], []
                    for pt in pts[:S["PREDICT_MAX_STEPS"]]:
                        pos = pt.get("position", {})
                        x = pos.get("x"); y = pos.get("y")
                        if x is not None and y is not None:
                            xs.append(float(x)); ys.append(float(y))
                    if xs:
                        self.decel_predict_snapshot.append((xs, ys, color))

        zones0 = ego_zone_polygons(self.ego_pos_d[0], self.ego_rpy_d[0],
                                    self.ego_size, self.ego_center)
        self.base_zone_areas = {
            name: abs(polygon_area(ensure_ccw(zones0[name]))) for name in ZONE_ORDER}

        self.predict_paths_d = [None] * self.Td


        if _HAS_CPP_ACCEL and _cpp_batch(self, S):
            pass
        else:
            self.ego_verts_d = [None] * self.Td
            self.npc_verts_d = {n: [None] * self.Td for n in NPC_NAMES}
            self.est_verts_d = [None] * self.Td
            self.zones_d = [None] * self.Td
            self.zone_areas_d = [None] * self.Td
            self.ttc_d = [None] * self.Td
            self.ego_speed_d = [0.0] * self.Td
            for k in range(self.Td):
                self.ego_verts_d[k] = make_box_vertices_world(
                    self.ego_pos_d[k], self.ego_size, self.ego_center, self.ego_rpy_d[k])
                for _n in NPC_NAMES:
                    if self.npc_pos_d[_n][k] is not None and self.npc_rpy_d[_n][k] is not None:
                        self.npc_verts_d[_n][k] = make_box_vertices_world(
                            self.npc_pos_d[_n][k], self.npc_size[_n],
                            self.npc_center[_n], self.npc_rpy_d[_n][k])
                if self.est_pos_d[k] is not None and self.est_rpy_d[k] is not None:
                    self.est_verts_d[k] = make_box_vertices_world(
                        self.est_pos_d[k], self.ego_size, self.ego_center, self.est_rpy_d[k])
                zones_k = ego_zone_polygons(self.ego_pos_d[k], self.ego_rpy_d[k],
                                             self.ego_size, self.ego_center)
                self.zones_d[k] = zones_k
                vehicle_polys = ([footprint_from_verts_bottom(self.npc_verts_d[n][k]) for n in NPC_NAMES]
                                 + [footprint_from_verts_bottom(self.est_verts_d[k])])
                zone_areas = zone_areas_minus_boxes(zones_k, [p for p in vehicle_polys if p])
                self.zone_areas_d[k] = zone_areas
                self.ego_speed_d[k] = float(np.linalg.norm(np.array(self.ego_vel_d[k][:2])))
                ttc_k = {}
                for _n in NPC_NAMES:
                    if self.npc_pos_d[_n][k] is not None:
                        ttc_k[_n] = compute_ttc(
                            self.ego_pos_d[k], self.ego_vel_d[k], self.ego_size, self.ego_center, self.ego_rpy_d[k],
                            self.npc_pos_d[_n][k], self.npc_vel_d[_n][k],
                            self.npc_size[_n], self.npc_center[_n], self.npc_rpy_d[_n][k], S)
                self.ttc_d[k] = ttc_k


        self.hazard_events = []
        for k in range(self.Td):
            if self.perception_entries and self.perception_ts:
                pidx = nearest_index(self.perception_ts, float(self.ts_d[k]))
                entry = self.perception_entries[pidx]
                paths_k = []
                for obj in entry["objects"]:
                    obj_id = obj.get("id", "unknown")
                    for path in obj.get("predict_paths", []) or []:
                        conf = float(path.get("confidence", 1.0))
                        alpha = 0.5 + 0.5 * max(0.0, min(1.0, conf))
                        color = predict_color_rgba(obj_id, self.perception_color_map, alpha)
                        pts = path.get("path", []) or []
                        pxs, pys = [], []
                        for pt in pts[:S["PREDICT_MAX_STEPS"]]:
                            pos = pt.get("position", {})
                            x = pos.get("x"); y = pos.get("y")
                            if x is not None and y is not None:
                                pxs.append(float(x)); pys.append(float(y))
                        if pxs:
                            paths_k.append((pxs, pys, color))
                self.predict_paths_d[k] = paths_k
            else:
                self.predict_paths_d[k] = []

            steer_val = self.steer_d[k] if np.isfinite(self.steer_d[k]) else 0.0
            accel_val = float(self.est_accel_lin_d[k][0]) if np.isfinite(self.est_accel_lin_d[k][0]) else 0.0

            hazard_reasons = []
            zone_areas = self.zone_areas_d[k]
            def ratio(name, _za=zone_areas):
                if name in _za and self.base_zone_areas.get(name, 0) > 1e-6:
                    return _za[name] / self.base_zone_areas[name]
                return None

            if (r := ratio("V4")) is not None and r < 0.7 and steer_val > 0.05:
                hazard_reasons.append(f"V4={r:.2f}")
            if (r := ratio("V5")) is not None and r < 0.7 and steer_val < -0.05:
                hazard_reasons.append(f"V5={r:.2f}")
            if (r := ratio("V6")) is not None and r < 0.7 and (steer_val > 0.05 or accel_val > 0.1):
                hazard_reasons.append(f"V6={r:.2f}")
            if (r := ratio("V7")) is not None and r < 0.7 and (steer_val > 0.05 or accel_val > 0.1):
                hazard_reasons.append(f"V7={r:.2f}")
            if (r := ratio("V8")) is not None and r < 0.7 and accel_val > 0.1:
                hazard_reasons.append(f"V8={r:.2f}")
            if (r := ratio("V1")) is not None and r < 0.7 and steer_val > 0.05 and accel_val < -0.1:
                hazard_reasons.append(f"V1={r:.2f}")
            if (r := ratio("V2")) is not None and r < 0.7 and accel_val < -0.1:
                hazard_reasons.append(f"V2={r:.2f}")
            if (r := ratio("V3")) is not None and r < 0.7 and steer_val < -0.05 and accel_val < -0.1:
                hazard_reasons.append(f"V3={r:.2f}")

            if hazard_reasons:
                self.hazard_events.append(
                    f"t={self.ts_d[k]:.3f}s acc={accel_val:.2f} steer={steer_val:.2f} "
                    f"reasons: {', '.join(hazard_reasons)}")


_BG        = "#f0f0f0"
_BG_SEC    = "#e8e8e8"
_BG_PLOT   = "#ffffff"
_ACCENT    = "#d4d4d4"
_ACCENT_HV = "#c0c0c0"
_BORDER    = "#a0a0a0"
_TEXT      = "#000000"
_TEXT_DIM  = "#555555"
_TEXT_VAL  = "#000000"
_GRID_CLR  = "#d8d8d8"
_SPINE_CLR = "#808080"
_SLIDER_FG = "#4a7abc"
_SLIDER_BT = "#336699"
_MONO      = ("DejaVu Sans Mono", "monospace")
_FONT_SM   = 10
_FONT_MD   = 11
_FONT_LG   = 13
_BTN_H     = 26
_CORNER    = 2


def _style_btn(btn):
    btn.configure(
        fg_color=_ACCENT, hover_color=_ACCENT_HV,
        text_color=_TEXT, corner_radius=_CORNER, height=_BTN_H,
        border_width=1, border_color=_BORDER,
        font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM))
    return btn


def _style_axes(ax):
    ax.set_facecolor(_BG_PLOT)
    ax.tick_params(colors=_TEXT_DIM, labelsize=7,
                   direction="in", length=3, width=0.5)
    ax.xaxis.label.set_color(_TEXT_DIM)
    ax.yaxis.label.set_color(_TEXT_DIM)
    ax.title.set_color(_TEXT)
    for spine in ax.spines.values():
        spine.set_color(_SPINE_CLR)
        spine.set_linewidth(0.6)


class VisualizationApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("ADSight")
        self.geometry("1720x920")
        ctk.set_appearance_mode("light")

        self.configure(fg_color=_BG)

        self.settings = dict(DEFAULT_SETTINGS)
        self.scenario: ScenarioData | None = None
        self.current_frame = 0
        self.playing = False
        self._play_after_id = None

        self._view_xlim = None
        self._view_ylim = None
        self._pan_start = None

        self._topdown_artists = None
        self._accel_artists = None
        self._steer_artists = None

        self._watch_labels: dict[str, ctk.CTkLabel] = {}

        self._breakpoints: list[dict] = []

        self._build_ui()

    def _build_ui(self):
        toolbar = ctk.CTkFrame(self, height=30, fg_color=_BG_SEC, corner_radius=0,
                                border_width=1, border_color=_BORDER)
        toolbar.pack(fill="x")

        for text, cmd in [("File", self._select_files),
                          ("Batch", self._batch_run),
                          ("Gallery", self._open_gallery),
                          ("Config", self._open_settings),
                          ("Breakpoint", self._open_breakpoint_dialog),
                          ("Reset View", self._reset_view)]:
            b = ctk.CTkButton(toolbar, text=text, width=80, command=cmd)
            _style_btn(b)
            b.pack(side="left", padx=1, pady=2)

        sep = ctk.CTkFrame(toolbar, height=18, width=1, fg_color=_BORDER)
        sep.pack(side="left", padx=6, pady=6)

        self.show_decel_predict = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            toolbar, text="Decel Predict", variable=self.show_decel_predict,
            command=self._on_toggle_decel_predict,
            font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM),
            text_color=_TEXT, fg_color=_SLIDER_FG, hover_color=_ACCENT_HV,
            border_color=_BORDER, checkmark_color="#ffffff",
            corner_radius=_CORNER, border_width=1, height=20, width=20
        ).pack(side="left", padx=(0, 6), pady=2)

        sep2 = ctk.CTkFrame(toolbar, height=18, width=1, fg_color=_BORDER)
        sep2.pack(side="left", padx=6, pady=6)

        self.file_label = ctk.CTkLabel(
            toolbar, text="No file loaded", anchor="w",
            text_color=_TEXT_DIM,
            font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM))
        self.file_label.pack(side="left", padx=6, fill="x", expand=True)

        self.scenario_menu_var = ctk.StringVar(value="")
        self.scenario_menu = ctk.CTkOptionMenu(
            toolbar, variable=self.scenario_menu_var,
            values=[""], command=self._on_scenario_select, width=260,
            fg_color="#ffffff", button_color=_ACCENT,
            button_hover_color=_ACCENT_HV, text_color=_TEXT,
            dropdown_fg_color="#ffffff", dropdown_text_color=_TEXT,
            dropdown_hover_color="#d0d8e0", corner_radius=_CORNER,
            font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM))
        self.scenario_menu.pack(side="right", padx=4, pady=2)

        main_frame = ctk.CTkFrame(self, fg_color=_BG, corner_radius=0)
        main_frame.pack(fill="both", expand=True, padx=0, pady=0)

        plot_frame = ctk.CTkFrame(main_frame, fg_color=_BG, corner_radius=0)
        plot_frame.pack(side="left", fill="both", expand=True)

        self.fig = plt.Figure(figsize=(15, 7.5), facecolor="#f0f0f0")
        self.fig.subplots_adjust(left=0.04, right=0.98, top=0.94, bottom=0.06,
                                  hspace=0.32, wspace=0.22)
        gs = self.fig.add_gridspec(2, 2, width_ratios=[2.2, 1])
        self.ax_topdown = self.fig.add_subplot(gs[:, 0])
        self.ax_accel = self.fig.add_subplot(gs[0, 1])
        self.ax_steer = self.fig.add_subplot(gs[1, 1])

        for ax in [self.ax_topdown, self.ax_accel, self.ax_steer]:
            _style_axes(ax)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self._build_watch_panel(main_frame)

        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)

        transport = ctk.CTkFrame(self, height=30, fg_color=_BG_SEC, corner_radius=0,
                                  border_width=1, border_color=_BORDER)
        transport.pack(fill="x")

        btn_frame = ctk.CTkFrame(transport, fg_color="transparent")
        btn_frame.pack(side="left", padx=4, pady=2)

        self.btn_prev = ctk.CTkButton(btn_frame, text="|<", width=32,
                                       command=self._prev_frame)
        _style_btn(self.btn_prev)
        self.btn_prev.pack(side="left", padx=1)

        self.btn_play = ctk.CTkButton(btn_frame, text="Play", width=50,
                                       command=self._toggle_play)
        _style_btn(self.btn_play)
        self.btn_play.pack(side="left", padx=1)

        self.btn_next = ctk.CTkButton(btn_frame, text=">|", width=32,
                                       command=self._next_frame)
        _style_btn(self.btn_next)
        self.btn_next.pack(side="left", padx=1)

        self.slider = ctk.CTkSlider(
            transport, from_=0, to=1, number_of_steps=1,
            command=self._on_slider, height=14,
            fg_color="#d0d0d0", progress_color=_SLIDER_FG,
            button_color=_SLIDER_BT, button_hover_color="#264d73",
            corner_radius=2, button_corner_radius=2, button_length=10)
        self.slider.pack(side="left", fill="x", expand=True, padx=8, pady=2)
        self.slider.set(0)

        self.frame_label = ctk.CTkLabel(
            transport, text="Frame: 0/0", width=160,
            text_color=_TEXT,
            font=ctk.CTkFont(family=_MONO[0], size=_FONT_MD))
        self.frame_label.pack(side="right", padx=8)

        status_bar = ctk.CTkFrame(self, height=20, fg_color=_BG_SEC, corner_radius=0,
                                   border_width=1, border_color=_BORDER)
        status_bar.pack(fill="x")
        self.info_label = ctk.CTkLabel(
            status_bar, text="", anchor="w", justify="left",
            text_color=_TEXT_DIM,
            font=ctk.CTkFont(family=_MONO[0], size=9))
        self.info_label.pack(fill="x", padx=6, pady=1)

        self._clear_plots()
        self._refresh_bp_list_display()
        self.loaded_scenarios: dict[str, ScenarioData] = {}

    _WATCH_VARIABLES = [
        ("timestamp", "s"),
        ("ego_speed", "m/s"),
        ("ego_speed_kmh", "km/h"),
        ("ego_accel_est", "m/s²"),
        ("ego_accel_cmd", "m/s²"),
        ("ego_steer", "rad"),
        ("ego_yaw", "deg"),
        ("ego_x", "m"),
        ("ego_y", "m"),
        ("ttc_npc1", "s"),
        ("ttc_npc2", "s"),
        ("ttc_npc3", "s"),
    ]

    _WATCH_THRESHOLDS = {
        "ego_accel_est": [(-3.0, "#cc0000"), (-1.5, "#cc8800")],
        "ego_accel_cmd": [(-3.0, "#cc0000"), (-1.5, "#cc8800")],
        "ttc_npc1": [(2.0, "#cc0000"), (5.0, "#cc8800")],
        "ttc_npc2": [(2.0, "#cc0000"), (5.0, "#cc8800")],
        "ttc_npc3": [(2.0, "#cc0000"), (5.0, "#cc8800")],
    }

    def _build_watch_panel(self, parent):
        watch_frame = ctk.CTkFrame(parent, width=220, fg_color=_BG_SEC, corner_radius=0,
                                    border_width=1, border_color=_BORDER)
        watch_frame.pack(side="right", fill="y", padx=0, pady=0)
        watch_frame.pack_propagate(False)

        header = ctk.CTkLabel(watch_frame, text="Watch", anchor="w",
                               text_color=_TEXT,
                               font=ctk.CTkFont(family=_MONO[0], size=_FONT_MD, weight="bold"))
        header.pack(fill="x", padx=6, pady=(4, 2))

        sep = ctk.CTkFrame(watch_frame, height=1, fg_color=_BORDER)
        sep.pack(fill="x", padx=4, pady=2)

        scroll = ctk.CTkScrollableFrame(watch_frame, fg_color=_BG_SEC, corner_radius=0,
                                         border_width=0)
        scroll.pack(fill="both", expand=True, padx=2, pady=2)

        self._watch_labels = {}
        for var_name, unit in self._WATCH_VARIABLES:
            row = ctk.CTkFrame(scroll, fg_color="transparent", height=20)
            row.pack(fill="x", pady=0)
            row.pack_propagate(False)

            ctk.CTkLabel(row, text=var_name, anchor="w", width=120,
                         text_color=_TEXT_DIM,
                         font=ctk.CTkFont(family=_MONO[0], size=9)).pack(side="left", padx=(4, 0))

            val_label = ctk.CTkLabel(row, text="--", anchor="e", width=90,
                                      text_color=_TEXT,
                                      font=ctk.CTkFont(family=_MONO[0], size=9))
            val_label.pack(side="right", padx=(0, 4))
            self._watch_labels[var_name] = val_label

        sep2 = ctk.CTkFrame(watch_frame, height=1, fg_color=_BORDER)
        sep2.pack(fill="x", padx=4, pady=2)

        bp_header = ctk.CTkLabel(watch_frame, text="Breakpoints", anchor="w",
                                  text_color=_TEXT,
                                  font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM, weight="bold"))
        bp_header.pack(fill="x", padx=6, pady=(2, 1))

        self._bp_list_frame = ctk.CTkScrollableFrame(watch_frame, fg_color=_BG_SEC,
                                                       corner_radius=0, border_width=0,
                                                       height=120)
        self._bp_list_frame.pack(fill="x", padx=2, pady=(0, 4))

        self._bp_status_label = ctk.CTkLabel(watch_frame, text="", anchor="w",
                                              text_color="#cc0000",
                                              font=ctk.CTkFont(family=_MONO[0], size=9))
        self._bp_status_label.pack(fill="x", padx=6, pady=(0, 4))

    def _get_watch_values(self, sc, k) -> dict[str, float]:
        if not sc or k < 0 or k >= sc.Td:
            return {}
        vals = {}
        vals["timestamp"] = sc.ts_d[k]
        vals["ego_speed"] = sc.ego_speed_d[k]
        vals["ego_speed_kmh"] = sc.ego_speed_d[k] * 3.6
        vals["ego_accel_est"] = float(sc.est_accel_lin_d[k][0])
        vals["ego_accel_cmd"] = sc.accel_d[k]
        vals["ego_steer"] = sc.steer_d[k]
        vals["ego_yaw"] = sc.ego_rpy_d[k][2]
        vals["ego_x"] = sc.ego_pos_d[k][0]
        vals["ego_y"] = sc.ego_pos_d[k][1]

        ttc_k = sc.ttc_d[k] if sc.ttc_d[k] else {}
        for npc in NPC_NAMES:
            key = f"ttc_{npc}"
            v = ttc_k.get(npc, float('inf'))
            vals[key] = v
        return vals

    def _update_watch_panel(self, sc, k):
        vals = self._get_watch_values(sc, k)
        for var_name, unit in self._WATCH_VARIABLES:
            label = self._watch_labels.get(var_name)
            if not label:
                continue
            v = vals.get(var_name, float('nan'))
            if not np.isfinite(v) or (var_name.startswith("ttc_") and v > 999):
                text = "N/A"
                color = _TEXT_DIM
            else:
                if var_name == "timestamp":
                    text = f"{v:.3f}"
                elif var_name in ("ego_x", "ego_y"):
                    text = f"{v:.2f}"
                elif var_name == "ego_yaw":
                    text = f"{v:.1f}"
                elif var_name == "ego_speed_kmh":
                    text = f"{v:.0f}"
                else:
                    text = f"{v:.3f}"
                text += f" {unit}"

                color = _TEXT
                thresholds = self._WATCH_THRESHOLDS.get(var_name)
                if thresholds:
                    for thresh, tcolor in thresholds:
                        if var_name.startswith("ttc_"):
                            if v <= thresh:
                                color = tcolor
                                break
                        else:
                            if v <= thresh:
                                color = tcolor
                                break

            label.configure(text=text, text_color=color)

    def _open_breakpoint_dialog(self):
        win = ctk.CTkToplevel(self)
        win.title("Conditional Breakpoints")
        win.geometry("520x420")
        win.configure(fg_color=_BG)
        win.transient(self)
        win.after(50, win.grab_set)

        bp_vars = [v for v, _ in self._WATCH_VARIABLES]
        bp_ops = ["<", "<=", ">", ">=", "=="]

        list_frame = ctk.CTkScrollableFrame(win, fg_color="#ffffff", corner_radius=_CORNER,
                                             border_width=1, border_color=_BORDER, height=200)
        list_frame.pack(fill="both", expand=True, padx=8, pady=(8, 4))

        bp_widgets = []

        def refresh_list():
            for w in list_frame.winfo_children():
                w.destroy()
            bp_widgets.clear()
            if not self._breakpoints:
                ctk.CTkLabel(list_frame, text="No breakpoints defined",
                             text_color=_TEXT_DIM,
                             font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM)).pack(pady=8)
                return
            for i, bp in enumerate(self._breakpoints):
                row = ctk.CTkFrame(list_frame, fg_color="transparent")
                row.pack(fill="x", pady=1)

                enabled_var = ctk.BooleanVar(value=bp["enabled"])

                def on_toggle(v=None, idx=i, var=enabled_var):
                    self._breakpoints[idx]["enabled"] = var.get()
                    _refresh_bp_panel()

                cb = ctk.CTkCheckBox(row, text="", variable=enabled_var,
                                      command=on_toggle,
                                      width=20, height=20,
                                      fg_color=_SLIDER_FG, hover_color=_ACCENT_HV,
                                      border_color=_BORDER, checkmark_color="#ffffff",
                                      corner_radius=_CORNER, border_width=1)
                cb.pack(side="left", padx=(2, 4))

                desc = f"{bp['variable']}  {bp['operator']}  {bp['value']}"
                ctk.CTkLabel(row, text=desc, anchor="w",
                             text_color=_TEXT,
                             font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM)).pack(
                    side="left", fill="x", expand=True)

                def do_delete(idx=i):
                    del self._breakpoints[idx]
                    refresh_list()
                    _refresh_bp_panel()

                del_btn = ctk.CTkButton(row, text="X", width=28, height=22,
                                         command=do_delete)
                _style_btn(del_btn)
                del_btn.pack(side="right", padx=2)

        refresh_list()

        add_frame = ctk.CTkFrame(win, fg_color=_BG_SEC, corner_radius=_CORNER,
                                  border_width=1, border_color=_BORDER)
        add_frame.pack(fill="x", padx=8, pady=4)

        ctk.CTkLabel(add_frame, text="Add breakpoint:", anchor="w",
                     text_color=_TEXT,
                     font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM)).pack(
            fill="x", padx=6, pady=(4, 2))

        input_row = ctk.CTkFrame(add_frame, fg_color="transparent")
        input_row.pack(fill="x", padx=6, pady=(0, 6))

        var_menu = ctk.CTkOptionMenu(input_row, values=bp_vars, width=140,
                                      fg_color="#ffffff", button_color=_ACCENT,
                                      button_hover_color=_ACCENT_HV, text_color=_TEXT,
                                      dropdown_fg_color="#ffffff", dropdown_text_color=_TEXT,
                                      dropdown_hover_color="#d0d8e0", corner_radius=_CORNER,
                                      font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM))
        var_menu.set(bp_vars[0])
        var_menu.pack(side="left", padx=(0, 4))

        op_menu = ctk.CTkOptionMenu(input_row, values=bp_ops, width=60,
                                     fg_color="#ffffff", button_color=_ACCENT,
                                     button_hover_color=_ACCENT_HV, text_color=_TEXT,
                                     dropdown_fg_color="#ffffff", dropdown_text_color=_TEXT,
                                     dropdown_hover_color="#d0d8e0", corner_radius=_CORNER,
                                     font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM))
        op_menu.set("<")
        op_menu.pack(side="left", padx=(0, 4))

        val_entry = ctk.CTkEntry(input_row, width=100, fg_color="#ffffff",
                                  border_color=_BORDER, text_color=_TEXT,
                                  corner_radius=_CORNER,
                                  font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM))
        val_entry.insert(0, "0.0")
        val_entry.pack(side="left", padx=(0, 4))

        def add_bp():
            try:
                value = float(val_entry.get().strip())
            except ValueError:
                return
            self._breakpoints.append({
                "variable": var_menu.get(),
                "operator": op_menu.get(),
                "value": value,
                "enabled": True,
            })
            refresh_list()
            _refresh_bp_panel()

        add_btn = ctk.CTkButton(input_row, text="Add", width=60, command=add_bp)
        _style_btn(add_btn)
        add_btn.pack(side="left")

        btn_row = ctk.CTkFrame(win, fg_color="transparent")
        btn_row.pack(fill="x", padx=8, pady=(0, 8))

        def clear_all():
            self._breakpoints.clear()
            refresh_list()
            _refresh_bp_panel()

        clear_btn = ctk.CTkButton(btn_row, text="Clear All", width=80, command=clear_all)
        _style_btn(clear_btn)
        clear_btn.pack(side="left", padx=4)

        close_btn = ctk.CTkButton(btn_row, text="Close", width=80,
                                   command=win.destroy)
        _style_btn(close_btn)
        close_btn.pack(side="right", padx=4)

        def _refresh_bp_panel():
            self._refresh_bp_list_display()

    def _refresh_bp_list_display(self):
        for w in self._bp_list_frame.winfo_children():
            w.destroy()
        if not self._breakpoints:
            ctk.CTkLabel(self._bp_list_frame, text="(none)",
                         text_color=_TEXT_DIM,
                         font=ctk.CTkFont(family=_MONO[0], size=8)).pack(pady=2)
            return
        for bp in self._breakpoints:
            state = "ON" if bp["enabled"] else "off"
            color = _TEXT if bp["enabled"] else _TEXT_DIM
            text = f"[{state}] {bp['variable']} {bp['operator']} {bp['value']}"
            ctk.CTkLabel(self._bp_list_frame, text=text, anchor="w",
                         text_color=color,
                         font=ctk.CTkFont(family=_MONO[0], size=8)).pack(
                fill="x", padx=2, pady=0)

    def _check_breakpoints(self, sc, k) -> str | None:
        if not self._breakpoints:
            return None
        vals = self._get_watch_values(sc, k)
        for bp in self._breakpoints:
            if not bp["enabled"]:
                continue
            v = vals.get(bp["variable"])
            if v is None or not np.isfinite(v):
                continue
            op = bp["operator"]
            threshold = bp["value"]
            hit = False
            if op == "<" and v < threshold:
                hit = True
            elif op == "<=" and v <= threshold:
                hit = True
            elif op == ">" and v > threshold:
                hit = True
            elif op == ">=" and v >= threshold:
                hit = True
            elif op == "==" and abs(v - threshold) < 1e-9:
                hit = True
            if hit:
                return f"BREAK: {bp['variable']} {op} {threshold} (val={v:.3f})"
        return None

    def _select_files(self):
        from tkinter import filedialog
        files = filedialog.askopenfilenames(
            title="Select JSON files",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialdir=str(Path(__file__).resolve().parent.parent / "data"))
        if not files:
            return
        self._load_files([Path(f) for f in files])

    def _load_files(self, paths: list[Path]):
        self.loaded_scenarios.clear()
        names = []
        for p in paths:
            sd = ScenarioData(p, self.settings)
            if sd.valid:
                self.loaded_scenarios[sd.name] = sd
                names.append(sd.name)

        if not names:
            self.file_label.configure(text="No valid files found")
            return

        self.file_label.configure(text=f"{len(names)} scenario(s) loaded")
        self.scenario_menu.configure(values=names)
        self.scenario_menu_var.set(names[0])
        self._on_scenario_select(names[0])

    def _on_scenario_select(self, name: str):
        if name not in self.loaded_scenarios:
            return
        self.scenario = self.loaded_scenarios[name]
        self.current_frame = 0
        self.playing = False
        self._view_xlim = None
        self._view_ylim = None
        self.btn_play.configure(text="Play")
        if self._play_after_id:
            self.after_cancel(self._play_after_id)
            self._play_after_id = None

        Td = self.scenario.Td
        self.slider.configure(to=max(1, Td - 1), number_of_steps=max(1, Td - 1))
        self.slider.set(0)
        self.frame_label.configure(text=f"Frame: 0/{Td - 1}")
        self._setup_topdown_static(self.scenario)
        self._setup_accel_static(self.scenario)
        self._setup_steer_static(self.scenario)
        self._draw_frame(0)

    def _batch_run(self):
        from tkinter import filedialog
        folder = filedialog.askdirectory(
            title="Select data folder",
            initialdir=str(Path(__file__).resolve().parent.parent / "data"))
        if not folder:
            return
        json_files = sorted(Path(folder).glob("*.json"))
        json_files = [p for p in json_files if self._has_gt(p)]
        if not json_files:
            self.file_label.configure(text="No valid JSON in folder")
            return
        self._load_files(json_files)

    @staticmethod
    def _has_gt(path: Path) -> bool:
        try:
            with open(path, "r", encoding="utf-8") as f:
                j = json.load(f)
            return "groundtruth_kinematic" in j
        except Exception:
            return False

    def _open_settings(self):
        win = ctk.CTkToplevel(self)
        win.title("Configuration")
        win.geometry("460x500")
        win.configure(fg_color=_BG)
        win.transient(self)
        win.after(50, win.grab_set)

        scroll = ctk.CTkScrollableFrame(win, fg_color="#ffffff", corner_radius=_CORNER,
                                          border_width=1, border_color=_BORDER)
        scroll.pack(fill="both", expand=True, padx=6, pady=6)

        entries = {}
        for key, val in self.settings.items():
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.pack(fill="x", pady=1)
            ctk.CTkLabel(row, text=key, width=220, anchor="w",
                         text_color=_TEXT,
                         font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM)).pack(side="left")
            e = ctk.CTkEntry(row, width=130, fg_color="#ffffff", border_color=_BORDER,
                             text_color=_TEXT, corner_radius=_CORNER,
                             font=ctk.CTkFont(family=_MONO[0], size=_FONT_SM))
            e.insert(0, str(val) if val is not None else "None")
            e.pack(side="right")
            entries[key] = e

        def apply_settings():
            for key, entry in entries.items():
                txt = entry.get().strip()
                if txt.lower() == "none":
                    self.settings[key] = None
                else:
                    try:
                        self.settings[key] = int(txt)
                    except ValueError:
                        try:
                            self.settings[key] = float(txt)
                        except ValueError:
                            pass
            win.destroy()
            if self.scenario:
                self.scenario = ScenarioData(self.scenario.json_path, self.settings)
                if self.scenario.valid:
                    self.loaded_scenarios[self.scenario.name] = self.scenario
                    self._on_scenario_select(self.scenario.name)

        b = ctk.CTkButton(win, text="Apply", command=apply_settings, width=100)
        _style_btn(b)
        b.pack(pady=6)

    def _toggle_play(self):
        if not self.scenario:
            return
        self.playing = not self.playing
        self.btn_play.configure(text="Stop" if self.playing else "Play")
        if self.playing:
            self._bp_status_label.configure(text="")
            self._play_step()

    def _play_step(self):
        if not self.playing or not self.scenario:
            return
        self.current_frame += 1
        if self.current_frame >= self.scenario.Td:
            self.current_frame = 0
        self.slider.set(self.current_frame)
        self.frame_label.configure(
            text=f"Frame: {self.current_frame}/{self.scenario.Td - 1}")
        self._draw_frame(self.current_frame)

        bp_hit = self._check_breakpoints(self.scenario, self.current_frame)
        if bp_hit:
            self.playing = False
            self.btn_play.configure(text="Play")
            self._bp_status_label.configure(text=bp_hit)
            return

        self._play_after_id = self.after(50, self._play_step)

    def _prev_frame(self):
        if not self.scenario:
            return
        self.current_frame = max(0, self.current_frame - 1)
        self.slider.set(self.current_frame)
        self.frame_label.configure(
            text=f"Frame: {self.current_frame}/{self.scenario.Td - 1}")
        self._draw_frame(self.current_frame)

    def _next_frame(self):
        if not self.scenario:
            return
        self.current_frame = min(self.scenario.Td - 1, self.current_frame + 1)
        self.slider.set(self.current_frame)
        self.frame_label.configure(
            text=f"Frame: {self.current_frame}/{self.scenario.Td - 1}")
        self._draw_frame(self.current_frame)

    def _on_slider(self, value):
        if not self.scenario:
            return
        frame = int(round(value))
        frame = max(0, min(self.scenario.Td - 1, frame))
        if frame == self.current_frame:
            return
        self.current_frame = frame
        self.frame_label.configure(
            text=f"Frame: {self.current_frame}/{self.scenario.Td - 1}")
        self._draw_frame(self.current_frame)

    def _is_topdown_event(self, event):
        return event.inaxes is self.ax_topdown and event.xdata is not None

    def _get_view_xlim(self):
        if self._view_xlim is not None:
            return self._view_xlim
        if self.scenario:
            return list(self.scenario.topdown_range["x"])
        return [0.0, 200.0]

    def _get_view_ylim(self):
        if self._view_ylim is not None:
            return self._view_ylim
        if self.scenario:
            return list(self.scenario.topdown_range["y"])
        return [0.0, 200.0]

    def _on_scroll(self, event):
        if not self._is_topdown_event(event):
            return
        factor = 0.8 if event.button == "up" else 1.25
        xlo, xhi = self._get_view_xlim()
        ylo, yhi = self._get_view_ylim()
        cx, cy = event.xdata, event.ydata
        self._view_xlim = [cx - (cx - xlo) * factor, cx + (xhi - cx) * factor]
        self._view_ylim = [cy - (cy - ylo) * factor, cy + (yhi - cy) * factor]
        self._draw_frame(self.current_frame)

    def _on_mouse_press(self, event):
        if not self._is_topdown_event(event):
            return
        if event.dblclick and event.button == 1:
            self._reset_view()
            return
        if event.button in (2, 3):
            self._pan_start = (event.xdata, event.ydata)

    def _on_mouse_release(self, event):
        self._pan_start = None

    def _on_mouse_move(self, event):
        if self._pan_start is None:
            return
        if not self._is_topdown_event(event):
            return
        dx = self._pan_start[0] - event.xdata
        dy = self._pan_start[1] - event.ydata
        xlo, xhi = self._get_view_xlim()
        ylo, yhi = self._get_view_ylim()
        self._view_xlim = [xlo + dx, xhi + dx]
        self._view_ylim = [ylo + dy, yhi + dy]
        self._draw_frame(self.current_frame)

    def _reset_view(self):
        self._view_xlim = None
        self._view_ylim = None
        if self.scenario:
            self._draw_frame(self.current_frame)

    def _on_toggle_decel_predict(self):
        if self.scenario:
            self._draw_frame(self.current_frame)

    def _open_gallery(self):
        GalleryWindow(self, self.settings)

    def _setup_topdown_static(self, sc):
        ax = self.ax_topdown
        ax.clear()
        _style_axes(ax)
        ax.set_aspect("equal")

        S = sc.settings
        xr = self._get_view_xlim()
        yr = self._get_view_ylim()
        ax.set_xlim(xr)
        ax.set_ylim(yr)

        td = {}


        td['title'] = ax.set_title("", color=_TEXT, fontsize=9,
                                    fontfamily=_MONO[0], loc="left")


        gs_step = S["GRID_STEP"]
        for gy in range(int(math.floor(yr[0] / gs_step)) * gs_step,
                        int(math.ceil(yr[1] / gs_step)) * gs_step + gs_step,
                        gs_step):
            ax.axhline(y=gy, color=_GRID_CLR, linewidth=0.4, zorder=0)
        for gx in range(int(math.floor(xr[0] / gs_step)) * gs_step,
                        int(math.ceil(xr[1] / gs_step)) * gs_step + gs_step,
                        gs_step):
            ax.axvline(x=gx, color=_GRID_CLR, linewidth=0.4, zorder=0)


        td['zone_polys'] = {}
        for name in ZONE_ORDER:
            p = MplPolygon([(0, 0)], closed=True,
                           facecolor=ZONE_FILL_COLOR,
                           edgecolor=ZONE_FILL_COLOR,
                           linewidth=0.8, zorder=1)
            ax.add_patch(p)
            td['zone_polys'][name] = p


        for pl in sc.planning_lines:
            ax.plot(pl["xs"], pl["ys"], color="cyan", linewidth=0.4,
                    alpha=0.5, linestyle="--", zorder=2)


        max_predict = 0
        for pp in sc.predict_paths_d:
            if pp:
                max_predict = max(max_predict, len(pp))
        td['predict_lines'] = []
        for _ in range(max_predict):
            ln, = ax.plot([], [], linewidth=1.0, linestyle=":",
                          marker=".", markersize=2, zorder=3)
            ln.set_visible(False)
            td['predict_lines'].append(ln)


        td['ego_trail'], = ax.plot([], [], color="dodgerblue",
                                    linewidth=S["LINE_WIDTH_2D"], zorder=4)
        td['npc_trails'] = {}
        for _n in NPC_NAMES:
            td['npc_trails'][_n], = ax.plot(
                [], [], color=NPC_COLORS[_n],
                linewidth=S["LINE_WIDTH_2D"], zorder=4)
        td['est_trail'], = ax.plot([], [], color="limegreen",
                                    linewidth=S["LINE_WIDTH_2D"], zorder=4)


        td['decel_snapshot_lines'] = []
        if sc.decel_predict_snapshot:
            for sxs, sys_, scolor in sc.decel_predict_snapshot:
                ln, = ax.plot(sxs, sys_, color=scolor, linewidth=0.5,
                              linestyle=":", marker="o", markersize=3,
                              markerfacecolor="none", markeredgecolor=scolor,
                              markeredgewidth=0.5, zorder=5)
                td['decel_snapshot_lines'].append(ln)


        td['ego_box'], = ax.plot([], [], color="dodgerblue",
                                  linewidth=1.5, zorder=6)
        td['npc_boxes'] = {}
        for _n in NPC_NAMES:
            td['npc_boxes'][_n], = ax.plot(
                [], [], color=NPC_COLORS[_n], linewidth=1.5, zorder=6)
        td['est_box'], = ax.plot([], [], color="limegreen",
                                  linewidth=1.5, zorder=6)


        td['ego_marker'], = ax.plot([], [], marker="s", color="dodgerblue",
                                     markersize=3, zorder=7, linestyle="None")
        td['npc_markers'] = {}
        for _n in NPC_NAMES:
            td['npc_markers'][_n], = ax.plot(
                [], [], marker="s", color=NPC_COLORS[_n],
                markersize=3, zorder=7, linestyle="None")
        td['est_marker'], = ax.plot([], [], marker="s", color="limegreen",
                                     markersize=3, zorder=7, linestyle="None")


        td['phantom'], = ax.plot([], [], marker="D", color="orange",
                                  markersize=7, markeredgecolor="darkorange",
                                  markeredgewidth=1.5, zorder=8, linestyle="None")
        td['phantom'].set_visible(False)


        td['decel_actual_marker'], = ax.plot(
            [], [], marker="*", color="cyan", markersize=12,
            markeredgecolor="blue", markeredgewidth=1, zorder=8, linestyle="None")
        td['decel_actual_marker'].set_visible(False)
        td['decel_phantom_marker'], = ax.plot(
            [], [], marker="*", color="orange", markersize=12,
            markeredgecolor="darkorange", markeredgewidth=1, zorder=8,
            linestyle="None")
        td['decel_phantom_marker'].set_visible(False)
        td['decel_dist_line'], = ax.plot(
            [], [], color="#888888", linewidth=0.8, linestyle="--", zorder=8)
        td['decel_dist_line'].set_visible(False)
        td['decel_dist_text'] = ax.text(
            0, 0, "", fontsize=8, color=_TEXT, fontfamily=_MONO[0],
            ha="center", va="bottom",
            bbox=dict(boxstyle="square,pad=0.2", facecolor="#ffffff",
                      edgecolor=_BORDER, alpha=0.85, linewidth=0.5),
            zorder=10)
        td['decel_dist_text'].set_visible(False)


        td['ttc_text'] = ax.text(
            0.02, 0.98, "", transform=ax.transAxes,
            fontsize=7, color=_TEXT_VAL, verticalalignment="top",
            fontfamily=_MONO[0],
            bbox=dict(boxstyle="square,pad=0.3", facecolor=_BG_SEC,
                      edgecolor=_BORDER, alpha=0.92, linewidth=0.5),
            zorder=10)


        td['za_text'] = ax.text(
            0.98, 0.98, "", transform=ax.transAxes,
            fontsize=6, color=_TEXT_DIM, verticalalignment="top",
            horizontalalignment="right", fontfamily=_MONO[0],
            bbox=dict(boxstyle="square,pad=0.3", facecolor=_BG_SEC,
                      edgecolor=_BORDER, alpha=0.92, linewidth=0.5),
            zorder=10)

        self._topdown_artists = td

    def _setup_accel_static(self, sc):
        ax2 = self.ax_accel
        ax2.clear()
        _style_axes(ax2)
        ax2.set_xlim(-6, 6)
        ax2.set_ylim(-6, 6)
        ax2.axhline(y=0, color=_GRID_CLR, linewidth=0.5, linestyle="--")
        sx, sy = sc.ego_size[0] * (1.0 / 3.0), sc.ego_size[1]
        hx, hy = sx / 2.0, sy / 2.0
        rect = plt.Rectangle((-hx, -hy), sx, sy, fill=False,
                               edgecolor="dodgerblue", linewidth=1.5)
        ax2.add_patch(rect)
        title = ax2.set_title("Acceleration", color=_TEXT, fontsize=9,
                               fontfamily=_MONO[0], loc="left")
        arrow_ann = ax2.annotate("", xy=(0, 0), xytext=(0, 0),
                                  arrowprops=dict(arrowstyle="->", color="dodgerblue", lw=2.5))
        arrow_ann.set_visible(False)
        hline = ax2.axhline(y=0, color=_BORDER, linewidth=0.4, linestyle=":")
        hline.set_visible(False)
        val_text = ax2.text(-5.5, 0, "", fontsize=8, color=_TEXT_VAL,
                             verticalalignment="center", fontfamily=_MONO[0])
        cmd_text = ax2.text(0.95, 0.95, "", transform=ax2.transAxes, fontsize=8,
                             color=_TEXT_DIM, fontfamily=_MONO[0],
                             verticalalignment="top", horizontalalignment="right")
        self._accel_artists = {
            "title": title, "arrow": arrow_ann, "hline": hline,
            "val_text": val_text, "cmd_text": cmd_text,
        }

    def _setup_steer_static(self, sc):
        ax3 = self.ax_steer
        ax3.clear()
        _style_axes(ax3)
        ax3.set_aspect("equal")
        ax3.set_xlim(-1.2, 1.2)
        ax3.set_ylim(-1.2, 1.2)
        ax3.axis("off")
        dial_theta = np.linspace(-3.0 * math.pi / 4.0, 3.0 * math.pi / 4.0, 100)
        dial_r = 0.6
        dial_x = dial_r * np.sin(dial_theta)
        dial_y = dial_r * np.cos(dial_theta)
        ax3.plot(dial_x, dial_y, color=_TEXT_DIM, linewidth=1.5)
        tick_vals = np.linspace(-sc.s_abs, sc.s_abs, 5)
        label_r = dial_r + 0.15
        for v in tick_vals:
            theta_tick = steering_to_angle(v, sc.s_abs)
            tx = label_r * math.sin(theta_tick)
            ty = label_r * math.cos(theta_tick)
            ax3.text(tx, ty, f"{v:.2f}", fontsize=7, color=_TEXT_DIM,
                     ha="center", va="center", fontfamily=_MONO[0])
            t_inner = (dial_r - 0.05) * math.sin(theta_tick)
            t_outer = dial_r * math.sin(theta_tick)
            ax3.plot([t_inner, t_outer],
                     [(dial_r - 0.05) * math.cos(theta_tick), dial_r * math.cos(theta_tick)],
                     color=_TEXT_DIM, linewidth=1)
        title = ax3.set_title("Steering", color=_TEXT, fontsize=9,
                               fontfamily=_MONO[0], loc="left")
        needle_line, = ax3.plot([0, 0], [0, 0], color="red", linewidth=2.5)
        needle_dot, = ax3.plot(0, 0, marker="o", color="red", markersize=4)
        val_text = ax3.text(0, -0.95, "", fontsize=9, color=_TEXT_VAL,
                             fontfamily=_MONO[0], ha="center", va="center")
        self._steer_artists = {
            "title": title, "needle_line": needle_line,
            "needle_dot": needle_dot, "val_text": val_text,
        }

    def _clear_plots(self):
        self._topdown_artists = None
        self._accel_artists = None
        self._steer_artists = None
        for ax in [self.ax_topdown, self.ax_accel, self.ax_steer]:
            ax.clear()
            _style_axes(ax)
        self.ax_topdown.set_title("Top-down View", color=_TEXT_DIM, fontsize=9,
                                   fontfamily=_MONO[0], loc="left")
        self.ax_accel.set_title("Acceleration", color=_TEXT_DIM, fontsize=9,
                                 fontfamily=_MONO[0], loc="left")
        self.ax_steer.set_title("Steering", color=_TEXT_DIM, fontsize=9,
                                  fontfamily=_MONO[0], loc="left")
        self.canvas.draw_idle()

    def _draw_frame(self, k):
        sc = self.scenario
        if not sc or k < 0 or k >= sc.Td:
            return

        td = self._topdown_artists
        S = sc.settings
        TRAIL_LEN = S["TRAIL_LEN"]
        s_idx = 0 if TRAIL_LEN is None else max(0, k - TRAIL_LEN + 1)


        ax = self.ax_topdown
        ax.set_xlim(self._get_view_xlim())
        ax.set_ylim(self._get_view_ylim())


        td['title'].set_text(
            f"Top-down  t={sc.ts_d[k]:.3f}s  [{sc.name}]")


        zones_k = sc.zones_d[k]
        zone_areas = sc.zone_areas_d[k]
        for name in ZONE_ORDER:
            poly_artist = td['zone_polys'][name]
            poly = zones_k[name]
            poly_artist.set_xy([(p[0], p[1]) for p in poly])
            fc = ZONE_FILL_COLOR
            ec = ZONE_FILL_COLOR
            area = zone_areas.get(name, 0)
            base = sc.base_zone_areas.get(name, 0)
            if base > 1e-6:
                ratio = area / base
                if ratio < 0.7:
                    fc, ec = area_to_color(ratio / 0.7)
            poly_artist.set_facecolor(fc)
            poly_artist.set_edgecolor(ec)


        paths = sc.predict_paths_d[k] or []
        for j, ln in enumerate(td['predict_lines']):
            if j < len(paths):
                pxs, pys, color = paths[j]
                ln.set_data(pxs, pys)
                ln.set_color(color)
                ln.set_visible(True)
            else:
                if ln.get_visible():
                    ln.set_data([], [])
                    ln.set_visible(False)


        def slice_none(arr):
            return [v for v in arr[s_idx:k + 1] if v is not None]

        td['ego_trail'].set_data(sc.ego_xd[s_idx:k + 1],
                                 sc.ego_yd[s_idx:k + 1])
        for _n in NPC_NAMES:
            td['npc_trails'][_n].set_data(slice_none(sc.npc_xd[_n]),
                                          slice_none(sc.npc_yd[_n]))
        td['est_trail'].set_data(slice_none(sc.est_xd),
                                 slice_none(sc.est_yd))


        show_snap = bool(sc.decel_predict_snapshot
                         and self.show_decel_predict.get())
        for ln in td['decel_snapshot_lines']:
            ln.set_visible(show_snap)


        _BOX_IDX = [0, 2, 6, 4, 0]

        def _box_xy(verts):
            if verts is None:
                return [], []
            return ([verts[i, 0] for i in _BOX_IDX],
                    [verts[i, 1] for i in _BOX_IDX])

        td['ego_box'].set_data(*_box_xy(sc.ego_verts_d[k]))
        for _n in NPC_NAMES:
            td['npc_boxes'][_n].set_data(*_box_xy(sc.npc_verts_d[_n][k]))
        td['est_box'].set_data(*_box_xy(sc.est_verts_d[k]))


        def _marker_xy(pos):
            if pos is None:
                return [], []
            return [pos[0]], [pos[1]]

        td['ego_marker'].set_data(*_marker_xy(sc.ego_pos_d[k]))
        for _n in NPC_NAMES:
            td['npc_markers'][_n].set_data(*_marker_xy(sc.npc_pos_d[_n][k]))
        td['est_marker'].set_data(*_marker_xy(sc.est_pos_d[k]))


        ph = sc.phantom_pos_all[k]
        if ph:
            td['phantom'].set_data([ph[0]], [ph[1]])
            td['phantom'].set_visible(True)
        else:
            td['phantom'].set_visible(False)


        show_decel = sc.decel_onset_k is not None and k >= sc.decel_onset_k
        if show_decel and sc.decel_actual_pos:
            td['decel_actual_marker'].set_data(
                [sc.decel_actual_pos[0]], [sc.decel_actual_pos[1]])
            td['decel_actual_marker'].set_visible(True)
        else:
            td['decel_actual_marker'].set_visible(False)

        if show_decel and sc.decel_phantom_pos_onset:
            td['decel_phantom_marker'].set_data(
                [sc.decel_phantom_pos_onset[0]],
                [sc.decel_phantom_pos_onset[1]])
            td['decel_phantom_marker'].set_visible(True)
        else:
            td['decel_phantom_marker'].set_visible(False)

        if show_decel and sc.decel_actual_pos and sc.decel_phantom_pos_onset:
            dx = sc.decel_actual_pos[0] - sc.decel_phantom_pos_onset[0]
            dy = sc.decel_actual_pos[1] - sc.decel_phantom_pos_onset[1]
            dist_m = math.sqrt(dx * dx + dy * dy)
            mid_x = (sc.decel_actual_pos[0]
                      + sc.decel_phantom_pos_onset[0]) / 2.0
            mid_y = (sc.decel_actual_pos[1]
                      + sc.decel_phantom_pos_onset[1]) / 2.0
            td['decel_dist_line'].set_data(
                [sc.decel_actual_pos[0], sc.decel_phantom_pos_onset[0]],
                [sc.decel_actual_pos[1], sc.decel_phantom_pos_onset[1]])
            td['decel_dist_line'].set_visible(True)
            td['decel_dist_text'].set_position((mid_x, mid_y))
            td['decel_dist_text'].set_text(f"{dist_m:.2f} m")
            td['decel_dist_text'].set_visible(True)
        else:
            td['decel_dist_line'].set_visible(False)
            td['decel_dist_text'].set_visible(False)


        ttc_values = sc.ttc_d[k]
        ego_speed = sc.ego_speed_d[k]
        ttc_text = f"ego: {ego_speed:.1f} m/s ({ego_speed * 3.6:.0f} km/h)\n"
        for _n, val in ttc_values.items():
            if val == float('inf') or val > 999:
                ttc_text += f"{_n}: N/A\n"
            else:
                ttc_text += f"{_n}: {val:.2f}s\n"
        td['ttc_text'].set_text(ttc_text.strip())


        td['za_text'].set_text(
            "\n".join(f"{n}: {zone_areas.get(n, 0):.1f}"
                      for n in ZONE_ORDER))

        if self._accel_artists:
            a = self._accel_artists
            est_ax = sc.est_accel_lin_d[k][0]
            cmd_ax = sc.accel_d[k]
            a["title"].set_text(f"Acceleration  t={sc.ts_d[k]:.3f}s")
            if np.isfinite(est_ax):
                a["arrow"].xy = (0, est_ax)
                a["arrow"].set_visible(True)
                a["hline"].set_ydata([est_ax, est_ax])
                a["hline"].set_visible(True)
                a["val_text"].set_position((-5.5, est_ax))
                a["val_text"].set_text(f"{est_ax:.2f}")
            else:
                a["arrow"].set_visible(False)
                a["hline"].set_visible(False)
                a["val_text"].set_text("")
            cmd_str = f"{cmd_ax:.2f}" if np.isfinite(cmd_ax) else "--"
            a["cmd_text"].set_text(f"cmd: {cmd_str} m/s^2")

        if self._steer_artists:
            s = self._steer_artists
            s["title"].set_text(f"Steering  t={sc.ts_d[k]:.3f}s")
            needle_r = 0.9
            steer_val = sc.steer_d[k] if np.isfinite(sc.steer_d[k]) else 0.0
            theta = steering_to_angle(steer_val, sc.s_abs)
            nx = needle_r * math.sin(theta)
            ny = needle_r * math.cos(theta)
            s["needle_line"].set_data([0, nx], [0, ny])
            s["val_text"].set_text(f"{steer_val:.3f} rad")

        hazard_text = ""
        if sc.hazard_events:
            recent = [h for h in sc.hazard_events
                      if float(h.split("s")[0].split("=")[1]) <= sc.ts_d[k]]
            if recent:
                hazard_text = f"  |  Hazard: {recent[-1]}"
        self.info_label.configure(
            text=f"Scenario: {sc.name}  |  Frames: {sc.Td}  |  "
                 f"KEEP_EVERY: {S['KEEP_EVERY']}{hazard_text}")

        self._update_watch_panel(sc, k)

        self.canvas.draw_idle()


class GalleryWindow(ctk.CTkToplevel):

    def __init__(self, master, settings: dict):
        super().__init__(master)
        self.title("Gallery - Top-down View")
        self.geometry("1600x900")
        self.configure(fg_color=_BG)

        self.settings = settings
        self.scenarios: list[ScenarioData] = []
        self.current_frame = 0
        self.playing = False
        self._play_after_id = None
        self._max_frames = 0

        self._build_ui()
        self.after(300, self._initial_select)

    def _build_ui(self):
        self._toolbar = ctk.CTkFrame(self, height=30, fg_color=_BG_SEC,
                                      corner_radius=0, border_width=1,
                                      border_color=_BORDER)
        toolbar = self._toolbar
        toolbar.pack(fill="x")

        b = ctk.CTkButton(toolbar, text="Folder", width=80,
                           command=self._select_folder)
        _style_btn(b)
        b.pack(side="left", padx=1, pady=2)

        btn_frame = ctk.CTkFrame(toolbar, fg_color="transparent")
        btn_frame.pack(side="left", padx=6, pady=2)

        for text, cmd in [("|<", self._prev_frame),
                          ("Play", self._toggle_play),
                          (">|", self._next_frame)]:
            bt = ctk.CTkButton(btn_frame, text=text,
                               width=32 if len(text) <= 2 else 50,
                               command=cmd)
            _style_btn(bt)
            if text == "Play":
                self.btn_play = bt
            bt.pack(side="left", padx=1)

        self.slider = ctk.CTkSlider(
            toolbar, from_=0, to=1, number_of_steps=1,
            command=self._on_slider, height=14,
            fg_color="#d0d0d0", progress_color=_SLIDER_FG,
            button_color=_SLIDER_BT, button_hover_color="#264d73",
            corner_radius=2, button_corner_radius=2, button_length=10)
        self.slider.pack(side="left", fill="x", expand=True, padx=8, pady=2)
        self.slider.set(0)

        self.frame_label = ctk.CTkLabel(
            toolbar, text="Frame: 0/0", width=150,
            text_color=_TEXT,
            font=ctk.CTkFont(family=_MONO[0], size=_FONT_MD))
        self.frame_label.pack(side="right", padx=8)


        import tkinter as tk
        scroll_outer = ctk.CTkFrame(self, fg_color=_BG, corner_radius=0)
        scroll_outer.pack(fill="both", expand=True)
        self._scroll_canvas = tk.Canvas(scroll_outer, bg="#f0f0f0",
                                         highlightthickness=0)
        self._scroll_vbar = tk.Scrollbar(scroll_outer, orient="vertical",
                                          command=self._scroll_canvas.yview)
        self._scroll_canvas.configure(yscrollcommand=self._scroll_vbar.set)
        self._scroll_vbar.pack(side="right", fill="y")
        self._scroll_canvas.pack(side="left", fill="both", expand=True)

        self.gallery_frame = tk.Frame(self._scroll_canvas, bg="#f0f0f0")
        self._scroll_window_id = self._scroll_canvas.create_window(
            (0, 0), window=self.gallery_frame, anchor="nw")

        self.gallery_frame.bind(
            "<Configure>",
            lambda e: self._scroll_canvas.configure(
                scrollregion=self._scroll_canvas.bbox("all")))
        self._scroll_canvas.bind(
            "<Configure>", self._on_scroll_canvas_resize)

        self._scroll_canvas.bind_all(
            "<MouseWheel>",
            lambda e: self._scroll_canvas.yview_scroll(
                -1 * (e.delta // 120), "units"))
        self._scroll_canvas.bind_all(
            "<Button-4>",
            lambda e: self._scroll_canvas.yview_scroll(-3, "units"))
        self._scroll_canvas.bind_all(
            "<Button-5>",
            lambda e: self._scroll_canvas.yview_scroll(3, "units"))

        self.fig = None
        self.canvas = None
        self.axes = []

    def _on_scroll_canvas_resize(self, event):
        self._scroll_canvas.itemconfigure(self._scroll_window_id,
                                           width=event.width)

    def _is_alive(self):
        try:
            return self.winfo_exists()
        except Exception:
            return False

    def _initial_select(self):
        if self._is_alive():
            self._select_folder()

    def _select_folder(self):
        if not self._is_alive():
            return
        from tkinter import filedialog
        folder = filedialog.askdirectory(
            title="Select data folder for gallery",
            initialdir=str(Path(__file__).resolve().parent.parent / "data"))
        if not folder or not self._is_alive():
            return
        json_files = sorted(Path(folder).glob("*.json"))
        json_files = [p for p in json_files if self._has_gt(p)]
        if not json_files:
            return

        self.scenarios = []
        for p in json_files:
            try:
                sd = ScenarioData(p, self.settings)
                if sd.valid:
                    self.scenarios.append(sd)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                print(f"[Gallery] ERROR loading {p.name}: {exc}")

        if not self.scenarios or not self._is_alive():
            return

        self._max_frames = max(sc.Td for sc in self.scenarios)
        self.current_frame = 0

        self.slider.destroy()
        self.slider = ctk.CTkSlider(
            self._toolbar, from_=0,
            to=max(1, self._max_frames - 1),
            number_of_steps=max(1, self._max_frames - 1),
            command=self._on_slider, height=14,
            fg_color="#d0d0d0", progress_color=_SLIDER_FG,
            button_color=_SLIDER_BT, button_hover_color="#264d73",
            corner_radius=2, button_corner_radius=2, button_length=10)
        self.slider.pack(side="left", fill="x", expand=True, padx=8, pady=2)
        self.slider.set(0)
        self.frame_label.configure(
            text=f"Frame: 0/{self._max_frames - 1}")

        self._create_gallery_figure()
        self._draw_all(0)

    @staticmethod
    def _has_gt(path: Path) -> bool:
        try:
            with open(path, "r", encoding="utf-8") as f:
                j = json.load(f)
            return "groundtruth_kinematic" in j
        except Exception:
            return False

    def _create_gallery_figure(self):
        if self.canvas:
            self.canvas.get_tk_widget().destroy()

        n = len(self.scenarios)
        cols = min(3, n)
        rows = math.ceil(n / cols)


        try:
            win_w = self._scroll_canvas.winfo_width()
            if win_w < 100:
                win_w = 1600
        except Exception:
            win_w = 1600
        dpi = 100
        cell_w_in = (win_w / dpi) / 3
        cell_h_in = cell_w_in * 0.82
        fig_w = cell_w_in * cols
        fig_h = cell_h_in * rows

        self.fig = plt.Figure(figsize=(fig_w, fig_h), dpi=dpi,
                              facecolor="#f0f0f0")
        self.fig.subplots_adjust(hspace=0.35, wspace=0.25)
        self.axes = []
        self._gallery_artists = []

        for i, sc in enumerate(self.scenarios):
            ax = self.fig.add_subplot(rows, cols, i + 1)
            _style_axes(ax)
            ax.set_aspect("equal")

            S = sc.settings
            xr = sc.topdown_range["x"]
            yr = sc.topdown_range["y"]
            ax.set_xlim(xr)
            ax.set_ylim(yr)

            arts = {}


            arts['title'] = ax.set_title("", color=_TEXT, fontsize=8,
                                          fontfamily=_MONO[0], loc="left")


            gs_step = S["GRID_STEP"]
            for gy in range(int(math.floor(yr[0] / gs_step)) * gs_step,
                            int(math.ceil(yr[1] / gs_step)) * gs_step + gs_step,
                            gs_step):
                ax.axhline(y=gy, color=_GRID_CLR, linewidth=0.4, zorder=0)
            for gx in range(int(math.floor(xr[0] / gs_step)) * gs_step,
                            int(math.ceil(xr[1] / gs_step)) * gs_step + gs_step,
                            gs_step):
                ax.axvline(x=gx, color=_GRID_CLR, linewidth=0.4, zorder=0)


            arts['ego_trail'], = ax.plot([], [], color="dodgerblue",
                                          linewidth=S["LINE_WIDTH_2D"], zorder=4)
            arts['npc_trails'] = {}
            for _n in NPC_NAMES:
                arts['npc_trails'][_n], = ax.plot(
                    [], [], color=NPC_COLORS[_n],
                    linewidth=S["LINE_WIDTH_2D"], zorder=4)
            arts['est_trail'], = ax.plot([], [], color="limegreen",
                                          linewidth=S["LINE_WIDTH_2D"], zorder=4)

            self.axes.append(ax)
            self._gallery_artists.append(arts)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.gallery_frame)
        fig_h_px = int(fig_h * dpi)
        self.canvas.get_tk_widget().configure(height=fig_h_px)
        self.canvas.get_tk_widget().pack(fill="x", anchor="n")

    def _draw_all(self, k):
        for i, sc in enumerate(self.scenarios):
            frame = min(k, sc.Td - 1)
            self._update_topdown(self._gallery_artists[i], sc, frame)
        self.canvas.draw_idle()

    @staticmethod
    def _update_topdown(arts, sc: ScenarioData, k: int):
        S = sc.settings
        TRAIL_LEN = S["TRAIL_LEN"]
        s_idx = 0 if TRAIL_LEN is None else max(0, k - TRAIL_LEN + 1)


        arts['title'].set_text(f"{sc.name}  t={sc.ts_d[k]:.3f}s")


        def slice_none(arr):
            return [v for v in arr[s_idx:k + 1] if v is not None]

        arts['ego_trail'].set_data(sc.ego_xd[s_idx:k + 1],
                                   sc.ego_yd[s_idx:k + 1])
        for _n in NPC_NAMES:
            arts['npc_trails'][_n].set_data(slice_none(sc.npc_xd[_n]),
                                            slice_none(sc.npc_yd[_n]))
        arts['est_trail'].set_data(slice_none(sc.est_xd),
                                   slice_none(sc.est_yd))

    def _toggle_play(self):
        if not self.scenarios or not self._is_alive():
            return
        self.playing = not self.playing
        self.btn_play.configure(text="Stop" if self.playing else "Play")
        if self.playing:
            self._play_step()

    def _play_step(self):
        if not self.playing or not self.scenarios or not self._is_alive():
            return
        self.current_frame += 1
        if self.current_frame >= self._max_frames:
            self.current_frame = 0
        self.slider.set(self.current_frame)
        self.frame_label.configure(text=f"Frame: {self.current_frame}/{self._max_frames - 1}")
        self._draw_all(self.current_frame)
        self._play_after_id = self.after(80, self._play_step)

    def _prev_frame(self):
        if not self.scenarios or not self._is_alive():
            return
        self.current_frame = max(0, self.current_frame - 1)
        self.slider.set(self.current_frame)
        self.frame_label.configure(text=f"Frame: {self.current_frame}/{self._max_frames - 1}")
        self._draw_all(self.current_frame)

    def _next_frame(self):
        if not self.scenarios or not self._is_alive():
            return
        self.current_frame = min(self._max_frames - 1, self.current_frame + 1)
        self.slider.set(self.current_frame)
        self.frame_label.configure(text=f"Frame: {self.current_frame}/{self._max_frames - 1}")
        self._draw_all(self.current_frame)

    def _on_slider(self, value):
        if not self.scenarios or not self._is_alive():
            return
        frame = int(round(value))
        frame = max(0, min(self._max_frames - 1, frame))
        if frame == self.current_frame:
            return
        self.current_frame = frame
        self.frame_label.configure(text=f"Frame: {self.current_frame}/{self._max_frames - 1}")
        self._draw_all(self.current_frame)

    def destroy(self):
        if self._play_after_id:
            self.after_cancel(self._play_after_id)
            self._play_after_id = None
        self.playing = False

        try:
            self._scroll_canvas.unbind_all("<MouseWheel>")
            self._scroll_canvas.unbind_all("<Button-4>")
            self._scroll_canvas.unbind_all("<Button-5>")
        except Exception:
            pass
        if self.fig:
            plt.close(self.fig)
        super().destroy()


def main():
    app = VisualizationApp()
    app.mainloop()


if __name__ == "__main__":
    main()
