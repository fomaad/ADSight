"""
Python wrapper for the C++ geometry_accel shared library.

Provides a drop-in replacement for the heavy per-frame loop in ScenarioData._load().
Falls back to pure-Python if the .so is not available.
"""

import ctypes
import numpy as np
from pathlib import Path

_LIB = None

def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    so_path = Path(__file__).parent / "libgeometry_accel.so"
    if not so_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.batch_process_frames.restype = None
        lib.batch_process_frames.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _LIB = lib
        return lib
    except OSError:
        return None


def _ptr(arr):
    """Get ctypes pointer from numpy array."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


ZONE_ORDER = ["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8"]
NPC_NAMES = ["npc1", "npc2", "npc3"]


def batch_process_frames(scenario_data, settings):
    """
    Replace the heavy Python loop (lines 650-688) with a single C++ call.

    Parameters
    ----------
    scenario_data : ScenarioData instance (partially loaded, up to line 649)
    settings : dict with TTC_CLOSING_SPEED_MIN etc.

    Returns
    -------
    True if C++ acceleration was used, False if library not available.
    Sets the following on scenario_data:
        ego_verts_d, npc_verts_d, est_verts_d, zones_d, zone_areas_d,
        ego_speed_d, ttc_d
    """
    lib = _load_lib()
    if lib is None:
        return False

    sd = scenario_data
    Td = sd.Td


    def pack_vec3_list(lst, default_nan=True):
        """Convert list of [x,y,z] or None to flat numpy array."""
        out = np.empty(Td * 3, dtype=np.float64)
        for i, v in enumerate(lst):
            if v is None:
                out[i*3:i*3+3] = np.nan
            else:
                out[i*3]   = float(v[0])
                out[i*3+1] = float(v[1])
                out[i*3+2] = float(v[2])
        return out

    ego_pos = pack_vec3_list(sd.ego_pos_d)
    ego_vel = pack_vec3_list(sd.ego_vel_d)
    ego_rpy = pack_vec3_list(sd.ego_rpy_d)
    ego_size = np.array(sd.ego_size, dtype=np.float64)
    ego_center = np.array(sd.ego_center, dtype=np.float64)

    est_pos = pack_vec3_list(sd.est_pos_d)
    est_rpy = pack_vec3_list(sd.est_rpy_d)


    npc_pos_flat = np.empty(3 * Td * 3, dtype=np.float64)
    npc_vel_flat = np.empty(3 * Td * 3, dtype=np.float64)
    npc_rpy_flat = np.empty(3 * Td * 3, dtype=np.float64)
    npc_size_flat = np.empty(9, dtype=np.float64)
    npc_center_flat = np.empty(9, dtype=np.float64)

    for ni, nname in enumerate(NPC_NAMES):
        npc_size_flat[ni*3:ni*3+3] = sd.npc_size[nname]
        npc_center_flat[ni*3:ni*3+3] = sd.npc_center[nname]
        for k in range(Td):
            off = ni * Td * 3 + k * 3
            p = sd.npc_pos_d[nname][k]
            v = sd.npc_vel_d[nname][k]
            r = sd.npc_rpy_d[nname][k]
            if p is None:
                npc_pos_flat[off:off+3] = np.nan
            else:
                npc_pos_flat[off]   = float(p[0])
                npc_pos_flat[off+1] = float(p[1])
                npc_pos_flat[off+2] = float(p[2])
            if v is None:
                npc_vel_flat[off:off+3] = np.nan
            else:
                npc_vel_flat[off]   = float(v[0])
                npc_vel_flat[off+1] = float(v[1])
                npc_vel_flat[off+2] = float(v[2])
            if r is None:
                npc_rpy_flat[off:off+3] = np.nan
            else:
                npc_rpy_flat[off]   = float(r[0])
                npc_rpy_flat[off+1] = float(r[1])
                npc_rpy_flat[off+2] = float(r[2])


    ego_verts_out = np.empty(Td * 8 * 3, dtype=np.float64)
    npc_verts_out = np.empty(3 * Td * 8 * 3, dtype=np.float64)
    est_verts_out = np.empty(Td * 8 * 3, dtype=np.float64)
    zones_out = np.empty(Td * 8 * 5 * 2, dtype=np.float64)
    zone_areas_out = np.empty(Td * 8, dtype=np.float64)
    ego_speed_out = np.empty(Td, dtype=np.float64)
    ttc_out = np.empty(Td * 3, dtype=np.float64)

    closing_speed_min = settings.get("TTC_CLOSING_SPEED_MIN", 0.1)


    lib.batch_process_frames(
        Td,
        _ptr(ego_pos), _ptr(ego_vel), _ptr(ego_rpy),
        _ptr(ego_size), _ptr(ego_center),
        _ptr(est_pos), _ptr(est_rpy),
        _ptr(npc_pos_flat), _ptr(npc_vel_flat), _ptr(npc_rpy_flat),
        _ptr(npc_size_flat), _ptr(npc_center_flat),
        closing_speed_min,
        _ptr(ego_verts_out), _ptr(npc_verts_out), _ptr(est_verts_out),
        _ptr(zones_out), _ptr(zone_areas_out), _ptr(ego_speed_out), _ptr(ttc_out),
    )


    sd.ego_verts_d = [None] * Td
    sd.npc_verts_d = {n: [None] * Td for n in NPC_NAMES}
    sd.est_verts_d = [None] * Td
    sd.zones_d = [None] * Td
    sd.zone_areas_d = [None] * Td
    sd.ego_speed_d = [0.0] * Td
    sd.ttc_d = [None] * Td

    ego_verts_3d = ego_verts_out.reshape(Td, 8, 3)
    npc_verts_3d = npc_verts_out.reshape(3, Td, 8, 3)
    est_verts_3d = est_verts_out.reshape(Td, 8, 3)
    zones_4d = zones_out.reshape(Td, 8, 5, 2)
    zone_areas_2d = zone_areas_out.reshape(Td, 8)
    ttc_2d = ttc_out.reshape(Td, 3)

    for k in range(Td):
        sd.ego_verts_d[k] = ego_verts_3d[k]

        for ni, nname in enumerate(NPC_NAMES):
            if not np.isnan(npc_verts_3d[ni, k, 0, 0]):
                sd.npc_verts_d[nname][k] = npc_verts_3d[ni, k]

        if not np.isnan(est_verts_3d[k, 0, 0]):
            sd.est_verts_d[k] = est_verts_3d[k]


        zones_k = {}
        for zi, zname in enumerate(ZONE_ORDER):
            pts = zones_4d[k, zi]
            zones_k[zname] = [(pts[p, 0], pts[p, 1]) for p in range(5)]
        sd.zones_d[k] = zones_k


        za = {}
        for zi, zname in enumerate(ZONE_ORDER):
            za[zname] = zone_areas_2d[k, zi]
        sd.zone_areas_d[k] = za

        sd.ego_speed_d[k] = ego_speed_out[k]

        ttc_k = {}
        for ni, nname in enumerate(NPC_NAMES):
            v = ttc_2d[k, ni]
            if v < 1e300 and sd.npc_pos_d[nname][k] is not None:
                ttc_k[nname] = v
        sd.ttc_d[k] = ttc_k

    return True
