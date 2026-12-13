"""Bumper-beam inputs for model v0 (shared by the overfit check and full training)."""
from __future__ import annotations

import json

import numpy as np

from scipilot.model.geometry import MeshGeometry, build_geometry
from scipilot.model.train_v0 import CaseData
from scipilot.physics_ai.data import POLE_RADIUS, POLE_X

PARAM_NAMES = ["beam_shell_thickness", "pole_offset_y", "impact_velocity_x"]
T_MAX = 100.0


def bumper_geometry(ds, graph_npz) -> tuple[MeshGeometry, dict]:
    meta = json.loads(str(graph_npz["meta"]))
    mesh = ds.mesh("bumperbeam_v1")
    geo = build_geometry(mesh["coords"].astype(np.float64), mesh["cells"], graph_npz["cell_part"],
                         joints=graph_npz["joints"], rigid_groups=[graph_npz["rigid_members"]],
                         rigid_mass=[meta["rigid_body"]["mass"]], exclude_nodes=meta["artifact_nodes"])
    return geo, meta


def bumper_case(c, coords) -> CaseData:
    """Shard case -> CaseData. Node features: shell thickness, lateral offset to the pole axis and
    distance to the pole surface (the design variables, seen where they act); global: design + pole."""
    th = c.fields["shell_thickness"][0]                                   # (N, 1) mm
    pole_y = c.params["pole_offset_y"]
    dy = coords[:, 1] - pole_y
    surf = np.hypot(coords[:, 0] - POLE_X, dy) - POLE_RADIUS
    node_feat = np.c_[th / 2.0, dy / 500.0, surf / 500.0].astype(np.float32)
    g = np.zeros(16, np.float32)
    g[:4] = [c.params["beam_shell_thickness"] / 2.0, pole_y / 500.0, c.params["impact_velocity_x"] / 5.0,
             POLE_RADIUS / 500.0]
    v0 = np.array([c.params["impact_velocity_x"], 0.0, 0.0])                # /INIVEL, mm/ms
    return CaseData(c.case_id, c.fields["displacement"].astype(np.float64), c.times, node_feat, g, v0)
