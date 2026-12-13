"""Assemble SharedMeshFrames for the bumper-beam benchmark from saved artifacts.

Inputs (all produced and checked by earlier steps): the packed displacement array,
the typed graph from the deck mapping, the case-level split, and the curated VTPs
(for per-run nodal shell thickness). Fails loudly if the artifacts disagree.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scipilot.core.paths import work_dir
from scipilot.ingestion.bumperbeam_vtp import BumperBeamVTPAdapter, list_cases
from scipilot.physics_ai.data import SharedMeshFrames, node_part_multi_hot


def build_frames(work: Path | None = None) -> tuple[SharedMeshFrames, np.ndarray, dict]:
    work = Path(work) if work is not None else work_dir()
    art = work / "scipilot" / "artifacts"
    graph = np.load(art / "graph_bumperbeam_v1.npz")
    gmeta = json.loads(str(graph["meta"]))
    meta = json.loads((art / "bumperbeam_disp_v1.json").read_text())
    split = json.loads((work / "scipilot" / "splits" / "bumperbeam_v0.1.json").read_text())
    if meta["split_fingerprint"] != split["fingerprint"]:
        raise ValueError("packed data was built with a different split")
    U = np.load(art / "bumperbeam_disp_v1.npy")
    ids, names = meta["case_ids"], meta["param_names"]
    pole_y = np.array(meta["params"])[:, names.index("pole_offset_y")]

    adapter = BumperBeamVTPAdapter()
    paths = {c["case_id"]: c["path"] for c in list_cases(work / "bumperbeam" / "data" / "CURATED_DATA_VTP")}
    first = adapter.load(paths[ids[0]])
    thickness = np.stack([adapter.load(paths[r]).static_fields["shell_thickness"].values[:, 0]
                          for r in ids]).astype(np.float32)

    coords = graph["coords"]
    nv, n = len(coords), U.shape[2]
    titles = {int(k): v for k, v in gmeta["part_titles"].items()}
    onehot = node_part_multi_hot(nv, first.mesh.cell_offsets, first.mesh.cell_connectivity,
                                 graph["cell_part"], titles)
    flags = np.zeros((nv, 2), np.float32)
    flags[graph["rigid_members"], 0] = 1.0          # rigid-body member
    flags[graph["is_virtual"], 1] = 1.0             # virtual rigid-body master
    loss_mask = np.ones(nv, np.float32)
    loss_mask[gmeta["artifact_nodes"]] = 0.0        # export artifact: no physics
    loss_mask[graph["is_virtual"]] = 0.0            # no ground truth for the master node

    data = SharedMeshFrames(U=U, times=meta["times_ms"], run_ids=ids, train_ids=split["members"]["train"],
                            coords=coords, part_onehot=onehot, flags=flags, thickness=thickness,
                            pole_y=pole_y, edges=graph["edges"], edge_type=graph["edge_type"],
                            loss_mask=loss_mask)
    node_mask = np.ones(n, bool)
    node_mask[gmeta["artifact_nodes"]] = False
    return data, node_mask, split