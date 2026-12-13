"""Minimal reader for Radioss starter decks (*_0000.rad, fixed-width ASCII).

Only the cards SciPilot uses are parsed: /BEGIN (units), /NODE, /SHELL, /SH3N,
/PART (titles), /GRNOD/NODE, /GRNOD/GRNOD and /GRNOD/PART (node groups), /RBODY,
/SPRING. Node groups of other kinds (e.g. /GRNOD/SURF) are listed in
`unresolved_groups`; a rigid body that needs one raises instead of guessing.
Format rules: keyword lines start with "/", comments with "#"; integer fields are
10 characters wide, real fields 20 (a /NODE line is id[10] x[20] y[20] z[20]).
Any other card is ignored and listed in `skipped_cards`, never guessed.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np


def _ints(line: str) -> list[int]:
    line = line.rstrip()
    return [int(line[i:i + 10]) for i in range(0, len(line), 10) if line[i:i + 10].strip()]


def _blocks(text: str) -> list[tuple[str, list[str]]]:
    blocks, current = [], None
    for line in text.splitlines():
        if line.startswith("/"):
            current = (line.strip(), [])
            blocks.append(current)
        elif current is not None and line.strip() and not line.startswith("#"):
            current[1].append(line)
    return blocks


@dataclass
class RadiossDeck:
    units: tuple[str, str, str] | None
    node_ids: np.ndarray                       # (N,)
    node_coords: np.ndarray                    # (N, 3)
    shells: list[tuple[int, int, tuple[int, ...]]] = field(default_factory=list)  # (elem, part, nodes)
    part_titles: dict[int, str] = field(default_factory=dict)
    node_groups: dict[int, list[int]] = field(default_factory=dict)              # resolved node ids
    unresolved_groups: dict[int, str] = field(default_factory=dict)              # id -> reason
    rigid_bodies: list[dict] = field(default_factory=list)
    springs: list[tuple[int, int, int, int]] = field(default_factory=list)       # (elem, part, n1, n2)
    skipped_cards: dict[str, int] = field(default_factory=dict)

    def coords_of(self, ids) -> np.ndarray:
        if not hasattr(self, "_index"):
            self._index = {int(i): k for k, i in enumerate(self.node_ids)}
        return self.node_coords[[self._index[int(i)] for i in ids]]


def read_deck(text: str) -> RadiossDeck:
    units, ids, xyz = None, [], []
    shells, titles, springs, rbodies = [], {}, [], []
    raw_groups: dict[int, tuple[str, list[int]]] = {}
    skipped: Counter = Counter()

    for key, data in _blocks(text):
        if key == "/BEGIN":
            units = tuple(data[2].split()[:3]) if len(data) >= 3 else None  # title, version, input units
        elif key == "/NODE":
            for line in data:
                ids.append(int(line[:10]))
                xyz.append((float(line[10:30]), float(line[30:50]), float(line[50:70])))
        elif m := re.fullmatch(r"/(SHELL|SH3N)/(\d+)", key):
            part, n = int(m[2]), 4 if m[1] == "SHELL" else 3
            for line in data:
                v = _ints(line)
                shells.append((v[0], part, tuple(v[1:1 + n])))
        elif m := re.fullmatch(r"/PART/(\d+)", key):
            titles[int(m[1])] = data[0].strip()
        elif m := re.fullmatch(r"/GRNOD/(NODE|GRNOD|PART)/(\d+)", key):
            raw_groups[int(m[2])] = (m[1], [i for line in data[1:] for i in _ints(line)])
        elif m := re.fullmatch(r"/RBODY/(\d+)", key):
            line = data[1]  # data[0] is the title
            rbodies.append({"id": int(m[1]), "title": data[0].strip(), "master": int(line[0:10]),
                            "mass": float(line[40:60]), "group": int(line[60:70])})
        elif m := re.fullmatch(r"/SPRING/(\d+)", key):
            for line in data:
                v = _ints(line)
                springs.append((v[0], int(m[1]), v[1], v[2]))
        else:
            skipped[key.split("/")[1]] += 1

    part_nodes: dict[int, set] = {}
    for _, part, nodes in shells:
        part_nodes.setdefault(part, set()).update(nodes)
    for _, part, a, b in springs:
        part_nodes.setdefault(part, set()).update((a, b))

    def resolve(g: int, seen: frozenset = frozenset()) -> list[int]:
        if g in seen:
            raise ValueError(f"cyclic /GRNOD reference at {g}")
        if g not in raw_groups:
            raise LookupError(f"group {g} is undefined or of an unsupported kind")
        kind, values = raw_groups[g]
        if kind == "NODE":
            return sorted(set(values))
        if kind == "PART":
            return sorted({n for p in values for n in part_nodes.get(p, ())})
        return sorted({n for child in values for n in resolve(child, seen | {g})})

    groups, unresolved = {}, {}
    for g in raw_groups:
        try:
            groups[g] = resolve(g)
        except LookupError as exc:
            unresolved[g] = str(exc)
    for rb in rbodies:
        if rb["group"] not in groups:
            reason = unresolved.get(rb["group"], "undefined")
            raise ValueError(f"/RBODY/{rb['id']} needs node group {rb['group']}: {reason}")
        rb["members"] = groups[rb["group"]]

    if len(set(ids)) != len(ids):
        raise ValueError("duplicate /NODE ids")
    return RadiossDeck(units=units, node_ids=np.array(ids, dtype=np.int64),
                       node_coords=np.array(xyz, dtype=np.float64).reshape(-1, 3),
                       shells=shells, part_titles=titles, node_groups=groups,
                       unresolved_groups=unresolved, rigid_bodies=rbodies, springs=springs,
                       skipped_cards=dict(skipped))