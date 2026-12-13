"""Edit design parameters in a Radioss starter deck (*_0000.rad) without disturbing anything else.

Radioss cards are fixed-width: a keyword line ("/PROP/SHELL/2"), then data lines, with
"#" comment lines in between. Integers are 10 characters wide and reals 20. We change
exactly one field per edit, re-read it, and return the list of edits made, so every run
the simulation factory creates can show which lines differ from the base deck.

Supported edits (the bumper-beam design variables):
  * shell thickness of /PROP/SHELL/<id> (line 4 of the card: N[10] Istrain[10] Thick[20])
  * position of a cylindrical rigid wall /RWALL/CYL/<id> along y (YM on line 4, Y_M1 on line 5,
    each X[20] Y[20] Z[20]); moving both keeps the cylinder axis direction unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Edit:
    card: str
    field: str
    line_no: int        # 1-based line number in the deck
    old: float
    new: float


def _fmt20(v: float) -> str:
    s = f"{v:.10g}"
    if len(s) > 20:
        raise ValueError(f"{v} does not fit a 20-character field")
    return s.rjust(20)


def _data_lines(lines: list[str], keyword: str) -> list[int]:
    """0-based indices of the data lines (not comments) of the card that starts with `keyword`."""
    starts = [i for i, ln in enumerate(lines) if ln.strip() == keyword]
    if len(starts) != 1:
        raise KeyError(f"card {keyword!r} found {len(starts)} times, expected exactly once")
    out = []
    for i in range(starts[0] + 1, len(lines)):
        if lines[i].startswith("/"):
            break
        if lines[i].startswith("#") or not lines[i].strip():
            continue
        out.append(i)
    return out


def _field(line: str, start: int, width: int) -> float:
    s = line[start:start + width].strip()
    if not s:
        raise ValueError(f"empty field at columns {start + 1}-{start + width}: {line!r}")
    return float(s)


def _set_field(line: str, start: int, width: int, value: float) -> str:
    eol = line[len(line.rstrip("\r\n")):]
    body = line.rstrip("\r\n").ljust(start + width)
    return body[:start] + _fmt20(value)[-width:].rjust(width) + body[start + width:] + eol


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def read_shell_thickness(text: str, prop_id: int) -> float:
    lines = _lines(text)
    d = _data_lines(lines, f"/PROP/SHELL/{prop_id}")
    return _field(lines[d[3]], 20, 20)


def read_rwall_cyl(text: str, wall_id: int) -> dict:
    lines = _lines(text)
    d = _data_lines(lines, f"/RWALL/CYL/{wall_id}")
    m, m1 = lines[d[3]], lines[d[4]]
    return {"M": [_field(m, k, 20) for k in (0, 20, 40)], "M1": [_field(m1, k, 20) for k in (0, 20, 40)],
            "diameter": _field(lines[d[2]], 40, 20)}


def set_shell_thickness(text: str, prop_ids, thickness: float) -> tuple[str, list[Edit]]:
    if not thickness > 0:
        raise ValueError("thickness must be positive")
    lines, edits = _lines(text), []
    for pid in prop_ids:
        key = f"/PROP/SHELL/{pid}"
        d = _data_lines(lines, key)
        i = d[3]
        old = _field(lines[i], 20, 20)
        lines[i] = _set_field(lines[i], 20, 20, thickness)
        edits.append(Edit(key, "Thick", i + 1, old, thickness))
    new = "".join(lines)
    for pid in prop_ids:
        if abs(read_shell_thickness(new, pid) - thickness) > 1e-12:
            raise AssertionError(f"thickness of prop {pid} did not take")
    return new, edits


def shift_rwall_cyl_y(text: str, wall_id: int, dy: float) -> tuple[str, list[Edit]]:
    lines, edits = _lines(text), []
    key = f"/RWALL/CYL/{wall_id}"
    d = _data_lines(lines, key)
    for k, name in ((3, "YM"), (4, "Y_M1")):
        i = d[k]
        old = _field(lines[i], 20, 20)
        lines[i] = _set_field(lines[i], 20, 20, old + dy)
        edits.append(Edit(key, name, i + 1, old, old + dy))
    return "".join(lines), edits


def make_bumper_run(base_text: str, *, beam_shell_thickness: float, pole_offset_y: float,
                    prop_ids=(2, 7), wall_id: int = 1) -> tuple[str, list[Edit]]:
    """Starter deck for one bumper-beam design, matching the dataset generator's convention:
    the same thickness on both beam properties, and the pole moved by `pole_offset_y` from the
    base deck position (which must be y = 0, so the offset is also the absolute position)."""
    wall = read_rwall_cyl(base_text, wall_id)
    if wall["M"][1] != 0.0 or wall["M1"][1] != 0.0:
        raise ValueError(f"base deck pole is not at y = 0: {wall}")
    text, e1 = set_shell_thickness(base_text, prop_ids, beam_shell_thickness)
    text, e2 = shift_rwall_cyl_y(text, wall_id, pole_offset_y)
    return text, e1 + e2


def diff_lines(a: str, b: str) -> list[int]:
    """1-based line numbers where two decks differ (same line count required)."""
    la, lb = a.splitlines(), b.splitlines()
    if len(la) != len(lb):
        raise ValueError("decks have different line counts")
    return [i + 1 for i, (x, y) in enumerate(zip(la, lb)) if x != y]
