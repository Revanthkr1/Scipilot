"""Deck edits on a small hand-written deck in Radioss fixed-width format (no licensed data)."""
import pytest

from scipilot.solver.radioss_edit import (diff_lines, make_bumper_run, read_rwall_cyl, read_shell_thickness,
                                          set_shell_thickness, shift_rwall_cyl_y)

DECK = """#RADIOSS STARTER
/BEGIN
toy
/PROP/SHELL/2
Prop_A
#   Ishell    Ismstr     Ish3n    Idrill
        24         0         0         0
#                 hm                  hf                  hr                  dm                  dn
                   0                   0                   0                   0                   0
#        N   Istrain               Thick              Ashear              Ithick     Iplas
         5         0                 1.8                   0                   1         1
/PROP/SHELL/7
Prop_B
        24         0         0         0
                   0                   0                   0                   0                   0
         5         0                 1.8                   0                   1         1
/RWALL/CYL/1
RWALL
#  node_ID     Slide grnod_ID1 grnod_ID2
                   2         0         0
#           D_search                fric            Diameter                ffac       ifq
                 200                  .2                 254                   0         0
#                 XM                  YM                  ZM
                -170                   0                   0
#               X_M1                Y_M1                Z_M1
                -170                   0                   1
/END
"""


def test_read_values():
    assert read_shell_thickness(DECK, 2) == 1.8 and read_shell_thickness(DECK, 7) == 1.8
    w = read_rwall_cyl(DECK, 1)
    assert w["M"] == [-170.0, 0.0, 0.0] and w["M1"] == [-170.0, 0.0, 1.0] and w["diameter"] == 254.0


def test_bumper_run_changes_exactly_four_fields():
    new, edits = make_bumper_run(DECK, beam_shell_thickness=1.69, pole_offset_y=15.54)
    assert read_shell_thickness(new, 2) == read_shell_thickness(new, 7) == 1.69
    w = read_rwall_cyl(new, 1)
    assert w["M"][1] == w["M1"][1] == 15.54 and w["M"][0] == -170.0 and w["M1"][2] == 1.0
    assert len(edits) == 4 and len(diff_lines(DECK, new)) == 4
    assert len(new) == len(DECK) + 0                 # field widths preserved ("1.8" -> "1.69" stays 20 wide)


def test_negative_pole_and_round_trip():
    new, _ = shift_rwall_cyl_y(DECK, 1, -480.26)
    assert read_rwall_cyl(new, 1)["M"][1] == -480.26
    back, _ = shift_rwall_cyl_y(new, 1, 480.26)
    assert read_rwall_cyl(back, 1)["M"][1] == pytest.approx(0.0, abs=1e-9)


def test_errors():
    with pytest.raises(KeyError):
        set_shell_thickness(DECK, [3], 1.5)                         # no such property
    with pytest.raises(ValueError):
        set_shell_thickness(DECK, [2], 0.0)
    moved, _ = shift_rwall_cyl_y(DECK, 1, 10.0)
    with pytest.raises(ValueError, match="not at y = 0"):
        make_bumper_run(moved, beam_shell_thickness=1.5, pole_offset_y=0.0)
    with pytest.raises(KeyError):
        read_shell_thickness(DECK + "/PROP/SHELL/2\n", 2)           # duplicated card is ambiguous
