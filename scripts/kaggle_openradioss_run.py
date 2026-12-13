"""Run one bumper-beam design with OpenRadioss, time it, and compare with the published run.

Runs on Kaggle (CPU is enough; Internet on) or any Linux machine:

    python scripts/kaggle_openradioss_run.py --case Run100

Steps (each recorded in run_record.json):
  1. download the latest OpenRadioss Linux build (tag and sha256 recorded);
  2. fetch the bumper deck at the pinned commit and check its sha256;
  3. write the starter deck for the case's parameters (scipilot.solver.radioss_edit);
  4. run starter and engine, measuring wall time and CPU time;
  5. convert time histories (th_to_csv) and animation frames (anim_to_vtk);
  6. if the curated VTP for the case is present, compare displacements frame by frame.
Everything ends up in --out and in one zip to upload for the time-history reader work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scipilot.solver.radioss_edit import make_bumper_run  # noqa: E402

DECK_REPO = "HoussemMouradi/OpenRadioss2PhysicsNeMo"
DECK_COMMIT = "3d1a01dcdaad4427bbe84a041d9f97ed9b2af2eb"
DECK_SHA256 = "abf14f97c84e6c709a1c3ea2e0259dc387baf02825022e7e7d49a31008d19e31"
STEM = "Bumper_Beam_AP_meshed"
# parameters of a few published runs (from bumperbeam_disp_v1.json); --thickness/--pole override
KNOWN = {"Run100": (1.69, 15.54)}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def get(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "scipilot"})
    with urllib.request.urlopen(req, timeout=300) as r, dest.open("wb") as f:
        shutil.copyfileobj(r, f)
    return dest


def install_openradioss(dest: Path, tag: str | None) -> dict:
    """OpenRadioss publishes every build as a pre-release, so /releases/latest is 404.
    List recent releases and take the newest with a Linux zip (or the requested tag)."""
    hdr = {"User-Agent": "scipilot", "Accept": "application/vnd.github+json"}
    api = "https://api.github.com/repos/OpenRadioss/OpenRadioss/releases?per_page=20"
    rels = json.loads(urllib.request.urlopen(urllib.request.Request(api, headers=hdr), timeout=60).read())
    rel = next((r for r in rels if (tag is None or r["tag_name"] == tag)
                and any(a["name"] == "OpenRadioss_linux64.zip" for a in r["assets"])), None)
    if rel is None:
        raise SystemExit(f"no release with OpenRadioss_linux64.zip (tag={tag}); tags seen: "
                         f"{[r['tag_name'] for r in rels][:10]}")
    asset = next(a for a in rel["assets"] if a["name"] == "OpenRadioss_linux64.zip")
    print("OpenRadioss release:", rel["tag_name"], f"({asset['size'] / 1e6:.0f} MB)", flush=True)
    z = get(asset["browser_download_url"], dest / "OpenRadioss_linux64.zip")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(dest)
    home = next(p.parent.parent for p in dest.rglob("exec/starter_linux64*"))
    for p in (home / "exec").iterdir():
        p.chmod(0o755)
    return {"tag": rel["tag_name"], "published": rel.get("published_at"), "zip_sha256": sha256(z), "home": str(home)}


def pick(execdir: Path, prefix: str) -> Path:
    c = sorted(p for p in execdir.iterdir() if p.name.startswith(prefix) and "ompi" not in p.name
               and "_sp" not in p.name and not p.name.endswith((".so", ".txt")))
    if not c:
        raise FileNotFoundError(f"no {prefix}* in {execdir}: {sorted(p.name for p in execdir.iterdir())}")
    return c[0]


def run(cmd, cwd: Path, env: dict, log: Path) -> dict:
    def unlimited_stack():
        try:
            resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        except (ValueError, OSError):
            pass
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    with log.open("w") as f:
        p = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT,
                           preexec_fn=unlimited_stack)
    wall = time.perf_counter() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    return {"cmd": " ".join(map(str, cmd)), "returncode": p.returncode, "wall_s": round(wall, 2),
            "cpu_s": round(cpu, 2), "log": log.name}


def compare_with_vtp(run_dir: Path, vtp: Path) -> dict:
    """Mean node position error (mm) between our animation frames and the published VTP, per frame."""
    import numpy as np
    import pyvista as pv
    from scipy.spatial import cKDTree

    from scipilot.ingestion.bumperbeam_vtp import BumperBeamVTPAdapter

    case = BumperBeamVTPAdapter().load(vtp)
    ref_xyz = np.asarray(case.mesh.coordinates)
    ref_u = np.asarray(case.fields["displacement"].values)       # (T, N, 3)
    frames = sorted(run_dir.glob("vtk/*.vtk"))
    if not frames:
        return {"status": "no vtk frames to compare"}
    first = pv.read(frames[0])
    names = list(first.point_data.keys())
    disp_name = next((n for n in names if "disp" in n.lower()), None)
    if disp_name is None:
        return {"status": "no displacement array in animation output", "arrays": names}
    x0 = np.asarray(first.points) - np.asarray(first.point_data[disp_name])
    dist, idx = cKDTree(x0).query(ref_xyz)
    out = {"status": "ok", "array": disp_name, "n_frames_ours": len(frames), "n_frames_ref": len(case.times),
           "node_match_max_mm": float(dist.max()), "node_match_mean_mm": float(dist.mean()), "per_frame": []}
    for k, f in enumerate(frames[:len(case.times)]):
        m = pv.read(f)
        u = np.asarray(m.point_data[disp_name])[idx]
        e = np.linalg.norm(u - ref_u[k], axis=1)
        out["per_frame"].append({"t_ms": float(case.times[k]), "mean_mm": float(e.mean()), "max_mm": float(e.max()),
                                 "ref_mean_disp_mm": float(np.linalg.norm(ref_u[k], axis=1).mean())})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="Run100")
    ap.add_argument("--thickness", type=float)
    ap.add_argument("--pole", type=float)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--work", default=os.environ.get("SCIPILOT_WORK", "/kaggle/working"))
    ap.add_argument("--openradioss-tag", default=None, help="release tag; default latest")
    ap.add_argument("--vtp", default=None, help="published VTP to compare with (default: look under work/bumperbeam)")
    a = ap.parse_args(argv)

    work = Path(a.work)
    th, pole = KNOWN.get(a.case, (None, None))
    th, pole = a.thickness if a.thickness is not None else th, a.pole if a.pole is not None else pole
    if th is None or pole is None:
        raise SystemExit(f"unknown case {a.case}: pass --thickness and --pole")
    out = work / "openradioss" / a.case
    out.mkdir(parents=True, exist_ok=True)
    rec = {"case": a.case, "beam_shell_thickness": th, "pole_offset_y": pole, "threads": a.threads,
           "machine": {"cpu_count": os.cpu_count(), "platform": platform.platform(),
                       "cpu": platform.processor() or "unknown"}}

    rec["openradioss"] = install_openradioss(work / "openradioss" / "install", a.openradioss_tag)
    home = Path(rec["openradioss"]["home"])
    execdir = home / "exec"

    deck_dir = work / "openradioss" / "deck"
    base0 = get(f"https://raw.githubusercontent.com/{DECK_REPO}/{DECK_COMMIT}/{STEM}_0000.rad", deck_dir / f"{STEM}_0000.rad")
    base1 = get(f"https://raw.githubusercontent.com/{DECK_REPO}/{DECK_COMMIT}/{STEM}_0001.rad", deck_dir / f"{STEM}_0001.rad")
    if sha256(base0) != DECK_SHA256:
        raise SystemExit("deck differs from the pinned version")
    text, edits = make_bumper_run(base0.read_text(), beam_shell_thickness=th, pole_offset_y=pole)
    (out / f"{STEM}_0000.rad").write_text(text)
    shutil.copy(base1, out / f"{STEM}_0001.rad")
    rec["deck"] = {"repo": DECK_REPO, "commit": DECK_COMMIT, "sha256": DECK_SHA256,
                   "edits": [e.__dict__ for e in edits]}

    env = dict(os.environ)
    env.update({"RAD_CFG_PATH": str(home / "hm_cfg_files"), "RAD_H3D_PATH": str(home / "extlib/h3d/lib/linux64"),
                "OMP_NUM_THREADS": str(a.threads), "OMP_STACKSIZE": "400m", "KMP_STACKSIZE": "400m",
                "LD_LIBRARY_PATH": ":".join([str(home / "extlib/hm_reader/linux64"), str(home / "extlib/h3d/lib/linux64"),
                                             env.get("LD_LIBRARY_PATH", "")])})
    starter, engine = pick(execdir, "starter_linux64"), pick(execdir, "engine_linux64")
    rec["starter"] = run([starter, "-i", f"{STEM}_0000.rad", "-np", "1", "-nt", a.threads], out, env, out / "starter.log")
    print("starter:", rec["starter"], flush=True)
    if rec["starter"]["returncode"] != 0:
        print((out / "starter.log").read_text()[-3000:])
    rec["engine"] = run([engine, "-i", f"{STEM}_0001.rad", "-nt", a.threads], out, env, out / "engine.log")
    print("engine:", rec["engine"], flush=True)
    rec["total_wall_s"] = rec["starter"]["wall_s"] + rec["engine"]["wall_s"]
    rec["core_hours"] = round(rec["total_wall_s"] * a.threads / 3600, 4)

    # post-processing: time histories and animation frames
    t01 = sorted(out.glob(f"{STEM}T01"))
    try:
        th2csv = pick(execdir, "th_to_csv")
        for t in t01:
            rec["th_to_csv"] = run([th2csv, t.name], out, env, out / "th_to_csv.log")
    except FileNotFoundError as exc:
        rec["th_to_csv"] = {"error": str(exc)}
    try:
        a2v = pick(execdir, "anim_to_vtk")
        (out / "vtk").mkdir(exist_ok=True)
        for f in sorted(out.glob(f"{STEM}A[0-9][0-9][0-9]")):
            with (out / "vtk" / f"{f.name}.vtk").open("w") as fo:
                subprocess.run([str(a2v), f.name], cwd=out, env=env, stdout=fo, stderr=subprocess.DEVNULL)
        rec["anim_frames"] = len(list((out / "vtk").glob("*.vtk")))
    except FileNotFoundError as exc:
        rec["anim_frames"] = {"error": str(exc)}

    vtp = Path(a.vtp) if a.vtp else next((work / "bumperbeam" / "data").rglob(f"{a.case}.vtp"), None) \
        if (work / "bumperbeam" / "data").exists() else None
    try:
        rec["comparison"] = compare_with_vtp(out, vtp) if vtp else {"status": "no published VTP found"}
    except Exception as exc:  # noqa: BLE001 - report, never hide
        rec["comparison"] = {"status": f"failed: {type(exc).__name__}: {exc}"}

    rec["files"] = {p.name: p.stat().st_size for p in sorted(out.iterdir()) if p.is_file()}
    (out / "run_record.json").write_text(json.dumps(rec, indent=1))
    keep = [p for p in out.iterdir() if p.is_file() and not p.name.endswith(".rst") and p.stat().st_size < 200e6]
    zpath = work / f"openradioss_{a.case}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in keep:
            zf.write(p, p.name)
        for p in sorted((out / "vtk").glob("*.vtk"))[:3]:
            zf.write(p, f"vtk/{p.name}")
    print(json.dumps({k: rec[k] for k in ("openradioss", "starter", "engine", "total_wall_s", "core_hours",
                                           "anim_frames", "comparison") if k in rec}, indent=1))
    print("upload this file:", zpath, f"({zpath.stat().st_size / 1e6:.1f} MB)")
    return 0 if rec["engine"]["returncode"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
