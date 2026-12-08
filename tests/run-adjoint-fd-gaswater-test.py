#!/usr/bin/env python3
"""Finite-difference check of the adjoint gradients of the gas-water build
(flow_adjoint_gaswater), for a 1D deck such as
doc/tutorials/CO2STORE_GW_1D.

The deck reads the perturbed parameters from include files with one value
per cell: multx.inc and multpv.inc (MULTX, MULTPV, in GRID) and endpoint.inc
(end-point scaling, in PROPS). For each cell i the parameter is perturbed by
+-delta and the central difference of J is compared with the adjoint
gradient:
  MULTX       dJ/d(tmult) of the face (i, i+1), ADJOINT_GRADIENTS_TRANS
  MULTPV      dJ/d(pvmult_i), ADJOINT_GRADIENTS_PV
  end points  ADJOINT_GRADIENTS_ENDPOINT_<KW> from --adjoint-endpoints

An objective containing {ref} (e.g. matchfip:gas:{ref}) is matched against a
reference run of the same deck with every MULTX halved; {ref} becomes that
run's case name.

Usage:
  run-adjoint-fd-gaswater-test.py <flow_adjoint_gaswater> <deck-dir> <deckname>
                                  <param> <outdir> [delta] [reltol] [objective]
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

flow, deckdir, deckname, param, outdir = sys.argv[1:6]
delta = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-4
reltol = float(sys.argv[7]) if len(sys.argv) > 7 else 1e-3
objective = sys.argv[8] if len(sys.argv) > 8 else "bhp:INJ"
deckdir, outdir = Path(deckdir), Path(outdir)

# --check-satfunc-consistency=false: a perturbed end point may formally
# break a table consistency rule; harmless for the FD.
SOLVER = ["--threads-per-process=1", "--enable-storage-cache=false",
          "--enable-adaptive-time-stepping=false",
          "--tolerance-cnv=1e-7", "--tolerance-cnv-relaxed=1e-7",
          "--tolerance-mb=1e-9", "--tolerance-mb-relaxed=1e-9",
          "--check-satfunc-consistency=false"]

include = {"MULTX": "multx.inc", "MULTPV": "multpv.inc"}.get(param, "endpoint.inc")


def read_include(path):
    """Keyword -> per-cell values, in file order."""
    blocks, kw = {}, None
    for line in path.read_text().splitlines():
        line = line.split("--")[0].strip()
        if not line:
            continue
        if kw is None:
            kw = line
            blocks[kw] = []
            continue
        tokens = line.split()
        blocks[kw] += [float(t) for t in tokens if t != "/"]
        if tokens[-1] == "/":
            kw = None
    return blocks


def write_include(path, blocks):
    path.write_text("".join(f"{kw}\n {' '.join(f'{v:.17g}' for v in vals)} /\n"
                            for kw, vals in blocks.items()))


def make_input(dst, cell=None, step=0.0):
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(deckdir, dst)
    if cell is None:
        return
    blocks = read_include(dst / include)
    blocks[param][cell] += step
    write_include(dst / include, blocks)


def run(inputdir, rundir, *extra, flags=None):
    rundir.mkdir(parents=True, exist_ok=True)
    if flags is None:
        flags = [*SOLVER, f"--adjoint-objective={objective}"]
    cmd = [flow, str(inputdir / f"{deckname}.DATA"), f"--output-dir={rundir}",
           *flags, *extra]
    res = subprocess.run(cmd, capture_output=True, text=True)
    log = res.stdout + res.stderr
    (rundir / f"log_{len(list(rundir.glob('log_*')))}.txt").write_text(log)
    if res.returncode != 0:
        sys.exit(f"run failed ({res.returncode}): {' '.join(cmd)}")
    return log


def objective_value(inputdir, rundir):
    run(inputdir, rundir, "--adjoint-save=true")
    log = run(inputdir, rundir, "--adjoint-mode=objective")
    return float(re.findall(r"Adjoint objective J = ([0-9eE.+-]+)", log)[-1])


def adjoint_gradient(rundir, ncells):
    if param == "MULTX":
        # In 1D, MULTX of cell i scales exactly the face (i, i+1).
        grad = [0.0] * (ncells - 1)
        path = rundir / f"{deckname}.ADJOINT_GRADIENTS_TRANS.txt"
        for line in path.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            i, j, g = line.split()
            if int(j) == int(i) + 1:
                grad[int(i)] += float(g)
        return grad
    if param == "MULTPV":
        path = rundir / f"{deckname}.ADJOINT_GRADIENTS_PV.txt"
        return [float(v) for v in path.read_text().splitlines()[1:]]
    path = rundir / f"{deckname}.ADJOINT_GRADIENTS_ENDPOINT_{param}.txt"
    return [float(v) for v in path.read_text().splitlines()[1:]]


outdir.mkdir(parents=True, exist_ok=True)
if "{ref}" in objective:
    ref_in, ref = outdir / "input_reference", outdir / "reference"
    shutil.rmtree(ref_in, ignore_errors=True)
    shutil.copytree(deckdir, ref_in)
    blocks = read_include(ref_in / "multx.inc")
    blocks["MULTX"] = [0.5 * v for v in blocks["MULTX"]]
    write_include(ref_in / "multx.inc", blocks)
    run(ref_in, ref, flags=SOLVER)
    objective = objective.replace("{ref}", str((ref / deckname).resolve()))

base_in, base = outdir / "input_base", outdir / "base"
make_input(base_in)
ncells = len(read_include(base_in / include)[param])
run(base_in, base, "--adjoint-save=true")
extra = [] if param in ("MULTX", "MULTPV") else [f"--adjoint-endpoints={param}"]
run(base_in, base, "--adjoint-mode=gradient", *extra)
grad = adjoint_gradient(base, ncells)

print(f"=== {param}, objective {objective}, FD delta {delta}")
ok = True
for i, adj in enumerate(grad):
    J = {}
    for sign in (1, -1):
        dst = outdir / f"input_{i}_{sign}"
        make_input(dst, i, sign * delta)
        J[sign] = objective_value(dst, outdir / f"run_{i}_{sign}")
    fd = (J[1] - J[-1]) / (2 * delta)
    err = abs(fd - adj) / max(abs(fd), abs(adj), 1e-300)
    ok &= err < reltol
    print(f"cell {i}: FD {fd:15.6e}  adjoint {adj:15.6e}  rel.err {err:9.2e}")

print(f"gas-water adjoint-vs-FD ({param}): "
      f"{'PASS' if ok else 'FAIL'} (rel tol {reltol})")
sys.exit(0 if ok else 1)
