# Rotations R that bring the tensors in database/dielectric_pbesol into the frame of Structure.from_file(st.cif):
# T_cif = R^T T R. Check: python -m common.tensor_frames (spglib >= 2.5). See database/tensor_frames/README.md.

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
import spglib
from pymatgen.core import Structure

DEFAULT_CSV = Path(__file__).resolve().parents[1] / "database" / "tensor_frames" / "tensor_frames.csv"


def is_real(a) -> bool:
    """True for an array of real numbers (not complex, not strings)."""
    return np.issubdtype(np.asarray(a).dtype, np.integer) or np.issubdtype(np.asarray(a).dtype, np.floating)


def is_rotation(r) -> bool:
    """True for a real, finite proper rotation matrix (orthonormal, determinant +1)."""
    r = np.asarray(r)
    if not is_real(r):
        return False
    r = r.astype(float)
    return bool(r.shape == (3, 3) and np.isfinite(r).all() and np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-6)
                and abs(np.linalg.det(r) - 1) < 1e-6)


def load_rotations(path=DEFAULT_CSV) -> dict:
    """matname -> {"R": (3, 3) array, other columns as strings ("" if blank)} from tensor_frames.csv."""
    out = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        need = ["matname"] + [f"R{i}{j}" for i in range(3) for j in range(3)]
        if len(set(reader.fieldnames or [])) != len(reader.fieldnames or []):
            raise ValueError(f"{path}: repeated column names")
        if any(c not in (reader.fieldnames or []) for c in need):
            raise ValueError(f"{path}: needs the columns {', '.join(need)}")
        for line, row in enumerate(reader, start=2):
            if None in row or None in row.values():
                raise ValueError(f"{path}, line {line}: wrong number of fields")
            name = row["matname"].strip()
            if not name or name in out:
                raise ValueError(f"{path}, line {line}: matname {name!r} is empty or repeated")
            try:
                r = np.array([[float(row[f"R{i}{j}"]) for j in range(3)] for i in range(3)])
            except ValueError:
                raise ValueError(f"{path}, line {line}: R of {name} is not numeric") from None
            if not is_rotation(r):
                raise ValueError(f"{path}, line {line}: R of {name} is not a proper rotation")
            out[name] = {**{k: v for k, v in row.items() if k not in need[1:]}, "R": r}
    if not out:
        raise ValueError(f"{path}: no rows")
    return out


def to_cif_frame(tensor: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """R^T T R for a (3, 3) tensor or a stack (..., 3, 3) of them (e.g. becs of shape (N, 3, 3))."""
    tensor, rot = np.asarray(tensor), np.asarray(rot)
    if not is_real(tensor) or tensor.ndim < 2 or tensor.shape[-2:] != (3, 3):
        raise ValueError(f"expected real tensors of shape (..., 3, 3), got {tensor.dtype} {tensor.shape}")
    if not is_rotation(rot):
        raise ValueError("R is not a proper rotation matrix")
    tensor, rot = tensor.astype(float), rot.astype(float)
    return np.einsum("ji,...jk,kl->...il", rot, tensor, rot)


def symmetry_operations(structure: Structure, symprec: float = 1e-3):
    """(space-group symbol, [(Cartesian rotation, atom permutation j -> perm[j]), ...])."""
    if not structure.is_ordered:
        raise ValueError(f"{structure.formula}: disordered structure")
    lat, frac = structure.lattice.matrix, structure.frac_coords
    numbers = np.array([site.specie.Z for site in structure])
    ds = spglib.get_symmetry_dataset((lat, frac, numbers), symprec=symprec)
    if ds is None:
        raise ValueError(f"{structure.formula}: spglib found no symmetry ({spglib.get_error_message()})")
    ops = []
    for w, t in zip(ds.rotations, ds.translations):
        rot = lat.T @ w @ np.linalg.inv(lat.T)
        dist = structure.lattice.get_all_distances(frac @ w.T + t, frac)    # shortest periodic distances
        perm = np.argmin(dist, axis=1)
        if (len(set(perm)) != len(structure) or (numbers[perm] != numbers).any()
                or dist[np.arange(len(perm)), perm].max() > max(0.01, 2 * symprec)):
            raise ValueError(f"{structure.formula}: symmetry operation does not map the structure onto itself")
        ops.append((rot, perm))
    return ds.international, ops


def symmetry_residual(becs: np.ndarray, eps: np.ndarray, ops) -> tuple:
    """(RMS for becs in e, RMS for eps): deviation of each from its symmetrized form."""
    if not ops:
        raise ValueError("no symmetry operations")
    becs, eps = np.asarray(becs, dtype=float), np.asarray(eps, dtype=float)
    zs, es = np.zeros_like(becs), np.zeros_like(eps)
    for rot, perm in ops:
        zs[perm] += rot @ becs @ rot.T
        es += rot @ eps @ rot.T
    n = len(ops)
    return float(np.sqrt(np.mean((becs - zs / n) ** 2))), float(np.sqrt(np.mean((eps - es / n) ** 2)))


def main():
    p = argparse.ArgumentParser(description="Symmetry residual of the tensors before and after the rotation")
    p.add_argument("--database", default=str(Path(__file__).resolve().parents[1] / "database"))
    p.add_argument("--csv", default=str(DEFAULT_CSV))
    p.add_argument("--matname", nargs="+")
    p.add_argument("--tol", type=float, default=0.01, help="residual above which a material counts as broken")
    args = p.parse_args()
    if not (np.isfinite(args.tol) and args.tol >= 0):
        p.error("--tol must be a finite number >= 0")
    db, rots = Path(args.database), load_rotations(args.csv)
    if "spacegroup" not in next(iter(rots.values())):
        p.error(f"{args.csv}: needs a spacegroup column for the check")
    names = args.matname or [l.strip() for l in (db / "matnames_train.txt").read_text().splitlines() if l.strip()]
    failed = not args.matname and len(set(names)) != len(names)
    if failed:
        print("repeated material names in matnames_train.txt")
    names = list(dict.fromkeys(names))
    missing = [n for n in names if n not in rots]
    if missing and args.matname:
        p.error(f"not in {args.csv} (it covers the training materials only): {' '.join(missing)}")
    if missing:
        failed = True
        print(f"training materials not in {args.csv}: {' '.join(missing)}")
        names = [n for n in names if n in rots]
    if not args.matname:
        extra = sorted(set(rots) - set(names))
        if extra:
            print(f"in {args.csv} but not a training material: {' '.join(extra)}")
            failed = True
    warnings.filterwarnings("ignore", message=r"Issues encountered while parsing CIF: \d+ fractional coordinates rounded")
    stats = {}
    for name in names:
        st = Structure.from_file(db / "st_pbesol" / name / "st.cif")
        dp = db / "dielectric_pbesol" / name
        becs = np.load(dp / "becs.npy")
        eled, iond, totd = (np.loadtxt(dp / f) for f in ("eled.txt", "iond.txt", "totd.txt"))
        for fname, arr, shape in (("becs.npy", becs, (len(st), 3, 3)), ("eled.txt", eled, (3, 3)),
                                  ("iond.txt", iond, (3, 3)), ("totd.txt", totd, (3, 3))):
            if not is_real(arr) or arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"{dp / fname}: expected finite real values of shape {shape}, "
                                 f"got {arr.dtype} {arr.shape}")
        spg, ops = symmetry_operations(st)
        r, method = rots[name]["R"], rots[name].get("method", "")
        if rots[name]["spacegroup"] != spg:
            print(f"{name}: space group {spg}, but {rots[name]['spacegroup']} in {args.csv}")
            failed = True
        zero = np.zeros_like(becs)
        before = (symmetry_residual(becs, eled, ops) + symmetry_residual(zero, iond, ops)[1:]
                  + symmetry_residual(zero, totd, ops)[1:])
        after = (symmetry_residual(to_cif_frame(becs, r), to_cif_frame(eled, r), ops)
                 + symmetry_residual(zero, to_cif_frame(iond, r), ops)[1:]
                 + symmetry_residual(zero, to_cif_frame(totd, r), ops)[1:])
        s = stats.setdefault(method, [0, 0, 0, 0.0])
        s[0] += 1
        s[1] += max(before) > args.tol
        s[2] += max(after) > args.tol
        s[3] = max(s[3], max(after))
        if args.matname:
            print(f"{name} ({spg}, {method}): residual becs/eled/iond/totd before "
                  + " ".join(f"{v:.4f}" for v in before) + ", after " + " ".join(f"{v:.4f}" for v in after))
    print(f"{'method':12s} {'materials':>9s} {'broken before':>14s} {'broken after':>13s} {'max after':>10s}")
    for m, (n, b, a, mx) in sorted(stats.items()):
        print(f"{m:12s} {n:9d} {b:14d} {a:13d} {mx:10.4f}")
    tot = [sum(v[i] for v in stats.values()) for i in range(3)]
    print(f"{'all':12s} {tot[0]:9d} {tot[1]:14d} {tot[2]:13d}   (broken: residual > {args.tol})")
    return 1 if failed or tot[2] else 0


if __name__ == "__main__":
    raise SystemExit(main())
