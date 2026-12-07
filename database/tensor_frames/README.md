# Cartesian frame of the dielectric tensors

## What this is about

The tensors in `database/dielectric_pbesol/` are given in a Cartesian frame:

- `becs.npy` / `becs.txt` (Born effective charges);
- `eled.txt`, `iond.txt` and `totd.txt` (dielectric tensors).

`st_pbesol/*/st.cif` stores the lattice as lengths and angles only, so it keeps no orientation. A structure read from it with pymatgen's default `Structure.from_file`, as in `model/params.py`, gets one particular orientation. That orientation does not always match the frame of the tensors. Other readers orient the same cif differently; ASE, for example, puts a along x. The atom order is the same in both. The DFPT values themselves are not in question, only the frame in which the tensors are paired with the structures.

**Scale:** for 486 of the 928 training materials, all in centred space groups (A, C, F, I, R), the released tensors break the space-group symmetry of the pymatgen structure. Here "break" means that the root-mean-square deviation of the Born charges or of a dielectric tensor (`eled`, `iond`, `totd`) from its symmetrized form is above 0.01.

**Example, Sr₂TiO₄ (I4/mmm):** `eled.txt` and `iond.txt` are uniaxial along Cartesian z. The 4-fold axis of the pymatgen structure, however, lies along about (−0.27, −0.30, 0.92).

**What is affected and what is not:**

- **Not affected:** the eigenvalues of the symmetric tensors (`eled`, `iond`, `totd`) and of the symmetric part of the Born charges. These are invariant under the rotation.
- **Not invariant:** `np.linalg.eigh` applied to the full, nonsymmetric Born-charge tensor reads only its lower triangle, so that result depends on the frame. For example, the Nb atom of LiNbO₃ (index 3 in `becs.npy`) gives (5.62, 6.77, 9.05) in the released frame and (5.32, 7.50, 8.62) after the rotation; the eigenvalues of its symmetric part are (6.77, 7.34, 7.34) in both.
- **Affected:** models that pair the structure with the full tensors, such as equivariant networks. A model that respects the full symmetry of the structure (rotations and improper operations, with the atoms they permute) predicts tensors that are unchanged by symmetrization, so it cannot fit the released tensors of those 486 materials. Over all 928 materials, the released Born charges differ from their symmetrized form by 0.25 e RMS, pooled over all atoms and components (the charges themselves are 1.55 e RMS). Since symmetrization is an orthogonal projection, this is a lower bound on such a model's pooled component RMS error against the released labels. After the rotation it is below 10⁻⁵ e.

## The correction

`tensor_frames.csv` gives one rotation matrix `R` per training material (columns `R00` … `R22`, row-major). It brings a released tensor `T` into the Cartesian frame of `Structure.from_file(st.cif)`:

```
T_cif = R^T T R
```

This applies to each atom's Born charge and to `eled`, `iond` and `totd` alike. The atom order is unchanged. `R` holds only for pymatgen's default read of `st.cif`; another reader or a standardized cell needs its own rotation.

```python
import numpy as np
from common.tensor_frames import load_rotations, to_cif_frame

R = load_rotations()["mp-1018031_KInO2"]["R"]
becs = to_cif_frame(np.load("database/dielectric_pbesol/mp-1018031_KInO2/becs.npy"), R)   # (N, 3, 3)
# becs.txt holds the same numbers as (N, 9): np.loadtxt(...).reshape(-1, 3, 3)
eled = to_cif_frame(np.loadtxt("database/dielectric_pbesol/mp-1018031_KInO2/eled.txt"), R)
```

**Check:** the following prints the symmetry residual summary over all training materials, before and after the rotation (`--matname NAME` prints single materials). The residual covers the Born charges, `eled`, `iond` and `totd`. The full check also verifies that the table covers exactly the training materials and that each space group matches the `spacegroup` column; `--matname` checks only the materials given. It exits with status 1 if any of these fails or a residual after the rotation is above `--tol`. Run it from the repository root; it needs numpy, pymatgen and spglib ≥ 2.5.

```
python -m common.tensor_frames
```

```
method       materials  broken before  broken after  max after
convention         435              0             0     0.0000
model              276            276             0     0.0002
reference          142            142             0     0.0001
symmetry            74             67             0     0.0000
unresolved           1              1             0     0.0004
all                928            486             0   (broken: residual > 0.01)
```

`iond.txt` and `totd.txt` were not used to find any rotation, and every material where they were broken also goes to 0. This check shows that R restores the symmetry, at the stated tolerance. It cannot show that R is right where symmetry leaves a choice: a rotation about a unique axis (monoclinic, 3-, 4- and 6-fold axes), any rotation at all (triclinic), or a few discrete alternatives. How each R was chosen therefore matters, and the `method` column records it.

## How R was chosen, and how certain it is

### Space groups with a P symbol: `convention` (435 materials)

For every space group with a P symbol, the tensors are consistent with the frame of the cif cell itself, oriented with a along x and b in the xy plane (as `ase.io.read` builds it). R is then simply the rotation from that orientation to pymatgen's, which puts c along z. The two coincide when α = β = 90° (307 materials, R = identity). They differ for the other 128: 102 monoclinic cells, where R is a rotation about the unique b axis, and 26 triclinic ones. Such a rotation leaves the tensors symmetric, so the symmetry check cannot see it.

This rule uses no fitting. Two checks support it:

- **Symmetry:** it gives symmetric tensors for all 435 materials.
- **Independent references:** for all 274 of them that have an independent Born-charge calculation (phonondb or JARVIS-DFT, mapped onto the cif sites), it agrees with that reference. The median RMS difference per Z* component is 0.013 e, and the largest is 0.067 e. Of the 128 with R ≠ identity, 65 have a reference (64 monoclinic, 1 triclinic). The other 63 (38 monoclinic, 25 triclinic) have none; their R rests on the rule alone.

### Centred space groups (493 materials)

For centred space groups (A, C, F, I, R), the same rule applied to the standard conventional cell gives symmetric tensors for most materials, but not for all of them, and it disagrees with the references for many body-centred cells. No single rule was found here. R was obtained instead in two steps:

1. **Search:** a minimization of the symmetry residual of the Born charges and ε∞ from 25 starting orientations (spglib, symprec 1e-3).
2. **Candidates:** the other symmetric labellings reachable from the R found: R composed with each proper rotation that maps the structure's point group onto itself, or with each proper rotation of the lattice, plus the conventional-cell orientation. A candidate is kept if the tensors stay symmetric. For point groups with a unique axis, each family of candidates (differing only by a rotation about that axis) is kept once, with its angle fitted to the target. Further trials on the 418 `reference` and `model` rows with other rotations (cubic, hexagonal and dihedral groups, aligned with the Cartesian axes and with the symmetry axes) found no other symmetric labelling. They found only three near-symmetric ones, for K₂ZrGe₂O₇, K₃NaCr₂O₈ and KNaZnO₂, with residuals of 4–9×10⁻⁴; every accepted candidate has a residual of at most 2×10⁻⁴.

Where several candidates remain, the one closest to a target among the candidates tried was chosen:

| `method` | Materials | Choice |
|---|---|---|
| `symmetry` | 74 | The data alone fix the rotated tensors: the point group leaves no free angle, and the search found only one symmetric labelling, so no target was needed to choose. (The search was steered towards model predictions for 48 of them and towards references for 26; this can affect which labellings are found, not which is chosen.) For 30 of them, R itself is defined only up to a rotation that leaves every tensor unchanged: any rotation for 7 rock-salt and anti-fluorite oxides with isotropic tensors (e.g. MgO), and a rotation about the main axis for 23 R-3m and I4/mmm structures whose tensors are all uniaxial about it (e.g. KInO₂). |
| `reference` | 142 | Closest to an independent Born-charge calculation of the same material (phonondb or JARVIS-DFT), mapped onto the cif sites. Free angles were fitted to the reference. |
| `model` | 276 | No reference. Closest to the mean out-of-fold prediction of two SevenNet-Polar models (differing in cutoff radius), each structure predicted by models that did not train on it. The models were trained on an earlier version of these rotated labels, chosen by a similar procedure, so the choice is not independent of that earlier one. Free angles (137 materials) were fitted to these predictions. |
| `unresolved` | 1 | LaNbO₄ (I4₁/a). No rotation is exactly symmetric, because its `eled.txt` has three distinct eigenvalues (an xy element of −8×10⁻⁴). The best rotation is given, with its free angle about the 4-fold axis fitted to an independent reference (RMS 0.026 e). |

**Confidence columns:**

- `rms_to_reference`, for `reference` rows: the median is 0.014 e, and the largest is 0.091 e.
- `models_agree`, for `model` rows with several candidates: whether each of the two models alone, with the free angles refitted to its own prediction, picks the chosen one. They disagree for 22. It is blank for 33 rows with a single candidate, where only the free angle was fitted, and for B₆O, whose out-of-fold prediction diverged. B₆O's R was chosen by that diverged prediction, so its choice among the symmetric candidates is arbitrary; do not rely on it.
- `target_margin`, for the same rows: the distance of the runner-up candidate to the mean prediction, divided by that of the chosen one, with distance = sqrt(mean ΔZ*² + mean Δε∞²). The median is 1.75; 51 rows are below 1.1, and 1.0 would be a toss-up.

`model` rows are therefore model-selected among the symmetric candidates, not confirmed, especially those with a free angle. **For the most reliable subset, use `convention`, `symmetry` and `reference`; no model chooses among their candidates.**

**The definitive correction** would be the lattice matrices of the VASP cells (POSCAR or CONTCAR of the DFPT runs), with their site order, or the convention used to orient the centred cells. With either, this table could be replaced by an exact conversion.

**Scope:** the table covers the 928 training materials only. The screening results in `results_screening/` show the same mismatch: 61 of the 137 materials with tensors break their symmetry. They are not included.

## Columns

| Column | Meaning |
|---|---|
| `matname` | as in `matnames_train.txt` |
| `spacegroup`, `pointgroup` | of the structure read from `st.cif` (spglib, symprec 1e-3) |
| `free_rotation` | `none`, `axial` (any rotation about the unique axis keeps the tensors symmetric: point groups 2, m, 2/m, 3, −3, 4, −4, 4/m, 6, −6, 6/m) or `any` (1, −1) |
| `method` | see above |
| `models_agree`, `target_margin` | for `model` rows with several candidates (see above) |
| `rms_to_reference` | for `reference` rows and LaNbO₄, RMS per Z* component to the reference (e) |
| `model_agrees_with_reference` | for `reference` rows with several candidates: whether the mean model prediction, with the free angles refitted to it, would pick the same candidate (113 yes, 9 no). This compares discrete choices only. |
| `angle_deg` | rotation angle of R |
| `R00` … `R22` | rotation matrix, row-major |

## Reference sources

- **phonondb** (PBEsol), A. Togo, J. Phys. Soc. Jpn. 92, 012001 (2023), https://doi.org/10.7566/JPSJ.92.012001 (418 materials).
- **JARVIS-DFT** DFPT (OptB88vdW), K. Choudhary et al., npj Comput. Mater. 6, 64 (2020), https://doi.org/10.1038/s41524-020-0337-2 (25 materials).

Each reference structure was mapped onto the `st.cif` sites with pymatgen's `StructureMatcher`, and its Cartesian frame was aligned with the cif lattice by an orthogonal Procrustes fit. A reference was kept only if the sorted eigenvalues of the symmetric parts of its Born charges agree with those of the released ones: pooled RMS difference below 0.1 e (largest kept: 0.097 e). The 443 references serve 274 `convention` rows (as a check), 142 `reference` rows, 26 `symmetry` rows (as a check) and LaNbO₄.

The table was generated and checked with numpy 2.3.5, pymatgen 2026.5.4 (pymatgen-core 2026.5.18) and spglib 2.7.0. `R` depends on the orientation pymatgen gives the cell (c along z, as in these versions). If a future version orients cells differently, `R` must be recomputed; the check above would catch that only where symmetry fixes the frame.
