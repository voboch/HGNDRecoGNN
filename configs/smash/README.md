# SMASH inference pilot

The [scenario](dynedge_odd_fold0_seed42.toml) groups model identity, data,
weights, operating point and reference export in a named config. The launcher
uses Python 3.11 TOML support and the same model, pack loader, two-head scorer,
and CSV format as `scripts/smash_architecture.py`. Existing Slurm commands
still call the original entry point.

## Reproduce

Use the existing reconstruction environment with a CPU build of
`torch-cluster` compatible with PyTorch. The scenario paths are relative to the
repo root. It expects the two accepted checkpoint files and the historical
CUDA CSVs unpacked in the `results/` locations given in the config.

From the accepted `prepare_4465983/inputs.tar` named in the
[architecture plan](../../reports/smash_architecture_20261112/plan.json),
extract only these four members into a scratch directory:

```sh
tar -xf /path/to/prepare_4465983/inputs.tar -C /path/to/scratch \
  prepare/scalers/fold_0.pkl \
  prepare/packs/B/fold_0/bigSpot/10943245/0005.pt \
  prepare/packs/B/fold_0/defaultSpot/10943245/0003.pt \
  prepare/packs/B/fold_0/zeroSpot/10943245/0004.pt

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python scripts/smash_inference.py \
  --config configs/smash/dynedge_odd_fold0_seed42.toml \
  --native-dir /path/to/scratch/prepare \
  --output /path/to/new/pilot-output
```

The launcher verifies the graph and scaler bytes against the accepted prepare
summary. The scaler was fitted on fold 0 training files and is already applied
to the input graphs. The hash check does not deserialize the scaler. The
effective recipe, environment, config, output hashes and comparison are saved
alongside the new prediction CSVs. A failed check exits without a passing receipt.

## Acceptance · 2026-11-19

Compare local CPU inference with the original accepted CUDA export, using
classification epoch 22, energy epoch 23, and the frozen score cut
`score > 0.362775` from the 75% validation purity operating point chosen
on the even files. Reconstructed energies are raw. The three test files
cover 12,224 processed events and 18,486 candidates. They are the first
nonempty files per potential in the accepted fold and scope.

The comparison requires exact candidate identity and row order, exact score
selection and band membership, and the accepted per-file band counts.
The score and raw energy tolerance is inherited from the architecture
scorer's FP32 comparison (`atol=2e-6`, `rtol=1e-5`). The largest differences
were `7.74e-7` in score and `1.43e-6 GeV` in energy. All 347 existing tests passed.

| Symmetry potential (MeV) | Soft count | Hard count, open | Hard count, bounded | Open $R_n$ | Bounded $R_n$ |
|---:|---:|---:|---:|---:|---:|
| 0 | 189 | 330 | 328 | 1.746032 | 1.735450 |
| 18 | 219 | 347 | 343 | 1.584475 | 1.566210 |
| 90 | 219 | 321 | 319 | 1.465753 | 1.456621 |

Counts and ratios are identical in both inference paths. The soft band is
`0.3 < E < 1` GeV. The hard band is `E >= 2` GeV (open) or
`2 <= E < 4` GeV (bounded). The [receipt](pilot_parity_20261119.json) includes
all three contrasts and their geometric MC references on the same spans.
This is a software regression check on three previously scored files. It
does not change the manuscript or thesis evidence from the 282-file comparison.
