# Retrospective acceptance — 24 November 2026

All nine publications from array 4550544 are accepted. The actual Slurm allocations completed with exit 0:0; total GPU allocation time is 2834 s, maximum task 587 s. Latest completion: 2026-11-24T11:22:54Z.

The analysis covers 282 previously inspected odd files and 1,165,216 processed events. The nine fits, validation cuts, selected checkpoint bytes and release-time bindings passed acceptance. The archived 400 whole-file draws, file identities, tag order and seed order match the previous accepted odd ledger exactly. Every bootstrap statistic has 400 finite draws. Models are fixed; seeds are averaged within each draw. This uncertainty excludes retraining variability.

The primary comparison uses the development-frozen baseline target 75 and context target 85. Its selection rationale, full scan and inherited width constraint remain in FROZEN.json and the development report. Fixed70/70 is a diagnostic control; no cut was selected on the odd results.

| Comparison / window | MC contrast % (SD pp) | Baseline contrast % (SD pp) | Context contrast % (SD pp) | Paired context−baseline pp; SD; Q16–Q84 | Change in absolute MC shift pp; SD; Q16–Q84 |
|---|---|---|---|---|---|
| width_aware / open_upper | 4.9526 (0.8462) | 3.5503 (1.2884) | 4.2403 (1.5832) | +0.6900; 0.8298; [-0.0710, +1.5541] | -0.6900; 0.9142; [-1.0871, +0.5852] |
| width_aware / within_reach | 4.6512 (0.8476) | 3.4239 (1.2930) | 4.0964 (1.5941) | +0.6725; 0.8373; [-0.0986, +1.5455] | -0.6725; 0.9235; [-1.0301, +0.6913] |
| fixed70 / open_upper | 4.9526 (0.8462) | 2.8287 (1.1377) | 3.9926 (1.0833) | +1.1639; 0.4635; [+0.6253, +1.5795] | -1.1639; 0.6541; [-1.5057, -0.4081] |
| fixed70 / within_reach | 4.6512 (0.8476) | 2.7112 (1.1406) | 3.8382 (1.0903) | +1.1269; 0.4608; [+0.5989, +1.5285] | -1.1269; 0.6749; [-1.4366, -0.3045] |

In the primary open-upper comparison the signed MC residual changes from −1.4023 to −0.7123 pp. Within reach it changes from −1.2273 to −0.5548 pp. Point estimates move closer to MC, but both paired Q16–Q84 intervals for the absolute-shift change include zero. Contrast SD increases by 0.2948 pp in the primary window and 0.3012 pp within reach; these differences of SDs are descriptive, not uncertainties on the paired change. The primary result does not establish better precision or a resolved reduction of the MC shift.

The fixed70 diagnostic has positive paired contrast shifts and negative absolute-shift changes with Q16–Q84 intervals excluding zero. That conditional diagnostic does not replace the prespecified primary 75/85 comparison.

Exact source and output SHA256 bindings, all unrounded contrasts, signed residuals, per-seed deltas and bootstrap statistics are in retrospective_acceptance_20261124.json and RETROSPECTIVE.json. The analysis supports the current HGND reconstruction/Rn thesis comparison; it does not provide an independent prospective validation.
