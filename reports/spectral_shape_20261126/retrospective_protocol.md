# Frozen 70% and 75% targets on the retrospective sample

30 November 2026. Check whether the development conclusion survives on
the previously inspected SMASH Xe+Cs retrospective subsets at 0 and
90 MeV, with the same events at both targets. This extends the manuscript
section on frozen operating points. The development scan gave a small
central gain at 70% in full-spectrum separation and a larger central
hardness residual from the archived linked-neutron MC. A plausible
alternative is that the change in separation or residual reverses on
the retrospective subsets. Neither outcome changes the frozen target.

The analysis uses the accepted retrospective prediction and band-count
exports and the same pre-existing 400 stratified whole-file draws. Resolve
the 70% and 75% validation precision targets to the recorded score cuts
for each holdout-fold model and training seed. Verify prediction hashes,
cut provenance, processed spans and per-block/seed band counts. Compare
all selected candidates with their original raw reconstructed energies.
Compute each statistic separately per seed, then average within each draw.

Use the 37 bins from 0.3 to 4 GeV and the five hash-ordered template folds,
0.5 pseudocount and entry-weighted log-score gap of the development
protocol. Refit templates within the retrospective sample in each draw
using four folds to score the fifth. This preserves the scoring
procedure and does not evaluate fixed development templates. Compare with
the two-count score and with the conventional hardness ratio and contrast.
The bounded hardness uses 0.3–1 and 2–4 GeV, and the open-band diagnostic
retains all hard entries from 2 GeV upward. Inherit the inclusive MC and
strict candidate lower boundary at 0.3 GeV.

Construct the same archived MC control as on development from the
SHA-bound hit/link CSVs on the corresponding processed ranges. Count
unique neutron tracks with a positive cell link on saved surfaces 5/6,
including primary and secondary tracks. Use the stored kinetic energy.
The first front entry and prompt response are unverified. If any required
input fails identity checks, keep its diagnostic unavailable and report
the missing coverage. Preserve the pre-existing geometric primary MC
contrast as a separately identified control.

Report central values, bootstrap SDs and descriptive Q16–Q84 bounds.
For each statistic use the common draws to compute both signed residuals
to the linked MC and the difference in their absolute residuals
\(|X_{70}-X_{\rm MC}|-|X_{75}-X_{\rm MC}|\). Positive values favor
75% in distance to this MC control. Compare widths descriptively as SDs
of the statistics. Carry no development diagnostic cap into this
comparison and do not optimize on the retrospective sample. This replay
uses archived predictions and two local compressed CSV backups. Budget:
local CPU only, zero model inference or cluster submissions.

Applicable rules: project reporting protocol and signal definition, shared
methodology §4–6, result representation F1–F5 and review workflow §30.8,
and the HGND profile from the active Thesis KB evidence workflow. A
methodological critic reviewed the design before reduction.
