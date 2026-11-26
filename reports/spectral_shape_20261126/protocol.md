# Archive test of neutron spectral shape in HGND

26 November 2026. The question is how much the GNN and Rules + ToF
distinguish the 90 and 0 MeV settings by spectral shape and whether the
middle or high-energy tail carries that difference. Two explanations are
plausible. A distributed change of shape can survive removal of the tail.
A change confined to the tail will lose most of its separation when those
bins are removed. The same-event bounded hardness contrast gives a
two-band control and retains the sign of the change.

## Frozen scope

Use the accepted [spectra](../secondary_neutron_hardness_20261124/results/spectrum_manifest.json)
and [hardness ledger](../secondary_neutron_hardness_20261124/results/results.json).
Select the 768,295 archived development events at 0 and 90 MeV.
The MC control counts unique primary and secondary neutrons with positive
stored cell links on surfaces 5/6. Stored energy is the same track's
kinetic energy at the recorded crossing under the production convention.
First front entry and prompt timing remain unverified.
Use every selected candidate, including possible background, with
uncalibrated energy and the existing 75% validation precision target for
the GNN. Keep the original event spans, energies and cuts.
Evaluate 0.3–4 GeV (MC includes the lower edge, reco excludes it).
Use the exported 0.1 GeV bins to retain exact counts and shared edges.

## Shape comparison

Use five block folds for the spectral templates. This keeps about 80% of
each setting available to fit the normalized histograms in each repeat
while leaving about 18–20 blocks per setting for evaluation. Sort block
IDs within each setting by SHA-256 and assign them round-robin, independent
of the spectra. Methods, GNN seeds and all reductions share the assignment.
The folds are internal to archived development and distinct from GNN folds.

For each seed and method, normalize both setting histograms to unit area
in the selected energy interval. For each held-out entry evaluate the
natural log of the 90/0 template probability ratio in its bin. Report
mean log-ratio at 90 MeV minus mean log-ratio at 0 MeV, in units of
1/1000 nat per entry. Weight entries equally within each setting and
settings equally in the two means. Fit with four folds and evaluate on
the fifth. The templates add 0.5 entry per bin (Jeffreys smoothing) so
the log-ratio is defined even in sparse bootstrap templates. Keep
signed finite-sample estimates. They can fluctuate below zero.

The full spectrum uses 0.3–4 GeV. For additive contributions to the full
score, retain its templates and denominators and sum score terms over
0.3–1, 1–2.5 and 2.5–4 GeV. The 1 GeV boundary is the upper edge of the
established soft band. The middle extends to 2.5 GeV to retain the start
of the rise in the existing geometric 90/0 curve near 2 GeV. The
2.5 GeV split is a diagnostic convention from the discussion, with no
optimization. Also remove the middle or tail in two separate checks and
renormalize the templates and held-out means in the retained range.
These removal effects change the conditioning and are not additive.
The two-band comparison uses 0.3–1 and 2–4 GeV, retaining each as one bin.
Its score uses the same procedure. Report the bounded hardness
contrast for these bands and its signed paired offsets from the archived MC
control. The two-band score and hardness contrast share the counts.

Use the existing 400 setting-stratified block resamples. Keep all copies
of a block in its fixed fold. The 0 and 90 MeV event populations are
distinct. Use common weights for MC, both methods and all seeds and
refit templates in each draw. Compute the nonlinear statistic within each
seed before taking equal seed means. Use sample SD of the draws and
paired Q16–Q84 for differences. List central scores by seed separately.

The conclusions concern candidate/track shape on these archived events
at fixed working points. The test does not estimate event-level
separation or significance, detector-corrected sensitivity, or closure
on the full signal. Cut selection previously used development data.
The formal prospective workflow requires a separate unseen holdout
manifest. This archive test has no such sample and stays exploratory.
Run the deterministic reduction locally without model calls, changes to
the source ledgers, or GPU jobs. Publish the numbers and slides only
after checking the inherited bounded contrast, all numerical sources and
the rendered graphics.
