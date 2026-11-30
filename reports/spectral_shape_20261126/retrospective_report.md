# Frozen 70% and 75% targets on retrospective SMASH events

30 November 2026. The comparison covers the same 753,246 processed
events at both thresholds, 400,813 at 0 MeV and 352,433 at 90 MeV.
The 75% validation precision target remains the working point selected
on development. The retrospective central full-spectrum score favors 75%,
and the paired interval spans zero. The central \(R_n\) contrast is
closer to archived MC at 75% and has greater statistical width.

## Separation and hardness

The estimate and SD columns come from 400 paired whole-file draws with
fixed models. The last column gives the paired difference and its
empirical 16th–84th percentile interval. The reconstructed spectra use
all selected candidates and raw network energies. The control counts
unique primary and secondary MC neutrons with a positive cell link on
recorded surfaces 5/6 on these same events.

| Metric | Linked MC | 70% | 75% | 70% minus 75% ± SD [Q16, Q84] |
|---|---:|---:|---:|---:|
| Full-spectrum \(D\), \(10^{-3}\) nat per entry | 0.225 ± 0.254 | 0.257 ± 0.251 | 0.301 ± 0.295 | −0.044 ± 0.115 [−0.153, +0.077] |
| Two-count \(D\), \(10^{-3}\) nat per entry | 0.398 ± 0.222 | 0.156 ± 0.160 | 0.224 ± 0.221 | −0.068 ± 0.098 [−0.176, +0.030] |
| \(C_{90/0}\), bounded hard band (%) | 4.20 ± 1.12 | 2.71 ± 1.14 | 3.42 ± 1.29 | −0.71 ± 0.50 [−1.19, −0.17] pp |
| \(C_{90/0}\), open hard band (%) | 4.48 ± 1.11 | 2.83 ± 1.14 | 3.55 ± 1.29 | −0.72 ± 0.50 [−1.20, −0.18] pp |

Full-spectrum \(D_{70}-D_{75}\) was \(+0.038\pm0.111\) on development.
On the retrospective sample its central sign reverses. At 75%, the increase in
the central score from the two counts to the full 0.3–4 GeV spectrum is
0.077 ± 0.306 [−0.251, +0.369] in the same units. This comparison changes
both energy coverage and the energy detail within the two bands.

## Paired residuals from linked MC

The signed residual is \(X_t-X_{\rm MC}\). The difference in absolute
residual is \(\lvert X_{70}-X_{\rm MC}\rvert-\lvert X_{75}-X_{\rm MC}\rvert\),
formed inside each draw after averaging the seed-level statistics.

| Metric | 70% minus MC ± SD | 75% minus MC ± SD | Difference in absolute residual ± SD [Q16, Q84] |
|---|---:|---:|---:|
| Full-spectrum \(D\), \(10^{-3}\) nat per entry | +0.032 ± 0.332 | +0.076 ± 0.356 | −0.044 ± 0.111 [−0.124, +0.091] |
| Bounded \(C_{90/0}\), pp | −1.49 ± 0.91 | −0.78 ± 1.01 | +0.71 ± 0.60 [−0.05, +1.06] |
| Open \(C_{90/0}\), pp | −1.65 ± 0.92 | −0.93 ± 1.02 | +0.722 ± 0.585 [−0.005, +1.075] |

The signed contrast is larger at 75% in both bands. The paired
ordering by absolute contrast residual is unresolved. The bounded
\(R_n\) values in the linked MC are 0.680 and 0.709 at 0 and 90 MeV,
respectively. They are 1.322 and 1.358 at 70%, and 1.595 and 1.650 at
75%. Both values are farther above MC at 75%. The archived links leave
first front entry and prompt timing unverified. The comparison retains
the development choice without establishing closure or an optimal
threshold for a new production.

## Provenance and replay

The replay verifies source bytes for every required hit and link CSV,
the nine accepted DynamicEdgeConv prediction receipts and every
prediction used. It reproduces accepted per-file/seed candidate bands
and both contrasts with their original geometric primary MC control.
The results retain the geometric control as a separate diagnostic.
The numerical critic independently reproduced 260 estimates and
uncertainties within \(1.3\times10^{-14}\) and checked every linked
histogram bin and overflow in four SHA-verified raw files, covering
ordinary and shortened spans in both settings. The methodology review
approved the distinction between signed contrast, absolute residual and
agreement in the individual \(R_n\) values.

From the reconstruction repository with the accepted prediction
exports and the two local CSV backups in `data`:

~~~sh
python reports/spectral_shape_20261126/retrospective.py /tmp/hgnd-retro-csv \
  --archives data --output /tmp/hgnd-retro-replay
~~~

[Protocol](retrospective_protocol.md) · [Results and provenance](retrospective_results.json) ·
[Block counts](retrospective_counts.npz)
