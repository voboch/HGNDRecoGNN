# Neutron spectral-shape comparison for 90 and 0 MeV

26 November 2026. The comparison uses 768,295 SMASH Xe+Cs development events
at 2.87 GeV per nucleon, with 403,487 events at 0 MeV and 364,808 at 90 MeV.
Rules + ToF and DynamicEdgeConv use the same events. The GNN uses the frozen
75% validation precision target against MC cluster labels and uncalibrated
energy. Both reconstructed spectra count all selected candidates, including
possible background. The MC control counts unique primary and secondary
neutrons linked to positive cells on stored surfaces 5/6, using the kinetic
energy at the recorded crossing. First front entry and prompt response
remain unverified. [Signal definition](../signal_neutron_definition_20261125.md)

## Full spectrum and energy regions

The five-fold template comparison measures the difference between mean
log-ratios for the two settings after normalizing each spectrum to unit
area. Compute the score on the fold omitted from the template fit. Higher
values indicate more separation of entry energies. The unit is
$10^{-3}$ nat per candidate, or per linked neutron for MC. SD uses the
same 400 block draws for the three methods, with fixed models and template
folds. The archived development data were previously used to choose
the operating point. [Protocol](protocol.md) · [Numerical results](results.json)

| Energy selection or contribution | Linked-neutron MC | Rules + ToF | GNN |
|---|---:|---:|---:|
| Full 0.3–4 GeV | 0.166 ± 0.256 | 0.198 ± 0.319 | 0.382 ± 0.316 |
| Full-score contribution from 0.3–1 GeV | −0.014 ± 0.194 | 0.022 ± 0.211 | −0.068 ± 0.179 |
| Full-score contribution from 1–2.5 GeV | 0.018 ± 0.250 | 0.040 ± 0.265 | 0.119 ± 0.270 |
| Full-score contribution from 2.5–4 GeV | 0.162 ± 0.231 | 0.136 ± 0.244 | 0.330 ± 0.255 |
| Without the middle, with renormalization | 0.329 ± 0.540 | 0.365 ± 0.641 | 0.784 ± 0.729 |
| Without the tail, with renormalization | −0.024 ± 0.192 | 0.051 ± 0.270 | 0.024 ± 0.234 |
| Only two hardness counts, 0.3–1 and 2–4 GeV | 0.126 ± 0.135 | 0.017 ± 0.112 | 0.067 ± 0.129 |

The paired full-score difference GNN minus Rules + ToF is
$0.183\pm0.410$, central 68% interval $[-0.266,+0.565]$. The result
does not resolve which method separates the settings better. The tail
has the largest central additive contribution in all three spectra.
Removing it reduces the GNN score by $0.357\pm0.229$, with the interval
$[-0.588,-0.136]$ for the signed change. The middle contribution remains
uncertain. Removing the middle changes the retained population and
increases the central score per retained candidate. At 0 MeV the GNN then
retains only 33,040–33,201 of its original 111,639–111,750 candidates per
seed. The higher score in that restricted population gives no conclusion
about separation per event. Full-score GNN values by seed are
0.412, 0.348 and 0.385. Between-seed variation is separate from the
block-bootstrap SD.

## Bounded hardness control

$R_n=N(2\le T<4)/N(0.3\le T<1)$. The contrast
$C_{90/0}=100[R_n(90)/R_n(0)-1]$ is in percent. The reconstruction
uses its existing strict lower energy cut. The displayed MC control and
all candidates have the same sample and energy range as the shape test.

| Population | $R_n(0)$ | $R_n(90)$ | $C_{90/0}$, % | $C-C_{\rm MC}$, pp |
|---|---:|---:|---:|---:|
| Linked-neutron MC | 0.684 | 0.702 | 2.59 ± 1.04 | — |
| Rules + ToF | 0.939 | 0.951 | 1.29 ± 1.33 | −1.30 ± 1.10 |
| GNN | 1.593 | 1.624 | 1.96 ± 1.23 | −0.63 ± 0.96 |

For the change in absolute contrast residual, subtract
$\lvert C_{\rm Rules}-C_{\rm MC}\rvert$ from $\lvert\overline C_{\rm GNN}-C_{\rm MC}\rvert$
inside each draw, where the bar denotes the mean of the seed contrasts.
The result is −0.67 ± 0.95 pp with central 68% interval [−1.52, +0.35].
The central GNN contrast is closer to the archived MC control, while
its absolute $R_n$ is substantially higher. The uncertainty admits
either ordering of the contrast residuals. The full and two-band scores
differ both in energy coverage and in how much shape is retained inside
the two bands.

## Reproduction and review

From HGNDRecoGNN, run `python reports/spectral_shape_20261126/reduce.py`
with NumPy. The reduction checks the archive and score policy hashes. The
bounded contrasts and all their reported quantiles reproduce the previous
[archived reduction](../secondary_neutron_hardness_20261124/results/results.json).
The methodology critic reran the reduction and checked the additive score
sum. An independent data critic reimplemented the reduction from the
archive counts. The full-score summaries agreed within $6\times10^{-15}$
in the displayed units. Bounded contrasts agreed exactly. Both reviews
accept exploratory use and identify the same limits on inference.
