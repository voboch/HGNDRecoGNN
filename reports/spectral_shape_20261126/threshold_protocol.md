# GNN operating point for the archived full-spectrum 90/0 score

26 November 2026. The hypothesis is that the spectrum-shape statistic may
choose a different GNN operating point from the bounded-energy comparison
at the previously frozen 75% validation precision target. A competing
explanation is that apparent gains at high score thresholds come with
larger block fluctuations or a greater departure from the archived MC
control. This is an exploratory check on the same 768,295 development
events at 0 and 90 MeV, with raw model energy and all selected candidates.
The same archived linked-neutron MC spectrum includes both ancestries.
It lacks verified first front entry and prompt timing. No model fitting,
new inference, holdout access or decision on a production cut is involved.

## Fixed scan and rule

Reuse the registered validation precision targets 60, 65, 70, 75, 80,
85, 90 and 95%. Each target resolves to a fixed score cut in each trained
fold and seed. This avoids introducing any new cuts into the comparison.
Replay the same 0.3–4 GeV full-spectrum statistic, five template folds,
0.1 GeV histogram, smoothing, and 400 shared block draws as in the
[archive shape protocol](protocol.md). Keep the fitted models fixed and
average statistics over seeds after calculating each seed's score.

Let \(D_t\) be the candidate score at target \(t\), with sample SD
\(\sigma_t\). Let \(\Delta_t=D_t-D_{\rm MC}\) on the common draws.
Before reading the threshold scan, set two gates for this development
comparison:

1. Require \(\sigma_t\le\sigma_{75}\), so a candidate cut does not
   increase the statistical width over the accepted working point.
2. Require \(\lvert\Delta_t^{\rm central}\rvert\le
   \operatorname{SD}(\Delta_{75})\). Use one fixed paired SD of the current
   comparison as the scale for a tolerable central departure. This is a
   diagnostic convention, not a calibrated physics tolerance or a
   significance test. Holding this bound fixed avoids rewarding cuts
   simply because their own MC residual is noisier.

Among eligible targets, maximize the central \(D_t\); prefer 75% on an
exact tie, then the smaller target. Also show the unrestricted maximum.
Report the shift and SD at each target, and compare the selected target
and the unrestricted maximum to 75% using the same draws. A different
central optimum alone is insufficient evidence for changing the working
point. Use the central 68% paired interval on the gain as a descriptive
stability check; it does not account for selecting among eight targets.

Reproduce the historical open-hard-band \(R_n\) objective on the existing
cut grid, including its separate SD ceiling. Report the bounded 2–4 GeV
hardness contrasts on the same archived MC population as a control.
The historical policy used the signed open-band candidate contrast on
development, whereas this test uses a shape score capped relative to the
archived linked-neutron MC. Keep those objectives and uncertainty units
distinct.
