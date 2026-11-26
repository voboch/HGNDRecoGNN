# Secondary-neutron contributions to HGND yields and spectral hardness

24 November 2026. Use the 1,180,595 SMASH development events and the
accepted 400 joint whole-file bootstrap draws. The archived links attach
recorded cells to MC tracks at scored surfaces. The energy in the CSV is
from MCTrack at production. Under the transport convention clarified on
26 November, a change of neutron kinematics creates a daughter track,
so the stored energy of the linked track applies at its recorded
crossing. The prompt first-entry reference requires identifying the
first crossing and verifying the timing condition. A separate incident
flux estimate also requires the zero-response population.

1. Count one neutron for each event/track with a link to a positive cell.
   Main domain: stored surfaces 5/6, matching the accepted neutron
   association. Check all saved surfaces separately. Divide by all
   processed events, including zero-response events. Compare tracks with
   MotherId = −1 and MotherId ≥ 0; retain unknown parent tags separately.
   Verify the primary counts by block against the accepted responders.
2. Reconstruct the two accepted candidate partitions, rebind their
   keys, and apply the original rules + ToF and frozen DynamicEdgeConv
   cuts (75% validation target, raw energy). Report separately candidates
   linked to primary neutrons only, to neutrons with a parent only, to
   both, and without a resolved neutron link in that surface domain.
   These are categories within the recorded neutron links; they may have
   accompanying non-neutron links. Report the effect of retaining the
   secondary-only group, then adding the mixed group. Count linked
   neutron tracks once separately from candidate multiplicity.
3. Use the existing soft band from 0.3 to 1 GeV and the open hard band
   starting at 2 GeV. Also report the bounded hard band 2–4 GeV and
   the intermediate and out-of-range yields. Keep the accepted truth-side
   inclusive lower boundary and reconstructed strict lower boundary.
   Compute \(R_n=N_{\rm hard}/N_{\rm soft}\) separately by potential and
   report signed contrast and paired changes for 90/0, 18/0 and 90/18.
   Recompute ratios within each draw and average model seeds inside
   each draw. No cut, band or trade-off is selected from this calculation.
4. Evaluate whether existing observables separate MC-defined groups.
   On GNN candidates with exclusively primary or exclusively secondary
   neutron links and no recorded non-neutron or unknown-parent link,
   compare score rank and retention at the already frozen cut in the
   common reconstructed window. Use primary as positive class, record
   class fractions, ROC AUC and average precision per seed. On the
   same candidate universe compare cluster size and reconstructed energy
   via score-independent distributions. This is a diagnostic on the
   development sample; MC ancestry labels are used only for evaluation.

Closed comparisons and material scope matter more than precision of
display. A track with a parent may be a descendant of a signal neutron;
the legacy export does not identify where or how it was produced.
Multiple equally plausible contributors remain explicit. No simulation
or model inference is required.
