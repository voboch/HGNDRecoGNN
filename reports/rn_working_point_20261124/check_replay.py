"""Check the new operating-point reduction against the previous accepted sample."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
reports=here.parent
read=lambda path:json.loads(path.read_text())
def same(a,b):
    np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=0,atol=1e-10,equal_nan=True)
current=read(here/'closure70.json')
old=read(reports/'final_model_comparison_20261117/even.json')
for key in ('rules_energy','first_hit_energy'):
    for band,row in old[key].items():
        for k in ('true_range_GeV','n_by_seed'):
            same(current[key][band][k],row[k])
        for name in ('mae_MeV','bias_MeV','median_relative_error_percent','central_half_width_percent'):
            for model,metric in row[name].items():
                if model=='paired_gnn_minus_reference':
                    continue
                for field in ('value','file_sd','q16','q84'):
                    same(current[key][band][name][model][field],metric[field])
resp=read(reports/'responding_neutron_efficiency_20261123/results.json')['scopes']['all_linked']
same(current['responders']['counts_by_seed_method_field'],resp['counts_by_seed_method_field'])
kin=read(reports/'kinematic_components_20261123/results/comparison.json')
for k in ('value','file_sd','q16','q84'):
    same(current['kinematics']['components'][k],kin['components'][k])
    rapid=read(reports/'rapidity_export_20261117/scan_results/scan.json')['scopes']['pooled']
    for name in ('candidate_yield_per_event_per_rapidity','mc_n_over_p'):
        same(current['rapidity'][name][k],rapid[name][k])
    same(np.array(current['rapidity']['geometric_rates_percent'][k],dtype=float)[:,:,0],np.array(rapid['geometric_rates_percent'][k],dtype=float)[:,:1,0])
    joint=read(reports/'rapidity_export_20261117/joint_results_20261118/joint.json')['scopes']['pooled']
    same(current['joint_pt'][k],np.array(joint['pT_transition_percent'][k])[:,0])
local=read(reports/'local_response_diagnostics_20261118/results/results.json')['scopes']['pooled']
for cat,row in current['local']['multiplicity'].items():
    for rate,models in row['rates'].items():
        for model,values in models.items():
            same(values['value'],local['multiplicity'][cat]['rates'][rate][model]['value'])
same(current['local']['seed_selection']['same_across_seeds']['n_by_seed'],local['energy']['same_across_seeds']['n_by_seed'])
for yi, per_pt in enumerate(current['local']['energy_by_y_pT']):
    for pi, row in enumerate(per_pt):
        original=local['energy']['by_y_pT'][yi][pi]
        same(row['n_by_seed'],original['n_by_seed'])
        same(row['metrics']['mae_MeV']['gnn_minus_rules']['value'],original['metrics']['mae_MeV']['gnn_minus_rules']['value'])
print('Historical operating point reproduced across the full slide comparison.')
