"""Deterministic checks of the completed first-head diagnostic."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
R=Path(__file__).resolve().parents[2]; H=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'scripts'));sys.path.insert(0,str(R.parent))
from export_smash_rapidity import candidate_momentum

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
j=read(H/'results.json')
for key,p in [('counts',H/'counts.npz'),('heads',H/'measured_heads.npz'),('source',H/'run.py'),('design',H/'design.md')]:assert sha(p)==j['pins'][key],key
inputs=[]
for base,summary,ledger,key in [
 (R/'reports/rapidity_export_20261117/scan_results','scan.json','counts.npz','ledger_sha256'),
 (R/'reports/rapidity_export_20261117/joint_results_20261118','joint.json','joint_counts.npz','ledger_sha256'),
 (R/'reports/smash_architecture_20261112/even_result','summary.json','file_counts.npz','file_counts_sha256')]:
 expected=read(base/summary)[key];assert sha(base/ledger)==expected;inputs.append({'path':str(base/ledger),'sha256':expected})
with np.load(H/'counts.npz') as z,np.load(H/'measured_heads.npz') as heads:
 y=z['yields'];data=z['joint'];changes=z['head_changes'];weights=np.vstack([np.ones(len(z['content']),np.int64),z['weights']]);n=data.sum(axis=(-4,-3,-2,-1))
 np.testing.assert_array_equal(n[:,:,0],n[:,:,1]);np.testing.assert_array_equal(y.sum(axis=-1)[:,:,:,0],y.sum(axis=-1)[:,:,:,1:].sum(axis=-1))
 np.testing.assert_array_equal(y[:,:,0,0].sum(axis=-1),changes[:,:,0]);np.testing.assert_array_equal(y[:,:,1,0].sum(axis=-1),changes[:,:,0])
 # A direction-only control cannot change any event/candidate selection.
 np.testing.assert_array_equal(n[:,:,0,0],changes[:,:,2])
 same=np.trace(data[...,0,0,:,:],axis1=-2,axis2=-1)+np.trace(data[...,1,1,:,:],axis1=-2,axis2=-1)
 rate=100*np.tensordot(weights,same,axes=1)/np.tensordot(weights,n,axes=1)
 diff=(rate[:,:,1]-rate[:,:,0]).mean(axis=1)
 np.testing.assert_allclose(diff[0],j['scopes']['pooled']['paired_measured_minus_original_same_joint_pp']['value'],rtol=0,atol=1e-14)
 np.testing.assert_allclose(diff[1:].std(axis=0,ddof=1),j['scopes']['pooled']['paired_measured_minus_original_same_joint_pp']['file_sd'],rtol=0,atol=1e-14)
 unchanged_bin_moves=0
 for cid in z['content']:
  with np.load(R/'results/rapidity_export_20261117/s286_4525207/accepted'/cid/'kinematics.npz') as k:
   h=heads[cid];unchanged=h[:,3]==k['gnn_head_instance'];assert h.shape==(len(unchanged),7)
   for seed in j['seeds']:
    pre=f'dynamic_seed_{seed}_';q=candidate_momentum(k[pre+'energy_GeV'],h[:,4:]);edges=j['y_lab_edges'];oldy=k[pre+'y_lab'];oldpt=k[pre+'pT_GeV']
    changedbin=(np.searchsorted(edges,q['y_lab'])!=np.searchsorted(edges,oldy))|((q['pT_GeV']>=.5)!=(oldpt>=.5))
    unchanged_bin_moves+=int((unchanged&changedbin).sum())
 assert unchanged_bin_moves==0,unchanged_bin_moves
out={'state':'passed','files':j['files'],'unchanged_head_joint_bin_moves_all_candidates_all_seeds':unchanged_bin_moves,'checked':'output SHA; accepted input ledger SHA; candidate conservation; joint denominators; paired central and SD recomputation; unchanged-hit numerical-bin control','inputs':inputs}
(H/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
