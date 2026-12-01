"""Local S286 first-head timing control, frozen graph, energy and raw75 cuts."""
from pathlib import Path
from io import BytesIO
from hashlib import sha256
import gzip,json,sys,tarfile,time
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from torch_geometric.nn import radius_graph
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'scripts')); sys.path.insert(0,str(ROOT.parent))
import audit_smash_sources as audit
from HGNDRecoGNN.data.smash_transfer import _ordered
from export_smash_rapidity import candidate_momentum
from HGNDRecoGNN.analysis.truth_reach import Y_CM
sys.path.insert(0,str(ROOT/'reports/rapidity_export_20261117'))
import scan

def sha(p): return sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def cluster_frame(frame):
    # Exact graph construction from data/smash_transfer.py::_pack_observables.
    frame,row,side=_ordered(frame)
    batch,uniques=pd.factorize(pd.MultiIndex.from_arrays([side,row]),sort=False)
    pos=torch.tensor(frame[['LayerId','RowId','ColumnId']].to_numpy(np.float32)); times=torch.tensor(frame[['fTime']].to_numpy(np.float32)); bt=torch.tensor(batch)
    spatial=radius_graph(pos,r=3.6,batch=bt,loop=True,max_num_neighbors=32)
    temporal=radius_graph(times,r=1.0,batch=bt,loop=True,max_num_neighbors=32)
    stride=len(frame)+1
    edges=spatial[:,torch.isin(spatial[0]*stride+spatial[1],temporal[0]*stride+temporal[1])].numpy()
    nc,labels=connected_components(csr_matrix((np.ones(edges.shape[1]),edges),shape=(len(frame),len(frame))),directed=False)
    cb=np.full(nc,-1,dtype=np.int64); cb[labels]=batch
    cp=np.r_[0,np.cumsum(np.bincount(cb,minlength=len(uniques)))]; nodes=np.bincount(batch)
    keys=np.column_stack([np.repeat([int(k[1]) for k in uniques],np.diff(cp)),np.arange(nc)-np.repeat(cp[:-1],np.diff(cp)),np.repeat([int(k[0]) for k in uniques],np.diff(cp))])
    return frame,labels,keys

def extract():
    inventory=read(HERE/'inventory.json'); plan=read(ROOT/'reports/first_hit_tof_20261110/plan.json'); rows={r['content']:r for r in plan['files']}; out=HERE/'raw'; out.mkdir(exist_ok=True)
    for rel,item in inventory.items():
        wanted=item['matched_raw']; n=0
        with tarfile.open(ROOT/rel,'r|gz') as t:
            for m in t:
                if m.name not in wanted: continue
                info=wanted[m.name]; raw=t.extractfile(m).read(); r=rows[info['cid']]
                assert sha256(raw).hexdigest()==r['sha256'][info['kind']],(info['cid'],info['kind'],'raw sha')
                p=out/(info['cid']+'_'+info['kind']+'.csv.gz');p.parent.mkdir(parents=True,exist_ok=True)
                with gzip.open(p,'wb',compresslevel=1) as f:f.write(raw)
                n+=1
        print('Extracted SHA-bound',rel,n,flush=True)

def main():
    start=time.monotonic(); torch.set_num_threads(2)
    # Recover missing raw inputs only from the three local, inventoried archives.
    raw_files=[HERE/'raw'/(r['content']+'_'+kind+'.csv.gz') for r in read(ROOT/'reports/first_hit_tof_20261110/plan.json')['files'] for kind in ('hits','vacs')]
    if not all(p.is_file() for p in raw_files):
        extract()
    # Verify decoded bytes on every invocation, including a resumed run.
    for r in read(ROOT/'reports/first_hit_tof_20261110/plan.json')['files']:
        for kind in ('hits','vacs'):
            p=HERE/'raw'/(r['content']+'_'+kind+'.csv.gz')
            with gzip.open(p,'rb') as f: assert sha256(f.read()).hexdigest()==r['sha256'][kind]
    print('Reused 572 SHA-verified raw CSVs',flush=True)
    plan={r['content']:r for r in read(ROOT/'reports/first_hit_tof_20261110/plan.json')['files']}
    kin=ROOT/'results/rapidity_export_20261117/s286_4525207/accepted'
    info=read(kin/'summary.json'); acceptance=read(kin/'acceptance.json'); assert sha(kin/'summary.json')==acceptance['summary_sha256']
    entries={r['content']:r for r in info['files']}
    policy=read(ROOT/'reports/smash_architecture_20261112/even_result/frozen_policy.json')
    with np.load(ROOT/'reports/rapidity_export_20261117/joint_results_20261118/joint_counts.npz') as z: oldjoint={k:z[k] for k in z.files}
    with np.load(ROOT/'reports/rapidity_export_20261117/scan_results/counts.npz') as z: oldscan={k:z[k] for k in z.files}
    with np.load(ROOT/'reports/smash_architecture_20261112/even_result/file_counts.npz') as z: oldarch={k:z[k] for k in z.files}
    ids=oldjoint['content']; tags=oldjoint['tags']; draws=np.vstack([np.ones(len(ids),np.int64),oldjoint['weights']]); np.testing.assert_array_equal(ids,oldarch['content'])
    yields=[]; joint=[]; changed=[]; records=[]; directions={}; close=[]; numerical_roundoff=[]
    rule_tar,rule_entries=scan.export_inputs(scan.arch.BENCHMARK/'export_4502291',list(plan.values()))
    with tarfile.open(rule_tar,'r:') as rules_archive:
      for fi,cid in enumerate(ids):
        r=plan[cid]; p=kin/cid/'kinematics.npz'; assert sha(p)==entries[cid]['output_sha256']
        with np.load(p) as zz:z={k:zz[k] for k in zz.files}
        hf=pd.read_csv(HERE/'raw'/(cid+'_hits.csv.gz')); vf=pd.read_csv(HERE/'raw'/(cid+'_vacs.csv.gz'))
        _,obs,_=audit.observe(hf,vf,r['member']+'_hits.csv')
        frame,labels,keys=cluster_frame(obs); nc=len(keys)
        np.testing.assert_array_equal(keys,z['gnn_keys']);np.testing.assert_array_equal(np.bincount(labels,minlength=nc),z['gnn_cluster_size'])
        index=pd.MultiIndex.from_frame(hf[['Row','Instance']]).get_indexer(pd.MultiIndex.from_frame(frame[['Row','Instance']]))
        assert (index>=0).all(); raw=hf.fTime.to_numpy()[index]; inp=frame.fTime.to_numpy(); instances=frame.Instance.to_numpy(np.int64)
        heads=[]
        for times in (raw,inp):
            ordered=np.lexsort((instances,times,labels)); unique,off=np.unique(labels[ordered],return_index=True);np.testing.assert_array_equal(unique,np.arange(nc));heads.append(ordered[off])
        orig,new=heads; xyz=frame[['fX','fY','fZ']].to_numpy(np.float64)
        for actual,expected in [(instances[orig],z['gnn_head_instance']),(xyz[orig],z['gnn_head_xyz_cm']),(raw[orig],z['gnn_time_original_ns']),(inp[orig],z['gnn_time_input_ns'])]:np.testing.assert_array_equal(actual,expected)
        direction=xyz[new]/(100*np.linalg.norm(xyz[new]/100,axis=1)[:,None])
        direction[orig==new]=z['gnn_direction'][orig==new]  # isolate changed hit identities
        directions[cid]=np.column_stack([keys,instances[new],direction])
        differs=orig!=new
        primary=scan.arch.PRIMARY/'result'/cid/'neutrons.npz'; primary_record=read(scan.arch.PRIMARY/'result/summary.json'); record=next(x for x in primary_record['files'] if x['content']==cid)
        raw_n=scan.arch.accepted.checked(primary,record['files']['neutrons.npz'])
        rule_raw=rules_archive.extractfile(rule_entries[cid]['member']).read();assert sha256(rule_raw).hexdigest()==rule_entries[cid]['sha256']
        with np.load(BytesIO(raw_n)) as n,np.load(BytesIO(rule_raw)) as ru:
            objects=pd.MultiIndex.from_arrays([n['Row'],n['Id']]); rk=np.column_stack([z['rules_keys'],np.zeros(len(ru['rows']),np.int64)])
            graphs=[scan.arch.accepted.edge_indices(ru['edges'],objects,rk),scan.arch.accepted.edge_indices(n['observed_edges'],objects,keys)]
            isolated=[scan.arch.isolation(p,c,len(n['Row']),len(kk)) for (p,c),kk in zip(graphs,[rk,keys])]
            scope=n['in_rectangle'] & (n['Row']<r['processed_span']) & (n['Ekin']>=.3) & (n['Ekin']<4)
            common=np.flatnonzero(scope & (isolated[0]>=0) & (isolated[1]>=0))
            file_y=[]; file_j=[];file_change=[];file_cl=[]
            for si,seed in enumerate(scan.arch.SEEDS):
                prefix=f'dynamic_seed_{seed}_';e=z[prefix+'energy_GeV'];score=z[prefix+'score'];fold=entries[cid]['candidates']['dynamic_scores']['evaluation_fold']
                # Frozen 75% validation policy; no fit or energy change.
                cut=policy['cuts'][f'student_dynedge/{fold}/{seed}']; keep=(score>cut)&(e>.3)&(e<4)
                old=candidate_momentum(e,z['gnn_direction']); newq=candidate_momentum(e,direction)
                delta={}
                for name in ('y_lab','pT_GeV','y_nn_cm'):
                    delta[name]=float(np.nanmax(np.abs(old[name]-z[prefix+name])))
                    # Cross-platform libm roundoff only: require < 8 float64 eps
                    # scaled to the saved number. Physics selections remain exact.
                    np.testing.assert_allclose(old[name],z[prefix+name],rtol=8*np.finfo(float).eps,atol=8*np.finfo(float).eps,equal_nan=True)
                    old[name]=z[prefix+name]  # authoritative accepted original
                numerical_roundoff.append({'content':cid,'seed':seed,'max_abs':delta})
                # Exact raw70 original reconciliation with accepted candidate y and joint bins.
                k70=z[prefix+'keep70']&(e>.3)&(e<4)
                np.testing.assert_array_equal(scan.histogram(old['y_nn_cm'],old['pT_GeV'],k70),oldscan['candidates'][fi,si,1,0])
                keep70pairs=common[z['rules_selection'][isolated[0][common]]&k70[isolated[1][common]]]
                def matrices(pairs,qq):
                    out=[]
                    for p0 in (pairs,pairs[n['qualifying_native'][pairs]]):
                        cl=isolated[1][p0]; m=np.zeros((2,2,25,25),np.int64)
                        for tp in range(2):
                            for rp in range(2):
                                mask=((z['neutron_pT_GeV'][p0]>=.5)==bool(tp))&((qq['pT_GeV'][cl]>=.5)==bool(rp))
                                m[tp,rp]=np.histogram2d(z['neutron_y_nn_cm'][p0][mask],qq['y_nn_cm'][cl][mask],bins=(scan.EDGES,scan.EDGES))[0]
                        assert m.sum()==len(p0)
                        out.append(m)
                    return np.asarray(out)
                np.testing.assert_array_equal(matrices(keep70pairs,old),oldjoint['joint_migration'][fi,si,1])
                # raw75 count closure to the saved all-band candidate counter.
                band=scan.arch.candidate_bands(e,score>cut,z['gnn_native_label'].astype(bool))
                np.testing.assert_array_equal(band,oldarch['alternative_candidate_counts'][fi,si,1,list(scan.arch.TARGETS).index('75')])
                pairs=common[z['rules_selection'][isolated[0][common]]&keep[isolated[1][common]]]
                file_y.append([scan.histogram(q['y_nn_cm'],q['pT_GeV'],keep) for q in (old,newq)])
                file_j.append([matrices(pairs,q) for q in (old,newq)])
                file_change.append([int(keep.sum()),int((keep&differs).sum()),len(pairs),int(differs[isolated[1][pairs]].sum())])
            yields.append(file_y);joint.append(file_j);changed.append(file_change);close.append(cid)
        records.append({'content':cid,'events':r['processed_span'],'candidates':nc,'changed_heads':int(differs.sum()),'hits':len(frame),'kinematics_sha256':sha(p),'closure':'exact keys/sizes/original heads/xyz/times/raw70 y+joint/raw75 bands; recomputed momentum y/pT cross-platform ULP bound recorded separately'})
        if (fi+1)%10==0:print('Reduced',fi+1,'/286',round(time.monotonic()-start,1),'s',flush=True)
    data=np.asarray(joint); yy=np.asarray(yields); ch=np.asarray(changed)
    np.savez_compressed(HERE/'counts.npz',content=ids,tags=tags,weights=draws[1:],yields=yy,joint=data,head_changes=ch)
    np.savez_compressed(HERE/'measured_heads.npz',**directions)
    scopes={}
    for tag in ('pooled',*scan.arch.TAGS.values()):
        mask=np.ones(len(ids),bool) if tag=='pooled' else tags==tag
        y=np.tensordot(draws[:,mask],yy[mask],axes=1)
        same=np.trace(data[...,0,0,:,:],axis1=-2,axis2=-1)+np.trace(data[...,1,1,:,:],axis1=-2,axis2=-1)
        n=data.sum(axis=(-4,-3,-2,-1));num=np.tensordot(draws[:,mask],same[mask],axes=1);den=np.tensordot(draws[:,mask],n[mask],axes=1)
        rate=100*scan.ratio(num,den)
        scopes[tag]={'candidate_yield_by_seed_method_pT_y':y[0].tolist(),'paired_measured_minus_original_yield':scan.interval_fields((y[:,:,1]-y[:,:,0]).mean(axis=1)),
            'common_counts_by_seed_method_cohort':den[0].tolist(),'same_joint_bin_numerator_by_seed_method_cohort':num[0].tolist(),
            'same_joint_bin_percent':scan.interval_fields(rate.mean(axis=1)),
            'same_joint_bin_percent_by_seed':scan.interval_fields(rate),
            'paired_measured_minus_original_same_joint_pp':scan.interval_fields((rate[:,:,1]-rate[:,:,0]).mean(axis=1)),
            'paired_measured_minus_original_same_joint_pp_by_seed':scan.interval_fields(rate[:,:,1]-rate[:,:,0]),'head_changes_by_seed':ch[mask].sum(axis=0).tolist()}
    write(HERE/'results.json',{'state':'complete','scope':'retrospective S286 development; geometric direct-primary diagnostic; fixed raw75; not full front-entry signal efficiency',
        'files':len(ids),'events':sum(r['events'] for r in records),'candidates':sum(r['candidates'] for r in records),'hits':sum(r['hits'] for r in records),'changed_heads':sum(r['changed_heads'] for r in records),
        'seeds':list(scan.arch.SEEDS),'methods':['original_head','measured_time_head'],'cohorts':['common_selected_isolated','native_qualifying_subset'],
        'y_lab_edges':(scan.EDGES+Y_CM).tolist(),'y_nn_cm_edges':scan.EDGES.tolist(),'pT_break_GeV':.5,'energy_GeV':'0.3 < raw T < 4 fixed for both directions',
        'file_draws':400,'file_sd':'paired whole-content stratified draws; ddof=1; ratios computed per seed/draw then equal seed average',
        'scopes':scopes,'files_checked':records,'pins':{'policy':sha(ROOT/'reports/smash_architecture_20261112/even_result/frozen_policy.json'),'kinematics_acceptance':sha(kin/'acceptance.json'),'counts':sha(HERE/'counts.npz'),'heads':sha(HERE/'measured_heads.npz'),'source':sha(__file__),'design':sha(HERE/'design.md')},'cross_platform_original_recompute_roundoff':numerical_roundoff,'elapsed_seconds':time.monotonic()-start})
    print('COMPLETE',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
