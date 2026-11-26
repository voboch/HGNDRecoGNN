"""Rebuild the presentation observables with the previously frozen Rn working point."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.insert(0, str(REPORTS / 'cluster_context_20261123'))
import compare_reconstruction as rec
import secondary_development as sec
import rn_reduce as rn

# Import shared functions without replacing another module called 'reduce'.
import importlib.util
def module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

diag = module('cluster_diagnostic', REPORTS/'local_response_diagnostics_20261118/reduce.py')
final = module('selected_architecture', REPORTS/'final_model_comparison_20261117/reduce_final.py')
scan = sec.kin.scan
kin = sec.kin


def measure(target, output):
    package, plan, resp, records, sidecars, baseline, provenance = rec.pinned_inputs()
    policy = rec.read(rn.HIST/'even_result/frozen_policy.json', rn.POLICY_SHA)
    rec.need(target in ('70', policy['selected_targets'][rn.BASELINE]), 'Unknown operating point')
    hist = rn.historical('even')
    original_counts = hist['candidate_counts' if target=='70' else 'alternative_candidate_counts'][:,:,hist['baseline_index']]
    if target != '70':
        original_counts = original_counts[:,:,rn.TARGETS.index(target)]
    ids, draws, events = (resp[k] for k in ('content','draws','events'))
    np.testing.assert_array_equal(ids,hist['content'])
    np.testing.assert_array_equal(draws,hist['draws'])
    weights = np.vstack((np.ones(len(ids),int),draws))
    launch = rec.read(REPORTS/'rapidity_export_20261117/launch.json')
    oldplan = rec.read(rec.ROOT/launch['historical_plan'], launch['historical_plan_sha256'])['files']
    path, members = scan.export_inputs(rec.arch.BENCHMARK/'export_4502291',oldplan)
    fcounts, mult, kine, matrix, primary, covered, yields, matched, stable, tofsets, lowlinks = ([] for _ in range(11))
    cuts = {f'{f}/{s}':v['cuts'][target] for (f,s),(_,v) in baseline.items()}
    if target != '70':
        rec.need(all(policy['cuts']['student_dynedge/'+key]==value for key,value in cuts.items()),'Frozen cuts differ')
    with tarfile.open(path) as tar:
        for i,cid in enumerate(ids):
            record, side = records[cid], sidecars[cid]
            span = int(events[i])
            fold = side['candidates']['dynamic_scores']['evaluation_fold']
            ruledata = tar.extractfile(members[cid]['member']).read()
            rec.need(sha256(ruledata).hexdigest()==members[cid]['sha256'],'Rules changed')
            with np.load(BytesIO(rec.arch.accepted.checked(rec.KIN/cid/'kinematics.npz',side['output_sha256']))) as z, np.load(BytesIO(ruledata)) as ru, np.load(BytesIO(rec.arch.accepted.checked(rec.arch.PRIMARY/'result'/cid/'neutrons.npz',record['files']['neutrons.npz']))) as n:
                obj = rec.pd.MultiIndex.from_arrays([n['Row'],n['Id']])
                gkeys = np.column_stack([n['cluster_row'],n['cluster_local_id'],n['cluster_side']])
                np.testing.assert_array_equal(gkeys,z['gnn_keys'])
                rkeys = np.column_stack([z['rules_keys'], np.zeros(len(ru['rows']),int)])
                np.testing.assert_array_equal(z['rules_selection'],ru['selected'])
                np.testing.assert_array_equal(z['rules_energy_GeV'],ru['energy'])
                graphs = [rec.arch.accepted.edge_indices(ru['edges'],obj,rkeys),rec.arch.accepted.edge_indices(n['observed_edges'],obj,gkeys)]
                isolated = [rec.arch.isolation(*g,len(obj),len(k)) for g,k in zip(graphs,(rkeys,gkeys))]
                e, y, pt = n['Ekin'],z['neutron_y_nn_cm'],z['neutron_pT_GeV']
                geo = n['in_rectangle'] & (n['Row'] < span)
                nt = geo & (e>=.3) & (e<4)
                proton = z['proton_in_rectangle'] & (z['proton_Row']<span) & (z['proton_Ekin']>=.3) & (z['proton_Ekin']<4)
                primary.append(np.stack([scan.histogram(y,pt,nt),scan.histogram(z['proton_y_nn_cm'],z['proton_pT_GeV'],proton)]))
                common = np.flatnonzero(nt & (isolated[0]>=0) & (isolated[1]>=0))
                kept_ids, rows_by_seed = [], []
                fc,fm,fk,fx,fg,fy,ft,fl = ([] for _ in range(8))
                for si,seed in enumerate(rec.SEEDS):
                    pref=f'dynamic_seed_{seed}_'
                    es=[ru['energy'],z[pref+'energy_GeV']]
                    ys=[z['rules_y_nn_cm'],z[pref+'y_nn_cm']]
                    pts=[z['rules_pT_GeV'],z[pref+'pT_GeV']]
                    sc = z[pref+'score']
                    cut = baseline[fold,int(seed)][1]['cuts']
                    np.testing.assert_array_equal(sc>cut['70'],z[pref+'keep70'])
                    passed=sc>cuts[f'{fold}/{seed}']
                    np.testing.assert_array_equal(rec.arch.candidate_bands(es[1],passed,z['gnn_native_label'].astype(bool)),original_counts[i,si])
                    masks=[ru['selected'],passed & (es[1]>.3) & (es[1]<4)]
                    rc,mc,gr,yr,ll = [],[],[],[],[]
                    for graph,keys,mask,ry,rpt in zip(graphs,(rkeys,gkeys),masks,ys,pts):
                        a,b=sec.counters(n,keys,graph,mask,span)
                        mc.append(a[0])
                        response=rec.responders.match_counts(graph,mask,n['raw_hit'],n['observed_hit'],(n['Row']<span,geo,nt))
                        np.testing.assert_array_equal(response[0],b.sum(axis=0))
                        rc.append(response)
                        p,c=graph
                        have=np.bincount(p[mask[c]],minlength=len(obj))>0
                        gr.append(scan.histogram(y,pt,nt & have))
                        yr.append(scan.histogram(ry,rpt,mask))
                        low=mask & (ry>=.1) & (ry<.2) & (rpt<.5)
                        links=np.bincount(c[geo[p]],minlength=len(keys))>0
                        ll.append([low.sum(),(low & links).sum()])
                    pair=common[masks[0][isolated[0][common]] & masks[1][isolated[1][common]]]
                    pr,pg=(v[pair] for v in isolated)
                    sample=np.column_stack([y[pair],pt[pair],e[pair],es[0][pr],es[1][pg]])
                    kept_ids.append(pair); rows_by_seed.append(sample)
                    energy_pair=(es[0][pr],es[1][pg])
                    directions=(z['rules_direction'][pr],z['gnn_direction'][pg])
                    km,mt=[],[]
                    for ei,di in [(0,0),(1,0),(0,1),(1,1)]:
                        momentum=kin.candidate_momentum(energy_pair[ei],directions[di])
                        yy,pp=momentum['y_nn_cm'],momentum['pT_GeV']
                        joint=kin.migration(y[pair],pt[pair],yy,pp)
                        residual=yy-y[pair]
                        km.append([len(pair),np.abs(residual).sum(),residual.sum(),joint[0,0].trace()+joint[1,1].trace()])
                        if ei==di:
                            np.testing.assert_allclose(yy,ys[ei][(pr,pg)[ei]],atol=1e-12,rtol=0)
                            mt.append(joint.sum(axis=(-1,-2)))
                    # The first-hit control follows the original native-qualified
                    # isolated truth population, before any reconstructed energy cut.
                    q=np.flatnonzero(geo & n['qualifying_native'] & (isolated[1]>=0))
                    cl=isolated[1][q]
                    if len(cl):
                        length=z['gnn_length_m'][cl]
                        orig,ok,_,_=final.tof(z['gnn_time_original_ns'][cl],length)
                        jitter,okj,_,_=final.tof(z['gnn_time_input_ns'][cl],length)
                        accept=passed[cl] & ok & okj
                        ft.append(np.column_stack([e[q][accept],orig[accept],jitter[accept],es[1][cl][accept]]))
                    else:
                        ft.append(np.empty((0,4)))
                    fc.append(rc);fm.append(mc);fg.append(gr);fy.append(yr);fk.append(km);fx.append(mt);fl.append(ll)
                all3=np.intersect1d(np.intersect1d(*kept_ids[:2]),kept_ids[2])
                stable.append([np.isin(v,all3) for v in kept_ids]); matched.append(rows_by_seed); tofsets.append(ft)
                for out,block in zip((fcounts,mult,kine,matrix,covered,yields,lowlinks),(fc,fm,fk,fx,fg,fy,fl)):
                    out.append(block)
    files=[np.repeat(np.arange(len(ids)),[len(x) for x in perfile]) for perfile in zip(*matched)]
    samples=[np.concatenate(perfile) for perfile in zip(*matched)]
    stable=[np.concatenate(perfile) for perfile in zip(*stable)]
    def energy(masks):
        return diag.energy_row((samples,files),masks,weights)
    def total(blocks):
        return np.tensordot(weights,np.asarray(blocks),axes=1)
    def avg(values):
        return scan.interval_fields(values.mean(axis=1))
    g=total(covered); den=total(primary); yy=total(yields); count=weights@events
    gcov=100*scan.ratio(g,den[:,None,None,0])
    globalcov=100*scan.ratio(g[:,:,:,0].sum(axis=-1),den[:,0,0].sum(axis=-1)[:,None,None])
    rapid=dict(geometric_rates_percent=avg(gcov[:,:,:,None]),paired_dynamic_minus_rules_geometric_pp=avg((gcov[:,:,1]-gcov[:,:,0])[:,:,None]),
               candidate_yield_per_event_per_rapidity=avg(yy/count[:,None,None,None,None]/np.diff(scan.EDGES)),
               mc_n_over_p=scan.interval_fields(scan.ratio(den[:,0],den[:,1])),integrated_coverage=avg(globalcov))
    n=total(kine); k=scan.ratio(n[...,1:],n[...,:1]); k[...,2]*=100
    changes={key:kin.summary(k[:,:,a]-k[:,:,b]) for key,a,b in [('energy_at_rules_direction',1,0),('energy_at_GNN_direction',3,2),('direction_at_ToF_energy',2,0),('direction_at_GNN_energy',3,1),('GNN_minus_rules',3,0)]}
    m=total(matrix); transitions=avg(100*scan.ratio(m,m.sum(axis=-1,keepdims=True)))
    ll=total(lowlinks); link=avg(100*scan.ratio(ll[...,1],ll[...,0]))
    mm=total(mult); f={name:mm[...,j] for j,name in enumerate(sec.FIELDS)}
    multi={cat:{'rates':{key:diag.paired(100*scan.ratio(f[num][...,j],f[denom][...,j])) for key,num,denom in [('miss_percent','miss','truth'),('split_percent','split','truth'),('merge_percent','merge','candidates')]}} for j,cat in enumerate(sec.STATES)}
    bands=lambda pt:[(s[:,1]>=.5)==bool(pt) for s in samples]
    local=dict(seeds=rec.SEEDS,y_edges=scan.EDGES.tolist(),multiplicity=multi,seed_selection={'same_across_seeds':energy(stable)},
               energy_by_pT=[energy(bands(pt)) for pt in range(2)],
               energy_by_y_pT=[[energy([mask & (s[:,0]>=lo) & (s[:,0]<hi) for s,mask in zip(samples,bands(pt))]) for pt in range(2)] for lo,hi in zip(scan.EDGES[:-1],scan.EDGES[1:])])
    e_summary=final.energy_response([[s[:,2:] for s in row] for row in matched],weights,('rules','gnn'))
    response=rec.responders.rate_stats(np.asarray(fcounts),weights)['all_linked']
    result=dict(target=target,policy_sha256=rn.POLICY_SHA,cuts=cuts,events=int(events.sum()),provenance=provenance,
                population='development, 400 paired whole-file resamples; three seed estimates averaged in each draw',
                local=local, rules_energy=e_summary, first_hit_energy=final.energy_response(tofsets,weights,('original_tof','jittered_tof','gnn')),
                responders=response,low_link_fraction=link,rapidity=rapid,joint_pt=transitions,
                kinematics={'counts_by_seed':n[0,:,0,0].astype(int).tolist(),'components':kin.summary(k),'paired_changes':changes},
                source_sha256=rec.sha(Path(__file__)))
    rec.write(output,result)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('target',choices=['70','75'])
    p.add_argument('output',type=Path)
    args=p.parse_args()
    rec.need(not args.output.exists(),'Output exists')
    measure(args.target,args.output)
