from pathlib import Path
import tarfile,json,time
R=Path(__file__).resolve().parents[2]; O=Path(__file__).resolve().parent
plan=json.loads((R/'reports/first_hit_tof_20261110/plan.json').read_text()); records={r['content']:r for r in plan['files']}; result={}
start=time.monotonic()
for p in (R/'data').glob('*.tar.gz'):
 tag=p.name.split('_')[-1].split('.')[0]; found={}; total=0
 with tarfile.open(p,'r|gz') as t:
  for m in t:
   total+=1
   parts=m.name.split('/'); cid=tag+'/'+('/'.join(parts[-2:]).removesuffix('_hits.csv').removesuffix('_vacs.csv'))
   if cid in records and (m.name.endswith('_hits.csv') or m.name.endswith('_vacs.csv')): found[m.name]={'bytes':m.size,'cid':cid,'kind':'hits' if m.name.endswith('_hits.csv') else 'vacs'}
 result[str(p.relative_to(R))]={'members':total,'matched_raw':found}; print(tag,total,len(found),time.monotonic()-start,flush=True)
 (O/'inventory.json').write_text(json.dumps(result,indent=2))
