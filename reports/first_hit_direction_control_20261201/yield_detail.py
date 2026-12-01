from pathlib import Path
import json,numpy as np
H=Path(__file__).resolve().parent;j=json.loads((H/'results.json').read_text());s=j['scopes']['pooled'];a=np.asarray(s['candidate_yield_by_seed_method_pT_y']).mean(0);d=np.asarray(s['paired_measured_minus_original_yield']['value']);sd=np.asarray(s['paired_measured_minus_original_yield']['file_sd']);ratio=np.divide(100*d[0],a[0,0],out=np.full(25,np.nan),where=a[0,0]>0)
lines=['# Изменение выхода по y_lab','',
'Pooled S286 raw75; реконструированные кандидаты, все pT, среднее трёх seed. Бины шириной 0.1. Числа являются count на неизменных 1 180 595 обработанных событиях; дробная часть возникает из равного среднего seed. ± — парный whole-file bootstrap SD.','',
f'Диапазон абсолютного изменения по 25 бинам: {d[0].min():+.6f}…{d[0].max():+.6f} кандидата. Диапазон относительного изменения среди непустых original бинов: {np.nanmin(ratio):+.6f}…{np.nanmax(ratio):+.6f}%. Пустой original бин не даёт определённого относительного изменения.','',
'Три наиболее заполненных original бина:','',
'| y_lab | Original count | Measured-head count | Paired Δ count ± SD | Δ/original (%) |','|---|---:|---:|---:|---:|']
for b in np.argsort(a[0,0])[-3:][::-1]:lines.append(f"| [{j['y_lab_edges'][b]:.6f}, {j['y_lab_edges'][b+1]:.6f}) | {a[0,0,b]:.6f} | {a[1,0,b]:.6f} | {d[0,b]:+.6f} ± {sd[0,b]:.6f} | {ratio[b]:+.6f} |")
lines+=['','Крайние относительные/абсолютные изменения:','', '| y_lab | Original count | Measured-head count | Paired Δ count ± SD | Δ/original (%) |','|---|---:|---:|---:|---:|']
for b in dict.fromkeys([np.nanargmin(ratio),np.nanargmax(ratio),np.argmin(d[0]),np.argmax(d[0])]):lines.append(f"| [{j['y_lab_edges'][b]:.6f}, {j['y_lab_edges'][b+1]:.6f}) | {a[0,0,b]:.6f} | {a[1,0,b]:.6f} | {d[0,b]:+.6f} ± {sd[0,b]:.6f} | {ratio[b]:+.6f} |")
lines+=['','Все bins/scopes/pT-полосы и Q16/Q84 находятся в [candidate_y_lab.csv](candidate_y_lab.csv). Относительные экстремумы в редких хвостах не являются изменением общего выхода; общий выход кандидатов сохраняется точно для каждого файла/seed.']
(H/'yield_changes.md').write_text('\n'.join(lines)+'\n')
