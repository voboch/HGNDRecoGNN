# Выбор первого хита по размытому времени: локальный S286 контроль

Frozen raw75, development/retrospective: 286 файлов, 1 180 595 обработанных событий, 1 798 225 кандидатов и 5 833 940 retained hits. Ни энергия GNN, ни score cuts, ни события/кандидаты/прямые MC-связи не менялись. В обоих вариантах выбирался retained hit с минимальным временем, Instance разрешает равенство; изменён только выбор original → measured (тот же сохранённый Gaussian jitter 150 ps). Направление задаётся лучом от начала координат к выбранному hit. Пользовательское разрешение — локальный контроль, без HPC/NCX, обучения и commits.

229 518 кандидатов (12.764%) меняют head Instance. Среди выбранных raw75 их 80 830 / 80 963 / 81 109 из 328 219 / 328 285 / 328 110 (seed 42/123/456; 24.627–24.720%). Число выбранных кандидатов точно сохраняется. Общая y_lab проекция меняется с максимальным средним по seed модулем 21.67 ± 13.99 кандидата в бине [1.93925, 2.03925]. Это paired whole-file bootstrap SD; все 25 бинов, pT-полосы и potentials — в candidate_y_lab.csv. Через границу pT=0.5 GeV/c результирующий поток равен +198 кандидатов в верхнюю полосу (равное среднее seed), при сохранении общего выхода.

Общие нейтроны — прежние выбранные обоими методами изолированные прямые связи с геометрическими MC первичными при 0.3≤Ttrue<4 GeV. Это условная миграция, не эффективность нового полного prompt front-entry neutron signal. Для обоих направлений удерживаются одни и те же нейтроны. Состояния: прежние 25 бинов y и pT ниже/от 0.5 GeV/c. Сдвиг y_CM→y_lab общий для MC и reconstruction, поэтому совместная миграция эквивалентна.

400 прежних совместных content-file bootstrap draws внутри potential/part. Отношения вычислены по seed/draw, затем равное среднее трёх seed. ± означает SD(ddof=1); Q16/Q84 сохранены отдельно. Это fixed-model file uncertainty, не training-seed error.

| Scope | Общие нейтроны, seeds 42/123/456 | Original same joint bin (%) | Measured same joint bin (%) | Paired Δ (п.п.), SD | Q16–Q84 (п.п.) |
|---|---:|---:|---:|---:|---:|
| pooled | 56500 / 56494 / 56590 | 75.600887 | 75.487679 | -0.113208 ± 0.042717 | -0.152027…-0.073471 |
| zeroSpot | 19164 / 19155 / 19193 | 75.631202 | 75.545995 | -0.085207 ± 0.065031 | -0.140954…-0.008714 |
| defaultSpot | 19774 / 19792 / 19816 | 75.708058 | 75.617108 | -0.090950 ± 0.071957 | -0.160467…-0.026975 |
| bigSpot | 17562 / 17547 / 17581 | 75.446993 | 75.278115 | -0.168878 ± 0.076219 | -0.248527…-0.094289 |

На native-qualified subset pooled: 77.201863% → 77.085678%; Δ=−0.116185 ± 0.043774 п.п., Q16/Q84 [−0.155071, −0.072899], N=54 199 /54 186 /54 273. На основной pooled когорте сдвиги по seed −0.127434 /−0.081425 /−0.130765 п.п.; все три отрицательны. Изменение выбора первого хита даёт небольшое снижение удержания данного joint bin на этой development популяции. Этот контроль не устанавливает физическую правильность original-time выбора, поскольку original время до detector smearing недоступно в эксперименте.

Original closure выполнен на всех 286 файлах и трёх seed: точные candidate keys, cluster sizes, head Instance/xyz/original+input times; точные raw70 accepted candidate-y histograms и обе joint migration cohorts; точные raw75 accepted candidate-band counters. Пересчёт y/pT на macOS имеет разницу libm до 6.66e−16 относительно Linux sidecars; original взят из принятого sidecar. Неизменные head используют прежнее direction; отдельная проверка не нашла ни одного bin move среди неизменных heads. Физические cuts и сохранённые целочисленные counters совпадают точно.

Три локальные остановки до полного reduction: неверное имя import; strict float equality на первом файле (libm ULP); неверное имя ledger key. Логи сохранены как import_attempt.log, roundoff_attempt.log, schema_attempt.log. Архивы прочитаны и SHA-проверены один раз. Первый полный reduction занял 44.6 s (completed_attempt_1.log). После добавления восстановления отсутствующего raw/ и уточнения записи о ULP выполнен повторный полный проверочный запуск текущего source за 46.7 s; run.log завершён COMPLETE, source SHA обновлён. Результат по числам не изменился. Новый scan/cut/model fit не выполнялся. Формальная независимая научная приёмка и clean committed-base gates не заявляются.

Артефакты: yield_changes.md (диапазоны y_lab и три наиболее заполненных бина); design.md; run.py; inventory.json/log; results.json; counts.npz (per-file/yields/joint/shared draws); measured_heads.npz (candidate keys, measured head Instance, direction); candidate_y_lab.csv; verify.py и verification.json. Первичные SHA-bound CSV сохранены в raw/ для воспроизведения. Общий план, слайды и статья не изменялись.
