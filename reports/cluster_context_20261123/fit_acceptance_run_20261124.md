# Приёмка реальных fit exports, 24 ноября 2026

Приняты девять полных 30-эпоховых context fits. Проверены 28 публикаций,
включая pilot, фактический `fit_submission/job_ids.tsv` и sacct для массивов
4548109, 4548133–4548136. Все сегменты COMPLETED/0:0, реальные JobIDRaw
совпали с публикациями; суммарно 124 594 GPU-секунды (34,6094 GPU·ч), без probe.
Проверки caps, источника, ролей, истории, LR, minima, selected checkpoint bytes
и восьми validation cuts прошли. Полное парное сравнение принято через
существующий `compare_fit_quality.py`. Исправлений схемы по данным не потребовалось.

Локальный каталог evidence:
`results/cluster_context_20261123/fits_evidence/`.
Для приёмки использованы распакованные publication triplets, прежний архив
распакован отдельно в `results/cluster_context_20261123/baseline_publications/`.
При разрыве сетевых соединений многопоточное скачивание заменено одним rsync;
прежние локальные загрузчики остановлены. Удалённые файлы, source и jobs не менялись.

Артефакты относительно `results/cluster_context_20261123/`:

- `fits_evidence/accepted_fits/fit_index.json`: SHA-256 `6c9ea019f7ded46a3028ea86ed4676f13f812fc3fadbb46e1277c29877c574b9`.
- `fits_evidence/accepted_fits/fit_acceptance.json`: `b5b109b61d4851a1bd8aa0a4eaa69a66ae677d179b9ff80fbe1d9b2115204dd0`.
- `fits_evidence/accepted_fits/paired_fit_quality.json`: `f10a67441a79feb012f3abc37a82c88bb632e85683bdbd9e8bada51bfc7e1f01`.
- `score_development_proposal/score_proposal.json`: `d1542ade999c9074677c5217d429543a6557b32001d5e59384f642820c766ecc`.
- Лог выполнения: `fit_acceptance_20261124.log`.

Предложение inference: tasks18–26, не более двух одновременно, V100,
один GPU/четыре CPU на задачу, 45 минут; верхняя сумма 6,75 GPU·ч. Оно содержит
точный argv для подачи и требует отдельной inference preflight; здесь sbatch
не выполнялся. Индекс указывает принятые реальные удалённые fit receipts.

На validation среднее по трём фолдам изменение native recall по seeds
42/123/456 составило +0,04119/+0,04058/+0,04034. BCE уменьшилась, Smooth L1
увеличилась во всех трёх средних. Это выборочная диагностика checkpoint-selection
данных, не результат responding-neutron efficiency или физический GO.
Выбранная энергетическая эпоха достигает границы бюджета (epoch29) в шести
из девяти fits; бюджет не продлевался. Tensor finite inspection и новый forward
не выполнялись; ограничения ранних resume witnesses сохранены в acceptance.

Эта запись заменяет прежний статус «финальные экспорты ещё не предоставлены»
в инструкции handoff. Development scoring ещё не принято; odd остаётся за
приёмкой development и фиксацией Rn policy. Новых unit tests и HPC test jobs нет.
