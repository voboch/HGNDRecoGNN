# Повторение локального контроля

Используется готовая локальная среда `/opt/homebrew/Caskroom/miniconda/base/envs/pyg/bin/python` (Python 3.11, pandas/numpy/scipy/torch/torch_geometric/torch_cluster). Запускать из каталога отчёта либо передавать полный путь к run.py. Рабочий каталог не влияет на разрешение путей.

```sh
/opt/homebrew/Caskroom/miniconda/base/envs/pyg/bin/python run.py
/opt/homebrew/Caskroom/miniconda/base/envs/pyg/bin/python verify.py
/opt/homebrew/Caskroom/miniconda/base/envs/pyg/bin/python summarize.py
/opt/homebrew/Caskroom/miniconda/base/envs/pyg/bin/python yield_detail.py
```

При отсутствии любого из 572 raw/*.csv.gz `run.py` восстанавливает их из трёх локальных `HGNDRecoGNN/data/*.tar.gz` по сохранённой inventory.json, проверяет исходный SHA каждого hits/vacs CSV и затем заново проверяет распакованные bytes перед редукцией. При полном raw/ повторно архивы не читаются. raw/ исключён из Git локальным .gitignore. Вызовов сети/HPC/NCX нет. Результаты перезаписываются; исходные принятые sidecars/counters не изменяются.

`verify.py` проверяет SHA выходов и принятых входных ledgers, сохранение числа кандидатов/общих нейтронов, вновь вычисляет pooled paired shift и file SD из per-file матриц. Отдельно проверяет отсутствие joint-bin миграции среди кандидатов, сохранивших head Instance. Это исключает эффект cross-platform ULP на физический count в этом контроле.
