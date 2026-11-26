# Текущая SMASH-продукция · комплект выгрузки для ncx

18 ноября 2026. Источники — текущие принятые S286-события Xe+Cs при
2,87 ГэВ на нуклон. ROOT-пути получены из старых журналов конвертации
через принятый первичный CSV. У всех 286 записей найден единственный путь.
Физическая привязка ROOT к принятым событиям остаётся проверкой первой
выгрузки. Текущий mount `/scratch2/vboch/` даёт доступ к коду и выходам,
а ROOT читаются на ncx по `/scratch2/shabanov/Simulation/...`.

По списку каталогов пользователя пути обновлены для этой же продукции

| Настройка | Текущий каталог внутри `/scratch2/shabanov/Simulation/` |
|---|---|
| 0 МэВ (`zeroSpot`) | `Smash_XeCs_2870MeV_Spot0MeV_NoAbsorber/` |
| 18 МэВ (`defaultSpot`) | `Smash_XeCs_2870MeV_Spot18MeV_NoAbsorber/` |
| 90 МэВ (`bigSpot`) | `Smash_XeCs_2870MeV_Spot90MeV_NoAbsorber/` |

Имена ROOT сохранены по историческим журналам. Манифест предполагает их
непосредственно внутри указанных каталогов. Драйвер проверяет наличие всех
входов перед конвертацией. Точные имена и вложенность ещё требуют проверки
на ncx. Исходные пути сохранены в `historical_input` для прослеживаемости.

В окружении BmnRoot, совместимом с этой продукцией, из каталога комплекта
на выделенном вычислительном узле выполнить ограниченную выгрузку.

```sh
source /nica/bmn1/karpushkin/bmn/bmnrootVersions/bmnroot_dev/build/config.sh

python3 scripts/run_bmn_response_export.py \
  --manifest reports/response_export_20261118/input_pilot_ncx.json \
  --config reports/response_export_20261118/branch_map_current.json \
  --inspect --output /scratch2/vboch/data/response_20261118/inventory

python3 scripts/run_bmn_response_export.py \
  --manifest reports/response_export_20261118/input_pilot_ncx.json \
  --config reports/response_export_20261118/branch_map_current.json \
  --max-events 100 --output /scratch2/vboch/data/response_20261118/pilot
```

Путь config.sh взят из реального старого драйвера. Если используется другая
сборка, указать фактический config.sh этой продукции. Локальная macOS-сборка
ROOT не содержит словарей BmnRoot, Linux-библиотеки через mount в неё
не загружаются. `--inspect` и первый export должны показать реальные
доступные ветви и методы на ncx.

После проверки пилота полный реестр для той же продукции уже подготовлен.

```sh
python3 scripts/run_bmn_response_export.py \
  --manifest reports/response_export_20261118/inputs_s286_ncx.json \
  --config reports/response_export_20261118/branch_map_current.json \
  --output /scratch2/vboch/data/response_20261118/full
```

Каждый ROOT-файл получает свой каталог по принятому content. Выгружаются
все MCTrack и родословная, точки HGND/TOF/tracking, хиты и ссылки, все
события и маска прежнего processed span. Неопределённые коллекции и
поверхности имеют явный статус. Сохранённые MC point counters нужны
для проверки, заполнены ли они в этой продукции. Они ещё не заменяют
отсутствующую стенку в протонном отборе.

Протонный редуктор для полного первого файла

```sh
python3 scripts/select_bmn_proton_reach.py \
  --input /scratch2/vboch/data/response_20261118/full/bigSpot/10943245/0001 \
  --output /scratch2/vboch/data/response_20261118/proton_reach/bigSpot/10943245/0001 \
  --rapidity-grid reports/response_export_20261118/rapidity_grid.json \
  --beam-kinetic 2.87
```

Редукция требует pandas и NumPy и может выполняться отдельно от PyROOT.
Критерий — первичный MC-протон в общей сетке знаковой быстроты с прямой
транспортной точкой TOF400 или TOF700. Обе стенки дают одну строку трека.
Tracking reach, потомки и unknown сохраняются отдельно. Это приближённый
учёт транспортной приёмки BM@N. Для физической регистрации ещё нужны
эффективности хитов, tracking, matching и PID.

Полные определения и схема CSV — `docs/response_export_ncx_20261118.md`.
`SHA256SUMS` закрепляет файлы комплекта. Результаты пользователь запускает
в указанном отдельном каталоге, который доступен через текущий mount.
