# Код и модели Avito I2I

[Описание решения](../README.md) · [Ноутбук](../solution_i2i_test_task.ipynb) · [Результаты экспериментов](docs/experiments.md) · [Эталонный CSV](../answer.csv)

Точка входа для всех этапов — [run.py](run.py). Ноутбук запускает этот же файл, затем самостоятельно восстанавливает итоговый порядок кандидатов из промежуточных оценок.

## Запуск из этой папки

После установки [зависимостей](requirements.txt) укажите в `I2I_DATA` папку с тремя исходными Parquet. В [основном README](../README.md) приведена настройка окружения. Здесь рабочий каталог — `avito-i2i/pipeline`.

```bash
python run.py "$I2I_DATA" --cache cache --out prediction --threads 3
python check.py prediction/answer.csv
cmp ../answer.csv prediction/answer.csv
```

Для быстрой проверки без исходного датасета доступны пересчёт метрик и тесты на небольших примерах.

```bash
python check.py --metrics-only
python check.py ../answer.csv
python -m unittest discover -s tests -v
```

## Этапы обработки

| Этап | Модули | Что передаётся дальше |
|:--|:--|:--|
| Локальные группы | [prepare.py](src/base/ct/core/prepare.py), [engine.cpp](src/base/ct/core/engine.cpp) | События, сгруппированные по региону и микрокатегории |
| Базовый поиск | [graphs.hpp](src/base/ct/core/graphs.hpp), [item2vec.hpp](src/base/ct/core/item2vec.hpp), [make_scores.py](src/base/ct/core/make_scores.py) | До 100 кандидатов, их идентификаторы, признаки и оценки |
| Перенос истории между регионами | [bridge.cpp](src/base/ct/bridge.cpp), [transfer.py](src/base/ct/transfer.py) | Контекст покупателя, поправки LightGBM и оценки двухбашенной модели |
| Последовательность действий | [paths.cpp](src/base/paths.cpp), [session_models.py](src/base/session_models.py), [scoring.py](src/base/scoring.py) | Признаки сессии, дополнительные кандидаты и баллы исходного ансамбля |
| Каталог | [market.cpp](src/market.cpp), [market_index.py](src/market_index.py), [catalog_retrieval.py](src/catalog_retrieval.py) | До 16 дополнительных кандидатов и признаки сходства |
| Признаки ранжирования | [build_candidates.py](src/build_candidates.py), [rank_features.py](src/rank_features.py) | Признаки в общем порядке кандидатов, отдельно от разметки |
| Поправки | [repeat_explore.py](src/repeat_explore.py), [train_rankers.py](src/train_rankers.py) | Оценки знакомых и новых объявлений, каталожного поиска и LambdaRank |
| Итоговый порядок | [rank_candidates.py](src/rank_candidates.py), [submission.py](src/submission.py) | Стабильно отсортированная десятка и CSV |
| Проверка | [verify.py](src/base/ct/core/verify.py), [check.py](check.py) | Сверка ограничений по Parquet, метрик и SHA-256 |

## Модели и экспериментальные данные

Веса хранятся рядом с соответствующими этапами. Для текущего ансамбля используются [models/](models/), для более ранних уровней — [модели сессий](src/base/models/), [межрегиональные модели](src/base/ct/models/) и [базовые ранжировщики](src/base/ct/core/). Для воспроизведения нужен полный каталог `pipeline/`.

- [grid.json](results/grid.json) хранит качество всех наборов коэффициентов на двух ранних датах. [lock.json](results/lock.json) фиксирует выбранный вариант до контрольных срезов.
- [decision.json](results/decision.json) содержит итоговые веса и ссылку на выбор по хешу. [metrics.json](results/metrics.json) и [intervals.json](results/intervals.json) содержат результаты и парные сравнения.
- [per_query.npz](results/per_query.npz) хранит число целей и маски попаданий по десяти местам. Для Recall@100 используются [результаты графового поиска](src/base/ct/core/reports/final_queries.npz).
- [audit.json](results/audit.json) хранит результаты проверки временных границ. Код находится в [audit_cutoffs.py](src/audit_cutoffs.py).
- [checks.json](results/checks.json) и [answer.sha256](results/answer.sha256) описывают итоговый файл. Для нового запуска формируются отдельные файлы в указанном каталоге вывода.

## Кэш и контроль воспроизводимости

По умолчанию командная строка пишет кэш в `cache/`. Ноутбук использует `cache_notebook/` и сохраняет журналы в `prediction/`. Переменная `I2I_WORK` позволяет перенести оба каталога ноутбука на диск с достаточным свободным местом. Вложенный `features/pred0.npz` содержит массивы, по которым в разделе 6.3 [ноутбука](../solution_i2i_test_task.ipynb) повторно вычисляется итоговый порядок. Для запуска всего ноутбука используйте [отдельный список зависимостей](../requirements-notebook.txt), включающий пакеты из этой папки и библиотеки для графиков.

При использовании сохранённых промежуточных оценок сначала проверяется SHA-256 файла. Если он изменился из-за последних битов вычислений MLP на CPU, [проверка снимка](src/base/ct/graph_snapshot.py) сравнивает этот столбец с точностью до четырёх десятичных знаков и все остальные массивы побайтно. Ранжирование использует полную точность. Итоговый CSV всегда проверяется по точной контрольной сумме.

Для новой валидации и обучения используйте отдельные папки, чтобы сохранить результаты предыдущего эксперимента.

```bash
python run.py "$I2I_DATA" --validate --no-predict --cache cache_eval --out evaluation
python run.py "$I2I_DATA" --train --no-predict --cache cache_train --out training
```
