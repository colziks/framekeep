# Эксперименты
Один запуск — одна строка в `experiments_log.csv`. Эксперименты E0–E3 описаны в плане (разд. 11). Разбор ошибок — `failure_cases.md` (минимум 3 ложных срабатывания и 3 пропуска).

## Как запустить оценку
Формат разметки, который читает harness, описан в [annotation_format.md](annotation_format.md).

```bash
# E0 на dev, с записью строки в лог
python tests/metrics/evaluation.py --annotations data/annotations/pairs.csv --split dev \
    --config E0_absdiff --log docs/experiments/experiments_log.csv

# любой другой предиктор: module:function, параметры через --param key=value
python tests/metrics/evaluation.py --annotations data/annotations/pairs.csv --config E2_align_ssim \
    --predictor tests.metrics.adapters:pipeline_compare --param work_width=960 --log docs/experiments/experiments_log.csv

# список FP/FN для failure_cases.md
python tests/metrics/evaluation.py ... --dump-failures docs/experiments/failures_E0.json
```
Финальный test: только с `--allow-test` и только после заморозки порогов. Предиктор получает `ref_path`, `cand_path`
и возвращает `{"status", "scale_to_original", "findings": [{"bbox_xywh", "score"}]}` (формат — в докстринге
`tests/metrics/evaluation.py`). Если CV-модуль возвращает другой формат, пишется тонкий адаптер, а не правится harness.
