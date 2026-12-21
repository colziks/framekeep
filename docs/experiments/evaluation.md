# Как запустить оценку

Разметка: [data/annotations/pairs.csv](../../data/annotations/README.md). Фото распаковываются из `framekeep_raw.zip`
в корень репозитория. Команды выполняются из корня.

```bash
# E0: absdiff без выравнивания
python -m tests.metrics.evaluation --annotations data/annotations/pairs.csv --config E0_absdiff --log docs/experiments/experiments_log.csv

# E1: выравнивание + absdiff
python -m tests.metrics.evaluation --annotations data/annotations/pairs.csv --config E1_align_absdiff --predictor tests.metrics.baselines:e1_align_absdiff --log docs/experiments/experiments_log.csv

# E2: пайплайн (выравнивание + SSIM)
python -m tests.metrics.evaluation --annotations data/annotations/pairs.csv --config E2_align_ssim --predictor tests.metrics.adapters:pipeline_compare --log docs/experiments/experiments_log.csv
```

`--dump-failures failures.json` сохраняет ложные тревоги и пропуски для `failure_cases.md`.
По умолчанию считается dev. Test запускается только с `--allow-test` после заморозки порогов.
E0 и E1 отдают не больше 8 областей, пайплайн — до 50: это учитывать при сравнении precision.

## Подбор порогов на dev

```bash
python -m tests.metrics.sweep --annotations data/annotations/pairs.csv --predictor tests.metrics.adapters:pipeline_compare --out sweep_e2.csv
```

Предиктор запускается один раз на пару, затем перебираются top-k и минимальный score. Строка с `+` в колонке
`targets_met` достигает целей плана. Выбранные значения фиксируются до запуска на test.

Эксперимент E3 (детектор как фильтр) и его результаты: [e3_results.md](e3_results.md).
