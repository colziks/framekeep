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
