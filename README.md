# Framekeep · Continuity Lab

Локальный веб-сервис проверки непрерывности кадра: загружаем эталон A и кадр B другого дубля, выравниваем,
находим подозрительные отличия, человек подтверждает или отклоняет замечание, выгружаем JSON-отчёт.
Студенческий проект, 04–17.12.2026, бюджет 0 ₽. Подробности: исследовательский план v1.0.

> Замечания — это гипотезы («возможное несоответствие»), а не вердикты. Демо-разметка не выдаётся за результат модели.

## Быстрый старт

```bash
cp .env.example .env
make install        # backend-зависимости
make run            # http://localhost:8000/docs
cd frontend && npm install && npm run dev   # http://localhost:5173
# или всё сразу:
docker compose up --build
```
Проверка: `make test`, `make lint`.

## Структура

```
backend/app/     FastAPI: main.py, config.py, schemas.py (контракты)
  api/           роуты                     — Вольдемар
  db/            SQLite                    — Вольдемар
  cv/            align / diff / rank / pipeline — Варвара, Биликто, Мария
  models/        опциональный детектор     — Варвара, Иван
frontend/        React + Vite + TS         — Максим
  prototype/     готовый офлайн HTML-макет
tests/           unit / integration / metrics / fixtures
data/            samples/ (не в git), annotations/ (разметка)
docs/            API, эксперименты, лицензии, решения, сценарий защиты
.github/         CI, шаблоны PR и задач, CODEOWNERS
```

## Режимы
`MODEL_MODE=classical` — OpenCV + SSIM, CPU, обязателен. `MODEL_MODE=detector` — плюс опциональные модели.
Без весов и GPU базовый режим обязан работать.

## Роли (рекомендация из плана, не подтверждённое распределение)
| Зона | Ответственный |
|---|---|
| Tech lead, интеграция, CI, Docker | Ангелина Виноградова |
| CV lead, единый вход/выход CV | Варвара Соляник |
| Регистрация (ORB/ECC), quality gates | Биликто Доржиев |
| SSIM, морфология, регионы, ROI | Мария Мехова |
| Метрики / ML, абляции E0–E3 | Иван Абрамов |
| Данные и разметка (80 пар) | Кристина Прозорова |
| Frontend | Максим Шульгин |
| Backend / БД / отчёт | Вольдемар Бауер |
| Видео, производительность | Егор Федюнин |

Правила работы — [CONTRIBUTING.md](CONTRIBUTING.md). Календарь: feature freeze — 13.12, защита — 17.12.
