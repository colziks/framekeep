# Framekeep · Continuity Lab

Локальный веб-сервис проверки непрерывности кадра. Пользователь загружает эталон A и кадр B другого дубля, проверяет найденные отличия и выгружает JSON-отчёт. Замечания модели — гипотезы о возможных несоответствиях, которые проверяет человек.

## Быстрый старт

```bash
cp .env.example .env
docker compose up --build
```

- Frontend — http://localhost:5173
- Backend Swagger — http://localhost:8000/docs

Compose поднимает PostgreSQL, ML, Backend и Vite. В текущем каркасе работают проверки `/health` и документация API. Бизнес-ручки отвечают `501 not_implemented` до реализации задач команды.

Для разработки без Docker выполните `make install`, запустите `make run-ml` и `make run` в отдельных терминалах. Frontend запускается через `npm ci` и `npm run dev` в `frontend/`. Настройки локальных процессов задаются переменными окружения. База по умолчанию ожидается на `localhost:5432`; в Compose PostgreSQL доступен внутри сети проекта.

## Структура

| Путь | Содержимое |
|---|---|
| `backend/app/` | HTTP-ручки, бизнес-слой, репозитории SQLAlchemy и адаптеры |
| `ml/ml_app/` | HTTP-ручки заданий, очередь и CV-пайплайн |
| `frontend/src/` | Страницы, React-компоненты, типы предметной области и HTTP DTO |
| `frontend/prototype/` | Офлайн HTML-макет |
| `tests/` | Unit, integration, metrics и fixtures |
| `docs/` | Архитектура, план задач, контракты и эксперименты |

`MODEL_MODE=classical` рассчитан на CPU. Опциональный режим `detector` требует дополнительных зависимостей и весов.

[Выравнивание кадров A/B](docs/alignment.md) · выбор алгоритма ML, проверка на своей паре и данные RC-3D.

[Архитектура](docs/architecture.md) · [API](docs/API.md) · [План задач](docs/team-plan.md) · [Правила работы](CONTRIBUTING.md)
