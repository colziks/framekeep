# Framekeep · Continuity Lab

Локальный веб-сервис проверки непрерывности кадра. Пользователь загружает эталон A и кадр B другого дубля, проверяет найденные отличия и выгружает JSON-отчёт. Замечания модели — гипотезы о возможных несоответствиях, которые проверяет человек.

## Быстрый старт

```bash
cp .env.example .env
docker compose up --build
```

- Frontend — http://localhost:5173
- Backend Swagger — http://localhost:8000/docs

Compose поднимает PostgreSQL, ML, Backend и Vite. При запуске Backend применяет миграции Alembic. Сцены, дубли, кадры, сравнения и ревью сохраняются в PostgreSQL. Исходники и PNG хранятся в отдельных томах.

Backend отправляет пару кадров в ML. Пока браузер опрашивает статус сравнения, Backend проверяет задание и сохраняет результат в PostgreSQL. После перезапуска ML следующий опрос восстанавливает потерянное задание с тем же UUID.

### Локальная разработка

- Установите зависимости через `make install`. Для Backend нужна база PostgreSQL. По умолчанию используются `localhost:5432` и имя базы, пользователь и пароль `framekeep`. Другой адрес можно задать переменной `DATABASE_URL` с драйвером `postgresql+psycopg`.
- Запустите `make run` для миграций и API или `make migrate` только для миграций. Для ML используйте `make run-ml` в отдельном терминале. Для Frontend выполните `npm ci` и `npm run dev` в `frontend/`.
- Для `make test` задайте `TEST_DATABASE_URL` с адресом отдельной тестовой базы. Тесты создают и удаляют собственные схемы. Без этой переменной проверки PostgreSQL пропускаются.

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
