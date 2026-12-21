# Контракты Framekeep

Источники HTTP-контрактов — [Backend OpenAPI](../backend/backend.yaml) и [ML OpenAPI](../ml/ml.yaml). Файлы описывают методы, параметры, DTO и допустимые ответы. Backend публикует свою спецификацию в `/openapi.json` и Swagger в `/docs`. Внутри Compose ML доступен Backend по адресу `http://ml:8001`.

## Публичный Backend API

| Метод | Путь | Результат |
|---|---|---|
| GET | `/health` | Статус HTTP-процесса и режим модели |
| GET | `/api/scenes` | Список сцен |
| POST | `/api/scenes` | Созданная сцена |
| POST | `/api/scenes/{scene_id}/takes` | Загруженный кадр и UUID нового дубля |
| POST | `/api/comparisons` | Принятое сравнение |
| GET | `/api/comparisons/{comparison_id}` | Состояние, результат и ревью |
| GET | `/api/comparisons/{comparison_id}/artifacts/{kind}` | Рабочее PNG |
| PATCH | `/api/findings/{finding_id}/review` | Замечание с обновлённым ревью |
| GET | `/api/comparisons/{comparison_id}/report` | JSON с результатом и итогами ревью |

Запрос создания сравнения содержит `reference_frame_id` и `candidate_frame_id`. Загрузка кадра использует multipart-поля `file` и необязательное `timecode_ms`. Backend проверяет содержимое файла и лимит `MAX_UPLOAD_MB` (30 МиБ по умолчанию).

Backend сохраняет сравнение двух разных кадров одной сцены в PostgreSQL со статусом `queued` и отправляет задание в ML. Пока статус равен `queued` или `running`, клиент опрашивает `GET /api/comparisons/{comparison_id}`. При временной недоступности ML этот запрос возвращает последнее сохранённое состояние. До завершения сравнения отчёт возвращает 409, запрос PNG возвращает 404.

Для PNG заголовок `Range: bytes=0-7` запрашивает первые восемь байтов. Сервер возвращает 206 с `Content-Range`. Для нескольких раздельных диапазонов ответ имеет тип `multipart/byteranges`, каждая часть содержит свой `Content-Range`.

## Внутренний ML API

| Метод | Путь | Результат |
|---|---|---|
| GET | `/health` | Статус HTTP-процесса и режим модели |
| POST | `/api/jobs` | Текущее состояние задания на обработку |
| GET | `/api/jobs/{job_id}` | Текущее состояние задания, включая ошибку |
| GET | `/api/jobs/{job_id}/result` | Итог анализа или диагностика ручного выравнивания |

Запрос ML содержит `job_id`, `reference_frame_id` и `candidate_frame_id`. UUID кадра задаёт имя файла на томе исходников. `job_id` совпадает с UUID сравнения. После перезапуска ML очередь пуста. При 404 во время опроса статуса Backend повторяет POST с тем же UUID и парой кадров. При 404 во время отправки задания отсутствует исходник, и сравнение получает статус `failed`.

## Состояния и координаты

- `queued` и `running` означают ожидание и выполнение. `done`, `needs_manual_alignment` и `failed` терминальны.
- Состояние `failed` содержит `error.code` и `error.message`. Оно доступно в ручке статуса. ML result и Backend report возвращают 409 для неготовых или упавших заданий.
- Результат `needs_manual_alignment` содержит диагностику и рабочие координаты с пустым findings. Значения `artifacts` — `[]` в ML и `null` в Backend.
- Результат `done` содержит `alignment`, `coordinate_space`, findings и доступ к PNG `reference`, `candidate`, `difference`. До терминального результата Backend отдаёт пустой findings и `null` в полях результата.
- `bbox_xywh` всегда равен `[x, y, w, h]` в целых пикселях рабочего кадра эталона A с началом координат в верхнем левом углу. Ширина по умолчанию задаётся `WORK_WIDTH=960`. Для пересчёта к исходнику используется `coordinate_space.scale_to_original`.
- Finding создаётся с ревью `pending`. PATCH принимает `pending`, `accepted` или `rejected`. Отсутствующий `comment` и `null` очищают комментарий.
- Ошибки приложения используют `{"detail":{"code":"...","message":"..."}}`. При ошибке валидации запроса Backend возвращает 422. Превышение лимита загрузки даёт 413, неподдерживаемый или повреждённый файл — 415.
- Протокольные ошибки при выдаче PNG не используют JSON. Некорректный `Range` даёт 400 (`text/plain`), начало диапазона за пределами файла — 416 с пустым телом и `Content-Range: bytes */<размер файла>`.

Про границы сервисов и хранение данных см. [архитектуру](architecture.md).
