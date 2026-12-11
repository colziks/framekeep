# API (план, разд. 12) — черновик контракта
Координаты `bbox_xywh` — `[x, y, w, h]` в пикселях рабочего кадра эталона A (ширина `WORK_WIDTH`, по умолчанию 960).

| Endpoint | Метод | Назначение |
|---|---|---|
| `/api/scenes` | GET / POST | список / создание сцены |
| `/api/scenes/{id}/takes` | POST | загрузка кадра и метаданных дубля |
| `/api/comparisons` | POST | запуск анализа по `ref_frame_id` и `candidate_frame_id` |
| `/api/comparisons/{id}` | GET | статус, изображения, findings |
| `/api/findings/{id}/review` | PATCH | статус и комментарий |
| `/api/comparisons/{id}/report` | GET | JSON-отчёт |
| `/health` | GET | статус и режим |

Таблицы SQLite: `scene`, `take`, `frame`, `comparison`, `finding` (поля — в плане, разд. 12).
Правила: имя файла = uuid, путь от клиента не принимается, тип проверяется по содержимому, лимит ~30 МБ.
