# Framekeep

Описание архитектуры и границ — [docs/architecture.md](docs/architecture.md).
Журнал принятых решений — [docs/decisions.md](docs/decisions.md).
Задачи команды и критерии приёмки — [docs/team-plan.md](docs/team-plan.md).

- Источники HTTP-контрактов — [backend/backend.yaml](backend/backend.yaml) и [ml/ml.yaml](ml/ml.yaml). При изменении API обновляй соответствующую OpenAPI, DTO Python, зависимости Backend–ML и типы TypeScript.
- У Backend три слоя: `api → services → repositories`. Репозитории работают с SQLAlchemy Session, транзакциями управляет сервис. HTTP ML и файловое хранилище — адаптеры.
- Backend отправляет ML UUID кадров из общего тома. ML читает исходники и записывает рабочие PNG в отдельный том. Очередь ML в памяти одного процесса. Идентификатор задания совпадает с UUID сравнения.
- Браузер использует только публичный Backend API. `bbox_xywh` всегда использует координаты рабочего эталона A.
- Заглушки в Python используют типы, docstring с параметрами, результатом и вызовами и комментарий `# TODO`. Обработчики незавершённых бизнес-операций возвращают HTTP 501.
