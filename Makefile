.PHONY: install migrate run run-ml test lint eval fixtures
install:
	pip install -e "backend[dev]" -e ml
migrate:
	cd backend && alembic upgrade head
run: migrate
	cd backend && uvicorn app.main:app --reload
run-ml:
	cd ml && uvicorn ml_app.main:app --port 8001 --workers 1
test:
	cd backend && pytest ../tests -q
lint:
	ruff check backend ml tests
fixtures:
	@echo "TODO: генерация тестовых пар"
eval:
	python tests/metrics/evaluation.py --annotations data/annotations/pairs.csv --split dev --config E0_absdiff --log docs/experiments/experiments_log.csv
