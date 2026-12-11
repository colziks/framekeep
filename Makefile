.PHONY: install run test lint eval fixtures
install:
	cd backend && pip install -e ".[dev]"
run:
	cd backend && uvicorn app.main:app --reload
test:
	cd backend && pytest ../tests -q
lint:
	ruff check backend tests
fixtures:
	@echo "TODO: генерация тестовых пар"
eval:
	python tests/metrics/evaluation.py --annotations data/annotations/pairs.csv --split dev --config E0_absdiff --log docs/experiments/experiments_log.csv
