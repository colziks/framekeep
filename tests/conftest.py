"""Добавляет корень репозитория в sys.path: pytest запускается из backend/, тесты импортируют tests.*"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
