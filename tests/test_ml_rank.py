"""Тесты ранжирования найденных областей."""

import pytest
from ml_app.cv.rank import rank_findings
from ml_app.schemas import RawFinding


def make_finding(score, x=0, y=0):
    """Создает тестовое замечание."""
    return RawFinding(
        type="visual_change",
        bbox_xywh=(x, y, 20, 20),
        score=score,
        source="ssim",
    )


def test_rank_by_score():
    findings = [
        make_finding(0.3),
        make_finding(0.9),
        make_finding(0.5),
        make_finding(0.7),
    ]

    result = rank_findings(findings, limit=4)

    assert [item.score for item in result] == [
        0.9, 0.7, 0.5, 0.3
    ]


def test_rank_limit():
    findings = [
        make_finding(0.3),
        make_finding(0.9),
        make_finding(0.7),
    ]

    result = rank_findings(findings, limit=2)

    assert len(result) == 2
    assert [item.score for item in result] == [0.9, 0.7]


def test_rank_equal_scores():
    findings = [
        make_finding(0.8, x=30),
        make_finding(0.8, x=10),
        make_finding(0.8, x=20),
    ]

    result = rank_findings(findings, limit=3)

    assert [item.bbox_xywh[0] for item in result] == [
        10, 20, 30
    ]

    reversed_result = rank_findings(
        list(reversed(findings)),
        limit=3,
    )

    assert result == reversed_result


def test_rank_empty_list():
    assert rank_findings([], limit=10) == []


def test_rank_zero_limit():
    findings = [make_finding(0.9)]

    assert rank_findings(findings, limit=0) == []


def test_rank_negative_limit():
    findings = [make_finding(0.9)]

    with pytest.raises(ValueError):
        rank_findings(findings, limit=-1)


def test_rank_large_limit():
    findings = [
        make_finding(0.3),
        make_finding(0.9),
    ]

    result = rank_findings(findings, limit=100)

    assert len(result) == 2
    assert [item.score for item in result] == [0.9, 0.3]


def test_rank_does_not_modify_input():
    findings = [
        make_finding(0.3),
        make_finding(0.9),
        make_finding(0.7),
    ]

    original = findings.copy()

    rank_findings(findings, limit=2)

    assert findings == original
