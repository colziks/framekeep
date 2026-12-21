"""Ранжирование найденных областей."""

from ..schemas import RawFinding


def rank_findings(
    findings: list[RawFinding],
    limit: int,
) -> list[RawFinding]:
    """Упорядочивает области по score и ограничивает размер результата.

    При равных score используется детерминированный порядок.
    """
    if limit < 0:
        raise ValueError("limit must be non-negative")

    return sorted(
        findings,
        key=lambda finding: (
            -finding.score,
            finding.bbox_xywh,
            finding.type,
            finding.source,
        ),
    )[:limit]
