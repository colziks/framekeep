"""Ранжирование найденных областей."""

from ..schemas import RawFinding


def rank_findings(findings: list[RawFinding], limit: int) -> list[RawFinding]:
    """Упорядочивает области по score и ограничивает размер результата.

    Args:
        findings: Найденные регионы в координатах A.
        limit: Максимальное число возвращаемых регионов.
    Returns:
        Ранжированные области с воспроизводимым порядком при равных score.
    Calls:
        sorted с детерминированным ключом.
    """
    # TODO
    raise NotImplementedError
