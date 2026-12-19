"""Общие зависимости HTTP-ручек."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..db.session import make_session_factory

_session_factory = make_session_factory(get_settings())


def get_session() -> Iterator[Session]:
    with _session_factory() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
