"""Общие зависимости HTTP-ручек."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from httpx import Client
from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..db.session import make_session_factory

_session_factory = make_session_factory(get_settings())


def get_session() -> Iterator[Session]:
    with _session_factory() as session:
        yield session


def get_ml_client(request: Request) -> Client:
    return request.app.state.ml_client


SessionDep = Annotated[Session, Depends(get_session)]
MLClientDep = Annotated[Client, Depends(get_ml_client)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
