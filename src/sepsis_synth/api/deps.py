"""Shared FastAPI dependencies: application state, pagination and ID parameters."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Path, Query, Request

from sepsis_synth.api.errors import LimitExceededError
from sepsis_synth.api.schemas import COHORT_ID_PATTERN, JOB_ID_PATTERN, SESSION_ID_PATTERN
from sepsis_synth.api.state import AppState
from sepsis_synth.config import PATIENT_ID_PATTERN

MODEL_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"


def get_state(request: Request) -> AppState:
    return request.app.state.svc


class PageParams:
    def __init__(self, limit: int, offset: int) -> None:
        self.limit, self.offset = limit, offset


def page_params(
    state: Annotated[AppState, Depends(get_state)],
    limit: Annotated[int, Query(ge=1, le=1000, description="Page size (<= max_page_size).")] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> PageParams:
    if limit > state.settings.max_page_size:
        raise LimitExceededError(f"limit must be <= {state.settings.max_page_size}")
    return PageParams(limit, offset)


def page(items, total: int, p: PageParams, **extra) -> dict:
    return {"total": total, "limit": p.limit, "offset": p.offset, "items": items, **extra}


State = Annotated[AppState, Depends(get_state)]
Paging = Annotated[PageParams, Depends(page_params)]
ModelId = Annotated[str, Path(pattern=MODEL_ID_PATTERN, max_length=64)]
ReportId = Annotated[str, Path(pattern=MODEL_ID_PATTERN, max_length=64)]
CohortId = Annotated[str, Path(pattern=COHORT_ID_PATTERN)]
SessionId = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]
JobId = Annotated[str, Path(pattern=JOB_ID_PATTERN)]
PatientId = Annotated[str, Path(pattern=PATIENT_ID_PATTERN)]
