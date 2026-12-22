"""API v1 router aggregating all versioned SENTINEL backend endpoints."""
from __future__ import annotations

from fastapi import APIRouter

from .endpoints import (
    audit,
    auth,
    cameras,
    cases,
    events,
    evidence,
    health,
    observations,
    outbox,
    reviews,
    roles,
    system,
    tracks,
    users,
)

api_v1_router = APIRouter()
api_v1_router.include_router(health.router)
api_v1_router.include_router(auth.router)
api_v1_router.include_router(users.router)
api_v1_router.include_router(roles.router)
api_v1_router.include_router(cameras.router)
api_v1_router.include_router(cases.router)
api_v1_router.include_router(observations.router)
api_v1_router.include_router(tracks.router)
api_v1_router.include_router(events.router)
api_v1_router.include_router(reviews.router)
api_v1_router.include_router(evidence.router)
api_v1_router.include_router(audit.router)
api_v1_router.include_router(outbox.router)
api_v1_router.include_router(system.router)
