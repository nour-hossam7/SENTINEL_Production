"""Repositories for Cameras, Observations, TrackSegments, Events, Evidence, and Reviews."""
from __future__ import annotations

from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from ..models.surveillance import (
    Camera,
    CaseRecord,
    EventRecord,
    EvidenceRecord,
    ReviewRecord,
    TrackSegmentRecord,
    TrackingObservationRecord,
)


class CameraRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_camera_id(self, camera_id: str) -> Optional[Camera]:
        return self.db.execute(select(Camera).where(Camera.camera_id == camera_id)).scalar_one_or_none()

    def get_by_id_or_camera_id(self, identifier: str) -> Optional[Camera]:
        if identifier.isdigit():
            by_pk = self.db.execute(select(Camera).where(Camera.id == int(identifier))).scalar_one_or_none()
            if by_pk is not None:
                return by_pk
        return self.get_by_camera_id(identifier)

    def list_cameras(
        self,
        *,
        site_id: Optional[str] = None,
        allowed_sites: Optional[list[str]] = None,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Camera], int]:
        base = select(Camera)
        count_q = select(func.count(Camera.id))
        if allowed_sites is not None:
            if not allowed_sites:
                return [], 0
            base = base.where(Camera.site_id.in_(allowed_sites))
            count_q = count_q.where(Camera.site_id.in_(allowed_sites))
        if site_id:
            base = base.where(Camera.site_id == site_id)
            count_q = count_q.where(Camera.site_id == site_id)
        if status:
            base = base.where(Camera.status == status)
            count_q = count_q.where(Camera.status == status)
        total = int(self.db.execute(count_q).scalar_one())
        items = list(self.db.execute(base.order_by(Camera.camera_id.asc()).limit(limit).offset(offset)).scalars().all())
        return items, total

    def add(self, cam: Camera) -> Camera:
        self.db.add(cam)
        self.db.flush()
        return cam


class TrackingRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_segment_by_segment_id(self, segment_id: str) -> Optional[TrackSegmentRecord]:
        return self.db.execute(
            select(TrackSegmentRecord).where(TrackSegmentRecord.segment_id == segment_id)
        ).scalar_one_or_none()

    def get_segment_by_id_or_segment_id(self, identifier: str) -> Optional[TrackSegmentRecord]:
        if identifier.isdigit():
            by_pk = self.db.execute(
                select(TrackSegmentRecord).where(TrackSegmentRecord.id == int(identifier))
            ).scalar_one_or_none()
            if by_pk is not None:
                return by_pk
        return self.get_segment_by_segment_id(identifier)

    def list_segments(
        self,
        *,
        camera_id: Optional[str] = None,
        tracker_epoch: Optional[int] = None,
        allowed_sites: Optional[list[str]] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[TrackSegmentRecord], int]:
        base = select(TrackSegmentRecord)
        count_q = select(func.count(TrackSegmentRecord.id))
        if allowed_sites is not None:
            if not allowed_sites:
                return [], 0
            base = base.join(Camera, Camera.camera_id == TrackSegmentRecord.camera_id).where(
                Camera.site_id.in_(allowed_sites)
            )
            count_q = count_q.join(Camera, Camera.camera_id == TrackSegmentRecord.camera_id).where(
                Camera.site_id.in_(allowed_sites)
            )
        if camera_id:
            base = base.where(TrackSegmentRecord.camera_id == camera_id)
            count_q = count_q.where(TrackSegmentRecord.camera_id == camera_id)
        if tracker_epoch is not None:
            base = base.where(TrackSegmentRecord.tracker_epoch == tracker_epoch)
            count_q = count_q.where(TrackSegmentRecord.tracker_epoch == tracker_epoch)
        total = int(self.db.execute(count_q).scalar_one())
        items = list(
            self.db.execute(base.order_by(TrackSegmentRecord.id.desc()).limit(limit).offset(offset)).scalars().all()
        )
        return items, total

    def find_observation(
        self,
        *,
        camera_id: str,
        tracker_epoch: int,
        frame_id: int,
        local_track_id: int,
        track_segment_id: str,
    ) -> Optional[TrackingObservationRecord]:
        stmt = select(TrackingObservationRecord).where(
            TrackingObservationRecord.camera_id == camera_id,
            TrackingObservationRecord.tracker_epoch == tracker_epoch,
            TrackingObservationRecord.frame_id == frame_id,
            TrackingObservationRecord.local_track_id == local_track_id,
            TrackingObservationRecord.track_segment_id == track_segment_id,
        )
        return self.db.execute(stmt).scalar_one_or_none()

    def list_observations(
        self,
        *,
        camera_id: Optional[str] = None,
        track_segment_id: Optional[str] = None,
        tracker_epoch: Optional[int] = None,
        allowed_sites: Optional[list[str]] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[TrackingObservationRecord], int]:
        base = select(TrackingObservationRecord)
        count_q = select(func.count(TrackingObservationRecord.id))
        if allowed_sites is not None:
            if not allowed_sites:
                return [], 0
            base = base.join(Camera, Camera.camera_id == TrackingObservationRecord.camera_id).where(
                Camera.site_id.in_(allowed_sites)
            )
            count_q = count_q.join(Camera, Camera.camera_id == TrackingObservationRecord.camera_id).where(
                Camera.site_id.in_(allowed_sites)
            )
        if camera_id:
            base = base.where(TrackingObservationRecord.camera_id == camera_id)
            count_q = count_q.where(TrackingObservationRecord.camera_id == camera_id)
        if track_segment_id:
            base = base.where(TrackingObservationRecord.track_segment_id == track_segment_id)
            count_q = count_q.where(TrackingObservationRecord.track_segment_id == track_segment_id)
        if tracker_epoch is not None:
            base = base.where(TrackingObservationRecord.tracker_epoch == tracker_epoch)
            count_q = count_q.where(TrackingObservationRecord.tracker_epoch == tracker_epoch)
        total = int(self.db.execute(count_q).scalar_one())
        items = list(
            self.db.execute(
                base.order_by(TrackingObservationRecord.frame_timestamp.desc(), TrackingObservationRecord.id.desc())
                .limit(limit)
                .offset(offset)
            ).scalars().all()
        )
        return items, total


class EventRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_event_id(self, event_id: str, *, with_relations: bool = False) -> Optional[EventRecord]:
        stmt = select(EventRecord).where(EventRecord.event_id == event_id)
        if with_relations:
            stmt = stmt.options(selectinload(EventRecord.evidence_items), selectinload(EventRecord.reviews))
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_id_or_event_id(self, identifier: str, *, with_relations: bool = False) -> Optional[EventRecord]:
        if identifier.isdigit():
            stmt = select(EventRecord).where(EventRecord.id == int(identifier))
            if with_relations:
                stmt = stmt.options(selectinload(EventRecord.evidence_items), selectinload(EventRecord.reviews))
            by_pk = self.db.execute(stmt).scalar_one_or_none()
            if by_pk is not None:
                return by_pk
        return self.get_by_event_id(identifier, with_relations=with_relations)

    def list_events(
        self,
        *,
        site_id: Optional[str] = None,
        allowed_sites: Optional[list[str]] = None,
        camera_id: Optional[str] = None,
        event_type: Optional[str] = None,
        review_state: Optional[str] = None,
        zone_id: Optional[str] = None,
        created_after=None,
        created_before=None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[EventRecord], int]:
        base = select(EventRecord)
        count_q = select(func.count(EventRecord.id))
        if allowed_sites is not None:
            if not allowed_sites:
                return [], 0
            base = base.where(EventRecord.site_id.in_(allowed_sites))
            count_q = count_q.where(EventRecord.site_id.in_(allowed_sites))
        if site_id:
            base = base.where(EventRecord.site_id == site_id)
            count_q = count_q.where(EventRecord.site_id == site_id)
        if camera_id:
            base = base.where(EventRecord.camera_id == camera_id)
            count_q = count_q.where(EventRecord.camera_id == camera_id)
        if event_type:
            base = base.where(EventRecord.event_type == event_type)
            count_q = count_q.where(EventRecord.event_type == event_type)
        if review_state:
            base = base.where(EventRecord.review_state == review_state)
            count_q = count_q.where(EventRecord.review_state == review_state)
        if zone_id:
            base = base.where(EventRecord.zone_id == zone_id)
            count_q = count_q.where(EventRecord.zone_id == zone_id)
        if created_after is not None:
            base = base.where(EventRecord.created_at >= created_after)
            count_q = count_q.where(EventRecord.created_at >= created_after)
        if created_before is not None:
            base = base.where(EventRecord.created_at <= created_before)
            count_q = count_q.where(EventRecord.created_at <= created_before)
        total = int(self.db.execute(count_q).scalar_one())
        items = list(
            self.db.execute(base.order_by(EventRecord.created_at.desc(), EventRecord.id.desc()).limit(limit).offset(offset))
            .scalars()
            .all()
        )
        return items, total


class EvidenceRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_evidence_id(self, evidence_id: str) -> Optional[EvidenceRecord]:
        return self.db.execute(
            select(EvidenceRecord).where(EvidenceRecord.evidence_id == evidence_id)
        ).scalar_one_or_none()

    def get_by_id_or_evidence_id(self, identifier: str) -> Optional[EvidenceRecord]:
        if identifier.isdigit():
            by_pk = self.db.execute(select(EvidenceRecord).where(EvidenceRecord.id == int(identifier))).scalar_one_or_none()
            if by_pk is not None:
                return by_pk
        return self.get_by_evidence_id(identifier)

    def list_for_event(self, event_id: str) -> list[EvidenceRecord]:
        return list(
            self.db.execute(
                select(EvidenceRecord).where(EvidenceRecord.event_id == event_id).order_by(EvidenceRecord.id.asc())
            ).scalars().all()
        )


class ReviewRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, review_id: int) -> Optional[ReviewRecord]:
        return self.db.execute(select(ReviewRecord).where(ReviewRecord.id == review_id)).scalar_one_or_none()

    def list_reviews(
        self,
        *,
        event_id: Optional[str] = None,
        reviewer_id: Optional[int] = None,
        allowed_sites: Optional[list[str]] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[ReviewRecord], int]:
        base = select(ReviewRecord)
        count_q = select(func.count(ReviewRecord.id))
        if allowed_sites is not None:
            if not allowed_sites:
                return [], 0
            base = base.join(EventRecord, EventRecord.event_id == ReviewRecord.event_id).where(
                EventRecord.site_id.in_(allowed_sites)
            )
            count_q = count_q.join(EventRecord, EventRecord.event_id == ReviewRecord.event_id).where(
                EventRecord.site_id.in_(allowed_sites)
            )
        if event_id:
            base = base.where(ReviewRecord.event_id == event_id)
            count_q = count_q.where(ReviewRecord.event_id == event_id)
        if reviewer_id is not None:
            base = base.where(ReviewRecord.reviewer_id == reviewer_id)
            count_q = count_q.where(ReviewRecord.reviewer_id == reviewer_id)
        total = int(self.db.execute(count_q).scalar_one())
        items = list(
            self.db.execute(base.order_by(ReviewRecord.reviewed_at.desc(), ReviewRecord.id.desc()).limit(limit).offset(offset))
            .scalars()
            .all()
        )
        return items, total


class CaseRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_case_id(self, case_id: str) -> Optional[CaseRecord]:
        stmt = select(CaseRecord).options(selectinload(CaseRecord.event_links)).where(CaseRecord.case_id == case_id)
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_id_or_case_id(self, identifier: str) -> Optional[CaseRecord]:
        if identifier.isdigit():
            stmt = select(CaseRecord).options(selectinload(CaseRecord.event_links)).where(CaseRecord.id == int(identifier))
            by_pk = self.db.execute(stmt).scalar_one_or_none()
            if by_pk is not None:
                return by_pk
        return self.get_by_case_id(identifier)

    def list_cases(
        self,
        *,
        site_id: Optional[str] = None,
        allowed_sites: Optional[list[str]] = None,
        status: Optional[str] = None,
        priority: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[CaseRecord], int]:
        base = select(CaseRecord).options(selectinload(CaseRecord.event_links))
        count_q = select(func.count(CaseRecord.id))
        if allowed_sites is not None:
            if not allowed_sites:
                return [], 0
            base = base.where(CaseRecord.site_id.in_(allowed_sites))
            count_q = count_q.where(CaseRecord.site_id.in_(allowed_sites))
        if site_id:
            base = base.where(CaseRecord.site_id == site_id)
            count_q = count_q.where(CaseRecord.site_id == site_id)
        if status:
            base = base.where(CaseRecord.status == status)
            count_q = count_q.where(CaseRecord.status == status)
        if priority:
            base = base.where(CaseRecord.priority == priority)
            count_q = count_q.where(CaseRecord.priority == priority)
        total = int(self.db.execute(count_q).scalar_one())
        items = list(
            self.db.execute(base.order_by(CaseRecord.created_at.desc(), CaseRecord.id.desc()).limit(limit).offset(offset))
            .scalars()
            .all()
        )
        return items, total

    def add(self, case_row: CaseRecord) -> CaseRecord:
        self.db.add(case_row)
        self.db.flush()
        return case_row
