"""Isolated Transactional Outbox worker process/runner.

Runs outside API request handling and outside Person 1 video capture loops.
Start standalone via: ``python -m backend.app.workers.outbox_worker``
"""
from __future__ import annotations

import argparse
import signal
import threading
from typing import Optional

from ..core.config import Settings, get_settings
from ..core.logging import configure_logging, get_logger
from ..db.session import DatabaseManager
from ..services.outbox_service import OutboxBatchSummary, OutboxDeliveryHandler, OutboxProcessor

logger = get_logger("workers.outbox")


class OutboxWorker:
    """Bounded polling loop draining due OutboxEvent rows with graceful shutdown."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        settings: Settings,
        handler: Optional[OutboxDeliveryHandler] = None,
    ):
        self.db_manager = db_manager
        self.settings = settings
        self.handler = handler
        self._stop_event = threading.Event()
        self._delivered_keys: set[str] = set()

    def run_once(self) -> OutboxBatchSummary:
        db = self.db_manager.session_factory()
        try:
            processor = OutboxProcessor(
                db,
                self.settings,
                handler=self.handler,
                delivered_keys=self._delivered_keys,
            )
            return processor.process_due_batch()
        finally:
            db.close()

    def stop(self) -> None:
        self._stop_event.set()

    def run_forever(self, *, max_cycles: Optional[int] = None) -> int:
        cycles = 0
        logger.info("OutboxWorker started (poll_interval=%.2fs)", self.settings.outbox_poll_interval_seconds)
        while not self._stop_event.is_set():
            summary = self.run_once()
            cycles += 1
            if summary.fetched > 0:
                logger.info(
                    "Outbox cycle %d: fetched=%d delivered=%d retried=%d dead_lettered=%d",
                    cycles,
                    summary.fetched,
                    summary.delivered,
                    summary.retried,
                    summary.dead_lettered,
                )
            if max_cycles is not None and cycles >= max_cycles:
                break
            self._stop_event.wait(self.settings.outbox_poll_interval_seconds)
        logger.info("OutboxWorker stopped after %d cycle(s)", cycles)
        return cycles


def main() -> None:
    parser = argparse.ArgumentParser(description="SENTINEL Transactional Outbox Worker")
    parser.add_argument("--once", action="store_true", help="Process a single due batch and exit")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    db_manager = DatabaseManager(settings)
    worker = OutboxWorker(db_manager, settings)

    def _handle_sig(_signum, _frame):
        worker.stop()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        if args.once:
            worker.run_once()
        else:
            worker.run_forever()
    finally:
        db_manager.dispose()


if __name__ == "__main__":
    main()
