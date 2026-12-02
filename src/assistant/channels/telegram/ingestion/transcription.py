"""
Component ID: CMP_CHANNEL_TELEGRAM_ADAPTER

VoiceTranscriptionService: wraps the MTProto transcription worker with
timeout control and structured audit logging for the voice intake pipeline.
"""

import asyncio

import structlog

from assistant.channels.telegram.ingestion.interfaces import (
    TranscriptionError,
    TranscriptionFailure,
    TranscriptionWorkerInterface,
)

logger = structlog.get_logger(__name__)

DEFAULT_TRANSCRIPTION_TIMEOUT_SECONDS = 30


class VoiceTranscriptionService:
    """
    Wraps a TranscriptionWorkerInterface with configurable timeout and
    structured audit logging.

    Returns a (transcript_text, failure_reason) tuple so the caller can
    always proceed regardless of transcription outcome.
    """

    def __init__(
        self,
        worker: TranscriptionWorkerInterface,
        timeout_seconds: float = DEFAULT_TRANSCRIPTION_TIMEOUT_SECONDS,
    ) -> None:
        self._worker = worker
        self._timeout = timeout_seconds

    async def transcribe(
        self, peer: object, msg_id: int, trace_id: str
    ) -> tuple[str | None, TranscriptionFailure | None]:
        """
        Attempt voice transcription with timeout (covers a pending result too).

        Returns (transcript_text, None) on success.
        Returns (None, failure_reason) on timeout, empty result, or error.
        Never raises; all failures are captured and audited.
        """
        try:
            transcript = await asyncio.wait_for(
                self._worker.transcribe(peer, msg_id),
                timeout=float(self._timeout),
            )
        except TimeoutError:
            logger.warning(
                "telegram.transcription.timeout",
                msg_id=msg_id,
                timeout_seconds=self._timeout,
                trace_id=trace_id,
            )
            return None, TranscriptionFailure.TIMEOUT
        except TranscriptionError as exc:
            logger.warning(
                "telegram.transcription.error",
                msg_id=msg_id,
                reason=exc.reason.value,
                error=exc.detail,
                trace_id=trace_id,
            )
            return None, exc.reason
        except Exception as exc:
            logger.warning(
                "telegram.transcription.error",
                msg_id=msg_id,
                reason=TranscriptionFailure.ERROR.value,
                error=f"{type(exc).__name__}: {exc}",
                trace_id=trace_id,
            )
            return None, TranscriptionFailure.ERROR

        if transcript is None or not transcript.strip():
            logger.info("telegram.transcription.empty", msg_id=msg_id, trace_id=trace_id)
            return None, TranscriptionFailure.EMPTY

        logger.info(
            "telegram.transcription.success",
            msg_id=msg_id,
            transcript_chars=len(transcript),
            trace_id=trace_id,
        )
        return transcript.strip(), None
