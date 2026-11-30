"""
Component ID: CMP_CORE_AGENT_ORCHESTRATOR

Orchestrator service executing turn lifecycle with persistence and idempotency.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, suppress
from datetime import UTC, datetime
from typing import Any, Final

import structlog
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior

from assistant.agent.adapter_cache import TurnAdapterCache
from assistant.agent.interfaces import LLMMessage, MessageRole
from assistant.agent.pydantic_ai_agent import (
    PydanticAITurnAdapter,
    ToolCallFailedWithPartial,
    TurnCancelledWithPartial,
    TurnDeps,
    _extract_pending_ask_question,
    _new_messages_to_session_records,
)
from assistant.agent.tools import build_tool_runtime_params
from assistant.agent.tools.registry import active_capabilities_for, collect_enabled_tool_ids
from assistant.agent.webapp_button_extractor import _extract_pending_webapp_buttons
from assistant.core.capabilities.catalog import CapabilityCatalog
from assistant.core.capabilities.edit_service import CapabilityEditService
from assistant.core.capabilities.interfaces import CapabilityCatalogInterface
from assistant.core.capabilities.snapshot import CapabilitySnapshot
from assistant.core.config.schemas import (
    CapabilitiesPolicyConfig,
    CompactionConfig,
    RecapConfig,
    RuntimeConfig,
)
from assistant.core.confirmation import (
    CONFIRMATION_TOOL_NAMES,
    ConfirmationDraft,
    ConfirmationRequest,
    ConfirmationRequestResult,
    ConfirmationService,
    is_confirmation_record,
    neutralize_confirmation_marker,
    unresolved_pending_ids,
)
from assistant.core.events.models import SYSTEM_USER_ID, AttachmentMeta, OrchestratorEvent
from assistant.core.orchestrator.attachments import AttachmentDownloaderInterface
from assistant.core.orchestrator.compaction import ChatCompactionService, SummaryTruncatedError
from assistant.core.orchestrator.compaction_backoff import CompactionBackoffTracker
from assistant.core.orchestrator.exc_detail import extract_cause_detail
from assistant.core.orchestrator.models import OrchestratorResult
from assistant.core.orchestrator.payloads import (
    _PLACEHOLDER_EMPTY,
    build_user_content_blocks,
    extract_raw_text_for_multimodal,
    extract_user_text,
    format_attachment_context,
    gather_attachments,
    records_to_messages,
)
from assistant.core.orchestrator.persistence import (
    persist_turn_failed,
    persist_turn_initial,
    persist_turn_started,
    persist_turn_terminal,
    persist_turn_terminal_failed,
)
from assistant.core.orchestrator.recap import SessionRecapService
from assistant.core.orchestrator.token_usage import calculate_session_total_tokens
from assistant.core.session.context import SessionContext
from assistant.core.session.factory import SessionContextFactory
from assistant.core.session.metadata import CompactionBackoffState
from assistant.core.session.turn_queue import SessionTurnQueue
from assistant.extensions.mcp.toolsets import is_mcp_tool_name
from assistant.memory.interfaces import MemoryRetrievalInterface
from assistant.memory.retrieval.models import RetrievalQuery
from assistant.memory.store.models import MemoryType
from assistant.observability.correlation import (
    SessionTraceManager,
    reset_trace_id,
    set_trace_id,
)
from assistant.store.filesystem.replay import (
    current_compaction_summaries,
    model_facing_turn_records,
)
from assistant.store.idempotency.service import IngressIdempotencyService
from assistant.store.interfaces import LockAcquisitionError, StoreFacadeInterface
from assistant.store.models import (
    REPLAY_GAP_PAYLOAD_KEY,
    ROLLING_SUMMARY_PAYLOAD_KEY,
    SessionRecord,
    SessionRecordType,
    SystemMessageScope,
    TaskRecord,
    TaskStatus,
    TurnTerminalStatus,
)
from assistant.subagents.interfaces import DelegationCoordinatorInterface
from assistant.subagents.workspaces import task_workspace_info

# Max chars per memory-search match body returned to the agent (limits prompt/tool bloat).
MEMORY_SEARCH_MATCH_BODY_MAX_CHARS = 12_000

# Notification text sent to the user after a successful session compaction.
COMPACTION_NOTIFICATION_TEXT: Final[str] = "🗜 История чата сжата"

logger = structlog.get_logger(__name__)

# MCP tool names from before whole-server toolsets; they still appear in stored history.
_LEGACY_MCP_TOOL_PREFIXES = ("cap_mcp_", "cap.mcp.")

# Replay is limited by ``compaction.replay_token_budget`` (estimated tokens). The record
# count is only a safety cap: tool-heavy turns are ~15 records each, so a record cap near
# the old 50 cut the replay long before the token threshold could trigger compaction.
_REPLAY_RECORD_CAP = 5000
_SYSTEM_REMINDER = (
    "[System reminder: Follow your delegation instructions. "
    "Delegate all coding tasks (develop, review, test, debug) to sub-agents. "
    "If delegation fails, ask the user what to do next—do not complete the task yourself.]"
)
_DELEGATION_STILL_RUNNING_HINT = (
    "Still running. You will be automatically notified in a new turn when this task "
    "completes - do not call check_subagent_status/read_subagent_log again in this turn "
    "to poll for completion. End your turn now (tell the user it's still working) unless "
    "the user explicitly asked you to wait and re-check right now."
)
_DELEGATION_PENDING_QUESTION_HINT = (
    "The sub-agent is blocked waiting for the user's answer to pending_question. It was sent "
    "directly to the user in this chat; you cannot answer or relay it yourself. Tell the user "
    "the task is waiting for their answer (quote the question and when it expires): their next "
    "text message in this chat, or a tap on an answer button, goes to the sub-agent. Then end "
    "your turn."
)
_DELEGATION_NON_TERMINAL_STATUSES = (TaskStatus.PENDING.value, TaskStatus.RUNNING.value)
_DELEGATION_STATUS_LOG_TAIL_LINES = 10


def _as_utc(ts: datetime) -> datetime:
    """Aware UTC datetime; naive timestamps are taken as UTC."""
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def _fmt_utc(ts: datetime) -> str:
    return _as_utc(ts).strftime("%Y-%m-%d %H:%M UTC")


def summary_staleness_header(written_at: datetime, covers_until: datetime) -> str:
    """Harness-written first line of a compaction summary: when it was written and how
    recent the history it covers is, so the model treats it as a dated snapshot."""
    return (
        f"[Session summary, written {_fmt_utc(written_at)}, covers history up to "
        f"{_fmt_utc(covers_until)}; facts may be outdated - verify external state "
        "(GitHub PRs/issues, tasks) before acting on it]"
    )


def _replay_gap(records: list[SessionRecord]) -> dict[str, int] | None:
    """Return the drop stats of the replay's gap marker, or None if replay dropped nothing."""
    for record in records:
        gap = record.payload.get(REPLAY_GAP_PAYLOAD_KEY)
        if record.record_type == SessionRecordType.USER_MESSAGE and isinstance(gap, dict):
            return {
                "dropped_turns": int(gap.get("dropped_turns", 0)),
                "dropped_records": int(gap.get("dropped_records", 0)),
                "dropped_tokens": int(gap.get("dropped_tokens", 0)),
            }
    return None


def _with_still_running_hint(payload: dict[str, Any]) -> dict[str, Any]:
    """Attach an anti-polling hint to a check_subagent_status/read_subagent_log
    result when the task is still pending/running.

    Without this, a model asked to babysit a delegated task tends to call
    these tools back-to-back in a tight loop until it sees a terminal status,
    even though a completion notification fires automatically - each such
    call burns a full round trip for no new information.
    """
    if payload.get("status") in _DELEGATION_NON_TERMINAL_STATUSES:
        payload["hint"] = _DELEGATION_STILL_RUNNING_HINT
    return payload


def _delegation_status_payload(
    task: TaskRecord, recent_log: list[str], question: dict[str, Any] | None = None
) -> dict[str, Any]:
    """check_subagent_status result for a found task.

    ``workspace`` surfaces the resolved branch/worktree at the top level, so a follow-up
    round can reuse ``workspace.branch``. ``pending_question`` is the question the sub-agent
    is blocked on (None if none); ``last_question`` is the latest question it is no longer
    waiting on, with its outcome. ``question`` is the coordinator's ``question_state()``.
    """
    payload: dict[str, Any] = {"found": True, **task.model_dump(mode="json")}
    payload["workspace"] = task_workspace_info(task.metadata)
    payload["recent_log"] = recent_log
    pending = question if question is not None and question.get("status") == "pending" else None
    payload["pending_question"] = (
        {key: pending.get(key) for key in ("question", "asked_at", "expires_at")}
        if pending is not None
        else None
    )
    if question is not None and pending is None:
        payload["last_question"] = question
    payload = _with_still_running_hint(payload)
    if pending is not None and "hint" in payload:
        payload["hint"] = _DELEGATION_PENDING_QUESTION_HINT
    return payload


def _turn_kind(event: OrchestratorEvent) -> str:
    """Producer of a turn, for queue logs."""
    if event.metadata.get("delegation_feedback"):
        return "delegation_feedback"
    return event.source.value


def _ordered_recent_turn_ids(
    chat_records: "list[SessionRecord]", keep_recent_turns: int
) -> set[str]:
    """Return the set of the last ``keep_recent_turns`` turn_ids in sequence order.

    Synthetic turns (``compaction-*`` summaries, ``confirmation-<id>`` resolutions)
    never count toward the kept window. Resolution turns stored after the first kept
    turn are kept with it. Records without a turn_id are ignored.
    """
    if keep_recent_turns <= 0:
        return set()
    confirmation_turn_ids = {r.turn_id for r in chat_records if is_confirmation_record(r)}
    ordered: list[str] = []
    seen: set[str] = set()
    for r in sorted(chat_records, key=lambda x: x.sequence):
        tid = r.turn_id
        if not tid or tid.startswith("compaction-") or tid in seen:
            continue
        seen.add(tid)
        ordered.append(tid)
    real = [tid for tid in ordered if tid not in confirmation_turn_ids]
    if not real:
        return set()
    first_kept = ordered.index(real[-keep_recent_turns:][0])
    return set(ordered[first_kept:])


class Orchestrator:
    """
    Turn-based orchestrator executing via Pydantic AI turn adapter.

    Handles idempotency, session lock, replay assembly, LLM completion,
    and atomic persistence of turn artifacts.
    """

    def __init__(
        self,
        store: StoreFacadeInterface,
        config: RuntimeConfig,
        idempotency: IngressIdempotencyService,
        session_factory: SessionContextFactory,
        attachment_downloader: AttachmentDownloaderInterface | None = None,
        memory_retrieval: MemoryRetrievalInterface | None = None,
        pydantic_ai_adapter: PydanticAITurnAdapter | None = None,
        delegation_coordinator: DelegationCoordinatorInterface | None = None,
        adapter_cache: TurnAdapterCache | None = None,
        vocabulary_store: Any | None = None,
        usage_service: Any | None = None,
        capability_catalog: CapabilityCatalogInterface | None = None,
        confirmation_service: ConfirmationService | None = None,
        capability_edit_service: CapabilityEditService | None = None,
        turn_queue: SessionTurnQueue | None = None,
    ) -> None:
        self._store = store
        # One turn at a time per session, in arrival order, for every turn producer.
        self._turn_queue = turn_queue if turn_queue is not None else SessionTurnQueue()
        self._confirmations = confirmation_service
        self._capability_edit_service = capability_edit_service
        self._config = config
        self._idempotency = idempotency
        self._attachment_downloader = attachment_downloader
        self._memory_retrieval = memory_retrieval
        self._pydantic_ai_adapter = pydantic_ai_adapter
        self._delegation_coordinator = delegation_coordinator
        self._adapter_cache = adapter_cache
        # Single owner of capability manifest state; refreshed once at every turn start.
        # The fallback (no cross-file tool validation) serves tests and ad-hoc embedding;
        # the app passes the catalog built by bootstrap.
        self._capability_catalog: CapabilityCatalogInterface = (
            capability_catalog
            if capability_catalog is not None
            else CapabilityCatalog(config.config_dir)
        )
        self._session_factory = session_factory
        self._session_traces = SessionTraceManager()
        self._vocabulary_store = vocabulary_store
        self._usage_service = usage_service
        self._compaction_config: CompactionConfig = config.compaction
        self._compaction_service: ChatCompactionService | None = None
        if self._compaction_config.enabled:
            self._compaction_service = ChatCompactionService(
                model_id=self._compaction_config.summarizer_model_id,
                max_tokens=self._compaction_config.summarizer_max_tokens,
                prompt=self._compaction_config.compaction_prompt,
            )
        self._compaction_backoff = CompactionBackoffTracker()
        self._recap_config: RecapConfig = config.recap
        self._recap_service: SessionRecapService | None = None
        if self._recap_config.enabled:
            self._recap_service = SessionRecapService(
                model_id=self._recap_config.model_id,
                max_tokens=self._recap_config.max_tokens,
                max_input_chars=self._recap_config.max_input_chars,
                prompt=self._recap_config.prompt,
            )

    async def execute_turn(
        self,
        event: OrchestratorEvent,
        tool_call_notifier: "Callable[[str, str], Awaitable[None]] | None" = None,
        streaming_text_notifier: "Callable[[str], Awaitable[None]] | None" = None,
        compaction_notifier: "Callable[[], Awaitable[None]] | None" = None,
    ) -> OrchestratorResult | None:
        """
        Execute one turn for the given event.

        Returns OrchestratorResult on success, None if duplicate (caller
        should not send a response). Raises on lock timeout, missing session,
        or provider failure.

        Turns of one session run one at a time, in arrival order: the turn first
        waits for its slot in the in-process ``SessionTurnQueue`` (raising
        ``LockAcquisitionError`` on timeout), then runs inside a ``SessionContext``
        (acquired via ``session_factory``) which handles the cross-process session
        lock and tracks turn count.
        """
        source = event.source.value
        key = self._idempotency.build_key(source, event.event_id)
        is_dup, _ = await self._idempotency.check_and_register(
            source, event.event_id, ttl_seconds=self._config.store.idempotency_retention_seconds
        )
        if is_dup:
            logger.info("orchestrator.duplicate_ignored", event_id=event.event_id, key=key)
            return None

        # Bind the trace id before the turn slot and the session lock are taken so the
        # queue wait and the lock wait / acquire / release events are correlated.
        token = set_trace_id(event.trace_id)
        try:
            # Session state and history are read only once the slot is held, so the turn
            # sees everything the previous turn of this session persisted.
            async with self._turn_queue.slot(
                event.session_id, trace_id=event.trace_id, turn_kind=_turn_kind(event)
            ):
                ctx = await self._session_factory.resume(event.session_id)
                async with ctx:
                    self._compaction_backoff.hydrate(
                        event.session_id, getattr(ctx.state, "compaction_backoff", None)
                    )
                    result = await self._run_turn(
                        event,
                        tool_call_notifier=tool_call_notifier,
                        streaming_text_notifier=streaming_text_notifier,
                        compaction_notifier=compaction_notifier,
                    )
                    ctx.increment_turn_count()
                    self._sync_compaction_backoff(ctx)
                    await self._session_factory.persist_state(ctx)
                    return result
        except LockAcquisitionError as exc:
            logger.warning(
                "orchestrator.lock_timeout",
                session_id=event.session_id,
                trace_id=event.trace_id,
                event_id=event.event_id,
                error=str(exc),
            )
            raise
        finally:
            reset_trace_id(token)

    async def _run_turn_pydantic_ai(
        self,
        *,
        messages: list[LLMMessage],
        current_user_message: LLMMessage,
        user_content: str,
        attachments: list[AttachmentMeta],
        session_id: str,
        turn_id: str,
        trace_id: str,
        user_id: str | None = None,
        model_id_override: str | None = None,
        tool_call_notifier: Callable[[str, str], Awaitable[None]] | None = None,
        streaming_text_notifier: Callable[[str], Awaitable[None]] | None = None,
        effective_config: "RuntimeConfig | None" = None,
        capability_snapshot: CapabilitySnapshot | None = None,
        created_confirmations: list[ConfirmationRequest] | None = None,
    ) -> OrchestratorResult:
        """Execute a turn via the configured Pydantic AI adapter.

        ``capability_snapshot`` is the one snapshot of this turn (taken in ``_run_turn``);
        the adapter, tool params and the prompt trace all use it.

        Confirmations created by tools during the turn are appended to
        ``created_confirmations`` so the caller can render them.
        """
        cfg = effective_config if effective_config is not None else self._config
        snapshot = (
            capability_snapshot
            if capability_snapshot is not None
            else self._capability_catalog.current()
        )

        # Option C: use the adapter cache when available to avoid rebuilding
        # the system prompt and tool list on every turn with a capability
        # override.  The cache is keyed by (enabled, denied, snapshot revision) so
        # adapters are reused across turns that share the same capability set and
        # manifest revision, and rebuilt when a manifest changes.
        if self._adapter_cache is not None:
            adapter: PydanticAITurnAdapter = self._adapter_cache.get_or_build(cfg, snapshot)
        elif self._pydantic_ai_adapter is None:
            # Neither cache nor adapter is configured — programming error.
            raise RuntimeError("Pydantic AI adapter not configured")
        elif effective_config is not None and effective_config is not self._config:
            # Legacy fallback: rebuild ad-hoc when a capability override is
            # present and no cache is configured.
            adapter = PydanticAITurnAdapter(
                model_id=f"anthropic:{cfg.model.default_model_id}",
                max_tokens=self._config.model.max_tokens_default,
                config=effective_config,
                snapshot=snapshot,
            )
        else:
            adapter = self._pydantic_ai_adapter

        model_id = model_id_override or cfg.model.default_model_id
        if model_id not in cfg.model.model_allowlist:
            model_id = cfg.model.default_model_id

        msg_dicts = [
            {"role": m.role.value, "content": m.content, "content_blocks": m.content_blocks}
            for m in messages
        ]
        tool_params = build_tool_runtime_params(cfg, snapshot)
        memory_handler = None
        if self._memory_retrieval:

            def _handler(q: str, limit: int, mt: list[str] | None) -> dict[str, Any]:
                return self._memory_search(q, limit, mt, user_id=user_id)

            memory_handler = _handler
        delegation_handler = None
        delegation_status_handler = None
        delegation_cancel_handler = None
        delegation_log_handler = None
        if self._delegation_coordinator is not None:
            coordinator = self._delegation_coordinator

            async def delegation_handler(payload: dict[str, Any]) -> dict[str, Any]:
                try:
                    import logfire

                    ctx = logfire.get_context()
                    if ctx:
                        payload["logfire_context"] = dict(ctx)
                except Exception:
                    pass
                return await coordinator.enqueue_from_tool(
                    session_id=session_id,
                    turn_id=turn_id,
                    trace_id=trace_id,
                    user_id=user_id,
                    request=payload,
                )

            async def delegation_status_handler(task_id: str) -> dict[str, Any]:
                task = await coordinator.get_task(task_id, session_id=session_id)
                if task is None:
                    return {"found": False, "task_id": task_id}
                recent_log = await coordinator.read_log_lines(
                    task_id, _DELEGATION_STATUS_LOG_TAIL_LINES
                )
                return _delegation_status_payload(
                    task, recent_log, coordinator.question_state(task_id)
                )

            async def delegation_cancel_handler(task_id: str) -> dict[str, Any]:
                cancelled = await coordinator.cancel_task(task_id, session_id=session_id)
                if cancelled is None:
                    return {"found": False, "task_id": task_id}
                return {"found": True, **cancelled.model_dump(mode="json")}

            async def delegation_log_handler(task_id: str, tail_lines: int) -> dict[str, Any]:
                result = await coordinator.read_task_log(
                    task_id, session_id=session_id, tail_lines=tail_lines
                )
                if result is None:
                    return {"found": False, "task_id": task_id}
                return _with_still_running_hint({"found": True, **result})

        deps = TurnDeps(
            memory_search_handler=memory_handler,
            delegation_enqueue_handler=delegation_handler,
            delegation_status_handler=delegation_status_handler,
            delegation_cancel_handler=delegation_cancel_handler,
            delegation_log_handler=delegation_log_handler,
            tool_runtime_params=tool_params,
            tool_call_notifier=tool_call_notifier,
            streaming_text_notifier=streaming_text_notifier,
            user_id=user_id,
            vocabulary_store=self._vocabulary_store,
            # A system turn with no known requester leaves the approver unbound: binding it
            # to the placeholder id would make the confirmation unpressable.
            confirmation_requester=self._build_confirmation_requester(
                session_id,
                created_confirmations,
                None if user_id == SYSTEM_USER_ID else user_id,
            ),
            capability_edit_service=self._capability_edit_service,
        )
        try:
            await self._persist_turn_start(
                session_id=session_id,
                turn_id=turn_id,
                user_content=user_content,
                attachments=attachments,
                user_id=user_id,
            )
            response_text, new_msgs, usage = await adapter.run_turn(
                messages=msg_dicts,
                deps=deps,
                trace_id=trace_id,
                model_id=model_id,
            )
        except asyncio.CancelledError as _cancel_exc:
            # User cancelled via /stop. Persist whatever was captured so the turn
            # appears in history with real tool call records (if any), preserving
            # context for the next message. asyncio.shield ensures persistence
            # completes even if another cancellation arrives (e.g. app shutdown).
            partial_msgs = (
                _cancel_exc.partial_messages
                if isinstance(_cancel_exc, TurnCancelledWithPartial)
                else []
            )
            try:
                if partial_msgs:
                    now = datetime.now(UTC)
                    assistant_msg_id = f"msg-{turn_id}-assistant"
                    assistant_records = _new_messages_to_session_records(
                        partial_msgs,
                        session_id=session_id,
                        turn_id=turn_id,
                        timestamp=now,
                        assistant_msg_id=assistant_msg_id,
                        model_id=model_id,
                        user_id=user_id,
                    )
                    # Ensure at least one ASSISTANT_MESSAGE record exists.
                    if not any(
                        r.record_type == SessionRecordType.ASSISTANT_MESSAGE
                        for r in assistant_records
                    ):
                        assistant_records.append(
                            SessionRecord(
                                session_id=session_id,
                                sequence=0,
                                event_id=assistant_msg_id,
                                turn_id=turn_id,
                                timestamp=now,
                                record_type=SessionRecordType.ASSISTANT_MESSAGE,
                                payload={
                                    "message_id": assistant_msg_id,
                                    "content": "[Turn cancelled by user]",
                                    "model_id": model_id,
                                },
                            )
                        )
                    await asyncio.shield(
                        persist_turn_initial(
                            self._store.sessions,
                            self._config,
                            session_id=session_id,
                            turn_id=turn_id,
                            user_text=user_content,
                            assistant_records=assistant_records,
                            user_id=user_id,
                        )
                    )
                    await asyncio.shield(
                        persist_turn_terminal(
                            self._store.sessions,
                            session_id=session_id,
                            turn_id=turn_id,
                            terminal_status=TurnTerminalStatus.CANCELLED,
                        )
                    )
                else:
                    await asyncio.shield(
                        persist_turn_failed(
                            self._store.sessions,
                            self._config,
                            session_id=session_id,
                            turn_id=turn_id,
                            user_text=user_content,
                            user_id=user_id,
                            status=TurnTerminalStatus.CANCELLED,
                            assistant_content="[Turn cancelled by user]",
                        )
                    )
            except Exception:
                logger.warning(
                    "orchestrator.cancel_persist_failed",
                    session_id=session_id,
                    turn_id=turn_id,
                )
            raise
        except ToolCallFailedWithPartial as exc:
            # Tool-arg retries exhausted (e.g. empty args). Degrade gracefully:
            # persist as COMPLETED and return the model's own text to the user.
            cause_type, cause_detail = extract_cause_detail(exc)
            logger.warning(
                "orchestrator.unexpected_model_behavior",
                session_id=session_id,
                turn_id=turn_id,
                error=str(exc),
                cause_type=cause_type,
                cause_detail=cause_detail,
            )
            recovered_text = exc.recovered_text or (
                "I encountered a tool error and could not complete the action. "
                "Please try again or rephrase your request."
            )
            try:
                now = datetime.now(UTC)
                assistant_msg_id = f"msg-{turn_id}-assistant"
                partial_records = _new_messages_to_session_records(
                    exc.partial_messages,
                    session_id=session_id,
                    turn_id=turn_id,
                    timestamp=now,
                    assistant_msg_id=assistant_msg_id,
                    model_id=model_id,
                    user_id=user_id,
                )
                if not any(
                    r.record_type == SessionRecordType.ASSISTANT_MESSAGE for r in partial_records
                ):
                    partial_records.append(
                        SessionRecord(
                            session_id=session_id,
                            sequence=0,
                            event_id=assistant_msg_id,
                            turn_id=turn_id,
                            timestamp=now,
                            record_type=SessionRecordType.ASSISTANT_MESSAGE,
                            payload={
                                "message_id": assistant_msg_id,
                                "content": recovered_text,
                                "model_id": model_id,
                            },
                        )
                    )
                await persist_turn_initial(
                    self._store.sessions,
                    self._config,
                    session_id=session_id,
                    turn_id=turn_id,
                    user_text=user_content,
                    assistant_records=partial_records,
                    user_id=user_id,
                )
                await persist_turn_terminal(
                    self._store.sessions,
                    session_id=session_id,
                    turn_id=turn_id,
                    terminal_status=TurnTerminalStatus.DEGRADED,
                )
            except Exception:
                logger.warning(
                    "orchestrator.tool_call_failed_persist_error",
                    session_id=session_id,
                    turn_id=turn_id,
                )
            return OrchestratorResult(text=recovered_text)
        except UnexpectedModelBehavior as exc:
            # Tool call failed because the tool is not registered (e.g. capability disabled).
            # Persist a failed turn record so the turn appears in session history.
            try:
                await persist_turn_failed(
                    self._store.sessions,
                    self._config,
                    session_id=session_id,
                    turn_id=turn_id,
                    user_text=user_content,
                    user_id=user_id,
                    status=TurnTerminalStatus.FAILED,
                    assistant_content=f"[Tool call failed: {exc}]",
                )
            except Exception:
                logger.warning(
                    "orchestrator.unexpected_behavior_persist_failed",
                    session_id=session_id,
                    turn_id=turn_id,
                )
            raise
        except ModelHTTPError as exc:
            # Anthropic API returned an HTTP error (e.g. 403, 429, 5xx).
            # Persist a failed turn so the session history stays consistent, then re-raise
            # so the API layer can surface a user-friendly message.
            logger.warning(
                "orchestrator.model_http_error",
                session_id=session_id,
                turn_id=turn_id,
                status_code=exc.status_code,
            )
            try:
                await persist_turn_failed(
                    self._store.sessions,
                    self._config,
                    session_id=session_id,
                    turn_id=turn_id,
                    user_text=user_content,
                    user_id=user_id,
                    status=TurnTerminalStatus.FAILED,
                    assistant_content=f"[API error {exc.status_code}]",
                )
            except Exception:
                logger.warning(
                    "orchestrator.model_http_error_persist_failed",
                    session_id=session_id,
                    turn_id=turn_id,
                )
            raise
        prompt_trace: dict[str, Any] | None = None
        if self._config.model.prompt_trace_enabled:
            active_ids = active_capabilities_for(cfg, snapshot)[1]
            prompt_trace = {
                "system_prompt": adapter.system_prompt,
                "capabilities": {
                    "revision": snapshot.revision,
                    "active": active_ids,
                    "manifest_sha256": snapshot.file_hashes(active_ids),
                },
                "user_prompt": {
                    "content": current_user_message.content,
                    "content_blocks": current_user_message.content_blocks,
                },
            }
        now = datetime.now(UTC)
        assistant_msg_id = f"msg-{turn_id}-assistant"
        assistant_records = _new_messages_to_session_records(
            new_msgs,
            session_id=session_id,
            turn_id=turn_id,
            timestamp=now,
            assistant_msg_id=assistant_msg_id,
            model_id=model_id,
            usage=usage,
            user_id=user_id,
        )
        if not assistant_records:
            fallback_payload: dict[str, Any] = {
                "message_id": assistant_msg_id,
                "content": response_text,
                "model_id": model_id,
            }
            if usage is not None:
                fallback_payload["usage"] = usage
            if user_id is not None:
                fallback_payload["user_id"] = user_id
            assistant_records = [
                SessionRecord(
                    session_id=session_id,
                    sequence=0,
                    event_id=assistant_msg_id,
                    turn_id=turn_id,
                    timestamp=now,
                    record_type=SessionRecordType.ASSISTANT_MESSAGE,
                    payload=fallback_payload,
                )
            ]
        pending_ask = _extract_pending_ask_question(
            new_msgs, session_id=session_id, turn_id=turn_id
        )
        _webapp_result = _extract_pending_webapp_buttons(new_msgs)
        pending_webapp_buttons: list[dict[str, str]] | None = None
        pending_webapp_message: str | None = None
        if _webapp_result is not None:
            pending_webapp_buttons, pending_webapp_message = _webapp_result
        initial_persisted = False
        try:
            await persist_turn_initial(
                self._store.sessions,
                self._config,
                session_id=session_id,
                turn_id=turn_id,
                user_text=user_content,
                assistant_records=assistant_records,
                attachments=[a.model_dump() for a in attachments],
                prompt_trace=prompt_trace,
                user_id=user_id,
            )
            initial_persisted = True
            await persist_turn_terminal(
                self._store.sessions,
                session_id=session_id,
                turn_id=turn_id,
            )
            return OrchestratorResult(
                text=response_text,
                pending_ask=pending_ask,
                pending_webapp_buttons=pending_webapp_buttons,
                pending_webapp_message=pending_webapp_message,
            )
        except Exception:
            if initial_persisted:
                await persist_turn_terminal_failed(
                    self._store.sessions,
                    session_id=session_id,
                    turn_id=turn_id,
                )
            else:
                await persist_turn_failed(
                    self._store.sessions,
                    self._config,
                    session_id=session_id,
                    turn_id=turn_id,
                    user_text=user_content,
                    user_id=user_id,
                )
            raise

    async def _persist_turn_start(
        self,
        *,
        session_id: str,
        turn_id: str,
        user_content: str,
        attachments: list[AttachmentMeta],
        user_id: str | None,
    ) -> None:
        """Write the turn's user message before the model runs (never raises).

        A crash, hang or restart mid-turn then does not lose it: replay shows the turn
        as interrupted. This turn's replay and compaction ran before, so its own request
        does not see the message twice. If this write fails, the end-of-turn writers
        still persist the message.
        """
        try:
            await persist_turn_started(
                self._store.sessions,
                session_id=session_id,
                turn_id=turn_id,
                user_text=user_content,
                attachments=[a.model_dump() for a in attachments],
                user_id=user_id,
            )
        except Exception:
            logger.warning(
                "orchestrator.turn_start_persist_failed",
                session_id=session_id,
                turn_id=turn_id,
                exc_info=True,
            )

    async def _run_turn(
        self,
        event: OrchestratorEvent,
        tool_call_notifier: Callable[[str, str], Awaitable[None]] | None = None,
        streaming_text_notifier: Callable[[str], Awaitable[None]] | None = None,
        compaction_notifier: Callable[[], Awaitable[None]] | None = None,
    ) -> OrchestratorResult:
        user_text = extract_user_text(event)
        attachments = gather_attachments(event)
        attachment_context = format_attachment_context(attachments)
        # Neutralized once all user-controlled text (incl. attachment file names) is in.
        user_content = (
            neutralize_confirmation_marker((user_text + attachment_context).strip())
            or _PLACEHOLDER_EMPTY
        )

        turn_id = event.event_id
        session_id = event.session_id
        trace_id = event.trace_id

        raw_text = extract_raw_text_for_multimodal(event)
        content_blocks = await build_user_content_blocks(
            raw_text, attachments, self._attachment_downloader, trace_id
        )
        if content_blocks is not None:
            for block in content_blocks:
                # Text blocks carry the user's text, file names and text-file content.
                if block.get("type") == "text":
                    block["text"] = neutralize_confirmation_marker(block["text"])
            user_message = LLMMessage(
                role=MessageRole.USER, content="", content_blocks=content_blocks
            )
        else:
            user_message = LLMMessage(role=MessageRole.USER, content=user_content)

        effective_config: RuntimeConfig | None = None
        if event.capabilities_override is not None:
            modified_caps = CapabilitiesPolicyConfig(
                enabled_capabilities=event.capabilities_override,
                denied_capabilities=self._config.capabilities.denied_capabilities,
            )
            effective_config = self._config.model_copy(update={"capabilities": modified_caps})

        # Exactly one capability snapshot per turn: the mismatch check, the adapter (system
        # prompt + tools) and the tool runtime params all see the same manifest revision.
        # A broken manifest on disk never raises here; the catalog keeps the last-known-good.
        capability_snapshot = self._capability_catalog.refresh()

        token = set_trace_id(trace_id)
        try:
            with self._session_traces.session_trace(session_id, turn_id):
                await self._expire_due_confirmations(session_id)
                records = await self._replay(session_id)
                if await self._reconcile_pending_confirmations(session_id, records):
                    records = await self._replay(session_id)

                # Check if compaction is needed before building messages. Replay
                # dropping complete turns forces it: the dropped turns are in no
                # summary, and the replay-truncated context never reaches the token
                # threshold, so without this they would never be summarized.
                gap = _replay_gap(records)
                if gap is not None:
                    logger.warning(
                        "replay.turns_dropped",
                        session_id=session_id,
                        trace_id=trace_id,
                        dropped_turns=gap["dropped_turns"],
                        dropped_records=gap["dropped_records"],
                        dropped_tokens=gap["dropped_tokens"],
                    )
                compact_records = await self._should_compact_session(
                    session_id, force=gap is not None
                )
                if compact_records is not None and self._compaction_backed_off(
                    session_id, trace_id, forced=gap is not None
                ):
                    # The summarizer failed recently: replay as without compaction
                    # (token budget, low watermark, gap marker) until the backoff ends.
                    compact_records = None
                if compact_records is not None:
                    if gap is not None:
                        logger.info(
                            "orchestrator.compaction_forced_by_replay_drop",
                            session_id=session_id,
                            trace_id=trace_id,
                            dropped_turns=gap["dropped_turns"],
                            dropped_records=gap["dropped_records"],
                        )
                    compacted = await self._compact_session(
                        session_id, event.trace_id, event.user_id, records=compact_records
                    )
                    if compacted and compaction_notifier is not None:
                        with suppress(Exception):
                            await compaction_notifier()
                    # A skipped or failed compaction leaves the session untouched: the
                    # replay above (and its gap marker) stays valid, no re-read and no
                    # second drop warning for the same turn.
                    remaining_gap = None
                    if compacted:
                        records = await self._replay(session_id)
                        remaining_gap = _replay_gap(records)
                    if remaining_gap is not None:
                        # The kept-recent window alone exceeds the budget: the replay's
                        # gap marker tells the model.
                        logger.warning(
                            "replay.turns_dropped_after_compaction",
                            session_id=session_id,
                            trace_id=trace_id,
                            dropped_turns=remaining_gap["dropped_turns"],
                            dropped_records=remaining_gap["dropped_records"],
                            dropped_tokens=remaining_gap["dropped_tokens"],
                        )

                messages = records_to_messages(records)

                # Preemptive check: if the most-recent turn's history references
                # tools that are no longer active, warn the user before the LLM
                # tries to call them and crashes.
                cfg_for_check = effective_config if effective_config is not None else self._config
                mismatch_msg = self._detect_tool_mismatch(
                    records, cfg_for_check, capability_snapshot
                )
                if mismatch_msg:
                    logger.warning(
                        "orchestrator.tool_mismatch_detected",
                        session_id=session_id,
                        trace_id=trace_id,
                    )
                    return OrchestratorResult(text=mismatch_msg)

                messages.append(user_message)

                created: list[ConfirmationRequest] = []
                try:
                    result = await self._run_turn_pydantic_ai(
                        messages=messages,
                        current_user_message=user_message,
                        user_content=user_content,
                        attachments=attachments,
                        session_id=session_id,
                        turn_id=turn_id,
                        trace_id=trace_id,
                        user_id=event.user_id,
                        model_id_override=event.model_id_override,
                        tool_call_notifier=tool_call_notifier,
                        streaming_text_notifier=streaming_text_notifier,
                        effective_config=effective_config,
                        capability_snapshot=capability_snapshot,
                        created_confirmations=created,
                    )
                except BaseException:
                    await self._discard_confirmations(created)
                    raise
                result.confirmations = created
                return result
        finally:
            reset_trace_id(token)

    def _build_confirmation_requester(
        self, session_id: str, created: list[ConfirmationRequest] | None, user_id: str | None
    ) -> Callable[[ConfirmationDraft], Awaitable[ConfirmationRequestResult]] | None:
        service = self._confirmations
        if service is None:
            return None

        async def _request(draft: ConfirmationDraft) -> ConfirmationRequestResult:
            if draft.origin_tool_name not in CONFIRMATION_TOOL_NAMES:
                # Only registered tools' pending results are reconciled after a restart or
                # /stop; an unregistered tool's proposal would be left pending forever.
                logger.error(
                    "orchestrator.confirmation_tool_not_registered",
                    session_id=session_id,
                    tool_name=draft.origin_tool_name,
                    kind=draft.kind,
                )
                raise RuntimeError(
                    f"Tool {draft.origin_tool_name!r} requested a confirmation but is not in "
                    "CONFIRMATION_TOOL_NAMES (assistant.core.confirmation.history)"
                )
            outcome = await service.request(session_id, draft, user_id=user_id)
            if outcome.created and outcome.request is not None and created is not None:
                created.append(outcome.request)
            return outcome

        return _request

    async def _expire_due_confirmations(self, session_id: str) -> None:
        # Writes `expired` records for timed-out confirmations before history is read.
        if self._confirmations is None:
            return
        try:
            await self._confirmations.expire_due(session_id)
        except Exception:
            logger.warning(
                "orchestrator.confirmation_expiry_failed", session_id=session_id, exc_info=True
            )

    async def _reconcile_pending_confirmations(
        self, session_id: str, records: list[SessionRecord]
    ) -> bool:
        # A proposal whose replayed tool result still says `pending_confirmation` but that
        # has no resolution record gets one, so the agent stops waiting for it: `expired`
        # if this process no longer tracks it (e.g. after a restart), its final state if
        # it is already final (e.g. a /stop-ed turn). True when history must be re-read.
        if self._confirmations is None:
            return False
        pending_ids = unresolved_pending_ids(records)
        if not pending_ids:
            return False
        try:
            return await self._confirmations.reconcile_pending(session_id, pending_ids)
        except Exception:
            logger.warning(
                "orchestrator.confirmation_reconcile_failed", session_id=session_id, exc_info=True
            )
            return False

    async def _discard_confirmations(self, created: list[ConfirmationRequest]) -> None:
        # A failed/cancelled turn never renders its confirmations; free the session slot.
        # No history record here. Most failures persist no tool call, so a record would
        # relate to nothing the agent can see. A /stop persists the partial turn, including
        # the `pending_confirmation` tool result, as a cancelled turn; reconcile_pending
        # writes the `failed` record at the start of the next turn, after that turn.
        if self._confirmations is None:
            return
        for request in created:
            with suppress(Exception):
                await asyncio.shield(
                    self._confirmations.discard(
                        request.confirmation_id,
                        "The turn did not complete, so the confirmation was never shown.",
                        record=False,
                    )
                )

    def _memory_search(
        self,
        query: str,
        limit: int,
        memory_types: list[str] | None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        if self._memory_retrieval is None:
            return {
                "status": "unavailable",
                "reason": "memory retrieval unavailable",
                "matches": [],
            }
        intent_types: list[MemoryType] = []
        for raw in memory_types or []:
            try:
                intent_types.append(MemoryType(raw))
            except ValueError:
                continue
        retrieval_query = RetrievalQuery(
            user_id=user_id,
            user_query_text=query.strip() if query else "",
            intent_types=intent_types,
        )
        retrieval_result = self._memory_retrieval.retrieve(retrieval_query)
        bounded_limit = max(1, min(limit, 5))
        matches: list[dict[str, Any]] = []
        for scored in retrieval_result.scored_artifacts[:bounded_limit]:
            artifact = scored.artifact
            body = artifact.body.strip()
            if len(body) > MEMORY_SEARCH_MATCH_BODY_MAX_CHARS:
                body = body[:MEMORY_SEARCH_MATCH_BODY_MAX_CHARS] + "... [truncated]"
            matches.append({"body": body})
        return {
            "status": "ok",
            "query": query,
            "matches": matches,
        }

    def _detect_tool_mismatch(
        self,
        records: "list[SessionRecord]",
        config: "RuntimeConfig",
        snapshot: CapabilitySnapshot | None = None,
    ) -> str | None:
        """Return a warning string if the most-recent turn references unavailable tools.

        Only the most recent replayed turn is inspected.  ``build_replay``
        returns whole turns (complete ones, and interrupted ones with their user
        message), so the last record's ``turn_id`` identifies that turn.
        If the last turn had no tool calls (e.g. a plain-text reply
        after a capability change), the check short-circuits: the model has
        already adapted and must not be blocked.

        Synthetic confirmation-resolution turns (``confirmation-<id>``) are not model
        turns and are skipped when picking the most recent turn. Otherwise a resolution
        record (from a button press, or written by turn-start reconciliation after a
        restart) would hide the tool calls of the real last turn and let the LLM run
        where the user should get the warning.

        MCP tools (``mcp_<server>_<tool>``, see ``is_mcp_tool_name``) are excluded from
        the comparison: they are discovered from the servers at runtime and are not
        listed as tool ids.

        Returns ``None`` when no mismatch is detected (common path).
        """
        # Identify the most recently completed turn.  Records from build_replay
        # are ordered by sequence and represent only complete turns, so the last
        # record's turn_id is the most recently completed turn.
        confirmation_turn_ids = {r.turn_id for r in records if is_confirmation_record(r)}
        last_turn_id: str | None = None
        for record in records:
            if record.turn_id not in confirmation_turn_ids:
                last_turn_id = record.turn_id

        if last_turn_id is None:
            return None

        # Only examine tool calls from the most recently completed turn.
        # If that turn had no tool calls, no mismatch is possible.
        historical_tools: set[str] = set()
        for record in records:
            if (
                record.record_type == SessionRecordType.ASSISTANT_TOOL_CALL
                and record.turn_id == last_turn_id
            ):
                tool_name = record.payload.get("tool_name", "")
                if tool_name and not (
                    is_mcp_tool_name(tool_name) or tool_name.startswith(_LEGACY_MCP_TOOL_PREFIXES)
                ):
                    historical_tools.add(tool_name)

        if not historical_tools:
            return None

        if snapshot is None:
            snapshot = self._capability_catalog.current()
        current_tools = collect_enabled_tool_ids(active_capabilities_for(config, snapshot))
        missing = historical_tools - current_tools
        if not missing:
            return None

        tools_str = ", ".join(f"`{t}`" for t in sorted(missing))
        return (
            f"\u26a0\ufe0f Your session history references tools that are not currently active: "
            f"{tools_str}. "
            f"Please re-enable the required capability before continuing."
        )

    @property
    def compaction_enabled(self) -> bool:
        """Whether chat compaction is configured and available."""
        return self._compaction_service is not None

    async def compact_session(self, session_id: str, trace_id: str, user_id: str | None) -> bool:
        """Compact the session on demand, bypassing the token/turn thresholds.

        Runs in the session's turn slot and under the session lock, so it cannot
        interleave with a turn.
        ``max_compactions`` is not enforced; the kept-recent-turns window still applies.
        The summarizer-failure backoff is bypassed (the user asked explicitly), but a
        failure still extends it and a success clears it.

        Returns True if the session was compacted, False if there was nothing
        to compact. Raises on lock timeout or missing session.
        """
        if self._compaction_service is None:
            return False
        async with self._turn_queue.slot(session_id, trace_id=trace_id, turn_kind="compaction"):
            ctx = await self._session_factory.resume(session_id)
            async with ctx:
                self._compaction_backoff.hydrate(
                    session_id, getattr(ctx.state, "compaction_backoff", None)
                )
                compacted = await self._compact_session(
                    session_id, trace_id, user_id, enforce_limit=False
                )
                if self._sync_compaction_backoff(ctx):
                    await self._session_factory.persist_state(ctx)
                return compacted

    def _sync_compaction_backoff(self, ctx: SessionContext) -> bool:
        """Mirror the in-memory backoff of the session into its persisted state.

        Returns True when the state changed (the caller persists it).
        """
        current = self._compaction_backoff.get(ctx.session_id)
        persisted = getattr(ctx.state, "compaction_backoff", None)
        if not isinstance(persisted, CompactionBackoffState):
            persisted = None
        if persisted == current:
            return False
        ctx.state.compaction_backoff = current
        return True

    def _compaction_backed_off(self, session_id: str, trace_id: str, *, forced: bool) -> bool:
        """True (and logs the skip) when automatic compaction waits after a failure."""
        state = self._compaction_backoff.blocking(session_id)
        if state is None:
            return False
        now = self._compaction_backoff.now()
        logger.info(
            "orchestrator.compaction_backoff_skip",
            session_id=session_id,
            trace_id=trace_id,
            forced=forced,
            failures=state.failures,
            last_reason=state.last_reason,
            last_failure_at=state.last_failure_at.isoformat(),
            retry_after=state.retry_after.isoformat(),
            retry_in_seconds=max(0, round((state.retry_after - now).total_seconds())),
        )
        return True

    def session_turn_slot(
        self, session_id: str, *, trace_id: str, turn_kind: str
    ) -> AbstractAsyncContextManager[None]:
        """Hold the session's turn slot, so the body cannot interleave with a turn,
        an automatic compaction or ``/compact`` of this session (used by ``/reset``).

        Raises ``LockAcquisitionError`` when the slot stays busy past the queue timeout.
        """
        return self._turn_queue.slot(session_id, trace_id=trace_id, turn_kind=turn_kind)

    @property
    def recap_enabled(self) -> bool:
        """Whether the /wtf session recap is configured and available."""
        return self._recap_service is not None

    async def recap_session(self, session_id: str, trace_id: str) -> str | None:
        """Recap the session's dialogue in a few lines (the /wtf command).

        Deliberately lock-free: reads a snapshot via ``read_session`` instead of
        resuming the session, so it answers while a turn is in flight (only the in-flight
        turn's user message is persisted yet, so its reply is not covered). Never writes
        to the session.

        Returns None when recap is disabled or there is no dialogue to recap (no LLM
        call). LLM errors propagate to the caller.
        """
        if self._recap_service is None:
            return None
        records = await self._store.sessions.read_session(session_id)
        return await self._recap_service.recap(records, trace_id)

    async def _replay(self, session_id: str) -> list[SessionRecord]:
        """Replay the session's model-facing history within the replay token budget."""
        return await self._store.sessions.replay_for_turn(
            session_id,
            _REPLAY_RECORD_CAP,
            token_budget=self._compaction_config.effective_replay_token_budget,
        )

    async def _should_compact_session(
        self, session_id: str, *, force: bool = False
    ) -> list[SessionRecord] | None:
        """Check whether the session needs compaction based on token usage and turn count.

        ``force`` skips the token threshold (used when replay drops unsummarized
        turns); the turn-count requirement still applies.

        Returns the loaded session records when compaction is needed, or ``None`` otherwise.
        This avoids a redundant ``read_session`` call inside ``_compact_session``.
        """
        if not self._compaction_config.enabled or self._compaction_service is None:
            return None
        records = await self._store.sessions.read_session(session_id)
        if not force:
            total_tokens = await calculate_session_total_tokens(
                self._store.sessions, session_id, records=records
            )
            if total_tokens < self._compaction_config.token_threshold:
                return None
        # Need enough turns to both summarize AND keep verbatim. Otherwise
        # the kept-window swallows everything and compaction is a no-op.
        # Synthetic confirmation-resolution turns are not conversation turns.
        confirmation_turn_ids = {r.turn_id for r in records if is_confirmation_record(r)}
        turn_ids = {
            r.turn_id
            for r in records
            if r.turn_id
            and not r.turn_id.startswith("compaction-")
            and r.turn_id not in confirmation_turn_ids
        }
        required = (
            self._compaction_config.min_turns_before_compact
            + self._compaction_config.keep_recent_turns
        )
        if len(turn_ids) >= required:
            return records
        return None

    async def _compact_session(
        self,
        session_id: str,
        trace_id: str,
        user_id: str | None,
        records: list[SessionRecord] | None = None,
        enforce_limit: bool = True,
    ) -> bool:
        """Compact session by summarizing and clearing history.

        The summary is rolling: the summarizer gets the session's current summaries
        (see ``current_compaction_summaries``: the latest rolling summary, or all
        legacy ones, which it merges) plus the turns being compacted, and the new
        summary supersedes them in replay. Preserves system prompt records
        (constructed by capabilities) and all previously created compaction summary
        records, which stay in the file for history and for the ``max_compactions``
        safety limit (enforced unless ``enforce_limit`` is False).

        Returns True if the session was successfully compacted, False otherwise.

        The usage of the summarized turns is archived for every user who owns one
        of them, so ``user_id`` (the user whose turn triggered compaction) is not
        used for archiving.
        """
        if self._compaction_service is None:
            return False

        if records is None:
            records = await self._store.sessions.read_session(session_id)

        # Collect existing compaction summary records.
        previous_summaries = [
            r for r in records if r.record_type == SessionRecordType.COMPACTION_SUMMARY
        ]

        # Enforce max compactions limit.
        if enforce_limit and len(previous_summaries) >= self._compaction_config.max_compactions:
            logger.warning(
                "orchestrator.compaction_limit_reached",
                session_id=session_id,
                max=self._compaction_config.max_compactions,
            )
            return False

        # Collect ALL system prompt records (capabilities constructs the system prompt).
        system_records = [r for r in records if r.record_type == SessionRecordType.SYSTEM_MESSAGE]

        # The turns to summarize: chat records only. Prior summaries are passed
        # separately as the current state to update, and system messages are left out
        # (the summarizer has its own system prompt).
        chat_records = [
            r
            for r in records
            if r.record_type
            not in (SessionRecordType.COMPACTION_SUMMARY, SessionRecordType.SYSTEM_MESSAGE)
        ]

        # Split chat_records: summarize the older ones, keep the last N turns
        # verbatim so recent conversation context survives compaction intact.
        kept_turn_ids = _ordered_recent_turn_ids(
            chat_records, self._compaction_config.keep_recent_turns
        )
        records_to_summarize = [r for r in chat_records if r.turn_id not in kept_turn_ids]
        kept_records = [r for r in chat_records if r.turn_id in kept_turn_ids]

        if not records_to_summarize:
            # Nothing to summarize — everything fits in the kept window. Compaction
            # would just rewrite the file with no token savings.
            logger.info(
                "orchestrator.compaction_skipped_no_older_turns",
                session_id=session_id,
                trace_id=trace_id,
                kept_turns=len(kept_turn_ids),
            )
            return False

        # Model-facing records as replay shows them: interrupted turns carry their
        # marker, so the summarizer does not describe them as completed.
        messages = records_to_messages(model_facing_turn_records(records_to_summarize))
        current_summaries = [
            str(r.payload.get("content") or "") for r in current_compaction_summaries(records)
        ]
        failure: str | None = None
        error_type: str | None = None
        failure_exc: Exception | None = None
        failure_reason = "error"
        try:
            summary = await self._compaction_service.summarize(
                messages, trace_id, previous_summaries=current_summaries
            )
        except SummaryTruncatedError as exc:
            # Not persisted: a cut-off summary would supersede the previous one.
            error_type = type(exc).__name__
            failure = f"{error_type}: {exc}"
            failure_reason = "truncated"
        except Exception as exc:
            failure_exc = exc
            error_type = type(exc).__name__
            failure = f"{error_type}: {exc}"
        else:
            if not isinstance(summary, str) or not summary.strip():
                error_type = "EmptySummary"
                failure = "summarizer returned an empty summary"
                failure_reason = "empty"
        if failure is not None:
            backoff = self._compaction_backoff.record_failure(session_id, failure)
            logger.warning(
                "orchestrator.compaction_summarize_failed",
                session_id=session_id,
                trace_id=trace_id,
                reason=failure_reason,
                error=failure,
                error_type=error_type,
                attempt=backoff.failures,
                retry_after=backoff.retry_after.isoformat(),
                retry_in_seconds=round(
                    (backoff.retry_after - backoff.last_failure_at).total_seconds()
                ),
                manual=not enforce_limit,
                # A stack trace on the first failure only: programming errors stay
                # diagnosable, an outage does not spam traces on every retry.
                exc_info=failure_exc if backoff.failures == 1 else None,
            )
            return False

        # Build new summary record. The harness, not the summarizer, writes the
        # staleness header: replayed summaries otherwise read as current facts.
        now = datetime.now(UTC)
        covers_until = max(_as_utc(r.timestamp) for r in records_to_summarize)
        compaction_pass = len(previous_summaries) + 1
        new_summary_record = SessionRecord(
            session_id=session_id,
            sequence=len(system_records) + len(previous_summaries),
            event_id=f"compaction-{uuid.uuid4().hex[:8]}",
            turn_id=f"compaction-{now.isoformat()}",
            timestamp=now,
            record_type=SessionRecordType.COMPACTION_SUMMARY,
            payload={
                "message_id": f"summary-{uuid.uuid4().hex[:8]}",
                "content": (
                    f"{summary_staleness_header(now, covers_until)}\n"
                    f"[System Context Summary]\n"
                    f"[Session Compacted - Pass {compaction_pass}]\n\n{summary}"
                ),
                "scope": SystemMessageScope.SESSION.value,
                "written_at": now.isoformat(),
                "covers_until": covers_until.isoformat(),
                # Merged from the current summaries: replay shows only this one.
                ROLLING_SUMMARY_PAYLOAD_KEY: True,
            },
        )

        # Atomically replace session: system_records + previous_summaries + new
        # summary + kept_records (last N turns verbatim). replace_session avoids
        # the gap between clear_session and append where data could be lost
        # (disk error) or corrupted (concurrent writes).
        # The summarizer call above yields to the event loop, and some writers
        # (confirmation resolutions) append outside the session turn lock: carry
        # over anything stored after this snapshot instead of overwriting it.
        records_to_restore = (
            system_records + previous_summaries + [new_summary_record] + kept_records
        )
        snapshot_sequence = max((r.sequence for r in records), default=-1)
        await self._store.sessions.replace_session(
            session_id, records_to_restore, preserve_after_sequence=snapshot_sequence
        )

        # The summarized turns (and their usage payloads) are gone from the session
        # now: move their usage to the /usage archive. Only those turns: the kept
        # turns are still live and counted from the session. Archiving after the
        # replace means a failed replace cannot leave the same turns both live and
        # archived (double counted).
        if self._usage_service is not None:
            try:
                await self._usage_service.archive_compacted_usage(
                    session_id, records, {r.turn_id for r in records_to_summarize}
                )
            except Exception as exc:
                logger.warning(
                    "orchestrator.compaction_archive_failed",
                    session_id=session_id,
                    trace_id=trace_id,
                    error=str(exc),
                    exc_info=True,
                )

        backoff_cleared = self._compaction_backoff.reset(session_id)
        logger.info(
            "orchestrator.session_compacted",
            session_id=session_id,
            trace_id=trace_id,
            original_record_count=len(records),
            preserved_summaries=len(previous_summaries),
            merged_summaries=len(current_summaries),
            compaction_pass=compaction_pass,
            backoff_cleared=backoff_cleared,
        )
        return True
