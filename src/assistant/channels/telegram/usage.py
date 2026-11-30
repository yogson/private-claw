"""
Component ID: CMP_CHANNEL_TELEGRAM_ADAPTER

Telegram usage statistics aggregation and cost calculation.
"""

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import structlog
from genai_prices import Usage, calc_price

from assistant.channels.telegram.models import ChannelResponse, MessageType, NormalizedEvent
from assistant.core.orchestrator.token_usage import latest_usage_record
from assistant.store.filesystem.atomic import ensure_directory, file_append_lines
from assistant.store.interfaces import SessionStoreInterface
from assistant.store.models import SessionRecord, SessionRecordType

logger = structlog.get_logger(__name__)

_DEFAULT_PROVIDER = "anthropic"
_DEFAULT_MODEL_REF = "claude-sonnet-4-5"


@dataclass
class _UsageBucket:
    """Running totals for one /usage block.

    ``input_tokens`` is the total input and includes the cache tokens, so
    ``input_tokens == new + cache_read + cache_write`` for consistent records.
    ``cache_write_1h`` is the part of ``cache_write`` with a one-hour TTL.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cache_read: int = 0
    cache_write: int = 0
    cache_write_1h: int = 0

    def add(
        self,
        in_tok: int,
        out_tok: int,
        cost: float,
        cache_read: int = 0,
        cache_write: int = 0,
        cache_write_1h: int = 0,
    ) -> None:
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.cost_usd += cost
        self.cache_read += cache_read
        self.cache_write += cache_write
        self.cache_write_1h += cache_write_1h

    def merge(self, other: "_UsageBucket") -> None:
        self.add(
            other.input_tokens,
            other.output_tokens,
            other.cost_usd,
            other.cache_read,
            other.cache_write,
            other.cache_write_1h,
        )

    @property
    def new_input(self) -> int:
        """Uncached input: total input minus cache reads and writes."""
        return max(0, self.input_tokens - self.cache_read - self.cache_write)


def _input_line(bucket: _UsageBucket) -> str:
    """``Input`` line: uncached / cache read / cache write split of the input tokens."""
    write = f"{bucket.cache_write:,} cache write"
    if bucket.cache_write_1h:
        write += f" ({bucket.cache_write_1h:,} 1h)"
    line = f"  Input: {bucket.new_input:,} new · {bucket.cache_read:,} cache read · {write}"
    if bucket.input_tokens > 0:
        line += f" ({bucket.cache_read / bucket.input_tokens:.0%} from cache)"
    return line


def _parse_session_chat_id(session_id: str) -> int | None:
    """Extract chat_id from tg:{chat_id} or tg:{chat_id}:* session_id."""
    if not session_id.startswith("tg:"):
        return None
    rest = session_id[3:]
    if ":" in rest:
        rest = rest.split(":")[0]
    try:
        return int(rest)
    except ValueError:
        return None


def _session_belongs_to_user(session_id: str, user_id: str, records: list[SessionRecord]) -> bool:
    """Return True if session belongs to the user (user-scoped or chat-derived)."""
    chat_id = _parse_session_chat_id(session_id)
    if chat_id is not None and str(chat_id) == str(user_id):
        return True
    for r in records:
        if r.record_type == SessionRecordType.USER_MESSAGE:
            payload = r.payload or {}
            if payload.get("user_id") == user_id:
                return True
    return False


def _turn_user_id_map(records: list[SessionRecord]) -> dict[str, str]:
    """Build turn_id -> user_id from user_message records for turn-level attribution."""
    mapping: dict[str, str] = {}
    for r in records:
        if r.record_type == SessionRecordType.USER_MESSAGE:
            uid = (r.payload or {}).get("user_id")
            if isinstance(uid, str) and uid:
                mapping[r.turn_id] = uid
    return mapping


def _record_date(record: SessionRecord) -> date | None:
    """Extract date from record timestamp in UTC."""
    ts = record.timestamp
    if ts is None:
        return None
    if hasattr(ts, "date"):
        return ts.date()
    return date(ts.year, ts.month, ts.day)


def _calc_cost(
    in_tok: int,
    out_tok: int,
    model_ref: str,
    cache_read_tok: int = 0,
    cache_write_tok: int = 0,
    cache_write_1h_tok: int = 0,
) -> float:
    """Compute cost in USD for given token counts and model.

    ``in_tok`` is the total input and includes the cache read/write tokens (the
    pydantic-ai and genai-prices convention); genai-prices prices the cached part
    at the model's cache rates and the rest at the base input rate.

    Raises when genai-prices cannot price the usage: ``LookupError`` for an
    unknown model, ``ValueError`` for inconsistent cache data.
    """
    ref = (model_ref or _DEFAULT_MODEL_REF).removeprefix("anthropic:")
    if not ref:
        ref = _DEFAULT_MODEL_REF
    price = calc_price(
        Usage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cache_read_tok,
            cache_write_tokens=cache_write_tok,
            cache_write_1h_tokens=cache_write_1h_tok,
        ),
        ref,
        provider_id=_DEFAULT_PROVIDER,
    )
    return float(price.total_price)


def _usage_cost(usage: dict[str, Any], model_ref: str, unpriced: dict[str, str]) -> float | None:
    """Cost of one stored ``usage`` payload, or None when it cannot be priced.

    Records written before the cache split carry no cache fields: they are priced
    as uncached input, as before. On a pricing failure the model id and the reason
    are recorded in ``unpriced`` (first reason per model) for ``_log_unpriced``.
    """
    try:
        return _calc_cost(
            int(usage.get("input_tokens") or 0),
            int(usage.get("output_tokens") or 0),
            model_ref,
            cache_read_tok=int(usage.get("cache_read_tokens") or 0),
            cache_write_tok=int(usage.get("cache_write_tokens") or 0),
            cache_write_1h_tok=int(usage.get("cache_write_1h_tokens") or 0),
        )
    except Exception as exc:
        unpriced.setdefault(model_ref, f"{type(exc).__name__}: {exc}")
        return None


def _log_unpriced(unpriced: dict[str, str], path: str) -> None:
    """One warning per model that could not be priced during one ``path`` pass."""
    for model_id, reason in unpriced.items():
        logger.warning("usage.cost_unknown", model_id=model_id, reason=reason, path=path)


def _context_tokens(records: list[SessionRecord]) -> int | None:
    """Input size of the main agent's last model request in the session, if known.

    ``None`` when the latest turn carries no ``last_request_input_tokens`` (records
    written before it existed) or when a compaction replaced the history after that
    turn: the stored size then describes the pre-compaction context, so it is
    reported as unknown until the next turn persists a fresh value.
    """
    latest = latest_usage_record(records)
    if latest is None:
        return None
    tokens = (latest.payload.get("usage") or {}).get("last_request_input_tokens")
    if not isinstance(tokens, int) or isinstance(tokens, bool):
        return None
    if any(
        r.record_type == SessionRecordType.COMPACTION_SUMMARY and r.timestamp > latest.timestamp
        for r in records
    ):
        return None
    return tokens


def _context_lines(
    records: list[SessionRecord], token_threshold: int | None, max_compactions: int | None
) -> list[str]:
    """``Context`` and ``Compactions`` lines for the "Current session" block."""
    tokens = _context_tokens(records)
    if tokens is None:
        context = "unknown"
    elif token_threshold:
        context = f"{tokens:,} / {token_threshold:,} ({tokens / token_threshold:.0%})"
    else:
        context = f"{tokens:,}"
    lines = [f"  Context: {context}"]
    if max_compactions is not None:
        used = sum(1 for r in records if r.record_type == SessionRecordType.COMPACTION_SUMMARY)
        lines.append(f"  Compactions: {used}/{max_compactions}")
    return lines


def _archive_path(archive_dir: Path, user_id: str) -> Path:
    """Path to user's usage archive file (JSONL)."""
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in user_id)
    return archive_dir / f"{safe_id}.jsonl"


class UsageStatsService:
    """
    Aggregates token usage and cost for Telegram users across session/day/month.

    Uses persisted assistant_message records with usage payloads and genai-prices
    for cost calculation. User-scoped rollups use user_id from user_message
    payloads with fallback to chat-derived session matching.

    When a session is cleared via /reset, usage is archived before deletion so
    Today and This month stats persist. Compaction archives the usage of the
    turns it summarizes away (``archive_compacted_usage``).

    Stored ``input_tokens`` is the run total and includes cache reads/writes;
    ``cache_read_tokens`` / ``cache_write_tokens`` (absent on older records, read
    as 0) let the cost use the model's cache rates.
    """

    def __init__(
        self,
        session_store: SessionStoreInterface,
        archive_dir: Path | None = None,
        default_model_id: str = "claude-sonnet-4-5",
        compaction_token_threshold: int | None = None,
        max_compactions: int | None = None,
    ) -> None:
        self._store = session_store
        self._compaction_token_threshold = compaction_token_threshold
        self._max_compactions = max_compactions
        self._archive_dir = archive_dir
        self._default_model_id = default_model_id

    async def archive_session_usage(self, session_id: str, user_id: str) -> None:
        """
        Extract usage from session records and append to user's archive.
        Call before clear_session so Today/Month stats persist after /reset.
        """
        if self._archive_dir is None:
            return
        records = await self._store.read_session(session_id)
        if not records:
            return
        if not _session_belongs_to_user(session_id, user_id, records):
            return
        await self._append_archive(user_id, self._archive_lines(records, user_id))

    async def archive_compacted_usage(
        self,
        session_id: str,
        records: list[SessionRecord],
        removed_turn_ids: set[str],
    ) -> None:
        """
        Archive the usage of the turns compaction removed from the session.

        ``records`` is the session snapshot compaction worked on. Only turns in
        ``removed_turn_ids`` are archived: the turns compaction keeps verbatim stay
        in the live session and are counted from there, so nothing is counted twice.
        Usage is archived for every user who owns a removed turn, not only the user
        whose turn triggered the compaction.
        """
        if self._archive_dir is None:
            return
        turn_to_user = _turn_user_id_map(records)
        removed = [r for r in records if r.turn_id in removed_turn_ids]
        user_ids = {
            (r.payload or {}).get("user_id") or turn_to_user.get(r.turn_id)
            for r in removed
            if r.record_type == SessionRecordType.ASSISTANT_MESSAGE
        }
        for user_id in sorted(u for u in user_ids if isinstance(u, str) and u):
            if not _session_belongs_to_user(session_id, user_id, records):
                continue
            await self._append_archive(user_id, self._archive_lines(removed, user_id, turn_to_user))

    def _archive_lines(
        self,
        records: list[SessionRecord],
        user_id: str,
        turn_to_user: dict[str, str] | None = None,
    ) -> list[str]:
        """Archive rows (JSON lines) for the user's assistant records with usage."""
        if turn_to_user is None:
            turn_to_user = _turn_user_id_map(records)
        lines: list[str] = []
        unpriced: dict[str, str] = {}
        for r in records:
            if r.record_type != SessionRecordType.ASSISTANT_MESSAGE:
                continue
            payload = r.payload or {}
            record_user_id = payload.get("user_id") or turn_to_user.get(r.turn_id)
            if record_user_id != user_id:
                continue
            usage = payload.get("usage")
            if not isinstance(usage, dict):
                continue
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            if in_tok == 0 and out_tok == 0:
                continue
            model_ref = str(payload.get("model_id") or self._default_model_id)
            # None (JSON null) marks a turn that could not be priced.
            cost = _usage_cost(usage, model_ref, unpriced)
            rec_date = _record_date(r)
            if rec_date is None:
                continue
            lines.append(
                json.dumps(
                    {
                        "date": rec_date.isoformat(),
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "cache_read_tokens": int(usage.get("cache_read_tokens") or 0),
                        "cache_write_tokens": int(usage.get("cache_write_tokens") or 0),
                        "cache_write_1h_tokens": int(usage.get("cache_write_1h_tokens") or 0),
                        "cost_usd": cost,
                        "model_id": model_ref,
                    },
                    separators=(",", ":"),
                )
            )
        _log_unpriced(unpriced, "archive")
        return lines

    async def _append_archive(self, user_id: str, lines: list[str]) -> None:
        if not lines or self._archive_dir is None:
            return
        ensure_directory(self._archive_dir)
        path = _archive_path(self._archive_dir, user_id)
        await file_append_lines(path, lines)

    def _read_archive(self, user_id: str) -> list[tuple[date, _UsageBucket, bool]]:
        """Read archived usage for user.

        Returns list of (date, usage, unpriced), one single-row bucket each;
        ``unpriced`` marks rows archived with a null cost (the turn could not be
        priced). Rows archived before the cache split carry no cache fields (read as 0).
        """
        if self._archive_dir is None:
            return []
        path = _archive_path(self._archive_dir, user_id)
        if not path.exists():
            return []
        result: list[tuple[date, _UsageBucket, bool]] = []
        for line in path.read_text().strip().split("\n"):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                d = data.get("date")
                if not d:
                    continue
                rec_date = date.fromisoformat(d) if isinstance(d, str) else None
                if rec_date is None:
                    continue
                in_tok = int(data.get("input_tokens") or 0)
                out_tok = int(data.get("output_tokens") or 0)
                raw_cost = data.get("cost_usd")
                cost = float(raw_cost or 0)
                row = _UsageBucket()
                row.add(
                    in_tok,
                    out_tok,
                    cost,
                    int(data.get("cache_read_tokens") or 0),
                    int(data.get("cache_write_tokens") or 0),
                    int(data.get("cache_write_1h_tokens") or 0),
                )
                result.append((rec_date, row, raw_cost is None))
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
        return result

    async def build_usage_response(self, event: NormalizedEvent) -> ChannelResponse:
        """Build a ChannelResponse with usage stats for current session, today, and month."""
        user_id = event.user_id
        session_id = event.session_id
        now = datetime.now(UTC)
        today = now.date()
        month_start = date(today.year, today.month, 1)

        session_bucket = _UsageBucket()
        day_bucket = _UsageBucket()
        month_bucket = _UsageBucket()
        # Turns counted in a bucket below whose cost is unknown (counted as $0).
        unpriced_turns = 0
        unpriced: dict[str, str] = {}
        session_records: list[SessionRecord] = []

        all_sessions = await self._store.list_sessions()
        for sid in all_sessions:
            records = await self._store.read_session(sid)
            if not records:
                continue
            if not _session_belongs_to_user(sid, user_id, records):
                continue
            if sid == session_id:
                session_records = records
            turn_to_user = _turn_user_id_map(records)
            for r in records:
                if r.record_type != SessionRecordType.ASSISTANT_MESSAGE:
                    continue
                payload = r.payload or {}
                record_user_id = payload.get("user_id")
                if record_user_id is None:
                    record_user_id = turn_to_user.get(r.turn_id)
                if record_user_id != user_id:
                    continue
                usage = payload.get("usage")
                if not isinstance(usage, dict):
                    continue
                in_tok = int(usage.get("input_tokens") or 0)
                out_tok = int(usage.get("output_tokens") or 0)
                if in_tok == 0 and out_tok == 0:
                    continue
                model_ref = payload.get("model_id") or self._default_model_id
                priced = _usage_cost(usage, str(model_ref), unpriced)
                cost = priced if priced is not None else 0.0
                rec_date = _record_date(r)
                if priced is None and (
                    sid == session_id or (rec_date is not None and rec_date >= month_start)
                ):
                    unpriced_turns += 1
                cache = (
                    int(usage.get("cache_read_tokens") or 0),
                    int(usage.get("cache_write_tokens") or 0),
                    int(usage.get("cache_write_1h_tokens") or 0),
                )
                if sid == session_id:
                    session_bucket.add(in_tok, out_tok, cost, *cache)
                if rec_date is not None:
                    if rec_date == today:
                        day_bucket.add(in_tok, out_tok, cost, *cache)
                    if rec_date >= month_start:
                        month_bucket.add(in_tok, out_tok, cost, *cache)

        _log_unpriced(unpriced, "usage")

        for rec_date, row, row_unpriced in self._read_archive(user_id):
            if row_unpriced and rec_date >= month_start:
                unpriced_turns += 1
            if rec_date == today:
                day_bucket.merge(row)
            if rec_date >= month_start:
                month_bucket.merge(row)

        lines = [
            "*Usage statistics*",
            "",
            "*Current session*",
            f"  Tokens: {session_bucket.input_tokens} in / {session_bucket.output_tokens} out",
            _input_line(session_bucket),
            f"  Cost: ${session_bucket.cost_usd:.4f}",
            *_context_lines(
                session_records, self._compaction_token_threshold, self._max_compactions
            ),
            "",
            "*Today (UTC)*",
            f"  Tokens: {day_bucket.input_tokens} in / {day_bucket.output_tokens} out",
            _input_line(day_bucket),
            f"  Cost: ${day_bucket.cost_usd:.4f}",
            "",
            "*This month (UTC)*",
            f"  Tokens: {month_bucket.input_tokens} in / {month_bucket.output_tokens} out",
            _input_line(month_bucket),
            f"  Cost: ${month_bucket.cost_usd:.4f}",
        ]
        if unpriced_turns:
            lines += [
                "",
                f"_Cost is incomplete: {unpriced_turns} turn(s) could not be priced "
                "(unknown model or inconsistent cache data) and count as $0._",
            ]
        text = "\n".join(lines)
        if (
            session_bucket.input_tokens == 0
            and session_bucket.output_tokens == 0
            and day_bucket.input_tokens == 0
            and day_bucket.output_tokens == 0
            and month_bucket.input_tokens == 0
            and month_bucket.output_tokens == 0
        ):
            text = "No usage recorded yet. Send a message to start tracking."

        return ChannelResponse(
            response_id=str(uuid.uuid4()),
            channel="telegram",
            session_id=session_id,
            trace_id=event.trace_id,
            message_type=MessageType.TEXT,
            text=text,
            parse_mode="Markdown",
        )
