"""
Component ID: CMP_PROVIDER_PYDANTIC_AI_AGENT

System prompt composition for the pydantic_ai agent.

The static system prompt (base memory agent prompt + active capability prompts) is built
from one capability snapshot and cached with the adapter; it must stay byte-stable so the
Anthropic instruction cache keeps hitting. The current date and timezone are delivered
separately as a dynamic instruction (:func:`current_date_instruction`, changes at most once a
day). The current time changes every minute, so it is not sent in ``system`` (that would
invalidate the cached history behind it) but with the turn's user prompt
(:func:`current_time_note`).
"""

from datetime import UTC, datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import structlog

from assistant.agent.constants import MEMORY_AGENT_PROMPT_NAME
from assistant.agent.tools.registry import ActiveCapabilities
from assistant.core.prompts import load_prompt

logger = structlog.get_logger(__name__)


def _compose_system_prompt(active: ActiveCapabilities) -> str:
    """Compose the static system prompt from base + active capability prompts."""
    definitions, enabled = active
    parts = [load_prompt(MEMORY_AGENT_PROMPT_NAME)]
    for cap_id in sorted(enabled):
        definition = definitions.get(cap_id)
        if definition and definition.prompt.strip():
            parts.append(definition.prompt.strip())
    return "\n\n".join(parts)


def resolve_timezone(name: str) -> tuple[tzinfo, str]:
    """Resolve the configured IANA timezone name to (zone, name); invalid names fall back to UTC."""
    try:
        return ZoneInfo(name), name
    except (ZoneInfoNotFoundError, ValueError, OSError):
        logger.warning("agent.timezone_invalid", timezone=name, fallback="UTC")
        return UTC, "UTC"


def _local_time(now: datetime, zone: tzinfo) -> tuple[datetime, str]:
    local = now.astimezone(zone)
    offset = local.strftime("%z")
    return local, f"UTC{offset[:3]}:{offset[3:]}"


def current_date_instruction(now: datetime, zone: tzinfo, zone_name: str) -> str:
    """Per-turn instruction with the current date and timezone (kept out of the cached prompt)."""
    local, utc_offset = _local_time(now, zone)
    return (
        f"Current date: {local:%Y-%m-%d} ({local:%A}), timezone {zone_name} ({utc_offset}). "
        "The current local time is given with the user's latest message."
    )


def current_time_note(now: datetime, zone: tzinfo, zone_name: str) -> str:
    """Current local time as a system-reminder block for the turn's user prompt; never persisted."""
    local, utc_offset = _local_time(now, zone)
    return (
        "<system-reminder>\n"
        f"Current local time: {local:%Y-%m-%d %H:%M} {zone_name} ({utc_offset}).\n"
        "</system-reminder>"
    )
