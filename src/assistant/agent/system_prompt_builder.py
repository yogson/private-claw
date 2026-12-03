"""
Component ID: CMP_PROVIDER_PYDANTIC_AI_AGENT

System prompt composition for the pydantic_ai agent.

The static system prompt (base memory agent prompt + active capability prompts) is built
from one capability snapshot and cached with the adapter; it must stay byte-stable so the
Anthropic instruction cache keeps hitting. Per-turn facts such as the current date and
time are delivered separately as a dynamic instruction (see :func:`current_datetime_instruction`).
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


def current_datetime_instruction(now: datetime, zone: tzinfo, zone_name: str) -> str:
    """Per-turn instruction with the current date and time (kept out of the cached prompt)."""
    local = now.astimezone(zone)
    offset = local.strftime("%z")
    utc_offset = f"UTC{offset[:3]}:{offset[3:]}"
    return (
        f"Current date and time: {local.strftime('%Y-%m-%d %H:%M')} ({local.strftime('%A')}), "
        f"timezone {zone_name} ({utc_offset})"
    )
