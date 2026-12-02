"""
Component ID: CMP_CHANNEL_TELEGRAM_ADAPTER

Factory for the MTProto voice relay from TelegramChannelConfig.
Wires MTProto credentials, the user session and the timeout at startup.
"""

from typing import Any

import structlog

from assistant.channels.telegram.ingestion.voice_relay import MtprotoVoiceRelay
from assistant.core.config.schemas import TelegramChannelConfig

logger = structlog.get_logger(__name__)


def bot_user_id_from_token(bot_token: str) -> int | None:
    """The bot's user id: the numeric prefix of a ``<id>:<secret>`` Bot API token."""
    prefix = bot_token.strip().split(":", 1)[0]
    return int(prefix) if prefix.isdigit() else None


def build_voice_relay(config: TelegramChannelConfig) -> MtprotoVoiceRelay | None:
    """
    Build the MTProto voice relay when api_id, api_hash and the user session are set.

    Returns None otherwise (feature disabled: voice messages keep the old path).
    The Telethon client is created by the relay's background connect task, so
    nothing here touches the network.
    """
    if not config.voice_transcription_enabled:
        if config.mtproto_api_id is not None and not config.mtproto_session_string:
            logger.info(
                "telegram.voice_relay.disabled",
                reason="missing_session_string",
                hint="run make telegram-login and set "
                "ASSISTANT_CHANNEL_TELEGRAM_MTPROTO_SESSION_STRING",
            )
        return None

    bot_user_id = bot_user_id_from_token(config.bot_token)
    if bot_user_id is None:
        logger.error("telegram.voice_relay.disabled", reason="bot_token_without_bot_id")
        return None

    api_id = config.mtproto_api_id
    api_hash = config.mtproto_api_hash or ""
    session_string = config.mtproto_session_string or ""

    def _client_factory() -> Any:
        from telethon import TelegramClient
        from telethon.sessions import StringSession

        return TelegramClient(
            StringSession(session_string),
            api_id,
            api_hash,
            connection_retries=None,  # reconnect without limit after a drop
            auto_reconnect=True,
            # Never sleep inside a request on FLOOD_WAIT: it surfaces as QUOTA_EXCEEDED.
            flood_sleep_threshold=0,
        )

    return MtprotoVoiceRelay(
        _client_factory,
        bot_user_id=bot_user_id,
        allowed_user_ids=config.allowlist,
        timeout_seconds=config.transcription_timeout_seconds,
    )
