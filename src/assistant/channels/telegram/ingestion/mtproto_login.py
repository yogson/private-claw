"""
Component ID: CMP_CHANNEL_TELEGRAM_ADAPTER

One-off interactive login for the MTProto user client used by voice
transcription (``make telegram-login``).

Asks for the phone number, the login code and the 2FA password (if any), and
prints the Telethon StringSession for
``ASSISTANT_CHANNEL_TELEGRAM_MTPROTO_SESSION_STRING``. api_id and api_hash come
from the Telegram config (YAML or ``ASSISTANT_CHANNEL_TELEGRAM_MTPROTO_API_*``
env, ``.env`` included) or are asked for. The session string gives full access
to the account: keep it in ``.env``, never in a committed file.
"""

import asyncio
import getpass
import sys

from dotenv import load_dotenv

from assistant.core.config.loader import ConfigLoader
from assistant.core.config.schemas import TelegramChannelConfig

_SESSION_ENV_VAR = "ASSISTANT_CHANNEL_TELEGRAM_MTPROTO_SESSION_STRING"


def _load_telegram_config() -> TelegramChannelConfig | None:
    loaded = ConfigLoader().reload_domain("telegram")
    return loaded if isinstance(loaded, TelegramChannelConfig) else None


def _ask(prompt: str) -> str:
    value = ""
    while not value:
        value = input(prompt).strip()
    return value


async def _login(api_id: int, api_hash: str) -> tuple[str, int, bool | None]:
    from telethon import TelegramClient
    from telethon.sessions import StringSession

    client = TelegramClient(StringSession(), api_id, api_hash)
    try:
        await client.start(
            phone=lambda: _ask("Phone number (international format, e.g. +15551234567): "),
            code_callback=lambda: _ask("Login code from Telegram: "),
            password=lambda: getpass.getpass("2FA password (hidden): "),
        )
        me = await client.get_me()
        session_string: str = client.session.save()
        return session_string, int(me.id), getattr(me, "premium", None)
    finally:
        await client.disconnect()


def main() -> int:
    load_dotenv()
    config = _load_telegram_config()
    api_id = config.mtproto_api_id if config is not None else None
    api_hash = config.mtproto_api_hash if config is not None else None
    if api_id is None:
        api_id = int(_ask("mtproto_api_id (from https://my.telegram.org): "))
    if not api_hash:
        api_hash = _ask("mtproto_api_hash: ")

    session_string, account_id, premium = asyncio.run(_login(api_id, api_hash))

    print()
    print(f"Logged in as user id {account_id}.")
    if config is not None and config.allowlist and account_id not in config.allowlist:
        print(f"WARNING: user id {account_id} is not in the Telegram allowlist.")
    if premium is False:
        print("WARNING: this account has no Telegram Premium; transcription may be refused.")
    print("Add this line to .env (keep it secret, never commit it):")
    print()
    print(f"{_SESSION_ENV_VAR}={session_string}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
