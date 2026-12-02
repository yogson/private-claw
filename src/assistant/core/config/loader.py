"""
Component ID: CMP_CORE_CONFIG_LOADER

Config domain loader: reads YAML files, applies env overrides with provenance
tracking, validates all domains, and returns RuntimeConfig.
"""

import copy
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from assistant.core.config.env_utils import apply_env_overrides
from assistant.core.config.schemas import (
    AgentNodeConfig,
    AppConfig,
    CapabilitiesPolicyConfig,
    CompactionConfig,
    McpServersConfig,
    MemoryConfig,
    ModelConfig,
    RecapConfig,
    RuntimeConfig,
    SchedulerConfig,
    StoreConfig,
    TelegramChannelConfig,
    ToolsConfig,
)

_REDACTED = "***REDACTED***"
_SENSITIVE_KEYS = {"bot_token", "api_key", "secret", "token", "password", "headers", "env"}
_SENSITIVE_KEY_MARKERS = (
    "secret",
    "token",
    "password",
    "api_key",
    "api_hash",
    "authorization",
    "session_string",
)
_DEFAULT_CONFIG_DIR = "config"
_CONFIG_DIR_ENV_VAR = "ASSISTANT_CONFIG_DIR"
_APP_LOGFIRE_TOKEN_ENV_VAR = "ASSISTANT_LOGFIRE_TOKEN"

# Maps domain name → (yaml filename, Pydantic schema class, env prefix)
_DOMAIN_MAP: dict[str, tuple[str, type[BaseModel], str]] = {
    "app": ("app.yaml", AppConfig, "ASSISTANT_APP"),
    "telegram": ("channel.telegram.yaml", TelegramChannelConfig, "ASSISTANT_CHANNEL_TELEGRAM"),
    "model": ("model.yaml", ModelConfig, "ASSISTANT_MODEL"),
    "capabilities": ("capabilities.yaml", CapabilitiesPolicyConfig, "ASSISTANT_CAPABILITIES"),
    "tools": ("tools.yaml", ToolsConfig, "ASSISTANT_TOOLS"),
    "mcp_servers": ("mcp_servers.yaml", McpServersConfig, "ASSISTANT_MCP"),
    "scheduler": ("scheduler.yaml", SchedulerConfig, "ASSISTANT_SCHEDULER"),
    "store": ("store.yaml", StoreConfig, "ASSISTANT_STORE"),
    "memory": ("memory.yaml", MemoryConfig, "ASSISTANT_MEMORY"),
    "compaction": ("compaction.yaml", CompactionConfig, "ASSISTANT_COMPACTION"),
    "recap": ("recap.yaml", RecapConfig, "ASSISTANT_RECAP"),
    "agent_node": ("agent_node.yaml", AgentNodeConfig, "ASSISTANT_AGENT_NODE"),
}

# Domains that default silently when config file is absent.
_OPTIONAL_DOMAINS: set[str] = {"compaction", "recap"}

# Domains whose absence is meaningful: a missing file loads as None (feature disabled).
_ABSENT_IS_NONE_DOMAINS: set[str] = {"agent_node"}


class ConfigLoadError(Exception):
    """Raised when config loading or validation fails at startup."""


def resolve_config_dir(config_dir: str | Path | None = None) -> Path:
    """Resolve the active config directory from argument/env/default.

    Priority:
    1) explicit function argument
    2) ASSISTANT_CONFIG_DIR env var
    3) repository default `config`
    """
    if config_dir is not None:
        return Path(config_dir)
    env_config_dir = os.environ.get(_CONFIG_DIR_ENV_VAR, "").strip()
    if env_config_dir:
        return Path(env_config_dir)
    return Path(_DEFAULT_CONFIG_DIR)


class ConfigLoader:
    """Loads and validates all configuration domains from YAML files and env overrides."""

    def __init__(self, config_dir: str | Path | None = None) -> None:
        self._config_dir = resolve_config_dir(config_dir)

    def load(self) -> RuntimeConfig:
        """Load all config domains and return aggregated RuntimeConfig.

        Raises ConfigLoadError with an actionable report on any validation failure.
        Optional domains (e.g. compaction) silently default when config file is absent.
        """
        errors: list[str] = []
        domains: dict[str, Any] = {}
        for domain_name, (filename, schema_cls, env_prefix) in _DOMAIN_MAP.items():
            if domain_name in _ABSENT_IS_NONE_DOMAINS:
                absent_errors: list[str] = []
                obj, _ = self._load_domain(filename, schema_cls, env_prefix, absent_errors)
                if obj is None and all("not found" in e for e in absent_errors):
                    absent_errors = []
                errors.extend(absent_errors)
                domains[domain_name] = obj
            elif domain_name in _OPTIONAL_DOMAINS:
                optional_errors: list[str] = []
                obj, _ = self._load_domain(filename, schema_cls, env_prefix, optional_errors)
                # If the only error is a missing file, use defaults silently.
                if obj is None and all("not found" in e for e in optional_errors):
                    obj = schema_cls()
                elif optional_errors:
                    errors.extend(optional_errors)
                domains[domain_name] = obj
            else:
                obj, _ = self._load_domain(filename, schema_cls, env_prefix, errors)
                domains[domain_name] = obj

        if errors:
            raise ConfigLoadError(
                "Startup failed: configuration validation errors:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )
        return RuntimeConfig(**domains, config_dir=self._config_dir)

    def reload_domain(self, domain_name: str) -> Any | None:
        """Reload a single domain from disk and current env overrides.

        Used to update live runtime state after a config apply.
        Returns None if the domain name is unknown or reload fails.
        """
        spec = _DOMAIN_MAP.get(domain_name)
        if spec is None:
            return None
        filename, schema_cls, env_prefix = spec
        errors: list[str] = []
        obj, _ = self._load_domain(filename, schema_cls, env_prefix, errors)
        return obj

    def read_domain_file(self, domain_name: str) -> dict[str, Any] | None:
        """Return the raw YAML mapping of a domain file, without env overrides.

        Returns None if the domain is unknown, the file is missing, or it does not parse.
        """
        spec = _DOMAIN_MAP.get(domain_name)
        if spec is None:
            return None
        errors: list[str] = []
        return self._read_yaml(spec[0], errors)

    def apply_domain_env_overrides(self, domain_name: str, data: dict[str, Any]) -> dict[str, Any]:
        """Return ``data`` merged with the current env overrides for ``domain_name``.

        Applies the same overrides as loading (``ASSISTANT_<DOMAIN>_*`` and, for app,
        ``ASSISTANT_LOGFIRE_TOKEN``). ``data`` is not modified.
        """
        spec = _DOMAIN_MAP.get(domain_name)
        if spec is None:
            return dict(data)
        _, schema_cls, env_prefix = spec
        # Deep copy: nested overrides (``__``) are set in place on nested dicts.
        merged, _ = apply_env_overrides(copy.deepcopy(data), env_prefix)
        if schema_cls is AppConfig and _APP_LOGFIRE_TOKEN_ENV_VAR in os.environ:
            merged["logfire_token"] = os.environ[_APP_LOGFIRE_TOKEN_ENV_VAR]
        return merged

    def effective_config(self) -> dict[str, Any]:
        """Return effective config with secret redaction and per-field provenance.

        Performs a fresh read from disk and current env on every call.
        The provenance map is keyed as "<domain>.<field>" with values
        "file", "env_override", or "default".
        """
        config: dict[str, Any] = {}
        provenance: dict[str, str] = {}
        for domain_name, (filename, schema_cls, env_prefix) in _DOMAIN_MAP.items():
            errors: list[str] = []
            obj, domain_provenance = self._load_domain(filename, schema_cls, env_prefix, errors)
            if obj is not None:
                raw: dict[str, Any] = obj.model_dump()
                config[domain_name] = self._redact_dict(raw)
            else:
                config[domain_name] = None
            for field, source in domain_provenance.items():
                provenance[f"{domain_name}.{field}"] = source
        return {"config": config, "provenance": provenance}

    def _load_domain(
        self,
        filename: str,
        schema_cls: type[BaseModel],
        env_prefix: str,
        errors: list[str],
    ) -> tuple[Any, dict[str, str]]:
        yaml_data = self._read_yaml(filename, errors)
        if yaml_data is None:
            return None, {}
        merged, env_overridden = apply_env_overrides(yaml_data, env_prefix)
        # Canonical env var for app.logfire_token is global (ASSISTANT_LOGFIRE_TOKEN),
        # not domain-prefixed, so apply it explicitly here.
        if schema_cls is AppConfig and _APP_LOGFIRE_TOKEN_ENV_VAR in os.environ:
            merged["logfire_token"] = os.environ[_APP_LOGFIRE_TOKEN_ENV_VAR]
            env_overridden.add("logfire_token")
        try:
            obj = schema_cls(**merged)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(x) for x in err["loc"])
                errors.append(f"[{filename}] {loc}: {err['msg']}")
            return None, {}
        domain_provenance = self._build_provenance(yaml_data, env_overridden, schema_cls)
        return obj, domain_provenance

    def _read_yaml(self, filename: str, errors: list[str]) -> dict[str, Any] | None:
        path = self._config_dir / filename
        if not path.exists():
            errors.append(f"Config file not found: {path}")
            return None
        try:
            with open(path) as f:
                data = yaml.safe_load(f)
            return data if isinstance(data, dict) else {}
        except yaml.YAMLError as exc:
            errors.append(f"YAML parse error in {path}: {exc}")
            return None

    def _build_provenance(
        self,
        yaml_data: dict[str, Any],
        env_overridden: set[str],
        schema_cls: type[BaseModel],
    ) -> dict[str, str]:
        provenance: dict[str, str] = {}
        for field_name in schema_cls.model_fields:
            if field_name in env_overridden:
                provenance[field_name] = "env_override"
            elif field_name in yaml_data:
                provenance[field_name] = "file"
            else:
                provenance[field_name] = "default"
        return provenance

    def _redact_dict(self, data: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for k, v in data.items():
            if self._is_sensitive_key(k):
                result[k] = _REDACTED
            elif isinstance(v, dict):
                result[k] = self._redact_dict(v)
            elif isinstance(v, list):
                result[k] = [
                    self._redact_dict(item) if isinstance(item, dict) else item for item in v
                ]
            else:
                result[k] = v
        return result

    @staticmethod
    def _is_sensitive_key(key: str) -> bool:
        lowered = key.lower()
        return lowered in _SENSITIVE_KEYS or any(
            marker in lowered for marker in _SENSITIVE_KEY_MARKERS
        )
