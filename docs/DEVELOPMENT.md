# Development Guide


## 🚀 Quick Reference - Incremental Development Commands

**Most frequently used commands for smooth development:**

```bash
# Start development
make start                  # Start API service (single process, no instances.yaml)
make up / status / down     # Instances from instances.yaml (see "Parallel instances")

# Incremental quality checks (run these often!)
make format                 # Auto-format code (instant)
make lint                   # Linting and type checking

# One-off setup
make telegram-login         # Session string for voice transcription (see below)
```

**💡 Pro tip**: Run `make format lint` after editing a few files to catch issues early!


## Parallel instances (equal instances)

Run several assistant instances side by side, for example one per workstream. All of
them run the same code from the same checkout and `.venv` and share one config dir (the
active `ASSISTANT_CONFIG_DIR`, e.g. `config.local/`). This is not strict isolation; see
"What is shared" below.

There are two modes, chosen by whether `<ASSISTANT_CONFIG_DIR>/instances.yaml` exists:

- **No `instances.yaml`: single process, as before.** `make start` runs one instance in
  the foreground (`0.0.0.0:8000`, data root from `ASSISTANT_APP_DATA_ROOT` or `data_root`
  in `app.yaml`, token in `ASSISTANT_CHANNEL_TELEGRAM_BOT_TOKEN`,
  channels from the shared config: `enabled` in `channel.telegram.yaml` and
  `agent_node.yaml`). `make stop` stops whatever listens on port 8000.
- **`instances.yaml` exists: the launcher manages every instance.** All instances are
  declared in that file and are equal: none is special, and any of them may use port
  8000 and `data_dir: data`. Use `make up` / `make down` / `make status`. `make start` and
  `make stop` refuse with a message (exit code 2), so there is exactly one way to start
  and stop instances. The file decides, even if it lists no instances; remove or rename
  it to go back to `make start`.

### Add an instance

1. For a Telegram instance, talk to [@BotFather](https://t.me/BotFather): `/newbot`, pick a
   name and a username, and copy the token. Use one bot per instance.
2. Put the token in `.env` (or your shell env) under a name that does **not** start with
   `ASSISTANT_`, e.g. `TG_BOT_TOKEN_RESEARCH=123456:ABC...`. `ASSISTANT_*` names are read by
   the app as config overrides (`ASSISTANT_CHANNEL_TELEGRAM_BOT_TOKEN_X` would be an unknown
   field and silently ignored), so the launcher rejects them.
3. Add the instance to `<ASSISTANT_CONFIG_DIR>/instances.yaml`. Copy
   `config/instances.example.yaml` there first. The file is gitignored.

```yaml
instances:
  main:
    port: 8000                          # unique, free; 8000 is an ordinary port
    token_env: TG_BOT_TOKEN_MAIN        # variable name, never the token itself
    data_dir: data                      # the classic ./data is allowed too
  research:
    port: 8001
    token_env: TG_BOT_TOKEN_RESEARCH
    # data_dir: data/instances/research # default: data/instances/<name>
    # instance_name: research           # label in logs / "System started (research)."
    # telegram: true                    # Telegram channel, on by default
    # agent_node: false                 # agent_node HTTP ingress, off by default
    # env:                              # optional extra non-secret overrides
    #   ASSISTANT_MEMORY_DEFAULT_USER_ID: research
```

The allowlist comes from the shared `channel.telegram.yaml`, so the same users can use
every bot. Launcher instances always bind `127.0.0.1`.

### Channels per instance: Telegram and HTTP ingress

Each instance switches its two inputs independently. The launcher always sets both, so
`enabled` in the shared `channel.telegram.yaml` and `agent_node.yaml` does not matter for
launcher instances (it still does for `make start`).

- `telegram` (default `true`): the instance polls its own bot. `token_env` is required.
  With `telegram: false` there is no bot: `token_env` is optional and ignored, and the
  token checks below are skipped.
- `agent_node` (default `false`): the agent-node HTTP ingress (`/jobs`) on the instance's
  own port, `http://127.0.0.1:<port>`. It uses the shared `agent_node.yaml` (`auth_token`,
  `repositories`, ...). The app's own checks still apply: if that file is missing the
  ingress stays off, and with an empty `auth_token` the app logs `agent_node.disabled` and
  serves no `/jobs`. For an ingress-only instance `make up` checks both (see below).

An instance with both off would serve nothing, so the launcher rejects `instances.yaml`.

Every instance gets its bot token only through the launcher's
`ASSISTANT_CHANNEL_TELEGRAM_BOT_TOKEN` override: the value of its `token_env`, or empty
with `telegram: false`. The override replaces a bare `ASSISTANT_CHANNEL_TELEGRAM_BOT_TOKEN`
from the shell env or `.env` and the `bot_token` in the shared `channel.telegram.yaml`, so
no instance inherits a token it was not given. If the bare variable is still set,
`make up` prints a note: move the token to a `token_env` variable and remove it.
(`load_dotenv` still loads the other `.env` variables, such as `TG_BOT_TOKEN_*`, into each
instance's process env.)

```yaml
instances:
  writing:                              # Telegram only (the defaults)
    port: 8002
    token_env: TG_BOT_TOKEN_WRITING
  jobs:                                 # HTTP ingress only: no bot, no token
    port: 8003
    telegram: false
    agent_node: true
  research:                             # both
    port: 8001
    token_env: TG_BOT_TOKEN_RESEARCH
    agent_node: true
```

### Commands

```bash
make up                  # start every instance (detached)
make up NAME=research    # start one
make status [NAME=...]   # name, port, running/stopped/stale, PID, /health/live, token var, paths
make down [NAME=...]     # stop all instances (or one)
```

`make up` first checks **all** instances and starts **none** if any check fails:
- the token variable is missing or empty, or its name starts with `ASSISTANT_`
  (instances with `telegram: true` only);
- two instances share a bot token (instances with `telegram: true` only);
- an ingress-only instance (`telegram: false`, `agent_node: true`) has no
  `agent_node.yaml` in the config dir, or no `auth_token` (neither in that file nor in
  `ASSISTANT_AGENT_NODE_AUTH_TOKEN`), so it would serve nothing;
- two instances share a port, or a port is already taken (for example by a process left
  over from `make start`);
- two instances share a data dir;
- the process env or `.env` has a case variant of a variable the launcher sets (see the
  table below), e.g. `assistant_app_data_root`: the app reads `ASSISTANT_*` names
  case-insensitively, so it would override the launcher's value.

Instances that are already running are skipped. Tokens are looked up in the process env
first, then in `.env`. `make status` prints token variable names, never token values.

Each instance runs `uvicorn assistant.api.main:app --host 127.0.0.1 --port <port>` with
the repo as working dir and these env overrides (the existing `ASSISTANT_<DOMAIN>_<FIELD>`
mechanism; they show up as `env_override` in `/admin/config/effective`):

| Variable | Value |
|---|---|
| `ASSISTANT_CONFIG_DIR` | the shared config dir |
| `ASSISTANT_CHANNEL_TELEGRAM_ENABLED` | `telegram` (`true` / `false`) |
| `ASSISTANT_CHANNEL_TELEGRAM_BOT_TOKEN` | the value of `token_env`; empty with `telegram: false` |
| `ASSISTANT_APP_DATA_ROOT` | the instance data dir |
| `ASSISTANT_APP_INSTANCE_NAME` | `instance_name` (default: the instance name) |
| `ASSISTANT_AGENT_NODE_ENABLED` | `agent_node` (`true` / `false`, default `false`) |
| `LOGFIRE_SERVICE_NAME` | `private-claw-<name>` |
| `env:` entries | as given (the `ASSISTANT_*` variables above are reserved: use the YAML keys) |

`make down` sends SIGTERM to the PID in the PID file, but only if `ps` still shows this
instance's uvicorn on its port, so a reused PID is never killed. It waits up to 30 s for
a graceful shutdown, then sends SIGKILL. It does not stop processes it did not start
(such as one from `make start`). There is no autostart and no restart-on-crash: run
`make status` after a reboot.

### Migrating from a "main" instance plus extra instances

Before this change the main instance ran outside the launcher (`make start`, port 8000,
its data root, `ASSISTANT_CHANNEL_TELEGRAM_BOT_TOKEN`). To bring it under the launcher
without losing its sessions or memory:

1. Stop the old main instance while `make stop` still works (before updating the
   checkout), or afterwards with `kill -TERM $(lsof -ti :8000)`. Otherwise `make up`
   refuses: port 8000 is in use.
2. In `.env`, rename `ASSISTANT_CHANNEL_TELEGRAM_BOT_TOKEN=...` to a non-`ASSISTANT_`
   name, e.g. `TG_BOT_TOKEN_MAIN=...`.
3. Add it to `instances.yaml`. Set `agent_node: true` if the old main instance served
   `/jobs` (i.e. `agent_node.yaml` had `enabled: true`):

   ```yaml
   instances:
     main:
       port: 8000
       token_env: TG_BOT_TOKEN_MAIN
       data_dir: data
   ```

   Set `data_dir` to the data root the old main instance used: `ASSISTANT_APP_DATA_ROOT`
   (process env or `.env`) if set, else `data_root` in the config dir's `app.yaml`
   (`./data` in the example config). Under the launcher `data_dir` replaces both. If it
   points elsewhere, nothing is deleted, but `main` starts with empty sessions and memory.

4. `make up NAME=main`, then `make status`.

Differences from `make start`: the instance binds `127.0.0.1` instead of `0.0.0.0` (it is
no longer reachable from other machines on port 8000), runs detached with its log in
`<data_dir>/logs/uvicorn-<date>.log` (with `data_dir: data`, the same file as before), says
"System started (main)." and reports to Logfire as `private-claw-main`.

### What is per instance

Everything under the instance's data dir (`data/instances/<name>/` by default): sessions,
tasks and task logs, delegations, the idempotency ledger, locks, the active session /
model / capability context, usage archive, verbose state, vocabulary, memory artifacts,
the agent_node store, app logs (`logs/assistant-*.log`), the uvicorn log
(`logs/uvicorn-<date>.log`) and the PID file (`run/uvicorn.pid`). The bot (and therefore
which chats it serves), the port, and the "System started" message (sent through the
instance's own bot to the chats in its own data dir) are per instance too.

A data dir must never be used by two live processes: on startup an instance marks the
running delegations in its store as failed, so a second process on the same data dir
would kill the first one's delegations. The launcher enforces separate data dirs. A data
dir may contain another instance's (e.g. `data` and the default `data/instances/<name>`).

### What is shared

- **Config dir**, including approved `capability_edit`s: an edit approved in any instance
  changes every instance (each picks it up on its next turn). The edit lock is per process,
  so approving edits to the same manifest in two instances at the same moment can race.
  The admin UI of **any** instance can save config: `POST /admin/config/apply` writes only
  the files' own keys plus the payload, and the admin UI edit form is pre-filled with the
  file's values (or schema defaults), not with the instance's env overrides. Saving a form
  section therefore never writes an instance's `ASSISTANT_*` overrides (e.g.
  `ASSISTANT_MEMORY_DEFAULT_USER_ID`) to the shared config. Fields that this instance
  overrides from the env are marked `env` in the form; editing one changes the shared
  file, while this instance keeps using its override.
- **Mem0**: `memory.default_user_id` is shared, so memories from one workstream are visible
  in all of them. For separate memories set `ASSISTANT_MEMORY_DEFAULT_USER_ID` under `env:`.
- **`~/.claude/settings.json`**: every instance writes it at startup and on capability
  changes. With one shared config the content is the same; if an instance overrides
  `ASSISTANT_CAPABILITIES_*`, the last writer wins.
- **Admin login**: the same `ASSISTANT_ADMIN_TOKEN` everywhere. Browser cookies are not
  scoped by port, so logging in on one port logs you in on all of them.
- **Delegation token caps** are computed per instance, so the effective global cap is
  N × `delegation_global_token_cap`.
- Code, `.venv`, prompts. Each instance is a full app process with its own sub-agents.
- **Sub-agent workspaces**: `make up` gives every instance the same `shared_data_root`
  (`<repo>/data`, env `ASSISTANT_APP_SHARED_DATA_ROOT`), which holds the coordinator-managed
  worktrees (`subagent_worktrees/`) and the in_place locks (`locks/subagent_in_place/`). So a
  worktree has one writer across all instances, and in_place tasks on one checkout run one
  after another. See "Workspaces" in `docs/assistant_v1/domains/subagents.md`.

### Telegram routing and 409 Conflict

Telegram delivers a bot's updates to whoever polls that bot's token, so routing is per
token: each instance answers only through its own bot. Telegram allows one `getUpdates`
consumer per token. If two processes poll the same token (e.g. an instance started by
hand with a token a launcher instance also uses), Telegram returns 409 Conflict, both
lose updates, and the app logs `telegram.polling.conflict` at error level while it keeps
backing off. Stop one of the processes. `make up` refuses duplicate tokens.


## Telegram voice transcription (Telegram Premium)

Voice messages to the bot can be transcribed with Telegram's built-in transcription
(Telegram Premium) on your own account. A Telethon user client logged in as you picks
up the voice messages you send to the bot, transcribes them and sends the transcript
into the same chat from your account. The agent gets only that text, never the voice
message. If transcription fails, the bot replies with a short error and the agent
gets nothing. The design is described under "Voice Handling Strategy" in
`docs/assistant_v1/domains/telegram.md`.

The feature is on only when all three settings are set. Otherwise voice messages
behave as before.

| Setting (`channel.telegram.yaml`) | Env override | Where it comes from |
|---|---|---|
| `mtproto_api_id` | `ASSISTANT_CHANNEL_TELEGRAM_MTPROTO_API_ID` | [my.telegram.org](https://my.telegram.org) → API development tools |
| `mtproto_api_hash` | `ASSISTANT_CHANNEL_TELEGRAM_MTPROTO_API_HASH` | the same page |
| `mtproto_session_string` | `ASSISTANT_CHANNEL_TELEGRAM_MTPROTO_SESSION_STRING` | `make telegram-login` |

`transcription_timeout_seconds` (default 30) limits each transcription, including the
wait for a result that Telegram reports as pending.

Setup:

1. Create an API app at [my.telegram.org](https://my.telegram.org) and put `api_id` and
   `api_hash` in `.env` (or in `channel.telegram.yaml` in your local config dir). With
   several instances (see "Parallel instances") keep them in the shared `.env`: that is
   safe, because the relay starts only when the session string is also set.
2. Run `make telegram-login`. Enter your phone number, the login code Telegram sends
   you, and your 2FA password if you have one. The account must be in the Telegram
   `allowlist`. The command prints the session string as a
   `ASSISTANT_CHANNEL_TELEGRAM_MTPROTO_SESSION_STRING=...` line. Its "Add this line to
   `.env`" hint applies to a single instance only; with `instances.yaml` put the value
   into the instance's `env:` instead (step 3).
3. Set the session string:
   - **Single instance** (no `instances.yaml`, started with `make start`): add that line
     to `.env`, or set `mtproto_session_string` in the gitignored local config dir, e.g.
     `config.local/channel.telegram.yaml`.
   - **Several instances** (`make up`): do **not** put it in `.env`, and do **not** put
     `mtproto_session_string` in the shared `config.local/channel.telegram.yaml` either:
     every instance reads both files, so all Telegram-enabled instances would connect
     with the same session and Telegram would invalidate it (`AUTH_KEY_DUPLICATED`). Set
     it in the `env:` block of the one instance in `config.local/instances.yaml`, and quote the
     value:

     ```yaml
     instances:
       research:
         port: 8001
         token_env: TG_BOT_TOKEN_RESEARCH
         env:
           ASSISTANT_CHANNEL_TELEGRAM_MTPROTO_SESSION_STRING: "<session-string-from-make-telegram-login>"
     ```

     The instance `env:` values take precedence over `.env`: the launcher puts them into
     the instance's process environment, and `load_dotenv()` does not override variables
     that are already set.

   The session string gives full access to your account. `config.local/` is gitignored,
   but keep the string out of other committed files and logs (the effective config
   redacts it). Revoke it in Telegram (Settings → Devices) if it leaks.
4. Restart the app: `make down && make up` for the launcher (`make down NAME=<name> &&
   make up NAME=<name>` restarts one instance). See "Verify" below.

To enable the relay on several instances, run `make telegram-login` once per instance
and give each instance its own string in its own `env:` block. Never reuse a string.

Each relay is bound to its instance's bot: only voice messages in your private chat with
that instance's bot are transcribed. An instance without a session string has no relay
and keeps the legacy voice path: the voice event goes to the agent with Telegram's inline
transcript, or with a "could not extract voice text" placeholder if there is none. An
instance with a relay replies with the error notice to the voice messages its relay does
not handle.

Verify per instance in its app log, `<data_dir>/logs/assistant-*.log`: `data/logs/` for
the instance whose `data_dir` is `data`, `data/instances/<name>/logs/` for the others.

```bash
grep telegram.voice_relay data/instances/<name>/logs/assistant-*.log
```

- `telegram.voice_relay.started`: the user client is connected.
- `telegram.voice_relay.start_failed` with a `reason`: the relay could not start. The app
  still starts, and every voice message gets an error reply until the cause is fixed.
  `reason=session_invalid`: the session is missing, revoked, duplicated or not in the
  allowlist (not retried). `reason=unavailable`: a network or Telegram error (retried
  every 30 s, except after an unexpected error).
- `telegram.voice_relay.disabled` with `reason=missing_session_string`: `api_id` is set
  but this instance has no session string, so voice messages behave as before.
  `reason=bot_token_without_bot_id`: the bot token has no parsable bot id, so the relay
  stays off.

To disable the relay on an instance, remove the session string from its `env:` block (or
from `.env` in a single-instance setup) and restart.

If the session expires or is revoked, the bot replies to voice messages with an error
asking you to run `make telegram-login` again. The same reply is sent while the session
is rejected at startup (missing, revoked, or an account not in the allowlist); that state
is not retried, so replace the session string and restart. A network failure at startup is
retried every 30 seconds, and the client reconnects without limit after a connection
drop, so voice messages sent while the network is down get an error reply and later ones
work again without a restart.

The relay only handles your own voice messages in the private chat with the bot, sent
after the relay became ready. Any other voice message (another allowlisted user, a group
chat, one sent before the relay was ready) gets an error reply and does not reach the
agent.

A session string must be used by a single running instance: connecting the same session
from two processes at once makes Telegram invalidate it (`AUTH_KEY_DUPLICATED`).

## Software Architecture Principles

The API follows established software engineering principles to ensure maintainability, scalability, and code quality. 
Our architecture emphasizes **modularity**, **SOLID principles**, and **DRY (Don't Repeat Yourself)** practices.

### 🔧 Refactoring Guidelines

#### When to Create New Modules

**✅ Create a new API module when:**
- Adding a new business domain (e.g., sessions, events, analytics)
- Endpoint group has >5 related endpoints
- Module would have distinct authentication/authorization needs
- Feature can be independently developed and tested

**❌ Don't create new modules for:**
- Single endpoints (add to existing appropriate module)
- Temporary or experimental endpoints (use debug module)
- Tightly coupled functionality (keep in same module)

### 🚀 Future Architecture Considerations

As the project grows, consider these architectural patterns:

1. **Service Layer**: Extract business logic from API handlers
2. **Repository Pattern**: Abstract database operations
3. **Factory Pattern**: For creating complex objects
4. **Observer Pattern**: For event-driven functionality
5. **Strategy Pattern**: For algorithm variations (e.g., different auth methods)

## Development Loop

**🔄 WE RUN INCREMENTAL DEVELOPMENT CYCLE:**

1. **Small Code Changes**: Edit ONE MODULE in the codebase
2. **Quick Format & Lint**: Right after finishing with the every SINGLE MODULE, run `make format lint` (prevents accumulation of sanity issues)
3. **Hot Reload**: FastAPI development server automatically reloads on changes (in debug mode)
4. **Repeat Steps 1-3** for next small batch of changes
5. **Pre-Commit Check**: `make format lint` (before git commit)
6. **Git add**: If new files/modules arrive, add them to Git
7. **Database migration**: If the database schema was changed, add the appropriate migration `make migrations migrate`
8. **Documentation**: Keep the project documentation up to date, update relevant docs
9. **Tests on feature complete**: Add concise unit tests for implemented behavior; add integration tests when the feature interacts with existing functionality
10. **Progress tracking**: Update tracking docs to reflect the progress achieved

**🚨 WORKFLOW ANTI-PATTERN TO AVOID:**
- Making large changes across many files without intermediate checks
- Running quality tools only at the end (leads to overwhelming error lists)
- Skipping type checking until commit time (harder to debug context)

## Code style and RULES
- Write docstrings for the public classes, methods, and functions
- DO NOT add docstrings for private methods, classes, and functions
- Plan modules to be self-contained according to OPC, and **low coupling, high cohesion**
- Keep Python modules concise. Plan module to be one-purpose-oriented. 
- IMPORTANT: If a module grows over 200 lines, consider splitting
- Interfaces to be named according to Python way: `SomeThingInterface`, and NOT `ISomething`
- Each Python module should have a brif header pointing to the documentation framework entities
- If the database schema was changed, add the appropriate migration and roll it
- All imports at the top of the module!!!
- **Class/Module Comments**: Include component ID in header comments
  ```
  /**
   * Component ID: CMP_AUTH_SERVICE_TOKEN_VALIDATOR
   */
  ```

**🚨 CODE ANTI-PATTERN TO AVOID:**
- Do not use late importing to prevent circular imports. Proper plan and implement modules instead.

## Quality Standards

### 📋 SOLID Principles Checklist
When planning the code, follow the principles:

- ✅ **Single Responsibility**: Each function/class has one clear purpose AND one responsible party
- ✅ **Open/Closed**: New features extend existing code without modification
- ✅ **Liskov Substitution**: Implementations are interchangeable
- ✅ **Interface Segregation**: Modules only depend on what they need
- ✅ **Dependency Inversion**: Depend on abstractions, not concrete implementations

### 🔄 DRY Implementation
- Reuse existing configuration patterns
- Follow established router structure
- Use existing error handling patterns
- Leverage shared middleware and utilities
- ALWAYS CHECK code for duplications on planning stage and review after implementation

### Configuration Management
- Use environment variables for all configuration
- Document all configuration options
- Provide sensible defaults
- Validate configuration on startup

### Logging
- Use structured logging with correlation IDs
- Log at appropriate levels
- Include relevant context in log messages
- Avoid logging sensitive information

## Testing Expectations

- Add tests when a feature is complete; do not postpone test coverage to a later phase.
- Keep unit tests concise, focused, and behavior-oriented.
- Add integration tests when feature behavior crosses existing boundaries or depends on existing workflows.
- Cover happy paths and major corner cases.
- Avoid overcomplicated, brittle, or overly broad tests.
