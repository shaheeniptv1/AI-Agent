# AI Agent Configuration

This file defines the agent configuration for the Local Coding Agent project.

## Project Overview

A native **PySide6 desktop coding agent** that runs a local GGUF language model with `llama-cpp-python`. The model can inspect and modify a chosen workspace and run tests or shell commands.

## Agent Capabilities

- **File Operations**: List, read, write, and edit files within the workspace
- **Command Execution**: Run shell commands in the workspace directory
- **Model Management**: Load/switch local GGUF models, download from Hugging Face
- **Conversation History**: Persistent chat history with context awareness

## Available Tools

The agent has access to the following tools:

| Tool | Description |
|------|-------------|
| `list_files` | List files in workspace (path relative to workspace root) |
| `read_file` | Read file contents (max 1MB) |
| `write_file` | Write full file content |
| `replace_in_file` | Exact text replacement in file |
| `run_command` | Execute shell command in workspace |
| `find_tests` | Find test files related to a source file (by name and imports) |
| `git_status` | Short git status with branch (workspace must be a git repo) |
| `git_diff` | Unified diff of uncommitted changes, optionally for one path |
| `git_log` | Recent git commits as oneline entries |
| `git_commit` | Stage all changes and commit with a message |
| `git_branch` | List local branches (current marked with `*`) |
| `git_checkout_branch` | Switch branches, or create and switch |
| `project_profile` | Show the workspace's project profile (test/lint/build commands, notes) |
| `remember` | Save a durable fact about this project for future sessions |
| `recall` | Show workspace memory saved in previous sessions |

## MCP (Model Context Protocol) Support

The agent supports MCP for extending capabilities through external servers.

### MCP Marketplace

`src/mcp_marketplace.py` bundles a curated registry of community servers
(`load_registry`, works offline) and helpers to merge a server into
`mcp_servers.json` (`install_to_config` refuses to overwrite an existing name
unless `overwrite=True`; `installed_names` lists current entries).
`fetch_remote_registry` can refresh from the official registry
(`https://registry.modelcontextprotocol.io/v0/servers`) or any URL override.
The MCP config dialog's "Browse marketplace" button opens
`MCPMarketplaceDialog` (search, install with dedupe, project-page links,
background refresh via `RegistryFetcher`).

### MCP Server Configuration

MCP servers can be configured in `mcp_servers.json`:

```json
{
  "servers": {
    "example": {
      "command": "python",
      "args": ["-m", "mcp_server_example"],
      "env": {}
    }
  }
}
```

### Built-in MCP Tools

When MCP servers are connected, their tools become available to the agent alongside built-in tools.

### Built-in Filesystem Server

`src/mcp_servers/fs_server.py` is a built-in MCP server exposing `fs_list`,
`fs_read`, `fs_write`, scoped to the workspace given by the `AGENT_WORKSPACE`
environment variable (falls back to the server's working directory). Paths that
escape the workspace are rejected with an error result. Run it standalone with:

```bash
python -m src.mcp_servers.fs_server
```

It is wired into `mcp_servers.json` as `local-fs`. On Windows/Python 3.14 the MCP stdio transport must run on a `SelectorEventLoop` (both client in
`src/app.py` and server `__main__`); the default Proactor loop intermittently
wedges the stdio pipes with a native-level block that `asyncio.wait_for` cannot
interrupt. Tool calls pass a read timeout (`read_timeout_seconds`, default 60s),
and `call_tool_sync` hard-times out at 120s and tears the session down on
timeout.

### Server Health Monitoring

`MCPClient` tracks per-server health (`ping_server`, `reconnect_server`,
`get_health`). `call_tool` retries once after a transport-level failure and
auto-reconnects from the saved config; a successful call clears the recorded
error. The app pings all servers every 30s (`AgentWorker.check_mcp_health`) and
shows per-server latency in the status bar, reconnecting downed servers
automatically.

### Built-in Git Server

`src/mcp_servers/git_server.py` is a built-in MCP server exposing `git_status`,
`git_diff`, `git_log`, `git_branch`, `git_checkout`, `git_add`, and
`git_commit`, all scoped to the workspace given by `AGENT_WORKSPACE`. Wired
into `mcp_servers.json` as `local-git`. Git commands run in a thread executor
via `subprocess.run` (with a 120s timeout): a Windows `SelectorEventLoop`
cannot spawn asyncio subprocesses at all, and the Selector loop is required to
keep the mcp stdio transport reliable.

### Built-in SQLite Server

`src/mcp_servers/sqlite_server.py` is a built-in MCP server exposing
`sqlite_tables`, `sqlite_query`, and `sqlite_execute`, scoped to the workspace
given by `AGENT_WORKSPACE`. Wired into `mcp_servers.json` as `local-sqlite`.
Database files are confined to the workspace; queries are capped at 100 rows
and transaction/pragma statements (`BEGIN`, `COMMIT`, `VACUUM`, ...) are
refused. Blocking sqlite work runs in a thread executor, like git.

### Built-in Fetch Server

`src/mcp_servers/fetch_server.py` is a built-in MCP server exposing
`fetch_get`, `fetch_post`, and `fetch_headers`, wired into `mcp_servers.json`
as `local-fetch`. Requests use `httpx.AsyncClient` (pure asyncio networking,
so it works on the Windows `SelectorEventLoop`). Only `http://` and `https://`
URLs are allowed; bodies are capped at 200,000 chars.

### Built-in GitHub Server

`src/mcp_servers/github_server.py` is a built-in MCP server exposing
`github_repo_info`, `github_list_issues`, `github_create_issue`,
`github_search_repos`, `github_create_gist`, and `github_create_pr`, wired
into `mcp_servers.json` as `local-github`. Authentication comes from the
`GITHUB_TOKEN` environment variable (without it the tools return a clear
error); the API base URL defaults to `https://api.github.com` and can be
overridden with `GITHUB_API_URL` (for GitHub Enterprise or local test
doubles). Requests use `httpx.AsyncClient` and work on the Windows
`SelectorEventLoop`. The agent also has a built-in `create_pr` tool (in
`WorkspaceTools`) that reuses `src/pr_creation.py` — it auto-detects the
owner/repo/base from the workspace's origin remote, drafts a description
from the conversation or commit history, and creates the PR via
`GITHUB_API_URL`/`GITHUB_TOKEN`; the desktop UI exposes the same flow
through the "Create pull request" button / `CreatePrDialog`.

### Cloud Model Provider

The chat UI supports multiple OpenAI-compatible cloud providers in addition to
local GGUF models. The main page's "Provider" selector (`provider_box`) lists
`Local (GGUF)` plus every provider configured in Settings → Providers
(built-in presets: OpenAI, OpenRouter, Groq, Together AI, Mistral, Ollama,
LM Studio, vLLM; custom providers can be added). Each provider entry carries
its base URL (an OpenAI-compatible `/chat/completions` endpoint, e.g.
`https://api.openai.com/v1`) and default model name;selecting a
cloud provider disables the local-model controls (GPU layers, routing) via
the model-box selection. The API key is entered in Settings → Providers.
Selecting a cloud provider on the main page fetches the provider's advertised
model list from its `/models` endpoint (`MainWindow._start_cloud_models_fetch`,
via `fetch_models`) and fills the model box with it; stale results are
discarded by a per-selection token, and failures fall back to the provider's
default model.
`send_prompt` only validates the local `.gguf` path when the local provider
is active.

`src/cloud_model.py` provides `CloudChatModel`, which adapts the agent's sole
model seam (`create_chat_completion(messages, temperature, max_tokens, stream)`)
to the cloud endpoint; `LocalCodingAgent` therefore runs unchanged on either
backend. `AgentWorker.run_task` branches on `request["provider"]`: cloud uses a
`CloudChatModel` (sync `httpx` on the worker thread — no `SelectorEventLoop`
needed), local keeps the `llama-cpp-python` `Llama` load.

Timeout and streaming behavior are split into `connect_timeout` (default 30s)
and per-read `read_timeout` (default 300s) so long generations are not cut at
a small deadline. A read timeout mid-stream after tokens were already yielded
stops the stream gracefully and records `last_error` instead of raising, so
the agent does not re-issue an expensive full non-streaming retry; failures
before any output still raise (and surface via the worker's `failed` signal).
If a run finishes with no answer and `last_error` is set, `run_task` raises it
so a bad key or dead endpoint is never silently reported as an empty reply.

API keys are treated as credentials: they are never written into
`app_state.json` (so exported config files do not leak them) and instead live
in `cloud_credentials.json` next to it (chmod 600 where supported), one per
provider. The Settings → Providers API-key field mirrors the selected
provider's key and edits apply to that provider only; the model-list fetch,
send path, and validation all use the selected provider's own key
(`MainWindow._provider_key`). The file keeps a legacy `api_key` fallback so
pre-migration single-key files and older versions still work:

```json
{"api_key": "sk-fallback", "providers": {"OpenAI": "sk-...", "nVidia": "nvapi-..."}}
```

Legacy `app_state.json` files that contain an `api_key` are migrated on first
load into the credentials file. Keys are sent only as
`Authorization: Bearer <key>` to the configured base URL.

All settings files live in a per-user config directory chosen with the OS
standard: Windows `%APPDATA%\ShaheenCodeingAgent` (i.e. `C:\Users\<you>\AppData\Roaming\ShaheenCodeingAgent`), macOS
`~/Library/Application Support/ShaheenCodeingAgent`, Linux
`$XDG_CONFIG_HOME/ShaheenCodeingAgent` (or `~/.config/ShaheenCodeingAgent`),
falling back to the app directory. On first launch `_migrate_legacy_config`
copies any settings left next to the app from older versions into that
directory without overwriting newer files. Large per-user data (model
downloads and the default workspace) lives in a matching data directory
(Windows `%LOCALAPPDATA%\ShaheenCodeingAgent`, macOS
`~/Library/Application Support/ShaheenCodeingAgent`, Linux
`$XDG_DATA_HOME/ShaheenCodeingAgent` or `~/.local/share/ShaheenCodeingAgent`);
`_migrate_legacy_data` moves the app's GGUF models and any non-placeholder
workspace out of the app directory on first launch, and rewrites saved
absolute paths in `app_state.json` to match.

## Skills System

Skills provide specialized instructions and workflows for specific tasks.

### Skill Structure

Each skill contains:
- `SKILL.md` - Instructions and workflow guidance
- Optional scripts and resources

`SKILL.md` uses YAML frontmatter to declare metadata:

```yaml
---
description: Brief description of the skill
triggers: []
version: "1.0.0"
requires_tools: [read_file, run_command]
requires_servers: [local-git]
parameters:
  - name: service
    description: Service name
    default: api
---
```

- `version` - Semver string (default `1.0.0`); used with the git-backed
  versioning helpers in `SkillsManager` (`is_git_repo`, `git_status`,
  `git_commit`, `git_commit_skill`).
- `requires_tools` / `requires_servers` - Dependencies the agent must have;
  `Skill.missing_dependencies` reports which are unmet.
- `parameters` - Named template parameters. `Skill.render(values)` replaces
  `{{name}}` placeholders in the content, falling back to each declared
  default; `SkillsManager.render_skill` does the same by skill name.

### Skill Marketplace

`src/skill_marketplace.py` bundles a curated registry of installable skills
(`load_skill_registry`, works offline) with `install_skill` (refuses to
overwrite an existing skill unless `overwrite=True`) and `installed_skills`
listing current entries. The Skills Manager dialog's "Skill Marketplace"
button opens `SkillMarketplaceDialog` (search, install with dedupe, metadata
including version/dependencies/parameters).

### Available Skills

| Skill | Description |
|-------|-------------|
| `refactor` | Refactor code safely without changing behavior |
| `test-gen` | Write comprehensive pytest tests (coverage, edge cases) |
| `doc-gen` | Write accurate documentation, docstrings, and READMEs |
| `example-skill` | Example demonstrating the skills system |
| `agent-browser` | Browser automation for web interaction |
| `github-actions-docs` | GitHub Actions workflow guidance |
| `performance` | Web performance optimization |
| `python-performance-optimization` | Python profiling and optimization |
| `python-testing-patterns` | Comprehensive pytest testing strategies |

Curated marketplace skills (installable via the Skills Manager's "Skill
Marketplace" button): `code-review`, `debugging`, `security-audit`,
`api-design`, `git-hygiene`.

### Creating Custom Skills

1. Create a directory under `.opencode/skills/`
2. Add `SKILL.md` with instructions
3. Add any supporting scripts/resources
4. Skills auto-load on agent startup

## Plugins System

Plugins (`src/plugins.py`) add custom tools the agent can call. A plugin is a
single `.py` file in the per-user plugins directory (default:
`<config-dir>/plugins`, see `default_plugins_dir`) declaring `PLUGIN_NAME`,
`PLUGIN_VERSION`, `PLUGIN_DESCRIPTION`, and a `TOOLS` list:

```python
PLUGIN_NAME = "echo"
PLUGIN_VERSION = "1.0.0"
PLUGIN_DESCRIPTION = "Echo text back."

def echo(text):
    return "You said: " + text

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the given text back verbatim.",
        "parameters": {"text": {"type": "string", "description": "Text to echo."}},
        "function": echo,
    },
]
```

`PluginManager` imports every `*.py` file, isolating load failures per file
(recorded in `errors` as `PluginLoadError`, so one broken plugin never blocks
the rest). Tool arguments are validated and type-coerced against `parameters`
(`PluginToolError` on missing/invalid args); dict/list results are rendered as
JSON. `LocalCodingAgent` accepts a `plugin_manager` and dispatches plugin tools
in `_execute_tool` before the MCP fallback; `build_system_prompt` appends the
plugin tool docs. The `AgentWorker` loads plugins once per session from
`PLUGINS_DIR`; the "Plugin Manager" dialog (settings Tools tab or Ctrl+K
palette) lists plugins/tools, shows load errors, and opens/reloads the
directory. Plugin tool names shadow MCP tools of the same name.

## Configuration Files

| File | Purpose |
|------|---------|
| `app_state.json` | Auto-saved conversation history and UI settings (never the API key), in the per-user config directory |
| `cloud_credentials.json` | Cloud provider API key, kept separate from app state (chmod 600), beside `app_state.json` |
| `models_cache.json` | Per-provider fetched model lists, so the model dropdown is served from cache instead of refetching on every provider switch / app restart |
| `mcp_servers.json` | MCP server configurations, in the per-user config directory |
| `.agent-audit.jsonl` | Audit trail of executed tool calls (in workspace) |
| `.agent-policy.json` | Allow/deny/approval rules for tools and commands (in workspace) |
| `.agent-project.json` | Per-workspace project profile: test/lint/build commands, notes (in workspace) |
| `.agent-memory.jsonl` | Append-only workspace memory: decisions, facts, preferences (in workspace) |
| `.opencode/skills/*/SKILL.md` | Skill definitions |

## Running the Agent

```bash
# Activate virtual environment
.venv\Scripts\activate

# Run desktop app
python app.py

# Run tests
python -m pytest -q
```

## Development Guidelines

- Keep changes focused and minimal
- Write tests for new functionality
- Follow existing code patterns and conventions
- Use type hints consistently
- Handle errors gracefully with user-friendly messages