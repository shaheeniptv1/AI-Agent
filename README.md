# Local Coding Agent

A native **PySide6 desktop coding agent** that runs a local GGUF language model with `llama-cpp-python`. The model can inspect and modify a chosen workspace and run tests or shell commands.

## Features

- Native Windows/Linux/macOS desktop interface using PySide6.
- Uses a local model file—no cloud API required.
- Finds `.gguf` files in the `models` folder or accepts another model path.
- Agent tools for listing, reading, writing, exact text replacement, and commands.
- File tools are restricted to the configured workspace.
- Configurable context size, GPU layers, temperature, and tool-step limit.
- Model inference runs on a worker thread so the interface remains responsive.
- The loaded model is reused between prompts until model settings change.
- Search Hugging Face's GGUF catalog from Settings and download a selected file directly into the `models` folder at the project root.
- Optional Hugging Face token support for private or gated repositories; the token is not saved.
- **MCP (Model Context Protocol) Support**: Connect to external MCP servers to extend agent capabilities.
- **Skills System**: Load specialized skills for specific tasks and workflows.

## Setup on Windows

Python 3.10–3.12 is recommended for broad package compatibility.

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `llama-cpp-python` needs to compile, install Visual Studio Build Tools with the C++ workload. For supported CUDA wheels, follow the current `llama-cpp-python` installation instructions.

## Add a local model

Put an instruction-tuned GGUF model in the `models` folder at the project
root:

```text
<project root>\models\your-coder-model.gguf
```

The models folder defaults to `<project root>/models` and can be changed
from **Settings → Models folder** (or the `models_dir` key in
`app_state.json`).

Coder/instruct models in the 3B–8B range are a practical starting point. Choose a quantization that fits your RAM or VRAM.

You can also download a model inside the app:

1. Click **Search & download GGUF models** under Configuration.
2. Search for a model, such as `coder instruct` or `Qwen coder`.
3. Select a `.gguf` file. The file size is shown when Hugging Face provides it.
4. Click **Download selected** and confirm.
5. The file is saved under `<models folder>/<owner>--<repository>/` (the project-root `models` folder by default) and automatically selected.

Downloads use Hugging Face's local metadata/cache behavior, so existing current files are reused. Public models do not need a token. Enter a Hugging Face token only for a private or gated repository; it remains in memory and is not saved by this app.

## Run the desktop app

```bat
.venv\Scripts\activate
python app.py
```

In the interface:

1. Select a downloaded GGUF model, click **Browse**, or use **Search & download GGUF models**.
2. Select the workspace the agent may modify.
3. Adjust context size and GPU layers if needed.
4. Enter a coding task and click **Send** (or press **Ctrl+Enter**).

While a task runs you can:

- Click **Stop** to cooperatively cancel the agent between tool steps.
- Click **Force reload model** to drop the cached model so it reloads from disk on the next run (useful after swapping a `.gguf` file or changing GPU settings).

The agent's tool-call steps are streamed inline into the conversation as a running log. Conversation history and configuration are saved to a per-user config directory (on Windows `%APPDATA%\ShaheenCodeingAgent`, i.e. `C:\Users\<you>\AppData\Roaming\ShaheenCodeingAgent`) and restored on the next launch. On first run, settings from an older install are migrated automatically from the app folder; the app folder itself stays read-only-friendly.

Example task:

> Inspect this project, add a FastAPI health endpoint, and write tests.

## GPU setting

- `0`: CPU only.
- `-1`: offload all possible layers to a supported GPU.
- Positive number: offload that number of layers.

Start with CPU mode if unsure. Loading a model may take time and substantial memory.

## Safety

File operations reject paths outside the workspace. `run_command` executes the program and arguments directly without a shell, so shell metacharacters (pipes `|`, redirection `>`, command chaining `&&`) are passed as literal arguments and not interpreted. It still starts from the workspace and can run powerful commands, so use a disposable project or sandbox for untrusted tasks, and review generated changes.

## MCP (Model Context Protocol)

The agent supports MCP for extending capabilities through external servers.

### Configuration

1. Click **Configure MCP servers** in the Configuration panel.
2. Click **Add Server** to add a new MCP server.
3. Enter the server name, command, arguments, and environment variables.
4. The agent will connect to configured servers on startup.

### Example MCP Server Configuration

```json
{
  "servers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/allowed/directory"],
      "env": {}
    },
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": {"GITHUB_TOKEN": "your_token_here"}
    }
  }
}
```

The configuration is stored in `mcp_servers.json` in the project root.

## Skills System

Skills provide specialized instructions and workflows for specific tasks. The project ships with `refactor`, `test-gen`, `doc-gen`, and `example-skill` under `.opencode/skills/`.

### Managing Skills

1. Click **Manage skills** in the Configuration panel.
2. View, create, edit, or remove skills.
3. Each skill is a directory under `.opencode/skills/` with a `SKILL.md` file.

### Skill Structure

```markdown
---
description: Brief description of the skill
triggers:
  - "trigger phrase 1"
  - "trigger phrase 2"
---

# Skill Name

Detailed instructions and workflow guidance for the agent.
```

### Creating Custom Skills

1. Click **Create Skill** in the Skills Manager dialog.
2. Enter a name, description, and content.
3. The skill will be saved to `.opencode/skills/<name>/SKILL.md`.
4. Skills auto-load on agent startup and when the Skills Manager is opened.

## Test

Core tests do not require PySide6 or a model:

```bat
python -m pytest -q
```

Check all Python files for syntax errors:

```bat
python -m py_compile main.pyw src\app.py src\coding_agent.py src\hf_models.py src\gguf_meta.py src\mcp_client.py src\skills_manager.py src\test_coding_agent.py src\test_hf_models.py src\test_gguf_meta.py
```

## Project files

- `app.py` — PySide6 desktop interface, model loader, Hugging Face browser, and worker threads.
- `app.pyw` — Windows-friendly launcher without a console window.
- `hf_models.py` — Hugging Face GGUF search, metadata, and download service.
- `coding_agent.py` — agent loop and workspace tools.
- `mcp_client.py` — MCP client for connecting to external MCP servers.
- `skills_manager.py` — Skills management system.
- `gguf_meta.py` — GGUF metadata reader (architecture, layer count, name, params).
- `test_coding_agent.py` and `test_hf_models.py` — offline unit tests.
- `requirements.txt` — dependencies.
- `app_state.json` — auto-saved conversation history and configuration, stored in the per-user config directory (`%APPDATA%\ShaheenCodeingAgent` on Windows, `~/Library/Application Support/ShaheenCodeingAgent` on macOS, `~/.config/ShaheenCodeingAgent` on Linux).
- `mcp_servers.json` — MCP server configurations, also in the per-user config directory.
- `AGENTS.md` — Agent configuration documentation.
- `.opencode/skills/` — Skills directory.
