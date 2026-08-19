# Changelog

All notable changes to the AI-Agent project are documented here.

## [Unreleased] — session: config location, persistence, migration, bug fixes, GUI validation

### Added
- Default models folder is now the project-root `models/` directory
  (`APP_DIR / "models"`), keeping models next to the workspace instead of a
  hardcoded drive path.
- One-time migration that copies settings/data from the legacy
  `ShaheenCodeingAgent` per-user directory into the new `AI-Agent` location.
  Non-destructive: existing `AI-Agent` files are never overwritten, and the
  old directory is moved (copied on a cross-volume boundary) so large model
  folders aren't duplicated.
- `CHANGELOG.md` (this file).

### Changed
- All settings, cache, and data now live under
  `AppData\Roaming\AI-Agent` (Windows), `~/Library/Application
  Support/AI-Agent` (macOS), or `~/.config/AI-Agent` (Linux). Previously
  config was under `AppData\Roaming\ShaheenCodeingAgent` and data under
  `AppData\Local\ShaheenCodeingAgent`.
- `APP_NAME` renamed from `ShaheenCodeingAgent` to `AI-Agent` across the
  app, plugins directory, and API server name.

### Fixed
- **Models-folder change now persists.** The Settings dialog writes the
  chosen models folder (via browse or direct text entry) to `app_state.json`
  so it survives restart.
- **`replace_in_file` empty-`old` corruption.** An empty `old` string would
  insert text between every character via `str.replace("", new)`. Now rejected
  with a clear error; the file is left untouched.
- **`run_command` Windows path tokenization.** `shlex.split(posix=True)`
  mangled native Windows paths (`C:\foo` → `C:foo`). Now splits with
  `posix=False` on Windows (backslashes literal) while still stripping a
  single pair of surrounding quotes per token.
- **`write_file` binary guard.** Refuses to overwrite an existing binary file
  with text (corrupts images/pickles), matching `replace_in_file` behavior.
- **`regression_test.py` nested-f-string `SyntaxError`** that broke importing
  `src.app` (and thus app launch) on Python 3.12+.
- **Skills UI coupled to the optional `mcp` import.** A missing `mcp` package
  left `load_skill_registry` undefined and crashed the Skills Marketplace
  dialog. Skills are now imported independently of MCP.
- **`SkillsManager.is_git_repo` crash** on Windows when the skills directory
  did not yet exist (`subprocess` `cwd` was a missing directory). Now guards
  with `skills_dir.is_dir()` first.
- **`Together` model catalog `NameError`** (`TOGETHER_MODEL_CATALOG` undefined)
  in `cloud_model.py`.
- Dead imports (pyflakes F401/F811) cleaned across `src` and `test_app_*.py`.
- `Errors.py` rewritten to target the real entry point (`main.pyw` /
  `src/app.py`) and fixed for Python 3.14 dataclass introspection.

### Tests
- Added `test_config_validation.py` covering the AppState / CloudCredentials /
  MCPConfig Pydantic schemas.
- Added regression tests for: empty-`old` `replace_in_file`, Windows backslash
  path preservation in `run_command`, and the `regression_test` `similar` mode.
- Applied safe ruff auto-fixes (typing modernization `UP006`/`UP045`/`UP035`,
  import sorting `I001`, unused `noqa` `RUF100`, redundant returns, etc.) —
  198 findings resolved. Broad-except (`BLE001`) and bare-except-pass (`S110`)
  findings are intentionally left: the agent's "catch all, return a
  `ToolResult` error" contract is by design.

### Dependencies
- `requirements.txt` updated with missing runtime deps (`httpx`, `pydantic`,
  `psutil`) and a `[dev]` extra (`mypy`, `ruff`, `pyflakes`, `pytest`).
- Added `.python-version` pinning Python 3.11.
