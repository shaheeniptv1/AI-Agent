from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

from src.config_validation import (
    validate_app_state,
    validate_cloud_credentials,
    validate_mcp_config,
)

from PySide6.QtCore import (
    QEvent,
    QObject,
    QPointF,
    QRectF,
    QSize,
    QThread,
    Qt,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QBrush,
    QCloseEvent,
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QShortcut,
    QShowEvent,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QDoubleSpinBox,
)

from src.coding_agent import LocalCodingAgent, parse_tool_call
from src.plugins import PluginManager
from src.benchmark import BenchmarkHistory, format_speed, run_benchmark
from src.agent_bench import AgentBenchHistory, default_suite, run_suite
from src.regression_test import (
    RegressionHistory,
    default_cases,
    format_report,
    load_recorded,
    record_outputs,
    replay_outputs,
    save_recorded,
)
from src.cloud_model import (
    CLOUD_PROVIDER,
    CloudChatModel,
    bearer_token,
    endpoint_needs_key,
    fallback_models,
    fetch_models,
    provider_presets,
)
from src.file_index import FileIndex
from src.model_advisor import (
    assess_speed_risk,
    classify_complexity,
    detect_hardware,
    list_available_models,
    pick_best_model,
    recommend_gpu_layers,
    recommend_gpu_layers_for_path,
    recommend_quantization,
)
from src.pr_creation import (
    create_pull_request,
    current_branch,
    default_branch,
    draft_body,
    parse_remote_url,
    remote_url,
)
from src.hf_models import (
    GgufFile,
    download_gguf_file,
    resolve_endpoint,
    search_gguf_files,
)
from src.policy import PolicyEngine

try:
    from src.mcp_client import MCPClient, create_mcp_client
    from src.mcp_marketplace import (
        fetch_remote_registry,
        install_to_config,
        installed_names,
        load_registry,
    )

    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    MCPClient = None  # type: ignore[assignment,misc]
    create_mcp_client = None  # type: ignore[assignment,misc]
    fetch_remote_registry = None  # type: ignore[assignment,misc]
    install_to_config = None  # type: ignore[assignment,misc]
    installed_names = None  # type: ignore[assignment,misc]
    load_registry = None  # type: ignore[assignment,misc]

# Skills are independent of MCP: keep them available even when the optional
# `mcp` package is not installed, so the skills manager and marketplace still
# work.
try:
    from src.skills_manager import Skill, SkillsManager, remove_skill_dir
    from src.skill_marketplace import (
        install_skill,
        installed_skills,
        load_skill_registry,
    )

    SKILLS_AVAILABLE = True
except ImportError:
    SKILLS_AVAILABLE = False
    Skill = None  # type: ignore[assignment,misc]
    SkillsManager = None  # type: ignore[assignment,misc]
    remove_skill_dir = None  # type: ignore[assignment,misc]
    install_skill = None  # type: ignore[assignment,misc]
    installed_skills = None  # type: ignore[assignment,misc]
    load_skill_registry = None  # type: ignore[assignment,misc]

APP_DIR = Path(__file__).resolve().parent.parent
APP_NAME = "AI-Agent"
CANCEL_SENTINEL = "(cancelled by user)"


def _default_config_dir() -> Path:
    """Return the OS-standard per-user config directory for this app.

    Windows:  %APPDATA%\\AI-Agent
    macOS:    ~/Library/Application Support/AI-Agent
    Linux:    $XDG_CONFIG_HOME/AI-Agent or ~/.config/AI-Agent

    Falls back to the app directory when no home/config location is
    available (e.g. portable/dev setups without a writable home).
    """
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / APP_NAME
    elif sys.platform == "darwin":
        base = os.environ.get("HOME")
        if base:
            return Path(base) / "Library" / "Application Support" / APP_NAME
    else:
        base = os.environ.get("XDG_CONFIG_HOME")
        if base:
            return Path(base) / APP_NAME
        base = os.environ.get("HOME")
        if base:
            return Path(base) / ".config" / APP_NAME
    return APP_DIR / APP_NAME


def _default_data_dir() -> Path:
    """Return the OS-standard per-user data directory for this app.

    All app data (workspace, model cache, benchmarks, …) lives alongside the
    config directory in the per-user *Roaming* profile so settings, cache and
    other files share one location:

    Windows:  %APPDATA%\\AI-Agent      (AppData\\Roaming\\AI-Agent)
    macOS:    ~/Library/Application Support/AI-Agent
    Linux:    $XDG_DATA_HOME/AI-Agent or ~/.local/share/AI-Agent

    Falls back to the app directory when no home/data location is
    available (e.g. portable/dev setups without a writable home).
    """
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / APP_NAME
    elif sys.platform == "darwin":
        base = os.environ.get("HOME")
        if base:
            return Path(base) / "Library" / "Application Support" / APP_NAME
    else:
        base = os.environ.get("XDG_DATA_HOME")
        if base:
            return Path(base) / APP_NAME
        base = os.environ.get("HOME")
        if base:
            return Path(base) / ".local" / "share" / APP_NAME
    return APP_DIR / APP_NAME


CONFIG_DIR = _default_config_dir()
DATA_DIR = _default_data_dir()
STATE_FILE = CONFIG_DIR / "app_state.json"
MCP_CONFIG_FILE = CONFIG_DIR / "mcp_servers.json"
BENCHMARK_FILE = CONFIG_DIR / "benchmarks.json"
AGENT_BENCH_FILE = CONFIG_DIR / "agent_benchmarks.json"
REGRESSION_FILE = CONFIG_DIR / "regression_reports.json"
REGRESSION_GOLDEN_FILE = CONFIG_DIR / "regression_golden.json"
MODELS_CACHE_FILE = CONFIG_DIR / "models_cache.json"
PLUGINS_DIR = CONFIG_DIR / "plugins"
MODELS_DIR = APP_DIR / "models"


def set_models_dir(path: str | Path) -> None:
    """Change the global models directory at runtime."""
    global MODELS_DIR
    MODELS_DIR = Path(path)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_WORKSPACE = DATA_DIR / "workspace"

logger = logging.getLogger(__name__)


_LEGACY_CONFIG_FILES = (
    "app_state.json",
    "cloud_credentials.json",
    "mcp_servers.json",
    "benchmarks.json",
    "agent_benchmarks.json",
    "regression_reports.json",
    "regression_golden.json",
)


def _legacy_appname_dirs() -> list[Path]:
    """Candidate per-user directories from the old ``ShaheenCodeingAgent`` name.

    The app was renamed to ``AI-Agent``; settings/data previously lived under a
    per-user folder named ``ShaheenCodeingAgent``. Return every plausible old
    location (config + data) so they can be migrated once into the new
    ``AI-Agent`` directory. Detection uses the literal old name, not the
    current ``APP_NAME``, so it still resolves after the rename.
    """
    import getpass

    dirs: list[Path] = []
    if sys.platform == "win32":
        for env in ("APPDATA", "LOCALAPPDATA"):
            base = os.environ.get(env)
            if base:
                dirs.append(Path(base) / "ShaheenCodeingAgent")
    elif sys.platform == "darwin":
        home = os.environ.get("HOME") or (f"/Users/{getpass.getuser()}")
        dirs.append(Path(home) / "Library" / "Application Support" / "ShaheenCodeingAgent")
    else:
        home = os.environ.get("HOME")
        if home:
            for base in (
                os.environ.get("XDG_CONFIG_HOME"),
                os.environ.get("XDG_DATA_HOME"),
                None,
            ):
                if base:
                    dirs.append(Path(base) / "ShaheenCodeingAgent")
                else:
                    dirs.append(Path(home) / ".config" / "ShaheenCodeingAgent")
                    dirs.append(Path(home) / ".local" / "share" / "ShaheenCodeingAgent")
    return dirs


def _migrate_legacy_appname() -> None:
    """One-time copy of settings/data from the old app-name folder.

    The app was renamed ``ShaheenCodeingAgent`` -> ``AI-Agent``. Config and
    data now share ``AppData\\Roaming\\AI-Agent``. Copy any files/subfolders
    from the old per-user ``ShaheenCodeingAgent`` directory into the new
    ``AI-Agent`` directory. The copy is non-destructive: files already present
    in the new location are never overwritten, so re-running is a harmless
    no-op. Per-folder metadata (e.g. large ``models``) is moved rather than
    copied when the source is on the same volume, to avoid doubling disk use.
    """
    target = CONFIG_DIR  # config and data now share this Roaming location
    if target == APP_DIR:
        return
    for old_dir in _legacy_appname_dirs():
        if old_dir == target or not old_dir.is_dir():
            continue
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        for item in sorted(old_dir.iterdir()):
            dst = target / item.name
            if dst.exists():
                continue
            try:
                # Move on the same filesystem (cheap, frees the old copy);
                # fall back to copy across volumes.
                shutil.move(str(item), str(dst))
            except OSError:
                try:
                    if item.is_dir():
                        shutil.copytree(str(item), str(dst))
                    else:
                        shutil.copy2(str(item), str(dst))
                except OSError:
                    pass


def _migrate_legacy_config() -> None:
    """Copy settings from the old app-directory location into CONFIG_DIR.

    Earlier versions kept app_state.json, cloud_credentials.json,
    mcp_servers.json and benchmarks.json next to the source/install
    directory. On first launch with the new per-user config directory,
    copy any existing files over so no settings are lost. Files already
    present in CONFIG_DIR are never overwritten.
    """
    if CONFIG_DIR == APP_DIR:
        return
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    for name in _LEGACY_CONFIG_FILES:
        new_path = CONFIG_DIR / name
        old_path = APP_DIR / name
        if old_path.is_file() and not new_path.exists():
            try:
                shutil.copy2(old_path, new_path)
            except OSError:
                pass


def _migrate_legacy_data() -> None:
    """Move the default models/workspace folders into the per-user data dir.

    Only the app's own content is moved: GGUF model files (relative paths
    preserved) and a non-placeholder workspace folder. Unrelated files next to
    them in the app directory are left untouched. Saved absolute model and
    workspace paths in app_state.json are rewritten to the new location so the
    app keeps finding the files.
    """
    if DATA_DIR == APP_DIR:
        return
    moved_any = False

    # Workspace: move the whole folder when it holds real content.
    old_ws = APP_DIR / "workspace"
    new_ws = DATA_DIR / "workspace"
    if old_ws.is_dir() and not new_ws.exists():
        entries = [p for p in old_ws.iterdir() if p.name != ".gitkeep"]
        if entries:
            try:
                new_ws.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(old_ws), str(new_ws))
                moved_any = True
            except OSError:
                pass

    # Models: move GGUF files (skip non-model content and existing targets).
    # Skip when the default models location *is* the project-root folder
    # (APP_DIR / "models") — in that configuration the user wants models to
    # stay inside the project, so the legacy relocation into DATA_DIR must
    # not pull them out on first launch.
    old_models = APP_DIR / "models"
    if old_models.is_dir() and MODELS_DIR != old_models:
        for src in sorted(old_models.rglob("*.gguf")):
            dst = DATA_DIR / "models" / src.relative_to(old_models)
            if dst.exists():
                continue
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                moved_any = True
            except OSError:
                pass

    if moved_any:
        _rewrite_state_paths()


def _rewrite_state_paths() -> None:
    """Point saved model/workspace paths at the new data directory."""
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.debug("Skipping state-path rewrite, cannot read state: %s", exc)
        return
    if not isinstance(data, dict):
        return
    old_prefixes = {
        str(APP_DIR / "models"): str(DATA_DIR / "models"),
        str(APP_DIR / "workspace"): str(DATA_DIR / "workspace"),
    }

    def remap(value: Any) -> Any:
        if isinstance(value, str):
            for old, new in old_prefixes.items():
                if value == old or value.startswith(old + os.sep) or value.startswith(old + "/"):
                    return new + value[len(old):]
            return value
        if isinstance(value, list):
            return [remap(v) for v in value]
        if isinstance(value, dict):
            return {k: remap(v) for k, v in value.items()}
        return value

    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(
            json.dumps(remap(data), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _gear_icon(size: int = 24, color: str = "#a8b0bd") -> QIcon:
    """Draw a simple gear icon; there is no bundled asset or standard Qt gear."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    center = size / 2.0
    radius = size * 0.33
    pen = QPen(QColor(color), max(1.5, size * 0.09))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(QBrush(QColor(color)))
    tooth_w = size * 0.17
    tooth_h = size * 0.11
    teeth = 8
    for i in range(teeth):
        painter.save()
        painter.translate(center, center)
        painter.rotate(i * (360.0 / teeth))
        painter.drawRect(QRectF(-tooth_w / 2.0, -radius - tooth_h, tooth_w, tooth_h))
        painter.restore()
    painter.drawEllipse(QPointF(center, center), radius, radius)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    painter.drawEllipse(QPointF(center, center), radius * 0.55, radius * 0.55)
    painter.end()
    return QIcon(pixmap)


def _validate_chat_history(data: Any) -> list[dict[str, str]]:
    """Extract and validate conversation history from an imported file.

    Accepts the chat-session format produced by ``_export_conversation`` as
    well as plain config exports that carry a ``history`` list. Entries that
    are not well-formed user/assistant messages are dropped, so a hostile or
    corrupt file can never inject arbitrary roles into the UI.
    """
    if not isinstance(data, dict):
        return []
    raw = data.get("history")
    if not isinstance(raw, list):
        return []
    history: list[dict[str, str]] = []
    for msg in raw:
        if (
            isinstance(msg, dict)
            and msg.get("role") in ("user", "assistant")
            and isinstance(msg.get("content"), str)
        ):
            history.append({"role": msg["role"], "content": msg["content"]})
    return history


class AgentWorker(QObject):
    step = Signal(str)
    tool_step = Signal(str, str, str)  # (tool_name, arguments_repr, result_text)
    tool_attempt = Signal(str, str, str, bool, int)  # (tool_name, args_repr, result, ok, attempt_index)
    token_stream = Signal(str)  # incremental model output token
    completed = Signal(str)
    failed = Signal(str)
    mcp_status = Signal(str)
    change_pending = Signal(str)  # diff text for the user to review
    model_load_started = Signal(str)  # human-readable summary of the model being loaded
    plan_requested = Signal(str)  # plan text for the user to approve
    decomposition_requested = Signal(str)  # decomposition text for the user to approve

    def __init__(self) -> None:
        super().__init__()
        self._model: Any | None = None
        self._model_key: tuple[str, int, int] | None = None
        self._cancel = False
        self._mcp_client: MCPClient | None = None
        self._skills_manager: SkillsManager | None = None
        self._plugin_manager: PluginManager | None = None
        self._plugins_initialized = False
        self._mcp_initialized = False
        self._mcp_loop: asyncio.AbstractEventLoop | None = None
        self._mcp_loop_thread: threading.Thread | None = None
        self._approve_requested = threading.Event()
        self._approve_result = False
        self._plan_requested = threading.Event()
        self._plan_result = False
        self._decompose_requested = threading.Event()
        self._decompose_result = False

    def _reset_cancel(self) -> None:
        self._cancel = False

    @Slot()
    def cancel(self) -> None:
        self._cancel = True

    def _is_cancelled(self) -> bool:
        return self._cancel

    @Slot(bool)
    def resolve_change(self, approved: bool) -> None:
        """Main-thread callback: record the user's decision and unblock the agent."""
        self._approve_result = approved
        self._approve_requested.set()

    @Slot(bool)
    def resolve_plan(self, approved: bool) -> None:
        """Main-thread callback: record the user's decision on the plan."""
        self._plan_result = approved
        self._plan_requested.set()

    @Slot(bool)
    def resolve_decomposition(self, approved: bool) -> None:
        """Main-thread callback: record the user's decision on the decomposition."""
        self._decompose_result = approved
        self._decompose_requested.set()

    def _request_approval(self, diff_text: str) -> bool:
        """Blocking approval request run on the worker thread."""
        self._approve_requested.clear()
        self._approve_result = False
        self.change_pending.emit(diff_text)
        while not self._approve_requested.wait(0.2):
            if self._cancel:
                return False
        return self._approve_result

    def _request_plan_approval(self, plan_text: str) -> bool:
        """Blocking plan approval request run on the worker thread."""
        self._plan_requested.clear()
        self._plan_result = False
        self.plan_requested.emit(plan_text)
        while not self._plan_requested.wait(0.2):
            if self._cancel:
                return False
        return self._plan_result

    def _request_decomposition_approval(self, decomp_text: str) -> bool:
        """Blocking decomposition approval request run on the worker thread."""
        self._decompose_requested.clear()
        self._decompose_result = False
        self.decomposition_requested.emit(decomp_text)
        while not self._decompose_requested.wait(0.2):
            if self._cancel:
                return False
        return self._decompose_result

    @staticmethod
    def _describe_model(model_path: str, gpu_layers: int) -> str:
        """Build a short model summary including layer count for the load dialog."""
        try:
            from src.gguf_meta import read_gguf_info

            info = read_gguf_info(model_path)
        except Exception:
            info = None
        name = Path(model_path).name
        parts = [f"Loading {name}"]
        if info is not None:
            if info.name:
                parts.append(f"({info.name})")
            if info.layers:
                gpu_text = str(gpu_layers) if gpu_layers >= 0 else "all"
                parts.append(f"• {info.layers} layers, GPU: {gpu_text}")
            if info.params:
                parts.append(f"• {info.params} params")
        return " ".join(parts) + "…"

    @Slot()
    def force_reload(self) -> None:
        """Drop the cached model so the next task reloads from disk."""
        self._model = None
        self._model_key = None

    def _initialize_plugins(self) -> None:
        """Load plugin tools from the per-user plugins directory once."""
        if self._plugins_initialized:
            return
        self._plugins_initialized = True
        try:
            self._plugin_manager = PluginManager(PLUGINS_DIR)
        except Exception:
            self._plugin_manager = None

    def _initialize_mcp_and_skills(self) -> None:
        """Initialize MCP client and skills manager."""
        if self._mcp_initialized:
            return

        if MCP_AVAILABLE:
            try:
                self._skills_manager = SkillsManager(APP_DIR / ".opencode" / "skills")
                self._skills_manager.load_skills()

                async def init_mcp():
                    self._mcp_client = await create_mcp_client(MCP_CONFIG_FILE)
                    connected = sum(
                        1 for v in self._mcp_client.sessions.values() if v is not None
                    )
                    if connected > 0:
                        self.mcp_status.emit(f"MCP: {connected} server(s) connected")
                    else:
                        self.mcp_status.emit("MCP: No servers configured")

                # Use a persistent event loop so MCP sessions stay alive for
                # later tool calls. asyncio.run() would close the loop and
                # orphan the connected sessions, and a loop that only ran
                # run_until_complete() once would never pump callbacks queued
                # by run_coroutine_threadsafe() from the worker thread. So run
                # the loop forever on a dedicated background thread.
                #
                # Force a SelectorEventLoop: the mcp 2.0.0 stdio transport
                # intermittently hangs inside the Windows Proactor subprocess
                # machinery (a native-level block that asyncio.wait_for cannot
                # interrupt). On a Selector loop the transport falls back to its
                # Popen-backed, thread-driven path, which is reliable here.
                self._mcp_loop = asyncio.SelectorEventLoop()
                self._mcp_loop_thread = threading.Thread(
                    target=self._mcp_loop.run_forever,
                    name="mcp-loop",
                    daemon=True,
                )
                self._mcp_loop_thread.start()
                try:
                    init_future = asyncio.run_coroutine_threadsafe(
                        init_mcp(), self._mcp_loop
                    )
                    init_future.result(timeout=30)
                except Exception:
                    try:
                        self._mcp_loop.call_soon_threadsafe(self._mcp_loop.stop)
                        self._mcp_loop_thread.join(timeout=2)
                        self._mcp_loop.close()
                    except Exception:
                        pass
                    self._mcp_loop = None
                    self._mcp_loop_thread = None
                    raise
            except Exception as exc:
                self.mcp_status.emit(f"MCP init failed: {exc}")

        self._mcp_initialized = True

    @Slot()
    def check_mcp_health(self) -> None:
        """Ping connected MCP servers and emit a health status line.

        A server that fails its ping is reconnected automatically (self-heal)
        before being reported. Runs the pings on the MCP loop without blocking
        the UI for long.
        """
        if not self._mcp_initialized or self._mcp_client is None:
            return
        if self._mcp_loop is None or self._mcp_loop.is_closed():
            return

        client = self._mcp_client

        async def ping_all() -> str:
            lines: list[str] = []
            for name in list(client._server_configs):
                ms = await client.ping_server(name)
                if ms is None and client._server_configs.get(name):
                    # Auto-heal: reconnect then re-ping once.
                    try:
                        if await client.reconnect_server(name):
                            ms = await client.ping_server(name)
                    except Exception:
                        ms = None
                lines.append(
                    f"{name}: {ms:.0f}ms" if ms is not None else f"{name}: down"
                )
            return " | ".join(lines)

        try:
            future = asyncio.run_coroutine_threadsafe(ping_all(), self._mcp_loop)
            text = future.result(timeout=5)
        except Exception:
            return
        if text:
            self.mcp_status.emit(f"MCP health: {text}")

    def shutdown(self) -> None:
        """Stop the MCP event loop and disconnect all servers. Idempotent."""
        if self._mcp_loop is not None:
            try:
                if self._mcp_client is not None:
                    asyncio.run_coroutine_threadsafe(
                        self._mcp_client.disconnect_all(), self._mcp_loop
                    ).result(timeout=5)
            except Exception:
                pass
            try:
                self._mcp_loop.call_soon_threadsafe(self._mcp_loop.stop)
                if self._mcp_loop_thread is not None:
                    self._mcp_loop_thread.join(timeout=2)
                self._mcp_loop.close()
            except Exception:
                pass
            self._mcp_loop = None
            self._mcp_loop_thread = None

    @Slot(dict)
    def run_task(self, request: dict) -> None:
        try:
            self._reset_cancel()
            self._initialize_plugins()
            self._initialize_mcp_and_skills()

            if request.get("provider") == CLOUD_PROVIDER:
                self._model = CloudChatModel(
                    api_key=str(request.get("api_key") or ""),
                    base_url=str(request.get("base_url") or ""),
                    model=str(request.get("cloud_model") or ""),
                    should_cancel=self._is_cancelled,
                )
                self._model_key = None
                self.model_load_started.emit(
                    f"Cloud model: {self._model.name} via {self._model.endpoint}"
                )
                self.step.emit("Cloud model ready.")
            else:
                model_path = str(Path(request["model_path"]).expanduser().resolve())
                model_key = (model_path, request["context_size"], request["gpu_layers"])
                if self._model is None or self._model_key != model_key:
                    self.step.emit("Loading local model…")
                    summary = self._describe_model(model_path, request["gpu_layers"])
                    self.model_load_started.emit(summary)
                    from llama_cpp import Llama

                    self._model = Llama(
                        model_path=model_path,
                        n_ctx=request["context_size"],
                        n_gpu_layers=request["gpu_layers"],
                        verbose=False,
                    )
                    self._model_key = model_key
                    self.step.emit("Model loaded.")

            agent = LocalCodingAgent(
                self._model,
                request["workspace"],
                request["max_steps"],
                request["temperature"],
                mcp_client=self._mcp_client,
                skills_manager=self._skills_manager,
                change_approver=self._request_approval,
                planning_mode=request.get("planning_mode", False),
                self_correct=request.get("self_correct", True),
                max_retries=request.get("max_retries", 2),
                context_window=request["context_size"],
                chain_of_thought=request.get("chain_of_thought", False),
                audit_log=str(Path(request["workspace"]) / ".agent-audit.jsonl"),
                policy=PolicyEngine(
                    config_path=Path(request["workspace"]) / ".agent-policy.json"
                ),
                file_index=request.get("file_index"),
                plugin_manager=self._plugin_manager,
            )

            def _on_tool_step(text: str) -> None:
                self.step.emit(text)
                self.tool_step.emit(text, "", "")

            def _on_token(token: str) -> None:
                self.token_stream.emit(token)

            def _on_tool_attempt(
                tool_name: str, args: Any, result: Any, attempt_index: int
            ) -> None:
                args_repr = (
                    json.dumps(args, ensure_ascii=False)
                    if isinstance(args, dict)
                    else str(args)
                )
                self.tool_attempt.emit(
                    tool_name, args_repr, result.output, result.ok, attempt_index
                )

            answer = agent.run(
                request["prompt"],
                history=request["history"],
                on_step=_on_tool_step,
                on_token=_on_token,
                should_cancel=self._is_cancelled,
                on_plan=self._request_plan_approval,
                on_decompose=self._request_decomposition_approval,
                on_tool_attempt=_on_tool_attempt,
            )
            if self._cancel:
                self.step.emit("Task cancelled.")
                self.completed.emit(CANCEL_SENTINEL)
            else:
                last_error = getattr(self._model, "last_error", None)
                if not answer and last_error is not None:
                    raise last_error
                self.completed.emit(answer)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class BenchmarkWorker(QObject):
    """Runs the model benchmark on a background thread."""

    step = Signal(str)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        model_path: str,
        context_size: int,
        gpu_layers: int,
    ) -> None:
        super().__init__()
        self._model_path = model_path
        self._context_size = context_size
        self._gpu_layers = gpu_layers

    def run(self) -> None:
        try:
            report = run_benchmark(
                self._model_path,
                context_size=self._context_size,
                gpu_layers=self._gpu_layers,
                progress=self.step.emit,
            )
            self.finished.emit(report)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class AgentBenchWorker(QObject):
    """Runs the standardized agent-benchmark suite on a background thread.

    Loads the selected GGUF model once, then runs the coding-task suite in an
    isolated temp workspace — each task constructs its own ``LocalCodingAgent``
    over the shared model so tool calls stay scoped to the task directory.
    """

    step = Signal(str)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        model_path: str,
        context_size: int,
        gpu_layers: int,
    ) -> None:
        super().__init__()
        self._model_path = model_path
        self._context_size = context_size
        self._gpu_layers = gpu_layers
        self._llm: Any = None

    def run(self) -> None:
        try:
            from llama_cpp import Llama

            self.step.emit("Loading model…")
            self._llm = Llama(
                model_path=self._model_path,
                n_ctx=int(self._context_size),
                n_gpu_layers=int(self._gpu_layers),
                verbose=False,
            )

            def _solve(prompt: str, workspace) -> None:
                agent = LocalCodingAgent(
                    self._llm,
                    workspace,
                    max_steps=10,
                    temperature=0.0,
                    self_correct=True,
                    max_retries=2,
                )
                agent.run(prompt)

            self.step.emit("Running benchmark tasks…")
            summary = run_suite(default_suite(), _solve, progress=self.step.emit)
            self.finished.emit(summary)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class RegressionWorker(QObject):
    """Records or replays a model-output regression baseline on a background thread.

    ``mode`` is ``"record"`` (run the fixed case set and save the golden file)
    or ``"replay"`` (compare current output to an existing golden file).
    """

    step = Signal(str)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        mode: str,
        model_path: str,
        context_size: int,
        gpu_layers: int,
        record_path: str | Path,
        match_mode: str,
        threshold: float,
    ) -> None:
        super().__init__()
        self._mode = mode
        self._model_path = model_path
        self._context_size = context_size
        self._gpu_layers = gpu_layers
        self._record_path = Path(record_path)
        self._match_mode = match_mode
        self._threshold = threshold
        self._llm: Any = None

    def run(self) -> None:
        try:
            from llama_cpp import Llama

            if self._mode == "replay" and not self._record_path.exists():
                raise FileNotFoundError(
                    f"No recorded baseline at {self._record_path}. Record one first."
                )

            self.step.emit("Loading model…")
            self._llm = Llama(
                model_path=self._model_path,
                n_ctx=int(self._context_size),
                n_gpu_layers=int(self._gpu_layers),
                verbose=False,
            )

            if self._mode == "record":
                records = record_outputs(
                    self._llm,
                    default_cases(),
                    progress=self.step.emit,
                )
                save_recorded(self._record_path, records)
                self.finished.emit(
                    {
                        "mode": "record",
                        "record_path": str(self._record_path),
                        "total": len(records),
                    }
                )
            else:
                records = load_recorded(self._record_path)
                self.step.emit("Replaying recorded cases…")
                report = replay_outputs(
                    self._llm,
                    records,
                    mode=self._match_mode,
                    threshold=self._threshold,
                    progress=self.step.emit,
                )
                report["model_path"] = self._model_path
                report["record_path"] = str(self._record_path)
                self.finished.emit({"mode": "replay", "report": report})
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class CreatePrWorker(QObject):
    """Creates a GitHub pull request on a background thread."""

    finished = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        owner: str,
        repo: str,
        title: str,
        body: str,
        head: str,
        base: str,
    ) -> None:
        super().__init__()
        self._args = (owner, repo, title, body, head, base)

    def run(self) -> None:
        try:
            result = create_pull_request(*self._args)
            self.finished.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class FileIndexWorker(QObject):
    """Builds and keeps fresh the workspace file index on a background thread.

    ``set_workspace`` does a full rebuild when the workspace changes and an
    incremental refresh when it stays the same; ``refresh`` picks up new,
    changed, and removed files without a full walk. The resulting ``FileIndex``
    is thread-safe and shared with the agent's tools so their first search or
    listing does not block on a filesystem scan.
    """

    status = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._index: FileIndex | None = None

    @property
    def index(self) -> FileIndex | None:
        return self._index

    @Slot(str)
    def set_workspace(self, workspace: str) -> None:
        root = Path(workspace).expanduser().resolve()
        if self._index is not None and self._index.root == root:
            self._refresh()
            return
        self._index = FileIndex(root)
        try:
            count = self._index.build()
            self.status.emit(f"Indexed {count} files in {root.name}")
        except Exception as exc:
            self._index = None
            self.status.emit(f"Index failed: {exc}")

    @Slot()
    def refresh(self) -> None:
        if self._index is None:
            return
        self._refresh()

    def _refresh(self) -> None:
        index = self._index
        if index is None:
            return
        try:
            changed = index.refresh()
            if changed:
                self.status.emit(f"Index refreshed ({changed} file(s) changed)")
        except Exception as exc:
            logger.debug("File index refresh failed: %s", exc)


class HubWorker(QObject):
    search_finished = Signal(list)
    search_progress = Signal(str)
    search_cancelled = Signal()
    download_finished = Signal(str)
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._cancel = False

    def _reset_cancel(self) -> None:
        self._cancel = False

    @Slot()
    def cancel(self) -> None:
        self._cancel = True

    def _is_cancelled(self) -> bool:
        return self._cancel

    @Slot(str, str, str)
    def search(self, query: str, token: str, endpoint: str) -> None:
        self._reset_cancel()
        try:
            records = search_gguf_files(
                query,
                token or None,
                should_cancel=self._is_cancelled,
                on_progress=self.search_progress.emit,
                endpoint=endpoint or None,
            )
            if self._cancel:
                self.search_cancelled.emit()
            else:
                self.search_finished.emit(records)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")

    @Slot(object, str, str, str)
    def download(self, record: GgufFile, target: str, token: str, endpoint: str) -> None:
        try:
            self.download_finished.emit(
                str(download_gguf_file(record, target, token or None, endpoint or None))
            )
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class GgufModelsTab(QWidget):
    """Search and download GGUF models from Hugging Face (a Settings tab)."""

    search_requested = Signal(str, str, str)
    download_requested = Signal(object, str, str, str)
    model_downloaded = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._busy = False
        self._downloading = False
        self._build_ui()
        self._start_worker()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Search public GGUF models on Hugging Face. "
            "Choose an instruction‑tuned coding model and a quantization that fits your RAM "
            "(Q4_K_M is a good default for 16 GB). "
            "Use the **HF token** field for gated/private repositories."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        search_row = QHBoxLayout()
        self.query = QLineEdit("coder instruct")
        self.query.setPlaceholderText("e.g. TheBloke/CodeLlama-13B-GGUF or `coder instruct`")
        self.query.returnPressed.connect(self.start_search)
        search_row.addWidget(self.query, 1)
        self.search_button = QPushButton("Search Hugging Face")
        self.search_button.setObjectName("primary")
        self.search_button.clicked.connect(self.start_search)
        search_row.addWidget(self.search_button)
        self.stop_search_button = QPushButton("Stop")
        self.stop_search_button.setObjectName("danger")
        self.stop_search_button.setEnabled(False)
        self.stop_search_button.clicked.connect(self.stop_search)
        search_row.addWidget(self.stop_search_button)
        layout.addLayout(search_row)

        token_row = QHBoxLayout()
        token_row.addWidget(QLabel("HF token (required for gated/private models)"))
        self.token = QLineEdit()
        self.token.setEchoMode(QLineEdit.EchoMode.Password)
        self.token.setPlaceholderText("hf_... (leave blank for public models only)")
        token_row.addWidget(self.token, 1)
        layout.addLayout(token_row)

        endpoint_row = QHBoxLayout()
        endpoint_row.addWidget(QLabel("HF endpoint (optional mirror)"))
        self.endpoint = QLineEdit()
        self.endpoint.setPlaceholderText(
            "e.g. https://hf-mirror.com — blank = auto (uses a mirror if cdn-lfs is blocked)"
        )
        self.endpoint.setToolTip(
            "Override the Hugging Face base URL. Leave blank to auto-detect: if the "
            "default file CDN (cdn-lfs.huggingface.co) is unreachable, downloads fall "
            "back to the hf-mirror.com mirror automatically."
        )
        endpoint_row.addWidget(self.endpoint, 1)
        layout.addLayout(endpoint_row)

        self.results = QListWidget()
        self.results.itemSelectionChanged.connect(self._selection_changed)
        self.results.itemDoubleClicked.connect(lambda _: self.start_download())
        layout.addWidget(self.results, 1)

        self.details = QLabel(
            "Enter a model name or repository name (e.g. `TheBloke/CodeLlama-13B-GGUF`). "
            "Results are sorted by repository popularity. "
            "Enter your Hugging Face token above for gated/private models."
        )
        self.details.setWordWrap(True)
        self.details.setObjectName("info")
        layout.addWidget(self.details)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)

        buttons = QHBoxLayout()
        open_hub = QPushButton("Open GGUF catalog")
        open_hub.clicked.connect(
            lambda: webbrowser.open("https://huggingface.co/models?library=gguf")
        )
        buttons.addWidget(open_hub)
        buttons.addStretch()
        self.download_button = QPushButton("Download selected")
        self.download_button.setObjectName("primary")
        self.download_button.setEnabled(False)
        self.download_button.clicked.connect(self.start_download)
        buttons.addWidget(self.download_button)
        layout.addLayout(buttons)

    def _start_worker(self) -> None:
        self.worker_thread = QThread(self)
        self.worker = HubWorker()
        self.worker.moveToThread(self.worker_thread)
        self.search_requested.connect(self.worker.search)
        self.download_requested.connect(self.worker.download)
        self.worker.search_finished.connect(self.show_results)
        self.worker.search_progress.connect(self.on_search_progress)
        self.worker.search_cancelled.connect(self.on_search_cancelled)
        self.worker.download_finished.connect(self.download_complete)
        self.worker.failed.connect(self.operation_failed)
        self.worker_thread.start()

    def _current_endpoint(self) -> str:
        """The effective Hub endpoint: explicit override or an auto-detected one."""
        explicit = self.endpoint.text().strip()
        if explicit:
            return explicit
        return resolve_endpoint()

    @Slot()
    def start_search(self) -> None:
        if self._busy:
            return
        self.results.clear()
        self.details.setText("Searching Hugging Face…")
        self._set_busy(True)
        self.search_requested.emit(
            self.query.text().strip(),
            self.token.text().strip(),
            self._current_endpoint(),
        )

    @Slot(list)
    def show_results(self, records: list[GgufFile]) -> None:
        for record in records:
            quant = Path(record.filename).name
            text = f"{record.repo_id}  •  {quant}  •  {record.display_size}"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, record)
            item.setToolTip(record.filename)
            self.results.addItem(item)
        self.details.setText(
            f"Found {len(records)} GGUF file(s). Select one to download."
            if records
            else "No GGUF files found. Try a broader search."
        )
        self._set_busy(False)

    @Slot(str)
    def on_search_progress(self, text: str) -> None:
        self.details.setText(text)

    @Slot()
    def on_search_cancelled(self) -> None:
        count = self.results.count()
        msg = (
            f"Search stopped. {count} file(s) listed — download from the selection above."
            if count
            else "Search stopped. Try again or refine the query."
        )
        self.details.setText(msg)
        self._set_busy(False)

    @Slot()
    def stop_search(self) -> None:
        if not self.stop_search_button.isEnabled():
            return
        self.stop_search_button.setEnabled(False)
        self.details.setText("Stopping search…")
        self.worker.cancel()
        # Drop pending results if the worker still emits a normal finish after cancel.
        self._set_busy(False)

    @Slot()
    def _selection_changed(self) -> None:
        item = self.results.currentItem()
        self.download_button.setEnabled(item is not None and not self._busy)
        if item:
            record: GgufFile = item.data(Qt.ItemDataRole.UserRole)
            downloads = (
                f"{record.downloads:,}" if record.downloads is not None else "Unknown"
            )
            self.details.setText(
                f"Repository: {record.repo_id}\nFile: {record.filename}\n"
                f"Size: {record.display_size}  •  Repository downloads: {downloads}"
            )

    @Slot()
    def start_download(self) -> None:
        item = self.results.currentItem()
        if item is None or self._busy:
            return
        record: GgufFile = item.data(Qt.ItemDataRole.UserRole)
        size_text = record.display_size
        choice = QMessageBox.question(
            self,
            "Download GGUF model",
            f"Download {Path(record.filename).name}?\n\nRepository: {record.repo_id}\n"
            f"Size: {size_text}\nDestination: {MODELS_DIR}\n\nLarge models may take a long time.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if choice != QMessageBox.StandardButton.Yes:
            return
        self._downloading = True
        self.details.setText(
            f"Downloading {record.filename}… Existing Hub data will be reused."
        )
        self._set_busy(True)
        self.download_requested.emit(
            record,
            str(MODELS_DIR),
            self.token.text().strip(),
            self._current_endpoint(),
        )

    @Slot(str)
    def download_complete(self, path: str) -> None:
        self._downloading = False
        self._set_busy(False)
        self.details.setText(f"Download complete:\n{path}")
        self.model_downloaded.emit(path)
        QMessageBox.information(self, "Download complete", f"Model saved to:\n{path}")

    @Slot(str)
    def operation_failed(self, error: str) -> None:
        self._downloading = False
        self._set_busy(False)
        self.details.setText(f"Operation failed: {error}")
        # Categorise the error for a clearer user message
        low = error.lower()
        if "write" in low or "attributeerror" in low:
            msg = (
                "A file write error occurred. This usually means:\n"
                "• The destination folder is read‑only or doesn't exist.\n"
                "• Another process is using the models folder.\n"
                "• You have insufficient permissions.\n\n"
                "Check that `MODELS_DIR` (in `src/settings.py`) is writable and "
                "no other app is locking it."
            )
        elif "timeout" in low:
            msg = (
                "The download timed out. This can happen if:\n"
                "• Your internet connection is slow or unstable.\n"
                "• The model repository is very large.\n"
                "• A firewall is blocking the transfer.\n\n"
                "Try again later or use a smaller model."
            )
        elif "401" in low or "auth" in low or "token" in low:
            msg = (
                "Authentication failed (401). This usually means:\n"
                "• The Hugging Face token is missing or expired.\n"
                "• You are trying to download a gated/private repo without a token.\n\n"
                "Enter a valid Hugging Face API token in the **Token** field "
                "under Settings → GGUF Models to proceed."
            )
        else:
            msg = (
                f"Download failed: {error}\n\n"
                "Check your internet connection and try again. "
                "See the details above for common causes."
            )
        QMessageBox.critical(
            self,
            "Hugging Face error",
            msg,
        )

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.progress.setRange(0, 0) if busy else self.progress.setRange(0, 1)
        if not busy:
            self.progress.setValue(0)
        self.search_button.setDisabled(busy)
        self.query.setDisabled(busy)
        self.stop_search_button.setEnabled(busy)
        self.download_button.setEnabled(
            not busy and self.results.currentItem() is not None
        )

    def shutdown(self) -> None:
        """Stop the Hub worker thread (called when the main window closes)."""
        if self._busy:
            self.worker.cancel()
        self.worker_thread.quit()
        self.worker_thread.wait(3000)


class _Spinner(QWidget):
    """A small animated arc spinner, shown while provider models are fetched."""

    def __init__(
        self, color: str = "#79b8ff", size: int = 14, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._color = QColor(color)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._tick)
        self.setFixedSize(size, size)
        self.setVisible(False)

    def set_color(self, color: str) -> None:
        self._color = QColor(color)
        self.update()

    def start(self) -> None:
        self._angle = 0
        self.setVisible(True)
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()
        self.setVisible(False)

    def _tick(self) -> None:
        self._angle = (self._angle + 30) % 360
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(self._color, 2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        rect = QRectF(2.5, 2.5, self.width() - 5.0, self.height() - 5.0)
        # A 100-degree arc sweeping with the rotation angle (Qt uses 1/16 deg).
        painter.drawArc(rect, -self._angle * 16, 100 * 16)
        painter.end()


def _is_timeout_error(exc: Exception) -> bool:
    """True when a fetch failure is a timeout (worth one retry)."""
    try:
        import httpx

        if isinstance(exc, httpx.TimeoutException):
            return True
    except Exception:
        pass
    return "timeout" in str(exc).lower()


class _ModelsDetectWorker(QThread):
    """Fetch an OpenAI-compatible endpoint's advertised models off the UI thread.

    A timeout (but not an auth/not-found error) is retried once — slow or
    cold endpoints often answer on the second attempt — with the full timeout
    per attempt.
    """

    done = Signal(str, str, list)  # (base_url, error or "", sorted model IDs)

    def __init__(self, base_url: str, api_key: str, timeout: float = 30.0) -> None:
        super().__init__()
        self._base_url = base_url
        self._api_key = api_key
        self._timeout = timeout

    def run(self) -> None:
        try:
            ids = fetch_models(self._base_url, self._api_key, timeout=self._timeout)
            self.done.emit(self._base_url, "", sorted(ids))
        except Exception as exc:
            # Retry once on timeout; auth/404 errors won't change on retry.
            if not _is_timeout_error(exc) or self.isInterruptionRequested():
                self.done.emit(self._base_url, str(exc), [])
                return
            try:
                ids = fetch_models(
                    self._base_url, self._api_key, timeout=self._timeout
                )
                self.done.emit(self._base_url, "", sorted(ids))
            except Exception as retry_exc:
                self.done.emit(
                    self._base_url, f"{retry_exc} (retried once)", []
                )


class ProviderEditDialog(QDialog):
    """Dialog to add a custom OpenAI-compatible provider profile."""

    def __init__(
        self,
        parent: QWidget | None = None,
        existing: list[str] | None = None,
        api_key: str = "",
        name: str = "",
        base_url: str = "",
        model: str = "",
        models_cache: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(parent)
        editing = bool(name)
        self.setWindowTitle("Edit provider" if editing else "Add provider")
        self.setMinimumWidth(440)
        self._existing = set(existing or [])
        self._models_cache = dict(models_cache or {})
        form = QFormLayout(self)
        form.setSpacing(10)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. My deployment")
        self.name_edit.setText(name)
        form.addRow("Name", self.name_edit)
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("API key (optional for local endpoints)")
        self.api_key_edit.setText(api_key)
        form.addRow("API Key", self.api_key_edit)
        self.base_url_edit = QLineEdit()
        self.base_url_edit.setPlaceholderText("https://api.example.com/v1")
        self.base_url_edit.setText(base_url)
        form.addRow("Base URL", self.base_url_edit)
        # The model is typed by hand here, but the combo is prefilled with the
        # provider's cached fetched model list when its base URL is known;
        # typing a known URL fills it in too. The "Detect" button fetches the
        # endpoint's model list now (it can be slow) and saves it with the
        # provider, so selecting it on the main page is instant afterwards.
        self.model_box = QComboBox()
        self.model_box.setEditable(True)
        self.model_box.setPlaceholderText("default model (optional)")
        if base_url:
            self._prefill_models(base_url)
        self.model_box.setCurrentText(model)
        self._detected_models: list[str] = []
        self._detect_worker: _ModelsDetectWorker | None = None
        model_widget = QWidget()
        model_layout = QHBoxLayout(model_widget)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_layout.addWidget(self.model_box, 1)
        self.detect_spinner = _Spinner()
        self.detect_spinner.setVisible(False)
        model_layout.addWidget(self.detect_spinner)
        self.detect_button = QPushButton("Detect")
        self.detect_button.setToolTip(
            "Fetch this endpoint's model list now and save it with the "
            "provider, so selecting it later is instant."
        )
        self.detect_button.clicked.connect(self._detect_models)
        model_layout.addWidget(self.detect_button)
        form.addRow("Model", model_widget)
        self.model_status = QLabel("")
        self.model_status.setWordWrap(True)
        form.addRow("", self.model_status)
        self.base_url_edit.textChanged.connect(self._on_base_url_changed)
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        add = QPushButton("Save" if editing else "Add")
        add.clicked.connect(self._accept)
        buttons.addWidget(cancel)
        buttons.addWidget(add)
        form.addRow("", buttons)
        self._error = QLabel("")
        self._error.setWordWrap(True)
        self._error.setStyleSheet("color: #e5534b;")
        form.addRow("", self._error)

    def _prefill_models(self, base_url: str) -> None:
        """Fill the model combo from the cached fetched list, if available.

        Any text already typed in the combo is preserved (e.g. a saved model
        that is not part of the fetched list).
        """
        normalized = base_url.strip().rstrip("/")
        entry = self._models_cache.get(normalized)
        if not entry or not entry.get("models"):
            return
        keep = self.model_box.currentText()
        self.model_box.blockSignals(True)
        self.model_box.clear()
        self.model_box.addItems(list(entry["models"]))
        self.model_box.blockSignals(False)
        self.model_box.setCurrentText(keep)

    def _on_base_url_changed(self, text: str) -> None:
        """Refill the model combo when a known base URL is entered."""
        self._prefill_models(text)

    def _set_status(self, text: str, error: bool = False) -> None:
        self.model_status.setText(text)
        self.model_status.setStyleSheet(
            "color: #e5534b;" if error else "color: #2da44e;"
        )

    def _detect_models(self) -> None:
        """Fetch the endpoint's model list in the background and prefill the box.

        The endpoint can take a while (Nvidia's /models is notoriously slow),
        so this runs on a worker thread and never blocks the dialog.
        """
        base_url = self.base_url_edit.text().strip().rstrip("/")
        if not base_url:
            self._set_status("Enter a base URL first.", error=True)
            return
        if self._detect_worker is not None and self._detect_worker.isRunning():
            return
        self._set_status("Detecting models…")
        self.detect_button.setEnabled(False)
        self.detect_spinner.start()
        worker = _ModelsDetectWorker(
            base_url, self.api_key_edit.text().strip(), timeout=30.0
        )
        self._detect_worker = worker
        worker.done.connect(self._on_models_detected)
        worker.finished.connect(self._on_detect_finished)
        worker.start()

    def _on_models_detected(self, base_url: str, error: str, model_ids: list[str]) -> None:
        model_ids, used_fallback = fallback_models(base_url, error, model_ids)
        if error and not used_fallback:
            self._set_status(MainWindow._describe_fetch_error(error), error=True)
            return
        if not model_ids:
            self._set_status("The endpoint reported no models.")
            return
        self._detected_models = sorted(set(model_ids))
        keep = self.model_box.currentText()
        self.model_box.blockSignals(True)
        self.model_box.clear()
        self.model_box.addItems(list(self._detected_models))
        self.model_box.blockSignals(False)
        self.model_box.setCurrentText(keep if keep else self._detected_models[0])
        if used_fallback:
            self._set_status(
                "Couldn't reach Nvidia's server — using the built-in Nvidia "
                f"model catalog ({len(model_ids)} models)."
            )
        else:
            self._set_status(
                f"Detected {len(model_ids)} model(s) — pick one or keep typing."
            )

    def _on_detect_finished(self) -> None:
        self.detect_button.setEnabled(True)
        self.detect_spinner.stop()
        self._detect_worker = None

    def _accept(self) -> None:
        name = self.name_edit.text().strip()
        base_url = self.base_url_edit.text().strip()
        if not name:
            self._error.setText("A provider name is required.")
            return
        if name in self._existing:
            self._error.setText(f"A provider named '{name}' already exists.")
            return
        if not base_url:
            self._error.setText("A base URL is required.")
            return
        self.accept()

    def result_data(self) -> dict[str, Any]:
        models = list(self._detected_models)
        if not models:
            # No detection ran: carry over whatever the combo holds (the cached
            # prefilled list, or a single typed model) so the saved profile is
            # still useful for instant selection later.
            models = [
                self.model_box.itemText(i) for i in range(self.model_box.count())
            ]
            models = [m for m in models if m.strip()]
        return {
            "name": self.name_edit.text().strip(),
            "api_key": self.api_key_edit.text().strip(),
            "base_url": self.base_url_edit.text().strip().rstrip("/"),
            "model": self.model_box.currentText().strip(),
            "models": models,
        }


class _FasterModelDialog(QDialog):
    """Pick a faster alternative from the installed GGUF models."""

    def __init__(
        self,
        alternatives: list[dict[str, Any]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.selected_path: str | None = None
        self.setWindowTitle("Choose a faster model")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "These installed models should respond noticeably faster on your "
            "hardware. Pick one to switch to it."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.list = QListWidget()
        for model in alternatives:
            name = model.get("name", "?")
            size = (
                f"{model.get('size_mb', 0) / 1024:.1f} GB"
                if model.get("size_mb")
                else "size ?"
            )
            params = f"{model['params_b']:g}B" if model.get("params_b") else "params ?"
            quant = model.get("quant") or "quant ?"
            item = QListWidgetItem(f"{name}   ({size}, {params}, {quant})")
            item.setData(Qt.ItemDataRole.UserRole, model.get("path", ""))
            self.list.addItem(item)
        self.list.itemDoubleClicked.connect(lambda _: self._use())
        layout.addWidget(self.list, 1)
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        use = QPushButton("Use selected")
        use.setObjectName("primary")
        use.clicked.connect(self._use)
        buttons.addWidget(cancel)
        buttons.addWidget(use)
        layout.addLayout(buttons)

    def _use(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        self.selected_path = item.data(Qt.ItemDataRole.UserRole)
        self.accept()


class SettingsDialog(QDialog):
    """Multi-tab application settings.

    Tabs: General (agent/local model behavior), Providers (OpenAI-compatible
    API endpoints), Appearance (theme), SSH (remote workspace), and GGUF
    Models (search and download). The widgets are owned here but referenced by
    ``MainWindow`` so existing logic, persistence, and tests keep working
    unchanged.
    """

    model_downloaded = Signal(str)
    cloud_providers_changed = Signal()

    def __init__(self, main: MainWindow) -> None:
        super().__init__(main)
        self._main = main
        self.setWindowTitle("Settings")
        self.setMinimumSize(680, 520)
        self.resize(860, 620)
        self._build_ui()
        self.gguf_tab.model_downloaded.connect(self.model_downloaded)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._general_tab(), "General")
        self.tabs.addTab(self._cloud_tab(), "Providers")
        self.tabs.addTab(self._appearance_tab(), "Appearance")
        self.tabs.addTab(self._ssh_tab(), "SSH")
        self.gguf_tab = GgufModelsTab()
        self.tabs.addTab(self.gguf_tab, "GGUF Models")
        self.tabs.addTab(self._tools_tab(), "Tools")
        root.addWidget(self.tabs, 1)
        buttons = QHBoxLayout()
        buttons.addStretch()
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        root.addLayout(buttons)

    def _general_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setSpacing(10)
        self.context_box = QComboBox()
        self.context_box.addItems(["2048", "4096", "8192", "16384", "32768"])
        self.context_box.setCurrentText("8192")
        form.addRow("Context size", self.context_box)
        self.gpu_layers = QSpinBox()
        self.gpu_layers.setRange(-1, 200)
        self.gpu_layers.setValue(0)
        self.gpu_layers.setSpecialValueText("All (-1)")
        self.gpu_layers.setToolTip(
            "How many model layers to offload to the GPU (-1 = all). Use 'Suggest' "
            "to auto-detect the best value for the selected model and VRAM."
        )
        gpu_row = QWidget()
        gpu_layout = QHBoxLayout(gpu_row)
        gpu_layout.setContentsMargins(0, 0, 0, 0)
        gpu_layout.addWidget(self.gpu_layers, 1)
        self.gpu_suggest_button = QPushButton("Suggest")
        self.gpu_suggest_button.setToolTip(
            "Auto-detect the best GPU layers for the selected model and VRAM"
        )
        self.gpu_suggest_button.clicked.connect(self.suggest_gpu_layers)
        gpu_layout.addWidget(self.gpu_suggest_button)
        form.addRow("GPU layers", gpu_row)
        self.gpu_advice = QLabel("")
        self.gpu_advice.setObjectName("info")
        self.gpu_advice.setWordWrap(True)
        self.gpu_advice.setVisible(False)
        form.addRow("", self.gpu_advice)
        self.routing_check = QCheckBox("Route simple tasks to a small model")
        self.routing_check.setToolTip(
            "Quick, conversational prompts use a lightweight model; complex "
            "coding/reasoning tasks use the main model above."
        )
        form.addRow("", self.routing_check)
        self.small_model_combo = QComboBox()
        self.small_model_combo.setEditable(True)
        self.small_model_combo.setPlaceholderText("Small/fast model (.gguf)")
        form.addRow("Small model", self.small_model_combo)
        self.routing_threshold = QSpinBox()
        self.routing_threshold.setRange(25, 5000)
        self.routing_threshold.setValue(300)
        self.routing_threshold.setSuffix(" words")
        self.routing_threshold.setToolTip(
            "Prompts at or above this word count, or with several task "
            "keywords, are routed to the main model."
        )
        form.addRow("Complexity threshold", self.routing_threshold)
        self.max_steps = QSpinBox()
        self.max_steps.setRange(1, 20)
        self.max_steps.setValue(8)
        form.addRow("Tool steps", self.max_steps)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 1.0)
        self.temperature.setSingleStep(0.05)
        self.temperature.setValue(0.2)
        form.addRow("Temperature", self.temperature)
        self.planning_mode = QCheckBox("Planning mode")
        self.planning_mode.setToolTip(
            "When enabled, the agent outputs a plan before executing any tools"
        )
        form.addRow("", self.planning_mode)
        self.self_correct = QCheckBox("Self-correction (auto-retry failed tools)")
        self.self_correct.setChecked(True)
        self.self_correct.setToolTip(
            "Automatically retry failed file/command tools with error feedback"
        )
        form.addRow("", self.self_correct)
        self.chain_of_thought = QCheckBox("Chain-of-thought reasoning")
        self.chain_of_thought.setToolTip(
            "Require the agent to show reasoning before each tool call"
        )
        form.addRow("", self.chain_of_thought)
        self.task_decomposition = QCheckBox("Task decomposition")
        self.task_decomposition.setToolTip(
            "Break complex tasks into independent subtasks before planning"
        )
        form.addRow("", self.task_decomposition)
        self.max_retries = QSpinBox()
        self.max_retries.setRange(0, 5)
        self.max_retries.setValue(2)
        self.max_retries.setToolTip(
            "Maximum retry attempts per tool when self-correction is enabled"
        )
        form.addRow("Max retries", self.max_retries)
        config_buttons = QHBoxLayout()
        export = QPushButton("Export config")
        export.setToolTip("Save current settings to a JSON file")
        export.clicked.connect(self._main._export_config)
        config_buttons.addWidget(export)
        import_btn = QPushButton("Import config")
        import_btn.setToolTip("Load settings from a JSON file")
        import_btn.clicked.connect(self._main._import_config)
        config_buttons.addWidget(import_btn)
        form.addRow("Configuration", config_buttons)
        models_dir_row = QWidget()
        models_dir_layout = QHBoxLayout(models_dir_row)
        models_dir_layout.setContentsMargins(0, 0, 0, 0)
        self.models_dir_edit = QLineEdit(str(MODELS_DIR))
        self.models_dir_edit.setPlaceholderText("Path to local GGUF models folder")
        self.models_dir_edit.editingFinished.connect(self._on_models_dir_edited)
        models_dir_layout.addWidget(self.models_dir_edit, 1)
        browse_models = QPushButton("Browse...")
        browse_models.setToolTip("Select the folder containing .gguf model files")
        browse_models.clicked.connect(self._browse_models_dir)
        models_dir_layout.addWidget(browse_models)
        form.addRow("Models folder", models_dir_row)
        model_buttons = QHBoxLayout()
        refresh = QPushButton("Refresh models folder")
        refresh.clicked.connect(self._main.refresh_models)
        model_buttons.addWidget(refresh)
        self.reload_btn = QPushButton("Force reload model")
        self.reload_btn.setToolTip(
            "Drop the cached model so it reloads from disk next run."
        )
        self.reload_btn.clicked.connect(self._main.force_reload_model)
        model_buttons.addWidget(self.reload_btn)
        form.addRow("", model_buttons)
        return page

    def _browse_models_dir(self) -> None:
        current = self.models_dir_edit.text().strip() or str(MODELS_DIR)
        folder = QFileDialog.getExistingDirectory(self, "Select Models Folder", current)
        if folder:
            self.models_dir_edit.setText(folder)
            set_models_dir(folder)
            self._main.refresh_models()
            self._main._save_state()

    def _on_models_dir_edited(self) -> None:
        """Persist a manually typed models folder when the field loses focus."""
        folder = self.models_dir_edit.text().strip()
        if folder and Path(folder).is_dir() and folder != str(MODELS_DIR):
            set_models_dir(folder)
            self._main.refresh_models()
            self._main._save_state()

    def _cloud_tab(self) -> QWidget:
        page = QWidget()
        root = QVBoxLayout(page)
        root.setSpacing(10)

        intro = QLabel(
            "OpenAI-compatible model endpoints. Select a provider to fill in "
            "its base URL below; the provider dropdown on the main page "
            "mirrors this list."
        )
        intro.setObjectName("info")
        intro.setWordWrap(True)
        root.addWidget(intro)

        columns = QHBoxLayout()
        columns.setSpacing(12)

        # Visible list of providers (built-in presets + user additions).
        self.provider_list = QListWidget()
        self.provider_list.setMinimumWidth(260)
        self.provider_list.currentRowChanged.connect(
            self._on_provider_list_row_changed
        )
        columns.addWidget(self.provider_list, 1)

        details = QFormLayout()
        details.setSpacing(10)
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("API key (sk-…)")
        # The key field mirrors the selected provider: it shows that provider's
        # stored key, and edits are remembered for it.
        self.api_key_edit.textChanged.connect(self._on_api_key_changed)
        self._key_save_timer = QTimer(self)
        self._key_save_timer.setSingleShot(True)
        self._key_save_timer.setInterval(400)
        self._key_save_timer.timeout.connect(self._persist_provider_key)
        details.addRow("API key", self.api_key_edit)
        self.base_url_edit = QLineEdit()
        self.base_url_edit.setPlaceholderText("https://api.openai.com/v1")
        details.addRow("Base URL", self.base_url_edit)
        columns.addLayout(details, 1)
        root.addLayout(columns, 1)

        # Hidden backing store: the combo keeps driving the base-URL refresh
        # and the main page's provider box, so the list above is its visible
        # form and every existing hook keeps working unchanged.
        self.cloud_provider_combo = QComboBox()
        self.cloud_provider_combo.setToolTip(
            "OpenAI-compatible endpoint presets. Selecting one fills in the "
            "base URL (and a suggested model if none is set)."
        )
        self.cloud_provider_combo.currentIndexChanged.connect(
            self._on_cloud_provider_changed
        )
        self.cloud_provider_combo.setVisible(False)
        root.addWidget(self.cloud_provider_combo)

        self._user_cloud_providers: list[dict[str, str]] = []
        self._populate_cloud_providers("OpenAI")

        buttons = QHBoxLayout()
        add_provider = QPushButton("Add provider")
        add_provider.clicked.connect(self._add_cloud_provider)
        edit_provider = QPushButton("Edit provider")
        edit_provider.clicked.connect(self._edit_cloud_provider)
        remove_provider = QPushButton("Remove provider")
        remove_provider.clicked.connect(self._remove_cloud_provider)
        buttons.addWidget(add_provider)
        buttons.addWidget(edit_provider)
        buttons.addWidget(remove_provider)
        buttons.addStretch()
        self.detect_provider_button = QPushButton("Detect models")
        self.detect_provider_button.setToolTip(
            "Fetch the selected provider's model list now and cache it, so "
            "selecting it on the main page is instant. Works for built-in "
            "presets too (Nvidia's endpoint is sometimes unreachable)."
        )
        self.detect_provider_button.clicked.connect(self._detect_provider_models)
        self.detect_provider_spinner = _Spinner()
        self.detect_provider_spinner.setVisible(False)
        buttons.addWidget(self.detect_provider_spinner)
        buttons.addWidget(self.detect_provider_button)
        root.addLayout(buttons)

        self.detect_provider_status = QLabel("")
        self.detect_provider_status.setWordWrap(True)
        root.addWidget(self.detect_provider_status)

        hint = QLabel(
            "API keys are stored separately from your settings file, one per "
            "provider: the field above shows the selected provider's key and "
            "edits apply to it. Built-in presets can be selected; add your own "
            "OpenAI-compatible endpoint with Add provider and edit it afterwards."
        )
        hint.setObjectName("info")
        hint.setWordWrap(True)
        root.addWidget(hint)
        return page

    def _refresh_provider_list(self, active_row: int) -> None:
        """Rebuild the visible provider list to match the hidden combo."""
        self.provider_list.blockSignals(True)
        self.provider_list.clear()
        for i in range(self.cloud_provider_combo.count()):
            name = self.cloud_provider_combo.itemText(i)
            data = self.cloud_provider_combo.itemData(i) or {}
            base_url = data.get("base_url", "")
            item = QListWidgetItem(
                f"{name}\n{base_url}" if base_url else name
            )
            item.setData(Qt.ItemDataRole.UserRole, data)
            item.setToolTip(base_url or name)
            self.provider_list.addItem(item)
        self.provider_list.setCurrentRow(active_row)
        self.provider_list.blockSignals(False)

    def _on_provider_list_row_changed(self, row: int) -> None:
        """Keep the hidden provider combo in sync with the visible list."""
        if row < 0 or row >= self.cloud_provider_combo.count():
            return
        if self.cloud_provider_combo.currentIndex() != row:
            self.cloud_provider_combo.setCurrentIndex(row)

    def _populate_cloud_providers(self, active: str | None = None) -> None:
        """Fill the provider combo from built-in presets plus user additions."""
        self.cloud_provider_combo.blockSignals(True)
        self.cloud_provider_combo.clear()
        for entry in provider_presets():
            self.cloud_provider_combo.addItem(
                entry["name"],
                {
                    "base_url": entry["base_url"],
                    "model": entry["model"],
                    "user": False,
                },
            )
        for entry in self._user_cloud_providers:
            self.cloud_provider_combo.addItem(
                entry["name"],
                {
                    "base_url": entry["base_url"],
                    "model": entry["model"],
                    "user": True,
                },
            )
        idx = self.cloud_provider_combo.findText(active) if active else -1
        self.cloud_provider_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.cloud_provider_combo.blockSignals(False)
        self._refresh_provider_list(self.cloud_provider_combo.currentIndex())
        self._on_cloud_provider_changed(self.cloud_provider_combo.currentIndex())
        self.cloud_providers_changed.emit()

    def _on_cloud_provider_changed(self, index: int) -> None:
        data = self.cloud_provider_combo.itemData(index)
        if not data:
            return
        self.base_url_edit.setText(data.get("base_url", ""))
        self._sync_provider_key_field()
        # No cloud_providers_changed here: the main-page provider box only
        # needs rebuilding when the provider LIST changes (add/remove/edit),
        # which _populate_cloud_providers emits. A mere selection change must
        # not yank or refetch the main page — it just updates the fields above.

    def _sync_provider_key_field(self) -> None:
        """Show the selected provider's stored key in the API-key field."""
        if not hasattr(self, "api_key_edit"):
            return
        name = self.cloud_provider_combo.currentText()
        self.api_key_edit.blockSignals(True)
        self.api_key_edit.setText(self._main._provider_key(name))
        self.api_key_edit.blockSignals(False)

    @Slot(str)
    def _on_api_key_changed(self, _text: str) -> None:
        """Remember the typed key for the currently selected provider."""
        if not hasattr(self, "_key_save_timer"):
            return
        name = self.cloud_provider_combo.currentText()
        if name:
            self._main._provider_keys[name] = self.api_key_edit.text()
        self._key_save_timer.start()

    def _persist_provider_key(self) -> None:
        """Debounced write of the edited key to the credentials file."""
        self._main._save_credentials()

    def user_cloud_providers(self) -> list[dict[str, str]]:
        """Return the user-added provider profiles (built-in presets excluded)."""
        return [dict(entry) for entry in self._user_cloud_providers]

    def set_user_cloud_providers(self, providers: list[dict[str, str]]) -> None:
        cleaned: list[dict[str, Any]] = []
        for entry in providers:
            if not isinstance(entry, dict) or not entry.get("name") or not entry.get("base_url"):
                continue
            item: dict[str, Any] = {
                "name": str(entry["name"]),
                "base_url": str(entry["base_url"]),
                "model": str(entry.get("model", "")),
            }
            models = entry.get("models")
            if isinstance(models, list):
                item["models"] = [
                    str(m) for m in models if isinstance(m, str) and m.strip()
                ]
            cleaned.append(item)
        active = self.cloud_provider_combo.currentText()
        self._user_cloud_providers = cleaned
        self._populate_cloud_providers(active or "OpenAI")

    def refresh_gpu_layers_advice(self) -> None:
        """Auto-suggest GPU layers for the selected local model and VRAM.

        Refreshes the advice label under the GPU-layers field whenever the
        selected model changes. It never changes the user's current value —
        "Suggest" applies the recommendation.
        """
        advice = getattr(self, "gpu_advice", None)
        if advice is None:
            return
        main = self._main
        data = main.model_box.currentData()
        if not data or data.get("type") != "local" or not data.get("path"):
            advice.setVisible(False)
            return
        if main._hardware_info is None:
            main._hardware_info = detect_hardware()
        result = recommend_gpu_layers_for_path(
            data["path"], main._hardware_info.vram_gb
        )
        if not result["ok"]:
            advice.setVisible(False)
            return
        rec = result["layers"]
        rec_text = "All (-1)" if rec == -1 else str(rec)
        marker = " ✓ applied" if rec == self.gpu_layers.value() else ""
        advice.setText(
            f"Suggested GPU layers: {rec_text}{marker} ({result['reason']})."
        )
        advice.setVisible(True)

    def suggest_gpu_layers(self) -> None:
        """Auto-detect the best GPU layers for the current model and VRAM and apply it."""
        data = self._main.model_box.currentData()
        if not data or data.get("type") != "local" or not data.get("path"):
            self.gpu_advice.setText(
                "Select a local GGUF model on the main page first."
            )
            self.gpu_advice.setVisible(True)
            return
        main = self._main
        if main._hardware_info is None:
            main._hardware_info = detect_hardware()
        result = recommend_gpu_layers_for_path(
            data["path"], main._hardware_info.vram_gb
        )
        if not result["ok"]:
            self.gpu_advice.setText(result["reason"])
            self.gpu_advice.setVisible(True)
            return
        self.gpu_layers.setValue(result["layers"])
        rec_text = "All (-1)" if result["layers"] == -1 else str(result["layers"])
        self.gpu_advice.setText(
            f"Applied: {rec_text} GPU layers ({result['reason']})."
        )
        self.gpu_advice.setVisible(True)

    def add_cloud_provider(
        self,
        name: str,
        base_url: str,
        model: str = "",
        models: list[str] | None = None,
    ) -> bool:
        """Add a user provider profile; returns False for duplicates/invalid."""
        name = name.strip()
        base_url = base_url.strip().rstrip("/")
        model = model.strip()
        if not name or not base_url:
            return False
        reserved = {entry["name"] for entry in provider_presets()}
        reserved.update(entry["name"] for entry in self._user_cloud_providers)
        if name in reserved:
            return False
        entry: dict[str, Any] = {
            "name": name, "base_url": base_url, "model": model
        }
        if models:
            entry["models"] = [str(m) for m in models]
            # Seed the main-window cache BEFORE repopulating (which triggers a
            # main-page provider rebuild): the selection must serve the detected
            # list instantly instead of hitting the endpoint again.
            if getattr(self, "_main", None) is not None:
                self._main._cache_provider_models(base_url, models)
        self._user_cloud_providers.append(entry)
        self._populate_cloud_providers(name)
        return True

    def remove_cloud_provider(self) -> bool:
        """Remove the selected provider if it is a user-added one."""
        current = self.cloud_provider_combo.currentText()
        remaining = [
            entry
            for entry in self._user_cloud_providers
            if entry["name"] != current
        ]
        if len(remaining) == len(self._user_cloud_providers):
            return False
        self._user_cloud_providers = remaining
        self._populate_cloud_providers()
        return True

    def _add_cloud_provider(self) -> None:
        existing = [
            self.cloud_provider_combo.itemText(i)
            for i in range(self.cloud_provider_combo.count())
        ]
        dialog = ProviderEditDialog(
            self,
            existing=existing,
            api_key=self._main.api_key_edit.text(),
            models_cache=self._main._models_cache,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        data = dialog.result_data()
        if not self.add_cloud_provider(
            data["name"], data["base_url"], data["model"], data.get("models")
        ):
            QMessageBox.warning(self, "Add provider", "Duplicate provider name.")
        else:
            # The new provider's key (if any) is stored under its own name.
            # (add_cloud_provider already cached the detected model list.)
            self._main._provider_keys[data["name"]] = data.get("api_key", "")
            self._sync_provider_key_field()
            self._main._save_credentials()
            self._main._save_state()

    def _remove_cloud_provider(self) -> None:
        if self.remove_cloud_provider():
            self._main._save_state()
        else:
            QMessageBox.information(
                self, "Remove provider",
                "Built-in providers cannot be removed.",
            )

    def _edit_cloud_provider(self) -> None:
        """Edit the selected user-added provider in the list."""
        row = self.provider_list.currentRow()
        if row < 0 or row >= self.cloud_provider_combo.count():
            return
        name = self.cloud_provider_combo.itemText(row)
        data = self.cloud_provider_combo.itemData(row) or {}
        if not data.get("user"):
            QMessageBox.information(
                self, "Edit provider",
                "Built-in providers cannot be edited.",
            )
            return
        existing = [
            self.cloud_provider_combo.itemText(i)
            for i in range(self.cloud_provider_combo.count())
            if i != row
        ]
        profile = next(
            (e for e in self._user_cloud_providers if e["name"] == name), None
        )
        profile_models = (profile or {}).get("models", [])
        dialog = ProviderEditDialog(
            self,
            existing=existing,
            api_key=self._main._provider_key(name),
            name=name,
            base_url=data.get("base_url", ""),
            model=data.get("model", ""),
            models_cache={
                **self._main._models_cache,
                data.get("base_url", ""): {
                    "models": list(profile_models),
                    "fetched_at": 0.0,
                },
            },
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        new_data = dialog.result_data()
        old_entry = next(
            (e for e in self._user_cloud_providers if e["name"] == name), None
        )
        self._user_cloud_providers = [
            e for e in self._user_cloud_providers if e["name"] != name
        ]
        if not self.add_cloud_provider(
            new_data["name"], new_data["base_url"], new_data["model"],
            new_data.get("models"),
        ):
            if old_entry is not None:
                self._user_cloud_providers.append(old_entry)
            self._populate_cloud_providers(name)
            QMessageBox.warning(self, "Edit provider", "Duplicate provider name.")
        else:
            # Move the stored key to the (possibly renamed) provider, and keep
            # the key typed in the dialog. If the base URL changed, drop the
            # stale cache entry for the old one (add_cloud_provider already
            # cached the new detected list).
            key = self._main._provider_keys.pop(name, "") or ""
            if new_data.get("api_key"):
                key = new_data["api_key"]
            self._main._provider_keys[new_data["name"]] = key
            self._sync_provider_key_field()
            old_base = data.get("base_url", "")
            if old_base and old_base != new_data["base_url"]:
                self._main._models_cache.pop(old_base, None)
                self._main._save_models_cache()
            self._main._save_credentials()
            self._main._save_state()

    def _detect_provider_models(self) -> None:
        """Detect models for the selected provider row (presets included).

        Results are cached for the main page via ``_cache_provider_models`` and,
        for user-added providers, persisted into the profile so the Edit dialog
        shows them too. Nvidia's endpoint is unreachable from some networks, so
        a connect/timeout failure falls back to the bundled catalog.
        """
        if getattr(self, "_detect_provider_worker", None) and self._detect_provider_worker.isRunning():
            return
        row = self.provider_list.currentRow()
        if row < 0 or row >= self.cloud_provider_combo.count():
            QMessageBox.information(
                self, "Detect models", "Select a provider first."
            )
            return
        name = self.cloud_provider_combo.itemText(row)
        data = self.cloud_provider_combo.itemData(row) or {}
        base_url = data.get("base_url", "")
        if not base_url:
            QMessageBox.information(
                self, "Detect models",
                f"{name} has no base URL configured.",
            )
            return
        api_key = self._main._provider_key(name)
        self.detect_provider_button.setEnabled(False)
        self.detect_provider_spinner.setVisible(True)
        self.detect_provider_spinner.start()
        self._set_provider_detect_status(
            f"Detecting models for {name}…", error=False
        )
        worker = _ModelsDetectWorker(base_url, api_key, timeout=30.0)
        worker.done.connect(self._on_provider_models_detected)
        worker.finished.connect(self._on_provider_detect_finished)
        self._detect_provider_worker = worker
        worker.start()

    def _on_provider_models_detected(
        self, base_url: str, error: str, model_ids: list[str]
    ) -> None:
        model_ids, used_fallback = fallback_models(base_url, error, model_ids)
        if error and not used_fallback:
            self._set_provider_detect_status(
                MainWindow._describe_fetch_error(error), error=True
            )
            return
        if not model_ids:
            self._set_provider_detect_status(
                "The endpoint reported no models.", error=True
            )
            return
        self._main._cache_provider_models(base_url, sorted(set(model_ids)))
        name = self.cloud_provider_combo.itemText(self.provider_list.currentRow())
        profile = next(
            (e for e in self._user_cloud_providers if e["name"] == name), None
        )
        if profile is not None:
            profile["models"] = list(set(model_ids))
            self._main._save_state()
        if used_fallback:
            self._set_provider_detect_status(
                "Couldn't reach Nvidia's server — cached the built-in Nvidia "
                f"model catalog ({len(set(model_ids))} models).", error=False
            )
        else:
            self._set_provider_detect_status(
                f"Cached {len(set(model_ids))} model(s) for {name} — selecting "
                "it on the main page will use them.", error=False
            )

    def _on_provider_detect_finished(self) -> None:
        self.detect_provider_button.setEnabled(True)
        self.detect_provider_spinner.stop()
        self.detect_provider_spinner.setVisible(False)

    def _set_provider_detect_status(self, text: str, error: bool) -> None:
        self.detect_provider_status.setText(text)
        self.detect_provider_status.setStyleSheet(
            "color: #f28b82;" if error else "color: #81c995;"
        )

    def _appearance_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setSpacing(10)
        self.theme_box = QComboBox()
        self.theme_box.addItems(list(THEME_DISPLAY_NAMES.values()))
        self.theme_box.setToolTip("Switch between dark and light appearance")
        self.theme_box.currentTextChanged.connect(self._main._on_theme_changed)
        form.addRow("Theme", self.theme_box)
        hint = QLabel(
            "The theme applies immediately and is saved with your settings."
        )
        hint.setObjectName("info")
        hint.setWordWrap(True)
        form.addRow("", hint)
        return page

    def _ssh_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setSpacing(10)
        self.ssh_host_edit = QLineEdit()
        self.ssh_host_edit.setPlaceholderText("hostname or IP")
        form.addRow("SSH host", self.ssh_host_edit)
        self.ssh_port_spin = QSpinBox()
        self.ssh_port_spin.setRange(1, 65535)
        self.ssh_port_spin.setValue(22)
        form.addRow("SSH port", self.ssh_port_spin)
        self.ssh_user_edit = QLineEdit()
        self.ssh_user_edit.setPlaceholderText("username")
        form.addRow("SSH username", self.ssh_user_edit)
        self.ssh_key_edit = QLineEdit()
        self.ssh_key_edit.setPlaceholderText("path to private key")
        form.addRow("SSH key", self.ssh_key_edit)
        self.ssh_root_edit = QLineEdit()
        self.ssh_root_edit.setPlaceholderText("/")
        form.addRow("SSH root", self.ssh_root_edit)
        self.ssh_connect_btn = QPushButton("Connect via SSH")
        self.ssh_connect_btn.setObjectName("primary")
        self.ssh_connect_btn.clicked.connect(self._main._on_ssh_connect)
        form.addRow("", self.ssh_connect_btn)
        return page

    def _tools_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)
        intro = QLabel(
            "One-click tools and integrations. Each opens its own dialog."
        )
        intro.setObjectName("info")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        tools = [
            ("Benchmark model", self._main.open_benchmark,
             "Measure speed and quality for a local model, side by side."),
            ("Agent benchmark", self._main.open_agent_bench,
             "Run standardized coding tasks, each scored pass/fail on the resulting workspace."),
            ("Regression testing", self._main.open_regression,
             "Record a model-output baseline and replay it to catch regressions."),
            ("Model advisor", self._main.open_model_advisor,
             "Quantization advice for your hardware and task-based auto model selection."),
            ("Create pull request", self._main.open_create_pr,
             "Create a GitHub PR from the workspace branch (requires GITHUB_TOKEN)."),
            ("Configure MCP servers", self._main.open_mcp_config,
             "Manage Model Context Protocol server connections."),
            ("Manage skills", self._main.open_skills_manager,
             "Manage agent skills."),
            ("Manage plugins", self._main.open_plugins,
             "Add and inspect Python plugins that provide custom tools."),
            ("Analyze project graph", self._main.analyze_project_graph,
             "Build import and call graph for the workspace."),
            ("Reindex workspace", self._main.reindex_workspace,
             "Rebuild the background file index for the current workspace."),
        ]
        for label, handler, tip in tools:
            button = QPushButton(label)
            button.setToolTip(tip)
            button.clicked.connect(handler)
            layout.addWidget(button)
        layout.addStretch()
        return page

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.gguf_tab._downloading:
            QMessageBox.information(
                self,
                "Download in progress",
                "Wait for the current download to finish or cancel it elsewhere.",
            )
            event.ignore()
            return
        if self.gguf_tab._busy:
            self.gguf_tab.worker.cancel()
        event.accept()


class MCPConfigDialog(QDialog):
    """Dialog for configuring MCP servers."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("MCP Server Configuration")
        self.resize(600, 400)
        self._build_ui()
        self._load_config()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        intro = QLabel(
            "Configure Model Context Protocol (MCP) servers to extend agent capabilities. "
            "Each server runs as a separate process and provides additional tools."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.servers_list = QListWidget()
        layout.addWidget(self.servers_list, 1)

        buttons = QHBoxLayout()
        add_btn = QPushButton("Add Server")
        add_btn.clicked.connect(self.add_server)
        buttons.addWidget(add_btn)

        edit_btn = QPushButton("Edit")
        edit_btn.clicked.connect(self.edit_server)
        buttons.addWidget(edit_btn)

        remove_btn = QPushButton("Remove")
        remove_btn.setObjectName("danger")
        remove_btn.clicked.connect(self.remove_server)
        buttons.addWidget(remove_btn)

        market_btn = QPushButton("Browse marketplace")
        market_btn.setObjectName("secondary")
        market_btn.clicked.connect(self.open_marketplace)
        buttons.addWidget(market_btn)

        buttons.addStretch()

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        buttons.addWidget(close_btn)

        layout.addLayout(buttons)

    def _load_config(self) -> None:
        self.servers_list.clear()
        try:
            validated = validate_mcp_config(MCP_CONFIG_FILE)
            config = validated.model_dump()
        except Exception as exc:
            logger.warning("Failed to load MCP config from %s: %s", MCP_CONFIG_FILE, exc)
            return
        for name, server_config in config.get("servers", {}).items():
            cmd = server_config.get("command", "")
            args = " ".join(server_config.get("args", []))
            item_text = f"{name}: {cmd} {args}"
            item = QListWidgetItem(item_text)
            item.setData(
                Qt.ItemDataRole.UserRole, {"name": name, "config": server_config}
            )
            self.servers_list.addItem(item)

    def _save_config(self, config: dict) -> None:
        MCP_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        MCP_CONFIG_FILE.write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def add_server(self) -> None:
        dialog = MCPServerEditDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            data = dialog.get_data()
            try:
                config = json.loads(MCP_CONFIG_FILE.read_text(encoding="utf-8"))
            except Exception:
                config = {"servers": {}}
            config["servers"][data["name"]] = {
                "command": data["command"],
                "args": data["args"],
                "env": data["env"],
            }
            self._save_config(config)
            self._load_config()

    def open_marketplace(self) -> None:
        dialog = MCPMarketplaceDialog(self)
        dialog.exec()

    def edit_server(self) -> None:
        item = self.servers_list.currentItem()
        if not item:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        dialog = MCPServerEditDialog(self, data["name"], data["config"])
        if dialog.exec() == QDialog.DialogCode.Accepted:
            new_data = dialog.get_data()
            try:
                config = json.loads(MCP_CONFIG_FILE.read_text(encoding="utf-8"))
            except Exception:
                config = {"servers": {}}
            # Remove old entry if name changed
            if new_data["name"] != data["name"] and data["name"] in config["servers"]:
                del config["servers"][data["name"]]
            config["servers"][new_data["name"]] = {
                "command": new_data["command"],
                "args": new_data["args"],
                "env": new_data["env"],
            }
            self._save_config(config)
            self._load_config()

    def remove_server(self) -> None:
        item = self.servers_list.currentItem()
        if not item:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        try:
            config = json.loads(MCP_CONFIG_FILE.read_text(encoding="utf-8"))
            if data["name"] in config.get("servers", {}):
                del config["servers"][data["name"]]
                self._save_config(config)
                self._load_config()
        except Exception:
            pass


class MCPServerEditDialog(QDialog):
    """Dialog for adding/editing an MCP server."""

    def __init__(
        self, parent: QWidget | None = None, name: str = "", config: dict | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("MCP Server" + (" - Edit" if name else " - Add"))
        self.resize(500, 300)
        self._original_name = name
        self._build_ui()
        if name and config:
            self.name_edit.setText(name)
            self.command_edit.setText(config.get("command", ""))
            self.args_edit.setText(" ".join(config.get("args", [])))
            self.env_edit.setPlainText(json.dumps(config.get("env", {}), indent=2))

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Server name (e.g., filesystem, github)")
        form.addRow("Name", self.name_edit)

        self.command_edit = QLineEdit()
        self.command_edit.setPlaceholderText("Command (e.g., python, npx, docker)")
        form.addRow("Command", self.command_edit)

        self.args_edit = QLineEdit()
        self.args_edit.setPlaceholderText(
            "Arguments (space-separated, e.g., -m mcp_server_filesystem /path)"
        )
        form.addRow("Arguments", self.args_edit)

        self.env_edit = QPlainTextEdit()
        self.env_edit.setPlaceholderText(
            'Environment variables as JSON (e.g., {"API_KEY": "value"})'
        )
        self.env_edit.setMaximumHeight(100)
        form.addRow("Environment", self.env_edit)

        layout.addLayout(form)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)
        ok_btn = QPushButton("OK")
        ok_btn.setObjectName("primary")
        ok_btn.clicked.connect(self.accept)
        buttons.addWidget(ok_btn)
        layout.addLayout(buttons)

    def get_data(self) -> dict:
        import json

        args_text = self.args_edit.text().strip()
        args = args_text.split() if args_text else []
        try:
            env = json.loads(self.env_edit.toPlainText().strip() or "{}")
        except json.JSONDecodeError:
            env = {}
        return {
            "name": self.name_edit.text().strip(),
            "command": self.command_edit.text().strip(),
            "args": args,
            "env": env,
        }


class RegistryFetcher(QThread):
    """Fetches the remote MCP registry on a background thread."""

    finished_ok = Signal(list)
    failed = Signal(str)

    def run(self) -> None:
        try:
            entries = fetch_remote_registry()
        except Exception as exc:  # noqa: BLE001 - surface any fetch error
            self.failed.emit(f"Could not refresh registry: {exc}")
        else:
            self.finished_ok.emit(entries)


class MCPMarketplaceDialog(QDialog):
    """Browse community MCP servers and install them into the config."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("MCP Marketplace")
        self.resize(700, 520)
        self._entries: list[dict] = load_registry()
        self._fetcher: RegistryFetcher | None = None
        self._build_ui()
        self._refresh_installed()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        intro = QLabel(
            "Browse community MCP servers. Install adds the server to your "
            "mcp_servers.json; you may need to install the runtime (uvx/npx) "
            "and set environment variables (use Edit in the config dialog)."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        top = QHBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search servers...")
        self.search_edit.textChanged.connect(self._render)
        top.addWidget(self.search_edit, 1)

        refresh_btn = QPushButton("Refresh from registry")
        refresh_btn.setObjectName("secondary")
        refresh_btn.clicked.connect(self._refresh_remote)
        top.addWidget(refresh_btn)
        layout.addLayout(top)

        self.list_widget = QListWidget()
        layout.addWidget(self.list_widget, 1)

        self.detail_label = QLabel("")
        self.detail_label.setWordWrap(True)
        self.detail_label.setMaximumHeight(80)
        layout.addWidget(self.detail_label)

        buttons = QHBoxLayout()
        open_btn = QPushButton("Open project page")
        open_btn.setObjectName("secondary")
        open_btn.clicked.connect(self._open_page)
        buttons.addWidget(open_btn)

        install_btn = QPushButton("Install")
        install_btn.setObjectName("primary")
        install_btn.clicked.connect(self._install_selected)
        buttons.addWidget(install_btn)

        buttons.addStretch()

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

        self.list_widget.currentItemChanged.connect(self._on_select)
        self.list_widget.itemDoubleClicked.connect(
            lambda item: self._install(item)
        )

    def _refresh_installed(self) -> None:
        self._installed = set(installed_names(MCP_CONFIG_FILE))
        self._render()

    def _render(self) -> None:
        query = self.search_edit.text().strip().lower()
        self.list_widget.clear()
        for entry in self._entries:
            if query and query not in (
                entry["name"] + " " + entry["title"] + " " + entry["description"]
            ).lower():
                continue
            installed = entry["name"] in self._installed
            suffix = " (installed)" if installed else ""
            item = QListWidgetItem(f"{entry['title']}{suffix}")
            item.setData(Qt.ItemDataRole.UserRole, entry)
            self.list_widget.addItem(item)

    def _on_select(self, current, _previous) -> None:
        if current is None:
            self.detail_label.setText("")
            return
        entry = current.data(Qt.ItemDataRole.UserRole)
        env_hint = ", ".join(entry.get("env_hint", [])) or "none"
        note = f"\n{entry['note']}" if entry.get("note") else ""
        self.detail_label.setText(
            f"{entry['description']}\n"
            f"Run: {entry['command']} {' '.join(entry['args'])}  |  "
            f"Env: {env_hint}{note}"
        )

    def _current_entry(self) -> dict | None:
        item = self.list_widget.currentItem()
        if item is None:
            return None
        return item.data(Qt.ItemDataRole.UserRole)

    def _install_selected(self) -> None:
        entry = self._current_entry()
        if entry is not None:
            self._install(entry)

    def _install(self, entry: dict) -> None:
        config = {
            "command": entry["command"],
            "args": list(entry["args"]),
            "env": {},
        }
        if install_to_config(MCP_CONFIG_FILE, entry["name"], config):
            self._refresh_installed()
            self.detail_label.setText(
                f"Installed '{entry['name']}' into mcp_servers.json. "
                "Restart the app or reconnect MCP servers to load it."
            )
        else:
            QMessageBox.information(
                self,
                "Already installed",
                f"'{entry['name']}' is already in mcp_servers.json. "
                "Edit it from the config dialog instead.",
            )

    def _open_page(self) -> None:
        entry = self._current_entry()
        if entry is not None:
            QDesktopServices.openUrl(QUrl(entry["home"]))

    def _refresh_remote(self) -> None:
        if self._fetcher is not None and self._fetcher.isRunning():
            return
        self._fetcher = RegistryFetcher()
        self._fetcher.finished_ok.connect(self._on_registry_fetched)
        self._fetcher.failed.connect(
            lambda msg: self.detail_label.setText(msg)
        )
        self._fetcher.start()

    def _on_registry_fetched(self, entries: list) -> None:
        if not entries:
            self.detail_label.setText("Registry returned no servers.")
            return
        known = {e["name"] for e in self._entries}
        merged = list(self._entries)
        for entry in entries:
            if entry["name"] not in known:
                merged.append(entry)
        self._entries = merged
        self._refresh_installed()
        self.detail_label.setText(
            f"Refreshed from registry: {len(entries)} server(s) merged in."
        )


class SkillsManagerDialog(QDialog):
    """Dialog for managing skills."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Skills Manager")
        self.resize(760, 560)
        self._manager = SkillsManager(APP_DIR / ".opencode" / "skills")
        self._build_ui()
        self._load_skills()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        intro = QLabel(
            "Skills provide specialized instructions and workflows for specific tasks. "
            "Each skill contains a SKILL.md file with YAML frontmatter for version, "
            "required tools/servers, and template parameters."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Skills list
        list_widget = QWidget()
        list_layout = QVBoxLayout(list_widget)
        self.skills_list = QListWidget()
        self.skills_list.itemSelectionChanged.connect(self._on_selection_changed)
        list_layout.addWidget(self.skills_list)

        list_buttons = QHBoxLayout()
        add_btn = QPushButton("Create Skill")
        add_btn.clicked.connect(self.create_skill)
        list_buttons.addWidget(add_btn)

        remove_btn = QPushButton("Remove")
        remove_btn.setObjectName("danger")
        remove_btn.clicked.connect(self.remove_skill)
        list_buttons.addWidget(remove_btn)
        list_layout.addLayout(list_buttons)

        marketplace_btn = QPushButton("Skill Marketplace")
        marketplace_btn.setObjectName("secondary")
        marketplace_btn.clicked.connect(self.open_marketplace)
        list_layout.addWidget(marketplace_btn)

        splitter.addWidget(list_widget)

        # Skill detail/editor
        detail_widget = QWidget()
        detail_layout = QVBoxLayout(detail_widget)
        self.meta_label = QLabel("")
        self.meta_label.setWordWrap(True)
        self.meta_label.setObjectName("info")
        detail_layout.addWidget(self.meta_label)

        self.skill_detail = QPlainTextEdit()
        self.skill_detail.setReadOnly(True)
        self.skill_detail.setPlaceholderText("Select a skill to view details")
        detail_layout.addWidget(self.skill_detail, 1)

        detail_buttons = QHBoxLayout()
        run_btn = QPushButton("Run with parameters")
        run_btn.setObjectName("primary")
        run_btn.clicked.connect(self.run_skill)
        detail_buttons.addWidget(run_btn)

        edit_btn = QPushButton("Edit")
        edit_btn.clicked.connect(self.edit_skill)
        detail_buttons.addWidget(edit_btn)

        open_folder_btn = QPushButton("Open Folder")
        open_folder_btn.clicked.connect(self.open_skill_folder)
        detail_buttons.addWidget(open_folder_btn)

        detail_buttons.addStretch()
        detail_layout.addLayout(detail_buttons)

        splitter.addWidget(detail_widget)
        splitter.setSizes([250, 500])

        layout.addWidget(splitter, 1)

        # Git-backed versioning
        git_row = QHBoxLayout()
        self.git_label = QLabel("")
        git_row.addWidget(self.git_label, 1)
        status_btn = QPushButton("Git status")
        status_btn.setObjectName("secondary")
        status_btn.clicked.connect(self.refresh_git_status)
        git_row.addWidget(status_btn)
        commit_btn = QPushButton("Commit skills")
        commit_btn.setObjectName("secondary")
        commit_btn.clicked.connect(self.commit_skills)
        git_row.addWidget(commit_btn)
        layout.addLayout(git_row)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn)

    def _load_skills(self) -> None:
        self.skills_list.clear()
        for name in sorted(self._manager.load_skills()):
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, name)
            self.skills_list.addItem(item)
        self.refresh_git_status()

    def _current_skill(self) -> Skill | None:
        item = self.skills_list.currentItem()
        if item is None:
            return None
        return self._manager.get_skill(item.data(Qt.ItemDataRole.UserRole))

    def _on_selection_changed(self) -> None:
        skill = self._current_skill()
        if skill is None:
            self.meta_label.setText("")
            self.skill_detail.clear()
            return
        self.skill_detail.setPlainText(skill.content)
        missing = skill.missing_dependencies()
        parts = [f"Version: {skill.version}"]
        if skill.required_tools:
            parts.append(f"Tools: {', '.join(skill.required_tools)}")
        if skill.required_servers:
            parts.append(f"Servers: {', '.join(skill.required_servers)}")
        if skill.parameters:
            parts.append("Params: " + ", ".join(p["name"] for p in skill.parameters))
        if missing["tools"] or missing["servers"]:
            parts.append("Missing: " + ", ".join(missing["tools"] + missing["servers"]))
        self.meta_label.setText("  |  ".join(parts))

    def create_skill(self) -> None:
        dialog = SkillCreateDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            data = dialog.get_data()
            self._manager.create_skill(
                data["name"],
                data["description"],
                data["content"],
                version=data["version"],
                requires_tools=data["requires_tools"],
                requires_servers=data["requires_servers"],
                parameters=data["parameters"],
            )
            self._load_skills()

    def run_skill(self) -> None:
        skill = self._current_skill()
        if skill is None:
            return
        if not skill.parameters:
            QMessageBox.information(
                self,
                "No parameters",
                f"Skill '{skill.name}' declares no {{...}} parameters.",
            )
            return
        dialog = SkillRunDialog(self, self._manager, skill)
        dialog.exec()

    def edit_skill(self) -> None:
        skill = self._current_skill()
        if skill is None:
            return
        dialog = SkillEditDialog(self, skill.name, skill.content)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            skill.path.write_text(dialog.get_content(), encoding="utf-8")
            self._load_skills()

    def remove_skill(self) -> None:
        skill = self._current_skill()
        if skill is None:
            return
        try:
            if remove_skill_dir(self._manager.skills_dir, skill.name):
                self._load_skills()
                self.meta_label.setText("")
                self.skill_detail.clear()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to remove skill: {exc}")

    def open_skill_folder(self) -> None:
        skill = self._current_skill()
        if skill is None:
            return
        import subprocess

        subprocess.Popen(["explorer", str(skill.path.parent)])

    def open_marketplace(self) -> None:
        dialog = SkillMarketplaceDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._load_skills()

    def refresh_git_status(self) -> None:
        status = self._manager.git_status()
        if not self._manager.is_git_repo():
            self.git_label.setText("Skills dir is not in a git repository.")
        elif not status:
            self.git_label.setText("Git: clean")
        else:
            self.git_label.setText(f"Git: {len(status.splitlines())} change(s)")

    def commit_skills(self) -> None:
        if self._manager.git_commit("Update skills"):
            QMessageBox.information(self, "Committed", "Skills committed.")
        else:
            QMessageBox.information(
                self,
                "Nothing to commit",
                "No changes to commit, or the skills dir is not a git repo.",
            )
        self.refresh_git_status()


class PluginsDialog(QDialog):
    """Dialog for managing agent plugins.

    Shows the plugins directory, the tools each loaded plugin contributes,
    and any load errors. Plugins are plain ``.py`` files dropped into the
    directory; the agent loads them on the next task (or immediately after
    "Reload").
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        plugins_dir: str | Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Plugin Manager")
        self.resize(680, 460)
        self.plugins_dir = Path(plugins_dir) if plugins_dir else PLUGINS_DIR
        self._manager = PluginManager(self.plugins_dir)
        self._build_ui()
        self._load()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        intro = QLabel(
            "Plugins add custom tools the agent can call. Drop a .py plugin file "
            "into the plugins directory (see the spec in src/plugins.py); it "
            "declares PLUGIN_NAME, PLUGIN_VERSION, PLUGIN_DESCRIPTION, and a "
            "TOOLS list."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.dir_label = QLabel("")
        self.dir_label.setObjectName("info")
        self.dir_label.setWordWrap(True)
        layout.addWidget(self.dir_label)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Plugin / tool", "Description"])
        self.tree.setColumnWidth(0, 260)
        layout.addWidget(self.tree, 1)

        self.error_label = QLabel("")
        self.error_label.setObjectName("danger")
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)

        buttons = QHBoxLayout()
        open_btn = QPushButton("Open plugins directory")
        open_btn.clicked.connect(self.open_plugins_dir)
        buttons.addWidget(open_btn)

        reload_btn = QPushButton("Reload plugins")
        reload_btn.setObjectName("secondary")
        reload_btn.clicked.connect(self._load)
        buttons.addWidget(reload_btn)

        buttons.addStretch()

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        buttons.addWidget(close_btn)

        layout.addLayout(buttons)

    def _load(self) -> None:
        self._manager.load()
        self.dir_label.setText(
            f"Plugins directory: {self.plugins_dir} "
            f"({len(self._manager.plugins)} plugin(s))"
        )
        self.tree.clear()
        for plugin in sorted(self._manager.plugins, key=lambda p: p.name):
            parent_item = QTreeWidgetItem(
                [
                    f"{plugin.name} (v{plugin.version})",
                    plugin.description or "(no description)",
                ]
            )
            for tool in plugin.tools:
                QTreeWidgetItem(parent_item, [tool.name, tool.description])
            self.tree.addTopLevelItem(parent_item)
        if self._manager.errors:
            lines = []
            for error in self._manager.errors:
                lines.append(str(error))
            self.error_label.setText("Load errors:\n" + "\n".join(lines))
            self.error_label.setVisible(True)
        else:
            self.error_label.clear()
            self.error_label.setVisible(False)
        self.tree.expandAll()

    def open_plugins_dir(self) -> None:
        import subprocess

        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            subprocess.Popen(["explorer", str(self.plugins_dir)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(self.plugins_dir)])
        else:
            subprocess.Popen(["xdg-open", str(self.plugins_dir)])


class SkillCreateDialog(QDialog):
    """Dialog for creating a new skill."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Create Skill")
        self.resize(520, 480)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Skill name (e.g., python-testing)")
        form.addRow("Name", self.name_edit)

        self.desc_edit = QLineEdit()
        self.desc_edit.setPlaceholderText("Brief description of the skill")
        form.addRow("Description", self.desc_edit)

        self.version_edit = QLineEdit("1.0.0")
        form.addRow("Version", self.version_edit)

        self.tools_edit = QLineEdit()
        self.tools_edit.setPlaceholderText("Comma-separated, e.g. read_file, run_command")
        form.addRow("Requires tools", self.tools_edit)

        self.servers_edit = QLineEdit()
        self.servers_edit.setPlaceholderText("Comma-separated, e.g. local-git")
        form.addRow("Requires servers", self.servers_edit)

        self.params_edit = QLineEdit()
        self.params_edit.setPlaceholderText("Comma-separated name:default, e.g. service:api")
        form.addRow("Parameters", self.params_edit)

        layout.addLayout(form)

        layout.addWidget(QLabel("Content (Markdown):"))
        self.content_edit = QPlainTextEdit()
        self.content_edit.setPlaceholderText(
            "Skill instructions and workflow guidance..."
        )
        layout.addWidget(self.content_edit, 1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)
        ok_btn = QPushButton("Create")
        ok_btn.setObjectName("primary")
        ok_btn.clicked.connect(self.accept)
        buttons.addWidget(ok_btn)
        layout.addLayout(buttons)

    def get_data(self) -> dict:
        def _split(text: str) -> list[str]:
            return [x.strip() for x in text.split(",") if x.strip()]

        def _params(text: str) -> list[dict]:
            out = []
            for token in _split(text):
                name, _, default = token.partition(":")
                out.append({"name": name.strip(), "description": "", "default": default.strip()})
            return out

        return {
            "name": self.name_edit.text().strip(),
            "description": self.desc_edit.text().strip(),
            "content": self.content_edit.toPlainText().strip(),
            "version": self.version_edit.text().strip() or "1.0.0",
            "requires_tools": _split(self.tools_edit.text()),
            "requires_servers": _split(self.servers_edit.text()),
            "parameters": _params(self.params_edit.text()),
        }


class SkillEditDialog(QDialog):
    """Dialog for editing a skill."""

    def __init__(
        self, parent: QWidget | None = None, name: str = "", content: str = ""
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edit Skill: {name}")
        self.resize(600, 500)
        self._build_ui()
        self.content_edit.setPlainText(content)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Edit skill content (Markdown with YAML frontmatter):"))
        self.content_edit = QPlainTextEdit()
        layout.addWidget(self.content_edit, 1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)
        ok_btn = QPushButton("Save")
        ok_btn.setObjectName("primary")
        ok_btn.clicked.connect(self.accept)
        buttons.addWidget(ok_btn)
        layout.addLayout(buttons)

    def get_content(self) -> str:
        return self.content_edit.toPlainText()


class SkillRunDialog(QDialog):
    """Fill a parameterized skill's {{placeholders}} and preview the result."""

    def __init__(
        self, parent: QWidget | None, manager: SkillsManager, skill: Skill
    ) -> None:
        super().__init__(parent)
        self._manager = manager
        self._skill = skill
        self.setWindowTitle(f"Run Skill: {skill.name}")
        self.resize(640, 520)
        self._edits: dict[str, QLineEdit] = {}
        self._build_ui()
        self._refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()
        for param in self._skill.parameters:
            edit = QLineEdit(str(param.get("default", "")))
            edit.setPlaceholderText(param.get("description", ""))
            edit.textChanged.connect(self._refresh)
            form.addRow(param["name"], edit)
            self._edits[param["name"]] = edit
        layout.addLayout(form)

        layout.addWidget(QLabel("Preview:"))
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setFont(QFont("Consolas", 10))
        layout.addWidget(self.preview, 1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        copy_btn = QPushButton("Copy to clipboard")
        copy_btn.setObjectName("secondary")
        copy_btn.clicked.connect(self._copy)
        buttons.addWidget(copy_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

    def _values(self) -> dict[str, str]:
        return {
            name: edit.text().strip() for name, edit in self._edits.items()
        }

    def _refresh(self) -> None:
        rendered = self._manager.render_skill(self._skill.name, self._values())
        self.preview.setPlainText(rendered or "")

    def _copy(self) -> None:
        QApplication.clipboard().setText(self.preview.toPlainText())


class SkillMarketplaceDialog(QDialog):
    """Browse curated skills and install them into the skills directory."""

    SKILLS_DIR = APP_DIR / ".opencode" / "skills"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Skill Marketplace")
        self.resize(700, 520)
        self._entries = load_skill_registry()
        self._build_ui()
        self._refresh_installed()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        intro = QLabel(
            "Browse curated skills. Install writes the skill's SKILL.md into "
            "your .opencode/skills directory."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        top = QHBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search skills...")
        self.search_edit.textChanged.connect(self._render)
        top.addWidget(self.search_edit, 1)
        layout.addLayout(top)

        self.list_widget = QListWidget()
        layout.addWidget(self.list_widget, 1)

        self.detail_label = QLabel("")
        self.detail_label.setWordWrap(True)
        self.detail_label.setMaximumHeight(90)
        layout.addWidget(self.detail_label)

        buttons = QHBoxLayout()
        install_btn = QPushButton("Install")
        install_btn.setObjectName("primary")
        install_btn.clicked.connect(self._install_selected)
        buttons.addWidget(install_btn)

        buttons.addStretch()

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

        self.list_widget.currentItemChanged.connect(self._on_select)
        self.list_widget.itemDoubleClicked.connect(self._install_entry)

    def _refresh_installed(self) -> None:
        self._installed = set(installed_skills(self.SKILLS_DIR))
        self._render()

    def _render(self) -> None:
        query = self.search_edit.text().strip().lower()
        self.list_widget.clear()
        for entry in self._entries:
            if query and query not in (
                entry["name"] + " " + entry["title"] + " " + entry["description"]
            ).lower():
                continue
            suffix = " (installed)" if entry["name"] in self._installed else ""
            item = QListWidgetItem(f"{entry['title']}{suffix}")
            item.setData(Qt.ItemDataRole.UserRole, entry)
            self.list_widget.addItem(item)

    def _on_select(self, current, _previous) -> None:
        if current is None:
            self.detail_label.setText("")
            return
        entry = current.data(Qt.ItemDataRole.UserRole)
        bits = [f"Version: {entry.get('version', '1.0.0')}"]
        if entry.get("requires_tools"):
            bits.append("Tools: " + ", ".join(entry["requires_tools"]))
        if entry.get("requires_servers"):
            bits.append("Servers: " + ", ".join(entry["requires_servers"]))
        if entry.get("parameters"):
            params = [f"{p['name']}={p.get('default', '')}" for p in entry["parameters"]]
            bits.append("Params: " + ", ".join(params))
        self.detail_label.setText(
            f"{entry['description']}\n" + "  |  ".join(bits)
        )

    def _current_entry(self) -> dict | None:
        item = self.list_widget.currentItem()
        if item is None:
            return None
        return item.data(Qt.ItemDataRole.UserRole)

    def _install_selected(self) -> None:
        entry = self._current_entry()
        if entry is not None:
            self._install_entry(entry)

    def _install_entry(self, entry: dict) -> None:
        if install_skill(self.SKILLS_DIR, entry):
            self._refresh_installed()
            self.detail_label.setText(f"Installed skill '{entry['name']}'.")
        else:
            QMessageBox.information(
                self,
                "Already installed",
                f"'{entry['name']}' is already installed. "
                "Use the Skills Manager to edit it.",
            )


class ChangeApprovalDialog(QDialog):
    """Shows a unified diff and asks the user to Approve or Reject the change."""

    def __init__(
        self, parent: QWidget | None, diff_text: str, impact_text: str = ""
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Approve file change")
        self.resize(720, 520)
        self.diff_text = diff_text
        self.impact_text = impact_text
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        intro = QLabel("The agent wants to modify a file. Review the diff below:")
        intro.setObjectName("info")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.diff_view = QPlainTextEdit()
        self.diff_view.setReadOnly(True)
        self.diff_view.setFont(QFont("Consolas", 10))
        self.diff_view.setPlainText(self.diff_text)
        layout.addWidget(self.diff_view, 1)

        # Impact analysis section
        if self.impact_text:
            impact_label = QLabel("Impact analysis:")
            impact_label.setObjectName("info")
            impact_label.setWordWrap(True)
            layout.addWidget(impact_label)
            self.impact_view = QPlainTextEdit()
            self.impact_view.setReadOnly(True)
            self.impact_view.setFont(QFont("Consolas", 10))
            self.impact_view.setPlainText(self.impact_text)
            layout.addWidget(self.impact_view, 1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        reject_btn = QPushButton("Reject")
        reject_btn.setObjectName("danger")
        reject_btn.clicked.connect(self.reject)
        buttons.addWidget(reject_btn)
        approve_btn = QPushButton("Approve")
        approve_btn.setObjectName("primary")
        approve_btn.clicked.connect(self.accept)
        buttons.addWidget(approve_btn)
        layout.addLayout(buttons)


class PlanApprovalDialog(QDialog):
    """Shows the agent's plan and asks the user to Approve or Reject."""

    def __init__(self, parent: QWidget | None, plan_text: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Approve plan")
        self.resize(640, 480)
        self.plan_text = plan_text
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        intro = QLabel("The agent has generated a plan. Review it below:")
        intro.setObjectName("info")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.plan_view = QPlainTextEdit()
        self.plan_view.setReadOnly(True)
        self.plan_view.setFont(QFont("Consolas", 10))
        self.plan_view.setPlainText(self.plan_text)
        layout.addWidget(self.plan_view, 1)
        buttons = QHBoxLayout()
        buttons.addStretch()
        reject_btn = QPushButton("Reject")
        reject_btn.setObjectName("danger")
        reject_btn.clicked.connect(self.reject)
        buttons.addWidget(reject_btn)
        approve_btn = QPushButton("Approve")
        approve_btn.setObjectName("primary")
        approve_btn.clicked.connect(self.accept)
        buttons.addWidget(approve_btn)
        layout.addLayout(buttons)


class DecompositionApprovalDialog(QDialog):
    """Shows the agent's task decomposition and asks the user to Approve or Reject."""

    def __init__(self, parent: QWidget | None, decomp_text: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Approve task decomposition")
        self.resize(640, 480)
        self.decomp_text = decomp_text
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        intro = QLabel(
            "The agent has decomposed the task into subtasks. Review them below:"
        )
        intro.setObjectName("info")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.decomp_view = QPlainTextEdit()
        self.decomp_view.setReadOnly(True)
        self.decomp_view.setFont(QFont("Consolas", 10))
        self.decomp_view.setPlainText(self.decomp_text)
        layout.addWidget(self.decomp_view, 1)
        buttons = QHBoxLayout()
        buttons.addStretch()
        reject_btn = QPushButton("Reject")
        reject_btn.setObjectName("danger")
        reject_btn.clicked.connect(self.reject)
        buttons.addWidget(reject_btn)
        approve_btn = QPushButton("Approve")
        approve_btn.setObjectName("primary")
        approve_btn.clicked.connect(self.accept)
        buttons.addWidget(approve_btn)
        layout.addLayout(buttons)


class ShortcutsDialog(QDialog):
    """Shows the keyboard shortcuts available in the app."""

    SHORTCUTS: list[tuple[str, str]] = [
        ("Ctrl+K", "Open the command palette"),
        ("Ctrl+Enter / Ctrl+Return", "Send the current prompt"),
        ("Ctrl+F", "Focus the conversation search box"),
        ("Ctrl+L", "Clear the conversation"),
        ("Ctrl+O", "Choose the agent workspace folder"),
        ("Enter", "Jump to next search match"),
        ("Shift+Enter", "Jump to previous search match"),
        ("F1", "Show this shortcuts cheat sheet"),
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        self.resize(520, 360)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        intro = QLabel("Available keyboard shortcuts in the Shaheen Coding Agent:")
        intro.setObjectName("info")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        table = QTableWidget(len(self.SHORTCUTS), 2)
        table.setHorizontalHeaderLabels(["Shortcut", "Action"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for row, (keys, action) in enumerate(self.SHORTCUTS):
            table.setItem(row, 0, QTableWidgetItem(keys))
            table.setItem(row, 1, QTableWidgetItem(action))
        layout.addWidget(table, 1)
        buttons = QHBoxLayout()
        buttons.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setObjectName("primary")
        close_btn.clicked.connect(self.accept)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)


class CommandPaletteDialog(QDialog):
    """Searchable command palette (Ctrl+K) for quick actions."""

    def __init__(
        self,
        parent: QWidget | None,
        commands: list[tuple[str, Any]],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Command Palette")
        self.resize(540, 420)
        self._commands = commands
        self.selected_title: str | None = None
        self._build_ui()
        self._render("")

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Type a command… (↑/↓ to navigate, Enter to run)")
        self.search.textChanged.connect(self._render)
        self.search.returnPressed.connect(self._run_selected)
        self.search.installEventFilter(self)
        layout.addWidget(self.search)
        self.list_widget = QListWidget()
        self.list_widget.itemActivated.connect(self._run_item)
        layout.addWidget(self.list_widget, 1)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.search.setFocus()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self.search and isinstance(event, QKeyEvent):
            key = event.key()
            if key == Qt.Key.Key_Down:
                row = self.list_widget.currentRow() + 1
                if row < self.list_widget.count():
                    self.list_widget.setCurrentRow(row)
                return True
            if key == Qt.Key.Key_Up:
                row = self.list_widget.currentRow() - 1
                if row >= 0:
                    self.list_widget.setCurrentRow(row)
                return True
        return super().eventFilter(obj, event)

    def _render(self, text: str) -> None:
        needle = text.strip().lower()
        self.list_widget.clear()
        for title, _callback in self._commands:
            if needle in title.lower():
                self.list_widget.addItem(title)
        if self.list_widget.count() == 0:
            placeholder = QListWidgetItem("No matching commands")
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list_widget.addItem(placeholder)
        else:
            self.list_widget.setCurrentRow(0)

    def _run_item(self, item: QListWidgetItem) -> None:
        self._execute(item.text())

    def _run_selected(self) -> None:
        item = self.list_widget.currentItem()
        if item is not None:
            self._execute(item.text())

    def _execute(self, title: str) -> None:
        for item_title, _callback in self._commands:
            if item_title == title:
                self.selected_title = title
                self.accept()
                return


_DARK_QSS = """
    QMainWindow, QWidget { background: #10151d; color: #e7edf5; }
    QLabel#title { font-size: 25px; font-weight: 700; color: #f7f9fc; }
    QLabel#subtitle { color: #8f9bad; margin-bottom: 4px; }
    QFrame#panel { background: #171e28; border: 1px solid #273243; border-radius: 10px; }
    QLabel#sectionHeading { font-size: 16px; font-weight: 650; margin-bottom: 8px; }
    QLabel#info { color: #9ba8ba; padding: 8px 2px; }
    QLabel#warning { color: #f0b46a; background: #2a2013; border: 1px solid #5a4520;
        border-radius: 6px; padding: 8px; }
    QLabel#progress { color: #79b8ff; padding: 4px; }
    QLabel#matchLabel { color: #9ba8ba; }
    QLabel#openFileLabel { color: #9ba8ba; font-size: 12px; }
    QPlainTextEdit, QLineEdit, QListWidget, QComboBox, QSpinBox, QDoubleSpinBox {
        background: #0f141c; border: 1px solid #344258; border-radius: 6px;
        padding: 7px; selection-background-color: #2867a8; }
    QPlainTextEdit:focus, QLineEdit:focus, QListWidget:focus, QComboBox:focus,
    QSpinBox:focus, QDoubleSpinBox:focus { border: 1px solid #4d9de0; }
    QListWidget::item { padding: 7px; } QListWidget::item:selected { background: #28547d; }
    QTableWidget { background: #0f141c; border: 1px solid #344258; gridline-color: #273243; }
    QTableWidget::item { padding: 6px; } QTableWidget::item:selected { background: #28547d; }
    QHeaderView::section { background: #1c2430; color: #9ba8ba; border: 1px solid #273243; padding: 5px; }
    QPushButton { background: #273446; border: 1px solid #3a4a61; border-radius: 6px;
        padding: 7px 11px; font-weight: 600; }
    QPushButton:hover { background: #34455c; } QPushButton:disabled { color: #697487; background: #1c2430; }
    QPushButton#primary { background: #2878c7; border-color: #3b91e5; }
    QPushButton#primary:hover { background: #3388d8; }
    QPushButton#danger { background: #a23a3a; border-color: #c24a4a; }
    QPushButton#danger:hover { background: #b54444; }
    QPushButton#danger:disabled { color: #697487; background: #1c2430; }
    QProgressBar { background: #0f141c; border: 1px solid #344258; border-radius: 4px; height: 8px; }
    QProgressBar::chunk { background: #2878c7; border-radius: 3px; }
    QSplitter::handle { background: transparent; width: 10px; }
    QStatusBar { background: #0d1219; color: #9ba8ba; }
"""

_LIGHT_QSS = """
    QMainWindow, QWidget { background: #f2f5f9; color: #1d2836; }
    QLabel#title { font-size: 25px; font-weight: 700; color: #10161d; }
    QLabel#subtitle { color: #5d6b7d; margin-bottom: 4px; }
    QFrame#panel { background: #ffffff; border: 1px solid #d8dfe8; border-radius: 10px; }
    QLabel#sectionHeading { font-size: 16px; font-weight: 650; margin-bottom: 8px; color: #10161d; }
    QLabel#info { color: #5d6b7d; padding: 8px 2px; }
    QLabel#warning { color: #8a5a00; background: #fdf3dd; border: 1px solid #e8cf96;
        border-radius: 6px; padding: 8px; }
    QLabel#progress { color: #1565b8; padding: 4px; }
    QLabel#matchLabel { color: #5d6b7d; }
    QLabel#openFileLabel { color: #5d6b7d; font-size: 12px; }
    QPlainTextEdit, QLineEdit, QListWidget, QComboBox, QSpinBox, QDoubleSpinBox {
        background: #ffffff; border: 1px solid #c7d0dc; border-radius: 6px;
        padding: 7px; selection-background-color: #bcd8f4; }
    QPlainTextEdit:focus, QLineEdit:focus, QListWidget:focus, QComboBox:focus,
    QSpinBox:focus, QDoubleSpinBox:focus { border: 1px solid #3d8fd4; }
    QListWidget::item { padding: 7px; } QListWidget::item:selected { background: #cde0f4; color: #10161d; }
    QTableWidget { background: #ffffff; border: 1px solid #d8dfe8; gridline-color: #e6ebf1; }
    QTableWidget::item { padding: 6px; } QTableWidget::item:selected { background: #cde0f4; color: #10161d; }
    QHeaderView::section { background: #e9eef4; color: #4a586c; border: 1px solid #d8dfe8; padding: 5px; }
    QPushButton { background: #e8edf3; border: 1px solid #c7d0dc; border-radius: 6px;
        padding: 7px 11px; font-weight: 600; }
    QPushButton:hover { background: #dde4ec; } QPushButton:disabled { color: #9aa6b3; background: #f0f3f6; }
    QPushButton#primary { background: #2878c7; border-color: #3b91e5; color: #ffffff; }
    QPushButton#primary:hover { background: #3388d8; }
    QPushButton#danger { background: #c05252; border-color: #d06a6a; color: #ffffff; }
    QPushButton#danger:hover { background: #d05f5f; }
    QPushButton#danger:disabled { color: #9aa6b3; background: #f0f3f6; }
    QProgressBar { background: #e9eef4; border: 1px solid #d8dfe8; border-radius: 4px; height: 8px; }
    QProgressBar::chunk { background: #2878c7; border-radius: 3px; }
    QSplitter::handle { background: transparent; width: 10px; }
    QStatusBar { background: #e9eef4; color: #4a586c; }
"""

THEMES: dict[str, dict[str, str]] = {
    "dark": {"stylesheet": _DARK_QSS, "highlight": "#3a5a2f", "spinner": "#79b8ff"},
    "light": {"stylesheet": _LIGHT_QSS, "highlight": "#ffe08a", "spinner": "#1a6fd4"},
}

THEME_DISPLAY_NAMES = {"dark": "Dark", "light": "Light"}

# Per-role colors for the modern conversation bubbles, keyed by theme then
# role. label = role chip text, bg = bubble background, border = bubble edge,
# fg = message body text.
_ROLE_STYLES: dict[str, dict[str, dict[str, str]]] = {
    "dark": {
        "You": {
            "label": "#79b8ff",
            "bg": "#142030",
            "border": "#2c4058",
            "fg": "#e7edf5",
        },
        "Agent": {
            "label": "#7ee2a8",
            "bg": "#10241b",
            "border": "#244435",
            "fg": "#e7edf5",
        },
        "Tool": {
            "label": "#c9a6ff",
            "bg": "#1c1731",
            "border": "#382c63",
            "fg": "#ddd4ee",
        },
        "Error": {
            "label": "#ff8f8f",
            "bg": "#2a1618",
            "border": "#572730",
            "fg": "#ffd9db",
        },
    },
    "light": {
        "You": {
            "label": "#1a6fd4",
            "bg": "#e9f2fc",
            "border": "#c2daf2",
            "fg": "#1d2836",
        },
        "Agent": {
            "label": "#1c8a4d",
            "bg": "#e8f7ee",
            "border": "#bce4cd",
            "fg": "#1d2836",
        },
        "Tool": {
            "label": "#7c3aed",
            "bg": "#f1ebfc",
            "border": "#d5c6f2",
            "fg": "#1d2836",
        },
        "Error": {
            "label": "#c0392b",
            "bg": "#fdecea",
            "border": "#efc1bc",
            "fg": "#1d2836",
        },
    },
}

_ROLE_ICONS: dict[str, str] = {
    "You": "💬",
    "Agent": "🤖",
    "Tool": "🛠",
    "Error": "⚠️",
}

# Colors for fenced code blocks inside messages, keyed by theme.
_CODE_STYLES: dict[str, dict[str, str]] = {
    "dark": {"bg": "#0c111a", "fg": "#c9d6e6"},
    "light": {"bg": "#f2f4f8", "fg": "#24344d"},
}

# Triple-backtick fenced code blocks: optional language tag on the opening
# fence, then anything up to the closing fence.
_CODE_FENCE_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)


class BenchmarkDialog(QDialog):
    """Compare speed and quality of locally available GGUF models."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model benchmark")
        self.resize(780, 640)
        self._thread: QThread | None = None
        self._worker: BenchmarkWorker | None = None
        self._history = BenchmarkHistory(BENCHMARK_FILE)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(8)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setPlaceholderText("Select or enter a .gguf path")
        self._populate_models()
        form.addRow("Model", self.model_combo)

        self.context_combo = QComboBox()
        self.context_combo.addItems(["2048", "4096", "8192", "16384", "32768"])
        self.context_combo.setCurrentText("8192")
        form.addRow("Context size", self.context_combo)

        self.gpu_spin = QSpinBox()
        self.gpu_spin.setRange(-1, 200)
        self.gpu_spin.setValue(0)
        self.gpu_spin.setSpecialValueText("All (-1)")
        form.addRow("GPU layers", self.gpu_spin)
        layout.addLayout(form)

        self.run_button = QPushButton("Run benchmark")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self._start_benchmark)
        layout.addWidget(self.run_button)

        self.status = QLabel("Ready")
        self.status.setObjectName("info")
        layout.addWidget(self.status)

        self.results = QPlainTextEdit()
        self.results.setReadOnly(True)
        self.results.setPlaceholderText(
            "Speed and quality results will appear here after a run."
        )
        layout.addWidget(self.results, 1)

        history_heading = QLabel("Previous results")
        history_heading.setObjectName("sectionHeading")
        layout.addWidget(history_heading)

        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(
            ["When", "Model", "Speed", "Quality"]
        )
        self.history_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.history_table)
        self._refresh_history()

    def _populate_models(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        models = [str(p.resolve()) for p in sorted(MODELS_DIR.rglob("*.gguf"))]
        self.model_combo.addItems(models)

    def _start_benchmark(self) -> None:
        path = self.model_combo.currentText().strip()
        if not path:
            QMessageBox.warning(self, "No model", "Choose a .gguf model first.")
            return
        if not Path(path).expanduser().exists():
            QMessageBox.warning(self, "Model not found", f"Cannot find:\n{path}")
            return
        if self._thread is not None:
            return
        self.run_button.setEnabled(False)
        self.status.setText("Loading model and benchmarking…")
        self.results.clear()
        self._thread = QThread(self)
        self._worker = BenchmarkWorker(
            path,
            int(self.context_combo.currentText()),
            self.gpu_spin.value(),
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.step.connect(self.status.setText)
        self._worker.finished.connect(self._on_benchmark_finished)
        self._worker.failed.connect(self._on_benchmark_failed)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _on_benchmark_finished(self, report: dict) -> None:
        self._history.add(report)
        self._refresh_history()
        speed = report.get("speed", {})
        quality = report.get("quality", {})
        samples = quality.get("samples", [])
        lines = [
            f"Model: {report.get('model_path', '')}",
            f"Context: {report.get('context_size')}  |  GPU layers: {report.get('gpu_layers')}",
            f"Load time: {report.get('load_s')}s",
            f"Speed: {format_speed(speed)}",
            f"Quality score: {quality.get('score', 0)}/100",
            "",
            "Quality samples:",
        ]
        for sample in samples:
            mark = "PASS" if sample.get("passed") else "FAIL"
            lines.append(f"  [{mark}] {sample.get('name')}: {sample.get('response', '')[:120]!r}")
        self.results.setPlainText("\n".join(lines))
        self.status.setText("Benchmark finished.")
        self.run_button.setEnabled(True)
        self._teardown_thread()

    def _on_benchmark_failed(self, message: str) -> None:
        self.status.setText("Benchmark failed.")
        self.results.setPlainText(f"Benchmark failed:\n{message}")
        self.run_button.setEnabled(True)
        self._teardown_thread()

    def _teardown_thread(self) -> None:
        thread, self._thread = self._thread, None
        self._worker = None
        if thread is not None:
            thread.quit()

    def _refresh_history(self) -> None:
        self.history_table.setRowCount(0)
        for entry in self._history.entries:
            row = self.history_table.rowCount()
            self.history_table.insertRow(row)
            speed = entry.get("speed", {})
            quality = entry.get("quality", {})
            model = Path(entry.get("model_path", "")).name
            self.history_table.setItem(row, 0, QTableWidgetItem(entry.get("timestamp", "")))
            self.history_table.setItem(row, 1, QTableWidgetItem(model))
            self.history_table.setItem(
                row, 2, QTableWidgetItem(format_speed(speed))
            )
            self.history_table.setItem(
                row, 3, QTableWidgetItem(f"{quality.get('score', 0)}/100")
            )


class AgentBenchDialog(QDialog):
    """Run the standardized coding-task suite against a local model."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Agent benchmark")
        self.resize(780, 640)
        self._thread: QThread | None = None
        self._worker: AgentBenchWorker | None = None
        self._history = AgentBenchHistory(AGENT_BENCH_FILE)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(8)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setPlaceholderText("Select or enter a .gguf path")
        self._populate_models()
        form.addRow("Model", self.model_combo)

        self.context_combo = QComboBox()
        self.context_combo.addItems(["2048", "4096", "8192", "16384", "32768"])
        self.context_combo.setCurrentText("8192")
        form.addRow("Context size", self.context_combo)

        self.gpu_spin = QSpinBox()
        self.gpu_spin.setRange(-1, 200)
        self.gpu_spin.setValue(0)
        self.gpu_spin.setSpecialValueText("All (-1)")
        form.addRow("GPU layers", self.gpu_spin)

        task_count = len(default_suite())
        self.task_label = QLabel(
            f"{task_count} standardized coding tasks, each scored pass/fail on the "
            "resulting workspace (files, contents, and command output)."
        )
        self.task_label.setObjectName("info")
        self.task_label.setWordWrap(True)
        form.addRow("Tasks", self.task_label)
        layout.addLayout(form)

        self.run_button = QPushButton("Run agent benchmark")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self._start)
        layout.addWidget(self.run_button)

        self.status = QLabel("Ready")
        self.status.setObjectName("info")
        layout.addWidget(self.status)

        self.results = QPlainTextEdit()
        self.results.setReadOnly(True)
        self.results.setPlaceholderText(
            "Per-task pass/fail results will appear here after a run."
        )
        layout.addWidget(self.results, 1)

        history_heading = QLabel("Previous results")
        history_heading.setObjectName("sectionHeading")
        layout.addWidget(history_heading)

        self.history_table = QTableWidget(0, 3)
        self.history_table.setHorizontalHeaderLabels(["When", "Model", "Score"])
        self.history_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.history_table)
        self._refresh_history()

    def _populate_models(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        models = [str(p.resolve()) for p in sorted(MODELS_DIR.rglob("*.gguf"))]
        self.model_combo.addItems(models)

    def _start(self) -> None:
        path = self.model_combo.currentText().strip()
        if not path:
            QMessageBox.warning(self, "No model", "Choose a .gguf model first.")
            return
        if not Path(path).expanduser().exists():
            QMessageBox.warning(self, "Model not found", f"Cannot find:\n{path}")
            return
        if self._thread is not None:
            return
        self.run_button.setEnabled(False)
        self.status.setText("Loading model…")
        self.results.clear()
        self._thread = QThread(self)
        self._worker = AgentBenchWorker(
            path,
            int(self.context_combo.currentText()),
            self.gpu_spin.value(),
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.step.connect(self.status.setText)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _on_finished(self, summary: dict) -> None:
        self._history.add(summary)
        self._refresh_history()
        self.results.setPlainText(self._format_report(summary))
        passed = summary.get("passed", 0)
        total = summary.get("total", 0)
        self.status.setText(f"Agent benchmark finished: {passed}/{total} tasks passed.")
        self.run_button.setEnabled(True)
        self._teardown_thread()

    def _on_failed(self, message: str) -> None:
        self.status.setText("Agent benchmark failed.")
        self.results.setPlainText(f"Agent benchmark failed:\n{message}")
        self.run_button.setEnabled(True)
        self._teardown_thread()

    def _teardown_thread(self) -> None:
        thread, self._thread = self._thread, None
        self._worker = None
        if thread is not None:
            thread.quit()

    @staticmethod
    def _format_report(summary: dict) -> str:
        lines = [
            f"Score: {summary.get('score', 0)}/100  "
            f"({summary.get('passed', 0)}/{summary.get('total', 0)} tasks passed)",
            "",
        ]
        for task in summary.get("tasks", []):
            mark = "PASS" if task.get("passed") else "FAIL"
            lines.append(f"[{mark}] {task.get('name')} ({task.get('duration_s')}s)")
            if task.get("error"):
                lines.append(f"      error: {task['error']}")
            for check in task.get("checks", []):
                if not check.get("passed"):
                    lines.append(f"      - {check.get('description')}")
        return "\n".join(lines)

    def _refresh_history(self) -> None:
        self.history_table.setRowCount(0)
        for entry in self._history.entries:
            row = self.history_table.rowCount()
            self.history_table.insertRow(row)
            model = Path(entry.get("model_path", "")).name or "suite"
            self.history_table.setItem(row, 0, QTableWidgetItem(entry.get("timestamp", "")))
            self.history_table.setItem(row, 1, QTableWidgetItem(model))
            self.history_table.setItem(
                row,
                2,
                QTableWidgetItem(
                    f"{entry.get('score', 0)}/100 "
                    f"({entry.get('passed', 0)}/{entry.get('total', 0)})"
                ),
            )


class RegressionDialog(QDialog):
    """Record/replay model-output regression testing."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Regression testing")
        self.resize(800, 660)
        self._thread: QThread | None = None
        self._worker: RegressionWorker | None = None
        self._history = RegressionHistory(REGRESSION_FILE)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(8)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setPlaceholderText("Select or enter a .gguf path")
        self._populate_models()
        form.addRow("Model", self.model_combo)

        self.context_combo = QComboBox()
        self.context_combo.addItems(["2048", "4096", "8192", "16384", "32768"])
        self.context_combo.setCurrentText("8192")
        form.addRow("Context size", self.context_combo)

        self.gpu_spin = QSpinBox()
        self.gpu_spin.setRange(-1, 200)
        self.gpu_spin.setValue(0)
        self.gpu_spin.setSpecialValueText("All (-1)")
        form.addRow("GPU layers", self.gpu_spin)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["normalized", "exact", "similar"])
        form.addRow("Match mode", self.mode_combo)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1.0)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setValue(0.9)
        form.addRow("Similarity threshold", self.threshold_spin)

        golden_row = QWidget()
        golden_layout = QHBoxLayout(golden_row)
        golden_layout.setContentsMargins(0, 0, 0, 0)
        self.golden_edit = QLineEdit(str(REGRESSION_GOLDEN_FILE))
        golden_layout.addWidget(self.golden_edit, 1)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_golden)
        golden_layout.addWidget(browse_btn)
        form.addRow("Golden file", golden_row)
        layout.addLayout(form)

        button_row = QHBoxLayout()
        self.record_button = QPushButton("Record baseline")
        self.record_button.clicked.connect(self._record)
        button_row.addWidget(self.record_button)
        self.run_button = QPushButton("Run regression")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self._run)
        button_row.addWidget(self.run_button)
        layout.addLayout(button_row)

        self.status = QLabel("Ready")
        self.status.setObjectName("info")
        layout.addWidget(self.status)

        self.results = QPlainTextEdit()
        self.results.setReadOnly(True)
        self.results.setPlaceholderText(
            "Per-case pass/fail results will appear here after a run."
        )
        layout.addWidget(self.results, 1)

        history_heading = QLabel("Previous results")
        history_heading.setObjectName("sectionHeading")
        layout.addWidget(history_heading)

        self.history_table = QTableWidget(0, 3)
        self.history_table.setHorizontalHeaderLabels(["When", "Model", "Score"])
        self.history_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.history_table)
        self._refresh_history()

    def _populate_models(self) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        models = [str(p.resolve()) for p in sorted(MODELS_DIR.rglob("*.gguf"))]
        self.model_combo.addItems(models)

    def _browse_golden(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Golden baseline file",
            self.golden_edit.text(),
            "JSON files (*.json);;All files (*)",
        )
        if path:
            self.golden_edit.setText(path)

    def _common_worker(self, mode: str) -> RegressionWorker | None:
        path = self.model_combo.currentText().strip()
        if not path:
            QMessageBox.warning(self, "No model", "Choose a .gguf model first.")
            return None
        if not Path(path).expanduser().exists():
            QMessageBox.warning(self, "Model not found", f"Cannot find:\n{path}")
            return None
        if self._thread is not None:
            return None
        self.record_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.results.clear()
        self._thread = QThread(self)
        self._worker = RegressionWorker(
            mode,
            path,
            int(self.context_combo.currentText()),
            self.gpu_spin.value(),
            self.golden_edit.text().strip(),
            self.mode_combo.currentText(),
            self.threshold_spin.value(),
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.step.connect(self.status.setText)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()
        return self._worker

    def _record(self) -> None:
        self.status.setText("Loading model…")
        self._common_worker("record")

    def _run(self) -> None:
        self.status.setText("Loading model…")
        self._common_worker("replay")

    def _on_finished(self, payload: dict) -> None:
        if payload.get("mode") == "record":
            count = payload.get("total", 0)
            self.results.setPlainText(
                f"Recorded {count} baseline cases to:\n{payload.get('record_path', '')}"
            )
            self.status.setText(f"Baseline recorded ({count} cases).")
        else:
            report = payload.get("report", {})
            self._history.add(report)
            self._refresh_history()
            self.results.setPlainText(format_report(report))
            passed = report.get("passed", 0)
            total = report.get("total", 0)
            self.status.setText(f"Regression finished: {passed}/{total} cases passed.")
        self._reenable_buttons()
        self._teardown_thread()

    def _on_failed(self, message: str) -> None:
        self.status.setText("Regression failed.")
        self.results.setPlainText(f"Regression failed:\n{message}")
        self._reenable_buttons()
        self._teardown_thread()

    def _reenable_buttons(self) -> None:
        self.record_button.setEnabled(True)
        self.run_button.setEnabled(True)

    def _teardown_thread(self) -> None:
        thread, self._thread = self._thread, None
        self._worker = None
        if thread is not None:
            thread.quit()

    def _refresh_history(self) -> None:
        self.history_table.setRowCount(0)
        for entry in self._history.entries:
            row = self.history_table.rowCount()
            self.history_table.insertRow(row)
            model = Path(entry.get("model_path", "")).name or "model"
            self.history_table.setItem(row, 0, QTableWidgetItem(entry.get("timestamp", "")))
            self.history_table.setItem(row, 1, QTableWidgetItem(model))
            self.history_table.setItem(
                row,
                2,
                QTableWidgetItem(
                    f"{entry.get('score', 0)}/100 "
                    f"({entry.get('passed', 0)}/{entry.get('total', 0)})"
                ),
            )


class ModelAdvisorDialog(QDialog):
    """Hardware-aware quantization advice and task-based auto model selection."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model advisor")
        self.resize(660, 620)
        self._history = BenchmarkHistory(BENCHMARK_FILE)
        self._selected_path: str | None = None

        layout = QVBoxLayout(self)

        heading = QLabel("Hardware")
        heading.setObjectName("sectionHeading")
        layout.addWidget(heading)
        self._hw = detect_hardware()
        gpu_text = (
            f"{self._hw.gpu_name} ({self._hw.vram_gb:.1f} GB VRAM)"
            if self._hw.has_gpu
            else "No NVIDIA GPU detected (CPU-only)"
        )
        hw_label = QLabel(
            f"RAM: {self._hw.ram_gb if self._hw.ram_gb is not None else 'unknown'} GB\n"
            f"GPU: {gpu_text}"
        )
        hw_label.setObjectName("info")
        layout.addWidget(hw_label)

        heading2 = QLabel("Quantization advice")
        heading2.setObjectName("sectionHeading")
        layout.addWidget(heading2)

        qform = QFormLayout()
        self.param_spin = QDoubleSpinBox()
        self.param_spin.setRange(0.5, 70.0)
        self.param_spin.setValue(7.0)
        qform.addRow("Model size (B)", self.param_spin)
        recommend_btn = QPushButton("Recommend quantization")
        recommend_btn.clicked.connect(self._recommend)
        qform.addRow("", recommend_btn)
        layout.addLayout(qform)

        self.advice = QLabel("")
        self.advice.setWordWrap(True)
        self.advice.setObjectName("info")
        layout.addWidget(self.advice)

        heading3 = QLabel("Auto-select model")
        heading3.setObjectName("sectionHeading")
        layout.addWidget(heading3)

        self.task_edit = QPlainTextEdit()
        self.task_edit.setPlaceholderText("Describe the task to pick the best model for…")
        self.task_edit.setMaximumHeight(90)
        last_user = next(
            (
                m["content"]
                for m in reversed(getattr(parent, "history", []) or [])
                if m.get("role") == "user"
            ),
            "",
        )
        if last_user:
            self.task_edit.setPlainText(last_user)
        layout.addWidget(self.task_edit)

        pick_row = QHBoxLayout()
        self.pick_button = QPushButton("Find best model")
        self.pick_button.clicked.connect(self._pick_best)
        pick_row.addWidget(self.pick_button)
        self.apply_button = QPushButton("Use selected model")
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self._apply_selected)
        pick_row.addWidget(self.apply_button)
        layout.addLayout(pick_row)

        self.selection = QLabel("")
        self.selection.setWordWrap(True)
        self.selection.setObjectName("info")
        layout.addWidget(self.selection)

    def _recommend(self) -> None:
        params = self.param_spin.value()
        rec = recommend_quantization(self._hw.ram_gb, self._hw.vram_gb, params)
        lines = [rec["reason"]]
        if rec["recommended"]:
            gpu_layers = recommend_gpu_layers(self._hw.vram_gb, rec["size_gb"], 32)
            if gpu_layers == -1:
                lines.append("GPU advice: offload all layers (-1) to VRAM.")
            elif gpu_layers > 0:
                lines.append(f"GPU advice: ~{gpu_layers} of 32 layers fit in VRAM.")
            else:
                lines.append("GPU advice: run on CPU (no GPU VRAM available).")
            lines.append("Also fits: " + ", ".join(rec["fitting"]))
        self.advice.setText("\n".join(lines))

    def _pick_best(self) -> None:
        prompt = self.task_edit.toPlainText().strip()
        models = list_available_models(MODELS_DIR)
        if not prompt or not models:
            self.selection.setText("Enter a task and make sure models are available.")
            self.apply_button.setEnabled(False)
            return
        best = pick_best_model(prompt, models, self._history.entries)
        if best is None:
            self.selection.setText("No models found.")
            self.apply_button.setEnabled(False)
            return
        self._selected_path = best["path"]
        quant = best.get("quant") or "?"
        self.selection.setText(
            f"Task type: {best['task']}\nBest: {best['name']} "
            f"(score {best['score']:.0f}/100, {best['size_mb']:.0f} MB, {quant})"
        )
        self.apply_button.setEnabled(True)

    def _apply_selected(self) -> None:
        parent = self.parent()
        if self._selected_path and parent is not None:
            combo = getattr(parent, "model_box", None)
            if combo is not None:
                combo.setCurrentText(self._selected_path)
        self.accept()


class CreatePrDialog(QDialog):
    """Create a pull request from the current workspace branch."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Create pull request")
        self.resize(560, 460)
        self._thread: QThread | None = None
        self._worker: CreatePrWorker | None = None

        workspace = getattr(parent, "workspace_box", None)
        root = Path(workspace.currentText()).expanduser() if workspace else None
        remote = remote_url(root) if root else None
        repo = parse_remote_url(remote or "") if remote else None

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(8)

        self.repo_edit = QLineEdit(
            "/".join(repo) if repo else "owner/repository"
        )
        form.addRow("Repository", self.repo_edit)
        head = current_branch(root) if root else None
        self.head_edit = QLineEdit(head or "")
        form.addRow("Head (source)", self.head_edit)
        self.base_edit = QLineEdit(default_branch(root) if root else "main")
        form.addRow("Base (target)", self.base_edit)
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("Short, descriptive title")
        form.addRow("Title", self.title_edit)
        layout.addLayout(form)

        body_label = QLabel("Description")
        body_label.setObjectName("sectionHeading")
        layout.addWidget(body_label)
        self.body_edit = QPlainTextEdit()
        self.body_edit.setPlaceholderText(
            "Summarize what this PR does. Drafted from the conversation and "
            "commit history."
        )
        layout.addWidget(self.body_edit)

        messages = [
            m.get("content", "")
            for m in reversed(getattr(parent, "history", []) or [])
            if m.get("role") == "user"
        ]
        if root and messages:
            self.body_edit.setPlainText(draft_body(root, messages=messages))
        elif root:
            self.body_edit.setPlainText(draft_body(root))

        self.create_button = QPushButton("Create pull request")
        self.create_button.setObjectName("primary")
        self.create_button.clicked.connect(self._create)
        layout.addWidget(self.create_button)

        self.status = QLabel("")
        self.status.setObjectName("info")
        layout.addWidget(self.status)

    def _create(self) -> None:
        if self._thread is not None:
            return
        repo_text = self.repo_edit.text().strip().strip("/")
        if "/" not in repo_text:
            self.status.setText("Repository must be owner/repository.")
            return
        owner, repo = repo_text.split("/", 1)
        title = self.title_edit.text().strip()
        head = self.head_edit.text().strip()
        base = self.base_edit.text().strip()
        body = self.body_edit.toPlainText().strip()
        if not title:
            self.status.setText("A title is required.")
            return
        if not head or not base:
            self.status.setText("Head and base branches are required.")
            return
        self.create_button.setEnabled(False)
        self.status.setText("Creating pull request…")
        self._thread = QThread(self)
        self._worker = CreatePrWorker(owner, repo, title, body, head, base)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_created)
        self._worker.failed.connect(self._on_create_failed)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _on_created(self, result: dict) -> None:
        url = result.get("url")
        self.status.setText(f"Created PR #{result.get('number')}: {url}")
        if url:
            webbrowser.open(url)
        self.create_button.setEnabled(True)
        self._teardown_thread()

    def _on_create_failed(self, message: str) -> None:
        self.status.setText(f"Failed: {message}")
        self.create_button.setEnabled(True)
        self._teardown_thread()

    def _teardown_thread(self) -> None:
        thread, self._thread = self._thread, None
        self._worker = None
        if thread is not None:
            thread.quit()


class SessionReplayDialog(QDialog):
    """Browse and step through past agent runs from the audit log."""

    def __init__(self, workspace: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Session replay")
        self.resize(800, 500)
        self.workspace = workspace
        self.audit_path = workspace / ".agent-audit.jsonl"
        self.entries: list[dict[str, Any]] = []
        self.current_index = -1

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Header with file info and controls
        header = QHBoxLayout()
        self.file_label = QLabel("No audit log found")
        self.file_label.setObjectName("info")
        header.addWidget(self.file_label, 1)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self._load_audit)
        header.addWidget(self.refresh_btn)

        layout.addLayout(header)

        # Tool list
        self.list_widget = QListWidget()
        self.list_widget.setAlternatingRowColors(True)
        self.list_widget.currentRowChanged.connect(self._on_selection_changed)
        layout.addWidget(self.list_widget, 1)

        # Detail view
        detail_frame = QFrame()
        detail_frame.setFrameShape(QFrame.Shape.StyledPanel)
        detail_layout = QVBoxLayout(detail_frame)
        self.detail_text = QTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setFont(QFont("Consolas", 9))
        self.detail_text.setMinimumHeight(150)
        detail_layout.addWidget(self.detail_text)
        layout.addWidget(detail_frame)

        # Navigation buttons
        nav = QHBoxLayout()
        self.prev_btn = QPushButton("← Previous")
        self.prev_btn.clicked.connect(self._go_prev)
        self.prev_btn.setEnabled(False)
        nav.addWidget(self.prev_btn)

        self.next_btn = QPushButton("Next →")
        self.next_btn.clicked.connect(self._go_next)
        self.next_btn.setEnabled(False)
        nav.addWidget(self.next_btn)

        nav.addStretch()

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        nav.addWidget(close_btn)
        layout.addLayout(nav)

        self._load_audit()

    def _load_audit(self) -> None:
        self.list_widget.clear()
        self.entries = []
        if not self.audit_path.exists():
            self.file_label.setText(f"No audit log found at {self.audit_path}")
            return
        try:
            with self.audit_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        self.entries.append(entry)
                    except json.JSONDecodeError:
                        continue
        except Exception as exc:
            self.file_label.setText(f"Error reading audit log: {exc}")
            return

        self.file_label.setText(f"{len(self.entries)} tool calls logged")
        for i, entry in enumerate(self.entries):
            ts = entry.get("ts", "?")
            tool = entry.get("tool", "?")
            ok = "✓" if entry.get("ok", False) else "✗"
            elapsed = entry.get("elapsed_ms", 0)
            self.list_widget.addItem(f"{ts}  {ok}  {tool}  ({elapsed} ms)")

        if self.entries:
            self.list_widget.setCurrentRow(0)

    def _on_selection_changed(self, row: int) -> None:
        self.current_index = row
        self.prev_btn.setEnabled(row > 0)
        self.next_btn.setEnabled(row < len(self.entries) - 1)
        if 0 <= row < len(self.entries):
            entry = self.entries[row]
            self.detail_text.setPlainText(json.dumps(entry, indent=2))

    def _go_prev(self) -> None:
        if self.current_index > 0:
            self.list_widget.setCurrentRow(self.current_index - 1)

    def _go_next(self) -> None:
        if self.current_index < len(self.entries) - 1:
            self.list_widget.setCurrentRow(self.current_index + 1)


class PerfDialog(QDialog):
    """Performance profiling dialog showing memory/CPU usage history."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Performance profiling")
        self.resize(600, 450)
        self.max_points = 60  # 2 minutes at 2s interval

        self.mem_history: list[float] = []
        self.cpu_history: list[float] = []
        self.sys_mem_history: list[float] = []
        self.sys_cpu_history: list[float] = []
        self.time_labels: list[str] = []

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Header
        header = QHBoxLayout()
        title = QLabel("Performance profiling")
        title.setObjectName("sectionHeading")
        header.addWidget(title)
        header.addStretch()
        self.clear_btn = QPushButton("Clear history")
        self.clear_btn.clicked.connect(self._clear_history)
        header.addWidget(self.clear_btn)
        layout.addLayout(header)

        # Memory chart area (using text-based visualization)
        self.mem_label = QLabel("Memory: —")
        self.mem_label.setFont(QFont("Consolas", 10))
        layout.addWidget(self.mem_label)

        self.cpu_label = QLabel("CPU: —")
        self.cpu_label.setFont(QFont("Consolas", 10))
        layout.addWidget(self.cpu_label)

        # History text area
        self.history_text = QTextEdit()
        self.history_text.setReadOnly(True)
        self.history_text.setFont(QFont("Consolas", 9))
        self.history_text.setMinimumHeight(200)
        layout.addWidget(self.history_text)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        # Timer for live updates
        self.update_timer = QTimer(self)
        self.update_timer.setInterval(2_000)
        self.update_timer.timeout.connect(self._update)
        self.update_timer.start()
        self._update()

    def _update(self) -> None:
        if psutil is None:
            self.mem_label.setText("Memory: psutil not available")
            return
        try:
            process = psutil.Process()
            mem = process.memory_info()
            mem_mb = mem.rss / (1024 * 1024)
            cpu = process.cpu_percent(interval=None)
            sys_mem = psutil.virtual_memory()
            sys_cpu = psutil.cpu_percent(interval=None)

            self.mem_history.append(mem_mb)
            self.cpu_history.append(cpu)
            self.sys_mem_history.append(sys_mem.percent)
            self.sys_cpu_history.append(sys_cpu)
            self.time_labels.append(time.strftime("%H:%M:%S"))

            # Trim history
            if len(self.mem_history) > self.max_points:
                self.mem_history = self.mem_history[-self.max_points:]
                self.cpu_history = self.cpu_history[-self.max_points:]
                self.sys_mem_history = self.sys_mem_history[-self.max_points:]
                self.sys_cpu_history = self.sys_cpu_history[-self.max_points:]
                self.time_labels = self.time_labels[-self.max_points:]

            # Update labels
            self.mem_label.setText(
                f"Process: {mem_mb:.1f} MB RSS · {cpu:.1f}% CPU"
            )
            self.cpu_label.setText(
                f"System: {sys_mem.percent:.1f}% RAM · {sys_cpu:.1f}% CPU"
            )

            # Update history text
            lines = []
            for i in range(len(self.mem_history)):
                lines.append(
                    f"{self.time_labels[i]}  "
                    f"Proc: {self.mem_history[i]:>7.1f} MB  {self.cpu_history[i]:>5.1f}% CPU  "
                    f"Sys: {self.sys_mem_history[i]:>5.1f}% RAM  {self.sys_cpu_history[i]:>5.1f}% CPU"
                )
            self.history_text.setPlainText("\n".join(lines))
            # Auto-scroll to bottom
            self.history_text.verticalScrollBar().setValue(
                self.history_text.verticalScrollBar().maximum()
            )
        except Exception:
            pass

    def _clear_history(self) -> None:
        self.mem_history.clear()
        self.cpu_history.clear()
        self.sys_mem_history.clear()
        self.sys_cpu_history.clear()
        self.time_labels.clear()
        self.history_text.clear()


class ScriptingConsoleDialog(QDialog):
    """Interactive Python REPL with access to the workspace, agent tools, and app state."""

    def __init__(self, main_window: MainWindow, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Scripting console")
        self.resize(800, 500)
        self.main_window = main_window
        self.locals_dict: dict[str, Any] = {
            "app": main_window,
            "workspace": Path(main_window.workspace_box.currentText().strip()),
            "history": main_window.history,
            "print": self._print,
        }
        self._history: list[str] = []
        self._history_index = -1
        self._output_lines: list[str] = []

        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        # Output area
        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(QFont("Consolas", 10))
        self.output.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        layout.addWidget(self.output, 1)

        # Input area
        input_layout = QHBoxLayout()
        self.prompt_label = QLabel(">>>")
        self.prompt_label.setFont(QFont("Consolas", 10))
        input_layout.addWidget(self.prompt_label)

        self.input = QLineEdit()
        self.input.setFont(QFont("Consolas", 10))
        self.input.returnPressed.connect(self._execute)
        input_layout.addWidget(self.input, 1)

        layout.addLayout(input_layout)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        clear_btn = QPushButton("Clear output")
        clear_btn.clicked.connect(self.output.clear)
        btn_row.addWidget(clear_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        self._print("Scripting console ready. Available variables:")
        self._print("  app        -> MainWindow instance")
        self._print("  workspace  -> Path to current workspace")
        self._print("  history    -> Conversation history list")
        self._print("  print()    -> prints to this console")
        self._print("")

    def get_output(self) -> str:
        """Return the full console output as a string (works in tests)."""
        return "\n".join(self._output_lines)

    def _print(self, *args: Any, sep: str = " ", end: str = "\n") -> None:
        text = sep.join(str(a) for a in args) + end
        line = text.rstrip("\n")
        self._output_lines.append(line)
        # Use setPlainText with accumulated text for better test compatibility
        current = self.output.toPlainText()
        self.output.setPlainText(current + text.rstrip("\n"))

    def _execute(self, code: str | None = None) -> None:
        if code is None:
            code = self.input.text()
        if not code.strip():
            return
        self.input.clear()
        self._history.append(code)
        self._history_index = len(self._history)
        self.input.clear()

        self._print(">>> " + code)

        # Prepare execution context
        exec_locals = dict(self.locals_dict)
        exec_locals["_"] = exec_locals.get("_", None)

        try:
            # Try to eval first (for expressions)
            result = eval(code, {"__builtins__": __builtins__}, exec_locals)
            if result is not None:
                self._print(repr(result))
                exec_locals["_"] = result
        except SyntaxError:
            # Not an expression, try exec
            try:
                exec(code, {"__builtins__": __builtins__}, exec_locals)
            except Exception as e:
                self._print(f"Error: {e}")
        except Exception as e:
            self._print(f"Error: {e}")

        self._print("")

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Up and self._history:
            self._history_index = max(0, self._history_index - 1)
            self.input.setText(self._history[self._history_index])
        elif event.key() == Qt.Key.Key_Down and self._history:
            self._history_index = min(len(self._history), self._history_index + 1)
            if self._history_index >= len(self._history):
                self.input.clear()
                self._history_index = len(self._history)
            else:
                self.input.setText(self._history[self._history_index])
        else:
            super().keyPressEvent(event)


class MainWindow(QMainWindow):
    task_requested = Signal(dict)
    force_reload_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.history: list[dict[str, str]] = []
        self.settings_dialog: SettingsDialog | None = None
        self.model_box: QComboBox
        self.workspace_box: QComboBox
        self.api_key_edit: QLineEdit
        self.base_url_edit: QLineEdit
        self._model_load_dialog: QProgressDialog | None = None
        self._search_matches: list[tuple[int, int]] = []
        self._search_index: int = -1
        self._stream_active: bool = False
        self._stream_block_start: int = 0
        self._stream_parts: list[str] = []
        self._stream_start_time: float | None = None  # monotonic time of first token
        self._transcript_blocks: list[tuple[str, str]] = []
        self.last_file_path: str | None = None
        self._theme: str = "dark"
        self._highlight_color: QColor = QColor(THEMES["dark"]["highlight"])
        self._models_workers: list[_ModelsDetectWorker] = []
        self._models_fetch_token = 0
        self._models_cache: dict[str, dict[str, Any]] = {}
        self._hardware_info: Any = None  # cached HardwareInfo from detect_hardware()
        self._faster_model_alternatives: list[dict[str, Any]] = []
        self._provider_keys: dict[str, str] = {}  # per-provider API keys
        self._legacy_key: str = ""  # fallback from the old single-key format
        self.setWindowTitle("Shaheen Coding Agent")
        self.resize(1180, 760)
        self.setMinimumSize(850, 600)
        self._build_ui()
        self._apply_style()
        self._start_worker()
        self._load_state()
        self._load_credentials()
        self._load_models_cache()
        self._start_file_indexer()
        self.refresh_models()
        self._start_perf_timer()

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(18, 16, 18, 16)
        root_layout.setSpacing(12)
        title = QLabel("Shaheen Coding Agent")
        title.setObjectName("title")
        subtitle = QLabel(
            "Private desktop coding assistant powered by a local GGUF model"
        )
        subtitle.setObjectName("subtitle")
        root_layout.addWidget(title)
        root_layout.addWidget(subtitle)
        self.settings_dialog = SettingsDialog(self)
        self._bind_settings_widgets()
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._settings_panel())
        splitter.addWidget(self._chat_panel())
        splitter.setSizes([345, 805])
        root_layout.addWidget(splitter, 1)
        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready")
        # Performance monitoring label in status bar
        self.perf_label = QLabel("📊 —")
        self.perf_label.setObjectName("perfLabel")
        self.statusBar().addPermanentWidget(self.perf_label)
        # Scripting console button in status bar
        self.script_btn = QPushButton("🐍 Console")
        self.script_btn.setToolTip("Open scripting console (Ctrl+Shift+P)")
        self.script_btn.clicked.connect(self._open_scripting_console)
        self.statusBar().addPermanentWidget(self.script_btn)
        # Now that the main-page widgets exist, apply the active provider
        # preset so the base URL and suggested model are pre-filled.
        self.settings_dialog._on_cloud_provider_changed(
            self.settings_dialog.cloud_provider_combo.currentIndex()
        )
        # Keep the main-page model box in sync with the Settings
        # provider list (presets + user-added endpoints). _populate_cloud_providers
        # emits cloud_providers_changed whenever the list changes (add/remove/
        # edit/load); a plain selection change updates the fields only and must
        # not repopulate the main page.
        sd = self.settings_dialog
        sd.cloud_providers_changed.connect(self._mirror_cloud_providers)

    def _bind_settings_widgets(self) -> None:
        """Alias the Settings dialog's widgets so the rest of the app (state
        persistence, tests, command palette) keeps using the same attributes."""
        sd = self.settings_dialog
        assert sd is not None
        self.context_box = sd.context_box
        self.gpu_layers = sd.gpu_layers
        self.api_key_edit = sd.api_key_edit
        self.base_url_edit = sd.base_url_edit
        self.routing_check = sd.routing_check
        self.small_model_combo = sd.small_model_combo
        self.routing_threshold = sd.routing_threshold
        self.max_steps = sd.max_steps
        self.temperature = sd.temperature
        self.planning_mode = sd.planning_mode
        self.self_correct = sd.self_correct
        self.chain_of_thought = sd.chain_of_thought
        self.task_decomposition = sd.task_decomposition
        self.max_retries = sd.max_retries
        self.theme_box = sd.theme_box
        self.ssh_host_edit = sd.ssh_host_edit
        self.ssh_port_spin = sd.ssh_port_spin
        self.ssh_user_edit = sd.ssh_user_edit
        self.ssh_key_edit = sd.ssh_key_edit
        self.ssh_root_edit = sd.ssh_root_edit
        sd.model_downloaded.connect(self.select_downloaded_model)

    def _settings_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setMaximumWidth(410)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        heading_row = QHBoxLayout()
        heading = QLabel("Chat")
        heading.setObjectName("sectionHeading")
        heading_row.addWidget(heading)
        heading_row.addStretch()
        settings_button = QPushButton()
        settings_button.setObjectName("settingsButton")
        settings_button.setIcon(_gear_icon())
        settings_button.setIconSize(QSize(20, 20))
        settings_button.setFixedSize(40, 40)
        settings_button.setToolTip("Open settings")
        settings_button.clicked.connect(lambda: self.open_settings())
        heading_row.addWidget(settings_button)
        layout.addLayout(heading_row)

        form = QFormLayout()
        form.setSpacing(10)
        self.provider_box = QComboBox()
        self.provider_box.setToolTip("Choose a model provider")
        self.provider_box.currentIndexChanged.connect(self._on_provider_changed)
        form.addRow("Provider", self.provider_box)

        self.model_box = QComboBox()
        self.model_box.setEditable(False)
        self.model_box.setToolTip("Select a model from the chosen provider")
        self.model_box.currentIndexChanged.connect(self._on_model_changed)
        # Configure the line-edit placeholder (only reachable once editable):
        # flip editable on, set the placeholder, restore read-only.
        self.model_box.setEditable(True)
        self.model_box.lineEdit().setPlaceholderText("Search or type a model ID…")
        self.model_box.setEditable(False)
        self.model_spinner = _Spinner()
        self.model_spinner.setToolTip("Loading models…")
        self.model_retry_button = QPushButton("Retry")
        self.model_retry_button.setToolTip("Try fetching the provider's model list again")
        self.model_retry_button.setVisible(False)
        self.model_retry_button.clicked.connect(self._retry_cloud_models_fetch)
        model_row = QWidget()
        model_layout = QHBoxLayout(model_row)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_layout.addWidget(self.model_box, 1)
        model_layout.addSpacing(4)
        model_layout.addWidget(self.model_spinner)
        model_layout.addWidget(self.model_retry_button)
        form.addRow("Model", model_row)

        # Warn when the selected local model is likely to be impractically
        # slow (very-low-bit quant, or too large for the GPU/RAM), and offer
        # faster alternatives from the installed models.
        self.model_warning = QLabel("")
        self.model_warning.setObjectName("warning")
        self.model_warning.setWordWrap(True)
        self.model_warning.setVisible(False)
        form.addRow("", self.model_warning)
        self.faster_model_button = QPushButton("Choose a faster model…")
        self.faster_model_button.setVisible(False)
        self.faster_model_button.clicked.connect(self._pick_faster_local_model)
        form.addRow("", self.faster_model_button)

        # Detailed reason when a cloud provider's model fetch fails (401 vs
        # timeout vs unreachable), so the failure is self-explanatory.
        self.model_fetch_error = QLabel("")
        self.model_fetch_error.setObjectName("warning")
        self.model_fetch_error.setWordWrap(True)
        self.model_fetch_error.setVisible(False)
        form.addRow("", self.model_fetch_error)

        self.workspace_box = QComboBox()
        self.workspace_box.setEditable(True)
        self.workspace_box.addItem(str(DEFAULT_WORKSPACE.resolve()))
        workspace_row = QWidget()
        workspace_layout = QHBoxLayout(workspace_row)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.addWidget(self.workspace_box, 1)
        browse_workspace = QPushButton("Browse")
        browse_workspace.clicked.connect(self.browse_workspace)
        workspace_layout.addWidget(browse_workspace)
        form.addRow("Workspace", workspace_row)
        layout.addLayout(form)

        layout.addSpacing(8)
        graph_row = QHBoxLayout()
        self.graph_status = QLabel("Graph: not indexed")
        self.graph_status.setObjectName("info")
        graph_row.addWidget(self.graph_status, 1)
        layout.addLayout(graph_row)
        index_row = QHBoxLayout()
        self.file_index_status = QLabel("Indexing…")
        self.file_index_status.setObjectName("info")
        index_row.addWidget(self.file_index_status, 1)
        layout.addLayout(index_row)

        layout.addStretch()
        info = QLabel(
            "Select a model and workspace above, then start a conversation. "
            "All other options, actions, and the GGUF model search live in Settings."
        )
        info.setObjectName("info")
        info.setWordWrap(True)
        layout.addWidget(info)
        clear = QPushButton("Clear conversation")
        clear.clicked.connect(self.clear_conversation)
        layout.addWidget(clear)
        return panel

    def _on_provider_changed(self, idx: int) -> None:
        """Populate model box based on the selected provider."""
        self._populate_model_box_for_provider()
        self._sync_settings_provider_selection()

    def _sync_settings_provider_selection(self) -> None:
        """Mirror the main-page provider onto the Settings provider list.

        The Settings combo drives the visible API-key / base-URL fields, so when
        the user picks a provider on the main page the Settings fields must show
        that provider's data (or the user would edit a different provider's key
        than the one being sent). Local (GGUF) has no Settings counterpart.
        """
        provider = self.provider_box.currentText()
        if provider == "Local (GGUF)":
            return
        sd = self.settings_dialog
        if sd is None:
            return
        row = sd.cloud_provider_combo.findText(provider)
        if row >= 0 and sd.cloud_provider_combo.currentIndex() != row:
            sd.cloud_provider_combo.setCurrentIndex(row)

    def _populate_provider_box(self) -> None:
        """Fill provider_box with Local + cloud providers."""
        current_text = self.provider_box.currentText()
        self.provider_box.blockSignals(True)
        self.provider_box.clear()
        self.provider_box.addItem("Local (GGUF)", {"type": "local"})
        src = self.settings_dialog.cloud_provider_combo
        for i in range(src.count()):
            provider_name = src.itemText(i)
            provider_data = src.itemData(i) or {}
            self.provider_box.addItem(provider_name, {
                "type": "cloud",
                "provider": provider_name,
                "base_url": provider_data.get("base_url", ""),
                "model": provider_data.get("model", ""),
            })
        # Restore selection: keep the currently selected provider when it still
        # exists (a Settings edit must never yank the main page back to the
        # startup-restored provider). Only when nothing is selected yet (first
        # population at startup) apply the saved choice.
        idx = self.provider_box.findText(current_text)
        if idx < 0:
            if getattr(self, "_restore_model_type", None) == "cloud":
                idx = self.provider_box.findText(
                    getattr(self, "_restore_cloud_provider", "")
                )
            if idx < 0 and self.provider_box.count() > 0:
                idx = 0
        self.provider_box.setCurrentIndex(idx)
        self.provider_box.blockSignals(False)
        self._on_provider_changed(self.provider_box.currentIndex())

    def _populate_model_box_for_provider(self) -> None:
        """Fill model_box with models available for the selected provider."""
        provider_data = self.provider_box.currentData()
        if not provider_data:
            return
        current_data = self.model_box.currentData()
        self._set_model_fetch_error_visible(False)  # a fresh selection clears old errors
        self.model_box.blockSignals(True)
        self.model_box.clear()

        if provider_data.get("type") == "local":
            self.model_box.setEditable(False)
            self.model_spinner.stop()
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            local_models = [str(path.resolve()) for path in sorted(MODELS_DIR.rglob("*.gguf"))]
            for path in local_models:
                self.model_box.addItem(f"\U0001f4c1  {Path(path).name}", {"type": "local", "path": path})
            if not local_models:
                self.model_box.addItem(
                    "(No local models — use Settings → GGUF Models or Browse)",
                    {"type": "local", "path": ""},
                )
        else:
            # Cloud model IDs can be typed directly when an endpoint is slow or
            # down (Nvidia's /models is notoriously slow), so the editable box
            # never leaves the user stuck without a usable model.
            self.model_box.setEditable(True)
            # Start with the provider's default model, then fill in the full
            # advertised model list from the background fetch (below).
            default_model = provider_data.get("model", "")
            if default_model:
                self._add_cloud_model_item(default_model)
            else:
                self.model_box.addItem(
                    "(Loading models…)",
                    {
                        "type": "cloud",
                        "provider": provider_data.get("provider", ""),
                        "base_url": provider_data.get("base_url", ""),
                        "model": "",
                    },
                )
            if self.isVisible():
                self._start_cloud_models_fetch(provider_data)

        self._ensure_restore_model_present()
        self._restore_model_box_selection(current_data)
        self.model_box.blockSignals(False)
        self._on_model_changed(self.model_box.currentIndex())

    def _current_model_data(self) -> dict[str, Any] | None:
        """The model entry that would be sent, honoring a manually typed cloud
        model ID on the editable cloud combo."""
        data = self.model_box.currentData()
        if data and data.get("type") == "cloud" and self.model_box.isEditable():
            typed = self.model_box.currentText().strip()
            item_text = self.model_box.itemText(self.model_box.currentIndex())
            if typed and typed != item_text and not typed.startswith("("):
                provider_data = self.provider_box.currentData() or {}
                data = {
                    "type": "cloud",
                    "provider": provider_data.get("provider", ""),
                    "base_url": provider_data.get("base_url", ""),
                    "model": typed,
                }
        return data

    def _ensure_restore_model_present(self) -> None:
        """Re-add the saved cloud model so it survives restarts even when the
        endpoint's list is slow/offline (a manually typed ID is not otherwise
        in the freshly built box)."""
        if getattr(self, "_restore_model_type", None) != "cloud":
            return
        model = getattr(self, "_restore_cloud_model", "")
        if not model or model.startswith("("):
            return
        for i in range(self.model_box.count()):
            data = self.model_box.itemData(i)
            if data and data.get("model") == model:
                return
        self._add_cloud_model_item(model)

    def _restore_model_box_selection(self, current_data: dict[str, Any] | None) -> bool:
        """Re-apply the previously selected model, else the saved choice, else 0."""
        if current_data:
            for i in range(self.model_box.count()):
                if self.model_box.itemData(i) == current_data:
                    self.model_box.setCurrentIndex(i)
                    return True
        if self._restore_model_selection():
            return True
        if self.model_box.count() > 0:
            self.model_box.setCurrentIndex(0)
            return True
        return False

    def _add_cloud_model_item(self, model_id: str) -> None:
        """Add one cloud model entry carrying its provider/base URL for sending."""
        provider_data = self.provider_box.currentData() or {}
        self.model_box.addItem(model_id, {
            "type": "cloud",
            "provider": provider_data.get("provider", ""),
            "base_url": provider_data.get("base_url", ""),
            "model": model_id,
        })

    def _start_cloud_models_fetch(self, provider_data: dict[str, Any]) -> None:
        """Fetch the selected cloud provider's advertised models in the background."""
        base_url = provider_data.get("base_url", "")
        if not base_url:
            return
        # Every in-flight worker stays referenced in a list: dropping the last
        # Python reference to a QThread while its run() is still executing
        # aborts the whole process ("QThread: Destroyed while thread is still
        # running"). This method runs on every provider change / list edit, so
        # the previous worker may well still be running.
        for worker in self._models_workers:
            if worker._base_url == base_url and worker.isRunning():
                return
        cached = self._models_cache.get(base_url)
        if cached and cached.get("models"):
            # Cache hit: fill the model list immediately, no network fetch.
            self.model_spinner.stop()
            self._fill_cloud_model_box(provider_data, cached["models"])
            return
        self.model_spinner.start()
        self._models_fetch_token += 1
        token = self._models_fetch_token
        provider_name = provider_data.get("provider", "")
        # Custom/local endpoints can be slow to answer (cold servers, model
        # list rebuilds), so allow a generous timeout instead of failing with
        # a misleading "check the API key" error after 5s. The fetch uses the
        # selected provider's own stored API key, not a global field.
        worker = _ModelsDetectWorker(
            base_url, self._provider_key(provider_name), timeout=30.0
        )
        self._models_workers.append(worker)
        worker.done.connect(
            lambda url, error, ids: self._on_cloud_models_fetched(
                token, provider_name, error, ids
            )
        )
        worker.finished.connect(self._on_models_fetch_finished)
        worker.start()

    def _on_models_fetch_finished(self) -> None:
        """Drop the finished worker reference once its thread has stopped."""
        worker = self.sender()
        if worker is not None and worker in self._models_workers:
            self._models_workers.remove(worker)

    def _on_cloud_models_fetched(
        self, token: int, provider_name: str, error: str, model_ids: list[str]
    ) -> None:
        """Replace the model box with the provider's advertised models.

        Stale results (a newer provider was selected meanwhile) are ignored.
        """
        if token != self._models_fetch_token:
            return
        provider_data = self.provider_box.currentData()
        if not provider_data or provider_data.get("type") != "cloud":
            return
        if provider_data.get("provider", "") != provider_name:
            return
        if error or not model_ids:
            # For known unreachable endpoints (e.g. Nvidia from blocked
            # networks), fall back to the bundled catalog so the user still
            # gets a usable list instead of a dead-end error.
            base_url = provider_data.get("base_url", "")
            model_ids, used_fallback = fallback_models(base_url, error, model_ids)
            if used_fallback:
                self._store_models_cache(base_url, model_ids)
                self._fill_cloud_model_box(provider_data, model_ids)
                self._set_model_fetch_error_visible(
                    True,
                    "Couldn't reach Nvidia's server — showing the built-in "
                    "Nvidia model catalog.",
                )
                self.model_spinner.stop()
                return
            current_data = self.model_box.currentData()
            default_model = provider_data.get("model", "")
            if default_model:
                ids = [default_model]
            else:
                ids = [
                    "(Type a model name above or Retry)"
                    if error
                    else "(No models reported by the endpoint)"
                ]
            self._rebuild_cloud_model_box(ids, current_data)
            # Show the detailed reason (401 vs timeout vs unreachable) under
            # the model box plus a Retry button; empty result lists are not an
            # error, so only timeouts/refusals get the affordance.
            self._set_model_fetch_error_visible(bool(error), error)
        else:
            self._store_models_cache(provider_data.get("base_url", ""), model_ids)
            self._fill_cloud_model_box(provider_data, model_ids)
        self.model_spinner.stop()

    def _set_model_fetch_error_visible(self, visible: bool, error: str = "") -> None:
        """Show/hide the model-fetch error label and Retry button."""
        fetch_error = getattr(self, "model_fetch_error", None)
        if fetch_error is not None:
            if visible and error:
                fetch_error.setText("\u26a0\ufe0f " + self._describe_fetch_error(error))
            fetch_error.setVisible(visible)
        retry = getattr(self, "model_retry_button", None)
        if retry is not None:
            retry.setVisible(visible)

    def _retry_cloud_models_fetch(self) -> None:
        """Re-run the model-list fetch for the currently selected provider."""
        provider_data = self.provider_box.currentData()
        if not provider_data or provider_data.get("type") != "cloud":
            return
        self._set_model_fetch_error_visible(False)
        self._start_cloud_models_fetch(provider_data)

    def _fill_cloud_model_box(
        self, provider_data: dict[str, Any], model_ids: list[str]
    ) -> None:
        """Fill the model box from a provider's model list (default first, deduped)."""
        self._set_model_fetch_error_visible(False)  # a successful fetch clears old errors
        current_data = self.model_box.currentData()
        default_model = provider_data.get("model", "")
        ids = [default_model] if default_model else []
        ids.extend(model_ids)
        self._rebuild_cloud_model_box(ids, current_data)

    def _rebuild_cloud_model_box(
        self, model_ids: list[str], current_data: dict[str, Any] | None
    ) -> None:
        """Rebuild the cloud model box from model IDs (deduped), preserving a
        model the user typed while a fetch was in flight.

        ``model_ids`` may contain placeholder texts starting with ``(`` — those
        are inserted with an empty ``model`` so nothing usable is selected.
        """
        typed = (
            self.model_box.currentText().strip()
            if self.model_box.isEditable()
            else ""
        )
        self.model_box.blockSignals(True)
        self.model_box.clear()
        seen: set[str] = set()
        for model_id in model_ids:
            text = str(model_id).strip()
            if not text:
                continue
            if text.startswith("("):
                self.model_box.addItem(
                    text,
                    {
                        "type": "cloud",
                        "provider": (self.provider_box.currentData() or {}).get("provider", ""),
                        "base_url": (self.provider_box.currentData() or {}).get("base_url", ""),
                        "model": "",
                    },
                )
                continue
            if text in seen:
                continue
            seen.add(text)
            self._add_cloud_model_item(text)
        typed_index = -1
        if typed and not typed.startswith("("):
            if typed not in seen:
                self._add_cloud_model_item(typed)
                seen.add(typed)
            for i in range(self.model_box.count()):
                data = self.model_box.itemData(i)
                if data and data.get("model") == typed:
                    typed_index = i
                    break
        self._ensure_restore_model_present()
        if typed_index >= 0:
            self.model_box.setCurrentIndex(typed_index)
        else:
            self._restore_model_box_selection(current_data)
        self.model_box.blockSignals(False)
        self._on_model_changed(self.model_box.currentIndex())

    def _store_models_cache(self, base_url: str, model_ids: list[str]) -> None:
        """Remember a provider's fetched model list for later use."""
        self._cache_provider_models(base_url, model_ids)

    def _cache_provider_models(
        self, base_url: str, model_ids: list[str] | None
    ) -> None:
        """Persist a provider's model list so selecting it later is instant.

        Populated both by main-page background fetches and by the "Detect"
        button in the provider edit dialog; the main window serves the list
        from this cache instead of re-fetching the endpoint.
        """
        if not base_url or not model_ids:
            return
        self._models_cache[base_url] = {
            "models": sorted(set(str(m) for m in model_ids)),
            "fetched_at": time.time(),
        }
        self._save_models_cache()

    def _load_models_cache(self) -> None:
        """Load the persisted per-provider model-list cache (best-effort)."""
        try:
            data = json.loads(MODELS_CACHE_FILE.read_text(encoding="utf-8"))
            providers = data.get("providers", {})
            if not isinstance(providers, dict):
                self._models_cache = {}
            else:
                self._models_cache = {
                    str(base_url): {
                        "models": [
                            str(m)
                            for m in entry.get("models", [])
                            if isinstance(m, str)
                        ],
                        "fetched_at": float(entry.get("fetched_at", 0.0)),
                    }
                    for base_url, entry in providers.items()
                    if isinstance(entry, dict)
                }
        except Exception:
            self._models_cache = {}
        # Seed from saved provider profiles too: a provider's "Detect" run is
        # stored in its profile, so even a missing/cleared cache file still
        # serves the list instantly when the provider is selected.
        sd = getattr(self, "settings_dialog", None)
        if sd is not None:
            for entry in sd.user_cloud_providers():
                base_url = str(entry.get("base_url", "")).strip().rstrip("/")
                models = entry.get("models") or []
                if base_url and models and base_url not in self._models_cache:
                    self._models_cache[base_url] = {
                        "models": sorted(
                            set(str(m) for m in models if str(m).strip())
                        ),
                        "fetched_at": 0.0,
                    }

    def _save_models_cache(self) -> None:
        """Persist the per-provider model-list cache (best-effort)."""
        try:
            MODELS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            MODELS_CACHE_FILE.write_text(
                json.dumps(
                    {"providers": self._models_cache},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.debug("Failed to save models cache: %s", exc)

    def showEvent(self, event: QShowEvent) -> None:
        """Start filling cloud models once the window becomes visible."""
        super().showEvent(event)
        self._maybe_fetch_cloud_models()

    def _maybe_fetch_cloud_models(self) -> None:
        provider_data = self.provider_box.currentData()
        if not provider_data or provider_data.get("type") != "cloud":
            return
        base_url = provider_data.get("base_url", "")
        if any(
            worker._base_url == base_url and worker.isRunning()
            for worker in self._models_workers
        ):
            # A fetch for this provider is already in flight (e.g. the window
            # was just restored from minimize); don't start another.
            return
        self._start_cloud_models_fetch(provider_data)

    def _restore_model_selection(self) -> bool:
        """Apply the saved model choice if its provider/model still exists."""
        restore_type = getattr(self, "_restore_model_type", None)
        if restore_type == "local":
            path = getattr(self, "_restore_model_path", "")
            for i in range(self.model_box.count()):
                data = self.model_box.itemData(i)
                if data and data.get("type") == "local" and data.get("path") == path:
                    self.model_box.setCurrentIndex(i)
                    return True
        elif restore_type == "cloud":
            provider = getattr(self, "_restore_cloud_provider", "")
            model = getattr(self, "_restore_cloud_model", "")
            for i in range(self.model_box.count()):
                data = self.model_box.itemData(i)
                if (
                    data
                    and data.get("type") == "cloud"
                    and data.get("provider") == provider
                    and (not model or data.get("model") == model)
                ):
                    self.model_box.setCurrentIndex(i)
                    return True
        return False

    def _on_model_changed(self, idx: int) -> None:
        """Enable/disable local-model controls based on selection."""
        data = self._current_model_data()
        is_cloud = data is not None and data.get("type") == "cloud"
        self.gpu_layers.setEnabled(not is_cloud)
        self.routing_check.setEnabled(not is_cloud)
        self.small_model_combo.setEnabled(not is_cloud)
        self.routing_threshold.setEnabled(not is_cloud)
        self._update_model_speed_warning()
        if self.settings_dialog is not None:
            self.settings_dialog.refresh_gpu_layers_advice()

    def _update_model_speed_warning(self) -> None:
        """Show a warning when the selected local model is likely to be slow.

        Assesses the model filename against the detected hardware (quantization
        quality, fit in GPU VRAM / RAM) and offers a one-click switch to
        faster installed models.
        """
        warning = getattr(self, "model_warning", None)
        button = getattr(self, "faster_model_button", None)
        if warning is None or button is None:
            return
        data = self.model_box.currentData()
        if not data or data.get("type") != "local" or not data.get("path"):
            warning.setVisible(False)
            button.setVisible(False)
            return
        if self._hardware_info is None:
            self._hardware_info = detect_hardware()
        assessment = assess_speed_risk(Path(data["path"]).name, self._hardware_info)
        risk = assessment.get("risk")
        if not risk:
            warning.setVisible(False)
            button.setVisible(False)
            return
        icon = "\u26a0\ufe0f" if risk == "high" else "\u2139\ufe0f"
        warning.setText(f"{icon} {assessment.get('reason', '')}")
        warning.setVisible(True)
        self._faster_model_alternatives = self._local_model_alternatives(data["path"])
        button.setVisible(bool(self._faster_model_alternatives))

    def _local_model_alternatives(self, current_path: str) -> list[dict[str, Any]]:
        """Installed models that are not high-risk and differ from the current one.

        Known-parameter models come first, ordered by size (smaller = faster).
        """
        current = str(Path(current_path).resolve())
        candidates: list[dict[str, Any]] = []
        for model in list_available_models(MODELS_DIR):
            if model["path"] == current:
                continue
            assessment = assess_speed_risk(model["name"], self._hardware_info)
            if assessment.get("risk") == "high":
                continue
            candidates.append({**model, "risk": assessment.get("risk")})
        candidates.sort(
            key=lambda m: (
                m.get("params_b") is None,
                m.get("params_b") or 999,
                m.get("size_mb") or 0,
            )
        )
        return candidates[:6]

    @Slot()
    def _pick_faster_local_model(self) -> None:
        """Open the faster-model picker and switch when the user chooses one."""
        alternatives = getattr(self, "_faster_model_alternatives", []) or []
        if not alternatives:
            return
        dialog = _FasterModelDialog(alternatives, self)
        if dialog.exec() and dialog.selected_path:
            self._select_local_model(dialog.selected_path)

    def _mirror_cloud_providers(self) -> None:
        """Refresh provider box when cloud providers change in settings."""
        self._populate_provider_box()

    def _export_config(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Configuration", str(STATE_FILE), "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            state = self._state_dict()
            out_path = Path(path)
            out_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            self.statusBar().showMessage(f"Configuration exported to {out_path}", 3000)
        except Exception as exc:
            QMessageBox.warning(self, "Export error", f"Failed to export configuration:\n{exc}")

    def _import_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Configuration", str(STATE_FILE), "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            # Validate required keys
            for key in ("model_path", "workspace", "context_size", "gpu_layers", "max_steps", "temperature", "theme"):
                if key not in data:
                    raise KeyError(f"Missing required key: {key}")
            # Replace the current conversation with the imported one instead of
            # appending to it: drop any live stream, then reset history and the
            # transcript so _load_state renders only the imported messages.
            self._close_stream_block(keep_text=False)
            self._reset_conversation()
            self._load_state(data)
            self._save_state()  # rewrite with new data to ensure consistency
            self.statusBar().showMessage("Configuration imported successfully", 3000)
        except Exception as exc:
            QMessageBox.warning(self, "Import error", f"Failed to import configuration:\n{exc}")

    def _export_conversation(self) -> None:
        """Save the current conversation as a portable, shareable chat session."""
        if not self.history:
            QMessageBox.information(
                self, "Export conversation", "Nothing to export yet — the conversation is empty."
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Conversation",
            "conversation.chat.json",
            "Chat session (*.chat.json);;JSON files (*.json)",
        )
        if not path:
            return
        try:
            doc = {
                "app": "AI-Agent",
                "format": "chat-session",
                "version": 1,
                "exported_at": datetime.now().isoformat(timespec="seconds"),
                "history": list(self.history),
            }
            Path(path).write_text(
                json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self.statusBar().showMessage(
                f"Conversation exported ({len(self.history)} messages)", 4000
            )
        except Exception as exc:
            QMessageBox.warning(self, "Export error", f"Failed to export conversation:\n{exc}")

    def _import_conversation(self) -> None:
        """Load a saved chat session, replacing the current conversation."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Conversation",
            "",
            "Chat session (*.chat.json);;JSON files (*.json)",
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:
            QMessageBox.warning(self, "Import error", f"Not a valid JSON file:\n{exc}")
            return
        history = _validate_chat_history(data)
        if not history:
            QMessageBox.warning(
                self,
                "Import error",
                "The file does not contain a usable conversation. Expected a chat "
                "session (Export chat) or a config export carrying a 'history' list.",
            )
            return
        # Replace the current conversation instead of appending to it: drop any
        # live stream, then reset history and the transcript before re-rendering
        # the imported messages.
        self._close_stream_block(keep_text=False)
        self._reset_conversation()
        self.history = history
        for msg in self.history:
            role = "You" if msg["role"] == "user" else "Agent"
            self._append_message(role, msg["content"])
        self._save_state()
        self.statusBar().showMessage(f"Conversation imported ({len(history)} messages)", 4000)

    def _open_session_replay(self) -> None:
        """Open the session replay dialog for the current workspace."""
        workspace_text = self.workspace_box.currentText().strip()
        if not workspace_text:
            QMessageBox.information(
                self, "Session replay", "No workspace selected."
            )
            return
        workspace = Path(workspace_text).expanduser()
        if not workspace.exists():
            QMessageBox.warning(
                self, "Session replay", f"Workspace not found: {workspace}"
            )
            return
        dlg = SessionReplayDialog(workspace, self)
        dlg.exec()

    def _open_scripting_console(self) -> None:
        """Open the scripting console REPL."""
        dlg = ScriptingConsoleDialog(self, self)
        dlg.exec()

    def _on_ssh_connect(self) -> None:
        host = self.ssh_host_edit.text().strip()
        port = self.ssh_port_spin.value()
        user = self.ssh_user_edit.text().strip()
        key = self.ssh_key_edit.text().strip()
        root = self.ssh_root_edit.text().strip() or "/"
        if not host or not user:
            QMessageBox.warning(self, "SSH settings", "Host and username are required.")
            return
        # Set environment variables for the SSH server to pick up
        os.environ["SSH_HOST"] = host
        os.environ["SSH_PORT"] = str(port)
        os.environ["SSH_USERNAME"] = user
        if key:
            os.environ["SSH_KEY_FILENAME"] = key
        else:
            os.environ.pop("SSH_KEY_FILENAME", None)
        os.environ["SSH_ROOT"] = root
        # The local-ssh MCP server already runs as a subprocess with the env it
        # saw at launch, so it must be restarted for the new settings to apply.
        server_name: str | None = "local-ssh"
        worker = getattr(self, "worker", None)
        client = getattr(worker, "_mcp_client", None)
        loop = getattr(worker, "_mcp_loop", None)
        if client is not None and loop is not None:
            server_name = (
                "local-ssh"
                if "local-ssh" in client._server_configs
                else next(iter(client._server_configs), None)
            )
            if server_name is not None:
                try:
                    future = asyncio.run_coroutine_threadsafe(
                        client.reconnect_server(server_name), loop
                    )
                    ok = future.result(timeout=10)
                except Exception:
                    ok = False
                if not ok:
                    QMessageBox.warning(
                        self,
                        "SSH workspace",
                        f"Configured SSH connection, but the {server_name} MCP server "
                        f"could not be reconnected. Restart the app to apply the settings.",
                    )
                    return
        QMessageBox.information(
            self,
            "SSH workspace",
            f"SSH connection configured:\n"
            f"Host: {host}\n"
            f"Port: {port}\n"
            f"User: {user}\n"
            f"Root: {root}\n"
            f"Environment variables set"
            + (f" and {server_name} server reconnected." if server_name else "."),
        )

    def _chat_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        heading = QLabel("Conversation")
        heading.setObjectName("sectionHeading")
        layout.addWidget(heading)
        self.transcript = QTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText(
            "Choose a local GGUF model, then describe what you want built or fixed."
        )
        self.transcript.document().setDocumentMargin(14)
        chat_splitter = QSplitter(Qt.Orientation.Vertical)
        chat_splitter.addWidget(self.transcript)
        tool_panel = QWidget()
        tool_layout = QVBoxLayout(tool_panel)
        tool_layout.setContentsMargins(0, 8, 0, 0)
        tool_layout.setSpacing(4)
        tool_heading = QLabel("Tool calls")
        tool_heading.setObjectName("sectionHeading")
        tool_layout.addWidget(tool_heading)
        self.tool_tree = QTreeWidget()
        self.tool_tree.setHeaderLabels(["Tool", "Arguments / Result"])
        self.tool_tree.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.tool_tree.header().setStretchLastSection(True)
        self.tool_tree.setAlternatingRowColors(True)
        self.tool_tree.setFont(QFont("Consolas", 9))
        tool_layout.addWidget(self.tool_tree)
        chat_splitter.addWidget(tool_panel)
        chat_splitter.setSizes([340, 170])
        layout.addWidget(chat_splitter, 1)
        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.export_chat_button = QPushButton("Export chat")
        self.export_chat_button.setToolTip(
            "Save the current conversation as a portable chat-session file"
        )
        self.export_chat_button.clicked.connect(self._export_conversation)
        action_row.addWidget(self.export_chat_button)
        self.import_chat_button = QPushButton("Import chat")
        self.import_chat_button.setToolTip(
            "Load a saved chat-session file, replacing the current conversation"
        )
        self.import_chat_button.clicked.connect(self._import_conversation)
        action_row.addWidget(self.import_chat_button)
        self.replay_button = QPushButton("Replay session")
        self.replay_button.setToolTip(
            "Browse and step through past agent runs from the audit log"
        )
        self.replay_button.clicked.connect(self._open_session_replay)
        action_row.addWidget(self.replay_button)
        self.open_editor_button = QPushButton("Open in editor")
        self.open_editor_button.setToolTip(
            "Open the last file the agent worked on in your default editor"
        )
        self.open_editor_button.setEnabled(False)
        self.open_editor_button.clicked.connect(self.open_last_file_in_editor)
        action_row.addWidget(self.open_editor_button)
        self.last_file_label = QLabel("No file touched yet")
        self.last_file_label.setObjectName("openFileLabel")
        self.last_file_label.setWordWrap(True)
        action_row.addWidget(self.last_file_label, 1)
        layout.addLayout(action_row)
        search_row = QHBoxLayout()
        search_row.setSpacing(6)
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search conversation…")
        self.search_box.textChanged.connect(self.on_search_text_changed)
        self.search_box.returnPressed.connect(self.find_next_match)
        search_row.addWidget(self.search_box, 1)
        self.match_label = QLabel("")
        self.match_label.setObjectName("matchLabel")
        self.match_label.setMinimumWidth(40)
        self.match_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        search_row.addWidget(self.match_label)
        prev_btn = QPushButton("↑")
        prev_btn.setToolTip("Previous match (Shift+Enter)")
        prev_btn.setMaximumWidth(34)
        prev_btn.clicked.connect(self.find_prev_match)
        search_row.addWidget(prev_btn)
        next_btn = QPushButton("↓")
        next_btn.setToolTip("Next match (Enter)")
        next_btn.setMaximumWidth(34)
        next_btn.clicked.connect(self.find_next_match)
        search_row.addWidget(next_btn)
        clear_btn = QPushButton("✕")
        clear_btn.setToolTip("Clear search")
        clear_btn.setMaximumWidth(34)
        clear_btn.clicked.connect(self.clear_search)
        search_row.addWidget(clear_btn)
        layout.addLayout(search_row)
        self.progress = QLabel("Ready")
        self.progress.setObjectName("progress")
        self.progress.setWordWrap(True)
        layout.addWidget(self.progress)
        input_row = QHBoxLayout()
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText(
            "Example: Inspect this project, add a health endpoint, and write tests.\n(Ctrl+Enter to send)"
        )
        self.prompt.setMaximumHeight(110)
        input_row.addWidget(self.prompt, 1)
        send_column = QVBoxLayout()
        send_column.setSpacing(6)
        self.send_button = QPushButton("Send")
        self.send_button.setObjectName("primary")
        self.send_button.setMinimumSize(100, 44)
        self.send_button.clicked.connect(self.send_prompt)
        send_column.addWidget(self.send_button)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("danger")
        self.stop_button.setMinimumSize(100, 0)
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_task)
        send_column.addWidget(self.stop_button)
        input_row.addLayout(send_column)
        layout.addLayout(input_row)
        # Ctrl+Enter / Ctrl+Return to send
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            sc = QShortcut(QKeySequence(keys), self.prompt)
            sc.activated.connect(self.send_prompt)
        # Ctrl+F focuses search; Escape clears it.
        self._search_shortcut = QShortcut(QKeySequence("Ctrl+F"), self)
        self._search_shortcut.activated.connect(self.focus_search)
        # Ctrl+K opens the command palette; Ctrl+L clears the conversation;
        # Ctrl+O picks the workspace folder.
        self._palette_shortcut = QShortcut(QKeySequence("Ctrl+K"), self)
        self._palette_shortcut.activated.connect(self.open_command_palette)
        self._clear_shortcut = QShortcut(QKeySequence("Ctrl+L"), self)
        self._clear_shortcut.activated.connect(self.clear_conversation)
        self._workspace_shortcut = QShortcut(QKeySequence("Ctrl+O"), self)
        self._workspace_shortcut.activated.connect(self.browse_workspace)
        # Ctrl+Shift+P opens the scripting console.
        self._script_shortcut = QShortcut(QKeySequence("Ctrl+Shift+P"), self)
        self._script_shortcut.activated.connect(self._open_scripting_console)
        # F1 shows the keyboard shortcuts cheat sheet.
        self._help_shortcut = QShortcut(QKeySequence("F1"), self)
        self._help_shortcut.activated.connect(self.show_shortcuts_help)
        return panel

    @Slot()
    def focus_search(self) -> None:
        self.search_box.setFocus()
        self.search_box.selectAll()

    @Slot()
    def show_shortcuts_help(self) -> None:
        """Show a dialog listing the available keyboard shortcuts."""
        dialog = ShortcutsDialog(self)
        dialog.exec()

    @Slot()
    def open_command_palette(self) -> None:
        """Open a searchable command palette (Ctrl+K) for quick actions."""
        commands: list[tuple[str, Any]] = [
            ("Clear conversation", self.clear_conversation),
            ("Export conversation", self._export_conversation),
            ("Import conversation", self._import_conversation),
            ("Replay session", self._open_session_replay),
            ("Performance profiling", self.open_perf_dialog),
            ("Scripting console", self._open_scripting_console),
            ("Focus conversation search", self.focus_search),
            ("Show keyboard shortcuts", self.show_shortcuts_help),
        ]
        if self.send_button.isEnabled():
            commands.append(("Send prompt", self.send_prompt))
        else:
            commands.append(("Stop agent", self.stop_task))
        commands += [
            ("Open settings", lambda: self.open_settings("general")),
            ("Search & download GGUF models", lambda: self.open_settings("models")),
            ("Run model benchmark", self.open_benchmark),
            ("Open model advisor", self.open_model_advisor),
            ("Run agent benchmark", self.open_agent_bench),
            ("Run regression testing", self.open_regression),
            ("Create pull request", self.open_create_pr),
            ("Configure MCP servers", self.open_mcp_config),
            ("Manage skills", self.open_skills_manager),
            ("Manage plugins", self.open_plugins),
            ("Analyze project graph", self.analyze_project_graph),
            ("Reindex workspace", self.reindex_workspace),
            ("Refresh models folder", self.refresh_models),
            ("Choose workspace folder", self.browse_workspace),
            ("Toggle theme", self._toggle_theme),
            ("Toggle planning mode", self.planning_mode.toggle),
            ("Toggle self-correction", self.self_correct.toggle),
            ("Toggle chain-of-thought", self.chain_of_thought.toggle),
            ("Toggle task decomposition", self.task_decomposition.toggle),
        ]
        dialog = CommandPaletteDialog(self, commands)

        def _run_selected(_code: int) -> None:
            title = dialog.selected_title
            if not title:
                return
            for item_title, callback in commands:
                if item_title == title:
                    callback()
                    return

        # Run the chosen command after the palette has fully closed so
        # commands that open their own dialogs do not stack modals.
        dialog.finished.connect(_run_selected)
        dialog.exec()

    def _toggle_theme(self) -> None:
        current = self.theme_box.currentText()
        self.theme_box.setCurrentText("Dark" if current == "Light" else "Light")

    def _start_worker(self) -> None:
        self.worker_thread = QThread(self)
        self.worker = AgentWorker()
        self.worker.moveToThread(self.worker_thread)
        self.task_requested.connect(self.worker.run_task)
        self.force_reload_requested.connect(self.worker.force_reload)
        self.worker.step.connect(self.on_step)
        self.worker.tool_step.connect(self.on_tool_step)
        self.worker.tool_attempt.connect(self.on_tool_attempt)
        self.worker.token_stream.connect(self.on_token_stream)
        self.worker.completed.connect(self.on_completed)
        self.worker.failed.connect(self.on_failed)
        self.worker.mcp_status.connect(self.on_mcp_status)
        self.worker.change_pending.connect(self.on_change_pending)
        self.worker.model_load_started.connect(self.on_model_load_started)
        self.worker.plan_requested.connect(self.on_plan_requested)
        self.worker.decomposition_requested.connect(self.on_decomposition_requested)
        self.worker_thread.start()

        # Periodically ping MCP servers and auto-heal downed ones; the status
        # bar shows per-server latency. The check runs on the MCP loop so the
        # UI stays responsive even if a server wedges.
        self._mcp_health_timer = QTimer(self)
        self._mcp_health_timer.setInterval(30_000)
        self._mcp_health_timer.timeout.connect(self.worker.check_mcp_health)
        self._mcp_health_timer.start()

    def _start_file_indexer(self) -> None:
        """Start the background workspace file indexer thread."""
        self._file_index_thread = QThread(self)
        self._file_index_worker = FileIndexWorker()
        self._file_index_worker.moveToThread(self._file_index_thread)
        self._file_index_worker.status.connect(self.on_file_index_status)
        self._file_index_thread.start()
        # Rebuild the index when the user picks a different workspace.
        self.workspace_box.activated.connect(self._index_current_workspace)
        # Keep the index fresh so new/changed/removed files are picked up.
        self._file_index_timer = QTimer(self)
        self._file_index_timer.setInterval(60_000)
        self._file_index_timer.timeout.connect(self._file_index_worker.refresh)
        self._file_index_timer.start()
        self._index_current_workspace()

    def _start_perf_timer(self) -> None:
        """Start the performance monitoring timer (updates every 2 seconds)."""
        if psutil is None:
            return
        self._perf_timer = QTimer(self)
        self._perf_timer.setInterval(2_000)
        self._perf_timer.timeout.connect(self._update_perf_stats)
        self._perf_timer.start()
        # Initial update
        self._update_perf_stats()

    def _update_perf_stats(self) -> None:
        """Update the status bar with current memory/CPU usage."""
        if psutil is None:
            return
        try:
            process = psutil.Process()
            mem = process.memory_info()
            mem_mb = mem.rss / (1024 * 1024)
            cpu = process.cpu_percent(interval=None)
            # Also get system-wide stats
            sys_mem = psutil.virtual_memory()
            sys_cpu = psutil.cpu_percent(interval=None)
            self.perf_label.setText(
                f"📊 {mem_mb:.0f} MB · {cpu:.0f}% CPU · "
                f"Sys: {sys_mem.percent:.0f}% RAM · {sys_cpu:.0f}% CPU"
            )
        except Exception:
            pass

    @Slot()
    def open_perf_dialog(self) -> None:
        """Open the performance profiling dialog."""
        dlg = PerfDialog(self)
        dlg.exec()

    def _index_current_workspace(self) -> None:
        text = self.workspace_box.currentText().strip()
        if text:
            self._file_index_worker.set_workspace(text)

    @Slot()
    def reindex_workspace(self) -> None:
        self.file_index_status.setText("Indexing…")
        self._index_current_workspace()

    @Slot(str)
    def on_file_index_status(self, text: str) -> None:
        self.file_index_status.setText(text)

    @Slot(str)
    def on_mcp_status(self, text: str) -> None:
        self.statusBar().showMessage(text, 5000)

    @Slot(str)
    def on_model_load_started(self, summary: str) -> None:
        """Show an indeterminate progress dialog while the model loads from disk."""
        self._model_load_dialog = QProgressDialog(summary, "", 0, 0, self)
        self._model_load_dialog.setWindowTitle("Loading model")
        self._model_load_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self._model_load_dialog.setMinimumWidth(420)
        self._model_load_dialog.setCancelButton(None)
        self._model_load_dialog.setValue(0)
        self._model_load_dialog.show()

    @Slot(str)
    def on_change_pending(self, preview_text: str) -> None:
        """Show the change for review and resolve the worker's approval request."""
        # Split diff and impact analysis
        if "\n---\nImpact analysis:" in preview_text:
            parts = preview_text.split("\n---\nImpact analysis:", 1)
            diff_text = parts[0]
            impact_text = "\n---\nImpact analysis:" + parts[1]
        else:
            diff_text = preview_text
            impact_text = ""

        dialog = ChangeApprovalDialog(self, diff_text, impact_text)
        decision = dialog.exec()
        self.worker.resolve_change(decision == QDialog.DialogCode.Accepted)

    @Slot(str)
    def on_plan_requested(self, plan_text: str) -> None:
        """Show the plan for review and resolve the worker's approval request."""
        dialog = PlanApprovalDialog(self, plan_text)
        decision = dialog.exec()
        self.worker.resolve_plan(decision == QDialog.DialogCode.Accepted)

    @Slot(str)
    def on_decomposition_requested(self, decomp_text: str) -> None:
        """Show the decomposition for review and resolve the worker's approval request."""
        dialog = DecompositionApprovalDialog(self, decomp_text)
        decision = dialog.exec()
        self.worker.resolve_decomposition(decision == QDialog.DialogCode.Accepted)

    @Slot()
    def open_settings(self, tab: str | None = None) -> None:
        """Open the multi-tab Settings dialog, optionally on a named tab."""
        if self.settings_dialog is None:
            return
        tab_keys = {
            "general": 0,
            "cloud": 1,
            "appearance": 2,
            "ssh": 3,
            "models": 4,
            "tools": 5,
        }
        if tab in tab_keys:
            self.settings_dialog.tabs.setCurrentIndex(tab_keys[tab])
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()

    @Slot(str)
    def select_downloaded_model(self, path: str) -> None:
        self.refresh_models()
        self._select_local_model(path)
        self.statusBar().showMessage("Downloaded model selected", 5000)

    def _select_local_model(self, path: str) -> None:
        """Switch to the local provider and select the given .gguf path."""
        local_idx = self.provider_box.findText("Local (GGUF)")
        if local_idx >= 0:
            self.provider_box.setCurrentIndex(local_idx)
        model_path = str(Path(path).expanduser().resolve())
        for i in range(self.model_box.count()):
            data = self.model_box.itemData(i)
            if data and data.get("type") == "local" and data.get("path") == model_path:
                self.model_box.setCurrentIndex(i)
                return
        self.model_box.addItem(f"\U0001f4c1  {Path(model_path).name}", {"type": "local", "path": model_path})
        self.model_box.setCurrentIndex(self.model_box.count() - 1)

    @Slot()
    def open_mcp_config(self) -> None:
        """Open MCP server configuration dialog."""
        dialog = MCPConfigDialog(self)
        dialog.exec()

    @Slot()
    def open_skills_manager(self) -> None:
        """Open skills manager dialog."""
        dialog = SkillsManagerDialog(self)
        dialog.exec()

    @Slot()
    def open_plugins(self) -> None:
        """Open the plugin manager dialog."""
        dialog = PluginsDialog(self)
        dialog.exec()

    @Slot()
    def open_benchmark(self) -> None:
        """Open the model benchmark dialog."""
        dialog = BenchmarkDialog(self)
        dialog.exec()

    @Slot()
    def open_agent_bench(self) -> None:
        """Open the agent benchmark dialog (standardized coding tasks)."""
        dialog = AgentBenchDialog(self)
        dialog.exec()

    @Slot()
    def open_regression(self) -> None:
        """Open the record/replay model-output regression testing dialog."""
        dialog = RegressionDialog(self)
        dialog.exec()

    @Slot()
    def open_model_advisor(self) -> None:
        """Open the model advisor dialog (hardware, quant, auto-select)."""
        dialog = ModelAdvisorDialog(self)
        dialog.exec()

    @Slot()
    def open_create_pr(self) -> None:
        """Open the pull request creation dialog for the current workspace."""
        dialog = CreatePrDialog(self)
        dialog.exec()

    def refresh_models(self) -> None:
        self._populate_provider_box()
        # Also refresh small_model_combo for routing
        current_small = self.small_model_combo.currentText().strip()
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        models = [str(path.resolve()) for path in sorted(MODELS_DIR.rglob("*.gguf"))]
        self.small_model_combo.clear()
        self.small_model_combo.addItems(models)
        if current_small:
            self.small_model_combo.setCurrentText(current_small)
        self.statusBar().showMessage(f"Found {len(models)} GGUF model(s)", 4000)

    @Slot()
    def browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose GGUF model",
            str(MODELS_DIR),
            "GGUF models (*.gguf);;All files (*)",
        )
        if path:
            self._select_local_model(path)

    @Slot()
    def browse_workspace(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Choose agent workspace", self.workspace_box.currentText()
        )
        if path:
            self.workspace_box.setCurrentText(path)
            self._index_current_workspace()

    @Slot()
    def send_prompt(self) -> None:
        if not self.send_button.isEnabled():
            # A task is already running (button is disabled while busy); ignore
            # stray Ctrl+Enter so the worker never runs two agents at once.
            return
        prompt = self.prompt.toPlainText().strip()
        workspace_text = self.workspace_box.currentText().strip()
        if not prompt:
            return
        model_data = self._current_model_data()
        is_cloud = model_data is not None and model_data.get("type") == "cloud"
        if is_cloud:
            missing = self._missing_cloud_settings()
            if missing:
                QMessageBox.warning(
                    self,
                    "Cloud settings required",
                    f"Enter the {missing} in Settings → Providers.",
                )
                return
            model_path = ""
            cloud_model = model_data.get("model", "")
            base_url = model_data.get("base_url", "")
        else:
            model_data = self.model_box.currentData() or {}
            model_path = Path(model_data.get("path", "")).expanduser()
            if not model_path.is_file():
                QMessageBox.warning(
                    self, "Model not found", "Choose an existing local .gguf model file."
                )
                return
            cloud_model = ""
            base_url = ""
        if not workspace_text:
            QMessageBox.warning(
                self, "Workspace required", "Choose an agent workspace folder."
            )
            return
        workspace = Path(workspace_text).expanduser()
        workspace.mkdir(parents=True, exist_ok=True)
        request = self._build_request(
            prompt, str(workspace), str(model_path) if not is_cloud else ""
        )
        if is_cloud:
            request["provider"] = CLOUD_PROVIDER
            request["cloud_model"] = cloud_model
            # The provider's base URL and API key live on the selected entry;
            # override whatever the Settings fields currently hold.
            request["base_url"] = base_url
            request["api_key"] = self._provider_key(model_data.get("provider", ""))
        else:
            routed = self._route_model_path(prompt, str(model_path))
            if routed != str(model_path):
                request["model_path"] = routed
                request["routed_to_small"] = True
                self.statusBar().showMessage("Routed to small model", 3000)
        self.history.append({"role": "user", "content": prompt})
        self._append_message("You", prompt)
        self.prompt.clear()
        self._set_busy(True)
        self.task_requested.emit(request)
        self._save_state()

    @staticmethod
    def _endpoint_needs_key(base_url: str) -> bool:
        """Hosted endpoints need an API key; local ones (Ollama, LM Studio, …) don't."""
        return endpoint_needs_key(base_url)

    @staticmethod
    def _describe_fetch_error(error: str) -> str:
        """Human-readable explanation of a failed /models fetch."""
        text = (error or "").strip()
        low = text.lower()
        if "401" in text:
            return (
                "The endpoint rejected the API key (401 Unauthorized). Check the "
                "key for this provider in Settings → Providers."
            )
        if "403" in text:
            return (
                "The endpoint refused access (403 Forbidden) — the key may lack "
                "permission."
            )
        if "404" in text:
            return (
                "The endpoint was not found (404). Check the base URL — it should "
                "end in /v1 or /v1/models."
            )
        if "timeout" in low:
            return (
                "The endpoint did not respond in time (timeout). It may be offline "
                "or slow — try again."
            )
        if "connect" in low:
            return (
                "Could not connect to the endpoint. Check the base URL and your "
                "network connection."
            )
        if "invalid key" in low:
            return (
                "The endpoint rejected the API key. Check the key for this "
                "provider in Settings → Providers."
            )
        return f"Error: {text[:200]}"

    def _missing_cloud_settings(self) -> str | None:
        """Return the name of the first missing setting for the selected cloud
        provider, or None. Validates the selected entry's own data (which is
        what gets sent) rather than the Settings fields, so a custom provider
        chosen on the main page never reports a false "base URL" error."""
        model_data = self._current_model_data()
        if not model_data or model_data.get("type") != "cloud":
            return None
        base_url = (model_data.get("base_url") or "").strip()
        if not base_url:
            return "base URL"
        if not (model_data.get("model") or "").strip():
            return "cloud model name"
        if self._endpoint_needs_key(base_url) and not self._provider_key(
            model_data.get("provider", "")
        ):
            return "API key"
        return None

    def _route_model_path(self, prompt: str, main_model_path: str) -> str:
        """Route a prompt to the small model when routing is on and it is simple."""
        if self.routing_check.isChecked():
            small = self.small_model_combo.currentText().strip()
            if (
                small
                and Path(small).expanduser().is_file()
                and not classify_complexity(prompt, self.routing_threshold.value())
            ):
                return str(Path(small).expanduser().resolve())
        return main_model_path

    def _build_request(
        self, prompt: str, workspace: str, model_path: str
    ) -> dict[str, Any]:
        """Build the task request dict shared by send_prompt and tests."""
        return {
            "model_path": model_path,
            "workspace": workspace,
            "context_size": int(self.context_box.currentText()),
            "gpu_layers": self.gpu_layers.value(),
            "max_steps": self.max_steps.value(),
            "temperature": self.temperature.value(),
            "prompt": prompt,
            "history": self.history[-10:],
            "planning_mode": self.planning_mode.isChecked(),
            "self_correct": self.self_correct.isChecked(),
            "max_retries": self.max_retries.value(),
            "chain_of_thought": self.chain_of_thought.isChecked(),
            "task_decomposition": self.task_decomposition.isChecked(),
            "file_index": (
                self._file_index_worker.index
                if getattr(self, "_file_index_worker", None)
                else None
            ),
            "api_key": self.api_key_edit.text().strip(),
            "base_url": self.base_url_edit.text().strip(),
        }

    @Slot(str)
    def on_step(self, text: str) -> None:
        self.progress.setText(text)
        self.statusBar().showMessage(text)
        if text == "Model loaded.":
            self._close_model_load_dialog()

    def _close_model_load_dialog(self) -> None:
        dialog = getattr(self, "_model_load_dialog", None)
        if dialog is not None:
            self._model_load_dialog = None
            dialog.close()
            dialog.deleteLater()

    @Slot(str, str, str)
    def on_tool_step(self, label: str, _label_a: str, _label_b: str) -> None:
        self._close_stream_block(keep_text=False)
        self._append_message("Tool", label)
        self._track_last_file(label)

    @Slot(str, str, str, bool, int)
    def on_tool_attempt(
        self,
        tool_name: str,
        args_repr: str,
        result_text: str,
        ok: bool,
        attempt_index: int,
    ) -> None:
        """Log an executed tool attempt into the collapsible tool-call tree.

        The first attempt of a call creates a top-level node; retries of the
        same call nest underneath it so each call is one collapsible branch.
        """
        last = (
            self.tool_tree.topLevelItem(self.tool_tree.topLevelItemCount() - 1)
            if self.tool_tree.topLevelItemCount()
            else None
        )
        top = (
            last
            if attempt_index > 0 and last is not None and last.text(0) == tool_name
            else None
        )
        if top is None:
            top = QTreeWidgetItem(self.tool_tree, [tool_name, self._preview(args_repr)])
            top.setToolTip(1, args_repr)
        tag = f"result {attempt_index + 1}" if attempt_index else "result"
        color = QColor("#2e7d32") if ok else QColor("#c62828")
        mark = "✓" if ok else "✗"
        args_child = QTreeWidgetItem(top, ["args", args_repr])
        args_child.setToolTip(1, args_repr)
        result_child = QTreeWidgetItem(
            top, [f"{mark} {tag}", self._preview(result_text)]
        )
        result_child.setToolTip(1, result_text)
        result_child.setForeground(0, color)
        result_child.setForeground(1, color)
        top.setExpanded(True)
        self.tool_tree.scrollToBottom()

    @staticmethod
    def _preview(text: str, limit: int = 140) -> str:
        text = (text or "").replace("\n", " ")
        return text if len(text) <= limit else f"{text[: limit - 1]}…"

    @Slot(str)
    def on_token_stream(self, token: str) -> None:
        """Append a streamed token to the live 'Agent' transcript block."""
        cursor = self.transcript.textCursor()
        if not self._stream_active:
            cursor.movePosition(QTextCursor.MoveOperation.End)
            if self.transcript.toPlainText():
                cursor.insertBlock()
                cursor.insertBlock()
            self._stream_block_start = cursor.position()
            self._stream_parts = []
            self._stream_start_time = time.monotonic()
            self._start_stream_header()
            self._stream_active = True
        else:
            cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(token)
        self._stream_parts.append(token)
        if len(self._stream_parts) % 5 == 0:
            # Live feedback while a slow local model generates, so the user
            # can tell the task is making progress rather than stuck.
            self.progress.setText(f"Generating… {len(self._stream_parts)} tokens")
            stats = self._generation_stats_text()
            if stats:
                self.statusBar().showMessage(f"Generating… {stats}")
        self.transcript.setTextCursor(cursor)
        self.transcript.ensureCursorVisible()

    def _generation_stats_text(self) -> str | None:
        """'N tokens in Xs (Y tok/s)' for the current stream, or None."""
        if self._stream_start_time is None or not self._stream_parts:
            return None
        elapsed = time.monotonic() - self._stream_start_time
        count = len(self._stream_parts)
        tps = count / elapsed if elapsed > 0 else 0.0
        return f"{count} tokens in {elapsed:.0f}s ({tps:.1f} tok/s)"

    def _start_stream_header(self) -> None:
        """Insert the styled AGENT label plus a bubble-styled content block."""
        style = self._role_style("Agent")
        cursor = self.transcript.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        label_fmt = QTextCharFormat()
        label_fmt.setForeground(QColor(style["label"]))
        label_fmt.setFontWeight(QFont.Weight.DemiBold)
        label_fmt.setFontPointSize(9.5)
        cursor.insertText(f"{_ROLE_ICONS.get('Agent', '')} AGENT", label_fmt)
        cursor.insertBlock()
        block_fmt = QTextBlockFormat()
        block_fmt.setBackground(QColor(style["bg"]))
        block_fmt.setLeftMargin(12)
        block_fmt.setRightMargin(12)
        block_fmt.setTopMargin(2)
        block_fmt.setBottomMargin(10)
        cursor.setBlockFormat(block_fmt)
        self.transcript.setTextCursor(cursor)

    def _close_stream_block(self, keep_text: bool) -> None:
        """Close an active streaming block, optionally discarding its text."""
        if not self._stream_active:
            return
        if keep_text:
            self._transcript_blocks.append(("Agent", "".join(self._stream_parts)))
        else:
            cursor = self.transcript.textCursor()
            cursor.setPosition(self._stream_block_start)
            cursor.movePosition(
                QTextCursor.MoveOperation.End,
                QTextCursor.MoveMode.KeepAnchor,
            )
            cursor.removeSelectedText()
        self._stream_parts = []
        self._stream_active = False
        self._stream_start_time = None

    def _track_last_file(self, label: str) -> None:
        """Parse the tool step label for a file path and make it openable."""
        workspace_text = self.workspace_box.currentText().strip()
        if not workspace_text:
            return
        workspace = Path(workspace_text).expanduser()
        try:
            # Current format: {"tool": "write_file", "arguments": {"path": "a/b.py", ...}}
            call = parse_tool_call(label)
            if call is not None:
                args = call[1]
                rel_path = args.get("path") if isinstance(args, dict) else None
                if isinstance(rel_path, str):
                    self.last_file_path = str((workspace / rel_path).resolve())
                    self.last_file_label.setText(rel_path)
                    self._refresh_open_editor_button()
                    return
            # Legacy fallback: Step 3: write_file({'path': 'a/b.py', ...})
            import ast

            payload = label.split(":", 1)[-1].strip()
            _, _, args_text = payload.partition("(")
            args = ast.literal_eval(args_text.rstrip(")"))
            if isinstance(args, dict):
                rel_path = args.get("path")
                if isinstance(rel_path, str):
                    self.last_file_path = str((workspace / rel_path).resolve())
                    self.last_file_label.setText(rel_path)
                    self._refresh_open_editor_button()
        except Exception:
            # Not parseable as a file step; ignore quietly.
            pass

    def _refresh_open_editor_button(self) -> None:
        has_file = (
            self.last_file_path is not None and Path(self.last_file_path).is_file()
        )
        self.open_editor_button.setEnabled(has_file)

    @Slot()
    def open_last_file_in_editor(self) -> None:
        if not self.last_file_path:
            QMessageBox.information(
                self, "Open in editor", "The agent has not touched a file yet."
            )
            return
        path = Path(self.last_file_path)
        if not path.is_file():
            QMessageBox.warning(self, "Open in editor", f"File not found:\n{path}")
            return
        try:
            import subprocess

            if sys.platform == "win32":
                subprocess.Popen(["cmd", "/c", "start", "", str(path)])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
            self.statusBar().showMessage(f"Opened {path.name}", 4000)
        except Exception as exc:
            QMessageBox.critical(self, "Open in editor", f"Failed to open file:\n{exc}")

    @Slot()
    def stop_task(self) -> None:
        if not self.stop_button.isEnabled():
            return
        self.stop_button.setEnabled(False)
        self.progress.setText("Stopping…")
        self.statusBar().showMessage("Stopping…")
        # Invoked on the GUI thread; the worker checks this flag between tool steps.
        self.worker.cancel()

    @Slot()
    def force_reload_model(self) -> None:
        self.force_reload_requested.emit()
        self.statusBar().showMessage("Model will reload on next run", 4000)

    def analyze_project_graph(self) -> None:
        """Analyze the project graph and display the dependency graph."""
        from src.ast_tools import ASTTools

        try:
            # Get the current workspace from the settings
            workspace = self.workspace_box.currentText()
            if not workspace:
                self.graph_status.setText("No workspace selected")
                return

            tools = ASTTools(workspace)
            tools.ensure_graph_indexed()
            result = tools.get_dependency_graph()
            self.graph_status.setText(result)
        except Exception as exc:
            self.graph_status.setText(f"Error: {exc}")

    @Slot(str)
    def on_completed(self, answer: str) -> None:
        # Capture the generation stats before the stream block is closed
        # (closing resets the token buffer and timer).
        stats = self._generation_stats_text()
        if answer == CANCEL_SENTINEL:
            self._close_stream_block(keep_text=False)
            self._append_message("Agent", answer)
            self.history.append({"role": "assistant", "content": answer})
        else:
            self.history.append({"role": "assistant", "content": answer})
            if self._stream_active:
                self._close_stream_block(keep_text=True)
            else:
                self._append_message("Agent", answer)
        # _set_busy(False) overwrites the status-bar message with "Ready",
        # so final status text is set after it.
        self._set_busy(False)
        if answer == CANCEL_SENTINEL:
            self.progress.setText("Stopped")
            msg = f"Task stopped · {stats}" if stats else "Task stopped"
            self.statusBar().showMessage(msg, 5000)
        else:
            self.progress.setText("Task completed.")
            msg = f"Task completed. · {stats}" if stats else "Task completed."
            self.statusBar().showMessage(msg, 5000)
        self._save_state()
        self._close_model_load_dialog()

    @Slot(str)
    def on_failed(self, error: str) -> None:
        self._close_model_load_dialog()
        self._close_stream_block(keep_text=False)
        self._append_message("Error", error)
        # _set_busy(False) overwrites the status-bar message, so set it after.
        self._set_busy(False)
        self.progress.setText("Task failed")
        self.statusBar().showMessage("Task failed", 5000)
        QMessageBox.critical(self, "Agent error", error)

    def _append_message(self, role: str, content: str) -> None:
        self._transcript_blocks.append((role, content))
        self._render_message_block(role, content)

    def _role_style(self, role: str) -> dict[str, str]:
        """Return the current theme's colors for a conversation role."""
        palette = _ROLE_STYLES.get(self._theme, _ROLE_STYLES["dark"])
        return palette.get(role, palette.get("Agent", {}))

    def _code_style(self) -> dict[str, str]:
        """Return the current theme's colors for fenced code blocks."""
        return _CODE_STYLES.get(self._theme, _CODE_STYLES["dark"])

    def _text_to_html(self, text: str) -> str:
        """Escape plain message text as inline HTML."""
        return html.escape(text).replace("\n", "<br/>")

    def _code_to_html(self, code: str) -> str:
        """Wrap code in a monospace block with a highlighted background."""
        style = self._code_style()
        return (
            '<pre style="background-color:'
            + style["bg"]
            + "; color:"
            + style["fg"]
            + '; font-family:Consolas, monospace; font-size:9.5pt;">'
            + html.escape(code)
            + "</pre>"
        )

    def _content_to_html(self, content: str) -> str:
        """Escape content as HTML, rendering ```fenced``` blocks as code."""
        parts: list[str] = []
        last = 0
        for match in _CODE_FENCE_RE.finditer(content):
            if match.start() > last:
                parts.append(self._text_to_html(content[last : match.start()]))
            parts.append(self._code_to_html(match.group(1).strip("\n")))
            last = match.end()
        if last < len(content):
            parts.append(self._text_to_html(content[last:]))
        return "".join(parts)

    def _render_message_block(self, role: str, content: str) -> None:
        """Append one conversation message as a modern styled bubble."""
        style = self._role_style(role)
        cursor = self.transcript.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if self.transcript.toPlainText():
            cursor.insertBlock()
            cursor.insertBlock()
        icon = _ROLE_ICONS.get(role, "")
        bubble = (
            '<table width="100%" cellspacing="0" cellpadding="0" border="0">'
            f'<tr><td style="background-color:{style["bg"]}; '
            f'border:1px solid {style["border"]}; padding:10px;">'
            f'<div style="color:{style["label"]}; font-weight:700; '
            f'font-size:10px; letter-spacing:0.6px;">'
            f"{icon} {role.upper()}</div>"
            f'<div style="color:{style["fg"]}; font-size:10.5pt; '
            f'margin-top:4px;">{self._content_to_html(content)}</div>'
            "</td></tr></table>"
        )
        cursor.insertHtml(bubble)
        self.transcript.setTextCursor(cursor)
        self.transcript.ensureCursorVisible()
        text = self.search_box.text()
        if text.strip():
            self.on_search_text_changed(text)

    def _rebuild_transcript(self) -> None:
        """Re-render every conversation block with the current theme."""
        if self._stream_active:
            return
        blocks = list(self._transcript_blocks)
        self._transcript_blocks = []
        self._search_matches = []
        self._search_index = -1
        self.transcript.clear()
        for role, content in blocks:
            self._render_message_block(role, content)

    @Slot(str)
    def on_search_text_changed(self, text: str) -> None:
        self._search_matches = []
        self._search_index = -1
        self._highlight_search(text)
        self._update_match_label()

    def _highlight_search(self, text: str) -> None:
        """Highlight all occurrences of text in the transcript.

        Only the previously highlighted ranges are cleared first, so the
        per-message bubble styling survives searching.
        """
        if not text.strip():
            return
        cursor = self.transcript.textCursor()
        cursor.beginEditBlock()
        # Remove the previous highlight backgrounds only.
        clear_fmt = QTextCharFormat()
        clear_fmt.setBackground(Qt.GlobalColor.transparent)
        for start, end in self._search_matches:
            cursor.setPosition(start)
            cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            cursor.setCharFormat(clear_fmt)
        self._search_matches = []
        # Highlight matches without moving the visible cursor.
        search = self.transcript.document().find(text)
        fmt = QTextCharFormat()
        fmt.setBackground(self._highlight_color)
        while not search.isNull():
            cursor.setPosition(search.selectionStart())
            cursor.setPosition(search.selectionEnd(), QTextCursor.MoveMode.KeepAnchor)
            cursor.setCharFormat(fmt)
            self._search_matches.append(
                (search.selectionStart(), search.selectionEnd())
            )
            search = self.transcript.document().find(text, search.selectionEnd())
        cursor.endEditBlock()

    def _update_match_label(self) -> None:
        count = len(self._search_matches)
        if count and self._search_index != -1:
            self.match_label.setText(f"{self._search_index + 1}/{count}")
        elif count:
            self.match_label.setText(f"0/{count}")
        else:
            self.match_label.setText("")

    def _goto_match(self, index: int) -> None:
        if not self._search_matches:
            return
        start, end = self._search_matches[index % len(self._search_matches)]
        self._search_index = index % len(self._search_matches)
        cursor = self.transcript.textCursor()
        cursor.setPosition(start)
        cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        self.transcript.setTextCursor(cursor)
        self.transcript.ensureCursorVisible()
        self._update_match_label()

    @Slot()
    def find_next_match(self) -> None:
        if not self._search_matches:
            return
        self._goto_match(self._search_index + 1)

    @Slot()
    def find_prev_match(self) -> None:
        if not self._search_matches:
            return
        self._goto_match(self._search_index - 1)

    @Slot()
    def clear_search(self) -> None:
        self.search_box.clear()
        self.on_search_text_changed("")

    def _set_busy(self, busy: bool) -> None:
        self.send_button.setDisabled(busy)
        self.stop_button.setEnabled(busy)
        self.prompt.setDisabled(busy)
        self.model_box.setDisabled(busy)
        self.small_model_combo.setDisabled(busy)
        if self.settings_dialog is not None:
            self.settings_dialog.reload_btn.setDisabled(busy)
        if busy:
            self.statusBar().showMessage("Agent is working…")
        else:
            # Re-apply the provider-based enabled states (cloud disables the
            # local-model controls) so they match the selected provider again.
            self._on_provider_changed(self.provider_box.currentIndex())
            self.statusBar().showMessage("Ready")

    def _reset_conversation(self) -> None:
        """Drop the in-memory conversation: history, transcript, tool tree."""
        self.history.clear()
        self._transcript_blocks = []
        self._stream_parts = []
        self._stream_start_time = None
        self.transcript.clear()
        self.tool_tree.clear()
        self.on_search_text_changed("")
        self.last_file_path = None
        self.last_file_label.setText("No file touched yet")
        self._refresh_open_editor_button()

    @Slot()
    def clear_conversation(self) -> None:
        self._reset_conversation()
        self.progress.setText("Ready")
        self._save_state()

    def _state_dict(self) -> dict[str, Any]:
        model_data = self._current_model_data()
        model_type = model_data.get("type") if model_data else "local"
        model_path = ""
        cloud_provider = ""
        cloud_model = ""
        if model_type == "local":
            model_path = model_data.get("path", "").strip() if model_data else ""
        elif model_type == "cloud":
            cloud_provider = model_data.get("provider", "")
            cloud_model = model_data.get("model", "")
        return {
            "history": self.history[-50:],
            "model_path": model_path,
            "model_type": model_type,
            "cloud_provider": cloud_provider,
            "cloud_model": cloud_model,
            "workspace": self.workspace_box.currentText().strip(),
            "context_size": self.context_box.currentText(),
            "gpu_layers": self.gpu_layers.value(),
            "max_steps": self.max_steps.value(),
            "temperature": self.temperature.value(),
            "theme": self._theme,
            "routing_enabled": self.routing_check.isChecked(),
            "routing_small_model": self.small_model_combo.currentText().strip(),
            "routing_threshold": self.routing_threshold.value(),
            "base_url": self.base_url_edit.text(),
            "models_dir": str(MODELS_DIR),
            "cloud_providers": self.settings_dialog.user_cloud_providers(),
        }

    def _provider_key(self, name: str) -> str:
        """The stored API key for a provider, falling back to the legacy key."""
        return bearer_token(self._provider_keys.get(name) or self._legacy_key)

    def _credentials_path(self) -> Path:
        """Credential file lives beside app_state.json but is kept separate."""
        return STATE_FILE.with_name("cloud_credentials.json")

    def _save_credentials(self) -> None:
        """Persist per-provider API keys in a dedicated file, never in app_state.json.

        The API-key field mirrors the selected provider, so its current value is
        captured under that provider first. The legacy ``api_key`` field keeps
        the old single-key fallback so older versions and pre-migration files
        still work.
        """
        try:
            path = self._credentials_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            sd = self.settings_dialog
            if sd is not None:
                provider = sd.cloud_provider_combo.currentText()
                if provider:
                    self._provider_keys[provider] = bearer_token(sd.api_key_edit.text())
            keys = {k: v for k, v in self._provider_keys.items() if v}
            active = next(iter(keys.values()), self._legacy_key)
            path.write_text(
                json.dumps(
                    {
                        "api_key": active,
                        "providers": keys,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        except Exception as exc:
            logger.error("Failed to save cloud credentials: %s", exc)

    def _load_credentials(self) -> None:
        try:
            validated = validate_cloud_credentials(self._credentials_path())
            data = validated.model_dump()
        except Exception as exc:
            logger.debug("Credentials validation failed, using defaults: %s", exc)
            return
        providers = data.get("providers") or {}
        if isinstance(providers, dict):
            self._provider_keys = {
                str(k): bearer_token(str(v))
                for k, v in providers.items()
                if v
            }
        legacy = data.get("api_key")
        if isinstance(legacy, str) and legacy:
            self._legacy_key = bearer_token(legacy)
        # Show the selected provider's key in the field.
        if self.settings_dialog is not None:
            self.settings_dialog._sync_provider_key_field()

    def _save_state(self) -> None:
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            STATE_FILE.write_text(
                json.dumps(self._state_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            # State persistence is best-effort; never crash the UI.
            logger.warning("Failed to save app state: %s", exc)
        self._save_credentials()

    def _load_state(self, data: dict[str, Any] | None = None) -> None:
        if data is None:
            try:
                validated = validate_app_state(STATE_FILE)
                data = validated.model_dump()
            except Exception as exc:
                logger.warning("State file validation failed, using defaults: %s", exc)
                return
        try:
            if data is None:
                data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        history = data.get("history")
        if isinstance(history, list):
            self.history = [
                m
                for m in history
                if isinstance(m, dict)
                and isinstance(m.get("role"), str)
                and isinstance(m.get("content"), str)
            ]
            for msg in self.history:
                role = "You" if msg["role"] == "user" else "Agent"
                self._append_message(role, msg["content"])
        model_type = data.get("model_type", "local")
        cloud_provider = data.get("cloud_provider", "")
        cloud_model = data.get("cloud_model", "")
        if model_type == "cloud" and cloud_provider:
            # Will be restored after _populate_provider_box runs
            self._restore_model_type = model_type
            self._restore_cloud_provider = cloud_provider
            self._restore_cloud_model = cloud_model
        elif model_type == "local" and isinstance(data.get("model_path"), str) and data["model_path"]:
            self._restore_model_type = model_type
            self._restore_model_path = data["model_path"]
        if isinstance(data.get("workspace"), str) and data["workspace"]:
            self.workspace_box.setCurrentText(data["workspace"])
        if isinstance(data.get("models_dir"), str) and data["models_dir"]:
            set_models_dir(data["models_dir"])
        if isinstance(data.get("context_size"), str) and data["context_size"] in [
            self.context_box.itemText(i) for i in range(self.context_box.count())
        ]:
            self.context_box.setCurrentText(data["context_size"])
        if isinstance(data.get("gpu_layers"), int):
            self.gpu_layers.setValue(data["gpu_layers"])
        if isinstance(data.get("max_steps"), int):
            self.max_steps.setValue(data["max_steps"])
        if isinstance(data.get("temperature"), (int, float)):
            self.temperature.setValue(float(data["temperature"]))
        if isinstance(data.get("routing_enabled"), bool):
            self.routing_check.setChecked(data["routing_enabled"])
        if isinstance(data.get("routing_small_model"), str) and data["routing_small_model"]:
            self.small_model_combo.setCurrentText(data["routing_small_model"])
        if isinstance(data.get("routing_threshold"), int):
            self.routing_threshold.setValue(data["routing_threshold"])
        if isinstance(data.get("api_key"), str) and data["api_key"]:
            if not self._credentials_path().exists():
                # Legacy single-key state: keep it as the fallback key.
                self._legacy_key = bearer_token(data["api_key"])
                if self.settings_dialog is not None:
                    self.settings_dialog._sync_provider_key_field()
                self._save_credentials()
        if isinstance(data.get("base_url"), str) and data["base_url"]:
            self.base_url_edit.setText(data["base_url"])
        providers = data.get("cloud_providers")
        if isinstance(providers, list):
            self.settings_dialog.set_user_cloud_providers(providers)
        cloud_provider = data.get("cloud_provider")
        if isinstance(cloud_provider, str) and cloud_provider:
            idx = self.settings_dialog.cloud_provider_combo.findText(cloud_provider)
            if idx >= 0:
                self.settings_dialog.cloud_provider_combo.setCurrentIndex(idx)
        theme = data.get("theme")
        if theme in THEMES:
            # Setting the combo fires _on_theme_changed, which applies the
            # matching stylesheet and persists the choice.
            self.theme_box.setCurrentText(THEME_DISPLAY_NAMES[theme])

    def _apply_style(self) -> None:
        spec = THEMES.get(self._theme, THEMES["dark"])
        self.setStyleSheet(spec["stylesheet"])
        self._highlight_color = QColor(spec["highlight"])
        spinner = getattr(self, "model_spinner", None)
        if spinner is not None:
            spinner.set_color(spec.get("spinner", "#79b8ff"))
        self._refresh_highlights()

    @Slot(str)
    def _on_theme_changed(self, text: str) -> None:
        theme = next(
            (key for key, name in THEME_DISPLAY_NAMES.items() if name == text),
            "dark",
        )
        if theme == self._theme:
            return
        self._theme = theme
        self._apply_style()
        self._rebuild_transcript()
        self._save_state()

    def _refresh_highlights(self) -> None:
        """Re-apply search highlights in the new theme's accent color."""
        if self.search_box.text().strip():
            self._highlight_search(self.search_box.text())

    def closeEvent(self, event: QCloseEvent) -> None:
        self._save_state()
        tab = None
        if self.settings_dialog is not None:
            tab = self.settings_dialog.gguf_tab
        if tab is not None and (tab._busy or tab._downloading):
            QMessageBox.information(
                self,
                "Download in progress",
                "Wait for the Hugging Face operation to finish.",
            )
            event.ignore()
            return
        if not self.send_button.isEnabled():
            choice = QMessageBox.question(
                self,
                "Agent is running",
                "A task is still running. Stop it and close?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if choice != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.worker.cancel()
        if self.settings_dialog is not None:
            self.settings_dialog.gguf_tab.shutdown()
        for worker in self._models_workers:
            worker.requestInterruption()
        for worker in self._models_workers:
            worker.wait(6000)
        # Never drop the last reference to a still-running QThread (that
        # aborts the whole process). Finished workers are released; any that
        # are still fetching (worst case ~30s with the timeout retry) are kept
        # referenced and die with the process.
        self._models_workers = [
            w for w in self._models_workers if w.isRunning()
        ]
        self.worker.shutdown()
        self.worker_thread.quit()
        self.worker_thread.wait(3000)
        indexer = getattr(self, "_file_index_thread", None)
        if indexer is not None:
            timer = getattr(self, "_file_index_timer", None)
            if timer is not None:
                timer.stop()
            indexer.quit()
            indexer.wait(3000)
        event.accept()


def main() -> int:
    # First launch on a new location: pull any existing settings from the
    # old app-directory location into the per-user config directory, and move
    # the default models/workspace folders into the per-user data directory,
    # before the window loads its state. The old app-name folder
    # (ShaheenCodeingAgent) is migrated into AI-Agent first so renamed installs
    # keep their history, credentials and models.
    _migrate_legacy_appname()
    _migrate_legacy_config()
    _migrate_legacy_data()
    # Validate config files early to catch corruption before the UI loads.
    try:
        validate_app_state(STATE_FILE)
        validate_cloud_credentials(STATE_FILE.with_name("cloud_credentials.json"))
        validate_mcp_config(MCP_CONFIG_FILE)
        logger.info("Config validation passed")
    except Exception as exc:
        logger.warning("Config validation failed, using defaults: %s", exc)
    app = QApplication(sys.argv)
    app.setApplicationName("Shaheen Coding Agent")
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
