from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GgufFile:
    repo_id: str
    filename: str
    size: int | None = None
    downloads: int | None = None
    private: bool = False

    @property
    def display_size(self) -> str:
        return format_bytes(self.size)


def format_bytes(size: int | None) -> str:
    if size is None:
        return "Unknown"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} TB"


def safe_repo_folder(repo_id: str) -> str:
    """Return a portable local folder name while retaining repository identity."""
    return repo_id.replace("/", "--").replace("\\", "--").replace(":", "-")


DEFAULT_HF_ENDPOINT = "https://huggingface.co"
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"


def resolve_endpoint(endpoint: str | None = None) -> str:
    """Return a working Hub endpoint, falling back to a mirror when needed.

    The default ``https://huggingface.co`` API is usually reachable even when
    the file-serving ``cdn-lfs.huggingface.co`` host is blocked (common on some
    networks). When the caller did not pick an endpoint explicitly and the
    default LFS CDN fails to resolve, ``hf-mirror.com`` is returned so downloads
    still work. A caller-supplied endpoint is always honoured as-is.
    """
    if endpoint:
        return endpoint.strip().rstrip("/")
    from huggingface_hub import constants as _constants

    try:
        import socket

        socket.getaddrinfo("cdn-lfs.huggingface.co", 443)
        return _constants.ENDPOINT.rstrip("/") or DEFAULT_HF_ENDPOINT
    except OSError:
        return HF_MIRROR_ENDPOINT


def _file_size(sibling: Any) -> int | None:
    size = getattr(sibling, "size", None)
    if isinstance(size, int):
        return size
    lfs = getattr(sibling, "lfs", None)
    lfs_size = getattr(lfs, "size", None) if lfs is not None else None
    return lfs_size if isinstance(lfs_size, int) else None


def extract_gguf_files(model: Any) -> list[GgufFile]:
    """Convert Hub model metadata into downloadable GGUF records."""
    repo_id = getattr(model, "id", None) or getattr(model, "modelId", None)
    if not repo_id:
        return []
    downloads = getattr(model, "downloads", None)
    private = bool(getattr(model, "private", False))
    records: list[GgufFile] = []
    for sibling in getattr(model, "siblings", None) or []:
        filename = getattr(sibling, "rfilename", "")
        if filename.lower().endswith(".gguf"):
            records.append(
                GgufFile(
                    repo_id=repo_id,
                    filename=filename,
                    size=_file_size(sibling),
                    downloads=downloads if isinstance(downloads, int) else None,
                    private=private,
                )
            )
    return records


def search_gguf_files(
    query: str,
    token: str | None = None,
    repo_limit: int = 12,
    file_limit: int = 100,
    api: Any | None = None,
    should_cancel: Callable[[], bool] | None = None,
    on_progress: Callable[[str], None] | None = None,
    endpoint: str | None = None,
) -> list[GgufFile]:
    """Search popular Hugging Face GGUF repositories and return their GGUF files.

    Cooperative cancellation: ``should_cancel`` is polled before fetching each
    repository's metadata; returning True aborts early with whatever was found.
    ``on_progress`` receives a short status string (the repo being fetched).
    ``endpoint`` overrides the Hub base URL (e.g. a mirror like
    ``https://hf-mirror.com``) when the default ``cdn-lfs.huggingface.co`` is
    unreachable from the current network.
    """
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token or None, endpoint=endpoint or None)

    common_kwargs: dict[str, Any] = dict(
        search=query.strip() or None,
        filter="gguf",
        sort="downloads",
        limit=repo_limit,
        full=False,
        fetch_config=False,
    )
    if token:
        common_kwargs["token"] = token
    # Older hub versions accepted `direction`; newer ones do not. Be tolerant.
    try:
        models: Iterable[Any] = api.list_models(**common_kwargs, direction=-1)
    except TypeError:
        models = api.list_models(**common_kwargs)
    files: list[GgufFile] = []
    for summary in models:
        if should_cancel is not None and should_cancel():
            break
        repo_id = getattr(summary, "id", None) or getattr(summary, "modelId", None)
        if not repo_id:
            continue
        if on_progress is not None:
            on_progress(f"Fetching {repo_id}…")
        try:
            details = api.model_info(
                repo_id, files_metadata=True, token=token or None, timeout=15
            )
        except TypeError:
            try:
                details = api.model_info(repo_id, files_metadata=True, timeout=15)
            except TypeError:
                details = api.model_info(repo_id, files_metadata=True)
        except Exception:
            # Skip repositories that error out (private/gated/unreachable) without aborting the whole search.
            continue
        files.extend(extract_gguf_files(details))
        if len(files) >= file_limit:
            break
    return files[:file_limit]


def download_gguf_file(
    record: GgufFile,
    models_dir: str | Path,
    token: str | None = None,
    endpoint: str | None = None,
) -> Path:
    """Download one Hub GGUF file into a repository-specific models subfolder.

    Uses ``huggingface_hub`` when possible and falls back to a plain HTTP
    streaming download against the (resolved) endpoint when the hub client
    cannot reach the default ``cdn-lfs.huggingface.co`` host. The fallback is
    needed on networks where that CDN's DNS is blocked but the API endpoint
    (or a mirror like ``hf-mirror.com``) is still reachable.
    """
    from huggingface_hub import hf_hub_download

    effective = resolve_endpoint(endpoint)
    target_dir = Path(models_dir).expanduser().resolve() / safe_repo_folder(
        record.repo_id
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        path = hf_hub_download(
            repo_id=record.repo_id,
            filename=record.filename,
            repo_type="model",
            local_dir=str(target_dir),
            token=token or None,
            endpoint=effective,
        )
        return Path(path).resolve()
    except Exception as exc:
        logger.warning(
            "huggingface_hub download failed (%s: %s); trying direct streaming via %s",
            type(exc).__name__,
            exc,
            effective,
        )
        return _stream_download(record, target_dir, effective, token)


def _stream_download(
    record: GgufFile,
    target_dir: Path,
    endpoint: str,
    token: str | None,
) -> Path:
    """Stream a GGUF file straight from the endpoint, bypassing the hub client.

    The plain resolver URL redirects to the file CDN; ``urllib`` follows that
    redirect transparently (verified to work where ``cdn-lfs.huggingface.co``
    DNS is blocked). The file is written to a temporary sibling and atomically
    renamed on success so an interrupted download never leaves a corrupt model.
    """
    import urllib.request

    final_path = target_dir / Path(record.filename).name
    tmp_path = target_dir / (Path(record.filename).name + ".part")
    url = (
        f"{endpoint}/{record.repo_id}/resolve/main/{urllib.parse.quote(record.filename)}"
    )
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=120) as response, open(
            tmp_path, "wb"
        ) as out:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    tmp_path.replace(final_path)
    return final_path.resolve()
