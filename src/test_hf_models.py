from types import SimpleNamespace

from src.hf_models import (
    HF_MIRROR_ENDPOINT,
    GgufFile,
    extract_gguf_files,
    format_bytes,
    resolve_endpoint,
    safe_repo_folder,
    search_gguf_files,
)


def test_format_bytes():
    assert format_bytes(None) == "Unknown"
    assert format_bytes(1024) == "1.00 KB"
    assert format_bytes(4 * 1024**3) == "4.00 GB"


def test_safe_repo_folder():
    assert safe_repo_folder("owner/model") == "owner--model"


def test_extract_gguf_files_ignores_other_formats():
    model = SimpleNamespace(
        id="owner/coder",
        downloads=123,
        private=False,
        siblings=[
            SimpleNamespace(rfilename="coder-Q4_K_M.gguf", size=4 * 1024**3, lfs=None),
            SimpleNamespace(rfilename="config.json", size=200, lfs=None),
        ],
    )
    records = extract_gguf_files(model)
    assert records == [
        GgufFile("owner/coder", "coder-Q4_K_M.gguf", 4 * 1024**3, 123, False)
    ]


class FakeApi:
    def list_models(self, **kwargs):
        self.list_args = kwargs
        return [SimpleNamespace(id="owner/coder")]

    def model_info(self, repo_id, **kwargs):
        self.info_args = (repo_id, kwargs)
        return SimpleNamespace(
            id=repo_id,
            downloads=50,
            private=False,
            siblings=[SimpleNamespace(rfilename="model.gguf", size=1000, lfs=None)],
        )


def test_search_gguf_files_uses_gguf_filter():
    api = FakeApi()
    records = search_gguf_files("coder", api=api)
    assert api.list_args["filter"] == "gguf"
    assert api.list_args["search"] == "coder"
    assert api.info_args[1]["files_metadata"] is True
    assert records[0].filename == "model.gguf"


def test_resolve_endpoint_honours_explicit_override():
    assert resolve_endpoint("https://custom.example.com") == "https://custom.example.com"
    assert resolve_endpoint("  https://mirror.example/  ") == "https://mirror.example"


def test_resolve_endpoint_falls_back_to_mirror_when_cdn_dns_blocked(monkeypatch):
    def _blocked(_host, _port):
        raise OSError("getaddrinfo failed")

    monkeypatch.setattr("socket.getaddrinfo", _blocked)
    assert resolve_endpoint() == HF_MIRROR_ENDPOINT
