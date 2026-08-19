"""Type stubs for llama_cpp."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Literal, NotRequired, Optional, TypedDict, Union

# Constants
LLAMA_DEFAULT_SEED: int
LLAMA_FILE_MAGIC_GGLA: int
LLAMA_FILE_MAGIC_GGSN: int
LLAMA_FILE_MAGIC_GGSQ: int
LLAMA_MAX_DEVICES: int
LLAMA_STATE_SEQ_MAGIC: int
LLAMA_STATE_SEQ_VERSION: int
LLAMA_SESSION_MAGIC: int
LLAMA_SESSION_VERSION: int

LLAMA_SPLIT_MODE_NONE: int
LLAMA_SPLIT_MODE_LAYER: int
LLAMA_SPLIT_MODE_ROW: int
LLAMA_SPLIT_MODE_TENSOR: int

LLAMA_TOKEN_ATTR_UNDEFINED: int
LLAMA_TOKEN_ATTR_NORMAL: int
LLAMA_TOKEN_ATTR_CONTROL: int
LLAMA_TOKEN_ATTR_USER_DEFINED: int
LLAMA_TOKEN_ATTR_UNKNOWN: int
LLAMA_TOKEN_ATTR_UNUSED: int
LLAMA_TOKEN_ATTR_BYTE: int
LLAMA_TOKEN_ATTR_NORMALIZED: int
LLAMA_TOKEN_ATTR_LSTRIP: int
LLAMA_TOKEN_ATTR_RSTRIP: int
LLAMA_TOKEN_ATTR_SINGLE_WORD: int

LLAMA_TOKEN_TYPE_UNDEFINED: int
LLAMA_TOKEN_TYPE_NORMAL: int
LLAMA_TOKEN_TYPE_CONTROL: int
LLAMA_TOKEN_TYPE_USER_DEFINED: int
LLAMA_TOKEN_TYPE_UNKNOWN: int
LLAMA_TOKEN_TYPE_UNUSED: int
LLAMA_TOKEN_TYPE_BYTE: int

LLAMA_TOKEN_NULL: int

LLAMA_VOCAB_TYPE_NONE: int
LLAMA_VOCAB_TYPE_SPM: int
LLAMA_VOCAB_TYPE_BPE: int
LLAMA_VOCAB_TYPE_WPM: int
LLAMA_VOCAB_TYPE_UGM: int
LLAMA_VOCAB_TYPE_RWKV: int
LLAMA_VOCAB_TYPE_PLAMO2: int

LLAMA_ROPE_TYPE_NONE: int
LLAMA_ROPE_TYPE_NEOX: int
LLAMA_ROPE_TYPE_MROPE: int
LLAMA_ROPE_TYPE_IMROPE: int
LLAMA_ROPE_TYPE_VISION: int
LLAMA_ROPE_TYPE_NORM: int

LLAMA_ROPE_SCALING_TYPE_NONE: int
LLAMA_ROPE_SCALING_TYPE_LINEAR: int
LLAMA_ROPE_SCALING_TYPE_YARN: int
LLAMA_ROPE_SCALING_TYPE_LONGROPE: int

LLAMA_POOLING_TYPE_UNSPECIFIED: int
LLAMA_POOLING_TYPE_NONE: int
LLAMA_POOLING_TYPE_MEAN: int
LLAMA_POOLING_TYPE_CLS: int
LLAMA_POOLING_TYPE_LAST: int
LLAMA_POOLING_TYPE_RANK: int

LLAMA_FLASH_ATTN_TYPE_AUTO: int
LLAMA_FLASH_ATTN_TYPE_DISABLED: int
LLAMA_FLASH_ATTN_TYPE_ENABLED: int

LLAMA_ATTENTION_TYPE_UNSPECIFIED: int
LLAMA_ATTENTION_TYPE_CAUSAL: int
LLAMA_ATTENTION_TYPE_NON_CAUSAL: int

LLAMA_KV_OVERRIDE_TYPE_INT: int
LLAMA_KV_OVERRIDE_TYPE_FLOAT: int
LLAMA_KV_OVERRIDE_TYPE_BOOL: int
LLAMA_KV_OVERRIDE_TYPE_STR: int

LLAMA_CONTEXT_TYPE_DEFAULT: int
LLAMA_CONTEXT_TYPE_MTP: int

GGML_TYPE_F32: int
GGML_TYPE_F16: int
GGML_TYPE_Q4_0: int
GGML_TYPE_Q4_1: int
GGML_TYPE_Q5_0: int
GGML_TYPE_Q5_1: int
GGML_TYPE_Q8_0: int
GGML_TYPE_Q8_1: int
GGML_TYPE_Q2_K: int
GGML_TYPE_Q3_K: int
GGML_TYPE_Q4_K: int
GGML_TYPE_Q5_K: int
GGML_TYPE_Q6_K: int
GGML_TYPE_Q8_K: int
GGML_TYPE_IQ2_XXS: int
GGML_TYPE_IQ2_XS: int
GGML_TYPE_IQ2_S: int
GGML_TYPE_IQ3_XXS: int
GGML_TYPE_IQ3_S: int
GGML_TYPE_IQ4_NL: int
GGML_TYPE_IQ4_XS: int
GGML_TYPE_IQ1_S: int
GGML_TYPE_IQ1_M: int
GGML_TYPE_IQ2_M: int
GGML_TYPE_IQ3_M: int
GGML_TYPE_IQ3_XS: int

LLAMA_FTYPE_ALL_F32: int
LLAMA_FTYPE_MOSTLY_F16: int
LLAMA_FTYPE_MOSTLY_Q4_0: int
LLAMA_FTYPE_MOSTLY_Q4_1: int
LLAMA_FTYPE_MOSTLY_Q4_K_M: int
GGML_NUMA_STRATEGY_DISABLED: int
GGML_NUMA_STRATEGY_DISTRIBUTE: int
GGML_NUMA_STRATEGY_ISOLATE: int
GGML_NUMA_STRATEGY_NUMACTL: int
GGML_NUMA_STRATEGY_MIRROR: int

# Base classes and types
class LlamaState:
    """Opaque state handle."""
    ...

class llama_context_p:
    """Opaque context pointer."""
    ...

class llama_model_p:
    """Opaque model pointer."""
    ...

class llama_token:
    """Token type."""
    ...

class llama_token_data:
    """Token data for sampling."""
    ...

class llama_token_data_array:
    """Token data array for sampling."""
    ...

class llama_batch:
    """Batch of tokens for processing."""
    ...

class llama_seq_id:
    """Sequence ID."""
    ...

class llama_vocab_p:
    """Opaque vocabulary pointer."""
    ...

class llama_sampler:
    """Sampler handle."""
    ...

class llama_sampler_chain_params:
    """Sampler chain parameters."""
    ...

class llama_model_params:
    """Model loading parameters."""
    n_gpu_layers: int
    split_mode: int
    main_gpu: int
    tensor_split: list[float]
    progress_callback: Any
    progress_callback_user_data: Any
    kv_overrides: Any
    use_mmap: bool
    use_mlock: bool
    check_tensors: bool
    ...

class llama_context_params:
    """Context creation parameters."""
    n_ctx: int
    n_batch: int
    n_ubatch: int
    n_seq_max: int
    n_threads: int
    n_threads_batch: int
    rope_scaling_type: int
    rope_freq_base: float
    rope_freq_scale: float
    yarn_ext_factor: float
    yarn_attn_factor: float
    yarn_beta_fast: float
    yarn_beta_slow: float
    yarn_orig_ctx: int
    defrag_thold: float
    cb_eval: Any
    cb_eval_user_data: Any
    type_k: int
    type_v: int
    logits_all: bool
    embeddings: bool
    offload_kqv: bool
    flash_attn: bool
    ...

class llama_model_kv_override:
    """Model key-value override."""
    ...

class llama_model_kv_override_value:
    """Model KV override value."""
    ...

class llama_model_quantize_params:
    """Model quantization parameters."""
    ...

class llama_state_seq_flags:
    """State sequence flags."""
    ...

class llama_context:
    """Context wrapper."""
    ...

# Main classes
class Llama:
    """Main Llama model class."""
    
    def __init__(
        self,
        model_path: str | Path,
        *,
        n_gpu_layers: int = 0,
        split_mode: int = 0,
        main_gpu: int = 0,
        tensor_split: list[float] | None = None,
        vocab_only: bool = False,
        use_mmap: bool = True,
        use_mlock: bool = False,
        kv_overrides: dict[str, Any] | None = None,
        seed: int = LLAMA_DEFAULT_SEED,
        n_ctx: int = 512,
        n_batch: int = 512,
        n_ubatch: int = 512,
        n_threads: int = 0,
        n_threads_batch: int = 0,
        rope_scaling_type: int = LLAMA_ROPE_SCALING_TYPE_NONE,
        rope_freq_base: float = 0.0,
        rope_freq_scale: float = 0.0,
        yarn_ext_factor: float = 0.0,
        yarn_attn_factor: float = 0.0,
        yarn_beta_fast: float = 0.0,
        yarn_beta_slow: float = 0.0,
        yarn_orig_ctx: int = 0,
        defrag_thold: float = 0.0,
        n_gqa: int = 1,
        rms_norm_eps: float = 0.0,
        offload_kqv: bool = True,
        flash_attn: bool = True,
        mul_mat_q: bool = True,
        logits_all: bool = False,
        embeddings: bool = False,
        last_n_tokens_size: int = 64,
        lora_base: str | None = None,
        lora_path: str | None = None,
        lora_scale: float = 1.0,
        numa: bool = False,
        **kwargs: Any,
    ) -> None:
        ...
    
    def __enter__(self) -> Llama:
        ...
    
    def __exit__(self, *args: Any) -> None:
        ...
    
    def create_chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 40,
        min_p: float = 0.05,
        typical_p: float = 1.0,
        stream: bool = False,
        stop: list[str] | str | None = None,
        max_tokens: int | None = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repeat_penalty: float = 1.1,
        tfs_z: float = 1.0,
        mirostat_mode: int = 0,
        mirostat_tau: float = 5.0,
        mirostat_eta: float = 0.1,
        model: str | None = None,
        logits_processor: Any | None = None,
        grammar: LlamaGrammar | None = None,
        logit_bias: dict[int, float] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any] | Iterator[dict[str, Any]]:
        ...
    
    def create_completion(
        self,
        prompt: str,
        *,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 40,
        min_p: float = 0.05,
        typical_p: float = 1.0,
        stream: bool = False,
        stop: list[str] | str | None = None,
        max_tokens: int | None = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repeat_penalty: float = 1.1,
        tfs_z: float = 1.0,
        mirostat_mode: int = 0,
        mirostat_tau: float = 5.0,
        mirostat_eta: float = 0.1,
        model: str | None = None,
        logits_processor: Any | None = None,
        grammar: LlamaGrammar | None = None,
        logit_bias: dict[int, float] | None = None,
    ) -> dict[str, Any] | Iterator[dict[str, Any]]:
        ...
    
    def tokenize(self, text: bytes | str, *, add_bos: bool = True, special: bool = True) -> list[int]:
        ...
    
    def detokenize(self, tokens: list[int]) -> bytes:
        ...
    
    def get_embeddings(self, text: str) -> list[float]:
        ...
    
    def get_state(self) -> bytes:
        ...
    
    def set_state(self, state: bytes) -> None:
        ...
    
    def save_session_file(self, path: str | Path) -> None:
        ...
    
    def load_session_file(self, path: str | Path) -> int:
        ...
    
    def reset(self) -> None:
        ...
    
    @property
    def n_ctx(self) -> int:
        ...
    
    @property
    def n_vocab(self) -> int:
        ...
    
    @property
    def n_token(self) -> int:
        ...
    
    @property
    def model_path(self) -> str:
        ...

class LlamaGrammar:
    """Grammar for constrained generation."""
    
    @classmethod
    def from_string(cls, grammar_str: str) -> LlamaGrammar:
        ...
    
    @classmethod
    def from_json_schema(cls, schema: dict[str, Any]) -> LlamaGrammar:
        ...
    
    def __init__(self, grammar_str: str) -> None:
        ...

class LlamaCache:
    """Base cache class."""
    ...

class LlamaRAMCache(LlamaCache):
    """RAM-based cache."""
    
    def __init__(self, capacity: int) -> None:
        ...

class LlamaDiskCache(LlamaCache):
    """Disk-based cache."""
    
    def __init__(self, path: str | Path, capacity: int) -> None:
        ...

class LlamaTokenizer:
    """Tokenizer wrapper."""
    
    def __init__(self, model: Llama) -> None:
        ...
    
    def tokenize(self, text: str, *, add_bos: bool = True, special: bool = True) -> list[int]:
        ...
    
    def detokenize(self, tokens: list[int]) -> str:
        ...

class LlamaDraftModel:
    """Draft model for speculative decoding."""
    ...

# Type definitions
class ChatCompletionMessage(TypedDict):
    role: str
    content: str | None
    name: NotRequired[str]
    tool_calls: NotRequired[list[ChatCompletionMessageToolCall]]

class ChatCompletionMessageToolCall(TypedDict):
    id: str
    type: str
    function: ChatCompletionFunctionCall

class ChatCompletionFunctionCall(TypedDict):
    name: str
    arguments: str

class ChatCompletion(TypedDict):
    id: str
    object: str
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: CompletionUsage

class ChatCompletionChoice(TypedDict):
    index: int
    message: ChatCompletionMessage
    finish_reason: str | None
    logprobs: ChatCompletionLogprobs | None

class ChatCompletionLogprobs(TypedDict):
    content: list[ChatCompletionLogprobToken] | None

class ChatCompletionLogprobToken(TypedDict):
    token: str
    logprob: float
    bytes: list[int] | None

class Completion(TypedDict):
    id: str
    object: str
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: CompletionUsage

class CompletionChoice(TypedDict):
    text: str
    index: int
    logprobs: CompletionLogprobs | None
    finish_reason: str | None

class CompletionLogprobs(TypedDict):
    tokens: list[str]
    token_logprobs: list[float] | None
    top_logprobs: list[dict[str, float]] | None
    text_offset: list[int]

class CompletionUsage(TypedDict):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class Embedding(TypedDict):
    object: str
    embedding: list[float]
    index: int

class EmbeddingData(TypedDict):
    object: str
    data: list[Embedding]
    model: str
    usage: EmbeddingUsage

class EmbeddingUsage(TypedDict):
    prompt_tokens: int
    total_tokens: int

# Functions
def llama_model_load_from_file(model_path: bytes, params: llama_model_params) -> llama_model_p:
    ...

def llama_init_from_model(model: llama_model_p, params: llama_context_params) -> llama_context_p:
    ...

def llama_tokenize(
    ctx: llama_context_p,
    text: bytes,
    tokens: list[llama_token],
    max_tokens: int,
    add_bos: bool,
    special: bool,
) -> int:
    ...

def llama_detokenize(ctx: llama_context_p, tokens: list[llama_token], max_bytes: int) -> bytes:
    ...

def llama_eval(ctx: llama_context_p, batch: llama_batch) -> int:
    ...

def llama_n_ctx(ctx: llama_context_p) -> int:
    ...

def llama_n_vocab(ctx: llama_context_p) -> int:
    ...

def llama_token_bos(ctx: llama_context_p) -> llama_token:
    ...

def llama_token_eos(ctx: llama_context_p) -> llama_token:
    ...

def llama_token_nl(ctx: llama_context_p) -> llama_token:
    ...

def llama_token_pad(ctx: llama_context_p) -> llama_token:
    ...

def llama_token_get_text(ctx: llama_context_p, token: llama_token) -> bytes:
    ...

def llama_token_get_attr(ctx: llama_context_p, token: llama_token) -> int:
    ...

def llama_get_logits(ctx: llama_context_p) -> list[float]:
    ...

def llama_get_logits_ith(ctx: llama_context_p, i: int) -> list[float]:
    ...

def llama_sampler_chain_default_params() -> llama_sampler_chain_params:
    ...

def llama_sampler_chain_init(params: llama_sampler_chain_params) -> llama_sampler:
    ...

def llama_sampler_chain_add(chain: llama_sampler, sampler: llama_sampler) -> None:
    ...

def llama_sampler_init_greedy() -> llama_sampler:
    ...

def llama_sampler_init_top_k(k: int) -> llama_sampler:
    ...

def llama_sampler_init_top_p(p: float, min_keep: int) -> llama_sampler:
    ...

def llama_sampler_init_temp(temp: float) -> llama_sampler:
    ...

def llama_sampler_sample(smpl: llama_sampler, ctx: llama_context_p, idx: int) -> llama_token:
    ...

def llama_sampler_accept(smpl: llama_sampler, token: llama_token) -> None:
    ...

def llama_free_model(model: llama_model_p) -> None:
    ...

def llama_free(ctx: llama_context_p) -> None:
    ...

def llama_backend_init(numa: bool = False) -> None:
    ...

def llama_backend_free() -> None:
    ...

def llama_model_default_params() -> llama_model_params:
    ...

def llama_context_default_params() -> llama_context_params:
    ...

def llama_batch_init(n_tokens: int, embd: int, n_seq_max: int) -> llama_batch:
    ...

def llama_batch_free(batch: llama_batch) -> None:
    ...

def llama_kv_cache_clear(ctx: llama_context_p) -> None:
    ...

def llama_kv_cache_seq_rm(ctx: llama_context_p, seq_id: llama_seq_id, p0: int, p1: int) -> None:
    ...

def llama_kv_cache_seq_cp(ctx: llama_context_p, seq_id_src: llama_seq_id, seq_id_dst: llama_seq_id, p0: int, p1: int) -> None:
    ...

def llama_kv_cache_seq_keep(ctx: llama_context_p, seq_id: llama_seq_id) -> None:
    ...

def llama_kv_cache_seq_add(ctx: llama_context_p, seq_id: llama_seq_id, p0: int, p1: int) -> None:
    ...

def llama_kv_cache_seq_div(ctx: llama_context_p, seq_id: llama_seq_id, p0: int, p1: int) -> None:
    ...

def llama_kv_cache_seq_pos_max(ctx: llama_context_p, seq_id: llama_seq_id) -> int:
    ...

def llama_kv_cache_seq_pos_min(ctx: llama_context_p, seq_id: llama_seq_id) -> int:
    ...

def llama_get_state_size(ctx: llama_context_p) -> int:
    ...

def llama_copy_state_data(ctx: llama_context_p, dest: Any) -> int:
    ...

def llama_set_state_data(ctx: llama_context_p, data: Any) -> int:
    ...

def llama_save_session_file(ctx: llama_context_p, path: str | Path, tokens: list[llama_token], n_token_count: int) -> int:
    ...

def llama_load_session_file(ctx: llama_context_p, path: str | Path, tokens: list[llama_token], n_token_count: int) -> int:
    ...

def llama_print_system_info() -> None:
    ...

def llama_supports_gpu_offload() -> bool:
    ...

def llama_supports_mmap() -> bool:
    ...

def llama_supports_mlock() -> bool:
    ...

def llama_supports_rpc() -> bool:
    ...

def llama_print_timings(ctx: llama_context_p) -> None:
    ...

def llama_reset_timings(ctx: llama_context_p) -> None:
    ...

def set_verbose(verbose: bool) -> None:
    ...

# Logits processors
class LogitsProcessor:
    """Base class for logits processors."""
    
    def __call__(self, input_ids: list[int], scores: list[float]) -> list[float]:
        ...

class LogitsProcessorList:
    """List of logits processors."""
    
    def __init__(self, processors: list[LogitsProcessor] | None = None) -> None:
        ...
    
    def __call__(self, input_ids: list[int], scores: list[float]) -> list[float]:
        ...

class MinTokensLogitsProcessor(LogitsProcessor):
    """Logits processor that prevents certain tokens until a minimum number of tokens have been generated."""
    
    def __init__(self, min_tokens: int, eos_token_id: int, processor: LogitsProcessor) -> None:
        ...

# Stopping criteria
class StoppingCriteria:
    """Base class for stopping criteria."""
    
    def __call__(self, input_ids: list[int], scores: list[float]) -> bool:
        ...

class StoppingCriteriaList:
    """List of stopping criteria."""
    
    def __init__(self, criteria: list[StoppingCriteria] | None = None) -> None:
        ...
    
    def __call__(self, input_ids: list[int], scores: list[float]) -> bool:
        ...

# Utility functions
def suppress_stdout_stderr() -> AbstractContextManager[None]:
    """Context manager to suppress stdout/stderr."""
    ...

def load_shared_library() -> Any:
    """Load the shared library."""
    ...
