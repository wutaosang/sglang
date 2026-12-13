"""SGLang public API."""

# tokenizers >= 1.0.0 removed `tokenizers.trainers` and several
# `tokenizers.processors` classes that transformers imports at module load
# time. Inject stubs before anything (transitively) imports transformers,
# otherwise `AutoTokenizer` fails with ModuleNotFoundError on the very first
# import.
#
# Strictly a no-op for tokenizers < 1.0.0: the compat module checks the major
# version *and* probes the 1.0-only API at runtime, so an older (0.x) install,
# or a build whose version string lies, is left completely untouched.
from sglang._tokenizers_compat import install_tokenizers_compat as _install_tokenizers_compat

_install_tokenizers_compat()

import platform as _platform
import sys as _sys

from sglang.srt.debug_utils.rocprofiler_register import torch_built_with_hip as _is_hip

# sglang.srt.environ must run before anything imports torch or FlashInfer:
# those claim these cache dirs early, and the first value set is the one that
# sticks. Safe here -- environ has no heavy dependency (no torch).
from sglang.srt.environ import (
    redirect_third_party_caches as _redirect_third_party_caches,
)
from sglang.srt.environ import select_deep_gemm_build as _select_deep_gemm_build

_redirect_third_party_caches()
# Before any sglang module can import deep_gemm: the build named by SGLANG_DEEPGEMM_PATH.
_select_deep_gemm_build()

from sglang._logging_once import install_logging_once as _install_logging_once

_install_logging_once()

if _is_hip():
    from sglang.srt.debug_utils.rocprofiler_register import (
        clear_inherited_rocprofiler_registration as _clear_inherited_rocprofiler_registration,
    )

    _clear_inherited_rocprofiler_registration()

if _sys.platform == "darwin" and _platform.machine() == "arm64":
    from sglang._platform_stubs import install_platform_stubs as _install_platform_stubs

    _install_platform_stubs()

from sglang._lazy_import import LazyImport
from sglang.lang.api import (
    Runtime,
    assistant,
    assistant_begin,
    assistant_end,
    flush_cache,
    function,
    gen,
    gen_int,
    gen_string,
    get_server_info,
    image,
    select,
    separate_reasoning,
    set_default_backend,
    system,
    system_begin,
    system_end,
    user,
    user_begin,
    user_end,
    video,
)
from sglang.lang.backend.runtime_endpoint import RuntimeEndpoint
from sglang.lang.choices import (
    greedy_token_selection,
    token_length_normalized,
    unconditional_likelihood_normalized,
)
from sglang.lang.global_config import global_config
from sglang.version import __version__

# Lazy backend clients
Anthropic = LazyImport("sglang.lang.backend.anthropic", "Anthropic")
Crusoe = LazyImport("sglang.lang.backend.crusoe", "Crusoe")
LiteLLM = LazyImport("sglang.lang.backend.litellm", "LiteLLM")
OpenAI = LazyImport("sglang.lang.backend.openai", "OpenAI")
VertexAI = LazyImport("sglang.lang.backend.vertexai", "VertexAI")

# Runtime API
ServerArgs = LazyImport("sglang.srt.server_args", "ServerArgs")
Engine = LazyImport("sglang.srt.entrypoints.engine", "Engine")

__all__ = [
    "Anthropic",
    "Crusoe",
    "Engine",
    "LiteLLM",
    "OpenAI",
    "Runtime",
    "RuntimeEndpoint",
    "ServerArgs",
    "VertexAI",
    "__version__",
    "assistant",
    "assistant_begin",
    "assistant_end",
    "flush_cache",
    "function",
    "gen",
    "gen_int",
    "gen_string",
    "get_server_info",
    "global_config",
    "greedy_token_selection",
    "image",
    "select",
    "separate_reasoning",
    "set_default_backend",
    "system",
    "system_begin",
    "system_end",
    "token_length_normalized",
    "unconditional_likelihood_normalized",
    "user",
    "user_begin",
    "user_end",
    "video",
]
