"""Compatibility shim for tokenizers >= 1.0.0.

``tokenizers`` 1.0.0 is a breaking release that reshaped the Python API that
``transformers`` (and a few SGLang code paths) still assume at import time and
at runtime.  Two classes of breakage are handled here:

1. **Removed submodules / classes** used at *module import time*:
   ``tokenizers.trainers`` (``BpeTrainer`` …) and several
   ``tokenizers.processors`` classes.  ``transformers`` imports these at the
   top of ``tokenization_utils_tokenizers.py``, so ``from tokenizers.trainers
   import BpeTrainer`` failing takes down ``AutoTokenizer`` entirely — before
   any inference happens.

2. **Runtime API changes** on the ``Tokenizer`` object itself.  In 1.0.0 the
   encoding engine moved to a new ``CompiledTokenizer``; the ``Tokenizer``
   config object lost the methods ``transformers`` calls directly:

   * ``enable_truncation`` / ``no_truncation`` / ``enable_padding`` /
     ``no_padding``  (now: assign a ``Truncation`` / ``Padding`` object to the
     ``truncation`` / ``padding`` attributes, or ``None``)
   * ``encode_batch`` / ``encode`` / ``decode`` / ``tokenize`` (now on
     ``CompiledTokenizer``)
   * ``token_to_id`` / ``id_to_token`` / ``get_vocab`` / ``get_vocab_size`` /
     ``num_special_tokens_to_add``
   * the ``encode_special_tokens`` attribute (now an ``encode`` kwarg)
   * ``Encoding`` lost ``.tokens`` / ``.offsets`` / ``.overflowing`` /
     ``.special_tokens_mask``; those are needed by ``BatchEncoding.tokens()``,
     ``BatchEncoding['special_tokens_mask']`` and the offset/overflow return
     paths.

3. **API shape changes inside still-existing classes**:
   * ``processors.TemplateProcessing`` replaced the old ``single="<s>:0 $A:0"``
     / ``special_tokens=[(...)]`` string template with a ``Sequence[dict]``
     form (``[{"seq": "A"}, {"ids": [1]}]``).  transformers builds the old
     form, so we translate it.

These are bridged by thin wrappers on the ``Tokenizer`` class (and a factory
shim for ``TemplateProcessing``) that translate the old call shapes into the
1.0.0 API.  ``Encoding`` is a Rust type that forbids new attributes, so
``encode``/``encode_batch`` return a small ``_EncodingProxy`` whose
``__class__`` is spoofed to ``Encoding`` (so every ``isinstance`` check keeps
working) and which reconstructs the removed attributes.  Everything is a
no-op for tokenizers < 1.0.0.

SGLang only *loads* an existing ``tokenizer.json`` for inference and never
trains a tokenizer, so the stubs for the training path are harmless.
"""

import sys
import threading
import types
import weakref

__all__ = ["install_tokenizers_compat"]


# --------------------------------------------------------------------------- #
# 1. Removed submodules / classes (import-time compatibility)                 #
# --------------------------------------------------------------------------- #
class _UnsupportedTokenizersAPI:
    """Stub for a tokenizers class removed in 1.0.0.

    Importing it succeeds (so ``from tokenizers.trainers import BpeTrainer``
    works); instantiating it fails with a clear message, because the only code
    that instantiates these classes trains/converts tokenizers, which SGLang
    does not do during inference.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__} was removed in tokenizers >= 1.0.0. "
            "SGLang inference loads tokenizer.json directly and does not need "
            "it. If you hit this, a training/conversion code path was reached; "
            "use a pre-built tokenizer.json instead."
        )


def _stub_module(parent_name, sub_name, attrs):
    """Register a stub submodule with the given attribute names."""

    full = f"{parent_name}.{sub_name}"
    if full in sys.modules:
        return
    parent = sys.modules.get(parent_name)
    if parent is None:
        return
    mod = types.ModuleType(full)
    mod.__doc__ = (
        f"Stub for {full} (removed in tokenizers >= 1.0.0), provided by "
        "sglang._tokenizers_compat so transformers' module-level imports "
        "succeed."
    )

    for attr_name in attrs:
        setattr(mod, attr_name, type(attr_name, (_UnsupportedTokenizersAPI,), {}))
    sys.modules[full] = mod
    setattr(parent, sub_name, mod)


def _stub_attrs(module, attr_names):
    for name in attr_names:
        if hasattr(module, name):
            continue
        setattr(module, name, type(name, (_UnsupportedTokenizersAPI,), {}))


# --------------------------------------------------------------------------- #
# 2. Runtime bridges on the Tokenizer / Encoding classes                      #
# --------------------------------------------------------------------------- #
# Maps the transformers truncation-strategy spelling ("longest_first",
# "only_first", "only_second") to the 1.0.0 enum spelling.
_STRATEGY_MAP = {
    "longest_first": "longest_first",
    "only_first": "only_first",
    "only_second": "only_second",
}


# One ``Tokenizer.compile()`` builds the whole pipeline and costs ~300-400 ms
# on a multi-hundred-thousand-token vocab, while encoding/decoding through the
# result takes microseconds.  The compat layer used to compile on every call,
# which made each tokenizer call ~1e4x slower than tokenizers 0.23 and showed
# up as "decode is very slow and everything stutters".  Compile once per
# ``Tokenizer`` and reuse it until an input that changes the pipeline (the
# truncation / padding settings) is reassigned.
_COMPILED_CACHE = weakref.WeakKeyDictionary()
_COMPILED_LOCK = threading.Lock()


def _pipeline_signature(tok):
    """State that ``compile()`` reads; a change invalidates the cached view."""

    try:
        truncation = repr(tok.truncation)
        padding = repr(tok.padding)
    except Exception:
        return None
    return (
        truncation,
        padding,
        getattr(tok, "_sglang_encode_special_tokens", False),
    )


def _compiled_for(tok):
    """Return ``tok.compile()``, cached on ``tok`` itself."""

    sig = _pipeline_signature(tok)
    with _COMPILED_LOCK:
        if sig is None:
            return tok.compile()
        try:
            cached = _COMPILED_CACHE.get(tok)
        except TypeError:
            # Not weak-referenceable: keep compiling (correct, just slower).
            return tok.compile()
        if cached is not None and cached[0] == sig:
            return cached[1]
        compiled = tok.compile()
        _COMPILED_CACHE[tok] = (sig, compiled)
        return compiled


def _install_runtime_bridge(tokenizers):
    """Add old-style methods/attrs to the 1.0.0 ``Tokenizer``/``Encoding``."""

    from tokenizers import Encoding, Padding, Tokenizer, Truncation

    if getattr(Tokenizer, "_sglang_compat_installed", False):
        return
    Tokenizer._sglang_compat_installed = True

    # Keep the original Rust descriptors so we can delegate to them.
    _truncation_desc = Tokenizer.__dict__.get("truncation")
    _padding_desc = Tokenizer.__dict__.get("padding")

    def _truncation_to_dict(obj):
        if obj is None or isinstance(obj, dict):
            return obj
        return {
            "max_length": getattr(obj, "max_length", None),
            "strategy": getattr(obj, "strategy", "longest_first"),
            "direction": getattr(obj, "direction", "right"),
            "stride": 0,
        }

    def _padding_to_dict(obj):
        if obj is None or isinstance(obj, dict):
            return obj
        return {
            "length": getattr(obj, "length", None),
            "pad_id": getattr(obj, "pad_id", 0),
            "pad_type_id": getattr(obj, "pad_type_id", 0),
            "pad_token": getattr(obj, "pad_token", "[PAD]"),
            "pad_to_multiple_of": getattr(obj, "pad_to_multiple_of", None),
            "direction": getattr(obj, "direction", "right"),
        }

    def _make_truncation(**kwargs):
        strategy = kwargs.get("strategy") or "longest_first"
        strategy = _STRATEGY_MAP.get(strategy, "longest_first")
        max_length = kwargs.get("max_length")
        if max_length is None:
            max_length = 0
        direction = kwargs.get("direction") or "right"
        return Truncation(
            max_length=max_length, strategy=strategy, direction=direction
        )

    def _make_padding(**kwargs):
        pad_token = kwargs.get("pad_token")
        if pad_token is None:
            pad_token = "[PAD]"
        return Padding(
            direction=kwargs.get("direction") or "right",
            pad_id=kwargs.get("pad_id", 0),
            pad_type_id=kwargs.get("pad_type_id", 0),
            pad_token=pad_token,
            length=kwargs.get("length"),
            pad_to_multiple_of=kwargs.get("pad_to_multiple_of"),
        )

    # -- truncation / padding: accept dicts, expose dicts ----------------- #
    def _get_truncation(self):
        return _truncation_to_dict(_truncation_desc.__get__(self))

    def _set_truncation(self, value):
        if isinstance(value, dict):
            value = _make_truncation(**value)
        _truncation_desc.__set__(self, value)

    def _get_padding(self):
        return _padding_to_dict(_padding_desc.__get__(self))

    def _set_padding(self, value):
        if isinstance(value, dict):
            value = _make_padding(**value)
        _padding_desc.__set__(self, value)

    Tokenizer.truncation = property(_get_truncation, _set_truncation)
    Tokenizer.padding = property(_get_padding, _set_padding)

    # -- old enable_* / no_* helpers -------------------------------------- #
    def enable_truncation(self, **kwargs):
        self.truncation = _make_truncation(**kwargs)

    def no_truncation(self):
        self.truncation = None

    def enable_padding(self, **kwargs):
        self.padding = _make_padding(**kwargs)

    def no_padding(self):
        self.padding = None

    Tokenizer.enable_truncation = enable_truncation
    Tokenizer.no_truncation = no_truncation
    Tokenizer.enable_padding = enable_padding
    Tokenizer.no_padding = no_padding

    # -- encode_special_tokens: attribute -> kwarg ------------------------ #
    def _get_est(self):
        return getattr(self, "_sglang_encode_special_tokens", False)

    def _set_est(self, value):
        self._sglang_encode_special_tokens = value

    Tokenizer.encode_special_tokens = property(_get_est, _set_est)

    # -- engine methods: delegate to the compiled tokenizer ---------------- #
    def _compiled(self):
        return _compiled_for(self)

    def _special_ids(compiled):
        """Ids of special/added tokens, used to build ``special_tokens_mask``."""

        ids = set()
        try:
            for tok_id, tok in compiled.added_tokens.items():
                if getattr(tok, "special", False):
                    ids.add(tok_id)
        except Exception:
            pass
        return ids

    def _wrap_encoding(self, compiled, enc):
        """Wrap a real 1.0.0 ``Encoding`` in ``_EncodingProxy`` (no-op if the
        installed tokenizers still carries the old attributes)."""

        if hasattr(enc, "tokens"):
            return enc
        return _EncodingProxy(enc, compiled, _special_ids(compiled))

    def _encode(
        self,
        input,
        pair=None,
        *,
        add_special_tokens=True,
        encode_special_tokens=None,
        **kwargs,
    ):
        if pair is not None:
            input = (input, pair)
        if encode_special_tokens is None:
            encode_special_tokens = self.encode_special_tokens
        compiled = self._compiled()
        enc = compiled.encode(
            input,
            add_special_tokens=add_special_tokens,
            encode_special_tokens=encode_special_tokens,
        )
        return self._wrap_encoding(compiled, enc)

    def _encode_batch(
        self,
        inputs,
        *,
        add_special_tokens=True,
        is_pretokenized=False,
        encode_special_tokens=None,
        **kwargs,
    ):
        if encode_special_tokens is None:
            encode_special_tokens = self.encode_special_tokens
        compiled = self._compiled()
        encs = compiled.encode_batch(
            inputs,
            add_special_tokens=add_special_tokens,
            encode_special_tokens=encode_special_tokens,
        )
        return [self._wrap_encoding(compiled, e) for e in encs]

    def _decode(self, ids, skip_special_tokens=True, **kwargs):
        return self._compiled().decode(ids, skip_special_tokens=skip_special_tokens)

    def _tokenize(self, sequence):
        return self._compiled().tokenize(sequence)

    def _token_to_id(self, token):
        return self._compiled().token_to_id(token)

    def _id_to_token(self, index):
        return self._compiled().id_to_token(index)

    def _get_vocab(self, with_added_tokens=True):
        return self._compiled().get_vocab(with_added_tokens=with_added_tokens)

    def _get_vocab_size(self, with_added_tokens=True):
        return self._compiled().get_vocab_size(with_added_tokens=with_added_tokens)

    def _get_added_tokens_decoder(self):
        return dict(self._compiled().added_tokens)

    def _num_special_tokens_to_add(self, pair=False):
        compiled = self._compiled()
        empty = "" if not pair else ("", "")
        return len(compiled.encode(empty, add_special_tokens=True).ids)

    Tokenizer.encode = _encode
    Tokenizer.encode_batch = _encode_batch
    Tokenizer.decode = _decode
    Tokenizer.tokenize = _tokenize
    Tokenizer.token_to_id = _token_to_id
    Tokenizer.id_to_token = _id_to_token
    Tokenizer.get_vocab = _get_vocab
    Tokenizer.get_vocab_size = _get_vocab_size
    Tokenizer.get_added_tokens_decoder = _get_added_tokens_decoder
    Tokenizer.num_special_tokens_to_add = _num_special_tokens_to_add

    class _EncodingProxy:
        """Substitute for 1.0.0's ``Encoding`` that re-adds dropped attrs.

        ``tokenizers.Encoding`` is a Rust type: no arbitrary attributes, no
        weakref, no subclassing.  transform's ``BatchEncoding`` needs
        ``tokens`` / ``special_tokens_mask`` / ``offsets`` / ``overflowing`` /
        ``n_sequences`` / ``sequence_ids`` which 1.0.0 removed.  We wrap the
        real encoding and *spoof* ``__class__`` so ``isinstance(proxy,
        Encoding)`` is still True — keeping every isinstance/type check in
        transformers working.

        ``ids``/``type_ids``/``attention_mask`` are served from the real
        encoding; the rest are reconstructed here.
        """

        __class__ = Encoding

        def __init__(self, enc, compiled, special_ids):
            object.__setattr__(self, "_enc", enc)
            object.__setattr__(self, "_special_ids", special_ids)
            n = len(enc.ids)
            try:
                toks = [compiled.id_to_token(i) for i in enc.ids]
                if any(t is None for t in toks):
                    toks = [t if t is not None else "" for t in toks]
            except Exception:
                toks = [""] * n
            object.__setattr__(self, "_tokens", toks)
            object.__setattr__(self, "_n", n)

        @property
        def ids(self):
            return self._enc.ids

        @property
        def type_ids(self):
            return self._enc.type_ids

        @property
        def attention_mask(self):
            return self._enc.attention_mask

        def __getattr__(self, name):
            return getattr(self._enc, name)

        @property
        def tokens(self):
            return self._tokens

        @property
        def offsets(self):
            return [(0, 0)] * self._n

        @property
        def overflowing(self):
            return None

        @property
        def n_sequences(self):
            return 2 if any(t == 1 for t in self._enc.type_ids) else 1

        @property
        def words(self):
            return list(range(self._n))

        @property
        def sequence_ids(self):
            return list(self._enc.type_ids)

        @property
        def special_tokens_mask(self):
            ids = self._special_ids
            return [1 if i in ids else 0 for i in self._enc.ids]

        def __len__(self):
            return self._n

        def __repr__(self):
            return f"Encoding(ids={self.ids})"

    Tokenizer._compiled = _compiled
    Tokenizer._wrap_encoding = _wrap_encoding

    # The bridge installs the TemplateProcessing factory too.
    _install_template_processing_bridge(tokenizers)


# --------------------------------------------------------------------------- #
# 3. TemplateProcessing: old string template -> 1.0.0 Sequence[dict]          #
# --------------------------------------------------------------------------- #
def _install_template_processing_bridge(tokenizers):
    """Bridge the 1.0.0 ``TemplateProcessing`` to the old call signature.

    transformers (``update_post_processor``) builds a post-processor like::

        TemplateProcessing(
            single="<s>:0 $A:0 </s>:0",
            pair="<s>:0 $A:0 </s>:0 <s>:1 $B:1 </s>:1",
            special_tokens=[("<s>", 0), ("</s>", 1)],
        )

    1.0.0 replaced this with a ``Sequence[dict]`` form::

        TemplateProcessing(
            single=[{"ids": [0]}, {"seq": "A"}, {"ids": [1]}],
            pair=[{"ids": [0]}, {"seq": "A"}, {"ids": [1]},
                  {"ids": [0]}, {"seq": "B", "type_id": 1}, {"ids": [1]}],
        )

    The real ``TemplateProcessing`` is a Rust type: its ``__new__`` cannot be
    nested/re-entered, so we cannot simply wrap it.  Instead we replace the
    name ``processors.TemplateProcessing`` with a thin Python factory that
    detects old-style kwargs, translates them, and calls the original class.
    New-style calls pass straight through.
    """

    from tokenizers import processors

    orig_tp = getattr(processors, "TemplateProcessing", None)
    if orig_tp is None or getattr(orig_tp, "_sglang_compat_installed", False):
        return
    orig_tp._sglang_compat_installed = True
    def _parse_old_template(template, special_map, seq_letter_types):
        """Convert ``"<s>:0 $A:0 </s>:0"`` (+ special map) -> ``[dict]``.

        ``special_map`` maps ``content`` -> id (by best effort).
        ``seq_letter_types`` maps letter ("A"/"B") -> sequence type_id.
        """

        pieces = []
        for chunk in template.split():
            content, sep, type_str = chunk.rpartition(":")
            if not sep:
                content, type_id = chunk, 0
            else:
                try:
                    type_id = int(type_str)
                except ValueError:
                    content, type_id = chunk, 0
            if content == "$A":
                pieces.append({"seq": "A", "type_id": seq_letter_types.get("A", 0)})
            elif content == "$B":
                pieces.append({"seq": "B", "type_id": seq_letter_types.get("B", 1)})
            else:
                tok_id = special_map.get(content)
                if tok_id is None:
                    continue
                pieces.append({"ids": [tok_id]})
        if not pieces:
            pieces = [{"seq": "A"}]
        return pieces

    class _TemplateProcessingBridge:
        """Factory shim: accepts old *and* new TemplateProcessing kwargs."""

        def __new__(cls, *args, **kwargs):
            single = kwargs.get("single")
            pair = kwargs.get("pair")
            special_tokens = kwargs.pop("special_tokens", None)
            old_style = isinstance(single, str) or isinstance(pair, str)
            if old_style:
                special_map = {}
                if special_tokens:
                    for item in special_tokens:
                        try:
                            tok, tid = item
                        except (TypeError, ValueError):
                            continue
                        special_map.setdefault(str(tok), tid)
                seq_letter_types = {"A": 0, "B": 1}
                new_single = (
                    _parse_old_template(single, special_map, seq_letter_types)
                    if single
                    else None
                )
                new_pair = (
                    _parse_old_template(pair, special_map, seq_letter_types)
                    if pair
                    else None
                )
                return orig_tp(single=new_single, pair=new_pair)
            # New-style: strip the legacy kwarg, pass through.
            kwargs.pop("special_tokens", None)
            return orig_tp(*args, **kwargs)

    _TemplateProcessingBridge.__name__ = "TemplateProcessing"
    _TemplateProcessingBridge.__qualname__ = "TemplateProcessing"
    _TemplateProcessingBridge._orig = orig_tp
    processors.TemplateProcessing = _TemplateProcessingBridge


# --------------------------------------------------------------------------- #
# 4. Entry point                                                              #
# --------------------------------------------------------------------------- #
def _parse_version(version):
    """Return ``(major, minor)`` from a tokenizers version string.

    Handles PEP 440 forms like ``"1.0.0"``, ``"1.0.0rc5"``, ``"1.0.0-rc.5"``
    and ``"0.23.3"``.  Returns ``(None, None)`` when it cannot be parsed.
    """

    head = version.split("+")[0].strip()
    # Drop any pre/post/dev suffix: keep the leading dotted numeric part.
    numeric = ""
    for ch in head:
        if ch.isdigit() or ch == ".":
            numeric += ch
        else:
            break
    parts = numeric.split(".")
    try:
        major = int(parts[0])
    except (ValueError, IndexError):
        return None, None
    try:
        minor = int(parts[1])
    except (ValueError, IndexError):
        minor = 0
    return major, minor


def _looks_like_tokenizers_1(tokenizers):
    """Runtime probe: confirm the 1.0-only API surface is really present.

    Version strings can lie (vendored builds, backports).  The bridge assumes
    ``compile()``/``CompiledTokenizer`` and the ``Truncation``/``Padding``
    classes exist; if they do not, leave the installed tokenizers untouched
    rather than risk breaking a working (older) install.
    """

    Tokenizer = getattr(tokenizers, "Tokenizer", None)
    if Tokenizer is None:
        return False
    if not callable(getattr(Tokenizer, "compile", None)):
        return False
    for name in ("Truncation", "Padding", "Encoding"):
        if not hasattr(tokenizers, name):
            return False
    return True


def install_tokenizers_compat():
    """Inject stubs and runtime bridges for tokenizers >= 1.0.0.

    Safe to call multiple times and before ``tokenizers`` is importable.
    A no-op for tokenizers < 1.0.0.
    """

    try:
        import tokenizers
    except ImportError:
        return

    version = getattr(tokenizers, "__version__", "0.0.0")
    major, minor = _parse_version(version)
    if major is None:
        return

    # Defence in depth: the bridge below rewrites ``Tokenizer.encode``,
    # ``processors.TemplateProcessing`` etc. and assumes the 1.0.0 API shape.
    # Older releases (0.x) already expose the old API natively, so touching
    # them would double-wrap and break them.  Bail out unless tokenizers is
    # *actually* the 1.0 line.  If this ever mis-detects, the runtime probes
    # below additionally verify that the 1.0-only names are present.
    if major < 1:
        return
    if not _looks_like_tokenizers_1(tokenizers):
        return

    # Import-time stubs for submodules/classes 1.0.0 removed.
    _stub_module(
        "tokenizers",
        "trainers",
        ("BpeTrainer", "UnigramTrainer", "WordLevelTrainer", "WordPieceTrainer"),
    )

    try:
        from tokenizers import processors
    except ImportError:
        processors = None
    if processors is not None:
        _stub_attrs(
            processors,
            ("BertProcessing", "ByteLevel", "RobertaProcessing", "Sequence"),
        )

    # Runtime bridges (Tokenizer / Encoding / TemplateProcessing).
    try:
        _install_runtime_bridge(tokenizers)
    except Exception:
        import traceback

        traceback.print_exc()
        return
