from warnings import warn

from json_stream.tokenizer import tokenize

try:
    from json_stream_rs_tokenizer import rust_tokenizer_or_raise, ExtensionException
except ImportError:
    # The native tokenizer package is not installed (or is not importable in
    # this environment); the pure python tokenizer is the default.
    default_tokenizer = tokenize
else:
    try:
        default_tokenizer = rust_tokenizer_or_raise()
    except ExtensionException as e:  # pragma: no cover
        warn(str(e), category=ImportWarning)  # ImportWarnings are ignored by default
        default_tokenizer = tokenize

__all__ = ['default_tokenizer']
