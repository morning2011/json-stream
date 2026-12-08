from json_stream.select_tokenizer import default_tokenizer
from json_stream.tokenizer import tokenize, tokenize_streaming_strings


def choose_tokenizer(tokenizer, strings_as_files):
    """
    Resolve the tokenizer callable for a parse.

    Streaming string values (``strings_as_files=True``) are only implemented by
    the pure-Python chunked tokenizer. If the caller left the tokenizer at its
    default (the Rust tokenizer, or the Python fallback), transparently select
    the streaming-capable Python tokenizer so the feature works out of the box.
    An explicitly supplied tokenizer is always honoured and will surface its
    own error if it cannot stream strings.
    """
    if not strings_as_files:
        return tokenizer
    if tokenizer is default_tokenizer or tokenizer is tokenize:
        return tokenize_streaming_strings
    return tokenizer
