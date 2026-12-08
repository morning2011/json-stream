from json_stream.base import StreamingJSONObject, StreamingJSONList, StreamingJSONBase
from json_stream.iterators import ensure_file
from json_stream.select_tokenizer import default_tokenizer
from json_stream.strings import JsonStringReader
from json_stream.tokenizer import TokenType
from json_stream.tokenizer_selection import choose_tokenizer


def _visit(obj, visitor, path):
    k = None
    if isinstance(obj, StreamingJSONObject):
        for k, v in obj.items():
            _visit(v, visitor, path + (k,))
        if k is None:
            visitor({}, path)
    elif isinstance(obj, StreamingJSONList):
        for k, v in enumerate(obj):
            _visit(v, visitor, path + (k,))
        if k is None:
            visitor([], path)
    elif isinstance(obj, JsonStringReader):
        # consume the streamed string and hand the visitor its full value
        visitor(obj.read(), path)
    else:
        visitor(obj, path)


def visit_many(fp_or_iterator, visitor, tokenizer=default_tokenizer,
               strings_as_files=False, **tokenizer_kwargs):
    fp = ensure_file(fp_or_iterator)
    chosen = choose_tokenizer(tokenizer, strings_as_files)
    token_stream = chosen(fp, **tokenizer_kwargs)
    for token_type, token in token_stream:
        if token_type == TokenType.OPERATOR:
            obj = StreamingJSONBase.factory(token, token_stream, persistent=False)
            _visit(obj, visitor, ())
            obj.read_all()
        else:
            # primitives, and streamed strings (handled inside _visit)
            _visit(token, visitor, ())
        yield


def visit(fp_or_iterator, visitor, tokenizer=default_tokenizer,
          strings_as_files=False, **tokenizer_kwargs):
    try:
        next(visit_many(fp_or_iterator, visitor, tokenizer,
                        strings_as_files=strings_as_files, **tokenizer_kwargs))
    except StopIteration:
        raise ValueError('No JSON value found') from None
