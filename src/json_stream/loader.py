from json_stream.base import StreamingJSONBase, TokenType
from json_stream.iterators import ensure_file
from json_stream.select_tokenizer import default_tokenizer
from json_stream.tokenizer_selection import choose_tokenizer


def load(fp_or_iterable, persistent=False, tokenizer=default_tokenizer,
         strings_as_files=False, **tokenizer_kwargs):
    try:
        return next(load_many(fp_or_iterable, persistent, tokenizer,
                              strings_as_files=strings_as_files, **tokenizer_kwargs))
    except StopIteration:
        raise ValueError('No JSON value found') from None


def load_many(fp_or_iterable, persistent=False, tokenizer=default_tokenizer,
              strings_as_files=False, **tokenizer_kwargs):
    fp = ensure_file(fp_or_iterable)
    chosen = choose_tokenizer(tokenizer, strings_as_files)
    token_stream = chosen(fp, **tokenizer_kwargs)
    for token_type, token in token_stream:
        if token_type == TokenType.OPERATOR:
            data = StreamingJSONBase.factory(token, token_stream, persistent)
            yield data
            data.read_all()
        else:
            yield token
