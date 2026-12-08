import json_stream
from json_stream.select_tokenizer import default_tokenizer


CONTENT_CHUNK_SIZE = 10 * 1024


def _to_iterable(response, chunk_size):
    return response.iter_content(chunk_size=chunk_size)


def load(response, persistent=False, tokenizer=default_tokenizer, chunk_size=CONTENT_CHUNK_SIZE,
         strings_as_files=False):
    return json_stream.load(_to_iterable(response, chunk_size), persistent=persistent,
                            tokenizer=tokenizer, strings_as_files=strings_as_files)


def load_many(response, persistent=False, tokenizer=default_tokenizer, chunk_size=CONTENT_CHUNK_SIZE,
              strings_as_files=False):
    return json_stream.load_many(_to_iterable(response, chunk_size), persistent=persistent,
                                 tokenizer=tokenizer, strings_as_files=strings_as_files)


def visit(response, visitor, tokenizer=default_tokenizer, chunk_size=CONTENT_CHUNK_SIZE,
          strings_as_files=False):
    return json_stream.visit(_to_iterable(response, chunk_size), visitor, tokenizer=tokenizer,
                             strings_as_files=strings_as_files)


def visit_many(response, visitor, tokenizer=default_tokenizer, chunk_size=CONTENT_CHUNK_SIZE,
               strings_as_files=False):
    return json_stream.visit_many(_to_iterable(response, chunk_size), visitor, tokenizer=tokenizer,
                                  strings_as_files=strings_as_files)
