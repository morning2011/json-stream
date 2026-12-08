"""
Originally based on tokenizer from the NAYA project
https://github.com/danielyule/naya
Copyright (c) 2019 Daniel Yule
"""
import io
import unicodedata
from typing import Iterator, Optional, Tuple, Union

from json_stream.strings import JsonStringReader

SURROGATE = 'Cs'


class TokenType:
    OPERATOR = 0
    STRING = 1
    NUMBER = 2
    BOOLEAN = 3
    NULL = 4


Primitive = Union[str, int, float, bool, None]
Token = Tuple[int, Primitive]


class State:
    WHITESPACE = 0
    INTEGER_0 = 1
    INTEGER_SIGN = 2
    INTEGER = 3
    INTEGER_EXP = 4
    INTEGER_EXP_0 = 5
    FLOATING_POINT_0 = 6
    FLOATING_POINT = 8
    STRING = 9
    STRING_ESCAPE = 10
    STRING_END = 11
    TRUE_1 = 12
    TRUE_2 = 13
    TRUE_3 = 14
    FALSE_1 = 15
    FALSE_2 = 16
    FALSE_3 = 17
    FALSE_4 = 18
    NULL_1 = 19
    NULL_2 = 20
    NULL_3 = 21
    UNICODE = 22
    UNICODE_SURROGATE_START = 23
    UNICODE_SURROGATE_STRING_ESCAPE = 24
    UNICODE_SURROGATE = 25
    NAN_1 = 26
    NAN_2 = 27
    INF_1 = 28
    INF_2 = 29
    INF_3 = 30
    INF_4 = 31
    INF_5 = 32
    INF_6 = 33
    INF_7 = 34


class SpecialChar:
    # Kind of a hack but simple: if we used the empty string "" to represent
    # EOF, expressions like `char in "0123456789"` would be true for EOF, which
    # is confusing. If we used a non-string, they would result in TypeErrors.
    # By using the string "EOF", they work as expected. The only thing we have
    # to be careful about is to not ever use "EOF" in any such strings used for
    # char membership checking, which we have no reason to do anyway.
    EOF = "EOF"


def _guess_encoding(stream):
    # if it looks like a urllib response, get the charset from the headers (if any)
    try:
        encoding = stream.headers.get_content_charset()
    except:  # noqa
        encoding = None
    if encoding is None:
        # JSON is supposed to be UTF-8
        # https://tools.ietf.org/id/draft-ietf-json-rfc4627bis-09.html#:~:text=The%20default%20encoding%20is%20UTF,16%20and%20UTF%2D32).
        encoding = 'utf-8'
    return encoding


def _ensure_text(stream):
    data = stream.read(0)
    if isinstance(data, bytes):
        encoding = _guess_encoding(stream)
        return io.TextIOWrapper(stream, encoding=encoding)
    return stream


class Tokenizer(Iterator[Token]):
    """
    The JSON state machine lives in process_char(), which does no I/O: it takes one
    character and returns (advance, token). Reading from the stream is done separately
    in __next__, so other ways of feeding characters (buffered or async reads) can
    reuse the same state machine.
    """
    def __init__(self, stream):
        self.stream = stream
        self._text_stream = False
        self.token_buffer = []
        self.unicode_buffer = ""
        self.state = State.WHITESPACE
        self.index = -1
        self.c = None
        self.advance = True
        self.eof = False

    def is_delimiter(self, char: str):
        return char.isspace() or char in "{}[]:," or char == SpecialChar.EOF

    def process_char(self, char: str) -> Tuple[bool, Optional[Token]]:
        state = self.state
        advance = True
        add_char = False
        token = None
        if state == State.WHITESPACE:
            if char == "{":
                token = (TokenType.OPERATOR, "{")
            elif char == "}":
                token = (TokenType.OPERATOR, "}")
            elif char == "[":
                token = (TokenType.OPERATOR, "[")
            elif char == "]":
                token = (TokenType.OPERATOR, "]")
            elif char == ",":
                token = (TokenType.OPERATOR, ",")
            elif char == ":":
                token = (TokenType.OPERATOR, ":")
            elif char == "\"":
                state = State.STRING
            elif char in "123456789":
                state = State.INTEGER
                add_char = True
            elif char == "0":
                state = State.INTEGER_0
                add_char = True
            elif char == "-":
                state = State.INTEGER_SIGN
                add_char = True
            elif char == "f":
                state = State.FALSE_1
            elif char == "t":
                state = State.TRUE_1
            elif char == "n":
                state = State.NULL_1
            elif char == "N":
                state = State.NAN_1
            elif char == "I":
                state = State.INF_1
            elif not char.isspace() and not char == SpecialChar.EOF:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.INTEGER:
            if char in "0123456789":
                add_char = True
            elif char == ".":
                state = State.FLOATING_POINT_0
                add_char = True
            elif char == "e" or char == 'E':
                state = State.INTEGER_EXP_0
                add_char = True
            elif self.is_delimiter(char):
                state = State.WHITESPACE
                token = (TokenType.NUMBER, int("".join(self.token_buffer)))
                advance = False
            else:
                raise ValueError("A number must contain only digits.  Got '{}'".format(char))
        elif state == State.INTEGER_0:
            if char == ".":
                state = State.FLOATING_POINT_0
                add_char = True
            elif char == "e" or char == 'E':
                state = State.INTEGER_EXP_0
                add_char = True
            elif self.is_delimiter(char):
                state = State.WHITESPACE
                token = (TokenType.NUMBER, 0)
                advance = False
            else:
                raise ValueError("A 0 must be followed by a '.' or a 'e'.  Got '{0}'".format(char))
        elif state == State.INTEGER_SIGN:
            if char == "0":
                state = State.INTEGER_0
                add_char = True
            elif char in "123456789":
                state = State.INTEGER
                add_char = True
            elif char == "I":
                state = State.INF_1
            else:
                raise ValueError("A - must be followed by a digit or Infinity.  Got '{0}'".format(char))
        elif state == State.INTEGER_EXP_0:
            if char == "+" or char == "-" or char in "0123456789":
                state = State.INTEGER_EXP
                add_char = True
            else:
                raise ValueError("An e in a number must be followed by a '+', '-' or digit.  Got '{0}'".format(char))
        elif state == State.INTEGER_EXP:
            if char in "0123456789":
                add_char = True
            elif self.is_delimiter(char):
                token = (TokenType.NUMBER, float("".join(self.token_buffer)))
                state = State.WHITESPACE
                advance = False
            else:
                raise ValueError("A number exponent must consist only of digits.  Got '{}'".format(char))
        elif state == State.FLOATING_POINT:
            if char in "0123456789":
                add_char = True
            elif char == "e" or char == "E":
                state = State.INTEGER_EXP_0
                add_char = True
            elif self.is_delimiter(char):
                token = (TokenType.NUMBER, float("".join(self.token_buffer)))
                state = State.WHITESPACE
                advance = False
            else:
                raise ValueError("A number must include only digits")
        elif state == State.FLOATING_POINT_0:
            if char in "0123456789":
                state = State.FLOATING_POINT
                add_char = True
            else:
                raise ValueError("A number with a decimal point must be followed by a fractional part")
        elif state == State.FALSE_1:
            if char == "a":
                state = State.FALSE_2
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.FALSE_2:
            if char == "l":
                state = State.FALSE_3
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.FALSE_3:
            if char == "s":
                state = State.FALSE_4
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.FALSE_4:
            if char == "e":
                state = State.WHITESPACE
                token = (TokenType.BOOLEAN, False)
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.TRUE_1:
            if char == "r":
                state = State.TRUE_2
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.TRUE_2:
            if char == "u":
                state = State.TRUE_3
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.TRUE_3:
            if char == "e":
                state = State.WHITESPACE
                token = (TokenType.BOOLEAN, True)
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.NULL_1:
            if char == "u":
                state = State.NULL_2
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.NULL_2:
            if char == "l":
                state = State.NULL_3
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.NULL_3:
            if char == "l":
                state = State.WHITESPACE
                token = (TokenType.NULL, None)
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.NAN_1:
            if char == "a":
                state = State.NAN_2
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.NAN_2:
            if char == "N":
                state = State.WHITESPACE
                token = (TokenType.NUMBER, float("NaN"))
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.INF_1:
            if char == "n":
                state = State.INF_2
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.INF_2:
            if char == "f":
                state = State.INF_3
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.INF_3:
            if char == "i":
                state = State.INF_4
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.INF_4:
            if char == "n":
                state = State.INF_5
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.INF_5:
            if char == "i":
                state = State.INF_6
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.INF_6:
            if char == "t":
                state = State.INF_7
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.INF_7:
            if char == "y":
                state = State.WHITESPACE
                token = (TokenType.NUMBER, float("".join(self.token_buffer) + "Infinity"))
            else:
                raise ValueError("Invalid JSON character: '{0}'".format(char))
        elif state == State.STRING:
            if char == "\"":
                token = (TokenType.STRING, "".join(self.token_buffer))
                state = State.STRING_END
            elif char == "\\":
                state = State.STRING_ESCAPE
            elif char == SpecialChar.EOF:
                raise ValueError("Unterminated string at end of file")
            else:
                add_char = True
        elif state == State.STRING_END:
            if self.is_delimiter(char):
                advance = False
                state = State.WHITESPACE
            else:
                raise ValueError("Expected whitespace or an operator after string.  Got '{}'".format(char))
        elif state == State.STRING_ESCAPE:
            state = State.STRING
            if char == "\\" or char == "\"":
                add_char = True
            elif char == "b":
                char = "\b"
                add_char = True
            elif char == "f":
                char = "\f"
                add_char = True
            elif char == "n":
                char = "\n"
                add_char = True
            elif char == "t":
                char = "\t"
                add_char = True
            elif char == "r":
                char = "\r"
                add_char = True
            elif char == "/":
                char = "/"
                add_char = True
            elif char == "u":
                state = State.UNICODE
                self.unicode_buffer = ""
            else:
                raise ValueError("Invalid string escape: {}".format(char))
        elif state == State.UNICODE:
            if char == SpecialChar.EOF:
                raise ValueError('Unterminated unicode literal at end of file')
            self.unicode_buffer += char
            if len(self.unicode_buffer) == 4:
                try:
                    code_point = int(self.unicode_buffer, 16)
                except ValueError:
                    raise ValueError(f"Invalid unicode literal: \\u{self.unicode_buffer}")
                char = chr(code_point)
                if unicodedata.category(char) == SURROGATE:
                    state = State.UNICODE_SURROGATE_START
                else:
                    state = State.STRING
                    add_char = True
        elif state == State.UNICODE_SURROGATE_START:
            if char == "\\":
                state = State.UNICODE_SURROGATE_STRING_ESCAPE
            elif char == SpecialChar.EOF:
                raise ValueError("Unpaired UTF-16 surrogate at end of file")
            else:
                raise ValueError(f"Unpaired UTF-16 surrogate")

        elif state == State.UNICODE_SURROGATE_STRING_ESCAPE:
            if char == "u":
                state = State.UNICODE_SURROGATE
            elif char == SpecialChar.EOF:
                raise ValueError("Unpaired UTF-16 surrogate at end of file")
            else:
                raise ValueError(f"Unpaired UTF-16 surrogate")

        elif state == State.UNICODE_SURROGATE:
            if char == SpecialChar.EOF:
                raise ValueError('Unterminated unicode literal at end of file')
            self.unicode_buffer += char
            if len(self.unicode_buffer) == 8:
                code_point_1 = int(self.unicode_buffer[:4], 16)
                try:
                    code_point_2 = int(self.unicode_buffer[4:], 16)
                except ValueError:
                    raise ValueError(f"Invalid unicode literal: \\u{self.unicode_buffer[4:]}")
                char = chr(code_point_2)
                if unicodedata.category(char) != SURROGATE:
                    raise ValueError(f"Second half of UTF-16 surrogate pair is not a surrogate!")
                try:
                    pair = int.to_bytes(code_point_1, 2, 'little') + int.to_bytes(code_point_2, 2, 'little')
                    char = pair.decode('utf-16-le')
                except ValueError:
                    raise ValueError(
                        f"Error decoding UTF-16 surrogate pair \\u{self.unicode_buffer[:4]}\\u{self.unicode_buffer[4:]}"
                    )
                state = State.STRING
                add_char = True

        if add_char:
            self.token_buffer.append(char)
        self.state = state

        return advance, token

    def __next__(self) -> Token:
        if not self._text_stream:
            self.stream = _ensure_text(self.stream)
            self._text_stream = True
        while not self.eof:
            if self.advance:
                self.c = self.stream.read(1)
                self.index += 1
                if not self.c:
                    self.eof = True
                    _, token = self.process_char(SpecialChar.EOF)
                    if token:
                        return token
                    break
            try:
                self.advance, token = self.process_char(self.c)
            except ValueError as e:
                raise ValueError("".join([e.args[0], " at index {}".format(self.index)]))
            if token:
                self.token_buffer = []
                return token
        raise StopIteration()

    def __iter__(self) -> Iterator[Token]:
        return self


class _StringBodyStream:
    """Adapts a tokenizer's underlying text stream for a JsonStringReader."""

    def __init__(self, tokenizer: 'BufferedTokenizer'):
        self._tokenizer = tokenizer

    def read(self, size=-1) -> str:
        return self._tokenizer.stream.read(size)


class BufferedTokenizer(Tokenizer):
    """
    A tokenizer that reads its input in chunks rather than one character at a
    time.

    Chunked reading keeps memory bounded for very long string values: a string
    is decoded by a :class:`~json_stream.strings.JsonStringReader` which scans
    whole chunks at a time instead of buffering every character.

    When ``strings_as_files`` is true, string tokens are yielded as
    :class:`~json_stream.strings.JsonStringReader` file-like objects instead of
    complete ``str`` values, so arbitrarily long strings can be consumed
    incrementally. A string that has not been fully read is drained
    automatically when the next token is requested, leaving the parser
    positioned correctly for subsequent fields.
    """

    def __init__(self, stream, strings_as_files=False, buffering=io.DEFAULT_BUFFER_SIZE):
        super().__init__(stream)
        self.strings_as_files = strings_as_files
        if not isinstance(buffering, int) or buffering <= 0:
            buffering = io.DEFAULT_BUFFER_SIZE
        self.chunk_size = buffering
        self._buffer = ''
        self._string_reader: Optional[JsonStringReader] = None
        # object keys are always returned as plain str; only values are streamed
        self._expect_key = False

    def _fill(self) -> None:
        if not self._buffer:
            self._buffer = self.stream.read(self.chunk_size)

    def _next_char(self) -> str:
        self._fill()
        if not self._buffer:
            return SpecialChar.EOF
        char, self._buffer = self._buffer[0], self._buffer[1:]
        self.index += 1
        return char

    def _unread(self, char: str) -> None:
        self._buffer = char + self._buffer
        self.index -= 1

    def expect_key(self) -> None:
        """Mark that the next string token is an object key, not a value.

        Keys are always decoded to plain ``str`` even in strings-as-files mode.
        """
        self._expect_key = True

    def __next__(self) -> Token:
        if not self._text_stream:
            self.stream = _ensure_text(self.stream)
            self._text_stream = True
        # finish off any streamed string before moving to the next token, so
        # later fields remain reachable even if the caller stopped reading it
        if self._string_reader is not None:
            self._close_string_reader(self._string_reader)
            self._string_reader = None

        char = self._next_char()
        while char.isspace():
            char = self._next_char()
        if char == SpecialChar.EOF:
            raise StopIteration()
        if char in "{}[]:,":
            return TokenType.OPERATOR, char
        if char == '"':
            return self._read_string()
        if char in "tfn":
            return self._read_literal(char)
        return self._read_number(char)

    def _read_string(self) -> Token:
        # hand any read-ahead chars to the reader; chars past the closing
        # quote come back in reader.buffer and rejoin the tokenizer buffer
        reader = JsonStringReader(_StringBodyStream(self), self._buffer)
        self._buffer = ''
        is_key = self._expect_key
        self._expect_key = False
        if self.strings_as_files and not is_key:
            self._string_reader = reader
            return TokenType.STRING, reader
        value = reader.read()
        self._buffer = reader.buffer
        return TokenType.STRING, value

    def _close_string_reader(self, reader: JsonStringReader) -> None:
        if not reader.end_of_string:
            # discard the remainder without ever holding it all at once
            while reader.read(io.DEFAULT_BUFFER_SIZE):
                pass
        self._buffer = reader.buffer + self._buffer

    def _read_literal(self, first: str) -> Token:
        for word, token in (
            ('true', (TokenType.BOOLEAN, True)),
            ('false', (TokenType.BOOLEAN, False)),
            ('null', (TokenType.NULL, None)),
        ):
            if first == word[0]:
                chars = first
                for expected in word[1:]:
                    char = self._next_char()
                    chars += char
                    if char != expected:
                        raise ValueError(f"Invalid JSON literal: {chars} at index {self.index}")
                return token
        raise ValueError(f"Invalid JSON character: {first} at index {self.index}")

    def _read_number(self, first: str) -> Token:
        chars = [first]
        char = self._next_char()
        while not (char.isspace() or char in "{}[]:," or char == SpecialChar.EOF):
            chars.append(char)
            char = self._next_char()
        if char != SpecialChar.EOF:
            self._unread(char)
        text = ''.join(chars)
        try:
            if any(mark in text for mark in '.eE'):
                return TokenType.NUMBER, float(text)
            return TokenType.NUMBER, int(text)
        except ValueError:
            raise ValueError(f"Invalid number: {text} at index {self.index}")


def tokenize(stream) -> Iterator[Token]:
    return Tokenizer(stream)


def tokenize_streaming_strings(stream, *, buffering=io.DEFAULT_BUFFER_SIZE) -> Iterator[Token]:
    """
    Tokenize a stream while yielding string values as
    :class:`~json_stream.strings.JsonStringReader` file-like objects.

    Only used when callers explicitly request streaming string values; the
    regular :func:`tokenize` tokenizer (or the Rust tokenizer) is unchanged
    for normal parsing.
    """
    return BufferedTokenizer(stream, strings_as_files=True, buffering=buffering)
