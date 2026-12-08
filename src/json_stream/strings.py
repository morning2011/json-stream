"""
Streaming readers for JSON string values.

``JsonStringReader`` exposes the decoded content of a single JSON string as a
text file-like object, so that string values which are too large to hold in
memory can be consumed in bounded-size chunks.

The underlying byte stream may be split into reads at any point (network
packets, iterator chunks, arbitrary buffer boundaries). Escape sequences
split across those boundaries are resumed transparently via the internal
state machine, so the decoded output is identical to what a whole-document
JSON parser would produce.
"""
import io
import unicodedata
from typing import Optional

SURROGATE = 'Cs'

# escape-processing states
CHAR = 1
STRING_ESCAPE = 2
UNICODE = 3
UNICODE_SURROGATE_START = 4
UNICODE_SURROGATE_STRING_ESCAPE = 5
UNICODE_SURROGATE = 6

# the single-character JSON escape sequences
_ESCAPE_CODES = {
    '\\': '\\',
    '"': '"',
    '/': '/',
    'b': '\b',
    'f': '\f',
    'n': '\n',
    't': '\t',
    'r': '\r',
}


class JsonStringReader(io.TextIOBase):
    """
    A readable text stream yielding the *decoded* contents of one JSON string.

    The opening ``"`` of the string must already have been consumed by the
    caller. Raw JSON text is read from ``stream`` (a text-mode file-like
    object). Any characters the caller had already read ahead (including the
    start of this string's body) are passed as ``initial_buffer``.

    Content is produced lazily in chunks of at most
    :data:`io.DEFAULT_BUFFER_SIZE` decoded characters, so memory use stays
    bounded regardless of the length of the string. Characters after the
    closing ``"`` are never consumed from the underlying stream; once the end
    of the string is reached they are available in :attr:`buffer` for the
    enclosing tokenizer.
    """

    def __init__(self, stream, initial_buffer: str = ''):
        self.stream = stream
        # raw JSON-string syntax read ahead but not fully processed
        self.buffer = initial_buffer
        # decoded characters produced but not yet handed to the caller
        self._pending = ''
        self.unicode_buffer = ''
        self.state = CHAR
        self.end_of_string = False

    @property
    def complete(self) -> bool:
        """True once the whole string has been decoded and handed out."""
        return self.end_of_string and not self._pending and not self.buffer

    def readable(self) -> bool:
        return True

    # ------------------------------------------------------------------ read
    def read(self, size: Optional[int] = -1) -> str:
        if size is None or size < 0:
            parts = [self._take_pending()]
            while not self.end_of_string:
                chunk = self._pull()
                if not chunk:
                    raise ValueError("Unterminated string at end of file")
                parts.append(self._scan(chunk, None))
            return ''.join(parts)
        if size == 0:
            return ''
        result = self._take_pending(size)
        while len(result) < size and not self.end_of_string:
            chunk = self._pull()
            if not chunk:
                raise ValueError("Unterminated string at end of file")
            result += self._scan(chunk, size - len(result))
        return result

    def _pull(self) -> str:
        if self.buffer:
            chunk, self.buffer = self.buffer, ''
        else:
            chunk = self.stream.read(io.DEFAULT_BUFFER_SIZE)
        return chunk

    def _take_pending(self, n: Optional[int] = None) -> str:
        if not self._pending:
            return ''
        if n is None or n >= len(self._pending):
            out, self._pending = self._pending, ''
        else:
            out, self._pending = self._pending[:n], self._pending[n:]
        return out

    # ------------------------------------------------------------- the scanner
    def _scan(self, chunk: str, budget: Optional[int]) -> str:
        """Feed the raw characters of one chunk through the escape machine."""
        state = self.state
        unicode_buffer = self.unicode_buffer
        out = []
        n = len(chunk)
        i = 0
        # index where the current run of not-yet-emitted raw text begins;
        # None while inside an escape (the raw syntax emits no text yet)
        text_start = 0 if state == CHAR else None
        closed = False

        while i < n:
            char = chunk[i]
            if state == CHAR:
                if char == '"':
                    if text_start is not None:
                        out.append(chunk[text_start:i])
                    self.end_of_string = True
                    # everything after the closing quote belongs to the tokenizer
                    self.buffer = chunk[i + 1:]
                    closed = True
                    break
                if char == '\\':
                    if text_start is not None:
                        out.append(chunk[text_start:i])
                    text_start = None
                    state = STRING_ESCAPE
                i += 1
            elif state == STRING_ESCAPE:
                decoded = _ESCAPE_CODES.get(char)
                if decoded is not None:
                    out.append(decoded)
                    state = CHAR
                    text_start = i + 1
                elif char == 'u':
                    state = UNICODE
                    unicode_buffer = ''
                else:
                    raise ValueError(f"Invalid string escape: {char}")
                i += 1
            elif state == UNICODE:
                unicode_buffer += char
                i += 1
                if len(unicode_buffer) == 4:
                    try:
                        code_point = int(unicode_buffer, 16)
                    except ValueError:
                        raise ValueError(f"Invalid unicode literal: \\u{unicode_buffer}")
                    decoded = chr(code_point)
                    if unicodedata.category(decoded) == SURROGATE:
                        # retain the first half's hex digits while awaiting
                        # the matching low surrogate
                        state = UNICODE_SURROGATE_START
                    else:
                        out.append(decoded)
                        unicode_buffer = ''
                        state = CHAR
                        text_start = i
            elif state == UNICODE_SURROGATE_START:
                if char == '\\':
                    state = UNICODE_SURROGATE_STRING_ESCAPE
                else:
                    raise ValueError("Unpaired UTF-16 surrogate")
                i += 1
            elif state == UNICODE_SURROGATE_STRING_ESCAPE:
                if char == 'u':
                    state = UNICODE_SURROGATE
                else:
                    raise ValueError("Unpaired UTF-16 surrogate")
                i += 1
            elif state == UNICODE_SURROGATE:
                unicode_buffer += char
                i += 1
                if len(unicode_buffer) == 8:
                    try:
                        code_point_1 = int(unicode_buffer[:4], 16)
                        code_point_2 = int(unicode_buffer[4:], 16)
                    except ValueError:
                        raise ValueError(f"Invalid unicode literal: \\u{unicode_buffer[4:]}")
                    if unicodedata.category(chr(code_point_2)) != SURROGATE:
                        raise ValueError("Second half of UTF-16 surrogate pair is not a surrogate!")
                    try:
                        pair = (
                            int.to_bytes(code_point_1, 2, 'little')
                            + int.to_bytes(code_point_2, 2, 'little')
                        )
                        out.append(pair.decode('utf-16-le'))
                    except ValueError:
                        raise ValueError(
                            "Error decoding UTF-16 surrogate pair "
                            f"\\u{unicode_buffer[:4]}\\u{unicode_buffer[4:]}"
                        )
                    unicode_buffer = ''
                    state = CHAR
                    text_start = i

        if not closed:
            if state == CHAR:
                # a trailing run of plain text: emit it directly, nothing to park
                if text_start is not None and text_start < n:
                    out.append(chunk[text_start:])
                self.buffer = ''
            else:
                # mid-escape at the chunk boundary: park only the raw chars
                # not yet consumed; the consumed syntax is held in state
                self.buffer = chunk[i:]

        self.state = state
        self.unicode_buffer = unicode_buffer
        text = ''.join(out)
        if budget is not None and len(text) > budget:
            self._pending = text[budget:] + self._pending
            text = text[:budget]
        return text

    # --------------------------------------------------------------- readline
    def readline(self, size: Optional[int] = -1) -> str:
        if self.complete:
            return ''
        head = self._take_pending()
        newline = head.find('\n')
        if newline < 0:
            chunks = [head] if head else []
            while not self.end_of_string:
                chunk = self._pull()
                if not chunk:
                    raise ValueError("Unterminated string at end of file")
                piece = self._scan(chunk, None)
                if not piece:
                    continue  # the whole chunk fed a partial escape sequence
                newline = piece.find('\n')
                if newline >= 0:
                    chunks.append(piece[:newline + 1])
                    tail = piece[newline + 1:]
                    if tail:
                        self._pending = tail + self._pending
                    break
                chunks.append(piece)
            head = ''.join(chunks)
        else:
            tail = head[newline + 1:]
            head = head[:newline + 1]
            if tail:
                self._pending = tail + self._pending
        return self._clip(head, size)

    def _clip(self, line: str, size: Optional[int]) -> str:
        if size is not None and 0 <= size < len(line):
            self._pending = line[size:] + self._pending
            return line[:size]
        return line
