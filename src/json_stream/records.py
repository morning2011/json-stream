"""
Reading record-delimited JSON sequences (RFC 7464, ``application/json-seq``).

In this format every top-level JSON text ("record") is preceded by an ASCII
record separator character (``0x1E``)::

    <RS>{"id": 1}<LF><RS>{"id": 2}<LF><RS>...

A record may be corrupt or truncated.  Because the delimiter tells us where the
record ends, a bad record can be discarded without losing the records that
follow it.

The splitting is done here, *above* the tokenizer.  The tokenizers themselves
never see a record separator: the rust tokenizer rejects it as an invalid
character, while the pure python tokenizer treats it as whitespace (``0x1E``
is a Unicode space character), which is why the two paths used to disagree.
Working above the tokenizer also means both tokenizers see exactly one,
self-contained JSON text per record, so they produce identical results.

Only the record currently being parsed is ever held in memory (plus one read
chunk), so memory use is proportional to the largest single record rather than
to the length of the whole sequence.
"""

import io

from json_stream.base import StreamingJSONBase
from json_stream.tokenizer import TokenType

#: RFC 7464 record separator character.
DEFAULT_SEPARATOR = b"\x1e"

_READ_SIZE = 8192

# Sentinel meaning "this record is not a valid JSON value".
INVALID = object()


def normalize_separator(separator=True) -> bytes:
    """Turn the user supplied ``record_separator`` argument into one byte."""
    if separator is True or separator is None:
        return DEFAULT_SEPARATOR
    if isinstance(separator, int):
        separator = chr(separator)
    if isinstance(separator, str):
        separator = separator.encode("utf-8")
    if isinstance(separator, bytearray):
        separator = bytes(separator)
    if not isinstance(separator, bytes):
        raise TypeError(
            "record_separator must be True, an int, a str or bytes, got "
            f"{type(separator).__name__}"
        )
    if len(separator) != 1:
        raise ValueError("record_separator must be a single character")
    if separator[0] >= 0x80:
        # A non-ASCII byte may occur inside a multi-byte UTF-8 sequence, so
        # splitting on it at the byte level would not be safe.
        raise ValueError("record_separator must be an ASCII character")
    if separator in b'{}[]:",0123456789-+eE':
        raise ValueError(
            "record_separator %r is a JSON structural character"
            % separator.decode("ascii")
        )
    return separator


class _ChunkSource:
    """Pulls non-empty byte chunks from a file-like object or an iterable."""

    def __init__(self, fp_or_iterable):
        self._eof = False
        if hasattr(fp_or_iterable, "read"):
            self._read = fp_or_iterable.read
            self._iterator = None
        else:
            self._read = None
            self._iterator = iter(fp_or_iterable)

    @property
    def eof(self):
        return self._eof

    @staticmethod
    def _to_bytes(chunk):
        if isinstance(chunk, bytes):
            return chunk
        if isinstance(chunk, str):
            return chunk.encode("utf-8")
        return bytes(chunk)

    def next_chunk(self) -> bytes:
        """Return the next non-empty chunk, or ``b""`` at end of input.

        Empty chunks yielded by an iterable are skipped rather than treated as
        end of input.
        """
        if self._read is not None:
            if self._eof:
                return b""
            chunk = self._read(_READ_SIZE)
            if not chunk:
                self._eof = True
                return b""
            return self._to_bytes(chunk)
        while True:
            try:
                chunk = next(self._iterator)
            except StopIteration:
                self._eof = True
                return b""
            chunk = self._to_bytes(chunk)
            if chunk:
                return chunk


class RecordSeparatorReader(io.RawIOBase):
    """A readable, unseekable stream that yields one record at a time.

    The loader drives it with :meth:`next_record` / :meth:`finish_record`;
    between those calls the tokenizer sees a normal stream that ends
    (returns ``b""``) exactly at the end of the current record, so a record is
    parsed in complete isolation from its neighbours.
    """

    def __init__(self, fp_or_iterable, separator=DEFAULT_SEPARATOR):
        super().__init__()
        self._source = _ChunkSource(fp_or_iterable)
        self._sep = normalize_separator(separator)
        self._buf = bytearray()
        # Offset of the next unconsumed byte in ``_buf``.
        self._pos = 0
        # Index of the first separator in ``_buf``, or None if the searched
        # part contains none.  Caching this means each byte is scanned for a
        # separator once, not once per read.
        self._sep_pos = None
        # Bytes of ``_buf`` before this index have been searched for a
        # separator.
        self._scanned = 0
        self._eof = False
        self._at_end = False
        self._ended_by_sep = False
        self._pending_start = True
        self._seeking_start = True
        self._record_open = False

    # -- file-like interface used by the tokenizers -----------------------
    def readable(self):
        return True

    def seekable(self):
        return False

    def writable(self):
        return False

    def close(self):
        # One tokenizer (and possibly a TextIOWrapper) is created per record;
        # letting it go out of scope must not close the shared reader, nor the
        # stream owned by the caller.
        pass

    def _find_separator(self):
        """Scan the not-yet-searched part of the buffer for a separator."""
        index = self._buf.find(self._sep, self._scanned)
        if index >= 0:
            self._sep_pos = index
        self._scanned = len(self._buf)

    def _fill(self) -> bool:
        chunk = self._source.next_chunk()
        if not chunk:
            self._eof = True
            return False
        self._buf += chunk
        return True

    def _compact(self, force=False):
        """Drop consumed bytes so the buffer stays proportional to the read
        window rather than to the record or the whole sequence."""
        pos = self._pos
        if pos < 4096 or pos < len(self._buf) // 2:
            if not force or pos >= len(self._buf):
                return
        del self._buf[:pos]
        self._pos = 0
        self._scanned -= pos
        if self._sep_pos is not None:
            self._sep_pos -= pos

    def _advance_to_separator(self):
        """Skip to the end of the current record.

        Returns ``(available, ended)``: the number of bytes that may be handed
        out before the record ends, and whether the record has now ended.
        """
        if self._sep_pos is None:
            self._find_separator()
        if self._sep_pos is not None:
            available = self._sep_pos - self._pos
            if available:
                return available, False
            # The separator marks the end of this record: consume it so the
            # next record starts right after it.
            self._pos += 1
            self._sep_pos = None
            self._scanned = self._pos
            self._at_end = True
            self._ended_by_sep = True
            return 0, True
        if len(self._buf) == self._pos:
            if self._eof:
                self._at_end = True
                self._ended_by_sep = False
                return 0, True
            self._fill()
            return 0, False
        return len(self._buf) - self._pos, False

    def read(self, size=-1):
        if not self._record_open or self._at_end:
            return b""
        if size is not None and size == 0:
            return b""
        unlimited = size is None or size < 0
        remaining = 0 if unlimited else size
        pieces = []
        while True:
            self._compact()
            available, ended = self._advance_to_separator()
            if ended:
                break
            if not available:
                continue
            take = available if unlimited else min(available, remaining)
            start = self._pos
            pieces.append(bytes(self._buf[start:start + take]))
            self._pos += take
            if not unlimited:
                remaining -= take
                if not remaining:
                    break
        if len(pieces) == 1:
            return pieces[0]
        return b"".join(pieces)

    def read1(self, size=-1):
        return self.read(size)

    def readinto(self, buffer):
        view = memoryview(buffer)
        data = self.read(len(view))
        view[: len(data)] = data
        return len(data)

    # -- driver interface used by the loader ------------------------------
    def _seek_first_separator(self) -> bool:
        """Consume the preamble up to and including the first separator."""
        while True:
            if self._sep_pos is None:
                self._find_separator()
            if self._sep_pos is not None:
                break
            if self._eof:
                return False
            self._fill()
        self._pos = self._sep_pos + 1
        self._sep_pos = None
        self._scanned = self._pos
        return True

    def next_record(self) -> bool:
        """Position at the start of the next record; False when none remain."""
        if self._record_open:
            self.finish_record()
        self._at_end = False
        self._ended_by_sep = False
        if not self._pending_start:
            # The previous record ran out at end of input.
            return False
        if self._seeking_start:
            # RFC 7464 sequences start with a separator; consume the preamble
            # (which is normally empty) up to and including it.
            self._seeking_start = False
            self._compact(force=True)
            if not self._seek_first_separator():
                self._record_open = False
                return False
        # The previous record's separator has been consumed: the buffer now
        # begins the new record.
        self._pending_start = False
        self._record_open = True
        self._find_separator()
        return True

    def finish_record(self):
        """Discard whatever is left of the current record."""
        while self._record_open and not self._at_end:
            if not self.read(_READ_SIZE):
                break
        self._record_open = False
        self._pending_start = self._ended_by_sep


def iter_records(fp_or_iterable, tokenizer, separator=True, **tokenizer_kwargs):
    """Yield every valid record of a record-delimited JSON sequence.

    A record is valid when it contains exactly one complete JSON value (plus
    insignificant whitespace).  Invalid, corrupt or truncated records raise
    ``ValueError`` while parsing; they are skipped and never affect the
    records around them.  Each yielded record is a fully parsed, independent
    value: an array/object is returned as a persistent streaming object whose
    contents are fully readable (and re-readable), while primitives are
    returned as-is.
    """
    reader = RecordSeparatorReader(fp_or_iterable, separator)
    while reader.next_record():
        value = INVALID
        try:
            stream = tokenizer(reader, **tokenizer_kwargs)
            try:
                token_type, token = next(stream)
            except StopIteration:
                token = None  # Empty record: not a JSON value.
            else:
                if token_type == TokenType.OPERATOR:
                    data = StreamingJSONBase.factory(token, stream, True)
                    data.read_all()
                else:
                    data = token
                try:
                    # A record must contain exactly one JSON value; anything
                    # else after it (other than whitespace) makes it invalid.
                    next(stream)
                except StopIteration:
                    value = data
        except ValueError:
            pass
        reader.finish_record()
        if value is not INVALID:
            yield value


def load_json_seq(fp_or_iterable, tokenizer, separator=True, **tokenizer_kwargs):
    """Parse the first valid record of a sequence.

    Returns :data:`INVALID` when the sequence contains no valid record.
    """
    for value in iter_records(fp_or_iterable, tokenizer, separator, **tokenizer_kwargs):
        return value
    return INVALID


__all__ = [
    "DEFAULT_SEPARATOR",
    "RecordSeparatorReader",
    "iter_records",
    "load_json_seq",
    "normalize_separator",
]
