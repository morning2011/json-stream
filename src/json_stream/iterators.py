import io


class IterableStream(io.RawIOBase):
    """
    Adapts an iterable of ``bytes`` or ``str`` chunks to a binary file-like
    stream.

    ``str`` chunks are encoded as UTF-8 so that every consumer (the pure
    python tokenizer's incremental decoder and the Rust tokenizer alike) sees
    the same byte stream as a file opened in binary mode.

    Chunks are drained through an offset into the current chunk rather than by
    slicing off the consumed prefix on every read, so a very large chunk (e.g.
    a whole 32 MB document yielded as one item) is copied only into the
    caller's buffers and not repeatedly re-copied. Empty chunks are skipped
    instead of being reported as EOF.
    """

    def __init__(self, iterable):
        self.iterator = iter(iterable)
        self._chunk = b""
        self._offset = 0
        self._exhausted = False

    @staticmethod
    def _normalize_chunk(chunk):
        # Ensure chunk is bytes for writing into a binary buffer
        if isinstance(chunk, str):
            return chunk.encode("utf-8")
        return chunk

    @property
    def remainder(self):
        """Bytes of the current chunk that have not been handed out yet."""
        return self._chunk[self._offset:]

    def readinto(self, buffer):
        # Wrap `buffer: WriteableBuffer` in memoryview to ensure len() and slicing
        mv = memoryview(buffer)
        if len(mv) == 0:
            # A zero-length read (e.g. the tokenizer's binary/ text probe) must
            # not consume a chunk and must not be mistaken for EOF.
            return 0

        while self._offset >= len(self._chunk):
            if self._exhausted:
                return 0  # indicate EOF
            try:
                chunk = self._normalize_chunk(next(self.iterator))
            except StopIteration:
                self._exhausted = True
                self._chunk = b""
                self._offset = 0
                return 0  # indicate EOF
            self._chunk = chunk
            self._offset = 0
            if chunk:
                break
            # Empty chunks (b"" or "") carry no data; skip them and keep
            # pulling until a non-empty chunk or the iterator is exhausted.

        available = len(self._chunk) - self._offset
        length = min(len(mv), available)
        start = self._offset
        mv[:length] = self._chunk[start:start + length]
        self._offset += length
        return length

    def readable(self):
        return True


def ensure_file(fp_or_iterable):
    if hasattr(fp_or_iterable, 'read'):
        return fp_or_iterable
    return IterableStream(fp_or_iterable)  # will raise TypeError if not iterable
