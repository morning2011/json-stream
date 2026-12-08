import io
import json
import random
from unittest import TestCase

from json_stream.strings import JsonStringReader


def _reader(encoded, cut=None):
    """Build a reader for an encoded JSON string (including the quotes).

    The opening quote is treated as already consumed by the tokenizer; the
    closing quote stays in the stream so the reader can find the end.
    """
    body = encoded[1:]
    if cut is None:
        return JsonStringReader(io.StringIO(body))
    return JsonStringReader(io.StringIO(body[cut:]), body[:cut])


class TestJsonStringReader(TestCase):
    def test_plain(self):
        for text in ("", "word", "hello world", "a" * 10000):
            encoded = json.dumps(text)
            self.assertEqual(text, _reader(encoded).read())

    def test_simple_escapes(self):
        cases = {
            r'"with\tescape"': "with\tescape",
            r'"line\nbreak"': "line\nbreak",
            r'"back\\slash"': "back\\slash",
            r'"quote\"here"': 'quote"here',
            r'"\/path"': "/path",
            r'"using a \bbackspace"': "using a \bbackspace",
            r'"form\ffeed"': "form\ffeed",
            r'"carriage\rreturn"': "carriage\rreturn",
        }
        for encoded, expected in cases.items():
            self.assertEqual(expected, _reader(encoded).read())

    def test_unicode_escapes(self):
        for text in ("Ä", "꽸", "訋", "돧", "ዯ", "this char at end: Ȃ"):
            self.assertEqual(text, _reader(json.dumps(text, ensure_ascii=True)).read())

    def test_surrogate_pairs(self):
        for text in ("𝄞", "a𝄞b", "𝄞" * 50):
            encoded = json.dumps(text, ensure_ascii=True)
            self.assertEqual(text, _reader(encoded).read())

    # ------------------------------------------------- every possible split
    def test_every_split_point_full_read(self):
        cases = [
            r'"word"', r'""', r'"with\tescape"', r'"line\nbreak"',
            r'"quote\"here"', r'"back\\slash"', r'"\/path"',
            r'"unicode Ä end"', r'"𝄞"', r'"a𝄞b"',
            r'"mix Ä and \n plain Ä"',
        ]
        for encoded in cases:
            expected = json.loads(encoded)
            body = encoded[1:]  # keep closing quote for the reader
            for cut in range(0, len(body) + 1):
                reader = JsonStringReader(io.StringIO(body[cut:]), body[:cut])
                self.assertEqual(expected, reader.read(), msg=f"{encoded} cut={cut}")

    def test_every_split_point_chunked_reads(self):
        encoded = r'"a\\b\"c\ndÄe𝄞f"'
        expected = json.loads(encoded)
        body = encoded[1:]  # keep closing quote for the reader
        for cut in range(0, len(body) + 1):
            for size in (1, 2, 3, 5, 17, 64, 4096):
                reader = JsonStringReader(io.StringIO(body[cut:]), body[:cut])
                pieces = []
                while True:
                    piece = reader.read(size)
                    if not piece:
                        break
                    pieces.append(piece)
                self.assertEqual(expected, ''.join(pieces),
                                 msg=f"cut={cut} size={size}")

    def test_fuzz_matches_json(self):
        rnd = random.Random(1234)
        alphabet = 'abc\n\t\\\"\'é中\U0001d11eAB\u0000\r\b\f/'
        for _ in range(500):
            text = ''.join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 250)))
            encoded = json.dumps(text, ensure_ascii=rnd.choice((True, False)))
            body = encoded[1:]  # keep closing quote for the reader
            cut = rnd.randint(0, len(body))
            size = rnd.choice((1, 2, 4, 9, 33, 256))
            reader = JsonStringReader(io.StringIO(body[cut:]), body[:cut])
            pieces = []
            while True:
                piece = reader.read(size)
                if not piece:
                    break
                pieces.append(piece)
            self.assertEqual(text, ''.join(pieces))

    def test_fuzz_surrogate_pairs_split(self):
        rnd = random.Random(99)
        for _ in range(300):
            text = ''.join(chr(0x10000 + rnd.randint(0, 0xFFFFF))
                           for _ in range(rnd.randint(0, 12)))
            encoded = json.dumps(text, ensure_ascii=True)
            body = encoded[1:]  # keep closing quote for the reader
            cut = rnd.randint(0, len(body))
            reader = JsonStringReader(io.StringIO(body[cut:]), body[:cut])
            self.assertEqual(text, reader.read())

    # ----------------------------------------------------------------- errors
    def test_invalid_escape(self):
        for bad in (r'"\h"', r'"\2"', r'"\!"'):
            with self.assertRaisesRegex(ValueError, "Invalid string escape"):
                _reader(bad).read()

    def test_bad_unicode_hex(self):
        with self.assertRaisesRegex(ValueError, r"Invalid unicode literal: \\u00x4"):
            _reader(r'"\u00x4"').read()

    def test_unpaired_surrogate(self):
        with self.assertRaisesRegex(ValueError, "Unpaired UTF-16 surrogate"):
            _reader(r'"\ud834"').read()

    def test_bad_second_surrogate(self):
        # a complete pair escape whose second half is not a surrogate
        with self.assertRaisesRegex(ValueError, "not a surrogate"):
            _reader(r'"\ud834\u00c4"').read()

    def test_unterminated(self):
        for bad in ('"unterminated', r'"\ud834', r'"Ä', r'"abc\\'):
            with self.assertRaisesRegex(ValueError, "Unterminated string at end of file"):
                _reader(bad).read()

    # ------------------------------------------------------------- read/line
    def test_read_zero(self):
        reader = _reader(r'"abc"')
        self.assertEqual('', reader.read(0))
        self.assertEqual('abc', reader.read())

    def test_readline(self):
        text = "some\nlines\nof\ntext"
        reader = _reader(json.dumps(text))
        self.assertEqual("some\n", reader.readline())
        self.assertEqual("lines\n", reader.readline())
        self.assertEqual("of\n", reader.readline())
        self.assertEqual("text", reader.readline())
        self.assertEqual("", reader.readline())

    def test_readlines(self):
        text = "one\ntwo\nthree"
        reader = _reader(json.dumps(text))
        self.assertEqual(["one\n", "two\n", "three"], reader.readlines())

    def test_readline_with_size(self):
        reader = _reader(json.dumps("abcdef\ngh"))
        self.assertEqual("abc", reader.readline(3))
        self.assertEqual("def\n", reader.readline())
        self.assertEqual("gh", reader.readline())

    def test_mixed_read_and_readline(self):
        text = "hello\nworld\n\nlast"
        encoded = json.dumps(text)
        body = encoded[1:]  # keep closing quote for the reader
        for cut in range(0, len(body) + 1):
            reader = JsonStringReader(io.StringIO(body[cut:]), body[:cut])
            self.assertEqual(text, reader.read(3) + reader.readline() + reader.read())

    def test_file_like(self):
        reader = _reader(r'"x"')
        self.assertIsInstance(reader, io.TextIOBase)
        self.assertTrue(reader.readable())
        self.assertFalse(reader.closed)

    def test_remainder_after_string(self):
        # data following the closing quote must be preserved for the tokenizer
        stream = io.StringIO('after the string",next')
        reader = JsonStringReader(stream, 'before ')
        self.assertEqual("before after the string", reader.read())
        self.assertEqual(",next", reader.buffer)

    def test_completed_reader_reads_empty(self):
        reader = _reader(r'"done"')
        self.assertEqual("done", reader.read())
        self.assertEqual("", reader.read())
        self.assertEqual("", reader.read(10))
        self.assertTrue(reader.complete)
