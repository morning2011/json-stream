import io
import math
import tracemalloc
from unittest import TestCase

import json_stream
from json_stream import to_standard_types
from json_stream.records import normalize_separator
from json_stream.tokenizer import tokenize

try:
    import json_stream_rs_tokenizer
    HAS_RS_TOKENIZER = hasattr(json_stream_rs_tokenizer, 'RustTokenizer')
except ImportError:  # pragma: no cover
    HAS_RS_TOKENIZER = False


RS = "\x1e"
TOKENIZERS = [("python", tokenize)]
if HAS_RS_TOKENIZER:  # pragma: no cover - rust build only
    TOKENIZERS.append(("rust", json_stream_rs_tokenizer.RustTokenizer))


def seq(*records):
    """Build an RFC 7464 sequence from the given record texts."""
    return "".join(RS + r + "\n" for r in records)


def route_factories(data):
    """Factories producing every input style, so each tokenizer gets a fresh
    source (streams cannot be re-read)."""
    text = data.decode() if isinstance(data, bytes) else data
    raw = text.encode()
    return [
        ("bytes", lambda: io.BytesIO(raw)),
        ("text", lambda: io.StringIO(text)),
        ("bytes-chunks", lambda: [raw[i:i + 3] for i in range(0, len(raw), 3)]),
        ("text-chunks", lambda: [text[i:i + 3] for i in range(0, len(text), 3)]),
        ("one-chunk", lambda: [raw]),
    ]


def load_both(data):
    """Parse with every tokenizer and input style; return the shared result."""
    results = {}
    for name, make in route_factories(data):
        for tok_name, tok in TOKENIZERS:
            got = [to_standard_types(v) for v in json_stream.load_many(
                make(), tokenizer=tok, record_separator=True)]
            key = f"{name}/{tok_name}"
            results[key] = got
    first = next(iter(results.values()))
    for key, got in results.items():
        if got != first:
            raise AssertionError(f"{key} disagreed: {got!r} != {first!r}")
    return first


class TestRecordSequence(TestCase):
    def test_basic_sequence(self):
        data = seq('{"id": 1, "ok": true}', '{"id": 2}', '[1, 2, 3]', '42', '"text"',
                   'true', 'null', '{}', '[]')
        self.assertListEqual(
            load_both(data),
            [{"id": 1, "ok": True}, {"id": 2}, [1, 2, 3], 42, "text", True, None, {}, []],
        )

    def test_rfc7464_without_trailing_newlines(self):
        data = RS + '{"a": 1}' + RS + '{"b": 2}'
        self.assertListEqual(load_both(data), [{"a": 1}, {"b": 2}])

    def test_arbitrary_chunk_boundaries(self):
        data = seq('{"name": "汉字😀\\u00e9"}', '[1, {"n": NaN}]', '"a\\tb"', '1.5e3')
        raw = data.encode()

        def check(got):
            self.assertEqual(got[0], {"name": "汉字😀é"})
            self.assertEqual(got[1][0], 1)
            self.assertTrue(math.isnan(got[1][1]["n"]))
            self.assertEqual(got[2], "a\tb")
            self.assertEqual(got[3], 1500.0)

        for tok_name, tok in TOKENIZERS:
            for width in range(1, 12):
                chunks = [raw[i:i + width] for i in range(0, len(raw), width)]
                got = [to_standard_types(v) for v in json_stream.load_many(
                    chunks, tokenizer=tok, record_separator=True)]
                with self.subTest(tokenizer=tok_name, width=width):
                    check(got)

    def test_empty_chunks_are_skipped(self):
        data = seq('{"a": 1}', '{"b": 2}')
        raw = data.encode()
        pieces = []
        for i in range(0, len(raw), 5):
            pieces.extend([b"", raw[i:i + 5], b""])
        self.assertListEqual(
            load_both(b"".join(pieces)),
            [{"a": 1}, {"b": 2}],
        )
        got = [to_standard_types(v) for v in json_stream.load_many(pieces, record_separator=True)]
        self.assertListEqual(got, [{"a": 1}, {"b": 2}])

    def test_no_sequence_content(self):
        for data in ("", RS, RS * 5, " \t\r\n", RS + "  \n" + RS):
            self.assertListEqual(load_both(data), [])

    def test_preamble_is_ignored(self):
        # RFC 7464 allows unrelated data before the first separator.
        self.assertListEqual(
            load_both("this is not json" + seq('{"a": 1}', '{"b": 2}')),
            [{"a": 1}, {"b": 2}],
        )

    def test_separatorless_input_yields_nothing(self):
        # Without a leading record separator this is not a record sequence.
        self.assertListEqual(load_both('{"a": 1}\n{"b": 2}\n'), [])


class TestBrokenRecords(TestCase):
    def test_truncated_middle_record_is_skipped(self):
        self.assertListEqual(
            load_both(seq('{"good": 1}', '{"bad": ', '{"good": 2}')),
            [{"good": 1}, {"good": 2}],
        )

    def test_truncated_container_middle_record_is_skipped(self):
        self.assertListEqual(
            load_both(seq('{"a": 1}', '[1, 2', '{"c": 3}')),
            [{"a": 1}, {"c": 3}],
        )

    def test_garbage_record_is_skipped(self):
        self.assertListEqual(
            load_both(seq('{"a": 1}', "not json at all", '{"c": 3}')),
            [{"a": 1}, {"c": 3}],
        )

    def test_unterminated_string_record_is_skipped(self):
        self.assertListEqual(
            load_both(seq('{"a": 1}', '"unterminated', '{"c": 3}')),
            [{"a": 1}, {"c": 3}],
        )

    def test_truncated_last_record_is_skipped(self):
        self.assertListEqual(
            load_both(RS + '{"a": 1}' + RS + '{"b": 2'),
            [{"a": 1}],
        )

    def test_records_after_many_broken_records_survive(self):
        records = ['{"i": 0}']
        for i in range(1, 20):
            records.append('{"i": %d,' % i)  # truncated object
            records.append('{"i": %d} garbage' % i)  # trailing data
            records.append('{"i": -%d} not closed' % i)
            records.append('{"i": %d}' % i)  # good
        expected = [{"i": 0}] + [{"i": i} for i in range(1, 20)]
        self.assertListEqual(load_both(seq(*records)), expected)

    def test_a_record_must_hold_exactly_one_value(self):
        self.assertListEqual(
            load_both(seq('{"a": 1}', '{"b": 2}{"c": 3}', '{"d": 4}')),
            [{"a": 1}, {"d": 4}],
        )

    def test_whitespace_around_records(self):
        data = RS + '  {"a": 1}  \n' + RS + '\n\n  4  \n' + RS + ' \n'
        self.assertListEqual(load_both(data), [{"a": 1}, 4])


class TestVisitorAndLoad(TestCase):
    def test_load_returns_first_valid_record(self):
        data = seq('{"bad": ', '{"good": 1}', '{"later": 2}')
        self.assertEqual(
            to_standard_types(json_stream.load(io.StringIO(data), record_separator=True)),
            {"good": 1},
        )

    def test_load_null_record(self):
        self.assertIsNone(json_stream.load(io.StringIO(RS + "null"), record_separator=True))

    def test_load_raises_without_valid_record(self):
        for data in ("", RS, seq("{")):
            with self.assertRaisesRegex(ValueError, "No JSON value found"):
                json_stream.load(io.StringIO(data), record_separator=True)

    def test_visit_many(self):
        data = seq('{"a": 1}', '{"b": ', '{"c": 3}', '"x"')
        for tok_name, tok in TOKENIZERS:
            batches = []
            current = []
            for _ in json_stream.visit_many(
                    io.StringIO(data), lambda item, path: current.append((item, path)),
                    tokenizer=tok, record_separator=True):
                batches.append(current)
                current = []
            if tok_name == "python":
                self.assertEqual(batches[0], [(1, ("a",))])
                self.assertEqual(batches[1], [(3, ("c",))])
                self.assertEqual(batches[2], [("x", ())])
            self.assertEqual(len(batches), 3)

    def test_visit_first_valid(self):
        visited = []
        json_stream.visit(
            io.StringIO(seq('{"bad": ', '{"a": 1}')),
            lambda item, path: visited.append((item, path)),
            record_separator=True,
        )
        self.assertEqual(visited, [(1, ("a",))])


class TestSeparatorOption(TestCase):
    def test_custom_separator_character(self):
        data = "|{\"a\": 1}\n|{\"b\": 2}\n"
        got = [to_standard_types(v) for v in json_stream.load_many(
            data, record_separator="|")]
        self.assertListEqual(got, [{"a": 1}, {"b": 2}])

    def test_custom_separator_bytes_and_int(self):
        for sep in (b"|", ord("|"), 0x7C):
            self.assertEqual(normalize_separator(sep), b"|")

    def test_separator_normalization(self):
        self.assertEqual(normalize_separator(True), b"\x1e")
        self.assertEqual(normalize_separator("\x1e"), b"\x1e")
        self.assertEqual(normalize_separator(0x1E), b"\x1e")

    def test_invalid_separators(self):
        for bad in ("", "||", "é", b"\xff"):
            with self.assertRaises(ValueError):
                normalize_separator(bad)
        with self.assertRaises(TypeError):
            normalize_separator(1.5)

    def test_json_structural_separator_rejected(self):
        for bad in (",", ":", "{", "}", "[", "]", '"', "0"):
            with self.assertRaises(ValueError):
                normalize_separator(bad)


class TestMemoryBounded(TestCase):
    def _run(self, record_bytes, count):
        tracemalloc.start()
        blob = b"x" * record_bytes
        # Write the sequence to an in-memory file to avoid holding our own copy
        # of the data in a Python object while measuring.
        buf = io.BytesIO()
        for i in range(count):
            buf.write(b'\x1e{"payload": "' + blob + b'", "n": ' + str(i).encode() + b'}\n')
        buf.write(b'\x1e{"tail": true}')
        buf.seek(0)
        gc_before = tracemalloc.get_traced_memory()[0]
        peak = 0
        records = 0
        for _ in json_stream.load_many(buf, record_separator=True):
            records += 1
            peak = max(peak, tracemalloc.get_traced_memory()[0] - gc_before)
        tracemalloc.stop()
        return records, peak

    def test_memory_does_not_grow_with_sequence_length(self):
        # Each record is much larger than the reader's read window.
        size, count = 64 * 1024, 3
        records, one = self._run(size, 1)
        self.assertEqual(records, 2)
        many_records, many = self._run(size, count)
        self.assertEqual(many_records, count + 1)
        # Peak memory tracks one record, not the whole sequence.
        self.assertLess(one, size * 2)
        self.assertLess(many, one + size * 0.5)
