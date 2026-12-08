import io
import json
import resource
import time
from unittest import TestCase

import json_stream
from json_stream.strings import JsonStringReader
from json_stream.tokenizer import tokenize_streaming_strings, BufferedTokenizer


class TestStringsAsFiles(TestCase):
    JSON = '{"id": 1, "blob": "stream me", "arr": ["a", "bb"], "nested": {"s": "x"}, "tail": true}'

    def _load(self, source, **kwargs):
        return json_stream.load(source, strings_as_files=True, **kwargs)

    def test_values_are_streams_keys_are_strings(self):
        data = self._load(io.StringIO(self.JSON))
        keys, types = [], []
        for k, v in data.items():
            keys.append(k)
            types.append(type(v))
        self.assertEqual(["id", "blob", "arr", "nested", "tail"], keys)
        self.assertIs(types[0], int)
        self.assertIs(types[1], JsonStringReader)
        self.assertTrue(types[2].__name__.endswith("StreamingJSONList"))
        self.assertTrue(types[3].__name__.endswith("StreamingJSONObject"))
        self.assertIs(types[4], bool)

    def test_streamed_value_matches_json(self):
        expected = json.loads(self.JSON)
        data = self._load(io.StringIO(self.JSON))
        self.assertEqual(expected["blob"], data["blob"].read())

    def test_chunked_reads_match_json(self):
        for size in (1, 2, 7, 64, 4096):
            data = self._load(io.StringIO(self.JSON))
            reader = data["blob"]
            pieces = []
            while True:
                piece = reader.read(size)
                if not piece:
                    break
                pieces.append(piece)
            self.assertEqual("stream me", ''.join(pieces))

    def test_nested_string_values_are_streams(self):
        data = self._load(io.StringIO(self.JSON))
        # skip id and blob (blob is drained when the next field is read)
        data["blob"].read()
        arr_items = [r.read() for r in data["arr"]]
        self.assertEqual(["a", "bb"], arr_items)
        self.assertEqual("x", data["nested"]["s"].read())

    def test_partial_read_then_next_field_is_accessible(self):
        # the core requirement: an unfinished string must not block later fields
        data = self._load(io.StringIO(self.JSON))
        reader = data["blob"]
        self.assertEqual("str", reader.read(3))
        # move on without finishing the blob; it must be drained transparently
        self.assertTrue(data["tail"] is True)

    def test_partial_read_then_sibling_list(self):
        data = self._load(io.StringIO(self.JSON))
        self.assertEqual("str", data["blob"].read(3))
        self.assertEqual(["a", "bb"], [r.read() for r in data["arr"]])

    def test_escapes_and_unicode(self):
        obj = {"text": "tab\there\nnew\x00quote\"slash\\uni é 𝄞 end"}
        encoded = json.dumps(obj)
        data = self._load(io.StringIO(encoded))
        self.assertEqual(obj["text"], data["text"].read())

    def test_binary_source(self):
        data = self._load(io.BytesIO(self.JSON.encode()))
        self.assertEqual("stream me", data["blob"].read())

    def test_iterable_source_split_everywhere(self):
        encoded = self.JSON
        expected = json.loads(encoded)["blob"]
        for cut in range(1, len(encoded)):
            def chunks():
                for i in range(0, len(encoded), cut):
                    yield encoded[i:i + cut]
            data = self._load(chunks())
            self.assertEqual(expected, data["blob"].read(), msg=f"cut={cut}")

    def test_binary_iterable_source_split_everywhere(self):
        encoded = self.JSON.encode()
        expected = json.loads(self.JSON)["blob"]
        for cut in range(1, len(encoded)):
            def chunks():
                for i in range(0, len(encoded), cut):
                    yield encoded[i:i + cut]
            data = self._load(chunks())
            self.assertEqual(expected, data["blob"].read(), msg=f"cut={cut}")

    def test_persistent_mode(self):
        data = self._load(io.StringIO(self.JSON), persistent=True)
        self.assertEqual(1, data["id"])
        reader = data["blob"]
        self.assertIsInstance(reader, JsonStringReader)
        self.assertEqual("stream me", reader.read())
        # earlier scalar still reachable from the persistent cache
        self.assertEqual(1, data["id"])

    def test_top_level_string(self):
        data = self._load(io.StringIO('"just a string"'))
        self.assertIsInstance(data, JsonStringReader)
        self.assertEqual("just a string", data.read())

    def test_load_many(self):
        results = []
        for doc in json_stream.load_many(
            io.StringIO('{"a":"x"}{"b":"y"}'), strings_as_files=True
        ):
            for k, v in doc.items():
                results.append((k, v.read()))
        self.assertEqual([("a", "x"), ("b", "y")], results)

    def test_visit_consumes_strings(self):
        seen = []
        json_stream.visit(
            io.StringIO(self.JSON),
            lambda item, path: seen.append((path, item)),
            strings_as_files=True,
        )
        flat = {tuple(p): v for p, v in seen}
        self.assertEqual("stream me", flat[("blob",)])
        self.assertEqual("x", flat[("nested", "s")])
        self.assertEqual("a", flat[("arr", 0)])

    def test_to_standard_types(self):
        data = self._load(io.StringIO(self.JSON))
        self.assertEqual(json.loads(self.JSON), json_stream.to_standard_types(data))

    def test_json_dump_encoding(self):
        import json as _json
        from json_stream.dump import JSONStreamEncoder
        data = self._load(io.StringIO(self.JSON))
        self.assertEqual(json.loads(self.JSON),
                         _json.loads(_json.dumps(data, cls=JSONStreamEncoder)))

    def test_default_mode_semantics_unchanged(self):
        # without strings_as_files, string values remain ordinary strings
        simple = '{"blob": "stream me", "n": 1}'
        data = json_stream.load(io.StringIO(simple))
        blob = data["blob"]
        self.assertIsInstance(blob, str)
        self.assertEqual("stream me", blob)

    def test_uses_python_tokenizer_by_default(self):
        # the Rust default cannot stream strings; routing must pick the Python one
        chosen = json_stream.load(io.StringIO(self.JSON), strings_as_files=True)
        self.assertIsInstance(chosen.tokenizer, BufferedTokenizer)

    def test_explicit_python_tokenizer(self):
        data = json_stream.load(
            io.StringIO(self.JSON),
            tokenizer=tokenize_streaming_strings,
            strings_as_files=True,
        )
        self.assertEqual("stream me", data["blob"].read())

    def test_readline_on_value(self):
        obj = {"doc": "line one\nline two\nline three"}
        data = self._load(io.StringIO(json.dumps(obj)))
        reader = data["doc"]
        self.assertEqual("line one\n", reader.readline())
        self.assertEqual("line two\n", reader.readline())
        self.assertEqual("line three", reader.readline())
        self.assertEqual("", reader.readline())


class TestStreamingMemoryAndTime(TestCase):
    """End-to-end resource requirements for very long string values."""

    def _write_file(self, handle, target_bytes):
        payload = "abcdefghijklmnopqrstuvwxyz0123456789-" * 4096
        handle.write('{"id": 12345, "blob": "')
        written = 0
        while written < target_bytes - 256:
            part = payload[:min(len(payload), target_bytes - 256 - written)]
            handle.write(part)
            written += len(part)
        handle.write('", "tail": {"x": true, "y": [1, 2, 3], "z": null}}')

    def _measure(self, path):
        start = time.perf_counter()
        total = 0
        tail_ok = False
        with open(path, "rb") as f:
            data = json_stream.load(f, strings_as_files=True)
            for k, v in data.items():
                if isinstance(v, JsonStringReader):
                    while True:
                        piece = v.read(1 << 16)
                        if not piece:
                            break
                        total += len(piece)
                elif k == "tail":
                    # later field still reachable after the long string
                    tail_ok = v["x"] is True
        elapsed = time.perf_counter() - start
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        return total, elapsed, peak_mb, tail_ok

    def _run(self, target_mb, check_time):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            path = handle.name
            self._write_file(handle, int(target_mb * 1024 * 1024))
        try:
            total, elapsed, peak_mb, tail_ok = self._measure(path)
        finally:
            import os
            os.unlink(path)
        self.assertTrue(tail_ok)
        self.assertGreater(total, (target_mb - 0.5) * 1024 * 1024)
        self.assertLess(peak_mb, 40, f"peak {peak_mb:.1f}MB exceeds 40MB")
        if check_time:
            self.assertLess(elapsed, 40, f"took {elapsed:.1f}s, exceeds 40s")

    def test_small_file(self):
        self._run(16.8, check_time=False)

    def test_large_file(self):
        self._run(67.1, check_time=True)
