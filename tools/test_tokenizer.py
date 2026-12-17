"""The tokenizer's piece memo changes speed, never ids; the files it extracts are the same bytes on every OS.

    python3 -m unittest tools.test_tokenizer
    HALO_TOKENIZER_DIR=<pack>/tokenizer python3 -m unittest tools.test_tokenizer   # also the real GPT-2 vocabulary
    HALO_TEKKEN_JSON=<checkpoint>/tekken.json python3 -m unittest tools.test_tokenizer  # real Tekken and mistral-common
"""
import base64
import json
import os
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tokenizer as T  # noqa: E402

CORPUS = [
    "", "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "def f(x):\n\treturn x  # comment\n",
    "你好，世界", "مرحبا", "\U0001f600\U0001f680\U0001f1fa\U0001f1f8",
    "é́ combining", "\x00\x01\x7f control", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n",
    "it's we're I'll they'd", "x" * 500,
    "<|im_start|>system\nYou are an agent.<|im_end|>\n<|im_start|>user\nread a.py<|im_end|>\n",
    "<|im_start|>assistant\n<think>\nI should read the file.\n</think>\n<tool_call>\n<function=read>\n"
    "<parameter=path>a.py</parameter>\n</function>\n</tool_call><|im_end|>\n",
    "<tool_response>\n{\"ok\": true, \"lines\": [1, 2, 3]}\n</tool_response>",
    "int main(int argc, char** argv) {\n    for (int i = 0; i < argc; ++i) printf(\"%s\\n\", argv[i]);\n}\n",
]


def synthetic(texts, n_merges=300, extra=("<think>", "</think>", "<tool_call>", "</tool_call>")):
    """A small byte-level BPE trained on `texts`, with CONTROL and USER_DEFINED literals."""
    import regex
    pre = regex.compile(T.QWEN35_PATTERN)
    words = Counter()
    for t in texts:
        for p in pre.findall(t):
            words[tuple("".join(T.BYTE_TO_UNICODE[b] for b in p.encode()))] += 1
    tokens = [T.BYTE_TO_UNICODE[b] for b in range(256)]
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, c in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        (a, b), _c = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        merges.append("%s %s" % (a, b))
        tokens.append(a + b)
        new = {}
        for w, c in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + c
        words = new
    types = [1] * len(tokens)
    for lit, ty in (("<|im_start|>", 3), ("<|im_end|>", 3)) + tuple((e, 4) for e in extra):
        tokens.append(lit)
        types.append(ty)
    return tokens, merges, types


def make(tokens, merges, types, cap=None):
    tk = T.Tokenizer(tokens, merges, types)
    if cap is not None:
        tk.PIECE_CACHE_MAX = cap
    return tk


class PieceMemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic(CORPUS * 2)
        real = os.environ.get("HALO_TOKENIZER_DIR")
        cls.real = None
        if real:
            d = Path(real)
            vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
            toks = [None] * len(vocab)
            for t, i in vocab.items():
                toks[i] = t
            cls.real = (toks, (d / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((d / "token_type.json").read_text(encoding="utf-8")))

    def check_identical(self, data):
        plain = make(*data, cap=0)          # a full memo: nothing is remembered
        memo = make(*data)
        for rounds in range(2):             # cold, then warm
            for s in CORPUS + ["".join(CORPUS)]:
                for special in (False, True):
                    self.assertEqual(memo.encode(s, parse_special=special), plain.encode(s, parse_special=special), s[:40])
        self.assertEqual(plain._piece_ids, {})
        self.assertGreater(len(memo._piece_ids), 0)
        for s in CORPUS:
            self.assertEqual(memo.decode(memo.encode(s)), s)

    def test_identical_synthetic(self):
        self.check_identical(self.data)

    def test_identical_real_vocabulary(self):
        if self.real is None:
            self.skipTest("set HALO_TOKENIZER_DIR to also check the real vocabulary")
        self.check_identical(self.real)

    def test_plain_span_and_resend(self):
        memo, plain = make(*self.data), make(*self.data, cap=0)
        s = "<think>x</think> <tool_call>"
        span = [(0, 7)]
        self.assertEqual(memo.encode(s, plain=span), plain.encode(s, plain=span))
        conv = "".join(CORPUS)
        first = memo.encode(conv, parse_special=True)
        self.assertEqual(memo.encode(conv + "more", parse_special=True)[:len(first) - 1], first[:-1])

    def test_bounded(self):
        memo = make(*self.data, cap=5)
        plain = make(*self.data, cap=0)
        for s in CORPUS:
            self.assertEqual(memo.encode(s), plain.encode(s))
        self.assertLessEqual(len(memo._piece_ids), 5)

    def test_cached_lists_not_aliased(self):
        memo = make(*self.data)
        a = memo.encode("hello world")
        a.append(-1)
        self.assertEqual(memo.encode("hello world")[-1] == -1, False)


# ------------------------------------------------------------------ Tekken v15 (Mistral)
TEKKEN_SPECIALS = ["<unk>", "<s>", "</s>", "[INST]"]
TEKKEN_EXTRA = ["ab", "bc", "abc", "he", "ll", "hello", "aa"]


def synthetic_tekken(extras=TEKKEN_EXTRA, specials=TEKKEN_SPECIALS) -> str:
    vocab = [{"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode("ascii"),
              "token_str": chr(b) if 32 <= b < 127 else None} for b in range(256)]
    for i, tok in enumerate(extras):
        r = 256 + i
        vocab.append({"rank": r, "token_bytes": base64.b64encode(tok.encode("utf-8")).decode("ascii"),
                      "token_str": tok})
    data = {
        "config": {"pattern": T.MISTRAL_PATTERN, "num_vocab_tokens": len(vocab),
                   "default_vocab_size": len(vocab) + len(specials),
                   "default_num_special_tokens": len(specials), "version": "v15"},
        "vocab": vocab,
        "special_tokens": [{"rank": i, "token_str": s, "is_control": True} for i, s in enumerate(specials)],
    }
    return json.dumps(data)


class TekkenSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.json = synthetic_tekken()
        cls.tok = T.TekkenTokenizer.from_json(cls.json)

    def test_load_and_ids(self):
        tk = self.tok
        self.assertEqual((tk.vocab_size, tk.n_special, tk.bos_id, tk.eos_id), (267, 4, 1, 2))
        self.assertEqual(tk.token_bytes(0), b"<unk>")
        self.assertEqual(tk.token_bytes(4 + ord("a")), b"a")
        self.assertEqual(tk.token_bytes(4 + 262), b"aa")
        self.assertEqual(tk.encode("ab"), [4 + 256])
        self.assertEqual(tk.encode("abc"), [4 + 258])
        self.assertEqual(tk.encode("bc"), [4 + 257])
        self.assertEqual(tk.encode("hello"), [4 + 261])
        self.assertEqual(tk.encode("aa"), [4 + 262])
        # lowest rank pair first: ab (256) beats aa (262)
        self.assertEqual(tk.encode("aab"), [4 + ord("a"), 4 + 256])

    def test_special_parsing(self):
        tk = self.tok
        self.assertNotIn(1, tk.encode("x<s>y", parse_special=False))
        self.assertEqual(tk.encode("x<s>y", parse_special=True), [4 + ord("x"), 1, 4 + ord("y")])
        self.assertEqual(tk.encode("x[INST]y", parse_special=True), [4 + ord("x"), 3, 4 + ord("y")])
        self.assertEqual(tk.encode("<s>[INST]</s>", parse_special=True), [1, 3, 2])
        self.assertNotIn(3, tk.encode("x[INST]y", parse_special=True, plain=[(1, 7)]))
        self.assertEqual(tk.control_tokens, TEKKEN_SPECIALS)
        self.assertEqual(tk.get_special_token("[INST]"), 3)
        self.assertTrue(tk.is_special(1) and tk.is_special("<s>") and not tk.is_special(4))
        self.assertEqual(tk.decode([1, 4 + ord("a"), 2]), "a")
        self.assertEqual(tk.decode([1, 4 + ord("a"), 2], "keep"), "<s>a</s>")
        self.assertEqual(tk.id_to_piece(1), "<s>")
        self.assertEqual(tk.id_to_byte_piece(1, "keep"), b"<s>")
        self.assertEqual(tk.id_to_byte_piece(1), b"")

    def test_roundtrip(self):
        tk = self.tok
        for s in CORPUS + [
            "a\u0301b", "\u0301\u0301 x", "\U0001f600", "\u4f60\u597d\uff0c\u4e16\u754c",
            " \n/\n?x", "\n \n x", "x" * 5000, "ab" * 100, "it's we're I'll",
        ]:
            ids = tk.encode(s)
            self.assertEqual(tk.decode(ids), s, repr(s[:40]))
            ids_sp = tk.encode(s, parse_special=True)
            self.assertEqual(tk.decode(ids_sp, special_token_policy="keep"), s, repr(s[:40]))
            back = b"".join(tk.token_bytes(i) for i in ids_sp)
            self.assertEqual(back.decode("utf-8"), s)
        with self.assertRaises(ValueError):
            tk.decode([1], special_token_policy="raise")
        self.assertEqual(tk.decode([1, 4 + ord("a")], special_token_policy="keep"), "<s>a")

    def test_piece_memo_is_transparent(self):
        tk = T.TekkenTokenizer.from_json(self.json)
        plain = T.TekkenTokenizer.from_json(self.json)
        plain.PIECE_CACHE_MAX = 0
        for s in CORPUS + ["a\u0301b", "hello world", "[INST]x[/INST]"]:
            for sp in (False, True):
                self.assertEqual(tk.encode(s, parse_special=sp), plain.encode(s, parse_special=sp))
        self.assertGreater(len(tk._piece_ids), 0)
        self.assertEqual(plain._piece_ids, {})

    def test_from_pack_and_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tekken.json"
            p.write_text(self.json, encoding="utf-8")
            self.assertEqual(T.TekkenTokenizer.from_file(p).encode("abc"), [4 + 258])
            self.assertEqual(T.TekkenTokenizer.from_file(Path(d)).encode("abc"), [4 + 258])
            from_pack = T.TekkenTokenizer.from_pack({"tekken.json": self.json.encode("utf-8")})
            self.assertEqual(from_pack.encode("abc"), [4 + 258])
            nested = T.TekkenTokenizer.from_pack({"tokenizer/tekken.json": self.json})
            self.assertEqual(nested.encode("abc"), [4 + 258])
        with self.assertRaises(ValueError):
            T.TekkenTokenizer.from_pack({"vocab.json": b"{}"})

    def test_pretokenizer_edge_cases(self):
        cases = [
            ("", []), ("Hello, world!", ["Hello", ",", " world", "!"]), ("hello world", ["hello", " world"]),
            ("  leading", [" ", " leading"]), ("a  b", ["a", " ", " b"]), ("it's", ["it", "'s"]),
            ("1234567", ["1", "234", "567"]), ("1234", ["1", "234"]), ("123", ["123"]),
            ("\u1d43A", ["\u1d43", "A"]), ("A\u0301B", ["A\u0301", "B"]),
            ("a\u01c5", ["a", "\u01c5"]), ("\u01c5a", ["\u01c5a"]),
            (" \n/\n?x", [" \n", "/\n", "?x"]), ("\n \n x", ["\n \n", " x"]),
            ("\U0001f600\U0001f600", ["\U0001f600\U0001f600"]),
            ("\u4f60\u597d\uff0c\u4e16\u754c", ["\u4f60\u597d", "\uff0c\u4e16\u754c"]),
        ]
        for text, want in cases:
            self.assertEqual(T.mistral_split(text), want, repr(text))


def _tekken_oracle_parse(mc_tk, text: str, plain=(), pat=None) -> list[int]:
    """Expected ids for parse_special=True, built from mistral-common's ordinary encode and special ids."""
    import regex
    if pat is None:
        specs = sorted(mc_tk._special_tokens_reverse_vocab, key=len, reverse=True)
        pat = regex.compile("|".join(regex.escape(s) for s in specs)) if specs else None
    out: list[int] = []
    pos = 0
    if pat is not None:
        for m in pat.finditer(text):
            if plain and any(a <= m.start() < b for a, b in plain):
                continue
            if m.start() > pos:
                out.extend(mc_tk.encode(text[pos:m.start()], bos=False, eos=False))
            out.append(mc_tk.get_special_token(m.group(0)))
            pos = m.end()
    if pos < len(text):
        out.extend(mc_tk.encode(text[pos:], bos=False, eos=False))
    return out


TEKKEN_FIXED = [
    "", " ", "  ", "\t", "\n", "\r", "\r\n", "\r\n\r\n", "leading ", " trailing", "a  b", " \n \n  x",
    "Hello, world!", "it's we're I'll they'd 'S 'x", "def f(x):\n\treturn x  # comment\n",
    "a\u0301\u0301 combining", "A\u0301B", "! \u0301?", "\u1d43A", "a\u01c5", "\u01c5a",
    "\u00a0non-breaking\u00a0space", "\u2000\u2001\u2028\u2029\u202f\u205f\u3000", "\x00\x01\x7f control",
    "\u001c\u001d\u001e\u001f x", "\u200b\u200c\u200d\ufeff zero width", "bom \ufeff",
    "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627", "\u0e01\u0e34\u0e19\u0e02\u0e49\u0e32\u0e27",
    "\u0939\u093f\u0928\u094d\u0926\u0940", "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "\u2764\ufe0f\u2705",
    "1234567890", "1234", "12345", "1\u00b2\u2160\u0663 numbers", "x" * 5000, "ab" * 100, "word" * 1500,
    "\u4f60" * 400, "The quick brown fox " * 200,
    "x<s>y", "<s>[INST]</s>", "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST]b",
    "x[INST]y plain", "<s><SPECIAL_20>[TOOL_CALLS]foo[ARGS]{}[/THINK]",
]


class TekkenReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("HALO_TEKKEN_JSON")
        if not path:
            raise unittest.SkipTest("set HALO_TEKKEN_JSON to a tekken.json to check the real Tekken vocabulary")
        cls.path = path
        cls.tk = T.TekkenTokenizer.from_file(path)
        cls.mc = None
        try:
            from mistral_common.tokens.tokenizers.tekken import Tekkenizer
            import regex
            cls.mc = Tekkenizer.from_file(path)
            specs = sorted(cls.mc._special_tokens_reverse_vocab, key=len, reverse=True)
            cls.oracle_pat = regex.compile("|".join(regex.escape(x) for x in specs))
        except Exception:
            cls.mc = None
            cls.oracle_pat = None
        cls.n_random = int(os.environ.get("HALO_TEKKEN_RANDOM", "35000"))

    def test_real_special_ids_and_template(self):
        tk = self.tk
        self.assertEqual(tk.vocab_size, 262144)
        self.assertEqual(tk.bos_id, 1)
        self.assertEqual(tk.eos_id, 2)
        for lit, i in [("<s>", 1), ("</s>", 2), ("[INST]", 3), ("[/INST]", 4), ("[AVAILABLE_TOOLS]", 5),
                       ("[TOOL_RESULTS]", 7), ("[TOOL_CALLS]", 9), ("[IMG]", 10), ("[IMG_BREAK]", 12),
                       ("[IMG_END]", 13), ("[SYSTEM_PROMPT]", 17), ("[TOOL_CONTENT]", 19), ("[ARGS]", 32),
                       ("[CALL_ID]", 33), ("[THINK]", 34), ("[/THINK]", 35), ("[MODEL_SETTINGS]", 36),
                       ("[/MODEL_SETTINGS]", 37)]:
            self.assertEqual(tk.get_special_token(lit), i)
        prompt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST]b"
        self.assertEqual(tk.encode(prompt, parse_special=True),
                         [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 1097, 4, 1098])

    def test_real_pretokenizer_and_roundtrip(self):
        tk = self.tk
        import regex
        rx = regex.compile(T.MISTRAL_PATTERN)
        for s in TEKKEN_FIXED:
            self.assertEqual(tk.decode(tk.encode(s)), s, repr(s[:40]))
            ids = tk.encode(s, parse_special=True)
            self.assertEqual(tk.decode(ids, special_token_policy="keep"), s, repr(s[:40]))
            self.assertEqual(tk.decode(tk.encode(s, parse_special=True, plain=[(0, len(s))])), s)
            # regex package's Unicode 18 tables differ only on post-16 assigned code points, absent here
            self.assertEqual(T.mistral_split(s), rx.findall(s), repr(s[:40]))
        self.assertEqual(tk.encode("<s>[INST]", parse_special=False) != [1, 3], True)

    def test_real_mistral_common_oracle(self):
        if self.mc is None:
            self.skipTest("mistral_common is not importable in this Python")
        tk, mc = self.tk, self.mc
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        def check_one(s):
            mine = tk.encode(s)
            theirs = mc.encode(s, bos=False, eos=False)
            self.assertEqual(mine, theirs, "encode %r" % (s[:80],))
            self.assertEqual(tk.decode(mine), mc.decode(theirs), "decode %r" % (s[:80],))
            self.assertEqual(tk.decode(mine, "keep"), mc.decode(theirs, SpecialTokenPolicy.KEEP))
            sp = tk.encode(s, parse_special=True)
            self.assertEqual(sp, _tekken_oracle_parse(mc, s, pat=self.oracle_pat), "parse_special %r" % (s[:80],))
            self.assertEqual(tk.decode(sp, "keep"), mc.decode(sp, SpecialTokenPolicy.KEEP))

        for s in TEKKEN_FIXED:
            check_one(s)
        for lit in ["<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[THINK]", "[/THINK]",
                    "<SPECIAL_20>", "<SPECIAL_999>"]:
            check_one("x" + lit + "y")
            self.assertEqual(tk.encode("x" + lit + "y", parse_special=True, plain=[(1, 1 + len(lit))]),
                             _tekken_oracle_parse(mc, "x" + lit + "y", plain=[(1, 1 + len(lit))], pat=self.oracle_pat))

        rng = random.Random(20261217)
        pools = [
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
            "0123456789\u0663\u00b2\u2160",
            " \t\n\r\u00a0\u2003\u3000\u0085\u001c",
            "'.,;:!?-_/\\()[]{}<>|@#$%^&*+=~`\"",
            "\u00e9\u00f1\u00fc\u00df\u0151\u03b1\u03b2\u0434\u0436\u05d0\u0627\u0645",
            "\u0300\u0301\u0302\u0903\u093f\u0e31\u0e34\u200d\u200c",
            "\u4f60\u597d\u4e16\u754c\u3042\u30a2\uac00",
            "\U0001f600\U0001f680\u2764\ufe0f\u2705",
            "\u2028\u2029\u200b\ufeff\u00ad",
            "\ud7a3\ue000\uf8ff\U000e0001\U0001d7ce",
            "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "<SPECIAL_20>", "'s", "'re",
        ]
        atoms = ["<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[THINK]", "[/THINK]",
                 "<SPECIAL_20>", "<SPECIAL_999>", "[ARGS]", "'s", "'re", " " * 7, "x" * 80]
        for n in range(self.n_random):
            k = rng.choice([0, 1, 3, 8, 20, 60, 200])
            parts = []
            for _ in range(k):
                if rng.random() < 0.06:
                    parts.append(rng.choice(atoms))
                else:
                    parts.append(rng.choice(rng.choice(pools)))
            s = "".join(parts)
            check_one(s)
        # long pieces take the heap path in the reference and tiktoken's large merge path
        for s in ["x" * 5000, "ab" * 100, "abc " * 300, "word" * 1500, "\u4f60" * 400, "1234567" * 300]:
            self.assertEqual(tk.encode(s), mc.encode(s, bos=False, eos=False))


class Extract(unittest.TestCase):
    def test_line_endings(self):
        # the engine splits merges.txt on LF: a CR left at a line's end would name a token outside the vocabulary
        tokens, merges, types = synthetic(CORPUS)
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": merges,
              "tokenizer.ggml.token_type": types, "tokenizer.chat_template": "{{ a }}\n{{ b }}\n"}
        with tempfile.TemporaryDirectory() as d:
            T.extract_metadata(md, d)
            for name in ("merges.txt", "tokenizer.json", "chat_template.jinja"):
                data = (Path(d) / "tokenizer" / name).read_bytes()
                self.assertTrue(b"\n" in data and b"\r" not in data, "%s: lines do not end in LF alone" % name)


if __name__ == "__main__":
    unittest.main()
