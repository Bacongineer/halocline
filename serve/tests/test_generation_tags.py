"""Hugging Face marks the assistant span of the Qwen4 template with `{% generation %}` and `{% endgeneration %}`.
The markers render nothing; Jinja rejects them as unknown tags, so the server drops them before parsing."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve.frontend import ChatTemplate  # noqa: E402

A3B_PACK = Path("/data/models/halostage/q4-a3b-real-nomtp.halo")
OPENS = ("{% generation %}", "{%- generation -%}", "{%- generation %}", "{% generation -%}")
CLOSES = ("{% endgeneration %}", "{%- endgeneration -%}", "{%- endgeneration %}", "{% endgeneration -%}")


class GenerationTags(unittest.TestCase):
    def test_every_spelling_renders_nothing(self):
        for open_tag in OPENS:
            for close_tag in CLOSES:
                with self.subTest(open=open_tag, close=close_tag):
                    source = "left|" + open_tag + "span" + close_tag + "|right"
                    self.assertEqual(ChatTemplate(source).render([]), "left|span|right")

    def test_a_marker_trims_the_whitespace_it_asks_for(self):
        self.assertEqual(ChatTemplate("A  {%- generation %}span{% endgeneration -%}  C").render([]), "AspanC")

    @unittest.skipUnless(A3B_PACK.is_file(), "the A3B pack is not on this machine")
    def test_the_release_template_renders_its_assistant_turn(self):
        from model_file import ModelFile

        source = ModelFile(str(A3B_PACK)).read("tokenizer/chat_template.jinja").decode("utf-8")
        self.assertIn("{%- generation -%}", source)
        self.assertIn("{%- endgeneration -%}", source)
        out = ChatTemplate(source).render(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
            add_generation_prompt=False)
        self.assertNotIn("generation", out)
        self.assertIn("<|im_start|>assistant\n", out)
        self.assertTrue(out.endswith("Hello<|im_end|>\n"))


if __name__ == "__main__":
    unittest.main()
