"""day0_formats: the support tables parse from this checkout's sources, and tensor names map to their roles."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day0_formats as d  # noqa: E402


class Day0Formats(unittest.TestCase):
    def test_tables_parse(self):
        tb = d.tables()
        self.assertIn(14, tb["gu"])            # Q6_K gate/up (UD-Q6_K_XL experts)
        self.assertIn(8, tb["down"])           # Q8_0 down
        self.assertIn((14, 14), tb["pairs"])   # Q6_K / Q6_K
        self.assertIn(8, tb["dense"])
        self.assertTrue(tb["glue_n_ff"])

    def test_roles(self):
        self.assertEqual(d.role("blk.3.ffn_gate_exps.weight"), "experts.gate")
        self.assertEqual(d.role("blk.3.ffn_down_shexp.weight"), "shared_expert")
        self.assertEqual(d.role("blk.3.attn_gate.weight"), "dense")
        self.assertEqual(d.role("blk.3.hc_attn_down_inject.weight"), "hc.down")
        self.assertEqual(d.role("blk.3.hc_ffn_up.weight"), "hc.up")
        self.assertIsNone(d.role("blk.3.ssm_conv1d.weight"))
        self.assertIsNone(d.role("blk.3.attn_norm.weight"))
        self.assertEqual(d.role("blk.40.ffn_gate_exps.weight", mtp_from=40), "mtp")
        self.assertEqual(d.role("output.weight"), "head")


if __name__ == "__main__":
    unittest.main()
