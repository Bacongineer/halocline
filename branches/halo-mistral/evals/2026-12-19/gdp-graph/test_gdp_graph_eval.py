"""Exercise the evaluation without starting an engine or querying a GPU."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_gdp_graph_eval as runner


class EvaluationTest(unittest.TestCase):
    @patch.object(runner, "Engine")
    @patch.object(runner, "gpu_idle_check")
    @patch.object(runner, "gpu_mem_used_mib", return_value=451)
    @patch.object(runner, "gpu_power_text")
    def test_limit_before_each_launch(self, power, memory, idle, engine):
        args = SimpleNamespace(engine="unused", model="unused", max_context=8192, kv="bf16", power_limit_w=450)
        power.return_value = "450.00 W, 27.05 W"
        with runner.engine_session("control", 0, "D", args, Path.cwd(), "sample", None) as (_, meta):
            self.assertEqual(meta["power_limit_w_live"], 450)
        engine.assert_called_once()
        engine.return_value.close.assert_called_once()

        power.return_value = "350.00 W, 27.05 W"
        with self.assertRaisesRegex(runner.SetupError, "does not match"):
            with runner.engine_session("changed", 0, "G", args, Path.cwd(), "sample", None):
                self.fail("changed power limit reached engine admission")
        engine.assert_called_once()

    def test_report_distinguishes_first_interval_from_capture_time(self):
        directory = Path(__file__).parent / "run"
        report = runner.render_results_md(json.loads((directory / "summary.json").read_text()))
        self.assertNotIn("capture cost", report.lower())
        self.assertIn("does not isolate capture time", report)
        self.assertEqual(report, (directory / "README.md").read_text())


if __name__ == "__main__":
    unittest.main()
