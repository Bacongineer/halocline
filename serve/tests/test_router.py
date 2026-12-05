"""One model per server process: the request turns, and a config that names several models refused at start."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineDied
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.router import Router
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class OneModel(unittest.TestCase):
    def service(self):
        tok = ByteTokenizer()
        return Service(MockEngine(tok, "Hello."), tok, ChatTemplate.from_file(TEMPLATE), model_name="M")

    def test_a_turn_is_granted_at_once_and_counted_until_it_leaves(self):
        svc = self.service()
        router = Router([svc])
        turn = router.join(svc)
        self.assertTrue(router.wait(turn, 0))
        self.assertEqual(router.running, 1)
        router.leave(turn)
        self.assertEqual(router.running, 0)

    def test_names_pick_the_served_model_and_nothing_else(self):
        svc = self.service()
        router = Router([svc])
        self.assertIs(router.service_for("M"), svc)
        self.assertIsNone(router.service_for("Other"))
        self.assertEqual([m["id"] for m in router.models()], [svc.model_entry()["id"]])
        self.assertIsNone(router.swap_status())

    def test_stopping_fails_new_turns(self):
        svc = self.service()
        router = Router([svc])
        router.stop()
        turn = router.join(svc)
        with self.assertRaises(EngineDied):
            router.wait(turn, 0)

    def test_two_services_are_refused(self):
        with self.assertRaises(ValueError):
            Router([self.service(), self.service()])


class Startup(unittest.TestCase):
    """main() over a config file: the entry's checks, with no engine and no weights."""

    def run_main(self, cfg, plan=None, refused=None, argv=()):
        import io
        import sys
        import tempfile
        from serve import server
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d) / "eng"
            eng.write_bytes(b"\0--kv\0--max-context\0--spec\0--pool-workers\0")
            conf = Path(d) / "c.json"
            conf.write_text(json.dumps(cfg))
            for entry in cfg.get("models", []):                  # the launch check wants every model file to exist
                (Path(d) / entry["model"]).write_bytes(b"")
            args = ["server", "--config", str(conf), "--engine-bin", str(eng), *argv]
            with mock.patch.object(sys, "argv", args), mock.patch.object(sys, "stderr", err), mock.patch.object(sys, "stdout", sys.stdout), \
                    mock.patch("serve.engine.modelfile.model_config", return_value={"args": [], "engine_bin": str(eng), "log": None, "tokenizer": "/x", "model_name": "m"}), \
                    mock.patch.object(server, "model_plan", side_effect=plan or (lambda *a: {"devices": "0", "cards": [{"smi": 0}]})) as p, \
                    mock.patch.object(server, "flag_refused", side_effect=refused or (lambda *a: False)), \
                    mock.patch.object(server, "Server", side_effect=RuntimeError("past the checks")):
                try:
                    server.main()
                    code = None
                except SystemExit as e:
                    code = e.code
                except RuntimeError as e:
                    code = str(e)
        return code, err.getvalue(), p.call_args_list

    def test_a_config_of_two_models_is_refused(self):
        code, err, calls = self.run_main({"models": [{"model": "a.halo"}, {"model": "b.halo"}]})
        self.assertEqual(code, 2)
        self.assertIn("serves one model", err)
        self.assertIn("one process per model", err)
        self.assertEqual(calls, [])

    def test_the_entry_is_checked_with_its_own_words(self):
        code, _, calls = self.run_main({"engine": {"pool-workers": 8},
                                        "models": [{"model": "a.halo", "gpu": "auto", "kv": "int8", "max-context": 262144}]})
        self.assertEqual(code, "past the checks")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[2], "auto")
        self.assertEqual(calls[0].args[3], ["--pool-workers", "8", "--kv", "int8", "--max-context", "262144"])

    def test_a_flag_the_model_refuses_stops_the_start(self):
        def plan(engine_bin, path, gpu, words):
            raise ValueError("unknown argument: --spec")
        code, err, _ = self.run_main({"models": [{"model": "a.halo", "spec": 7}]}, plan)
        self.assertEqual(code, 2)
        self.assertIn("a.halo: unknown argument: --spec", err)

    def test_a_top_level_flag_the_model_refuses_is_left_out(self):
        code, _, calls = self.run_main({"engine": {"spec": 7}, "models": [{"model": "a.halo"}]},
                                       refused=lambda bin_, path, group: group[0] == "--spec")
        self.assertEqual(code, "past the checks")
        self.assertEqual(calls[0].args[3], [])

    def test_a_context_past_the_maximum_stops_the_start(self):
        def plan(engine_bin, path, gpu, words):
            raise ValueError("--max-context 2097152 is past the model's maximum context of 1048576 tokens")
        code, err, _ = self.run_main({"models": [{"model": "b.halo", "max-context": 2097152}]}, plan)
        self.assertEqual(code, 2)
        self.assertIn("past the model's maximum", err)

    def test_a_flag_no_model_has_stops_the_start(self):
        code, err, _ = self.run_main({"engine": {"spc": 7}, "models": [{"model": "a.halo"}]})
        self.assertEqual(code, 2)
        self.assertIn("--spc is not an engine flag", err)


if __name__ == "__main__":
    unittest.main()
