
import json
import os
import secrets
import subprocess
import tempfile
import unittest

BIN = os.environ.get("NF_BIN") or "neuralforge"


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.env = {k:v for k,v in os.environ.items() if not k.startswith("NEURALFORGE_")}
        self.env["NEURALFORGE_HOME"]=self._tmp.name

    def run_cli(self, *args, check=True):
        proc = subprocess.run(
            [BIN, *args], env=self.env, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=15,
        )
        if check:
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        return proc

    def test_config_and_mode_persist(self):
        cfg = json.loads(self.run_cli("--json", "config").stdout)
        self.assertEqual(cfg.get("version"), 1)
        self.run_cli("mode", "gui")
        updated = json.loads(self.run_cli("--json", "config").stdout)
        self.assertEqual(updated.get("mode"), "gui")

    def test_gateway_models_local_and_disable(self):
        models = json.loads(self.run_cli("--json", "gateway", "models").stdout)
        self.assertIsInstance(models.get("data"), list)
        self.assertIn("mock", [m.get("id") for m in models["data"]])
        self.run_cli("gateway", "local", "local-test", "--port", "11434")
        after = json.loads(self.run_cli("--json", "gateway", "models").stdout)
        ids = [m.get("id", "") for m in after.get("data", [])]
        self.assertIn("local", ids)
        self.run_cli("gateway", "disable")
        self.assertFalse(json.loads(self.run_cli("--json","config").stdout)["enabled"])

    def test_invalid_model_with_spaces_rejected(self):
        for args in (
            ("gateway", "local", "bad name", "--port", "11434"),
            ("gateway", "chat", "bad model", "hello"),
        ):
            self.assertNotEqual(self.run_cli(*args, check=False).returncode, 0, args)

    def test_gateway_chat_mock_and_usage_excludes_prompt(self):
        secret = secrets.token_hex(16)
        chat = json.loads(self.run_cli("--json", "gateway", "chat", "mock", secret).stdout)
        self.assertIsInstance(chat.get("choices"), list)
        self.assertTrue(chat["choices"])
        usage = self.run_cli("gateway", "usage").stdout
        self.assertEqual(len(json.loads(usage)), 1)
        self.assertNotIn(secret, usage)


if __name__ == "__main__":
    unittest.main()
