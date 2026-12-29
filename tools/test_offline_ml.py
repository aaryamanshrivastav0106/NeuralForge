"""Unit tests for tools/offline_ml.py (stdlib unittest only)."""

from __future__ import annotations

import ast
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import offline_ml  # noqa: E402


def _make_jsonl(rows: list[dict], *, line_ending: str = "\n") -> bytes:
    return (line_ending.join(json.dumps(r) for r in rows) + line_ending).encode("utf-8")


class OfflineMLTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)

    def _write_input(self, content: bytes, name: str = "data.jsonl") -> Path:
        path = self.tmp_dir / name
        path.write_bytes(content)
        return path

    def test_no_subprocess_or_network_imports(self) -> None:
        source = Path(offline_ml.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden = {"subprocess", "socket", "urllib", "http", "requests", "ssl"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set())

    def test_exact_two_step_gradient_descent(self) -> None:
        raw = _make_jsonl(
            [
                {"x": [0], "y": 1},
                {"x": [1], "y": 3},
                {"x": [2], "y": 5},
                {"x": [3], "y": 7},
            ]
        )
        dataset = offline_ml.parse_jsonl_dataset(raw, target_field="y")
        config = offline_ml.TrainConfig(
            task="train", steps=2, lr=0.1, val_split=0.0, seed=42, log_every=1
        )
        result = offline_ml.train_linear(dataset, config)

        self.assertAlmostEqual(result.initial_loss, 21.0, places=12)
        self.assertEqual(result.train_rows, 4)
        self.assertEqual(result.val_rows, 0)
        self.assertEqual([m["step"] for m in result.metrics], [1, 2])
        self.assertAlmostEqual(result.metrics[0]["loss"], 0.535, places=12)
        self.assertIsNone(result.metrics[0]["val_loss"])
        self.assertAlmostEqual(result.metrics[1]["loss"], 0.01435, places=12)
        self.assertIsNone(result.metrics[1]["val_loss"])
        self.assertAlmostEqual(result.weights[0], 1.97, places=12)
        self.assertAlmostEqual(result.bias, 0.93, places=12)

    def test_multivariate_convergence_and_determinism(self) -> None:
        rows = []
        for i in range(-5, 6):
            x0 = float(i) * 0.4
            x1 = float((i * 3) % 7 - 3) * 0.5
            y = 2.0 * x0 - 3.0 * x1 + 0.5
            rows.append({"id": i, "x": [x0, x1], "y": y})
        raw = _make_jsonl(rows, line_ending="\r\n") + b"\r\n"

        random.seed(12345)
        state_before = random.getstate()
        dataset = offline_ml.parse_jsonl_dataset(raw, target_field="y")
        cfg = offline_ml.TrainConfig(
            task="train", steps=300, lr=0.1, val_split=0.2, seed=7, log_every=1
        )
        r1 = offline_ml.train_linear(dataset, cfg)
        r2 = offline_ml.train_linear(dataset, cfg)
        self.assertEqual(random.getstate(), state_before)

        self.assertEqual(r1.weights, r2.weights)
        self.assertEqual(r1.bias, r2.bias)
        self.assertEqual(r1.metrics, r2.metrics)
        self.assertLess(r1.final_loss, 1e-6)
        self.assertIsNotNone(r1.final_val_loss)
        self.assertLess(r1.final_val_loss, 1e-6)
        self.assertAlmostEqual(r1.weights[0], 2.0, places=2)
        self.assertAlmostEqual(r1.weights[1], -3.0, places=2)
        self.assertAlmostEqual(r1.bias, 0.5, places=2)
        self.assertAlmostEqual(
            offline_ml.predict_linear(r1.weights, r1.bias, [1.0, -2.0]), 8.5, places=2
        )

    def test_log_every_includes_final_step(self) -> None:
        raw = _make_jsonl(
            [{"x": [1], "y": 2}, {"x": [2], "y": 4}, {"x": [3], "y": 6}]
        )
        ds = offline_ml.parse_jsonl_dataset(raw, target_field="y")
        cfg = offline_ml.TrainConfig(steps=5, lr=0.05, val_split=0.0, log_every=2)
        res = offline_ml.train_linear(ds, cfg)
        self.assertEqual([m["step"] for m in res.metrics], [2, 4, 5])
        self.assertEqual(res.final_loss, res.metrics[-1]["loss"])

    def test_cli_train_metrics_stdout_and_weights_file(self) -> None:
        raw = _make_jsonl(
            [
                {"x": [0.0], "y": 1.0},
                {"x": [1.0], "y": 3.0},
                {"x": [2.0], "y": 5.0},
                {"x": [3.0], "y": 7.0},
            ]
        )
        input_path = self._write_input(raw)
        weights_path = self.tmp_dir / "weights.json"
        out = io.StringIO()
        err = io.StringIO()

        code = offline_ml.main(
            [
                "train",
                str(input_path),
                "--steps",
                "10",
                "--lr",
                "0.05",
                "--val-split",
                "0.25",
                "--seed",
                "99",
                "--weights-out",
                str(weights_path),
            ],
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(err.getvalue(), "")

        metrics_text = out.getvalue()
        self.assertLess(len(metrics_text.encode("utf-8")), 256 * 1024)
        lines = [line for line in metrics_text.splitlines() if line.strip()]
        self.assertEqual(len(lines), 10)
        expected_keys = {"step", "loss", "val_loss", "task"}
        for idx, line in enumerate(lines, start=1):
            row = json.loads(line)
            self.assertEqual(set(row.keys()), expected_keys)
            self.assertEqual(row["step"], idx)
            self.assertEqual(row["task"], "train")
            self.assertIsInstance(row["loss"], (int, float))
            self.assertIsInstance(row["val_loss"], (int, float))

        payload = json.loads(weights_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], 1)
        self.assertEqual(payload["format"], offline_ml.WEIGHTS_FORMAT)
        self.assertEqual(payload["task"], "train")
        self.assertEqual(payload["target_field"], "y")
        self.assertEqual(payload["input_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(payload["feature_count"], 1)
        self.assertEqual(payload["dataset"], {"total_rows": 4, "train_rows": 3, "val_rows": 1})
        self.assertEqual(payload["metrics"]["final_step"], 10)

    def test_cli_metrics_out_and_no_overwrite(self) -> None:
        input_path = self._write_input(
            _make_jsonl([{"x": [1], "y": 2}, {"x": [2], "y": 4}])
        )
        weights_path = self.tmp_dir / "w.json"
        metrics_path = self.tmp_dir / "m.jsonl"

        out = io.StringIO()
        err = io.StringIO()
        code = offline_ml.main(
            [
                "train",
                str(input_path),
                "--steps",
                "3",
                "--weights-out",
                str(weights_path),
                "--metrics-out",
                str(metrics_path),
            ],
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(out.getvalue(), "")
        original_weights = weights_path.read_bytes()
        original_metrics = metrics_path.read_bytes()

        # Refuse to overwrite weights
        err2 = io.StringIO()
        code2 = offline_ml.main(
            ["train", str(input_path), "--steps", "3", "--weights-out", str(weights_path)],
            stdout=io.StringIO(),
            stderr=err2,
        )
        self.assertEqual(code2, 1)
        self.assertIn("overwrite", err2.getvalue())
        self.assertEqual(weights_path.read_bytes(), original_weights)

        # Refuse to overwrite metrics
        err3 = io.StringIO()
        code3 = offline_ml.main(
            ["train", str(input_path), "--steps", "3", "--metrics-out", str(metrics_path)],
            stdout=io.StringIO(),
            stderr=err3,
        )
        self.assertEqual(code3, 1)
        self.assertIn("overwrite", err3.getvalue())
        self.assertEqual(metrics_path.read_bytes(), original_metrics)

        # Refuse identical weights-out and metrics-out
        same_path = self.tmp_dir / "same.out"
        err4 = io.StringIO()
        code4 = offline_ml.main(
            [
                "train",
                str(input_path),
                "--steps",
                "3",
                "--weights-out",
                str(same_path),
                "--metrics-out",
                str(same_path),
            ],
            stdout=io.StringIO(),
            stderr=err4,
        )
        self.assertEqual(code4, 1)
        self.assertFalse(same_path.exists())

    def test_distill_subcommand_and_schema_separation(self) -> None:
        distill_input = self._write_input(
            _make_jsonl(
                [
                    {"x": [0.0], "teacher": 2.0},
                    {"x": [1.0], "teacher": 5.0},
                    {"x": [2.0], "teacher": 8.0},
                    {"x": [3.0], "teacher": 11.0},
                ]
            ),
            name="distill.jsonl",
        )
        weights_path = self.tmp_dir / "student.json"
        out = io.StringIO()
        err = io.StringIO()
        code = offline_ml.main(
            [
                "distill",
                str(distill_input),
                "--steps",
                "120",
                "--lr",
                "0.1",
                "--val-split",
                "0.0",
                "--weights-out",
                str(weights_path),
            ],
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        rows = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        self.assertEqual(rows[-1]["task"], "distill")
        self.assertLess(rows[-1]["loss"], 1e-4)

        payload = json.loads(weights_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["task"], "distill")
        self.assertEqual(payload["target_field"], "teacher")
        self.assertAlmostEqual(payload["weights"][0], 3.0, places=2)
        self.assertAlmostEqual(payload["bias"], 2.0, places=2)

        # train rejects teacher-only rows
        err_train = io.StringIO()
        self.assertEqual(
            offline_ml.main(
                ["train", str(distill_input)], stdout=io.StringIO(), stderr=err_train
            ),
            1,
        )
        self.assertIn("'y'", err_train.getvalue())

        # distill rejects y-only rows
        train_input = self._write_input(
            _make_jsonl([{"x": [1.0], "y": 2.0}, {"x": [2.0], "y": 4.0}]),
            name="train.jsonl",
        )
        err_distill = io.StringIO()
        self.assertEqual(
            offline_ml.main(
                ["distill", str(train_input)], stdout=io.StringIO(), stderr=err_distill
            ),
            1,
        )
        self.assertIn("'teacher'", err_distill.getvalue())

    def test_train_linear_rejects_target_field_mismatch(self) -> None:
        ds = offline_ml.parse_jsonl_dataset(
            _make_jsonl([{"x": [1.0], "teacher": 2.0}]), target_field="teacher"
        )
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.train_linear(
                ds, offline_ml.TrainConfig(task="train", val_split=0.0)
            )

    def test_dataset_validation_boundaries(self) -> None:
        bad_cases = [
            b"",
            b"   \n\n  ",
            b"\xff\xfe",
            b'{"x":[1],"y":2,"secret":"do_not_echo_token"\n',
            b"[1, 2, 3]\n",
            b'{"x":[1],"y":1,"y":2}\n',
            b'{"x":[NaN],"y":1}\n',
            b'{"x":[1],"y":Infinity}\n',
            b'{"x":[1],"y":-Infinity}\n',
            b'{"x":[true],"y":1}\n',
            b'{"x":[1],"y":false}\n',
            b'{"x":["1"],"y":1}\n',
            b'{"x":[1],"y":null}\n',
            b'{"x":[],"y":1}\n',
            b'{"x":[1,2],"y":1}\n{"x":[1],"y":2}\n',
            b'{"x":[1],"y":' + (b"9" * 400) + b"}\n",
            b'{"x":[1e200],"y":1}\n',
            b'{"x":' + (b"[" * 1200) + (b"]" * 1200) + b',"y":1}\n',
        ]
        for raw in bad_cases:
            with self.subTest(raw=raw[:40]):
                with self.assertRaises(offline_ml.OfflineMLError) as ctx:
                    offline_ml.parse_jsonl_dataset(raw, target_field="y")
                self.assertNotIn("do_not_echo_token", str(ctx.exception))

        # max_rows and max_features bounds
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.parse_jsonl_dataset(
                _make_jsonl([{"x": [1], "y": 1}, {"x": [2], "y": 2}]),
                target_field="y",
                max_rows=1,
            )
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.parse_jsonl_dataset(
                _make_jsonl([{"x": [1, 2, 3], "y": 1}]),
                target_field="y",
                max_features=2,
            )

    def test_hyperparameter_and_stability_boundaries(self) -> None:
        single_ds = offline_ml.parse_jsonl_dataset(
            _make_jsonl([{"x": [1.0], "y": 2.0}]), target_field="y"
        )
        # Single row fails when val_split > 0, succeeds when val_split == 0
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.train_linear(
                single_ds, offline_ml.TrainConfig(steps=1, lr=0.01, val_split=0.2)
            )
        single_res = offline_ml.train_linear(
            single_ds, offline_ml.TrainConfig(steps=1, lr=0.01, val_split=0.0)
        )
        self.assertEqual(single_res.train_rows, 1)
        self.assertEqual(single_res.val_rows, 0)
        self.assertIsNone(single_res.final_val_loss)

        bad_configs = [
            offline_ml.TrainConfig(steps=0),
            offline_ml.TrainConfig(steps=offline_ml.MAX_STEPS + 1),
            offline_ml.TrainConfig(steps=True),  # type: ignore[arg-type]
            offline_ml.TrainConfig(lr=0.0),
            offline_ml.TrainConfig(lr=-0.1),
            offline_ml.TrainConfig(lr=offline_ml.MAX_LR + 1.0),
            offline_ml.TrainConfig(lr=float("nan")),
            offline_ml.TrainConfig(lr=float("inf")),
            offline_ml.TrainConfig(val_split=-0.1),
            offline_ml.TrainConfig(val_split=1.0),
            offline_ml.TrainConfig(log_every=0),
            offline_ml.TrainConfig(seed=False),  # type: ignore[arg-type]
        ]
        for cfg in bad_configs:
            with self.subTest(cfg=cfg):
                with self.assertRaises(offline_ml.OfflineMLError):
                    offline_ml.validate_train_config(cfg)

        # max_ops bound
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.train_linear(
                single_ds,
                offline_ml.TrainConfig(steps=5, lr=0.01, val_split=0.0, max_ops=4),
            )

        # Exploding learning rate cleanly fails instead of emitting NaN/Inf
        big_ds = offline_ml.parse_jsonl_dataset(
            _make_jsonl([{"x": [1e4], "y": 1.0}, {"x": [-1e4], "y": -1.0}]),
            target_field="y",
        )
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.train_linear(
                big_ds, offline_ml.TrainConfig(steps=100, lr=100.0, val_split=0.0)
            )

    def test_file_io_and_prediction_boundaries(self) -> None:
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.read_bounded_bytes(self.tmp_dir / "missing.jsonl")
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.read_bounded_bytes(self.tmp_dir)
        big_path = self._write_input(b"a" * 32, name="big.jsonl")
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.read_bounded_bytes(big_path, max_bytes=16)
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.write_text_no_overwrite("", "hi")
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.write_text_no_overwrite(self.tmp_dir / "no_such_dir" / "w.json", "hi")
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.predict_linear([1.0, 2.0], 0.0, [1.0])

    def test_cli_invalid_arguments_exit_2(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            offline_ml.main(["unknown-cmd"])
        self.assertEqual(ctx.exception.code, 2)

    def test_parse_proc_meminfo(self) -> None:
        sample = (
            "MemTotal:       16384000 kB\n"
            "MemFree:         2048000 kB\n"
            "MemAvailable:    8192000 kB\n"
            "BadLineWithoutColon\n"
            "MemTotal:       not-a-number kB\n"
        )
        total, avail = offline_ml._parse_proc_meminfo(sample)
        self.assertEqual(total, 16384000 * 1024)
        self.assertEqual(avail, 8192000 * 1024)

        self.assertEqual(offline_ml._parse_proc_meminfo(""), (None, None))
        self.assertEqual(
            offline_ml._parse_proc_meminfo("MemTotal: 4096 B\n"), (4096, None)
        )
        self.assertEqual(
            offline_ml._parse_proc_meminfo("MemTotal: -10 kB\n"), (None, None)
        )

    def test_diagnostics_privacy_and_module_probe(self) -> None:
        secret_path = "/home/private_user/bin/ollama"

        def fake_which(name: str) -> str | None:
            return secret_path if name == "ollama" else None

        def fake_find_spec(name: str) -> object | None:
            if name == "numpy":
                return object()
            if name == "torch":
                raise ValueError("broken spec")
            if name == "scipy":
                raise ImportError("missing parent")
            return None

        report = offline_ml.collect_diagnostics(
            which_fn=fake_which,
            find_spec_fn=fake_find_spec,
            memory_probe_fn=lambda: {
                "total_bytes": 8 * 1024**3,
                "available_bytes": 4 * 1024**3,
                "probe": "mock",
            },
        )
        serialized = json.dumps(report)
        self.assertNotIn("private_user", serialized)
        self.assertTrue(report["executables"]["ollama"])
        self.assertFalse(report["executables"]["vllm"])
        self.assertTrue(report["python_modules"]["numpy"])
        self.assertFalse(report["python_modules"]["torch"])
        self.assertFalse(report["python_modules"]["scipy"])
        self.assertFalse(report["capabilities"]["gpu_verified"])
        self.assertFalse(report["capabilities"]["subprocesses_used"])
        self.assertFalse(report["capabilities"]["network_used"])

        out = io.StringIO()
        err = io.StringIO()
        code = offline_ml.main(["diagnostics", "--pretty"], stdout=out, stderr=err)
        self.assertEqual(code, 0, err.getvalue())
        cli_report = json.loads(out.getvalue())
        self.assertEqual(cli_report["format"], offline_ml.DIAGNOSTICS_FORMAT)
        self.assertIsInstance(cli_report["executables"], dict)
        self.assertIsInstance(cli_report["python_modules"], dict)

    def test_logreg_stability_convergence_and_l2(self) -> None:
        self.assertEqual(offline_ml._sigmoid(1000.0), 1.0)
        self.assertEqual(offline_ml._sigmoid(-1000.0), 0.0)
        self.assertAlmostEqual(offline_ml._sigmoid(0.0), 0.5, places=12)
        self.assertAlmostEqual(offline_ml._bce_loss(1000.0, 1.0), 0.0, places=12)
        self.assertAlmostEqual(offline_ml._bce_loss(1000.0, 0.0), 1000.0, places=12)
        self.assertAlmostEqual(offline_ml._bce_loss(-1000.0, 0.0), 0.0, places=12)
        self.assertAlmostEqual(offline_ml._bce_loss(-1000.0, 1.0), 1000.0, places=12)

        rows = []
        for i in range(1, 11):
            rows.append({"x": [-float(i) * 0.4, -0.5], "y": 0})
            rows.append({"x": [float(i) * 0.4, 0.5], "y": 1})
        raw = _make_jsonl(rows)
        ds = offline_ml.parse_jsonl_dataset(raw, target_field="y", binary_only=True)

        random.seed(777)
        state_before = random.getstate()
        cfg = offline_ml.TrainConfig(
            task="logreg", steps=200, lr=0.5, l2=0.0, val_split=0.2, seed=11, log_every=50
        )
        r1 = offline_ml.train_logreg(ds, cfg)
        r2 = offline_ml.train_logreg(ds, cfg)
        self.assertEqual(random.getstate(), state_before)

        self.assertEqual(r1.weights, r2.weights)
        self.assertEqual(r1.bias, r2.bias)
        self.assertEqual(r1.metrics, r2.metrics)
        self.assertEqual([m["step"] for m in r1.metrics], [50, 100, 150, 200])
        self.assertAlmostEqual(r1.final_accuracy, 1.0, places=12)
        self.assertIsNotNone(r1.final_val_accuracy)
        self.assertAlmostEqual(r1.final_val_accuracy, 1.0, places=12)
        self.assertLess(r1.final_loss, 0.05)

        cfg_l2 = offline_ml.TrainConfig(
            task="logreg", steps=200, lr=0.5, l2=0.5, val_split=0.2, seed=11, log_every=200
        )
        r_l2 = offline_ml.train_logreg(ds, cfg_l2)
        norm_plain = sum(w * w for w in r1.weights)
        norm_l2 = sum(w * w for w in r_l2.weights)
        self.assertLess(norm_l2, norm_plain)

    def test_logreg_cli_schema_errors_and_no_overwrite(self) -> None:
        raw = _make_jsonl(
            [
                {"x": [-2.0], "y": 0},
                {"x": [-1.0], "y": 0},
                {"x": [1.0], "y": 1},
                {"x": [2.0], "y": 1},
            ]
        )
        input_path = self._write_input(raw, name="logreg.jsonl")
        weights_path = self.tmp_dir / "logreg_w.json"
        metrics_path = self.tmp_dir / "logreg_m.jsonl"

        out = io.StringIO()
        err = io.StringIO()
        code = offline_ml.main(
            [
                "logreg",
                str(input_path),
                "--steps",
                "20",
                "--lr",
                "0.5",
                "--l2",
                "0.01",
                "--val-split",
                "0.25",
                "--weights-out",
                str(weights_path),
            ],
            stdout=out,
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        expected_keys = {"step", "loss", "accuracy", "val_loss", "val_accuracy", "task"}
        metric_rows = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(metric_rows), 20)
        for row in metric_rows:
            self.assertEqual(set(row.keys()), expected_keys)
            self.assertEqual(row["task"], "logreg")

        payload = json.loads(weights_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["format"], offline_ml.LOGREG_WEIGHTS_FORMAT)
        self.assertEqual(payload["task"], "logreg")
        self.assertEqual(payload["hyperparameters"]["l2"], 0.01)
        self.assertEqual(payload["metrics"]["final_step"], 20)

        # val-split 0 emits null val metrics
        out0 = io.StringIO()
        self.assertEqual(
            offline_ml.main(
                ["logreg", str(input_path), "--steps", "5", "--val-split", "0", "--metrics-out", str(metrics_path)],
                stdout=out0,
                stderr=io.StringIO(),
            ),
            0,
        )
        m0 = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertIsNone(m0[-1]["val_loss"])
        self.assertIsNone(m0[-1]["val_accuracy"])

        # Refuse overwrite on weights and metrics
        err_w = io.StringIO()
        self.assertEqual(
            offline_ml.main(
                ["logreg", str(input_path), "--steps", "2", "--weights-out", str(weights_path)],
                stdout=io.StringIO(),
                stderr=err_w,
            ),
            1,
        )
        self.assertIn("overwrite", err_w.getvalue())

        err_m = io.StringIO()
        self.assertEqual(
            offline_ml.main(
                ["logreg", str(input_path), "--steps", "2", "--metrics-out", str(metrics_path)],
                stdout=io.StringIO(),
                stderr=err_m,
            ),
            1,
        )
        self.assertIn("overwrite", err_m.getvalue())

        # Reject non-binary labels, bools, NaN, ragged, duplicate keys
        bad_rows = [
            b'{"x":[1.0],"y":2}\n',
            b'{"x":[1.0],"y":-1}\n',
            b'{"x":[1.0],"y":0.5}\n',
            b'{"x":[1.0],"y":true}\n',
            b'{"x":[1.0],"y":false}\n',
            b'{"x":[1.0],"y":"1"}\n',
            b'{"x":[1.0],"y":0,"y":1}\n',
            b'{"x":[NaN],"y":0}\n',
            b'{"x":[1.0,2.0],"y":0}\n{"x":[1.0],"y":1}\n',
        ]
        for bad in bad_rows:
            with self.subTest(bad=bad):
                with self.assertRaises(offline_ml.OfflineMLError):
                    offline_ml.parse_jsonl_dataset(bad, target_field="y", binary_only=True)

        # Reject invalid l2 and exploding step
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.validate_train_config(offline_ml.TrainConfig(task="logreg", l2=-0.1))
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.validate_train_config(
                offline_ml.TrainConfig(task="logreg", l2=offline_ml.MAX_L2 + 1.0)
            )
        # Stable sigmoid saturates cleanly on large x without emitting NaN/Inf,
        # while extreme lr * l2 divergence cleanly raises OfflineMLError.
        big_ds = offline_ml.parse_jsonl_dataset(
            _make_jsonl([{"x": [1e60], "y": 0}, {"x": [-1e60], "y": 1}]),
            target_field="y",
            binary_only=True,
        )
        sat_res = offline_ml.train_logreg(
            big_ds, offline_ml.TrainConfig(task="logreg", steps=5, lr=100.0, val_split=0.0)
        )
        self.assertTrue(all(isinstance(m["loss"], float) for m in sat_res.metrics))
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.train_logreg(
                big_ds,
                offline_ml.TrainConfig(
                    task="logreg", steps=60, lr=100.0, l2=1000.0, val_split=0.0
                ),
            )
        # Direct call rejects non-binary target and mismatched task
        non_bin_ds = offline_ml.parse_jsonl_dataset(
            _make_jsonl([{"x": [1.0], "y": 2.0}, {"x": [2.0], "y": 0.0}]),
            target_field="y",
        )
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.train_logreg(
                non_bin_ds, offline_ml.TrainConfig(task="logreg", steps=1, val_split=0.0)
            )
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.train_logreg(
                big_ds, offline_ml.TrainConfig(task="train", steps=1, val_split=0.0)
            )

    def test_pca_accuracy_determinism_edge_cases_and_cli(self) -> None:
        # Perfectly correlated 2D line y = x
        rows = [{"x": [float(i), float(i)]} for i in range(-5, 6)]
        matrix = offline_ml.parse_jsonl_features(_make_jsonl(rows))

        random.seed(321)
        state_before = random.getstate()
        r1 = offline_ml.compute_pca(matrix, components=2, iters=100, seed=42)
        r2 = offline_ml.compute_pca(matrix, components=2, iters=100, seed=42)
        self.assertEqual(random.getstate(), state_before)
        self.assertEqual(r1, r2)

        self.assertEqual(r1["task"], "pca")
        self.assertEqual(r1["rows"], 11)
        self.assertEqual(r1["features"], 2)
        self.assertEqual(r1["components"], 2)
        self.assertAlmostEqual(r1["mean"][0], 0.0, places=12)
        self.assertAlmostEqual(r1["mean"][1], 0.0, places=12)
        self.assertAlmostEqual(r1["explained_variance_ratio"][0], 1.0, places=10)
        self.assertAlmostEqual(r1["explained_variance_ratio"][1], 0.0, places=10)
        self.assertAlmostEqual(r1["cumulative_variance_ratio"][1], 1.0, places=10)
        # Orthogonality
        dot01 = sum(a * b for a, b in zip(r1["vectors"][0], r1["vectors"][1]))
        self.assertAlmostEqual(dot01, 0.0, places=10)
        inv_sqrt2 = 1.0 / (2.0 ** 0.5)
        self.assertAlmostEqual(abs(r1["vectors"][0][0]), inv_sqrt2, places=8)
        self.assertAlmostEqual(abs(r1["vectors"][0][1]), inv_sqrt2, places=8)
        self.assertEqual(len(r1["projected"]), 11)

        # Constant dataset: zero variance handled cleanly
        const_matrix = offline_ml.parse_jsonl_features(
            _make_jsonl([{"x": [3.0, -1.0]} for _ in range(5)])
        )
        const_res = offline_ml.compute_pca(const_matrix, components=2, iters=50, seed=1)
        self.assertEqual(const_res["explained_variance"], [0.0, 0.0])
        self.assertEqual(const_res["explained_variance_ratio"], [0.0, 0.0])
        self.assertEqual(const_res["cumulative_variance_ratio"], [0.0, 0.0])

        # Projection capping
        many_rows = [{"x": [float(i), float(i % 7)]} for i in range(offline_ml.MAX_PROJECTED_ROWS + 25)]
        many_matrix = offline_ml.parse_jsonl_features(_make_jsonl(many_rows))
        many_res = offline_ml.compute_pca(many_matrix, components=1, iters=30, seed=2)
        self.assertEqual(len(many_res["projected"]), offline_ml.MAX_PROJECTED_ROWS)
        self.assertTrue(many_res["projected_truncated"])

        # CLI --no-projected, --out, and no-overwrite
        input_path = self._write_input(_make_jsonl(rows), name="pca.jsonl")
        out_path = self.tmp_dir / "pca.json"
        err = io.StringIO()
        code = offline_ml.main(
            ["pca", str(input_path), "--components", "1", "--no-projected", "--out", str(out_path)],
            stdout=io.StringIO(),
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        cli_res = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertNotIn("projected", cli_res)
        self.assertEqual(cli_res["components"], 1)

        err_ow = io.StringIO()
        self.assertEqual(
            offline_ml.main(["pca", str(input_path), "--out", str(out_path)], stdout=io.StringIO(), stderr=err_ow),
            1,
        )
        self.assertIn("overwrite", err_ow.getvalue())

        # Validation errors
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.compute_pca(
                offline_ml.parse_jsonl_features(_make_jsonl([{"x": [1.0, 2.0]}])),
                components=1,
            )
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.compute_pca(matrix, components=3)
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.compute_pca(matrix, components=0)
        with self.assertRaises(offline_ml.OfflineMLError):
            offline_ml.compute_pca(matrix, iters=0)
        for bad in (b'{"x":[1],"x":[2]}\n', b'{"x":[Infinity]}\n', b'{"x":[1,2]}\n{"x":[1]}\n'):
            with self.assertRaises(offline_ml.OfflineMLError):
                offline_ml.parse_jsonl_features(bad)

    def test_hpo_grid_linear_logreg_failed_trials_and_errors(self) -> None:
        lin_rows = [{"x": [float(i)], "y": 2.0 * float(i) + 1.0} for i in range(-4, 5)]
        lin_path = self._write_input(_make_jsonl(lin_rows), name="hpo_lin.jsonl")
        out_path = self.tmp_dir / "hpo_out.jsonl"
        err = io.StringIO()
        code = offline_ml.main(
            [
                "hpo-grid",
                str(lin_path),
                "--task",
                "linear",
                "--lrs",
                "0.001,0.01",
                "--l2s",
                "0,0.01",
                "--steps",
                "20",
                "--seed",
                "5",
                "--out",
                str(out_path),
            ],
            stdout=io.StringIO(),
            stderr=err,
        )
        self.assertEqual(code, 0, err.getvalue())
        trials = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(trials), 4)
        self.assertEqual([t["trial_id"] for t in trials], ["t1", "t2", "t3", "t4"])
        for t in trials:
            self.assertEqual(set(t.keys()), {"trial_id", "params", "score", "duration_s", "state"})
            self.assertEqual(set(t["params"].keys()), {"lr", "l2"})
            self.assertEqual(t["state"], "complete")
            self.assertIsInstance(t["score"], float)
            self.assertGreaterEqual(t["duration_s"], 0.0)

        # Refuse overwrite
        err_ow = io.StringIO()
        self.assertEqual(
            offline_ml.main(["hpo-grid", str(lin_path), "--out", str(out_path)], stdout=io.StringIO(), stderr=err_ow),
            1,
        )
        self.assertIn("overwrite", err_ow.getvalue())

        # Logreg grid works and handles divergent trial gracefully as state='failed'
        big_cls = offline_ml.parse_jsonl_dataset(
            _make_jsonl(
                [
                    {"x": [-1e40], "y": 0},
                    {"x": [-2e40], "y": 0},
                    {"x": [1e40], "y": 1},
                    {"x": [2e40], "y": 1},
                ]
            ),
            target_field="y",
            binary_only=True,
        )
        mixed_trials = offline_ml.run_hpo_grid(
            big_cls,
            task="logreg",
            lrs=[0.01, 100.0],
            l2s=[0.0],
            steps=30,
            val_split=0.25,
            seed=3,
        )
        self.assertEqual(len(mixed_trials), 2)
        self.assertIn(mixed_trials[1]["state"], ("complete", "failed"))

        # Explicitly force overflow in one trial with huge linear x
        big_lin = offline_ml.parse_jsonl_dataset(
            _make_jsonl(
                [
                    {"x": [1e4], "y": 1.0},
                    {"x": [-1e4], "y": -1.0},
                    {"x": [2e4], "y": 2.0},
                    {"x": [-2e4], "y": -2.0},
                ]
            ),
            target_field="y",
        )
        div_trials = offline_ml.run_hpo_grid(
            big_lin,
            task="linear",
            lrs=[1e-9, 100.0],
            l2s=[0.0],
            steps=80,
            val_split=0.25,
            seed=3,
        )
        self.assertEqual(div_trials[0]["state"], "complete")
        self.assertEqual(div_trials[1]["state"], "failed")
        self.assertIsNone(div_trials[1]["score"])

        # Bad grid specs
        for bad_grid, pos in [("", True), ("0.01,", True), ("nan", True), ("0", True), ("-1", False), ("abc", False)]:
            with self.subTest(bad_grid=bad_grid):
                with self.assertRaises(offline_ml.OfflineMLError):
                    offline_ml.parse_float_grid(bad_grid, name="--test", positive_only=pos)

    def test_synthetic_data_presets_determinism_and_pipelines(self) -> None:
        random.seed(999)
        state_before = random.getstate()

        for preset in ("linear", "classification", "clusters", "rag-cases"):
            out1 = io.StringIO()
            out2 = io.StringIO()
            c1 = offline_ml.main(
                ["synthetic-data", "--preset", preset, "--rows", "20", "--features", "3", "--noise", "0.2", "--seed", "17"],
                stdout=out1,
                stderr=io.StringIO(),
            )
            c2 = offline_ml.main(
                ["synthetic-data", "--preset", preset, "--rows", "20", "--features", "3", "--noise", "0.2", "--seed", "17"],
                stdout=out2,
                stderr=io.StringIO(),
            )
            self.assertEqual(c1, 0)
            self.assertEqual(c2, 0)
            self.assertEqual(out1.getvalue(), out2.getvalue())
            rows = [json.loads(line) for line in out1.getvalue().splitlines() if line.strip()]
            self.assertEqual(len(rows), 20)

            path = self._write_input(out1.getvalue().encode("utf-8"), name=f"synth_{preset}.jsonl")
            if preset == "linear":
                self.assertEqual(len(rows[0]["x"]), 3)
                self.assertIn("y", rows[0])
                self.assertEqual(
                    offline_ml.main(["train", str(path), "--steps", "5"], stdout=io.StringIO(), stderr=io.StringIO()),
                    0,
                )
                self.assertEqual(
                    offline_ml.main(["pca", str(path), "--components", "2"], stdout=io.StringIO(), stderr=io.StringIO()),
                    0,
                )
                self.assertEqual(
                    offline_ml.main(
                        ["hpo-grid", str(path), "--task", "linear", "--lrs", "0.01", "--l2s", "0", "--steps", "5"],
                        stdout=io.StringIO(),
                        stderr=io.StringIO(),
                    ),
                    0,
                )
            elif preset == "classification":
                self.assertEqual(len(rows[0]["x"]), 3)
                self.assertIn(rows[0]["y"], (0, 1))
                self.assertEqual(
                    offline_ml.main(["logreg", str(path), "--steps", "5"], stdout=io.StringIO(), stderr=io.StringIO()),
                    0,
                )
                self.assertEqual(
                    offline_ml.main(
                        ["hpo-grid", str(path), "--task", "logreg", "--lrs", "0.1", "--l2s", "0.01", "--steps", "5"],
                        stdout=io.StringIO(),
                        stderr=io.StringIO(),
                    ),
                    0,
                )
            elif preset == "clusters":
                self.assertEqual(len(rows[0]["x"]), 3)
                self.assertIn("cluster", rows[0])
                self.assertEqual(
                    offline_ml.main(["pca", str(path), "--components", "2"], stdout=io.StringIO(), stderr=io.StringIO()),
                    0,
                )
            else:
                self.assertEqual(set(rows[0].keys()), {"query", "answer", "contexts", "reference"})
                self.assertIsInstance(rows[0]["contexts"], list)
                self.assertGreaterEqual(len(rows[0]["contexts"]), 1)

        self.assertEqual(random.getstate(), state_before)

        # No-overwrite check
        out_path = self.tmp_dir / "synth_once.jsonl"
        self.assertEqual(
            offline_ml.main(
                ["synthetic-data", "--preset", "linear", "--rows", "5", "--out", str(out_path)],
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            ),
            0,
        )
        err_ow = io.StringIO()
        self.assertEqual(
            offline_ml.main(
                ["synthetic-data", "--preset", "linear", "--rows", "5", "--out", str(out_path)],
                stdout=io.StringIO(),
                stderr=err_ow,
            ),
            1,
        )
        self.assertIn("overwrite", err_ow.getvalue())

        # Bounds checks
        for kwargs in (
            {"preset": "bad"},
            {"preset": "linear", "rows": 0},
            {"preset": "linear", "rows": offline_ml.MAX_SYNTH_ROWS + 1},
            {"preset": "linear", "features": 0},
            {"preset": "linear", "features": offline_ml.MAX_SYNTH_FEATURES + 1},
            {"preset": "linear", "noise": -0.1},
            {"preset": "linear", "noise": offline_ml.MAX_SYNTH_NOISE + 0.1},
            {"preset": "linear", "noise": float("nan")},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(offline_ml.OfflineMLError):
                    offline_ml.generate_synthetic_rows(**kwargs)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
