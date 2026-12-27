"""Behavior checks for the benchmark, using generated locations, never real secrets."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.creddata_benchmark import ROOT as BENCH_ROOT
from bench.creddata_benchmark import labels_from_csv, model_provenance, normalize, score


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.units = [
            {"file": "a/config.py", "start": 3, "end": 3, "positive": True},
            {"file": "b/config.py", "start": 3, "end": 3, "positive": False},
            {"file": "a/key.txt", "start": 8, "end": 12, "positive": True},
        ]

    def test_duplicates_unjudged_and_same_basename_are_distinct(self):
        findings = [{"file": "a/config.py", "line": 3}, {"file": "a/config.py", "line": 3},
                    {"file": "a/config.py", "line": 40}]
        report = score(self.units, findings)
        self.assertEqual((report["tp"], report["fp"], report["fn"]), (1, 0, 1))
        self.assertEqual(report["unjudged_finding_start_lines"], 1)
        self.assertEqual(report["precision_on_annotated_intervals"], 1)
        self.assertEqual(report["recall_on_annotated_intervals"], 0.5)

    def test_false_positive_and_multiline_interval(self):
        report = score(self.units, [{"file": "b/config.py", "line": 3}, {"file": "a/key.txt", "line": 9}])
        self.assertEqual((report["tp"], report["fp"], report["fn"]), (1, 1, 1))
        self.assertEqual(report["f1_on_annotated_intervals"], 0.5)

    def test_empty_predictions_do_not_fabricate_precision(self):
        self.assertIsNone(score(self.units, [])["precision_on_annotated_intervals"])

    def test_normalizers_discard_values_and_reject_path_escape(self):
        data = ROOT / "bench/fake-corpus"
        report = normalize("gitleaks", [{"File": str(data / "src/a.py"), "StartLine": 2,
                                           "Secret": "not-to-be-published"}], data)
        self.assertEqual(report, [{"file": "src/a.py", "line": 2}])
        with self.assertRaises(ValueError):
            normalize("gitleaks", [{"File": "../outside.py", "StartLine": 2}], data)

    def test_all_five_adapters_use_start_line_coordinates(self):
        data = ROOT / "bench/fake-corpus"
        fixtures = {
            "harpo": {"findings": [{"file": "a.py", "line": 5}]},
            "gitleaks": [{"File": "a.py", "StartLine": 5}],
            "trufflehog": [{"SourceMetadata": {"Data": {"Filesystem": {"file": "a.py", "line": 5}}}}],
            "credsweeper": [{"line_data_list": [{"path": "a.py", "line_num": 5}]}],
            "detect-secrets": {"results": {"a.py": [{"line_number": 5}]}},
        }
        for tool, payload in fixtures.items():
            with self.subTest(tool=tool):
                self.assertEqual(normalize(tool, payload, data), [{"file": "a.py", "line": 5}])

    def test_metadata_collapse_and_unknown_labels(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "bench") as tmp:
            root = Path(tmp)
            (root / "meta").mkdir()
            with (root / "meta/a.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["FilePath", "LineStart", "LineEnd", "GroundTruth", "Category"])
                writer.writeheader()
                for label in ("F", "T", "X"):
                    writer.writerow(dict(FilePath="data/a.py", LineStart=1, LineEnd=1, GroundTruth=label, Category="Token"))
            units = labels_from_csv(root)
            self.assertEqual(len(units), 1)
            self.assertTrue(units[0]["positive"])

    def test_model_provenance_does_not_call_pointer_text_weights(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "bench") as tmp:
            root = Path(tmp)
            folder = root / "cli/Harpocrates/ml/models"
            folder.mkdir(parents=True)
            expected = "a" * 64
            (folder / "onnx_model_hashes.json").write_text(json.dumps({"model.onnx": expected}))
            (folder / "model_config.json").write_text('{}')
            (folder / "model.onnx").write_text('version https://git-lfs.github.com/spec/v1\noid sha256:' + expected + '\nsize 42\n')
            with patch('bench.creddata_benchmark.ROOT', root):
                info = model_provenance()
            self.assertEqual(info["state"], "git_lfs_pointer")
            self.assertIsNone(info["weights_sha256"])
            self.assertEqual(info["lfs_oid_sha256"], expected)

    def test_unknown_metadata_label_is_refused(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "bench") as tmp:
            root = Path(tmp)
            (root / "meta").mkdir()
            (root / "meta/a.csv").write_text('FilePath,LineStart,LineEnd,GroundTruth\ndata/a.py,1,1,Q\n')
            with self.assertRaisesRegex(ValueError, 'unsupported CredData label'):
                labels_from_csv(root)


class RunnerTests(unittest.TestCase):
    def test_bad_schema_nonzero_and_timeout_preserve_summary(self):
        # A real subprocess acts as the scanner. It reads only the generated corpus.
        for scenario in ("null", "nonzero", "timeout"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory(dir=ROOT / "bench") as temp:
                root = Path(temp)
                (root / "meta").mkdir()
                (root / "data").mkdir()
                (root / "bin").mkdir()
                (root / "data/a.py").write_text("value = 1\n")
                (root / "meta/a.csv").write_text("FilePath,LineStart,LineEnd,GroundTruth,Category\ndata/a.py,1,1,T,Token\n")
                executable = root / "bin/gitleaks"
                executable.write_text(f"#!{sys.executable}\n" +
                    "import sys,time\nfrom pathlib import Path\n" +
                    "if sys.argv[1]=='version':\n print('fixture scanner'); sys.exit(0)\n" +
                    "report=Path(sys.argv[sys.argv.index('--report-path')+1])\n" +
                    ("sys.exit(7)\n" if scenario == "nonzero" else
                     "time.sleep(0.7)\nreport.with_suffix('.finished').write_text('finished')\n" if scenario == "timeout" else
                     "report.write_text('null')\n"))
                executable.chmod(0o700)
                output = root / f"out-{root.name}-{scenario}"
                raw = BENCH_ROOT / "bench/.creddata-work" / output.name
                self.assertFalse(raw.exists())
                try:
                    process = subprocess.run([sys.executable, str(ROOT / "bench/creddata_benchmark.py"),
                        "--dataset", str(root), "--out", str(output), "--repeats", "1", "--timeout", "0.15"],
                        env={"PATH": str(root / "bin"), "LANG": "C.UTF-8"},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(process.returncode, 2, process.stderr)
                    summary = json.loads((output / "summary.json").read_text())
                    self.assertEqual(len(summary["scanners"]), 5)
                    self.assertEqual(summary["scanners"]["gitleaks"]["status"], "failed")
                    expected = {"null": "TypeError", "nonzero": "ValueError", "timeout": "TimeoutExpired"}[scenario]
                    self.assertEqual(summary["scanners"]["gitleaks"]["error_type"], expected)
                    if scenario == "timeout":
                        time.sleep(0.8)
                        self.assertFalse(list(raw.glob("*.finished")), "timed-out scanner survived its process group")
                finally:
                    if raw.is_dir():
                        shutil.rmtree(raw)


if __name__ == "__main__":
    unittest.main()
