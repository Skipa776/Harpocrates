"""Ensure crashes cannot masquerade as the specific block decisions we publish."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench import publication_evidence as evidence


class EvidenceTests(unittest.TestCase):
    def test_generic_scan_error_does_not_pass_parse_or_header_assertion(self):
        real_scan = evidence.run_scan
        targets = (b'{"messages":[],"messages":[]}', b'{"messages":[]}')
        for target in targets:
            with self.subTest(target=target), tempfile.TemporaryDirectory(dir=ROOT / "bench") as temp:
                def fault(step, body, *args):
                    if body == target:
                        return evidence.Block("HARPO-BLOCK-SCAN-ERROR")
                    return real_scan(step, body, *args)
                with patch.object(evidence, "run_scan", side_effect=fault):
                    with self.assertRaisesRegex(AssertionError, "publication evidence failed"):
                        evidence.collect(Path(temp) / "output")
                self.assertFalse((Path(temp) / "output/summary.json").exists())


if __name__ == "__main__":
    unittest.main()
