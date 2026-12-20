"""The cache guard tolerates float noise only in the MLP column."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.base.ct.graph_snapshot import content_hash


class SnapshotTests(unittest.TestCase):
    def test_rounding_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.npz"
            logits = np.ones((1, 4, 4))
            ids = np.arange(4)[None, :]

            def fingerprint():
                np.savez(path, s=logits, ids=ids)
                return content_hash(path)

            baseline = fingerprint()
            logits[0, 0, 0] += 2e-7
            self.assertEqual(baseline, fingerprint())
            logits[0, 0, 1] += 2e-7
            self.assertNotEqual(baseline, fingerprint())
            logits[0, 0, 1] = 1.0
            ids[0, 0] = 99
            self.assertNotEqual(baseline, fingerprint())
            ids[0, 0] = 0
            logits[0, 0, 0] += 0.01
            self.assertNotEqual(baseline, fingerprint())
