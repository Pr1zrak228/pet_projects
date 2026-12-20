"""Small contracts for ranking and submission checks, independent of the competition data."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from base.ct.core.verify import verify
from rank_candidates import order, score
from rank_features import K, L
from select_weights import subset


class RankingTests(unittest.TestCase):
    def setUp(self):
        # 132 slots come from the previous pipeline, 16 from the catalog.
        self.scores = {
            "p": np.zeros((1, L)),
            "v": np.ones((1, K), dtype=bool),
            "F": np.zeros((1, K)),
            "R": np.zeros((1, L)),
            "L": np.zeros((1, L)),
        }
        self.weights = dict(R=0.8, S=0.0, F=0.35, N=0.0, L=0.35, bonus=0.0)

    def test_mask_precedes_top_ten_and_ties_are_stable(self):
        self.scores["v"][0, 2] = False
        self.scores["p"][0, 2] = 100
        expected = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10]
        self.assertEqual(order(self.scores, self.weights)[0].tolist(), expected)

    def test_catalog_has_its_own_offset_and_can_be_disabled(self):
        self.scores["F"][0, L] = 9
        actual = score(self.scores, self.weights)
        self.assertEqual(actual[0, L], 2.0)
        self.assertEqual(order(self.scores, self.weights)[0, 0], L)
        original = subset(self.weights, "")
        self.assertTrue(np.isneginf(score(self.scores, original)[0, L:]).all())

    def test_future_labels_cannot_change_candidate_order(self):
        before = order(self.scores, self.weights)
        self.scores["y"] = np.arange(K)[None, :]
        np.testing.assert_array_equal(before, order(self.scores, self.weights))


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        pl.DataFrame({"request_id": ["q"], "user_id": [7], "anchor_item_id": [10]}).cast(
            {"user_id": pl.Int32, "anchor_item_id": pl.Int32}
        ).write_parquet(self.root / "requests.parquet")
        pl.DataFrame(
            {
                "item_id": [10, -2, 12, 13, 14, 15],
                "microcat_id": [5, 5, 5, 5, 5, 9],
                "region_id": [1, 1, 1, 1, 2, 1],
            }
        ).cast(pl.Int32).write_parquet(self.root / "catalog.parquet")
        # -2 was viewed, 12 is contacted exactly at the cutoff, 13 was contacted earlier.
        pl.DataFrame(
            {
                "user_id": [7, 7, 7],
                "item_id": [-2, 12, 13],
                "event_type": ["view", "first_text_message", "first_text_message"],
                "event_time_offset_us": [-5, 0, -1],
            }
        ).cast({"user_id": pl.Int32, "item_id": pl.Int32}).write_parquet(
            self.root / "history.parquet"
        )

    def check_list(self, ids):
        (self.root / "answer.csv").write_text(f"request_id,item_ids\nq,{ids}\n", encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            return verify(self.root, self.root, False)

    def test_short_list_is_valid_only_if_all_eligible_items_are_present(self):
        self.assertEqual(self.check_list("-2 12")["lengths"], {"2": 1})
        with self.assertRaises(AssertionError):
            self.check_list("-2")

    def test_ineligible_or_duplicate_items_fail(self):
        for ids in ("10 12", "-2 13", "-2 14", "-2 15", "-2 -2", "-2 16"):
            with self.subTest(ids=ids), self.assertRaises(AssertionError):
                self.check_list(ids)
