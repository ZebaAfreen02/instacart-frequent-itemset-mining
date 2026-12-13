import io
import pickle
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from fim.verify import expected_outputs, verify


class VerifyTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.results = Path(scratch.name)
        self.itemsets = self.results / "itemsets"
        self.itemsets.mkdir()
        self.groups = expected_outputs(
            [("product", "0.01,0.002", "1,3"), ("aisle", "0.05", "1")],
            ["apriori", "pcy", "fpgrowth"], ["son", "mllib"],
        )

    def write_results(self, omit=()):
        for filenames in self.groups.values():
            for name in filenames - set(omit):
                (self.itemsets / name).write_bytes(pickle.dumps({(1,): 2}))

    def check(self):
        output = io.StringIO()
        with redirect_stdout(output):
            status = verify(self.results, self.groups)
        return status, output.getvalue()

    def test_complete_matching_results(self):
        self.assertNotIn("product_s0.01_mllib_p1.pkl", self.groups["product", 0.01])
        self.assertIn("aisle_s0.05_mllib_p1.pkl", self.groups["aisle", 0.05])
        self.write_results()
        self.assertEqual(self.check()[0], 0)

    def test_empty_directory(self):
        self.assertEqual(self.check()[0], 1)

    def test_missing_algorithm_or_partition_output(self):
        name = "product_s0.01_son_p3.pkl"
        self.write_results(omit=[name])
        status, output = self.check()
        self.assertEqual(status, 1)
        self.assertIn(name, output)

    def test_mismatched_support_count_or_itemset(self):
        self.write_results()
        path = self.itemsets / "product_s0.01_son_p3.pkl"
        for counts in ({(1,): 3}, {(2,): 2}):
            with self.subTest(counts=counts):
                path.write_bytes(pickle.dumps(counts))
                self.assertEqual(self.check()[0], 1)

    def test_missing_entire_setting(self):
        self.write_results(omit=self.groups["aisle", 0.05])
        self.assertEqual(self.check()[0], 1)

    def test_unexpected_output(self):
        self.write_results()
        (self.itemsets / "stale.pkl").write_bytes(pickle.dumps({(1,): 2}))
        status, output = self.check()
        self.assertEqual(status, 1)
        self.assertIn("Unexpected: stale.pkl", output)
