"""Check pooled metrics use item medians, probe tokens and chunk wall times."""
import unittest
from performance_v3 import performance, validate_test_walls


class PerformanceTest(unittest.TestCase):
    def test_pooled_metrics(self):
        records = [dict(latency_s=4, gen_tokens=10, probe_tokens=2),
                   dict(latency_s=8, gen_tokens=12, probe_tokens=6)]
        self.assertEqual(performance(records, [2, 4]), (6, 5))

    def test_missing_or_invalid_inputs(self):
        with self.assertRaises(ValueError):
            performance([], [1])
        with self.assertRaises(ValueError):
            performance([{}], [0])

    def test_incomplete_test_timings(self):
        walls = {c: {"shard0": {"vanilla": 1, "deer": 2}, "shard1": {"vanilla": 3, "deer": 1}}
                 for c in ("MATH-A", "MATH-B", "GSM8K300")}
        self.assertEqual(validate_test_walls(walls, ["vanilla", "deer"])["MATH-A"], {"vanilla": 3, "deer": 2})
        with self.assertRaises(ValueError):
            validate_test_walls({"MATH-A": walls["MATH-A"]}, ["vanilla"])
        del walls["MATH-B"]["shard1"]["deer"]
        with self.assertRaises(ValueError):
            validate_test_walls(walls, ["vanilla", "deer"])
        del walls["MATH-B"]["shard1"]
        with self.assertRaises(ValueError):
            validate_test_walls(walls, ["vanilla", "deer"])


if __name__ == "__main__":
    unittest.main()
