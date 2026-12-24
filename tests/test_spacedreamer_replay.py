"""Check 20 Hz command coverage without a running policy or a robot."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_spacedreamer_replay import simulate


class ReplayCoverage(unittest.TestCase):
    def test_recorded_arrivals(self):
        # The effective ticks are 3, 27, and 60 after rounding up.
        rows = [dict(ready_s=t) for t in (0.11, 1.35, 2.99)]
        short = simulate(rows, 8)
        self.assertEqual(short["missing_ticks"], [16, 25])
        self.assertEqual(short["total_intervals"], 2)
        self.assertEqual(short["holds"], 2)
        self.assertEqual(short["empty_s"], 2.05)
        self.assertEqual(simulate(rows, 24)["missing_ticks"], [0, 9])
        self.assertEqual(simulate(rows, 32)["missing_ticks"], [0, 1])

    def test_replace_and_initial(self):
        self.assertEqual(simulate([dict(ready_s=10)], 8)["total_intervals"], 0)
        rows = [dict(ready_s=t) for t in (0, 0.2, 0.65)]
        self.assertEqual(simulate(rows, 8)["missing_ticks"], [0, 1])
        for bad in (0, 33):
            with self.assertRaises(ValueError):
                simulate(rows, bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
