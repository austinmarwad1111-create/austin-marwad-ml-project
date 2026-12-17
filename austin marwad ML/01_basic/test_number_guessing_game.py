"""Tests for the number guessing game logic (run: python -m unittest)."""

import unittest

from number_guessing_game import check_guess, recommended_tries


class TestGuessing(unittest.TestCase):
    def test_check_guess(self):
        self.assertEqual(check_guess(3, 7), "low")
        self.assertEqual(check_guess(9, 7), "high")
        self.assertEqual(check_guess(7, 7), "correct")

    def test_recommended_tries(self):
        self.assertEqual(recommended_tries(1, 100), 7)
        self.assertEqual(recommended_tries(1, 8), 3)

    def test_binary_search_always_wins_in_budget(self):
        for secret in range(1, 101):
            lo, hi, tries = 1, 100, 0
            while True:
                tries += 1
                mid = (lo + hi) // 2
                r = check_guess(mid, secret)
                if r == "correct":
                    break
                lo, hi = (mid + 1, hi) if r == "low" else (lo, mid - 1)
            self.assertLessEqual(tries, recommended_tries(1, 100))


if __name__ == "__main__":
    unittest.main()
