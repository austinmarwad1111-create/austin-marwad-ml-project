"""Basic level: Number Guessing Game.

The computer picks a secret number and the player has a limited number of
tries. After each guess the program says "too low" or "too high".

Design notes
------------
* The game logic lives in `check_guess` (a pure function) so it can be tested
  without typing into the terminal.
* The secret number comes from `random.randint`, which is uniform over the
  inclusive range [low, high].
* The best strategy is binary search, so the number of tries needed in the
  worst case is ceil(log2(high - low + 1)). `recommended_tries` computes it,
  which links this small game to the data-structures-and-algorithms theory.
"""

import math
import random


def recommended_tries(low: int, high: int) -> int:
    """Smallest number of tries that guarantees a win with binary search."""
    return math.ceil(math.log2(high - low + 1))


def check_guess(guess: int, secret: int) -> str:
    """Return 'low', 'high' or 'correct' for a guess against the secret."""
    if guess < secret:
        return "low"
    if guess > secret:
        return "high"
    return "correct"


def play(low: int = 1, high: int = 100, max_tries: int = None) -> bool:
    """Run one interactive game. Returns True if the player won."""
    if max_tries is None:
        max_tries = recommended_tries(low, high)
    secret = random.randint(low, high)
    print(f"I am thinking of a number between {low} and {high}.")
    print(f"You have {max_tries} tries.")

    for attempt in range(1, max_tries + 1):
        raw = input(f"Guess #{attempt}: ").strip()
        if not raw.lstrip("-").isdigit():
            print("Please type a whole number.")
            continue  # invalid input does not use up a try's feedback
        result = check_guess(int(raw), secret)
        if result == "correct":
            print(f"Correct! You won in {attempt} tries.")
            return True
        print("Too low." if result == "low" else "Too high.")

    print(f"Out of tries. The number was {secret}.")
    return False


if __name__ == "__main__":
    play()
