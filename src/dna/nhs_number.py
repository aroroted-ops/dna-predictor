"""NHS number helpers (modulus 11 check digit).

Synthetic NHS numbers are generated in the 999 000 0000 – 999 999 9999 range,
which is reserved for testing and is never issued to real patients.
"""
from __future__ import annotations

import numpy as np

WEIGHTS = np.arange(10, 1, -1)  # 10, 9, ..., 2


def check_digit(first_nine: str) -> int | None:
    """Return the check digit for 9 digits, or None if that stem is invalid (check = 10)."""
    total = sum(int(d) * w for d, w in zip(first_nine, WEIGHTS))
    check = 11 - (total % 11)
    if check == 11:
        return 0
    if check == 10:
        return None
    return check


def is_valid(nhs_number) -> bool:
    """True if the value is a 10-digit NHS number with a correct check digit."""
    if nhs_number is None:
        return False
    s = str(nhs_number).replace(" ", "").strip()
    if len(s) != 10 or not s.isdigit():
        return False
    cd = check_digit(s[:9])
    return cd is not None and cd == int(s[9])


def generate_test_numbers(n: int, rng: np.random.Generator) -> list[str]:
    """Generate n unique, valid NHS numbers in the reserved 999 test range."""
    out: set[str] = set()
    while len(out) < n:
        stems = rng.integers(0, 1_000_000, size=(n - len(out)) * 2)
        for s in stems:
            stem = f"999{s:06d}"
            cd = check_digit(stem)
            if cd is not None:
                out.add(stem + str(cd))
            if len(out) >= n:
                break
    return sorted(out)
