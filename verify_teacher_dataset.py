"""Verify the instructor CSV against the exact UCI raw artifact; no mutation."""
import argparse
import hashlib
from pathlib import Path

EXPECTED = "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d"
TEACHER_SHA = "7f758a82ba6135555fdf24d27bdd807927e31b55dfc149f7e223790284e84252"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher_csv", type=Path)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/census.csv"))
    args = parser.parse_args()
    teacher = args.teacher_csv.read_bytes()
    raw = args.raw.read_bytes()
    if sha(teacher) != TEACHER_SHA:
        raise ValueError("Instructor file differs from the verified Drive revision")
    if sha(raw) != EXPECTED:
        raise ValueError("Local raw file differs from the published baseline")
    header, rows = teacher.split(b"\n", 1)
    if not header.startswith(b"age, workclass, fnlgt,"):
        raise ValueError("Unexpected instructor CSV header")
    if rows + b"\n" != raw:
        raise ValueError("Instructor data rows differ from local UCI")
    print("DATASET MATCH: 32561 identical records, same order; header and terminal LF only.")


if __name__ == "__main__":
    main()
