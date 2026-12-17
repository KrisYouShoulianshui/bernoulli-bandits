"""Historical scripts. Run from the repository root with python -m archive.dayNN."""
from pathlib import Path


def output_path(filename):
    directory = Path(__file__).resolve().parent / "generated"
    directory.mkdir(exist_ok=True)
    return directory / filename
