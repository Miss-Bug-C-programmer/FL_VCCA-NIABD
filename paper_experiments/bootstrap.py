"""Isolated paper-experiment entry point; leave upstream modules unchanged."""
from pathlib import Path
import sys

def main():
    overlay = Path(__file__).resolve().parent / "_overlay"
    sys.path.insert(0, str(overlay))
    import experiment_runner
    from paper_experiments.diagnostics import record_peak
    experiment_runner.main()
    record_peak()

if __name__ == "__main__":
    main()
