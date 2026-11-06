"""Run the project's standalone CPU test scripts from any working directory."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TESTS = (
    "experiments/v2/test_common.py",
    "experiments/v3/test_grader_v3.py",
    "experiments/v3/test_performance_v3.py",
    "experiments/v3/test_engine_mock.py",
)


def main():
    failed = []
    for test in TESTS:
        print(f"\n=== {test} ===", flush=True)
        result = subprocess.run([sys.executable, str(ROOT / test)], cwd=ROOT)
        if result.returncode:
            failed.append(test)
    if failed:
        print("\nFailed: " + ", ".join(failed), file=sys.stderr)
        return 1
    print("\nAll test scripts passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
