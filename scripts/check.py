from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as output_dir:
        commands = [
            ["uv", "run", "--locked", "ruff", "check", "."],
            ["uv", "run", "--locked", "ruff", "format", "--check", "."],
            ["uv", "run", "--locked", "ty", "check"],
            ["uv", "run", "--locked", "pytest"],
            ["uv", "lock", "--check"],
            ["uv", "build", "--sdist", "--out-dir", output_dir],
            ["uv", "build", "--wheel", "--out-dir", output_dir],
        ]
        for command in commands:
            print(subprocess.list2cmdline(command), flush=True)
            result = subprocess.run(command, cwd=root, check=False)
            if result.returncode:
                return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
