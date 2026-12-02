#!/usr/bin/env python3
"""
Interactive project setup, run with ``make init_config``.

Updates the GLOBALS in the Makefile and ``target_outcome`` in
core/constants.py. Written in Python so it behaves the same on macOS, Linux
and Windows (no sed differences). Press Enter to keep the current value.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = ROOT / "Makefile"
CONSTANTS = ROOT / "core" / "constants.py"

PROMPTS = [
    ("PROJECT_NAME", "Project name"),
    ("PYTHON_VERSION", "Python version (e.g., 3.11)"),
    ("PYTHON_INTERPRETER", "Python interpreter"),
    ("VENV_DIR", "Virtual environment directory name"),
    ("CONDA_ENV_NAME", "Conda environment name"),
    ("OUTCOMES", "Outcome column name(s), space separated"),
]


def current_value(text, key):
    match = re.search(rf"(?m)^{key}\s*\??=\s*([^#\n]*)", text)
    return match.group(1).strip() if match else ""


def set_value(text, key, value):
    return re.sub(rf"(?m)^({key}\s*\??=\s*)[^#\n]*", rf"\g<1>{value}", text, count=1)


def main():
    text = MAKEFILE.read_text()
    updates = {}
    for key, label in PROMPTS:
        current = current_value(text, key)
        answer = input(f"{label} [{current}]: ").strip()
        updates[key] = answer or current

    first_outcome = updates["OUTCOMES"].split()[0] if updates["OUTCOMES"] else ""
    updates["EXPLAN_OUTCOME"] = first_outcome
    updates["PROD_OUTCOME"] = first_outcome

    for key, value in updates.items():
        if value:
            text = set_value(text, key, value)
    MAKEFILE.write_text(text)

    if first_outcome:
        constants = CONSTANTS.read_text()
        constants = re.sub(
            r"(?m)^target_outcome = .*$",
            f'target_outcome = "{first_outcome}"',
            constants,
        )
        CONSTANTS.write_text(constants)

    print("\nUpdated Makefile and core/constants.py:")
    for key, value in updates.items():
        print(f"  {key:20} {value}")
    print(
        "\nNext: review the Training Settings block in core/config.py "
        "(stratify_cols, use_kfold, calibrate, optimize_threshold, "
        "ablation_features)."
    )


if __name__ == "__main__":
    sys.exit(main())
