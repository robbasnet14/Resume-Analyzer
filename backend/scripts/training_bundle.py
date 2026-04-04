#!/usr/bin/env python3
"""Export/import training bundle files for portability.

Examples:
  python backend/scripts/training_bundle.py export --out /tmp/resume-model-bundle.json
  python backend/scripts/training_bundle.py import --in /tmp/resume-model-bundle.json --mode append
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.model_tuning import export_training_bundle, import_training_bundle


def do_export(out_path: Path) -> None:
    bundle = export_training_bundle()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)
    print(f"Exported {bundle.get('examples_count', 0)} examples to {out_path}")


def do_import(in_path: Path, mode: str) -> None:
    if not in_path.exists():
        raise FileNotFoundError(f"Bundle not found: {in_path}")

    with in_path.open("r", encoding="utf-8") as f:
        bundle = json.load(f)

    result = import_training_bundle(bundle, mode)
    print(
        f"Imported {result.get('imported_examples', 0)} examples; "
        f"trained_samples={result.get('trained_samples', 0)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export/import training calibration bundles")
    sub = parser.add_subparsers(dest="command", required=True)

    p_export = sub.add_parser("export", help="Export current model + examples to JSON")
    p_export.add_argument("--out", type=Path, required=True, help="Output bundle path")

    p_import = sub.add_parser("import", help="Import bundle JSON into local artifacts")
    p_import.add_argument("--in", dest="in_path", type=Path, required=True, help="Bundle input path")
    p_import.add_argument(
        "--mode",
        choices=["append", "replace"],
        default="append",
        help="Append to existing examples or replace entire dataset",
    )

    args = parser.parse_args()

    if args.command == "export":
        do_export(args.out)
    else:
        do_import(args.in_path, args.mode)


if __name__ == "__main__":
    main()
