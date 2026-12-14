#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-check golden_vectors.json against the Python algorithm reference.

Recomputes every case with the reference implementation and diffs against
the recorded expectations. Catches dataset drift (e.g. after the reference
file is updated). The Rust port is checked separately by
tests/golden_dataset.rs against this dataset.

Usage:
    python3 tests/crosscheck.py
"""

import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "reference", "system_category_fast_forfp8.py")
DATASET = os.path.join(HERE, "golden_vectors.json")


def load_reference():
    spec = importlib.util.spec_from_file_location("system_category_fast", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ref = load_reference()
    with open(DATASET, encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    mismatches = []
    for case in cases:
        sp = case["system_prompt"]
        got_category = ref.prompt_categorizer(sp)
        got_route = ref.system_prompt_route(sp)
        if got_category != case["expected_category"] or got_route != case["expected_route"]:
            mismatches.append(
                (
                    case["note"],
                    case["expected_category"],
                    got_category,
                    case["expected_route"],
                    got_route,
                )
            )

    if mismatches:
        print(f"FAIL: {len(mismatches)}/{len(cases)} cases disagree with the reference")
        for note, want_c, got_c, want_r, got_r in mismatches:
            print(f"  {note}: category {want_c!r} -> {got_c!r}, route {want_r!r} -> {got_r!r}")
        sys.exit(1)
    print(f"OK: {len(cases)} cases agree with the Python reference")


if __name__ == "__main__":
    main()
