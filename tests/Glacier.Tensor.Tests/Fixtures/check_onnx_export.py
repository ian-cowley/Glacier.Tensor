#!/usr/bin/env python3
"""Validate exported Glacier.Tensor ONNX models with onnx.checker and onnxruntime."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


ABS_TOL = 1e-4
REL_TOL = 1e-3


def verify_case(case_dir: Path) -> tuple[bool, float, float, str]:
    manifest = json.loads((case_dir / "manifest.json").read_text(encoding="utf-8"))
    onnx_path = case_dir / "model.onnx"

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model, full_check=True)

    in_shape = tuple(manifest["input_shape"])
    out_shape = tuple(manifest["output_shape"])
    in_name = manifest.get("input_name", "input")

    x = np.fromfile(case_dir / "input.bin", dtype=np.float32).reshape(in_shape)
    expected = np.fromfile(case_dir / "expected_output.bin", dtype=np.float32).reshape(out_shape)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs = sess.run(None, {in_name: x})
    actual = np.asarray(outputs[0], dtype=np.float32)

    if actual.shape != expected.shape:
        return False, float("inf"), float("inf"), f"shape mismatch: {actual.shape} vs {expected.shape}"

    abs_diff = np.abs(actual - expected)
    max_abs = float(np.max(abs_diff))
    denom = np.maximum(np.abs(expected), 1e-8)
    max_rel = float(np.max(abs_diff / denom))

    within = np.all((abs_diff <= ABS_TOL) | (abs_diff <= REL_TOL * np.abs(expected)))
    status = "PASS" if within else f"FAIL (abs={max_abs:.3e}, rel={max_rel:.3e})"
    return bool(within), max_abs, max_rel, status


def main() -> int:
    export_root = Path(__file__).resolve().parent / "export"
    if not export_root.exists():
        print(f"Export directory not found: {export_root}", file=sys.stderr)
        return 1

    cases = sorted(p for p in export_root.iterdir() if p.is_dir() and (p / "manifest.json").exists())
    if not cases:
        print(f"No exported cases found under {export_root}", file=sys.stderr)
        return 1

    all_ok = True
    print(f"{'Model':<26} | {'Checker':<7} | {'MaxAbsDiff':>10} | {'MaxRelDiff':>10} | Status")
    print("-" * 76)
    for case_dir in cases:
        try:
            ok, max_abs, max_rel, status = verify_case(case_dir)
            print(f"{case_dir.name:<26} | {'OK':<7} | {max_abs:10.3e} | {max_rel:10.3e} | {status}")
            if not ok:
                all_ok = False
        except Exception as exc:
            print(f"{case_dir.name:<26} | {'ERR':<7} | {'N/A':>10} | {'N/A':>10} | {exc}")
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
