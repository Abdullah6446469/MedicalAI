"""CLI for benchmarking, artifact training, and serving ClinicalAI."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import uvicorn

from clinical_ai.data import load_breast_cancer_cohort, load_csv_cohort
from clinical_ai.experiment import run_benchmark, train_and_save
from clinical_ai.serve import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-ai",
        description="Leakage-free clinical ML benchmarking, calibration, and conformal triage.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("benchmark", help="Run cross-validated clinical benchmark.")
    bench.add_argument("--folds", type=int, default=5)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--alpha", type=float, default=0.08)
    bench.add_argument("--csv", default=None, help="Optional path to custom tabular CSV.")
    bench.add_argument("--target", default="target", help="Target column when --csv is set.")
    bench.add_argument("--out", default=None, help="Optional JSON report output path.")

    tr = sub.add_parser("train", help="Run benchmark and export calibrated bundle.")
    tr.add_argument("--artifact-dir", default="artifacts")
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--alpha", type=float, default=0.08)

    srv = sub.add_parser("serve", help="Start FastAPI clinical triage server.")
    srv.add_argument("--bundle", default="artifacts/clinical_bundle.pkl")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        cohort = (
            load_csv_cohort(args.csv, target_column=args.target)
            if args.csv
            else load_breast_cancer_cohort()
        )
        report = run_benchmark(
            cohort=cohort, cv_folds=args.folds, seed=args.seed, conformal_alpha=args.alpha
        )
        payload = json.dumps(asdict(report), indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(payload, encoding="utf-8")
        print(payload)
        return 0

    if args.command == "train":
        report = train_and_save(
            artifact_dir=args.artifact_dir, seed=args.seed, conformal_alpha=args.alpha
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "serve":
        app = create_app(bundle_path=args.bundle)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
