"""Command-line interface for drought_audit (v2.3.0)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from .core import cmpas_polarity_audit, continuous_cdri, label_free_median_calibrate, modified_kh_and_pi95


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="drought-audit", description="Cross-study plant drought transcriptomics audit CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("polarity-check", help="Run CMPAS canonical-marker polarity check on a DEG TSV")
    p1.add_argument("deg_tsv", type=Path)

    p2 = sub.add_parser("modified-kh", help="Compute Modified-KH (q*>=1), 95%% PI, and REML chi2 diagnostic")
    p2.add_argument("meta_tsv", type=Path)
    p2.add_argument("--out", type=Path, required=True)

    p3 = sub.add_parser("cdri", help="Compute single-sample Canonical Drought-Marker Response Index (CDRI)")
    p3.add_argument("expr_tsv", type=Path, help="Samples x genes TSV with sample_uid as index")
    p3.add_argument("--out", type=Path, required=True)

    p4 = sub.add_parser("calibrate", help="Apply label-free cohort-median logit centering to a probability column")
    p4.add_argument("pred_tsv", type=Path)
    p4.add_argument("--prob-col", default="probability")
    p4.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "polarity-check":
        df = pd.read_csv(args.deg_tsv, sep="\t", index_col=0)
        print(json.dumps(cmpas_polarity_audit(df), indent=2))
    elif args.cmd == "modified-kh":
        df = pd.read_csv(args.meta_tsv, sep="\t", index_col=0)
        res, diag = modified_kh_and_pi95(df)
        res.to_csv(args.out, sep="\t")
        print(json.dumps({"diagnostics": diag, "n_mkh_fdr05": int((res["padj_mkh"] < 0.05).sum()),
                          "n_pi95_excludes_zero": int(res["pi95_excludes_zero"].sum())}, indent=2))
    elif args.cmd == "cdri":
        df = pd.read_csv(args.expr_tsv, sep="\t", index_col=0)
        cdri = continuous_cdri(df)
        cdri.to_frame().to_csv(args.out, sep="\t")
        print(f"Wrote CDRI for {len(cdri)} samples to {args.out}")
    elif args.cmd == "calibrate":
        df = pd.read_csv(args.pred_tsv, sep="\t")
        df["prob_lf_median_cal"] = label_free_median_calibrate(df[args.prob_col].to_numpy())
        df.to_csv(args.out, sep="\t", index=False)
        print(f"Wrote calibrated predictions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
