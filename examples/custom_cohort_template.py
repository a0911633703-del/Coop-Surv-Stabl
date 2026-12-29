# -*- coding: utf-8 -*-
"""
custom_cohort_template.py
-------------------------
Template script showing how to run 20 x 5-fold stratified nested cross-validation
with Coop-Surv-Stabl on a custom multimodal clinical + MRI + metabolomics cohort
stored as aligned CSV tables.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from coop_surv_stabl import run_nested_cv_multimodal_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Coop-Surv-Stabl 20x5 nested CV on custom CSV tables.")
    parser.add_argument("--clinical-csv", type=Path, required=True, help="CSV with survival columns + clinical anchors")
    parser.add_argument("--mri-csv", type=Path, required=True, help="CSV with patient-aligned MRI features")
    parser.add_argument("--lcms-csv", type=Path, required=True, help="CSV with patient-aligned metabolomics features")
    parser.add_argument("--event-col", type=str, default="PFS_event", help="Binary event indicator column (0/1)")
    parser.add_argument("--time-col", type=str, default="PFS_time", help="Right-censored follow-up time column")
    parser.add_argument("--id-col", type=str, default="ID", help="Patient identifier column")
    parser.add_argument("--repeats", type=int, default=20, help="Number of 5-fold CV repeats (default: 20)")
    args = parser.parse_args()

    clin_df = pd.read_csv(args.clinical_csv).set_index(args.id_col)
    mri_df = pd.read_csv(args.mri_csv).set_index(args.id_col).loc[clin_df.index]
    lcms_df = pd.read_csv(args.lcms_csv).set_index(args.id_col).loc[clin_df.index]

    event = clin_df[args.event_col].to_numpy(dtype=int)
    time = clin_df[args.time_col].to_numpy(dtype=float)
    X_clin = clin_df.drop(columns=[args.event_col, args.time_col]).to_numpy(dtype=float)

    views = {
        "clinical": X_clin,
        "mri": mri_df.to_numpy(dtype=float),
        "lcms": lcms_df.to_numpy(dtype=float),
    }

    summary = run_nested_cv_multimodal_benchmark(
        views=views,
        event=event,
        time=time,
        anchor_views=("clinical",),
        noninvasive_views=("clinical", "mri"),
        n_splits=5,
        n_repeats=args.repeats,
        B_outer=200,
        B_inner=120,
    )
    print(f"Mode 1 (Tri-Modal) OOF C-index   : {summary['oof_cindex_mode1']:.3f}")
    print(f"Mode 2 (Noninvasive) OOF C-index : {summary['oof_cindex_mode2']:.3f}")
    print(f"Median Active Features           : {summary['median_active_features']:.1f}")
    print(f"100-Fold Pairwise Jaccard Index  : {summary['pairwise_jaccard']:.3f}")


if __name__ == "__main__":
    main()
