"""Ejecuta evaluate.py SIN modificarlo y sube su resultado al run del checkpoint.

  python mlops/eval_tracked.py runs/cvc2_L_mlflow/best.pt --split test [args de evaluate.py]
"""
import argparse
import json
import sys
from pathlib import Path

import mlflow  # type: ignore

import dn_mlflow as dm # type: ignore


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("ckpt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--margins", action="store_true")
    ap.add_argument("--extent", default="page")
    a, _ = ap.parse_known_args()
    ckpt = (dm.ROOT / a.ckpt).resolve()
    args = [str(ckpt) if x == a.ckpt else x for x in sys.argv[1:]]

    dm.setup(dm.side_of_run_dir(ckpt.parent))
    run_id = dm.load_run_id(ckpt.parent)
    rc = dm.run_script("evaluate.py", args)
    if rc != 0:
        raise SystemExit(rc)

    out_dir = (dm.ROOT / a.out) if a.out else ckpt.parent / f"eval_{a.split}"
    # cada variante de evaluación tiene su prefijo, para no pisar métricas
    variant = (a.split + ("_norefine" if a.no_refine else "") + ("_margins" if a.margins else "")
               + ("" if a.extent == "page" else f"_extent-{a.extent}"))
    summary = json.loads((out_dir / "summary.json").read_text())
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(dm.numeric(summary, prefix=f"{variant}/"))
        for f in ("summary.json", "per_photo.csv"):
            mlflow.log_artifact(str(out_dir / f), artifact_path=f"eval_{variant}")
        if not a.no_sheets:
            mlflow.log_artifacts(str(out_dir / "sheets"), artifact_path=f"eval_{variant}/sheets")
    print(f"{variant}: subido al run {run_id}")


if __name__ == "__main__":
    main()
