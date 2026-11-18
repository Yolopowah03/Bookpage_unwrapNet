"""Sube a MLflow los runs/ antiguos sin reentrenar. Idempotente: salta los que ya
tienen mlflow_run_id.txt.

  python mlops/backfill.py                        # todos
  python mlops/backfill.py llibres_dataset_cvc_2 --with-model
"""
import argparse
import csv
import json

import mlflow # type: ignore
from mlflow import MlflowClient # type: ignore
from mlflow.entities import Metric, Param # type: ignore

import dn_mlflow as dm # type: ignore


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def backfill(client, exp_id, run_dir, with_model):
    cfg = json.loads((run_dir / "config.json").read_text())
    t_start = int((run_dir / "config.json").stat().st_mtime * 1000)    # fechas reales del run
    t_end = int((run_dir / "log.csv").stat().st_mtime * 1000)
    ds = dm.dataset_dir(cfg)
    run = client.create_run(exp_id, start_time=t_start, tags={
        "mlflow.runName": run_dir.name, "backfill": "true", "dataset_name": ds.name,
        "dataset_digest_now": dm.dataset_digest(ds) if ds.exists() else "missing",
        "n_train": str(len(cfg.get("train_names", []))), "n_val": str(len(cfg.get("val_names", [])))})
    rid = run.info.run_id

    params = [Param(k, json.dumps(v) if isinstance(v, (list, dict)) else str(v))
              for k, v in cfg.items() if k not in dm.LONG_KEYS]
    metrics, elapsed = [], 0.0
    with open(run_dir / "log.csv") as f:
        for row in csv.DictReader(f):
            step = int(float(row["epoch"]))
            elapsed += float(row.get("time_s") or 0)
            ts = t_start + int(elapsed * 1000)
            metrics += [Metric(k, float(v), ts, step) for k, v in row.items() if k != "epoch" and v]
    for ev in sorted(run_dir.glob("eval_*/summary.json")):
        variant = ev.parent.name.removeprefix("eval_")
        metrics += [Metric(k, v, t_end, 0)
                    for k, v in dm.numeric(json.loads(ev.read_text()), prefix=f"{variant}/").items()]
    for p in chunks(params, 100):                    # límites de log_batch
        client.log_batch(rid, params=p)
    for m in chunks(metrics, 1000):
        client.log_batch(rid, metrics=m)

    client.log_dict(rid, {k: cfg.get(k, []) for k in dm.LONG_KEYS}, "splits_used.json")
    for f in ("config.json", "log.csv", "curves.png"):
        if (run_dir / f).exists():
            client.log_artifact(rid, str(run_dir / f))
    client.log_artifact(rid, str(run_dir / "best.pt"), artifact_path="checkpoints")
    for ev in sorted(run_dir.glob("eval_*")):
        for f in ("summary.json", "per_photo.csv"):
            if (ev / f).exists():
                client.log_artifact(rid, str(ev / f), artifact_path=ev.name)
    if with_model:
        with mlflow.start_run(run_id=rid):
            dm.log_torch_model(run_dir / "best.pt")
    client.set_terminated(rid, end_time=t_end)
    dm.save_run_id(run_dir, rid)
    return rid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--with-model", action="store_true", help="también como modelo MLflow PyTorch")
    a = ap.parse_args()
    exp = dm.setup()
    client = MlflowClient()
    names = a.names or sorted(p.name for p in dm.RUNS_DIR.iterdir() if (p / "config.json").exists())
    for n in names:
        d = dm.RUNS_DIR / n
        if (d / "mlflow_run_id.txt").exists():
            print("ya subido:", n)
        elif not (d / "best.pt").exists():
            print("sin best.pt, se salta:", n)
        else:
            print(n, "->", backfill(client, exp.experiment_id, d, a.with_model))


if __name__ == "__main__":
    main()
