"""Entrena con train.py SIN modificarlo y refleja runs/<name>/ en un run de MLflow.

  python mlops/train_tracked.py --name cvc2_L_v2 --dataset data/llibres_dataset_cvc_2_L [args de train.py]

El lado (L/R) sale del sufijo del dataset: el run va al experimento bookpage_unwrapNet_L
o bookpage_unwrapNet_R como hijo del run padre de su versión de dataset.
"""
import argparse
import csv
import io
import json
import subprocess
import sys
import time

import mlflow # type: ignore

import dn_mlflow as dm # type: ignore

POLL_S = 15


def read_new_rows(log_csv, already, t0):
    """Filas nuevas de log.csv. train.py lo reescribe entero cada época: si es de
    una ejecución anterior o está a medio escribir, no devuelve nada esta vez."""
    if not log_csv.exists() or log_csv.stat().st_mtime < t0:
        return []
    text = log_csv.read_text()
    if not text.endswith("\n"):
        return []
    return list(csv.DictReader(io.StringIO(text)))[already:]


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--name", required=True)
    ap.add_argument("--dataset", default="data/llibres_dataset")   # el default de train.py (sin lado)
    known, _ = ap.parse_known_args()
    train_args = sys.argv[1:]                       # se pasan a train.py tal cual
    run_dir = dm.RUNS_DIR / known.name

    side = dm.side_of(known.dataset)                # para antes de entrenar si no es _L / _R
    dm.setup(side)
    # versión del dataset (la sube ahora si es nueva): el entrenamiento cuelga de ella
    parent = dm.ensure_dataset_run(dm.ROOT / known.dataset)
    with mlflow.start_run(run_name=known.name, parent_run_id=parent, tags={dm.RUN_TYPE: "training"}) as active:
        run_dir.mkdir(parents=True, exist_ok=True)
        dm.save_run_id(run_dir, active.info.run_id)
        mlflow.set_tags({"script": "train.py", "args": " ".join(train_args), **dm.git_tags()})
        mlflow.enable_system_metrics_logging()      # GPU/CPU/RAM en la pestaña System metrics

        t0 = time.time()
        proc = subprocess.Popen([sys.executable, str(dm.ROOT / "train.py"), *train_args], cwd=dm.ROOT)
        logged, config_done, best = 0, False, float("inf")
        try:
            while True:
                finished = proc.poll() is not None
                cfg_file = run_dir / "config.json"
                if not config_done and cfg_file.exists() and cfg_file.stat().st_mtime >= t0:
                    dm.log_config(json.loads(cfg_file.read_text()))
                    config_done = True
                for row in read_new_rows(run_dir / "log.csv", logged, t0):
                    step = int(float(row["epoch"]))
                    m = {k: float(v) for k, v in row.items() if k != "epoch" and v not in ("", None)}
                    mlflow.log_metrics(m, step=step)
                    if m.get("val_epe", best) < best:
                        best = m["val_epe"]
                        mlflow.log_metric("best_val_epe", best, step=step)
                    logged += 1
                if finished:
                    break
                time.sleep(POLL_S)
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            raise                                    # el run queda marcado como FAILED

        for f in ("config.json", "log.csv", "curves.png"):
            if (run_dir / f).exists():
                mlflow.log_artifact(str(run_dir / f))
        if proc.returncode != 0:
            raise SystemExit(f"train.py terminó con código {proc.returncode}")
        mlflow.log_artifact(str(run_dir / "best.pt"), artifact_path="checkpoints")
        dm.log_torch_model(run_dir / "best.pt")
        print(f"MLflow run {active.info.run_id}")


if __name__ == "__main__":
    main()
