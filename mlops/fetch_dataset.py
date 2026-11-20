"""Descarga de MLflow un dataset listo para usar en cualquier máquina.

  python mlops/fetch_dataset.py llibres_dataset_cvc_2_L --out /ruta/destino [--digest 1a2b3c4d5e6f]

Crea <out>/<name>/ con la carpeta procesada y, dentro, images/ con las fotos
originales, y reescribe `source` en index.csv y meta/*.json para que apunten a
images/. Así funcionan train.py / evaluate.py --dataset <out>/<name>. La huella
no cambia (dn_mlflow.dataset_digest solo mira el nombre de cada foto).
Sin --digest descarga la versión más reciente.
"""
import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import mlflow  # type: ignore
from mlflow import MlflowClient  # type: ignore

import dn_mlflow as dm  # type: ignore


def rewrite_sources(ds):
    images = ds / "images"
    with open(ds / "index.csv", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    for r in rows:
        if r.get("source"):
            r["source"] = str(images / Path(r["source"]).name)
    with open(ds / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for p in sorted((ds / "meta").glob("*.json")):
        meta = json.loads(p.read_text())
        if meta.get("source"):
            meta["source"] = str(images / Path(meta["source"]).name)
            p.write_text(json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="p.ej. llibres_dataset_cvc_2_L")
    ap.add_argument("--out", required=True)
    ap.add_argument("--digest", default=None, help="versión concreta (etiqueta dataset_digest)")
    a = ap.parse_args()
    dm.setup()
    client = MlflowClient()
    run = dm.find_dataset_run(client, a.name, a.digest)
    if run is None:
        raise SystemExit(f"No hay ningún run de {a.name}{'@' + a.digest if a.digest else ''} en {dm.DATASETS_EXPERIMENT}")
    digest = run.data.tags["dataset_digest"]
    out = Path(a.out).resolve() / a.name
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} ya existe y no está vacío")
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Descargando {a.name}@{digest} (run {run.info.run_id}) -> {out}", flush=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        local = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="dataset", dst_path=tmp)
        shutil.move(local, out)
    mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="images", dst_path=str(out))
    rewrite_sources(out)

    got = dm.dataset_digest(out)
    print(f"huella {got} ({'coincide' if got == digest else 'NO coincide con ' + digest})")
    if got != digest:
        raise SystemExit(1)
    print(f"Listo: --dataset {out}")


if __name__ == "__main__":
    main()
