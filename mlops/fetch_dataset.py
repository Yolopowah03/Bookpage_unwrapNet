"""Descarga de MLflow una versión de un dataset, lista para usar en cualquier máquina.

  python mlops/fetch_dataset.py llibres_dataset_cvc_2_L --out /ruta/destino [--digest 1a2b3c4d5e6f]

Busca el run padre de la versión en bookpage_unwrapNet_L / bookpage_unwrapNet_R (según el sufijo
del nombre); sin --digest, la más reciente. Crea <out>/<name>/ con la carpeta
procesada y, dentro, images/ con las fotos originales, y reescribe `source` en
index.csv y meta/*.json para que apunten a images/. Así funcionan train.py /
evaluate.py --dataset <out>/<name>. La huella no cambia (dataset_digest solo
mira el nombre de cada foto).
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


def fetch(run, out_root):
    """Descarga la versión del run padre `run` en <out_root>/<dataset_name> y
    comprueba la huella. Devuelve la carpeta."""
    name, digest = run.data.tags["dataset_name"], run.data.tags["dataset_digest"]
    out = Path(out_root).resolve() / name
    if out.exists() and any(out.iterdir()):
        if (out / "index.csv").exists() and dm.dataset_digest(out) == digest:
            print(f"{name}@{digest} ya está descargado en {out}", flush=True)
            return out
        raise SystemExit(f"{out} ya existe, no está vacío y no es {name}@{digest}")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando {name}@{digest} (run {run.info.run_id}) -> {out}", flush=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        local = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="dataset", dst_path=tmp)
        shutil.move(local, out)
    mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="images", dst_path=str(out))
    rewrite_sources(out)
    got = dm.dataset_digest(out)
    if got != digest:
        raise SystemExit(f"huella {got} != {digest}: la descarga no coincide con la versión subida")
    print(f"huella {got}: coincide", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="p.ej. llibres_dataset_cvc_2_L")
    ap.add_argument("--out", required=True)
    ap.add_argument("--digest", default=None, help="versión concreta (etiqueta dataset_digest)")
    a = ap.parse_args()
    dm.setup()
    run = dm.find_dataset_run(MlflowClient(), a.name, a.digest)
    if run is None:
        raise SystemExit(f"No hay ninguna versión de {a.name}{'@' + a.digest if a.digest else ''} "
                         f"en {dm.experiment_name(dm.side_of(a.name))}")
    print(f"Listo: --dataset {fetch(run, a.out)}")


if __name__ == "__main__":
    main()
