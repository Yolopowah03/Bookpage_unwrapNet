"""Sube a MLflow la versión actual de uno o varios datasets, cada uno al
experimento de su lado (bookpage_unwrapNet_L / bookpage_unwrapNet_R): un run padre con la
carpeta procesada (dataset/) y las fotos originales (images/), más su copia en
la pestaña Datasets. Si ya hay una versión con la misma huella, no sube nada.

  python mlops/upload_dataset.py data/llibres_dataset_cvc_2_L [data/llibres_dataset_cvc_2_R ...]

Desde otra máquina: pip install mlflow-skinny==3.18.0 pandas, túnel
ssh -L 5000:127.0.0.1:5000 <usuario>@<servidor> y MLFLOW_TRACKING_URI=http://localhost:5000.
Las fotos de la columna `source` de index.csv tienen que existir en esa máquina.
"""
import argparse
from pathlib import Path

from mlflow import MlflowClient  # type: ignore

import dn_mlflow as dm  # type: ignore


def upload(paths):
    dm.setup()
    client = MlflowClient()
    out = []
    for p in paths:
        ds = (Path.cwd() / p).resolve()
        rid = dm.ensure_dataset_run(ds, client)
        out.append(rid)
        print(f"{ds.name}@{dm.dataset_digest(ds)} -> {dm.experiment_name(dm.side_of(ds))}, run {rid}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="carpetas de dataset terminadas en _L o _R")
    upload(ap.parse_args().datasets)


if __name__ == "__main__":
    main()
