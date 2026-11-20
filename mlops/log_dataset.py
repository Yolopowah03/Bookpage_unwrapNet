"""Sube a MLflow (experimento dewarp_net_datasets) la versión actual de uno o varios
datasets: la carpeta procesada (dataset/) y las fotos originales (images/).
Si ya hay un run con la misma huella, no sube nada y devuelve ese.

  python mlops/log_dataset.py data/llibres_dataset_cvc_2_L data/llibres_dataset_cvc_2_R

train_tracked.py lo hace solo al entrenar; esto sirve para subir un dataset
nuevo (p.ej. después de make_dataset.py / make_splits.py) antes de usarlo.
"""
import argparse

from mlflow import MlflowClient  # type: ignore

import dn_mlflow as dm  # type: ignore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", help="carpetas de dataset terminadas en _L o _R")
    a = ap.parse_args()
    dm.setup()
    client = MlflowClient()
    for p in a.datasets:
        ds = (dm.ROOT / p).resolve()
        rid = dm.ensure_dataset_run(ds, client)
        print(f"{ds.name}@{dm.dataset_digest(ds)} ({dm.side_of(ds)}) -> run {rid}")


if __name__ == "__main__":
    main()
