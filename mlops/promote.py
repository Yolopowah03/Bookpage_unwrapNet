"""Pone un alias (@champion por defecto) a una versión de bookpage_unwrapNet_L o bookpage_unwrapNet_R, solo si mejora.

  python mlops/promote.py --side L                      # la mejor versión según test/epe_refined
  python mlops/promote.py --side R --metric val/epe_refined
  python mlops/promote.py --side L --version 4 --force

Ojo: si las versiones se entrenaron con versiones de dataset distintas, su split
test puede no ser el mismo y la comparación es orientativa.
"""
import argparse
import math

from mlflow import MlflowClient  # type: ignore
from mlflow.exceptions import MlflowException  # type: ignore

import dn_mlflow as dm  # type: ignore


def metric_of(client, mv, key):
    return client.get_run(mv.run_id).data.metrics.get(key, math.inf)


def promote_if_better(side, version=None, metric="test/epe_refined", alias="champion", force=False, client=None):
    """Mueve `alias` a `version` (o a la mejor según `metric`, menor es mejor) si
    mejora a la versión que lo tiene ahora. Devuelve True si lo ha movido."""
    client = client or MlflowClient()
    name = dm.model_name(side)
    versions = client.search_model_versions(f"name='{name}'")
    if not versions:
        raise SystemExit(f"{name} no tiene versiones: usa export_tracked.py --register")
    cand = (client.get_model_version(name, str(version)) if version
            else min(versions, key=lambda v: metric_of(client, v, metric)))
    new = metric_of(client, cand, metric)
    try:
        cur = client.get_model_version_by_alias(name, alias)
        old = metric_of(client, cur, metric)
    except MlflowException:
        cur, old = None, math.inf
    print(f"{name}: candidata v{cand.version} {metric}={new:.2f} | @{alias} actual "
          f"{'v' + cur.version if cur else '-'} ({old:.2f})", flush=True)
    if cur is not None and cur.version == cand.version:
        print(f"v{cand.version} ya es @{alias}")
        return False
    if not new < old and not force:
        print(f"no mejora: @{alias} se queda en {'v' + cur.version if cur else '-'}")
        return False
    client.set_registered_model_alias(name, alias, cand.version)
    print(f"{name}@{alias} -> v{cand.version}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=dm.SIDES, help="L = páginas izquierdas, R = derechas")
    ap.add_argument("--version", default=None)
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--metric", default="test/epe_refined", help="menor es mejor")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    dm.setup()
    promote_if_better(a.side, a.version, a.metric, a.alias, a.force)


if __name__ == "__main__":
    main()
