"""Pone un alias (@champion por defecto) a una versión de dewarp_net_L o dewarp_net_R, solo si mejora.

  python mlops/promote.py --side L
  python mlops/promote.py --side R --metric val/epe_refined
  python mlops/promote.py --side L --version 4 --force
"""
import argparse
import math

from mlflow import MlflowClient  # type: ignore
from mlflow.exceptions import MlflowException  # type: ignore

import dn_mlflow as dm  # type: ignore


def metric_of(client, mv, key):
    return client.get_run(mv.run_id).data.metrics.get(key, math.inf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=dm.SIDES, help="L = páginas izquierdas, R = derechas")
    ap.add_argument("--version", default=None)
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--metric", default="test/epe_refined", help="menor es mejor")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    dm.setup()
    name = dm.model_name(a.side)
    c = MlflowClient()
    versions = c.search_model_versions(f"name='{name}'")
    if not versions:
        raise SystemExit(f"{name} no tiene versiones: usa export_tracked.py --register")
    cand = (c.get_model_version(name, a.version) if a.version
            else min(versions, key=lambda v: metric_of(c, v, a.metric)))
    new = metric_of(c, cand, a.metric)
    try:
        cur = c.get_model_version_by_alias(name, a.alias)
        old = metric_of(c, cur, a.metric)
    except MlflowException:
        cur, old = None, math.inf
    print(f"{name}: candidata v{cand.version}: {a.metric}={new:.2f} | @{a.alias} actual: "
          f"{'v' + cur.version if cur else '-'} ({old:.2f})")
    if not new < old and not a.force:
        raise SystemExit("no mejora: no se cambia el alias")
    c.set_registered_model_alias(name, a.alias, cand.version)
    print(f"{name}@{a.alias} -> v{cand.version}")


if __name__ == "__main__":
    main()
