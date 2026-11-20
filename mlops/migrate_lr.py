"""Migración única del experimento 'dewarp_net' (todo mezclado) al esquema L / R.

  python mlops/migrate_lr.py                       # simulación de la fase A: no cambia nada
  python mlops/migrate_lr.py --apply               # fase A
  python mlops/migrate_lr.py --delete-old          # simulación de la fase B
  python mlops/migrate_lr.py --delete-old --apply  # fase B

Fase A (no borra nada; idempotente: lo ya copiado lleva la etiqueta migrated_to):
  1. sube a dewarp_net_datasets los datasets _L / _R que usan los runs
  2. copia cada run L / R a dewarp_net_L / dewarp_net_R: parámetros, etiquetas,
     historial completo de métricas (también system/*), artefactos, enlace al
     dataset y el modelo PyTorch (pt2) desde runs/<name>/best.pt; actualiza
     runs/<name>/mlflow_run_id.txt
  3. registra el ONNX de cvc2_L_mlflow / cvc2_R_mlflow en dewarp_net_L / dewarp_net_R
     con el alias @champion
Fase B (solo después de revisar la fase A en la UI): borra el modelo registrado
'dewarp_net', sus logged models y el experimento 'dewarp_net' con todos sus runs
(también los de datasets mixtos), e imprime el `mlflow gc` que los purga del disco.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import mlflow  # type: ignore
from mlflow import MlflowClient  # type: ignore
from mlflow.entities import Metric, Param  # type: ignore
from mlflow.exceptions import MlflowException  # type: ignore

import dn_mlflow as dm  # type: ignore

OLD_EXPERIMENT = "dewarp_net"
OLD_MODEL = "dewarp_net"
CHAMPIONS = {"L": "cvc2_L_mlflow", "R": "cvc2_R_mlflow"}     # v1 / v2 del 'dewarp_net' antiguo
SKIP_TAGS = {"mlflow.runName", "mlflow.log-model.history"}


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def old_runs(client, exp):
    runs = client.search_runs([exp.experiment_id], max_results=1000, order_by=["attributes.start_time ASC"])
    return [(r, dm.side_of(r.data.tags.get("dataset_name", ""), strict=False)) for r in runs]


def has_alias(client, model, alias="champion"):
    try:
        return client.get_model_version_by_alias(model, alias)
    except MlflowException:
        return None


def clone(client, run, side, apply):
    name = run.info.run_name
    ds = dm.DATA_DIR / run.data.tags["dataset_name"]
    run_dir = dm.RUNS_DIR / name
    has_ckpt = (run_dir / "best.pt").exists()
    print(f"  copiar {name} [{run.info.status}] -> {dm.experiment_name(side)}; dataset {ds.name}; "
          f"modelo pt2: {'sí' if has_ckpt else 'no (no hay runs/' + name + '/best.pt)'}")
    if not apply:
        return None
    if not ds.exists():
        raise SystemExit(f"no existe {ds}")
    exp_id = dm.experiment_id(client, dm.experiment_name(side))
    tags = {k: v for k, v in run.data.tags.items() if k not in SKIP_TAGS}
    tags.update({"migrated_from": run.info.run_id, "dataset_linked_late": "true", "page_side": side})
    rid = client.create_run(exp_id, start_time=run.info.start_time, tags=tags, run_name=name).info.run_id
    try:
        params = [Param(k, v) for k, v in run.data.params.items()]
        for p in chunks(params, 100):
            client.log_batch(rid, params=p)
        metrics = [Metric(m.key, m.value, m.timestamp, m.step)
                   for k in run.data.metrics for m in client.get_metric_history(run.info.run_id, k)]
        for m in chunks(metrics, 1000):
            client.log_batch(rid, metrics=m)
        with tempfile.TemporaryDirectory() as tmp:
            local = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, dst_path=tmp)
            if any(Path(local).iterdir()):
                client.log_artifacts(rid, local)
        dm.link_dataset(rid, ds, client)
        if has_ckpt:
            with mlflow.start_run(run_id=rid):
                dm.log_torch_model(run_dir / "best.pt")
    except BaseException:
        client.set_terminated(rid, "FAILED")
        raise
    client.set_terminated(rid, status=run.info.status, end_time=run.info.end_time)
    client.set_tag(run.info.run_id, "migrated_to", rid)
    if run_dir.exists():
        dm.save_run_id(run_dir, rid)
    print(f"    -> {rid} ({len(params)} parámetros, {len(metrics)} valores de métricas)", flush=True)
    return rid


def register(client, side, apply):
    run_name, model = CHAMPIONS[side], dm.model_name(side)
    cur = has_alias(client, model)
    if cur:
        print(f"  {model}@champion ya existe (v{cur.version}), no se toca")
        return
    print(f"  registrar el ONNX de {run_name} en {model} y ponerle @champion")
    if not apply:
        return
    rc = subprocess.call([sys.executable, str(Path(__file__).with_name("export_tracked.py")),
                          f"runs/{run_name}/best.pt", "--register"], cwd=dm.ROOT)
    if rc != 0:
        raise SystemExit(rc)
    v = max(client.search_model_versions(f"name='{model}'"), key=lambda v: int(v.version))
    client.set_registered_model_alias(model, "champion", v.version)
    print(f"    {model}@champion -> v{v.version}")


def phase_a(client, exp, apply):
    runs = old_runs(client, exp)
    print("Fase A" + ("" if apply else " (simulación)"))
    print("1) datasets")
    for name in sorted({r.data.tags["dataset_name"] for r, s in runs if s}):
        ds = dm.DATA_DIR / name
        digest = dm.dataset_digest(ds)
        found = dm.find_dataset_run(client, name, digest)
        print(f"  {name}@{digest}: {'ya está en MLflow' if found else 'se sube (dataset/ + images/)'}")
        if apply and not found:
            dm.ensure_dataset_run(ds, client)
    print("2) runs")
    for r, side in runs:
        if side is None:
            print(f"  {r.info.run_name}: dataset sin _L/_R, se borrará en la fase B")
        elif "migrated_to" in r.data.tags:
            print(f"  {r.info.run_name}: ya copiado ({r.data.tags['migrated_to']})")
        else:
            clone(client, r, side, apply)
    print("3) modelos")
    for side in dm.SIDES:
        register(client, side, apply)
    if not apply:
        print("\nNada cambiado. Para ejecutarlo: python mlops/migrate_lr.py --apply")


def all_pages(fn, **kw):
    out, token = [], None
    while True:
        page = fn(page_token=token, **kw)
        out += list(page)
        token = page.token
        if not token:
            return out


def phase_b(client, exp, apply):
    runs = old_runs(client, exp)
    pending = [r.info.run_name for r, s in runs if s and "migrated_to" not in r.data.tags]
    if pending:
        raise SystemExit(f"Antes ejecuta la fase A: faltan por copiar {pending}")
    missing = [dm.model_name(s) for s in dm.SIDES if not has_alias(client, dm.model_name(s))]
    if missing:
        raise SystemExit(f"Antes ejecuta la fase A: sin @champion en {missing}")
    logged = all_pages(client.search_logged_models, experiment_ids=[exp.experiment_id])
    try:
        old_model = client.get_registered_model(OLD_MODEL)
    except MlflowException:
        old_model = None
    print("Fase B" + ("" if apply else " (simulación)"))
    if old_model:
        print(f"  borrar el modelo registrado '{OLD_MODEL}' y sus versiones")
    print(f"  borrar {len(logged)} logged models del experimento '{OLD_EXPERIMENT}'")
    print(f"  borrar el experimento '{OLD_EXPERIMENT}' (id {exp.experiment_id}) con sus {len(runs)} runs:")
    for r, s in runs:
        print(f"    {r.info.run_name}" + (f"  (copiado a {dm.experiment_name(s)})" if s else "  (mixto)"))
    if not apply:
        print("\nNada cambiado. Para ejecutarlo: python mlops/migrate_lr.py --delete-old --apply")
        return
    if old_model:
        client.delete_registered_model(OLD_MODEL)
    for m in logged:
        client.delete_logged_model(m.model_id)
    client.delete_experiment(exp.experiment_id)
    ids = ",".join(m.model_id for m in logged)
    print("\nHecho (borrado lógico). Para liberar el disco, en el host:")
    print("  docker exec -e MLFLOW_TRACKING_URI=http://localhost:5000 mlflow mlflow gc "
          f"--backend-store-uri sqlite:////mlflow/mlflow.db --experiment-ids {exp.experiment_id}"
          + (f" --logged-model-ids {ids}" if ids else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="hacer los cambios (sin esto, solo se muestran)")
    ap.add_argument("--delete-old", action="store_true", help="fase B: borrar el esquema antiguo")
    a = ap.parse_args()
    dm.setup()
    client = MlflowClient()
    exp = client.get_experiment_by_name(OLD_EXPERIMENT)
    if exp is None or exp.lifecycle_stage == "deleted":
        raise SystemExit(f"No hay experimento '{OLD_EXPERIMENT}' activo: nada que migrar")
    (phase_b if a.delete_old else phase_a)(client, exp, a.apply)


if __name__ == "__main__":
    main()
