"""Migración única: de 'dewarp_net_datasets' a versiones de dataset dentro de
dewarp_net_L / dewarp_net_R (run padre + entrenamientos como hijos).

  python mlops/migrate_datasets.py           # simulación: no cambia nada
  python mlops/migrate_datasets.py --apply

1. cada versión de dewarp_net_datasets se descarga y se vuelve a subir como run
   padre en el experimento de su lado (misma huella; más la copia en la pestaña Datasets)
2. los entrenamientos de L / R que la usaban pasan a ser hijos de ese run padre
3. cada run padre anota las versiones de modelo registradas que salieron de él
4. se borran el experimento dewarp_net_datasets, el modelo registrado antiguo
   'dewarp_net' y los logged models de los experimentos borrados, y se imprime
   el `mlflow gc` que los purga del disco
"""
import argparse
import tempfile

from mlflow import MlflowClient  # type: ignore
from mlflow.entities import ViewType  # type: ignore
from mlflow.exceptions import MlflowException  # type: ignore

import dn_mlflow as dm  # type: ignore
from fetch_dataset import fetch  # type: ignore

OLD_DATASETS_EXPERIMENT = "dewarp_net_datasets"
OLD_EXPERIMENT = "dewarp_net"          # ya borrado desde la UI, sin purgar
OLD_MODEL = "dewarp_net"


def training_runs(client, side):
    exp = client.get_experiment_by_name(dm.experiment_name(side))
    if exp is None:
        return []
    return [r for r in client.search_runs([exp.experiment_id], max_results=1000)
            if r.data.tags.get(dm.RUN_TYPE) != "dataset"]


def all_logged_models(client, exp_ids):
    out = []
    for eid in exp_ids:
        token = None
        while True:
            try:
                page = client.search_logged_models(experiment_ids=[eid], page_token=token)
            except MlflowException:
                break
            out += list(page)
            token = page.token
            if not token:
                break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    apply = ap.parse_args().apply
    dm.setup()
    client = MlflowClient()
    print("Migración" + ("" if apply else " (simulación: no se cambia nada)"))

    old = client.get_experiment_by_name(OLD_DATASETS_EXPERIMENT)
    old_runs = []
    if old is not None and old.lifecycle_stage == "active":
        old_runs = [r for r in client.search_runs([old.experiment_id], "attributes.status = 'FINISHED'")
                    if r.data.tags.get("dataset_name")]

    # 1. versiones de dataset -> runs padre en su lado
    print("1) versiones de dataset")
    new_parent = {}                                  # id antiguo -> id nuevo
    for r in old_runs:
        name, digest = r.data.tags["dataset_name"], r.data.tags["dataset_digest"]
        side = dm.side_of(name)
        found = dm.find_dataset_run(client, name, digest)
        if found:
            print(f"  {name}@{digest}: ya está en {dm.experiment_name(side)} ({found.info.run_id})")
            new_parent[r.info.run_id] = found.info.run_id
            continue
        print(f"  {name}@{digest}: {OLD_DATASETS_EXPERIMENT} -> {dm.experiment_name(side)} (run padre + pestaña Datasets)")
        if not apply:
            new_parent[r.info.run_id] = f"<nuevo padre {name}@{digest}>"
            continue
        with tempfile.TemporaryDirectory(dir=dm.ROOT) as tmp:
            ds = fetch(r, tmp)                       # misma huella que la subida original
            rid = dm.ensure_dataset_run(ds, client)
        # la ruta temporal no dice nada: se conserva la de la subida original
        for k in ("dataset_path", "image_dir"):
            if r.data.tags.get(k):
                client.set_tag(rid, k, r.data.tags[k])
        client.set_tag(rid, "migrated_from", r.info.run_id)
        new_parent[r.info.run_id] = rid

    # 2. entrenamientos -> hijos de su versión de dataset
    print("2) entrenamientos")
    for side in dm.SIDES:
        for t in training_runs(client, side):
            old_parent = t.data.tags.get("dataset_run_id")
            parent = new_parent.get(old_parent)
            if parent is None and t.data.tags.get("dataset_name"):
                p = dm.find_dataset_run(client, t.data.tags["dataset_name"], t.data.tags.get("dataset_digest"))
                parent = p.info.run_id if p else None
            if t.data.tags.get("mlflow.parentRunId") == parent and parent:
                print(f"  {t.info.run_name}: ya cuelga de {parent}")
                continue
            if parent is None:
                print(f"  {t.info.run_name}: sin versión de dataset conocida, se deja como está")
                continue
            print(f"  {t.info.run_name} ({dm.experiment_name(side)}) -> hijo de {parent}")
            if apply:
                for k, v in {"mlflow.parentRunId": parent, "dataset_run_id": parent, dm.RUN_TYPE: "training"}.items():
                    client.set_tag(t.info.run_id, k, v)

    # 3. modelos registrados -> anotados en su versión de dataset
    print("3) modelos")
    for side in dm.SIDES:
        try:
            versions = client.search_model_versions(f"name='{dm.model_name(side)}'")
        except MlflowException:
            versions = []
        for v in sorted(versions, key=lambda v: int(v.version)):
            parent = client.get_run(v.run_id).data.tags.get("dataset_run_id")
            parent = new_parent.get(parent, parent)
            print(f"  {dm.model_name(side)} v{v.version} -> versión de dataset {parent}")
            if apply and parent:
                dm.add_model_version(parent, side, v.version, client)

    # 4. borrar lo antiguo
    print("4) borrar lo antiguo")
    exps = {e.name: e for e in client.search_experiments(view_type=ViewType.ALL)}
    gc_ids = [exps[n].experiment_id for n in (OLD_EXPERIMENT, OLD_DATASETS_EXPERIMENT) if n in exps]
    logged = all_logged_models(client, gc_ids)
    try:
        client.get_registered_model(OLD_MODEL)
        print(f"  modelo registrado '{OLD_MODEL}'")
        has_old_model = True
    except MlflowException:
        has_old_model = False
    if old is not None and old.lifecycle_stage == "active":
        print(f"  experimento '{OLD_DATASETS_EXPERIMENT}' (id {old.experiment_id}) con {len(old_runs)} runs")
    print(f"  {len(logged)} logged models de los experimentos {gc_ids}")
    if apply:
        if has_old_model:
            client.delete_registered_model(OLD_MODEL)
        for m in logged:
            try:
                client.delete_logged_model(m.model_id)
            except MlflowException as ex:          # ya borrado: gc lo purga igual
                print(f"  (logged model {m.model_id}: {ex.message[:80]})")
        if old is not None and old.lifecycle_stage == "active":
            client.delete_experiment(old.experiment_id)
        ids = ",".join(m.model_id for m in logged)
        print("\nHecho. Para liberar el disco, en el host:")
        print("  docker exec -e MLFLOW_TRACKING_URI=http://localhost:5000 mlflow mlflow gc "
              f"--backend-store-uri sqlite:////mlflow/mlflow.db --experiment-ids {','.join(gc_ids)}"
              + (f" --logged-model-ids {ids}" if ids else ""))
    else:
        print("\nNada cambiado. Para ejecutarlo: python mlops/migrate_datasets.py --apply")


if __name__ == "__main__":
    main()
