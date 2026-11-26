"""Utilidades MLflow para bookpage_unwrapNet. No importa train.py: solo lee lo que escribe.

Todo se separa por lado de página, que se deduce del sufijo del dataset
(llibres_dataset_cvc_2_L -> L, ..._R -> R). Solo hay dos experimentos:

  bookpage_unwrapNet_L / bookpage_unwrapNet_R
    <dataset>@<huella>          run padre (run_type=dataset): una versión del
    │                           dataset, con dataset/ e images/ como artefactos
    ├── <entrenamiento>         runs hijos (run_type=training): métricas,
    └── <entrenamiento>         evaluación y modelos
  pestaña Datasets              copia de cada versión (una fila por foto)
  modelos registrados           bookpage_unwrapNet_L, bookpage_unwrapNet_R, cada uno con su @champion
"""
import csv
import functools
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import mlflow  # type: ignore
from mlflow import MlflowClient  # type: ignore

ROOT = Path(__file__).resolve().parents[1]                     # .../bookpage_unwrapNet
RUNS_DIR = ROOT / "runs"
DATA_DIR = ROOT / "data"
SIDES = ("L", "R")
RUN_TYPE = "run_type"                                          # etiqueta: "dataset" o "training"
LONG_KEYS = ("train_names", "val_names")                       # demasiado largas para un param
CODE = [ROOT / f for f in ("model.py", "bspline.py", "common.py", "data.py", "export_onnx.py")]
TORCH_REQS = ["torch==2.5.1", "torchvision==0.20.1", "numpy==2.2.6", "scipy==1.15.3",
              "pandas==2.3.1", "opencv-python-headless==5.1.0.95"]
# carpetas del dataset que entran en la huella; previews/, teacher/ y test/ se derivan de ellas
DIGEST_DIRS = ("inputs", "labels", "meta")
DIGEST_FILES = ("index.csv", "splits.json", "rejected.txt")


# ---------------------------------------------------------------- lado L / R

def side_of(dataset, strict=True):
    """'L' o 'R' según el sufijo del nombre del dataset."""
    m = re.search(r"_([LR])$", Path(str(dataset)).name)
    if m:
        return m.group(1)
    if strict:
        raise SystemExit(f"El dataset '{Path(str(dataset)).name}' no termina en _L ni en _R: "
                         "solo se siguen en MLflow los datasets de páginas izquierdas (L) o derechas (R)")
    return None


def side_of_run_dir(run_dir):
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    return side_of(cfg["dataset"])


def experiment_name(side):
    return f"bookpage_unwrapNet_{side}"


def model_name(side):
    return f"bookpage_unwrapNet_{side}"


def setup(side=None):
    """Comprueba el servidor y activa el experimento del lado (si se da)."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise SystemExit("Falta MLFLOW_TRACKING_URI (p.ej. http://mlflow:5000)")
    return mlflow.set_experiment(experiment_name(side)) if side else None


def experiment_id(client, name):
    """Id del experimento `name`, creándolo si no existe (sin tocar el experimento activo)."""
    exp = client.get_experiment_by_name(name)
    return exp.experiment_id if exp else client.create_experiment(name)


# ---------------------------------------------------------------- utilidades

def git_tags():
    """Commit y si había cambios sin commitear (MLflow solo guarda el hash)."""
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            return ""
    commit = git("rev-parse", "HEAD") or os.environ.get("GIT_COMMIT", "")
    return {"git_commit": commit, "git_dirty": str(bool(git("status", "--porcelain")))} if commit else {}


def dataset_dir(cfg):
    return ROOT / cfg["dataset"]          # absoluto: se queda igual; relativo: respecto a bookpage_unwrapNet/


def numeric(d, prefix=""):
    """Solo números finitos (sin bool ni NaN) → métricas."""
    return {prefix + k: float(v) for k, v in d.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
            and v == v and abs(v) != float("inf")}


def save_run_id(run_dir, run_id):
    (Path(run_dir) / "mlflow_run_id.txt").write_text(run_id + "\n")


def load_run_id(run_dir):
    f = Path(run_dir) / "mlflow_run_id.txt"
    if not f.exists():
        raise SystemExit(f"No existe {f}: entrena con mlops/train_tracked.py o pasa mlops/backfill.py")
    return f.read_text().strip()


def run_script(script, args):
    """Ejecuta un script ORIGINAL de bookpage_unwrapNet tal cual."""
    return subprocess.call([sys.executable, str(ROOT / script), *args], cwd=ROOT)


# ---------------------------------------------------------------- datasets

def read_index(ds):
    with open(Path(ds) / "index.csv", newline="") as f:
        return list(csv.DictReader(f))


def source_images(ds):
    """Fotos originales del dataset (columna `source` de index.csv), sin repetir.
    Las de filas válidas (status ok) siempre; las de filas fallidas solo si el
    fichero existe (make_dataset.py puede dejar filas 'unreadable image' cuyo
    source ni siquiera es una foto)."""
    paths = list(dict.fromkeys(Path(r["source"]) for r in read_index(ds)
                               if r.get("source") and (r.get("status") == "ok" or Path(r["source"]).is_file())))
    names = [p.name for p in paths]
    if len(set(names)) != len(names):
        raise SystemExit(f"{ds}: hay fotos con el mismo nombre en carpetas distintas")
    return paths


@functools.lru_cache(maxsize=None)
def _digest(ds_resolved):
    """Huella del CONTENIDO del dataset y de sus fotos. Las rutas de las fotos
    (`source`) entran solo por su nombre, así que una copia descargada con
    fetch_dataset.py (rutas reescritas) tiene la misma huella."""
    ds = Path(ds_resolved)
    h = hashlib.sha256()

    def add(tag, data):
        h.update(tag.encode() + b"\0" + data + b"\0")

    rows = read_index(ds)
    for r in rows:
        r["source"] = Path(r.get("source") or "").name
    add("index.csv", json.dumps(rows, sort_keys=True).encode())
    for f in DIGEST_FILES[1:]:
        if (ds / f).exists():
            add(f, (ds / f).read_bytes())
    for d in DIGEST_DIRS:
        for p in sorted((ds / d).rglob("*")):
            if not p.is_file():
                continue
            data = p.read_bytes()
            if d == "meta" and p.suffix == ".json":
                meta = json.loads(data)
                meta["source"] = Path(meta.get("source") or "").name
                data = json.dumps(meta, sort_keys=True).encode()
            add(str(p.relative_to(ds)), data)
    for p in sorted(source_images(ds), key=lambda p: p.name):
        add("images/" + p.name, p.read_bytes() if p.exists() else b"missing")
    return h.hexdigest()[:12]


def dataset_digest(ds):
    return _digest(str(Path(ds).resolve()))


def dataset_entity(ds):
    """El dataset como entidad de MLflow (lo que muestra la columna Datasets)."""
    import pandas as pd # type: ignore
    import mlflow.data  # type: ignore
    ds = Path(ds)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = mlflow.data.from_pandas(pd.read_csv(ds / "index.csv"), source=str(ds.resolve()),
                                    name=ds.name, digest=dataset_digest(ds))
        return d._to_mlflow_entity()


def _log_input(client, run_id, ds, context):
    from mlflow.entities import DatasetInput, InputTag  # type: ignore
    from mlflow.utils.mlflow_tags import MLFLOW_DATASET_CONTEXT  # type: ignore
    client.log_inputs(run_id, [DatasetInput(dataset_entity(ds), [InputTag(MLFLOW_DATASET_CONTEXT, context)])])


def _side_experiment(client, side):
    return client.get_experiment_by_name(experiment_name(side))


def latest_dataset(client, side, name=None, digest=None):
    """Run padre de una versión de dataset del lado `side`: la más reciente, o la
    de `name` (y `digest`) si se dan. None si no hay ninguna."""
    if name and side_of(name) != side:
        raise SystemExit(f"{name} no es un dataset del lado {side}")
    exp = _side_experiment(client, side)
    if exp is None:
        return None
    flt = f"tags.{RUN_TYPE} = 'dataset' and attributes.status = 'FINISHED'"
    if name:
        flt += f" and tags.dataset_name = '{name}'"
    if digest:
        flt += f" and tags.dataset_digest = '{digest}'"
    runs = client.search_runs([exp.experiment_id], flt, order_by=["attributes.start_time DESC"], max_results=1)
    return runs[0] if runs else None


def find_dataset_run(client, name, digest=None):
    return latest_dataset(client, side_of(name), name, digest)


def _upload_dataset_files(client, rid, ds, images):
    """dataset/ = la carpeta procesada (sin una images/ de una copia descargada),
    images/ = las fotos originales."""
    for p in sorted(ds.iterdir()):
        if p.name == "images":
            continue
        if p.is_dir():
            client.log_artifacts(rid, str(p), artifact_path=f"dataset/{p.name}")
        else:
            client.log_artifact(rid, str(p), artifact_path="dataset")
    for p in images:
        client.log_artifact(rid, str(p), artifact_path="images")


def ensure_dataset_run(ds, client=None, verbose=True):
    """Run padre de la versión del dataset en bookpage_unwrapNet_L / bookpage_unwrapNet_R: lo
    reutiliza si ya hay uno con la misma huella; si no, lo crea, sube la carpeta
    (dataset/) y las fotos (images/) y hace la copia en la pestaña Datasets."""
    client = client or MlflowClient()
    ds = Path(ds).resolve()
    if not (ds / "index.csv").exists():
        raise SystemExit(f"{ds} no es un dataset (no tiene index.csv)")
    side = side_of(ds)
    digest = dataset_digest(ds)
    found = find_dataset_run(client, ds.name, digest)
    if found:
        if verbose:
            print(f"{ds.name}@{digest} ya está en {experiment_name(side)} (run {found.info.run_id})", flush=True)
        return found.info.run_id

    rows = read_index(ds)
    splits = json.loads((ds / "splits.json").read_text()) if (ds / "splits.json").exists() else {}
    images = source_images(ds)
    missing = [str(p) for p in images if not p.exists()]
    if missing:
        raise SystemExit(f"{ds.name}: faltan {len(missing)} fotos originales, p.ej. {missing[0]}")
    tags = {RUN_TYPE: "dataset", "page_side": side, "dataset_name": ds.name, "dataset_digest": digest,
            "dataset_path": str(ds), "image_dir": ",".join(sorted({str(p.parent) for p in images}))}
    run = client.create_run(experiment_id(client, experiment_name(side)), run_name=f"{ds.name}@{digest}", tags=tags)
    rid = run.info.run_id
    if verbose:
        print(f"Subiendo {ds.name}@{digest} ({len(images)} fotos) a {experiment_name(side)} -> run {rid}", flush=True)
    try:
        params = {"n_photos": len(rows), "n_ok": sum(r.get("status") == "ok" for r in rows),
                  "n_images": len(images), "test_frac": splits.get("rule", {}).get("test_frac", 0)}
        params.update({f"n_{k}": len(v) for k, v in splits.items() if isinstance(v, list)})
        for k, v in params.items():
            client.log_param(rid, k, v)
        _upload_dataset_files(client, rid, ds, images)
        _log_input(client, rid, ds, "dataset")
    except BaseException:
        client.set_terminated(rid, "FAILED")     # un run a medias nunca se reutiliza
        raise
    client.set_terminated(rid)
    mirror_eval_dataset(ds, rid, client)
    return rid


def mirror_eval_dataset(ds, parent_run_id, client=None):
    """Copia de la versión en la pestaña Datasets del experimento (un 'evaluation
    dataset' de MLflow, con una fila por foto). Es solo una vista: si falla se
    avisa y se sigue. Devuelve su dataset_id."""
    client = client or MlflowClient()
    ds = Path(ds)
    try:
        import mlflow.genai.datasets as gd  # type: ignore
        side, digest = side_of(ds), dataset_digest(ds)
        name = f"{ds.name}@{digest}"
        exp_id = experiment_id(client, experiment_name(side))
        found = gd.search_datasets(experiment_ids=[exp_id], filter_string=f"name = '{name}'")
        if found:
            eid = found[0].dataset_id
        else:
            splits = json.loads((ds / "splits.json").read_text()) if (ds / "splits.json").exists() else {}
            split_of = {n: k for k, v in splits.items() if isinstance(v, list) for n in v}
            uploaded = {p.name for p in source_images(ds)}
            records = []
            for r in read_index(ds):
                img = Path(r.get("source") or "").name
                inputs = {"photo": r["name"]}
                if img in uploaded:
                    inputs["image"] = f"runs:/{parent_run_id}/images/{img}"
                records.append({"inputs": inputs, "expectations": {
                    "split": split_of.get(r["name"], "-"), "status": r.get("status", ""),
                    "reason": r.get("reason", ""), "group": r.get("group", ""),
                    "out_w": r.get("out_w", ""), "out_h": r.get("out_h", "")}})
            e = gd.create_dataset(name=name, experiment_id=exp_id, tags={
                "page_side": side, "dataset_name": ds.name, "dataset_digest": digest,
                "dataset_run_id": parent_run_id})
            e.merge_records(records)
            eid = e.dataset_id
        client.set_tag(parent_run_id, "eval_dataset_id", eid)
        return eid
    except Exception as ex:  # noqa: BLE001
        print(f"Aviso: no se pudo crear la copia en la pestaña Datasets ({type(ex).__name__}: {ex})", flush=True)
        return None


def add_model_version(parent_run_id, side, version, client=None):
    """Anota 'bookpage_unwrapNet_<side> v<N>' en la versión de dataset con la que se entrenó
    (etiqueta model_versions del run padre y de su copia en Datasets)."""
    client = client or MlflowClient()
    label = f"{model_name(side)} v{version}"
    tags = client.get_run(parent_run_id).data.tags
    labels = [x for x in tags.get("model_versions", "").split(", ") if x]
    if label not in labels:
        labels.append(label)
    value = ", ".join(labels)
    client.set_tag(parent_run_id, "model_versions", value)
    if tags.get("eval_dataset_id"):
        try:
            import mlflow.genai.datasets as gd  # type: ignore
            gd.set_dataset_tags(tags["eval_dataset_id"], {"model_versions": value})
        except Exception as ex:  # noqa: BLE001
            print(f"Aviso: no se pudo etiquetar la copia en Datasets ({type(ex).__name__}: {ex})", flush=True)
    return value


def link_dataset(run_id, ds, client=None):
    """Enlaza un run de entrenamiento con su versión de dataset: etiquetas
    (dataset_run_id = el run padre) y entrada 'training' (columna Datasets)."""
    client = client or MlflowClient()
    ds_run = ensure_dataset_run(ds, client, verbose=False)
    for k, v in {"dataset_run_id": ds_run, "dataset_name": Path(ds).name, RUN_TYPE: "training",
                 "dataset_digest": dataset_digest(ds), "page_side": side_of(ds)}.items():
        client.set_tag(run_id, k, v)
    _log_input(client, run_id, ds, "training")
    return ds_run


def log_config(cfg):
    mlflow.log_params({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                       for k, v in cfg.items() if k not in LONG_KEYS})
    mlflow.log_dict({k: cfg.get(k, []) for k in LONG_KEYS}, "splits_used.json")
    mlflow.set_tags({"n_train": len(cfg.get("train_names", [])), "n_val": len(cfg.get("val_names", []))})
    link_dataset(mlflow.active_run().info.run_id, dataset_dir(cfg))


# ---------------------------------------------------------------- modelos

def tensor_signature(cfg):
    """Contrato de entrada/salida, el mismo que documenta export_onnx.py."""
    import numpy as np
    from mlflow.models import ModelSignature  # type: ignore
    from mlflow.types.schema import Schema, TensorSpec  # type: ignore
    h, w = cfg["input_size"]
    kh, kw = cfg["ctrl_grid"]
    f32 = np.dtype(np.float32)
    return ModelSignature(inputs=Schema([TensorSpec(f32, (-1, 3, h, w), "image")]),
                          outputs=Schema([TensorSpec(f32, (-1, 2, kh, kw), "ctrl"),
                                          TensorSpec(f32, (-1, 2), "log_size")]))


def log_torch_model(ckpt_path):
    """best.pt como modelo MLflow PyTorch (formato pt2), con la normalización dentro (como el ONNX)."""
    import torch  # type: ignore
    sys.path.insert(0, str(ROOT))
    from model import load_model
    from export_onnx import Exported
    net, cfg = load_model(ckpt_path, "cpu")
    h, w = cfg["input_size"]
    mlflow.pytorch.log_model(Exported(net).eval(), name="model",
                             signature=tensor_signature(cfg),            # pt2 exige TensorSpec explícito
                             input_example=torch.rand(1, 3, h, w).numpy(),  # y un ejemplo para trazar el grafo
                             serialization_format="pt2",
                             code_paths=[str(p) for p in CODE], pip_requirements=TORCH_REQS)
