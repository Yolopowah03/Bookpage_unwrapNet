import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import mlflow # type: ignore

ROOT = Path(__file__).resolve().parents[1]                     # .../dewarp_net
RUNS_DIR = ROOT / "runs"
MODEL_NAME = "dewarp_net"
LONG_KEYS = ("train_names", "val_names")                       # demasiado largas para un param
CODE = [ROOT / f for f in ("model.py", "bspline.py", "common.py", "data.py", "export_onnx.py")]
TORCH_REQS = ["torch==2.5.1", "torchvision==0.20.1", "numpy==2.2.6", "scipy==1.15.3",
              "pandas==2.3.1", "opencv-python-headless==5.1.0.95"]

def setup():
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise SystemExit("Falta MLFLOW_TRACKING_URI (p.ej. http://mlflow:5000)")
    return mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "dewarp_net"))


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
    return ROOT / cfg["dataset"]          # absoluto: se queda igual; relativo: respecto a dewarp_net/


def dataset_digest(ds):
    """Huella del dataset: cambia si añades fotos, rechazos o rehaces los splits."""
    h = hashlib.sha256()
    for f in ("index.csv", "splits.json", "rejected.txt"):
        if (ds / f).exists():
            h.update(f.encode() + (ds / f).read_bytes())
    return h.hexdigest()[:12]


def log_config(cfg):
    mlflow.log_params({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                       for k, v in cfg.items() if k not in LONG_KEYS})
    mlflow.log_dict({k: cfg.get(k, []) for k in LONG_KEYS}, "splits_used.json")
    ds = dataset_dir(cfg)
    mlflow.set_tags({"dataset_name": ds.name, "dataset_digest": dataset_digest(ds),
                     "n_train": len(cfg.get("train_names", [])), "n_val": len(cfg.get("val_names", []))})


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
    """Ejecuta un script ORIGINAL de dewarp_net tal cual."""
    return subprocess.call([sys.executable, str(ROOT / script), *args], cwd=ROOT)


def tensor_signature(cfg):
    """Contrato de entrada/salida, el mismo que documenta export_onnx.py."""
    import numpy as np
    from mlflow.models import ModelSignature # type: ignore
    from mlflow.types.schema import Schema, TensorSpec # type: ignore
    h, w = cfg["input_size"]
    kh, kw = cfg["ctrl_grid"]
    f32 = np.dtype(np.float32)
    return ModelSignature(inputs=Schema([TensorSpec(f32, (-1, 3, h, w), "image")]),
                          outputs=Schema([TensorSpec(f32, (-1, 2, kh, kw), "ctrl"),
                                          TensorSpec(f32, (-1, 2), "log_size")]))


def log_torch_model(ckpt_path):
    """best.pt como modelo MLflow PyTorch (formato pt2), con la normalización dentro (como el ONNX)."""
    import torch # type: ignore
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