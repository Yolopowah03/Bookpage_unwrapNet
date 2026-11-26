"""Ejecuta export_onnx.py SIN modificarlo y guarda el ONNX como modelo MLflow.

  python mlops/export_tracked.py runs/cvc2_L_mlflow/best.pt --register

Con --register crea una versión nueva del modelo de su lado: bookpage_unwrapNet_L o bookpage_unwrapNet_R.
"""
import argparse
import json

import mlflow  # type: ignore
import onnx  # type: ignore
from mlflow import MlflowClient  # type: ignore

import dn_mlflow as dm  # type: ignore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--register", action="store_true", help="crea una versión nueva de bookpage_unwrapNet_L / bookpage_unwrapNet_R")
    a = ap.parse_args()
    ckpt = (dm.ROOT / a.ckpt).resolve()

    side = dm.side_of_run_dir(ckpt.parent)
    dm.setup(side)
    run_id = dm.load_run_id(ckpt.parent)
    rc = dm.run_script("export_onnx.py", [str(ckpt), "--opset", str(a.opset)])
    if rc != 0:
        raise SystemExit(rc)

    onnx_path = ckpt.parent / "bookpage_unwrapNet.onnx"
    info = json.loads(onnx_path.with_suffix(".json").read_text())
    cfg = json.loads((ckpt.parent / "config.json").read_text())
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(dm.numeric(info["check"], prefix="onnx/"))     # diferencia ONNX vs PyTorch
        mlflow.log_artifact(str(onnx_path.with_suffix(".json")), artifact_path="onnx")
        mi = mlflow.onnx.log_model(onnx.load(str(onnx_path)), name="model_onnx",
                                   signature=dm.tensor_signature(cfg),
                                   pip_requirements=["onnx==1.17.0", "onnxruntime==1.23.2", "numpy==2.2.6"],
                                   registered_model_name=dm.model_name(side) if a.register else None)
    print(mi.model_uri)
    if a.register:
        print(f"registrado en {dm.model_name(side)} v{mi.registered_model_version}")
        parent = MlflowClient().get_run(run_id).data.tags.get("dataset_run_id")
        if parent:   # la versión de dataset anota qué modelos salieron de ella
            dm.add_model_version(parent, side, mi.registered_model_version)
    return mi


if __name__ == "__main__":
    main()
