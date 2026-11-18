"""Ejecuta export_onnx.py SIN modificarlo y guarda el ONNX como modelo MLflow.

  python mlops/export_tracked.py runs/cvc2_mlflow/best.pt --register
"""
import argparse
import json
from pathlib import Path

import mlflow # type: ignore
import onnx # type: ignore

import dn_mlflow as dm # type: ignore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--register", action="store_true", help=f"crea una versión nueva de '{dm.MODEL_NAME}'")
    a = ap.parse_args()
    ckpt = (dm.ROOT / a.ckpt).resolve()

    dm.setup()
    run_id = dm.load_run_id(ckpt.parent)
    rc = dm.run_script("export_onnx.py", [str(ckpt), "--opset", str(a.opset)])
    if rc != 0:
        raise SystemExit(rc)

    onnx_path = ckpt.parent / "dewarp_net.onnx"
    info = json.loads(onnx_path.with_suffix(".json").read_text())
    cfg = json.loads((ckpt.parent / "config.json").read_text())
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(dm.numeric(info["check"], prefix="onnx/"))     # diferencia ONNX vs PyTorch
        mlflow.log_artifact(str(onnx_path.with_suffix(".json")), artifact_path="onnx")
        mi = mlflow.onnx.log_model(onnx.load(str(onnx_path)), name="model_onnx",
                                   signature=dm.tensor_signature(cfg),
                                   pip_requirements=["onnx==1.17.0", "onnxruntime==1.23.2", "numpy==2.2.6"],
                                   registered_model_name=dm.MODEL_NAME if a.register else None)
    print(mi.model_uri)


if __name__ == "__main__":
    main()
