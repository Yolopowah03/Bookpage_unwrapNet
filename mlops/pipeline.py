"""Entrada de la imagen Docker (también se puede usar fuera de ella).

  pipeline.py upload <carpeta_dataset> [...]          sube versiones de dataset a bookpage_unwrapNet_L / _R
  pipeline.py fetch <nombre>[@huella] --out <dir>     descarga una versión
  pipeline.py run --side L --name cvc2_L_v3 [--dataset llibres_dataset_cvc_2_L[@huella]]
                  [--no-sheets] [--no-register] [--no-promote] [--data-dir DIR] [-- <args de train.py>]

`run` hace, parando en el primer error:
  1. descarga de MLflow la versión del dataset (sin --dataset, la más reciente del lado)
  2. train_tracked.py   entrenamiento, como run hijo de esa versión en bookpage_unwrapNet_<side>
  3. eval_tracked.py    split val y, si el dataset lo tiene, test (evaluate.py con el teacher)
  4. export_tracked.py --register   ONNX -> nueva versión de bookpage_unwrapNet_<side>
  5. promote.promote_if_better      @champion solo si mejora (test/epe_refined; val/ si no hay test)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from mlflow import MlflowClient  # type: ignore

import dn_mlflow as dm  # type: ignore

HERE = Path(__file__).resolve().parent
IN_DOCKER = Path("/.dockerenv").exists()


def split_at_dashes(argv):
    """Separa los args propios de los de train.py (después de '--')."""
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def name_and_digest(s):
    name, _, digest = (s or "").partition("@")
    return name or None, digest or None


def step(title, script, args):
    print(f"\n===== {title} =====", flush=True)
    return subprocess.call([sys.executable, str(HERE / script), *args], cwd=dm.ROOT)


def cmd_run(a, train_args):
    dm.setup(a.side)
    client = MlflowClient()
    name, digest = name_and_digest(a.dataset)
    ds_run = dm.latest_dataset(client, a.side, name, digest)
    if ds_run is None:
        raise SystemExit(f"No hay ninguna versión de dataset{' ' + a.dataset if a.dataset else ''} en "
                         f"{dm.experiment_name(a.side)}: súbela antes con `pipeline.py upload <carpeta>`")

    # 1. dataset
    print("===== 1/5 dataset =====", flush=True)
    from fetch_dataset import fetch
    ds = fetch(ds_run, a.data_dir)
    splits = json.loads((ds / "splits.json").read_text())
    has_test = bool(splits.get("test"))

    # 2. entrenamiento
    if any(x == "--dataset" or x.startswith("--dataset=") for x in train_args):
        raise SystemExit("el dataset se elige con --dataset de pipeline.py, no en los args de train.py")
    rc = step("2/5 entrenamiento", "train_tracked.py", ["--name", a.name, "--dataset", str(ds), *train_args])
    run_dir = dm.RUNS_DIR / a.name
    if rc != 0:
        raise SystemExit(f"train_tracked.py terminó con código {rc}")
    run_id = dm.load_run_id(run_dir)
    for k, v in {"pipeline": "docker" if IN_DOCKER else "local", "pipeline_status": "running"}.items():
        client.set_tag(run_id, k, v)

    def fail(what, code):
        client.set_tag(run_id, "pipeline_status", f"failed: {what}")
        client.set_terminated(run_id, "FAILED")
        raise SystemExit(f"{what} terminó con código {code}")

    # 3. evaluación
    ckpt = str(run_dir / "best.pt")
    for split in ["val"] + (["test"] if has_test else []):
        rc = step(f"3/5 evaluación ({split})", "eval_tracked.py",
                  [ckpt, "--split", split] + (["--no-sheets"] if a.no_sheets else []))
        if rc != 0:
            fail(f"evaluación {split}", rc)

    # 4. registro
    version = None
    if not a.no_register:
        rc = step("4/5 ONNX y registro", "export_tracked.py", [ckpt, "--register"])
        if rc != 0:
            fail("exportación/registro", rc)
        mvs = client.search_model_versions(f"name='{dm.model_name(a.side)}' and run_id='{run_id}'")
        version = max(int(v.version) for v in mvs)
        client.set_tag(run_id, "model_version", f"{dm.model_name(a.side)} v{version}")

    # 5. promoción
    promoted = False
    if version is not None and not a.no_promote:
        print("\n===== 5/5 promoción =====", flush=True)
        metric = "test/epe_refined" if has_test else "val/epe_refined"
        print(f"(se compara {metric}; si el champion se entrenó con otra versión de dataset, "
              "su split puede ser distinto y la comparación es orientativa)")
        from promote import promote_if_better
        promoted = promote_if_better(a.side, version, metric, client=client)

    client.set_tag(run_id, "pipeline_status", "ok")
    client.set_tag(run_id, "promoted", str(promoted))
    print(f"\nListo: run {run_id} en {dm.experiment_name(a.side)}"
          + (f", {dm.model_name(a.side)} v{version}" if version else "")
          + (" -> @champion" if promoted else ""))


def main():
    own, train_args = split_at_dashes(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    up = sub.add_parser("upload", help="sube versiones de dataset")
    up.add_argument("datasets", nargs="+")

    fe = sub.add_parser("fetch", help="descarga una versión de dataset")
    fe.add_argument("dataset", help="nombre[@huella]")
    fe.add_argument("--out", required=True)

    ru = sub.add_parser("run", help="descarga, entrena, evalúa, registra y promociona")
    ru.add_argument("--side", required=True, choices=dm.SIDES)
    ru.add_argument("--name", required=True, help="nombre del run (carpeta runs/<name>)")
    ru.add_argument("--dataset", default=None, help="nombre[@huella]; por defecto, la versión más reciente del lado")
    ru.add_argument("--data-dir", default=str(dm.ROOT / "data"), help="dónde descargar el dataset")
    ru.add_argument("--no-sheets", action="store_true", help="evaluar sin las hojas jpg (más rápido)")
    ru.add_argument("--no-register", action="store_true")
    ru.add_argument("--no-promote", action="store_true")

    a = ap.parse_args(own)
    if a.cmd == "upload":
        from upload_dataset import upload
        upload(a.datasets)
    elif a.cmd == "fetch":
        dm.setup()
        name, digest = name_and_digest(a.dataset)
        run = dm.find_dataset_run(MlflowClient(), name, digest)
        if run is None:
            raise SystemExit(f"No hay ninguna versión {a.dataset} en {dm.experiment_name(dm.side_of(name))}")
        from fetch_dataset import fetch
        print(f"Listo: --dataset {fetch(run, a.out)}")
    else:
        cmd_run(a, train_args)


if __name__ == "__main__":
    main()
