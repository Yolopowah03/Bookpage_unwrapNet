#!/usr/bin/env bash
# Lanza la imagen bookpage-unwrap-mlops (mlops/pipeline.py) con los montajes que necesita.
#
#   mlops/docker_run.sh run --side L --name cvc2_L_v3 --gpu 2 [--dataset nombre[@huella]] [-- args de train.py]
#   mlops/docker_run.sh upload /ruta/a/llibres_dataset_XXX_L [...]
#   mlops/docker_run.sh fetch llibres_dataset_cvc_2_L --out /ruta/destino
#
# run     monta el teacher (App_llibres_claude_modificada_desktop, solo lectura) y runs/
#         (copia local de cada entrenamiento); el dataset se descarga de MLflow.
# upload  monta cada carpeta de dataset y las carpetas de sus fotos (columna source
#         de index.csv) en la misma ruta, en solo lectura.
# fetch   monta la carpeta de --out.
#
# Variables (con su valor por defecto):
#   IMAGE=bookpage-unwrap-mlops:latest  NETWORK=mlops-net  MLFLOW_TRACKING_URI=http://mlflow:5000
#   APP_DIR=<bookpage_unwrapNet>/../App_llibres_claude_modificada_desktop  RUNS_DIR=<bookpage_unwrapNet>/runs
# Desde otra máquina, con túnel ssh -L 5000:127.0.0.1:5000 <usuario>@<servidor>:
#   NETWORK=host MLFLOW_TRACKING_URI=http://localhost:5000 mlops/docker_run.sh upload <carpeta>
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${IMAGE:-bookpage-unwrap-mlops:latest}
NETWORK=${NETWORK:-mlops-net}
URI=${MLFLOW_TRACKING_URI:-http://mlflow:5000}
APP_DIR=${APP_DIR:-$(cd "$ROOT/.." && pwd)/App_llibres_claude_modificada_desktop}
RUNS=${RUNS_DIR:-$ROOT/runs}

[[ $# -ge 1 ]] || { sed -n '2,20p' "$0"; exit 1; }
CMD=$1; shift

GPU=""; ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU=$2; shift 2 ;;
    --) ARGS+=("$@"); break ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

OPTS=(--rm --network "$NETWORK" -e "MLFLOW_TRACKING_URI=$URI")
[[ -t 1 ]] && OPTS+=(-t)

case "$CMD" in
  run)
    [[ -d "$APP_DIR" ]] || { echo "No existe el teacher en $APP_DIR (APP_DIR=...)"; exit 1; }
    mkdir -p "$RUNS"
    # common.APP_DIR = /App_llibres_claude_modificada_desktop (padre de /app), y app_linux_pt.py
    # carga los YOLO por su ruta absoluta del servidor: se monta en los dos sitios
    OPTS+=(--shm-size=8g
           -v "$APP_DIR:/App_llibres_claude_modificada_desktop:ro"
           -v "$APP_DIR:$APP_DIR:ro"
           -v "$RUNS:/app/runs")
    if [[ -n "$GPU" ]]; then OPTS+=(--gpus "\"device=$GPU\""); else OPTS+=(--gpus all); fi
    ;;
  upload)
    NEW=()
    for a in "${ARGS[@]}"; do
      d=$(realpath "$a")
      NEW+=("$d")
      OPTS+=(-v "$d:$d:ro")
      # carpetas de las fotos originales (source de index.csv) que existen en esta máquina
      while IFS= read -r p; do
        [[ -n "$p" && -d "$p" ]] && OPTS+=(-v "$p:$p:ro")
      done < <(python3 - "$d/index.csv" <<'EOF'
import csv, sys, os
seen = set()
for r in csv.DictReader(open(sys.argv[1], newline="")):
    p = os.path.dirname(r.get("source") or "")
    if p and p not in seen and os.path.isfile(r["source"]):
        seen.add(p); print(p)
EOF
)
    done
    ARGS=("${NEW[@]}")
    ;;
  fetch)
    for ((i = 0; i < ${#ARGS[@]}; i++)); do
      if [[ "${ARGS[$i]}" == "--out" ]]; then
        mkdir -p "${ARGS[$((i + 1))]}"
        out=$(realpath "${ARGS[$((i + 1))]}")
        ARGS[$((i + 1))]=$out
        OPTS+=(-v "$out:$out")
      fi
    done
    ;;
  *)
    echo "Orden desconocida: $CMD (run | upload | fetch)"; exit 1 ;;
esac

exec docker run "${OPTS[@]}" "$IMAGE" "$CMD" "${ARGS[@]}"
