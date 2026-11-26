0. Prepare MLFlow port

MLFLOW_TRACKING_URI=http://localhost:5000

1. Upload dataset to MLFow UI:

# Subir un dataset nuevo (va a L o R según el sufijo \_L/\_R). Dos vías:

python mlops/upload_dataset.py data/<dataset>\_L
mlops/docker_run.sh upload data/<dataset>\_L

2. Train/eval on an uploaded dataset

# Entrenar, evaluar, registrar y promocionar si mejora (usa la versión más reciente del lado):

mlops/docker_run.sh run --side L --name cvc2_L_v3 --gpu 2 [--dataset nombre@huella] [-- args de train.py]

3. Train and evaluation/test parameters and metrics are shown on each run. @champion is promoted if test/epe_refined is improved.
