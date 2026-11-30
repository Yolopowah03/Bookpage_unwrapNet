# MLOps with MLflow

MLflow is a library for working with an MLOps methodology.

MLOps (Machine Learning Operations) is a set of practices for deploying Machine Learning models to production and tracking their whole life cycle:

- **Data:** version and validate datasets.
- **Experimentation:** train models with different parameters and compare the results.
- **Traceability:** identify the code and parameters that produced a given model.
- **Deployment:** package the model so it can be used from any machine.
- **Monitoring:** detect data drift in the datasets and any problems or errors that may appear.

## Setup

MLflow is set up through GitHub and Docker. From the GitHub repository, a Docker container is built on the machine with all the required libraries and configuration. From this container you can upload or download any dataset, and train and evaluate models on those datasets while controlling the training parameters.

Notes:

- Newly uploaded images must go through the "teacher" algorithm before the model can be retrained. The teacher is not yet published on GitHub.
- Models and datasets are split into left pages (`_L`) and right pages (`_R`).

## Using MLflow

### 0. Clone the repository

```bash
git clone https://github.com/Yolopowah03/Bookpage_unwrapNet.git
cd bookpage_unwrapNet
```

### 1. Set the MLflow port

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
```

### 2. Upload a dataset to the MLflow UI

The dataset goes to the L or R side according to its `_L`/`_R` suffix. There are two ways to do it:

```bash
# Option A: run the script directly
python mlops/upload_dataset.py data/<dataset>_L

# Option B: run it inside Docker
mlops/docker_run.sh upload data/<dataset>_L
```

### 3. Train and evaluate on an uploaded dataset

This trains, evaluates and registers the model, and promotes it if it improves. By default it uses the latest dataset version for that side.

```bash
mlops/docker_run.sh run --side L --name cvc2_L_v3 --gpu 2 [--dataset name] [-- train.py args]
```

### 4. Check the results

The training and evaluation/test parameters and metrics are shown on each run. The model is promoted to `@champion` if it improves `test/epe_refined`.
