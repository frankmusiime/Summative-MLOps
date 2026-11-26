# UrbanSound8K MLOps: Environmental Sound Classification

An end-to-end application for classifying environmental audio into UrbanSound8K categories. The project combines a TensorFlow/Keras convolutional neural network (CNN), notebook-matched stereo audio processing, a FastAPI prediction and retraining service, a Streamlit interface, model evaluation, SQLite activity monitoring, and a Docker Compose deployment.

## Contents

- [Project overview](#project-overview)
- [Features](#main-features)
- [Dataset](#dataset-description)
- [Preprocessing and features](#data-preprocessing-and-feature-extraction)
- [Model, training and evaluation](#model-architecture-and-training)
- [Prediction API](#prediction-pipeline-and-api)
- [Retraining](#retraining-pipeline)
- [Monitoring](#monitoring-and-logging)
- [Web interface](#web-application-interface)
- [Project layout](#project-structure)
- [Local installation](#installation-and-local-setup)
- [Docker deployment](#docker-deployment)
- [Tests and load testing](#automated-testing-and-load-testing)
- [Results and limitations](#results-and-project-achievements)

## Project overview

Environmental sound classification assigns an audio recording to a sound-event category. It can support applications such as acoustic scene analysis, sound-event search, and automated organization of environmental recordings. This project serves predictions from a trained UrbanSound8K CNN and demonstrates an MLOps workflow around preprocessing consistency, model evaluation, guarded retraining, monitoring, and containerization.

The notebook performs dataset exploration, feature generation, CNN training, ten-fold evaluation, and model export. The VS Code application loads the exported model and exposes it through FastAPI. Streamlit calls that API for interactive single and batch predictions, and provides a retraining upload and monitoring views.

**Project demo:** [Watch the video](https://youtu.be/8Gy1xgSvUlA).

```mermaid
flowchart LR
    A[UrbanSound8K WAVs and metadata] --> B[Notebook exploration and training]
    B --> C[Saved CNN and class/preprocessing metadata]
    D[WAV upload] --> E[FastAPI]
    E --> F[Resample, stereo-align, pad/trim]
    F --> G[Two-channel log-Mel features]
    G --> H[Saved CNN]
    H --> I[Class probabilities and prediction]
    I --> J[Streamlit UI]
    K[Labelled ZIP] --> E
    E --> L[Validate, preprocess, source-group split]
    L --> M[Fine-tune a separate pretrained candidate]
    M --> N[Compare candidate and production model]
    N -->|Macro-F1 meets baseline| O[Validate and atomically promote]
    N -->|Macro-F1 below baseline| P[Reject; preserve production model]
    E --> Q[Application log and SQLite activity]
```

## Main features

- CNN inference using the saved UrbanSound8K model.
- WAV upload, single prediction, confidence, and per-class probabilities.
- Batch prediction of up to 16 recordings per request by default.
- Notebook-aligned stereo log-Mel feature extraction.
- Ten UrbanSound8K class labels and consistent index mapping.
- Historical notebook evaluation results and classification report.
- ZIP dataset validation and source-aware candidate fine-tuning.
- Candidate rejection or conditional model promotion based on validation macro-F1.
- FastAPI backend and Streamlit frontend.
- Application logging and SQLite activity monitoring.
- Dockerfile and Docker Compose configuration for API and UI services.
- Locust task for prediction endpoint load testing.

## Dataset description

UrbanSound8K contains **8,732 WAV recordings** divided into ten predefined folds and ten sound classes. The notebook expects the original layout:

```text
UrbanSound8K/
├── audio/
│   ├── fold1/
│   ├── fold2/
│   └── ... fold10/
└── metadata/
    └── UrbanSound8K.csv
```

The metadata includes fields such as `slice_file_name`, `fold`, `classID`, `class`, `fsID`, `start`, and `end`. The notebook checks that all ten folds and classes are present and that the audio files can be read. Its class distribution is imbalanced:

| Class ID | Category | Recordings | Share |
|---:|---|---:|---:|
| 0 | air_conditioner | 1,000 | 11.45% |
| 1 | car_horn | 429 | 4.91% |
| 2 | children_playing | 1,000 | 11.45% |
| 3 | dog_bark | 1,000 | 11.45% |
| 4 | drilling | 1,000 | 11.45% |
| 5 | engine_idling | 1,000 | 11.45% |
| 6 | gun_shot | 374 | 4.28% |
| 7 | jackhammer | 1,000 | 11.45% |
| 8 | siren | 929 | 10.64% |
| 9 | street_music | 1,000 | 11.45% |
| **Total** |  | **8,732** | **100%** |

These counts come from the notebook's metadata output. The full UrbanSound8K dataset is **not included** in this repository; [download the dataset from Google Drive](https://drive.google.com/file/d/10EtnAbXLAR0duI5XbMuTl0lff-eI0-vR/view?usp=sharing). `data/samples/demo_samples/` contains ten labeled demonstration WAVs and a manifest.

## Data preprocessing and feature extraction

The training notebook and prediction service use the same representation. This is important because the CNN expects two audio channels, including for recordings that were originally mono.

| Setting | Value |
|---|---:|
| Sample rate | 22,050 Hz |
| Duration | 4 seconds |
| Samples per channel | 88,200 |
| Audio channels | 2 |
| FFT size (`n_fft`) | 2,048 |
| Hop length | 512 |
| Mel bands | 128 |
| Mel power | 2.0 |
| Feature shape | `(128, 173, 2)` |

Processing sequence:

1. Librosa loads and resamples the recording to 22,050 Hz with channel downmixing disabled.
2. Genuine stereo is preserved. Mono or one-channel input is duplicated into two identical channels. For recordings with more than two channels, the first two are retained.
3. Each channel is padded with zeros or trimmed to 88,200 samples.
4. A power Mel spectrogram is computed using the configured FFT, hop, Mel-band, and power settings.
5. The spectrogram is converted with `librosa.power_to_db(..., ref=np.max)`.
6. The channel dimension is moved to the end and the result is checked for the expected finite `float32` tensor shape.
7. The CNN's internal `Rescaling` layer applies `x / 80 + 1`.

The notebook does not explicitly set `fmin` or `fmax`; Librosa defaults therefore apply in both training and inference. The class-index mapping is stored in [`models/class_names.json`](models/class_names.json), and preprocessing metadata is stored in [`models/preprocessing_config.json`](models/preprocessing_config.json).

Resampling and duration standardization make recordings with different source rates and lengths usable as uniform model input. The two-channel policy retains spatial information in stereo files while giving mono recordings the fixed channel dimension the CNN requires. Log-Mel features provide a compact frequency-over-time representation for the convolutional model.

## Model architecture and training

The deployed artifact is [`models/urbansound8k_cnn.keras`](models/urbansound8k_cnn.keras). Its input is `(None, 128, 173, 2)` and output is `(None, 10)`.

The CNN is:

1. `Rescaling(scale=1/80, offset=1)`.
2. Three convolution blocks with 32, 64, then 128 filters. Each block has two same-padded 3×3 convolutions, batch normalization, and ReLU activations, followed by 2×2 max pooling and dropout of 0.15, 0.20, or 0.25.
3. Global average pooling.
4. Dense layer with 128 ReLU units and L2 regularization.
5. Dropout of 0.40.
6. Dense softmax output with ten class probabilities.

### Original notebook training

The notebook uses sparse categorical cross-entropy, Adam with initial learning rate `1e-3`, batch size 32, and up to 50 epochs per fold. It uses balanced class weights, L2 regularization (`1e-4`), early stopping (patience 8), learning-rate reduction (patience 3, factor 0.5, minimum rate `1e-6`), a best-validation-loss checkpoint, CSV/TensorBoard logs, and NaN termination.

Ten models are evaluated using the official folds as outer test folds. For each experiment, `StratifiedGroupKFold` groups the remaining recordings by `fsID` to form training and validation partitions. The exported model is the checkpoint with the lowest validation loss across the ten experiments: fold 3. It is not a model retrained on all 8,732 files.

### Candidate fine-tuning configuration

Retraining creates a **separate** CNN with the existing architecture, checks its input/output shapes and layer/weight compatibility with the production model, and initializes it with copied production weights. All candidate layers remain trainable. Fine-tuning uses Adam at `1e-5`, batch size 32, and at most 20 epochs by default. It retains balanced class weights, early stopping (patience 5), learning-rate scheduling (patience 2, factor 0.5, minimum rate `1e-6`), and NaN termination.

The `1e-5` fine-tuning rate is 100 times lower than the notebook's initial `1e-3` rate and lower than the saved optimizer's rate. This more conservative update is intended to adapt pretrained weights to a smaller new dataset without replacing learned parameters with random initialization.

## Model evaluation

[`src/training/evaluate.py`](src/training/evaluate.py) calculates:

| Metric | Meaning |
|---|---|
| Accuracy | Fraction of examples assigned the correct class. |
| Macro precision | Precision averaged equally across classes. |
| Macro recall | Recall averaged equally across classes. |
| Macro-F1 | F1 averaged equally across classes; useful with class imbalance. |
| Weighted-F1 | Class F1 averaged using each class's support. |
| Log loss | Penalizes incorrect and overconfident probability estimates. |

### Historical notebook results

The following results are saved in `logs/evaluation/`. They are the notebook's historical cross-validation results, **not results from the newer fine-tuning pipeline**.

| Metric | Ten-fold mean | Pooled out-of-fold |
|---|---:|---:|
| Accuracy | 0.7278 | 0.7282 |
| Macro precision | 0.7563 | 0.7357 |
| Macro recall | 0.7536 | 0.7491 |
| Macro-F1 | 0.7389 | 0.7395 |
| Weighted-F1 | 0.7216 | 0.7247 |
| Log loss | 0.9949 | 0.9906 |

Fold 3, which supplied the selected model checkpoint, achieved held-out accuracy `0.6605` and macro-F1 `0.6740`. Results vary by fold. The notebook also exports class-wise scores and a confusion matrix.

### Retraining evaluation

For each upload, the current production model and the candidate are evaluated on the **same source-grouped validation split**. Promotion is allowed only when candidate validation macro-F1 is greater than or equal to baseline macro-F1. Historical logs record a pre-fine-tuning retraining run with baseline macro-F1 `0.9003` and candidate macro-F1 `0.0423`; that candidate was rejected. This is evidence that the safeguard ran, not evidence that the new fine-tuning method improves performance. The unit tests also exercise lower, equal, and higher candidate scores using controlled evaluation outputs; those tests do not represent real model training.

## Prediction pipeline and API

The user uploads a WAV through the Streamlit client or API. FastAPI checks the extension and upload size, decodes and standardizes the audio, extracts the two-channel log-Mel tensor, runs the saved model, maps the class index to its name, and returns confidence, all class probabilities, and processing time. Streamlit displays the prediction and a probability bar chart.

The API accepts WAV uploads of at most 25 MiB by default and batch requests of at most 16 files. Limits are configurable with environment variables described in [`.env.example`](.env.example).

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | API and model availability. |
| `GET` | `/model/info` | Model hash-derived version, class names, shapes, sample rate, duration, and channels. |
| `POST` | `/predict` | One WAV upload, multipart field `file`. |
| `POST` | `/predict/batch` | Multiple WAV uploads, repeated multipart field `files`. |
| `POST` | `/retrain` | Labelled ZIP upload, multipart field `dataset`. |
| `GET` | `/monitoring/summary` | Event, prediction, retraining, and error counts. |
| `GET` | `/monitoring/events?limit=50` | Recent activity, up to 500 events. |
| `GET` | `/logs/recent?limit=100` | Recent API log lines. |

Single-prediction request:

```powershell
curl.exe -X POST "http://localhost:8001/predict" `
  -F "file=@data/samples/demo_samples/air_conditioner/100852-0-0-0.wav"
```

Example `/predict` response for that demo recording (captured during a local API smoke test):

```json
{
  "predicted_class": "air_conditioner",
  "confidence": 0.721126,
  "class_probabilities": [
    {"class_name": "air_conditioner", "probability": 0.721126},
    {"class_name": "street_music", "probability": 0.074958},
    {"class_name": "car_horn", "probability": 0.071212},
    {"class_name": "drilling", "probability": 0.041973},
    {"class_name": "engine_idling", "probability": 0.034067},
    {"class_name": "jackhammer", "probability": 0.024606},
    {"class_name": "gun_shot", "probability": 0.022576},
    {"class_name": "siren", "probability": 0.004202},
    {"class_name": "dog_bark", "probability": 0.002988},
    {"class_name": "children_playing", "probability": 0.002293}
  ],
  "processing_time_ms": 2346.2
}
```

The `/predict` response follows [`PredictionResponse`](api/schemas.py): `predicted_class`, `confidence`, `class_probabilities` (a list of `{class_name, probability}`), and `processing_time_ms`. A batch request uses the `files` field:

```powershell
curl.exe -X POST "http://localhost:8001/predict/batch" `
  -F "files=@data/samples/demo_samples/air_conditioner/100852-0-0-0.wav" `
  -F "files=@data/samples/demo_samples/car_horn/100648-1-0-0.wav"
```

Batch response shape (prediction fields abbreviated below; placeholders are schema-only and not measured predictions):

```json
{
  "results": [
    {
      "prediction": {
        "predicted_class": "<one of the ten class names>",
        "confidence": "<float from 0 to 1>",
        "class_probabilities": "<ten class/probability entries>",
        "processing_time_ms": "<non-negative number>"
      },
      "error": null
    },
    {"prediction": null, "error": "Only WAV audio files are supported."}
  ]
}
```

The actual prediction response contains all ten class probabilities. A retraining request uses multipart field `dataset`:

```powershell
curl.exe -X POST "http://localhost:8001/retrain" `
  -F "dataset=@labelled-audio.zip"
```

The retraining response schema contains `status`, `promoted`, baseline/candidate macro-F1 and accuracy, `model_version`, and a result `message`. `/health` returns API/model status and detail. `/model/info` reports the loaded artifact metadata.

FastAPI's interactive documentation is served at `/docs` by the API. Local and container host ports differ; see [Docker deployment](#docker-deployment).

## Retraining pipeline

`POST /retrain` accepts one of two ZIP layouts:

1. UrbanSound8K-style metadata (`UrbanSound8K.csv` or `metadata.csv`) plus WAV files, with `slice_file_name` and a `class`, `class_name`, or `classID` label. Optional `fold` helps resolve duplicate filenames; optional `fsID` is used to keep source recordings grouped.
2. WAV files stored inside folders named exactly for one of the ten class labels.

At least five recordings per class are needed to form a stratified validation split. Defaults limit uploads to 250 MiB, expanded ZIP data to 1 GiB, ZIP files to 10,000 entries, and recordings to 512. Consequently, the full UrbanSound8K set does not fit the default recording limit; for larger datasets, upload a suitable subset or deliberately adjust the documented environment limits and available storage.

The workflow is:

1. Validate ZIP paths, supported layout, class labels, duplicate references, per-class minimums, and configured size/count limits. Path traversal and symbolic-link entries are rejected.
2. Extract WAVs under a temporary directory in `logs/`; preprocess them with the same stereo/resampling/duration path as inference and extract the same log-Mel features.
3. Split by `fsID` with `StratifiedGroupKFold` for UrbanSound8K metadata. For class-folder ZIPs, each file is its own group. The implementation selects a split with all classes represented and approximately 20% validation data.
4. Load the production CNN and evaluate it on that validation set.
5. Create a separate architecture-compatible candidate, copy the production weights, and fine-tune using the configured low learning rate and balanced class weights.
6. Evaluate the candidate on the exact same validation examples using all six metrics.
7. If macro-F1 meets or exceeds baseline, save and reload the candidate, validate it, and atomically replace the production model. Otherwise, reject it and leave the production artifact/version unchanged.
8. Delete the extracted temporary dataset and clean up candidate files after the operation.

Uploaded ZIP contents are **not retained permanently**. Extraction is temporary and removed when retraining completes or fails. Retraining is synchronous; larger workloads would benefit from a background job queue. The comparison uses the supplied dataset's validation split, so an independent evaluation set is recommended before production promotion.

The pretrained weights matter because a small new labelled dataset is generally insufficient to learn useful audio features from random initialization. Fine-tuning begins from the existing UrbanSound8K parameters while preserving the original model until the candidate passes validation.

## Monitoring and logging

The API writes request/error details to `logs/app.log` and stores activity in `logs/monitoring.sqlite3`. The SQLite `activity` table contains:

| Column | Stored information |
|---|---|
| `id`, `created_at` | Event identity and UTC timestamp. |
| `event_type`, `success` | Event category and outcome. |
| `predicted_class`, `confidence`, `duration_ms` | Prediction metadata where available. |
| `details` | Small JSON object for status, candidate scores, or promotion outcome. |

Events include predictions, prediction errors, retraining start/completion/errors, candidate rejection, and model promotion. Uploaded audio and original filenames are not persisted in the activity database. Model version is derived from the first 12 characters of the model file's SHA-256 digest and returned by `/model/info`; it is not a dedicated SQLite column. The Streamlit dashboard can display recent activity and log lines.

## Web application interface

The Streamlit app in `frontend/app.py` uses the FastAPI endpoints; it does not load or predict with its own separate model. The sidebar allows the API base URL to be changed. By default it points to `http://127.0.0.1:8000`.

- **Dashboard:** API/model availability, prediction/retraining/error counts, model information, and recent events.
- **Predict audio:** WAV upload, audio playback, predicted class, confidence, processing time, and class-probability chart.
- **Batch prediction:** Multi-file WAV upload and per-file prediction/error table.
- **Retrain model:** Labelled ZIP upload and display of baseline/candidate metrics and promotion result.
- **Monitoring:** Recent activity and API logs.

Notebook EDA includes class counts, audio properties, waveform examples, and representative log-Mel visualizations. The Streamlit app does not provide a separate interactive dataset EDA view.

## Project structure

```text
.
├── api/
│   ├── main.py                 FastAPI endpoints and request handling
│   └── schemas.py              API response models
├── data/
│   └── samples/demo_samples/   Ten labeled demonstration WAVs and manifest
├── frontend/
│   └── app.py                  Streamlit interface and API client
├── locust/
│   └── locustfile.py           Prediction endpoint load-test user
├── logs/
│   ├── evaluation/             Historical notebook evaluation outputs
│   └── training_logs/          Historical per-fold training logs
├── models/
│   ├── urbansound8k_cnn.keras  Saved CNN
│   ├── class_names.json        Index-to-class mapping
│   └── preprocessing_config.json
├── notebooks/
│   └── urbansound8k-mlops-notebook.ipynb
├── src/
│   ├── config.py               Paths, audio/model settings, and limits
│   ├── features/               Log-Mel extraction
│   ├── model/                  CNN architecture and model manager
│   ├── prediction/             Prediction service
│   ├── preprocessing/          Audio decoding and standardization
│   ├── training/               Train, evaluate, and retrain
│   └── monitoring.py           SQLite monitoring events
├── tests/
│   ├── test_api.py
│   ├── test_audio_pipeline.py
│   ├── test_retraining_validation.py
│   └── test_train.py
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── compose.yml                 Published-image Compose deployment
└── requirements.txt
```

## Installation and local setup

The Git remote configured for this project is `https://github.com/frankmusiime/Summative-MLOps.git`. A local clone can be prepared from Windows PowerShell:

```powershell
git clone https://github.com/frankmusiime/Summative-MLOps.git
Set-Location .\Summative-MLOps
conda create -n summative-mlops python=3.12 -y
conda activate summative-mlops
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If the `summative-mlops` Conda environment already exists, activate it rather than recreating it. Select that interpreter in VS Code. TensorFlow and other dependencies are listed in `requirements.txt`; the manifest does not pin package versions.

### Dataset and notebook

The notebook is designed to run in Kaggle. Attach UrbanSound8K so that it is available at:

```text
/kaggle/input/datasets/frankmusiime/urbansound/UrbanSound8K/
```

It expects `audio/fold1` through `audio/fold10` and `metadata/UrbanSound8K.csv`. Open `notebooks/urbansound8k-mlops-notebook.ipynb` in Kaggle and run the cells in order. The notebook writes the generated features, checkpoints, model, and evaluation outputs under `/kaggle/working/urbansound8k_artifacts`. Feature extraction and ten-fold training are compute-intensive. The supplied VS Code project already includes the selected model and metadata artifacts; its demo WAVs are not a replacement for the complete training dataset.

### Start the local API and interface

In the first PowerShell terminal:

```powershell
conda activate summative-mlops
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
conda activate summative-mlops
python -m streamlit run frontend/app.py
```

Open the UI at [http://localhost:8501](http://localhost:8501). The local API is at `http://localhost:8000`, documentation at `http://localhost:8000/docs`, and health at `http://localhost:8000/health`.

Example single prediction:

```powershell
curl.exe -X POST "http://localhost:8000/predict" `
  -F "file=@data/samples/demo_samples/air_conditioner/100852-0-0-0.wav"
```

## Docker deployment

The repository includes a Python 3.11 slim [Dockerfile](Dockerfile), which installs `requirements.txt` and `libsndfile1`, and a `.dockerignore` that excludes the notebook, full local data directory, logs, tests, caches, virtual environment, and `.env`. The model artifacts and application code are included in the image.

The published deployment uses [Docker Hub image `frankmusiime/urbansound8k-mlops:latest`](https://hub.docker.com/r/frankmusiime/urbansound8k-mlops), as configured in [`compose.yml`](compose.yml). Compose starts two containers from that image:

| Service | Container command | Host address |
|---|---|---|
| `api` | Uvicorn on container port 8000 | `http://localhost:8001` (mapped to 8000) |
| `frontend` | Streamlit on container port 8501 | [http://localhost:8501](http://localhost:8501) |

The frontend reaches the API over the Compose network at `http://api:8000`. The API has a health check, and the frontend waits for it to become healthy. Named volumes `monitoring_logs` and `model_artifacts` persist `/app/logs` and `/app/models`, including runtime logs/database and promoted model files. They are Docker-managed volumes, not public URLs or cloud storage.

Run the published image from the repository directory:

```powershell
docker compose pull
docker compose up -d
docker compose ps
docker compose logs -f
```

The addresses above are accessible from the host computer while the containers are running; they are not public internet URLs. In this deployment, API health is [http://localhost:8001/health](http://localhost:8001/health), and FastAPI docs are [http://localhost:8001/docs](http://localhost:8001/docs).

Stop and remove the containers/network while preserving the named volumes:

```powershell
docker compose down
```

Do **not** add `-v` if you want to keep monitoring and model data. A local Docker image build and two-container startup were not verified in the latest documentation session; Docker Engine availability is required to perform those checks.

## Automated testing and load testing

Run the test suite from the repository root:

```powershell
conda activate summative-mlops
python -m pytest tests/ -v
```

The last reported post-fine-tuning test run was **19 passed, 1 warning** (reported duration: 21.11s). It covered API health/model info, prediction and batch schemas, monitoring, stereo/audio processing, feature dimensions, invalid audio, ZIP validation and traversal protection, incomplete datasets, candidate rejection/promotion logic, pretrained-weight transfer, model isolation, and compatibility checks. The warning was a Starlette/httpx `TestClient` deprecation. This is the recorded code-test result; the README-only edit was not followed by another pytest run. Tests use controlled candidate training/evaluation for promotion decisions and do not prove a real uploaded dataset improves model performance.

For Locust, start the API and run:

```powershell
conda activate summative-mlops
python -m locust -f locust/locustfile.py --host http://127.0.0.1:8000
```

The Locust web UI is at `http://localhost:8089`. A recorded short local smoke run with two users over five seconds sent 12 prediction requests with zero failures and 77 ms average response time. This small smoke run is not a capacity benchmark.

## Results and project achievements

Verified checks and recorded results include:

- The real batch API returned HTTP 200 for the ten demonstration WAVs; **10/10 predictions matched their labeled folders** in a smoke check. This small sample does not estimate generalization performance.
- A prior single-file API upload returned a class prediction, confidence, class probabilities, and processing time.
- The Streamlit application rendered with dashboard, prediction, batch, retraining, and monitoring tabs.
- The Locust smoke run completed 12 requests with zero failures (77 ms average).
- The recorded post-fine-tuning automated suite passed 19 tests with one deprecation warning.
- SQLite logs show a real **pre-fine-tuning** retraining request completed and rejected a weaker candidate (baseline macro-F1 0.9003; candidate macro-F1 0.0423). This demonstrates the rejection safeguard, not improvement by the current fine-tuning implementation.
- Unit tests demonstrate rejection of a lower-scoring candidate and promotion decisions for equal/higher test metrics, using controlled/mocked metrics.

The Docker Hub image reference is provided in Compose, but a successful local image build and Compose container startup are not claimed here because they were not verified in this session. No real candidate fine-tuning run after the pretrained-weight change is claimed.

## Limitations and future improvements

- The full dataset is not bundled. The notebook depends on a Kaggle-mounted dataset path and its ten-fold run is compute-intensive.
- The notebook notes that some `fsID` source IDs occur in multiple official folds. Its inner train/validation split is source-grouped, but the official outer fold tests are not completely source-independent in every fold.
- ZIP retraining is synchronous, stores extracted WAVs only in temporary storage, and defaults to at most 512 recordings. Larger/full-dataset retraining needs adjusted limits and adequate memory/storage.
- Candidate selection compares macro-F1 on a validation split from the uploaded data. Independent test data and repeated evaluation are needed for stronger promotion confidence.
- The existing successful/rejected retraining logs predate the fine-tuning change; no real post-change training result is available yet.
- TensorFlow inference in the current native Windows environment uses CPU; accelerator support depends on the platform and TensorFlow build.
- Docker model and monitoring data persist in local named volumes, not a remote model registry or cloud storage. Backups and volume lifecycle management remain the operator's responsibility.
- The TensorFlow-based image can be large. Authentication, queued retraining, model registry/rollback, data/model drift monitoring, and deployment automation are not implemented.

Possible next steps are a controlled fine-tuning experiment on a representative labeled dataset, independent held-out evaluation, reproducible dependency lock/versioning, authentication, background retraining jobs, model registry and rollback, volume backups, and measured load tests at the intended deployment scale.

## Conclusion

The project connects the main MLOps lifecycle: **dataset acquisition → preprocessing → feature extraction → training → evaluation → saved-model inference → API/UI → guarded pretrained retraining → monitoring → container deployment**. Its core deployment path preserves the notebook's stereo feature representation and protects the existing production model unless a separately evaluated candidate meets the promotion criterion.
