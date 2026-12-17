# Speech Emotion Detection System

Speech emotion detection project with a Flask dashboard, browser recording support, and saved model backends.

## Project Root

```text
speech-emotion/
|-- app.py
|-- train.py
|-- install.bat
|-- install.ps1
|-- run_app.bat
|-- run_train.bat
|-- requirements.txt
|-- runtime_bootstrap.py
|-- launch_with_system_python.py
|-- docs/
|-- models/
|-- scripts/
|-- src/
|   |-- audio/
|   |-- core/
|   |-- ml/
|   `-- webapp/
```

The training dataset, Python runtimes, large transformer checkpoint, and reference PDF are not included in this public source repository. Place training audio under `AudioWAV/` to train locally. The app recreates runtime folders such as `uploads/` and `models/feature_cache/` when needed.

## Active Runtime Paths

- `app.py` loads the web server from `src/webapp/app.py`.
- `train.py` dispatches to the hybrid trainer by default and can switch to the transformer trainer with `SER_TRAINER=transformer`.
- When system Python is used, missing dependencies are loaded from the project package set ahead of global packages to keep compiled libraries compatible.

## Saved Models

- `models/cnn_bigru_attention_ensemble.pt`
- `models/cnn_bigru_attention_ensemble_metrics.json`
- `models/label_encoder.pkl`

The compact CNN-BiGRU checkpoint is included for offline inference. The larger Wav2Vec2 transformer checkpoint and legacy checkpoint are excluded; if you add the transformer files locally, the app will prefer them.

## Setup

Install dependencies:

```powershell
.\install.bat
```

Train the default hybrid model:

```powershell
.\run_train.bat
```

Run the web app:

```powershell
.\run_app.bat
```

The app runs at `http://localhost:5000`.

## API Endpoints

- `GET /`
- `GET /health`
- `GET /metrics`
- `POST /predict`
- `POST /predict_array`
