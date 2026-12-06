# Speech Emotion Detection System

Final-year speech emotion detection project with a Flask dashboard, browser recording support, and multiple saved model backends.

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
|-- AudioWAV/
|-- docs/
|   `-- reference/
|-- models/
|-- scripts/
|-- src/
|   |-- audio/
|   |-- core/
|   |-- ml/
|   `-- webapp/
`-- tools/
```

Generated folders such as `venv/`, `uploads/`, `__pycache__/`, and `models/feature_cache/` are intentionally not part of the cleaned source tree. The app recreates runtime folders when needed.

## Active Runtime Paths

- `app.py` loads the web server from `src/webapp/app.py`.
- `train.py` dispatches to the hybrid trainer by default and can switch to the transformer trainer with `SER_TRAINER=transformer`.
- `tools/python-runtime/` is kept as the bundled fallback runtime for machines without a usable local Python setup.

## Saved Models

- `models/wav2vec2_emotion_transfer/`
- `models/cnn_bigru_attention_ensemble.pt`
- `models/crnn_log_mel.pt` for legacy compatibility
- `models/label_encoder.pkl` shared by all saved model variants

The web app prefers the transformer checkpoint first, then the CNN-BiGRU ensemble, then the legacy CRNN checkpoint.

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
