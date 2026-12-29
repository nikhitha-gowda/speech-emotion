# Speech Emotion Detection System

Speech emotion detection project with a Flask dashboard, browser recording support, and saved model backends.

## Project Root

```text
speech-emotion/
|-- app.py
|-- train.py
|-- requirements.txt
|-- backend/
|   `-- src/
|       |-- audio/
|       |-- core/
|       `-- ml/
|-- frontend/
|   |-- static/
|   `-- templates/
|-- dataset/
|   `-- AudioWAV/
|-- readme/
|   `-- docs/
|-- models/
```

Place training audio under `dataset/AudioWAV/`. The app recreates runtime folders such as `uploads/` and `models/feature_cache/` when needed.

## Active Runtime Paths

- `app.py` loads the web server from `backend/src/webapp/app.py`.
- `train.py` dispatches to the hybrid trainer by default and can switch to the transformer trainer with `SER_TRAINER=transformer`.

## Active Model

The app loads the existing `models/wav2vec2_emotion_transfer/` checkpoint when present, with its saved metrics and shared label encoder. Its input is mono audio at 16 kHz, evaluated in overlapping 6-second windows. The saved model recognizes angry, disgust, fear, happy, neutral, and sad.

## Setup

Create a virtual environment and install dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Train the default hybrid model:

```powershell
python train.py
```

Run the web app:

```powershell
python app.py
```

## React and FastAPI app

Open this project in VS Code. In one terminal, install and start the backend:

```powershell
cd C:\Users\nikhi\Downloads\speech-emotion\speech-emotion
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, install and start the frontend:

```powershell
cd C:\Users\nikhi\Downloads\speech-emotion\speech-emotion\frontend
npm.cmd install
npm.cmd run dev -- --host 127.0.0.1
```

Open `http://localhost:5173`. The FastAPI documentation is at `http://localhost:8000/docs`.


## API Endpoints

- `GET /api/health`
- `GET /api/model`
- `POST /api/predict`
- `POST /api/predict-array`
