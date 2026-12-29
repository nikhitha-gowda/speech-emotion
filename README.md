# Speech Emotion Detection System

A web app that estimates emotion from speech. Upload an audio file or record in your browser to get a prediction across six emotions: angry, disgust, fear, happy, neutral, and sad.

## Results

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| Wav2Vec2 (transfer learning) | 78.3% | 0.782 |

Results were measured on a held-out test set.

## Dataset

This project uses CREMA-D, which contains 7,442 audio clips across the six emotions. Place the audio files in `dataset/AudioWAV/`.

## How it works

1. **Input:** An uploaded file or browser recording is converted to mono audio at the model's sample rate.
2. **Model:** The app uses the Wav2Vec2 model in `models/wav2vec2_emotion_transfer/` (16 kHz, 6-second window). If that folder is missing, it falls back to the CNN-BiGRU checkpoint tracked in the repository.
3. **Output:** The app displays the most likely emotion and its confidence.

## Tech stack

Python, PyTorch, Librosa, FastAPI, Flask, React, and Vite.

## Setup

The commands below are for Windows PowerShell. Install Python 3.12 and Node.js first.

Clone the repository and install the Python dependencies:

```powershell
git clone <your-repository-url> speech-emotion
cd speech-emotion
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Replace `<your-repository-url>` with the URL of your GitHub repository.

## Run the app (React and FastAPI)

Start the backend from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the frontend:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev -- --host 127.0.0.1
```

- App: [http://localhost:5173](http://localhost:5173)
- API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

Vite forwards `/api` requests to the backend, so start the backend first.

### Flask dashboard (alternative)

From the project root, run:

```powershell
.\.venv\Scripts\python.exe app.py
```

## Training

Train the default hybrid model:

```powershell
.\.venv\Scripts\python.exe train.py
```

Train the transformer model:

```powershell
$env:SER_TRAINER="transformer"
.\.venv\Scripts\python.exe train.py
```

## API endpoints

| Method | Route |
| --- | --- |
| `GET` | `/api/health` |
| `GET` | `/api/model` |
| `POST` | `/api/predict` |
| `POST` | `/api/predict-array` |

## Project structure

```text
speech-emotion/
|-- app.py              # Flask entry point
|-- main.py             # FastAPI entry point for hosting
|-- train.py
|-- requirements.txt
|-- pyproject.toml
|-- backend/
|   |-- api.py          # FastAPI app
|   `-- src/
|       |-- audio/
|       |-- core/
|       |-- ml/
|       `-- webapp/     # Flask app
|-- frontend/
|   |-- static/
|   `-- templates/
|-- dataset/
|   `-- AudioWAV/
|-- readme/
|   `-- docs/
`-- models/
```

The app recreates runtime folders such as `uploads/` and `models/feature_cache/` when needed.

## Deployment

Host the frontend and backend separately:

- **Frontend:** Deploy to Vercel with the project root set to `frontend/`.
- **Backend:** Use a container host with enough memory and disk. The PyTorch runtime and model exceed Vercel's 500 MB function limit. If the host requires a start command, use:

  ```sh
  uvicorn main:app --host 0.0.0.0 --port $PORT
  ```

Configure these environment variables:

| Component | Variable | Value |
| --- | --- | --- |
| Frontend | `VITE_API_BASE_URL` | `https://<your-backend-host>` (without `/api`) |
| Backend | `CORS_ORIGINS` | `https://<your-frontend-domain>` |

Set `VITE_API_BASE_URL` before building the frontend, then redeploy. Leave it unset for local development.

If the Detect page reports **“Could not reach the model API,”** verify that `https://<your-backend-host>/api/health` is reachable and that `CORS_ORIGINS` exactly matches the frontend's scheme and hostname.
