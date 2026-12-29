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

The app prefers `models/wav2vec2_emotion_transfer/` when that local checkpoint is present; otherwise it falls back to the tracked CNN-BiGRU checkpoint. The frontend reads the selected model's sample rate and clip length from the API. The saved models recognize angry, disgust, fear, happy, neutral, and sad.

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

Open `http://localhost:5173`. The frontend sends `/api` requests through Vite's development proxy to FastAPI at `http://127.0.0.1:8000`, so start the backend first. The FastAPI documentation is at `http://localhost:8000/docs`.

### Deploying the frontend on Vercel

Do not deploy the FastAPI model backend as a Vercel Function: the PyTorch runtime and model exceed Vercel's 500 MB function bundle limit. Deploy the frontend with Vercel's project root set to `frontend/`, and deploy FastAPI separately on a container-capable host with enough memory and disk for the model.

For a Vercel backend project, set the project root to the repository root. `pyproject.toml` explicitly configures the entrypoint as `backend.api:app`, and root `main.py` also exports the app for hosts that use conventional entrypoint autodetection. If another container host requires a start command, use `uvicorn main:app --host 0.0.0.0 --port $PORT`.

This entrypoint configuration only resolves app discovery. Vercel still runs the backend as a serverless function; the PyTorch dependencies and model checkpoint exceed Vercel's 500 MB function bundle limit, so use a container-capable host for this model.

Set these deployment environment variables:

- Vercel frontend: `VITE_API_BASE_URL=https://<your-backend-host>` (the public FastAPI base URL, without `/api`)
- Backend: `CORS_ORIGINS=https://<your-frontend-domain>`

Set the Vercel environment variable before building, then redeploy. For local development, leave `VITE_API_BASE_URL` unset; Vite proxies `/api` requests to the local FastAPI server. If the deployed Detect page reports "Could not reach the model API", check that `https://<your-backend-host>/api/health` opens and that `CORS_ORIGINS` exactly matches the deployed frontend origin (scheme and hostname only, no route). Vercel will return 404 for `/api/health` until the FastAPI backend is deployed separately; the frontend URL alone cannot serve model predictions.


## API Endpoints

- `GET /api/health`
- `GET /api/model`
- `POST /api/predict`
- `POST /api/predict-array`
