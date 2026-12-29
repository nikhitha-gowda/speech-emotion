Speech Emotion Detection System

A web app that detects emotion from speech. Upload an audio file or record in the browser, and it estimates the probability of six emotions: angry, disgust, fear, happy, neutral and sad.

<!-- Add a screenshot or short GIF of the Detect page here -->
Results
Model	Test accuracy	Test macro F1
Wav2Vec2 (transfer learning)	78.3%	0.782

Measured on a held-out test set.

Dataset

CREMA-D: 7,442 audio clips across the six emotions. Place the audio files under dataset/AudioWAV/.

How it works
Input: an uploaded file or browser recording is converted to mono audio at the model's sample rate.
Model: the app uses the Wav2Vec2 model in models/wav2vec2_emotion_transfer/ (16 kHz, 6-second window). If that folder is missing, it falls back to the CNN-BiGRU checkpoint tracked in the repository.
Output: the most likely emotion is shown with its confidence.
Tech stack

Python, PyTorch, Librosa, FastAPI, Flask, React and Vite.

Setup

The commands below are for Windows PowerShell. You need Python 3.12 and Node.js.

powershell
git clone <your-repo-url> speech-emotion
cd speech-emotion
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Run the app (React and FastAPI)

Start the backend from the project root:

powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000

In a second terminal, from the project root, start the frontend:

powershell
cd frontend
npm.cmd install
npm.cmd run dev -- --host 127.0.0.1
App: http://localhost:5173
API docs: http://localhost:8000/docs

Vite forwards /api requests to the backend, so start the backend first.

Flask dashboard (alternative)
powershell
.\.venv\Scripts\python.exe app.py
Training

Train the default hybrid model:

powershell
.\.venv\Scripts\python.exe train.py

Train the transformer model:

powershell
$env:SER_TRAINER="transformer"
.\.venv\Scripts\python.exe train.py
API endpoints
Method	Route
GET	/api/health
GET	/api/model
POST	/api/predict
POST	/api/predict-array
Project structure
text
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

The app recreates runtime folders such as uploads/ and models/feature_cache/ when needed.

Deployment

Host the frontend and backend separately:

Frontend: deploy to Vercel with the project root set to frontend/.
Backend: use a container host with enough memory and disk. The PyTorch runtime and model exceed Vercel's 500 MB function limit. If the host needs a start command, use uvicorn main:app --host 0.0.0.0 --port $PORT.
Where	Environment variable
Frontend	VITE_API_BASE_URL=https://<your-backend-host> (without /api)
Backend	CORS_ORIGINS=https://<your-frontend-domain>

Set the frontend variable before building, then redeploy. Leave it unset for local development.

If the Detect page says "Could not reach the model API", check that https://<your-backend-host>/api/health opens and that CORS_ORIGINS exactly matches the frontend's scheme and hostname.