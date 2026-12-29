import { useEffect, useRef, useState } from 'react'
import EmotionEmoji from '../components/EmotionEmoji'
import { CLIP_SECONDS, decodeAndResample, resampleWindow, rms } from '../audio'
import { API_BASE_URL, API_CONFIGURATION_ERROR } from '../config'
const ALLOWED_AUDIO_TYPES = new Set(['wav', 'mp3', 'm4a', 'flac', 'ogg'])
const MAX_FILE_BYTES = 10 * 1024 * 1024

export default function Detect() {
  const [mode, setMode] = useState('upload')
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [recording, setRecording] = useState(false)
  const [model, setModel] = useState(null)
  const recorderRef = useRef(null)
  const streamRef = useRef(null)

  useEffect(() => {
    if (API_CONFIGURATION_ERROR) {
      setError(API_CONFIGURATION_ERROR)
      return () => stopRecording()
    }
    fetch(`${API_BASE_URL}/api/model`)
      .then(async (response) => {
        const payload = await response.json()
        if (!response.ok) throw new Error(payload.detail || 'Model backend unavailable.')
        return payload
      })
      .then(setModel)
      .catch((err) => setError(
        `Could not reach the model API. Check VITE_API_BASE_URL, that the backend is public, and that CORS_ORIGINS includes this frontend's exact origin. ${err.message}`,
      ))
    return () => stopRecording()
  }, [])

  function commitResult(payload) {
    setResult(payload)
    setHistory((items) => [{ emotion: payload.predicted_emotion, confidence: payload.confidence }, ...items].slice(0, 8))
  }

  async function predictSamples(samples) {
    if (API_CONFIGURATION_ERROR) {
      setError(API_CONFIGURATION_ERROR)
      return
    }
    if (rms(samples) < 0.01) {
      setError('No audible voice detected. Move closer or try again.')
      return
    }
    setBusy(true)
    setError('')
    try {
      const response = await fetch(`${API_BASE_URL}/api/predict-array`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ audio_data: samples, sample_rate: model?.sample_rate || 16000 }),
      })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Prediction failed.')
      commitResult(payload)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function handleFile(event) {
    const file = event.target.files?.[0]
    if (!file) return
    const extension = file.name.split('.').pop()?.toLowerCase()
    if (!extension || !ALLOWED_AUDIO_TYPES.has(extension)) {
      setError('Unsupported audio format. Choose WAV, MP3, M4A, FLAC, or OGG.')
      event.target.value = ''
      return
    }
    if (file.size > MAX_FILE_BYTES) {
      setError('The selected audio file is larger than 10 MB.')
      event.target.value = ''
      return
    }
    setBusy(true)
    setError('')
    try {
      const samples = await decodeAndResample(file, model?.sample_rate || 16000)
      await predictSamples(samples)
    } catch (err) {
      setError(err.message || 'This audio file could not be decoded.')
    } finally {
      setBusy(false)
    }
  }

  async function startRecording() {
    setError('')
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Microphone access is not supported by this browser.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream
      const context = new AudioContext()
      const source = context.createMediaStreamSource(stream)
      const processor = context.createScriptProcessor(4096, 1, 1)
      const silence = context.createGain()
      silence.gain.value = 0
      let chunks = []
      let collected = 0
      let inFlight = false
      const clipSeconds = model?.clip_length_seconds || CLIP_SECONDS
      const targetSampleRate = model?.sample_rate || 16000
      const windowLength = Math.round(context.sampleRate * clipSeconds)
      const stepLength = Math.floor(windowLength / 2)

      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0)
        const chunk = new Float32Array(input)
        chunks.push(chunk)
        collected += chunk.length
        if (collected < windowLength || inFlight) return

        const window = new Float32Array(collected)
        let offset = 0
        for (const part of chunks) {
          window.set(part, offset)
          offset += part.length
        }
        const windowSamples = window.slice(collected - windowLength)
        const tail = window.slice(collected - stepLength)
        chunks = [tail]
        collected = tail.length
        inFlight = true
        resampleWindow(windowSamples, context.sampleRate, targetSampleRate, clipSeconds)
          .then(predictSamples)
          .catch((err) => setError(err.message || 'The live audio window could not be analyzed.'))
          .finally(() => { inFlight = false })
      }
      source.connect(processor)
      processor.connect(silence)
      silence.connect(context.destination)
      recorderRef.current = { stop: () => { processor.disconnect(); source.disconnect(); silence.disconnect(); context.close() } }
      setRecording(true)
    } catch (err) {
      setError(err.name === 'NotAllowedError'
        ? 'Microphone permission was blocked. Allow microphone access in browser settings.'
        : 'The microphone could not be started.')
    }
  }

  function stopRecording() {
    recorderRef.current?.stop()
    streamRef.current?.getTracks().forEach((track) => track.stop())
    recorderRef.current = null
    streamRef.current = null
    setRecording(false)
  }

  const emotion = result?.predicted_emotion || 'neutral'
  const probabilities = result?.all_emotions
    ? Object.entries(result.all_emotions).sort((a, b) => b[1] - a[1])
    : []

  return (
    <main className="detect-page">
      <section className="detect-creature">
        <EmotionEmoji emotion={emotion} volume={result?.confidence || 0.16} pitch={0.5} />
        {busy && <div className="scanning"><span /> Listening</div>}
        <div className="live-status"><span className={recording ? 'pulse' : ''} /> {recording ? 'LIVE' : 'READY'}</div>
      </section>
      <section className="detect-panel">
        <div className="mode-switch">
          <button className={mode === 'upload' ? 'active' : ''} onClick={() => setMode('upload')}>Upload</button>
          <button className={mode === 'live' ? 'active' : ''} onClick={() => setMode('live')}>Live voice</button>
        </div>
        {mode === 'upload' ? (
          <label className="drop-zone">
            <input type="file" accept=".wav,.mp3,.m4a,.flac,.ogg,audio/wav,audio/mpeg,audio/mp4,audio/flac,audio/ogg" onChange={handleFile} />
            <span className="upload-icon">＋</span>
            <strong>Drop a voice sample</strong>
            <small>WAV, MP3, M4A, FLAC or OGG · 10 MB max</small>
          </label>
        ) : (
          <button className={`mic-button ${recording ? 'recording' : ''}`} onClick={recording ? stopRecording : startRecording}>
            <span>{recording ? '■' : '●'}</span>
            {recording ? 'Stop listening' : 'Start listening'}
          </button>
        )}
        {error && <div className="error-message" role="alert">{error}</div>}
        {result && (
          <div className="prediction">
            <div className="prediction-title">
              <div>
                <span>Detected emotion</span>
                <h2>{emotion}</h2>
              </div>
              <strong>{Math.round(result.confidence * 100)}%</strong>
            </div>
            <div className="confidence-list">
              {probabilities.map(([label, value]) => (
                <div className="confidence-row" key={label}>
                  <span>{label}</span>
                  <div><i style={{ width: `${value * 100}%` }} /></div>
                  <b>{Math.round(value * 100)}%</b>
                </div>
              ))}
            </div>
          </div>
        )}
        {history.length > 1 && (
          <div className="echo-history">
            <span>Recent voice</span>
            <div>{history.map((item, index) => <i key={index} title={`${item.emotion} ${Math.round(item.confidence * 100)}%`} />)}</div>
          </div>
        )}
      </section>
    </main>
  )
}
