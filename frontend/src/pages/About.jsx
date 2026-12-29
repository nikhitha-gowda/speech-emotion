import { useEffect, useState } from 'react'
import { API_BASE_URL } from '../config'

export default function About() {
  const [model, setModel] = useState(null)
  useEffect(() => {
    if (!API_BASE_URL) return
    fetch(`${API_BASE_URL}/api/model`)
      .then((response) => response.ok ? response.json() : null)
      .then(setModel)
      .catch(() => setModel(null))
  }, [])

  const testMetrics = model?.metrics?.test_metrics
  const dataset = model?.metrics?.dataset
  return (
    <main className="about-page">
      <header>
        <p className="eyebrow">About the system</p>
        <h1>Built to listen.<br /><em>Designed to feel.</em></h1>
      </header>
      <section className="metric-grid">
        <article><span>Dataset</span><strong>{dataset?.total_samples?.toLocaleString() || '7442'}</strong><p>audio samples</p></article>
        <article><span>Test accuracy</span><strong>{testMetrics ? `${(testMetrics.accuracy * 100).toFixed(1)}%` : '78.3%'}</strong><p>held-out evaluation</p></article>
        <article><span>Test macro F1</span><strong>{testMetrics ? testMetrics.macro_f1.toFixed(3) : '0.782'}</strong><p>balanced across classes</p></article>
        <article><span>Architecture</span><strong>{model?.metadata?.architecture || 'Wav2Vec2'}</strong><p>trained model</p></article>
      </section>
      <section className="about-grid">
        <article>
          <span>01 / Dataset</span>
          <h2>Six spoken emotions</h2>
          <p>{dataset?.labels?.join(' · ') || 'Angry · Disgust · Fear · Happy · Neutral · Sad'}</p>
        </article>
        <article>
          <span>02 / Input</span>
          <h2>{model?.sample_rate?.toLocaleString() || '16,000'} Hz</h2>
          <p>{model?.clip_length_seconds || 6}-second clip windows, normalized mono audio.</p>
        </article>
        <article>
          <span>03 / Team</span>
          <h2>Project team</h2>
          <p>Team names and roles can be added here.</p>
        </article>
      </section>
    </main>
  )
}
