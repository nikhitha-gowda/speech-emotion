import { useState } from 'react'
import { motion } from 'framer-motion'
import EmotionEmoji from '../components/EmotionEmoji'

const stages = [
  { step: '01', title: 'The voice', text: 'Microphone or file. The browser preserves the waveform and converts it to the model format.', emotion: 'happy' },
  { step: '02', title: 'The features', text: 'Audio is normalized and represented as log-mel delta channels across a 3-second fallback or 6-second Wav2Vec2 window.', emotion: 'neutral' },
  { step: '03', title: 'The model', text: 'A trained deep-learning classifier reads the signal and estimates a probability for every emotion.', emotion: 'fear' },
  { step: '04', title: 'The feeling', text: 'The most likely emotion becomes a living form, while confidence reveals how certain the prediction is.', emotion: 'sad' },
]

export default function HowItWorks() {
  const [active, setActive] = useState(0)
  return (
    <main className="how-page">
      <div className="how-creature">
        <EmotionEmoji emotion={stages[active].emotion} volume={0.3} pitch={0.5} />
      </div>
      <div className="how-content">
        <p className="eyebrow">Inside the signal</p>
        <h1>Sound becomes<br /><em>expression.</em></h1>
        <div className="stage-list">
          {stages.map((stage, index) => (
            <motion.button
              key={stage.step}
              className={active === index ? 'active' : ''}
              onMouseEnter={() => setActive(index)}
              onFocus={() => setActive(index)}
              onClick={() => setActive(index)}
              whileHover={{ x: 6 }}
            >
              <span>{stage.step}</span>
              <div><h2>{stage.title}</h2><p>{stage.text}</p></div>
            </motion.button>
          ))}
        </div>
      </div>
    </main>
  )
}
