import { useState } from 'react'
import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import EmotionEmoji from '../components/EmotionEmoji'

const moods = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad']

export default function Home() {
  const [emotion, setEmotion] = useState('neutral')
  return (
    <main className="home-page">
      <section className="copy-panel">
        <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="eyebrow">Speech emotion interface</motion.p>
        <motion.h1 initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.7 }}>
          Your voice<br />is <em>alive.</em>
        </motion.h1>
        <p>Listen to a feeling take shape. Every signal becomes a living form.</p>
        <Link className="primary-button" to="/detect">Let it listen <span>↗</span></Link>
      </section>
      <section className="creature-stage" aria-label="Interactive emotion creature">
        <EmotionEmoji emotion={emotion} volume={0.3} pitch={0.5} />
        <div className="stage-orbit" />
      </section>
      <motion.div className="mood-dock" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
        {moods.map((mood) => (
          <button key={mood} className={emotion === mood ? 'active' : ''} onClick={() => setEmotion(mood)}>
            <span className={`mood-dot ${mood}`} />
            {mood}
          </button>
        ))}
      </motion.div>
      <div className="sound-index">06 <span>EMOTIONS</span></div>
    </main>
  )
}
