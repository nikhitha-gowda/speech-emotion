import { lazy, Suspense } from 'react'
import { NavLink, Route, Routes } from 'react-router-dom'

const Home = lazy(() => import('./pages/Home'))
const Detect = lazy(() => import('./pages/Detect'))
const HowItWorks = lazy(() => import('./pages/HowItWorks'))
const About = lazy(() => import('./pages/About'))

export default function App() {
  return (
    <div className="app-shell">
      <header className="nav">
        <NavLink className="brand" to="/" aria-label="Voice Alive home">
          <span className="brand-mark" />
          <span>VOICE <b>ALIVE</b></span>
        </NavLink>
        <nav aria-label="Primary navigation">
          <NavLink to="/">Home</NavLink>
          <NavLink to="/detect">Detect</NavLink>
          <NavLink to="/how-it-works">How it works</NavLink>
          <NavLink to="/about">About</NavLink>
        </nav>
      </header>
      <Suspense fallback={null}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/detect" element={<Detect />} />
          <Route path="/how-it-works" element={<HowItWorks />} />
          <Route path="/about" element={<About />} />
        </Routes>
      </Suspense>
    </div>
  )
}
