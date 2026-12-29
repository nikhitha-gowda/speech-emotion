import { NavLink, Route, Routes } from 'react-router-dom'
import Home from './pages/Home'
import Detect from './pages/Detect'
import HowItWorks from './pages/HowItWorks'
import About from './pages/About'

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
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/detect" element={<Detect />} />
        <Route path="/how-it-works" element={<HowItWorks />} />
        <Route path="/about" element={<About />} />
      </Routes>
    </div>
  )
}
