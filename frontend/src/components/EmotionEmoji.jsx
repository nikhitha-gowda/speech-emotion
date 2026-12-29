import { useMemo, useRef } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls, Sparkles } from '@react-three/drei'
import { BackSide, CanvasTexture, SRGBColorSpace, Vector3 } from 'three'

const moods = {
  angry: { face: '😠', color: '#ff5874' },
  disgust: { face: '🤢', color: '#9bd66b' },
  fear: { face: '😨', color: '#bd9aff' },
  happy: { face: '😄', color: '#ffd36e' },
  neutral: { face: '😐', color: '#82e8c7' },
  sad: { face: '😢', color: '#77b5ff' },
}

function MoodAccents({ emotion }) {
  if (emotion === 'happy') {
    return (
      <group>
        {Array.from({ length: 7 }, (_, index) => {
          const angle = Math.PI + (index / 6) * Math.PI
          return (
            <mesh
              key={index}
              position={[Math.cos(angle) * 1.38, Math.sin(angle) * 1.28, 0.18]}
              rotation={[0, 0, angle - Math.PI / 2]}
              scale={[0.16, 0.25, 0.08]}
            >
              <sphereGeometry args={[1, 24, 24]} />
              <meshPhysicalMaterial color={index % 2 ? '#fff1aa' : '#ffc95e'} emissive="#ffc95e" emissiveIntensity={0.45} roughness={0.28} />
            </mesh>
          )
        })}
      </group>
    )
  }

  if (emotion === 'angry') {
    return (
      <group>
        {Array.from({ length: 10 }, (_, index) => {
          const angle = (index / 10) * Math.PI * 2
          return (
            <mesh
              key={index}
              position={[Math.cos(angle) * 1.42, Math.sin(angle) * 1.42, 0.12]}
              rotation={[0, 0, angle - Math.PI / 2]}
            >
              <coneGeometry args={[0.105, 0.34 + (index % 2) * 0.1, 16]} />
              <meshPhysicalMaterial color={index % 2 ? '#ff8b89' : '#ff4f72'} emissive="#ff3158" emissiveIntensity={0.7} roughness={0.2} />
            </mesh>
          )
        })}
      </group>
    )
  }

  if (emotion === 'sad') {
    return (
      <group>
        {[-0.3, 0.3].map((x, index) => (
          <group key={x} position={[x, -1.32, 0.45]}>
            <mesh position={[0, -0.08, 0]}>
              <sphereGeometry args={[0.09, 24, 24]} />
              <meshPhysicalMaterial color="#b4eaff" emissive="#53bdff" emissiveIntensity={0.8} roughness={0.08} metalness={0.2} />
            </mesh>
            <mesh position={[0, -0.2, 0]} scale={[0.055, 0.13, 0.055]} rotation={[0, 0, index ? 0.08 : -0.08]}>
              <coneGeometry args={[1, 1, 20]} />
              <meshPhysicalMaterial color="#83d5ff" emissive="#4aaeff" emissiveIntensity={0.55} roughness={0.12} />
            </mesh>
          </group>
        ))}
      </group>
    )
  }

  if (emotion === 'fear') {
    return (
      <group>
        {Array.from({ length: 6 }, (_, index) => {
          const angle = (index / 6) * Math.PI * 2
          return (
            <mesh key={index} position={[Math.cos(angle) * 1.5, Math.sin(angle) * 1.5, 0]}>
              <octahedronGeometry args={[0.075, 0]} />
              <meshPhysicalMaterial color="#e1caff" emissive="#bd9aff" emissiveIntensity={1} roughness={0.15} />
            </mesh>
          )
        })}
      </group>
    )
  }

  if (emotion === 'disgust') {
    return (
      <group>
        {Array.from({ length: 9 }, (_, index) => {
          const angle = (index / 9) * Math.PI * 2
          const radius = index % 2 ? 1.48 : 1.68
          return (
            <mesh key={index} position={[Math.cos(angle) * radius, Math.sin(angle) * radius, 0.12]}>
              <sphereGeometry args={[index % 3 ? 0.07 : 0.11, 20, 20]} />
              <meshPhysicalMaterial color={index % 2 ? '#d5ef8c' : '#8be18b'} emissive="#60c77a" emissiveIntensity={0.6} roughness={0.24} />
            </mesh>
          )
        })}
      </group>
    )
  }

  return (
    <group position={[0, 1.48, 0]}>
      <mesh rotation={[Math.PI / 2.8, 0, 0]}>
        <torusGeometry args={[0.36, 0.025, 12, 72]} />
        <meshBasicMaterial color="#c6ffeb" transparent opacity={0.78} />
      </mesh>
      <mesh position={[0, 0.12, 0.05]}>
        <sphereGeometry args={[0.06, 20, 20]} />
        <meshBasicMaterial color="#eafff8" />
      </mesh>
    </group>
  )
}

function EmojiBody({ emotion = 'neutral', volume = 0.2, pitch = 0.5 }) {
  const group = useRef()
  const mood = moods[emotion] || moods.neutral
  const texture = useMemo(() => {
    const canvas = document.createElement('canvas')
    canvas.width = 512
    canvas.height = 512
    const context = canvas.getContext('2d')
    context.clearRect(0, 0, canvas.width, canvas.height)
    const glow = context.createRadialGradient(256, 256, 55, 256, 256, 245)
    glow.addColorStop(0, 'rgba(255,255,255,0.22)')
    glow.addColorStop(0.62, 'rgba(255,255,255,0.07)')
    glow.addColorStop(1, 'rgba(255,255,255,0)')
    context.fillStyle = glow
    context.fillRect(0, 0, canvas.width, canvas.height)
    context.textAlign = 'center'
    context.textBaseline = 'middle'
    context.font = '380px "Apple Color Emoji", "Segoe UI Emoji", "Noto Color Emoji", sans-serif'
    context.shadowColor = mood.color
    context.shadowBlur = 34
    context.fillText(mood.face, 256, 260)
    const result = new CanvasTexture(canvas)
    result.colorSpace = SRGBColorSpace
    return result
  }, [mood.face])

  useFrame(({ clock }, delta) => {
    if (!group.current) return
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const breath = 1 + Math.sin(clock.elapsedTime * 1.5) * 0.025 + volume * 0.08
    group.current.scale.lerp(new Vector3(breath, breath, breath), reduced ? 1 : 0.08)
    if (!reduced) {
      group.current.rotation.y = Math.sin(clock.elapsedTime * 0.32) * (0.12 + pitch * 0.08)
      group.current.rotation.x = emotion === 'fear' ? Math.sin(clock.elapsedTime * 12) * 0.025 : 0
      group.current.rotation.z = emotion === 'sad' ? -0.07 : 0
    }
    group.current.rotation.y += delta * 0.02
  })

  return (
    <group ref={group}>
      <mesh>
        <sphereGeometry args={[1.15, 64, 64]} />
        <meshPhysicalMaterial
          color={mood.color}
          emissive={mood.color}
          emissiveIntensity={0.48}
          roughness={0.24}
          metalness={0.12}
          clearcoat={1}
          clearcoatRoughness={0.18}
          iridescence={0.48}
          iridescenceIOR={1.25}
        />
      </mesh>
      <mesh scale={1.04}>
        <sphereGeometry args={[1.15, 48, 48]} />
        <meshBasicMaterial color={mood.color} transparent opacity={0.055} side={BackSide} />
      </mesh>
      <mesh position={[0, 0, 1.12]}>
        <planeGeometry args={[1.5, 1.5]} />
        <meshBasicMaterial map={texture} transparent depthWrite={false} />
      </mesh>
      {[1.55, 1.82].map((radius, index) => (
        <mesh key={radius} rotation={[Math.PI / 2, 0, index * 0.7]}>
          <torusGeometry args={[radius, 0.008, 8, 96]} />
          <meshBasicMaterial color={mood.color} transparent opacity={0.24 - index * 0.06} />
        </mesh>
      ))}
      <MoodAccents emotion={emotion} />
      <Sparkles count={45} scale={4} size={2} speed={0.25} color={mood.color} />
    </group>
  )
}

export default function EmotionEmoji({ emotion = 'neutral', volume = 0.2, pitch = 0.5 }) {
  return (
    <Canvas dpr={[1, 1.5]} camera={{ position: [0, 0, 5], fov: 42 }} gl={{ alpha: true, antialias: true }}>
      <ambientLight intensity={0.65} />
      <pointLight position={[3, 4, 4]} intensity={16} color="#ffffff" />
      <pointLight position={[-3, -2, 2]} intensity={10} color={moods[emotion]?.color || moods.neutral.color} />
      <EmojiBody emotion={emotion} volume={volume} pitch={pitch} />
      <OrbitControls enablePan={false} enableZoom={false} rotateSpeed={0.45} />
    </Canvas>
  )
}
