import { useMemo, useRef } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls, Sparkles } from '@react-three/drei'
import * as THREE from 'three'

const emotionColors = {
  happy: '#ffd166',
  sad: '#63a4ff',
  angry: '#ff4d6d',
  fear: '#bd8cff',
  neutral: '#79f2c0',
  disgust: '#8dd14f',
}

function Organism({ emotion = 'neutral', volume = 0.2, pitch = 0.5 }) {
  const group = useRef()
  const mesh = useRef()
  const rings = useRef([])
  const color = emotionColors[emotion] || '#79f2c0'
  const reduced = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

  const particles = useMemo(() => {
    const count = 900
    const positions = new Float32Array(count * 3)
    for (let i = 0; i < count; i++) {
      const theta = Math.random() * Math.PI * 2
      const phi = Math.acos(2 * Math.random() - 1)
      const radius = 1.25 + (Math.random() - 0.5) * 0.22
      positions[i * 3] = radius * Math.sin(phi) * Math.cos(theta)
      positions[i * 3 + 1] = radius * Math.sin(phi) * Math.sin(theta)
      positions[i * 3 + 2] = radius * Math.cos(phi)
    }
    return positions
  }, [])

  useFrame(({ clock }, delta) => {
    if (!group.current) return
    const t = clock.elapsedTime
    const breathe = 1 + volume * 0.18 + Math.sin(t * 1.4) * 0.025
    const shake = emotion === 'fear' ? Math.sin(t * 24) * 0.018 : 0
    group.current.scale.lerp(new THREE.Vector3(breathe + shake, breathe - shake, breathe), reduced ? 1 : 0.08)
    if (mesh.current) {
      mesh.current.rotation.y += reduced ? 0 : delta * (0.08 + pitch * 0.14)
      mesh.current.rotation.z = emotion === 'sad' ? -0.12 : emotion === 'angry' ? Math.sin(t * 2) * 0.03 : 0
    }
    rings.current.forEach((ring, index) => {
      if (!ring) return
      ring.scale.setScalar(1 + Math.sin(t * 1.3 - index * 0.8) * volume * 0.14)
      ring.material.opacity = 0.16 + volume * 0.2
    })
  })

  return (
    <group ref={group} position={[0, emotion === 'sad' ? -0.15 : 0, 0]}>
      <mesh ref={mesh}>
        <icosahedronGeometry args={[1.05, emotion === 'angry' ? 3 : 2]} />
        <meshPhysicalMaterial
          color={color}
          emissive={color}
          emissiveIntensity={emotion === 'angry' ? 1.1 : 0.7}
          roughness={0.22}
          metalness={0.08}
          transparent
          opacity={0.42}
          wireframe={emotion === 'disgust'}
        />
      </mesh>
      <points>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[particles, 3]} />
        </bufferGeometry>
        <pointsMaterial color={color} size={emotion === 'angry' ? 0.045 : 0.032} transparent opacity={0.88} sizeAttenuation />
      </points>
      {[1.48, 1.72, 1.96].map((radius, index) => (
        <mesh key={radius} ref={(node) => (rings.current[index] = node)} rotation={[Math.PI / 2, 0, index * 0.7]}>
          <torusGeometry args={[radius, 0.008, 8, 96]} />
          <meshBasicMaterial color={color} transparent opacity={0.22} />
        </mesh>
      ))}
      {emotion === 'happy' && [-0.75, 0, 0.75].map((x) => (
        <mesh key={x} position={[x, 1.12, 0]} rotation={[0, 0, x * 0.3]}>
          <sphereGeometry args={[0.2, 24, 24]} />
          <meshStandardMaterial color="#fff0a8" emissive="#ffd166" emissiveIntensity={0.8} />
        </mesh>
      ))}
      {emotion === 'sad' && [-0.35, 0.35].map((x) => (
        <mesh key={x} position={[x, -1.3, 0]}>
          <sphereGeometry args={[0.08, 16, 16]} />
          <meshStandardMaterial color="#72b7ff" emissive="#72b7ff" emissiveIntensity={0.5} />
        </mesh>
      ))}
      {emotion === 'angry' && [...Array(8)].map((_, index) => {
        const angle = (index / 8) * Math.PI * 2
        return (
          <mesh key={index} position={[Math.cos(angle) * 1.42, Math.sin(angle) * 1.42, 0]} rotation={[0, 0, angle]}>
            <coneGeometry args={[0.12, 0.5, 12]} />
            <meshStandardMaterial color="#ff6b78" emissive="#ff3155" emissiveIntensity={0.9} />
          </mesh>
        )
      })}
      <Sparkles count={emotion === 'neutral' ? 35 : 70} scale={4.2} size={2} speed={0.3} color={color} />
    </group>
  )
}

export default function Creature({ emotion, volume, pitch }) {
  return (
    <Canvas dpr={[1, 1.6]} camera={{ position: [0, 0, 5.2], fov: 42 }} gl={{ alpha: true, antialias: true }}>
      <ambientLight intensity={0.5} />
      <pointLight position={[3, 4, 4]} intensity={18} color="#ffffff" />
      <pointLight position={[-3, -2, 2]} intensity={12} color={emotionColors[emotion] || '#79f2c0'} />
      <Organism emotion={emotion} volume={volume} pitch={pitch} />
      <OrbitControls enablePan={false} enableZoom={false} rotateSpeed={0.55} />
    </Canvas>
  )
}
