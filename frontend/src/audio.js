export const TARGET_RATE = 16000
export const CLIP_SECONDS = 6

async function resampleAudio(samples, inputRate, targetRate) {
  const mono = new Float32Array(samples)
  const input = new AudioBuffer({ length: mono.length, numberOfChannels: 1, sampleRate: inputRate })
  input.copyToChannel(mono, 0)
  const offline = new OfflineAudioContext(1, Math.ceil(mono.length * targetRate / inputRate), targetRate)
  const source = offline.createBufferSource()
  source.buffer = input
  source.connect(offline.destination)
  source.start()
  const rendered = await offline.startRendering()
  return rendered.getChannelData(0)
}

export async function resampleWindow(
  samples,
  inputRate,
  targetRate = TARGET_RATE,
  clipSeconds = CLIP_SECONDS,
) {
  const rendered = await resampleAudio(samples, inputRate, targetRate)
  const targetLength = Math.round(targetRate * clipSeconds)
  const output = rendered.slice(0, targetLength)
  if (output.length === targetLength) return Array.from(output)
  return Array.from(output).concat(new Array(targetLength - output.length).fill(0))
}

export async function decodeAndResample(file, targetRate = TARGET_RATE) {
  const context = new AudioContext()
  const data = await file.arrayBuffer()
  let decoded
  try {
    decoded = await context.decodeAudioData(data)
  } finally {
    await context.close()
  }

  const mono = new Float32Array(decoded.length)
  for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
    const channelData = decoded.getChannelData(channel)
    for (let index = 0; index < channelData.length; index++) mono[index] += channelData[index] / decoded.numberOfChannels
  }
  return Array.from(await resampleAudio(mono, decoded.sampleRate, targetRate))
}

export function rms(samples) {
  if (!samples.length) return 0
  let sum = 0
  for (const sample of samples) sum += sample * sample
  return Math.sqrt(sum / samples.length)
}
