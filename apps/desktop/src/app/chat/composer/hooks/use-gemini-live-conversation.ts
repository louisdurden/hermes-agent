import { useCallback, useEffect, useRef, useState } from 'react'

import { openGatewaySocket } from '@/api/canonical-protocol'
import { resolveSiblingWsUrl } from '@/lib/sibling-ws-url'
import { notifyError } from '@/store/notifications'

/**
 * Modo de voz en vivo vía Gemini Live — segundo cerebro de Alfred, en paralelo
 * al modo habitual (STT local -> Codex -> TTS, ver use-voice-conversation.ts).
 * FX-142: sin acceso a tools/gbrain todavía, conversación pura de baja
 * latencia con interrupción real manejada por el propio servidor de Gemini.
 *
 * El navegador nunca ve la API key de Google: se conecta al puente local
 * (`/api/voice/gemini-live`, hermes_cli/web_server.py -> agent/gemini_live_bridge.py)
 * con el mismo mecanismo de ticket que ya usa el resto del Desktop.
 */

export type GeminiLiveStatus = 'idle' | 'connecting' | 'listening' | 'speaking' | 'error'

export function useGeminiLiveConversation(profile: string | null) {
  const [status, setStatus] = useState<GeminiLiveStatus>('idle')
  const wsRef = useRef<WebSocket | null>(null)
  const startEpoch = useRef(0)
  const micContextRef = useRef<AudioContext | null>(null)
  const micProcessorRef = useRef<ScriptProcessorNode | null>(null)
  const micStreamRef = useRef<MediaStream | null>(null)
  const playContextRef = useRef<AudioContext | null>(null)
  const nextPlayAtRef = useRef(0)
  const scheduledSourcesRef = useRef<AudioBufferSourceNode[]>([])
  const runningRef = useRef(false)
  const voicedRef = useRef(false)
  const interruptionFrameAt = useRef<number | null>(null)

  const stopAllScheduledAudio = useCallback(() => {
    for (const source of scheduledSourcesRef.current) {
      try {
        source.onended = null
        source.stop()
      } catch {
        // ya terminó / ya estaba detenida
      }
    }

    scheduledSourcesRef.current = []
    nextPlayAtRef.current = playContextRef.current?.currentTime ?? 0
  }, [])

  const playPcmChunk = useCallback((int16: Int16Array, sampleRate: number) => {
    if (!playContextRef.current) {
      playContextRef.current = new AudioContext({ sampleRate })
    }

    const context = playContextRef.current
    const buffer = context.createBuffer(1, int16.length, sampleRate)
    const channel = buffer.getChannelData(0)

    for (let i = 0; i < int16.length; i += 1) {
      channel[i] = int16[i] / 32_768
    }

    const source = context.createBufferSource()
    source.buffer = buffer
    source.connect(context.destination)

    const startAt = Math.max(context.currentTime + 0.02, nextPlayAtRef.current)
    source.start(startAt)
    nextPlayAtRef.current = startAt + buffer.duration
    scheduledSourcesRef.current.push(source)
    setStatus('speaking')

    source.onended = () => {
      scheduledSourcesRef.current = scheduledSourcesRef.current.filter((s) => s !== source)

      if (scheduledSourcesRef.current.length === 0) {
        setStatus('listening')
      }
    }
  }, [])

  const startMic = useCallback((ws: WebSocket) => {
    void (async () => {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }
      })

      micStreamRef.current = stream

      const context = new AudioContext()
      micContextRef.current = context

      const source = context.createMediaStreamSource(stream)
      const processor = context.createScriptProcessor(1_024, 1, 1)
      micProcessorRef.current = processor

      source.connect(processor)
      processor.connect(context.destination)

      processor.onaudioprocess = (event) => {
        if (!runningRef.current || ws.readyState !== WebSocket.OPEN) {
          return
        }

        const input = event.inputBuffer.getChannelData(0)
        const ratio = context.sampleRate / 16_000
        const outLength = Math.floor(input.length / ratio)
        const out = new Int16Array(outLength)
        let energy = 0

        for (let i = 0; i < outLength; i += 1) {
          const s = Math.max(-1, Math.min(1, input[Math.floor(i * ratio)]))
          out[i] = s < 0 ? s * 0x80_00 : s * 0x7f_ff
          energy += s * s
        }
        // Estimate onset from the captured block while output is queued. This
        // is a local timing marker, not Gemini's speech detector.
        const voiced = outLength > 0 && energy / outLength >= 0.015 ** 2
        if (voiced && !voicedRef.current && scheduledSourcesRef.current.length > 0) {
          interruptionFrameAt.current = performance.now()
        }
        voicedRef.current = voiced

        const bytes = new Uint8Array(out.buffer)
        let binary = ''

        for (let i = 0; i < bytes.length; i += 1) {
          binary += String.fromCharCode(bytes[i])
        }

        ws.send(
          JSON.stringify({ realtimeInput: { audio: { data: btoa(binary), mimeType: 'audio/pcm;rate=16000' } } })
        )
      }

      setStatus('listening')
    })().catch((error) => notifyError(error, 'No pude activar el micrófono para el modo de voz en vivo.'))
  }, [])

  const stopMic = useCallback(() => {
    interruptionFrameAt.current = null
    voicedRef.current = false
    if (micProcessorRef.current) {
      try {
        micProcessorRef.current.disconnect()
      } catch {
        // ya desconectado
      }

      micProcessorRef.current = null
    }

    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((track) => track.stop())
      micStreamRef.current = null
    }
  }, [])

  const end = useCallback(() => {
    startEpoch.current += 1
    runningRef.current = false
    stopAllScheduledAudio()
    stopMic()

    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }

    setStatus('idle')
  }, [stopAllScheduledAudio, stopMic])

  useEffect(() => end, [end, profile])

  const start = useCallback(async () => {
    const epoch = ++startEpoch.current
    setStatus('connecting')
    const wsUrl = await resolveSiblingWsUrl({ profile }, '/api/audio/gemini-live').catch(() => null)

    if (epoch !== startEpoch.current) {
      return
    }

    if (!wsUrl) {
      setStatus('error')
      notifyError(new Error('No pude resolver la conexión de Gemini Live'), 'Modo de voz en vivo no disponible.')

      return
    }

    runningRef.current = true

    const ws = openGatewaySocket(wsUrl)
    wsRef.current = ws

    ws.onmessage = (event) => {
      if (wsRef.current !== ws) {return}

      let data: {
        setupComplete?: object
        error?: string
        serverContent?: { modelTurn?: { parts?: Array<{ inlineData?: { data?: string; mimeType?: string } }> }; interrupted?: boolean }
        type?: string
      }

      try {
        data = JSON.parse(typeof event.data === 'string' ? event.data : '{}')
      } catch {
        return
      }

      if (data.setupComplete) {void startMic(ws)}

      if (data.type === 'bridge_error') {
        setStatus('error')
        notifyError(
          new Error(data.error || 'gemini-live bridge error'),
          data.error ? `El puente de voz en vivo falló: ${data.error}` : 'El puente de voz en vivo falló del lado del servidor.'
        )

        return
      }

      if (data.serverContent?.interrupted) {
        const signalAt = performance.now()
        const frameAt = interruptionFrameAt.current
        interruptionFrameAt.current = null
        const queued = scheduledSourcesRef.current.length
        stopAllScheduledAudio()
        const stopMs = Math.round(performance.now() - signalAt)
        const frameMs = frameAt === null ? null : Math.round(signalAt - frameAt)
        const capture = frameMs !== null && frameMs >= 0 && frameMs <= 5000 ? frameMs : 'na'
        console.info(`[gemini-live-interruption] frame_to_signal_ms=${capture} signal_to_stop_ms=${stopMs} queued_sources=${queued}`)
        setStatus('listening')

        return
      }

      const parts = data.serverContent?.modelTurn?.parts

      if (parts) {
        for (const part of parts) {
          if (part.inlineData?.data) {
            const binary = atob(part.inlineData.data)
            const bytes = new Uint8Array(binary.length)

            for (let i = 0; i < binary.length; i += 1) {
              bytes[i] = binary.charCodeAt(i)
            }

            const rate = Number(part.inlineData.mimeType?.match(/rate=(\d+)/)?.[1] ?? 24_000)

            playPcmChunk(new Int16Array(bytes.buffer), rate)
          }
        }
      }
    }

    ws.onerror = () => {
      if (wsRef.current === ws) {setStatus('error')}
    }

    ws.onclose = () => {
      if (wsRef.current !== ws) {return}
      wsRef.current = null
      stopAllScheduledAudio()
      stopMic()
      runningRef.current = false
      setStatus('idle')
    }
  }, [playPcmChunk, profile, startMic, stopAllScheduledAudio, stopMic])

  return { end, start, status }
}
