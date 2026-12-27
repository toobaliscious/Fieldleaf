import { useEffect, useRef, useState, type FormEvent } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { X, Send, Sparkles, AlertCircle, RotateCcw } from 'lucide-react'
import { api } from '../api'
import { MossMascot, type MossState } from './MossMascot'

interface ChatMessage {
  id: string
  role: 'assistant' | 'user'
  text: string
  source?: string
  error?: boolean
}

const WELCOME_COPY =
  "Hi there! I'm Moss 🍃 Your little FieldLeaf companion. Curious about leafy vegetables, our research or how this platform works? I'm here to help!"

const STARTER_QUESTIONS = [
  'What 5 leafy vegetables does FieldLeaf recognize?',
  'Why is ordinary spinach separated from Malabar spinach?',
  'Is Exp B declared the winner over Exp A?',
  'Does the ESP32 run the neural network?',
  'How does the External Photo Lab stay isolated?',
] as const

export function MossAssistant({
  onNavigate,
}: {
  onNavigate?: (page: string) => void
}) {
  const [open, setOpen] = useState(false)
  const [mossState, setMossState] = useState<MossState>('idle')
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [sourceMode, setSourceMode] = useState<string>('grounded-faq')
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'welcome',
      role: 'assistant',
      text: WELCOME_COPY,
      source: 'grounded-faq',
    },
  ])
  const idleTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const resetStateTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const endRef = useRef<HTMLDivElement | null>(null)

  function clearTimers() {
    if (idleTimerRef.current) clearTimeout(idleTimerRef.current)
    if (resetStateTimerRef.current) clearTimeout(resetStateTimerRef.current)
  }

  function scheduleSleep() {
    if (idleTimerRef.current) clearTimeout(idleTimerRef.current)
    idleTimerRef.current = setTimeout(() => {
      setMossState((cur) => (cur === 'thinking' || cur === 'answering' ? cur : 'sleeping'))
    }, 45000)
  }

  useEffect(() => {
    scheduleSleep()
    return () => clearTimers()
  }, [])

  useEffect(() => {
    if (open) {
      endRef.current?.scrollIntoView({ behavior: 'smooth' })
    }
  }, [messages, open, loading])

  function handleToggle() {
    clearTimers()
    setOpen((prev) => {
      const next = !prev
      if (next) {
        setMossState('greeting')
        resetStateTimerRef.current = setTimeout(() => {
          setMossState('idle')
          scheduleSleep()
        }, 2200)
      } else {
        setMossState('idle')
        scheduleSleep()
      }
      return next
    })
  }

  function handleReset() {
    clearTimers()
    setMessages([
      {
        id: `welcome-${Date.now()}`,
        role: 'assistant',
        text: WELCOME_COPY,
        source: 'grounded-faq',
      },
    ])
    setMossState('greeting')
    resetStateTimerRef.current = setTimeout(() => {
      setMossState('idle')
      scheduleSleep()
    }, 1800)
  }

  async function sendMessage(text: string) {
    const trimmed = text.trim()
    if (!trimmed || loading) return

    clearTimers()
    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: 'user',
      text: trimmed,
    }
    setMessages((prev) => [...prev, userMsg])
    setInput('')
    setLoading(true)
    setMossState('thinking')

    try {
      const res = await api.askAssistant(trimmed)
      setSourceMode(res.mode)
      setMossState('answering')
      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: 'assistant',
          text: res.reply,
          source: res.mode,
        },
      ])
      resetStateTimerRef.current = setTimeout(() => {
        setMossState('happy')
        resetStateTimerRef.current = setTimeout(() => {
          setMossState('idle')
          scheduleSleep()
        }, 2200)
      }, 900)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Moss could not reach the assistant API.'
      setMossState('error')
      setMessages((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: 'assistant',
          text: msg,
          error: true,
        },
      ])
      resetStateTimerRef.current = setTimeout(() => {
        setMossState('idle')
        scheduleSleep()
      }, 3600)
    } finally {
      setLoading(false)
    }
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault()
    void sendMessage(input)
  }

  const showStarters = messages.length <= 1

  return (
    <div className="moss-dock">
      <AnimatePresence>
        {open && (
          <motion.section
            className="moss-panel"
            role="dialog"
            aria-label="Moss botanical companion chat"
            initial={{ opacity: 0, y: 14, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 10, scale: 0.97 }}
            transition={{ duration: 0.22, ease: 'easeOut' }}
          >
            {/* Header */}
            <header className="moss-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', minWidth: 0 }}>
                <MossMascot state={mossState} size={46} />
                <div style={{ minWidth: 0 }}>
                  <div className="serif" style={{ fontSize: '1.08rem', fontWeight: 600, lineHeight: 1.15 }}>
                    Moss
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', marginTop: '0.12rem' }}>
                    <span className="dot" style={{ background: mossState === 'error' ? '#9f1239' : '#2e6f4e' }} />
                    <span className="mono subtle" style={{ fontSize: '0.64rem', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                      {mossState} · {sourceMode === 'gemini-live' ? 'Gemini API' : 'Grounded FAQ'}
                    </span>
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.2rem' }}>
                <button
                  type="button"
                  className="btn btn-ghost"
                  aria-label="Reset conversation"
                  title="Reset conversation"
                  onClick={handleReset}
                  style={{ padding: '0.35rem' }}
                >
                  <RotateCcw size={15} />
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  aria-label="Close Moss assistant"
                  onClick={handleToggle}
                  style={{ padding: '0.35rem' }}
                >
                  <X size={17} />
                </button>
              </div>
            </header>

            {/* Message Feed */}
            <div className="moss-messages" aria-live="polite">
              {messages.map((m) => (
                <div
                  key={m.id}
                  className={`moss-bubble ${m.role === 'user' ? 'moss-bubble-user' : 'moss-bubble-bot'} ${m.error ? 'moss-bubble-error' : ''}`}
                >
                  {m.error && <AlertCircle size={14} style={{ flexShrink: 0, marginTop: '2px' }} />}
                  <div style={{ whiteSpace: 'pre-wrap' }}>{m.text}</div>
                </div>
              ))}

              {loading && (
                <div className="moss-bubble moss-bubble-bot" style={{ color: '#4b5d52' }}>
                  <Sparkles size={14} style={{ flexShrink: 0, marginTop: '2px', color: '#2a7b6f' }} />
                  <span>Thinking with FieldLeaf notes…</span>
                </div>
              )}

              {showStarters && !loading && (
                <div className="moss-starters">
                  <div className="mono subtle" style={{ fontSize: '0.64rem', letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: '0.2rem' }}>
                    Starter questions
                  </div>
                  {STARTER_QUESTIONS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      className="moss-starter-btn"
                      onClick={() => void sendMessage(q)}
                    >
                      {q}
                    </button>
                  ))}
                </div>
              )}
              <div ref={endRef} />
            </div>

            {/* Quick Route Jump */}
            {onNavigate && (
              <div className="moss-quick-links">
                <button type="button" className="badge" style={{ cursor: 'pointer' }} onClick={() => onNavigate('identify')}>
                  Identify
                </button>
                <button type="button" className="badge" style={{ cursor: 'pointer' }} onClick={() => onNavigate('external')}>
                  External Lab
                </button>
                <button type="button" className="badge" style={{ cursor: 'pointer' }} onClick={() => onNavigate('compare')}>
                  Experiments
                </button>
                <button type="button" className="badge" style={{ cursor: 'pointer' }} onClick={() => onNavigate('sensors')}>
                  Environment
                </button>
              </div>
            )}

            {/* Composer */}
            <form onSubmit={handleSubmit} className="moss-composer">
              <input
                className="input"
                type="text"
                maxLength={600}
                value={input}
                onChange={(e) => {
                  setInput(e.target.value)
                  if (mossState === 'sleeping') {
                    setMossState('idle')
                    scheduleSleep()
                  }
                }}
                placeholder="Ask Moss about FieldLeaf…"
                aria-label="Ask Moss a question"
                disabled={loading}
                style={{ padding: '0.52rem 0.78rem', fontSize: '0.84rem' }}
              />
              <button
                type="submit"
                className="btn btn-primary"
                disabled={loading || !input.trim()}
                aria-label="Send message to Moss"
                style={{ padding: '0.52rem 0.8rem', flexShrink: 0 }}
              >
                <Send size={15} />
              </button>
            </form>

            <div className="moss-footnote">
              Species-only research helper · No disease, health, or edibility advice.
            </div>
          </motion.section>
        )}
      </AnimatePresence>

      {/* Floating Launcher */}
      <button
        type="button"
        className="moss-launcher"
        aria-expanded={open}
        aria-label={open ? 'Close Moss companion' : 'Open Moss companion'}
        onClick={handleToggle}
      >
        <MossMascot state={open ? mossState : mossState === 'sleeping' ? 'sleeping' : 'idle'} size={44} />
        <span className="moss-launcher-label">{open ? 'Close Moss' : 'Ask Moss'}</span>
      </button>
    </div>
  )
}
