import { useState, type FormEvent } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { ShieldCheck, Lock, UserPlus, LogIn, Sparkles, Eye, EyeOff, Info } from 'lucide-react'
import { api, type AuthState } from '../api'
import { BotanicalMark } from '../components/BotanicalMark'

function getLocalGreeting(): string {
  const hr = new Date().getHours()
  if (hr >= 5 && hr < 12) return 'Good morning'
  if (hr >= 12 && hr < 17) return 'Good afternoon'
  if (hr >= 17 && hr < 21) return 'Good evening'
  return 'Good night'
}

export function AuthPage({
  onAuthenticated,
}: {
  onAuthenticated: (state: AuthState) => void
}) {
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [role, setRole] = useState<'researcher' | 'viewer'>('researcher')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showPassword, setShowPassword] = useState(false)
  const [showResetNotice, setShowResetNotice] = useState(false)
  const [showTokenForm, setShowTokenForm] = useState(false)
  const [resetToken, setResetToken] = useState('')
  const [resetNewPw, setResetNewPw] = useState('')
  const [resetBusy, setResetBusy] = useState(false)
  const [resetMsg, setResetMsg] = useState<{ tone: 'ok' | 'err'; text: string } | null>(null)

  async function handleTokenReset() {
    setResetMsg(null)
    if (!resetToken.trim() || resetNewPw.length < 8) {
      setResetMsg({ tone: 'err', text: 'Enter your one-time token and a new password (min 8 chars).' })
      return
    }
    setResetBusy(true)
    try {
      const res = await api.resetPasswordWithToken(resetToken.trim(), resetNewPw)
      setResetMsg({ tone: 'ok', text: res.message })
      setResetToken('')
      setResetNewPw('')
    } catch (err) {
      setResetMsg({
        tone: 'err',
        text: err instanceof Error ? err.message : 'Invalid or expired recovery token.',
      })
    } finally {
      setResetBusy(false)
    }
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault()
    setError(null)
    setLoading(true)
    try {
      const state =
        mode === 'login'
          ? await api.login(username, password)
          : await api.register({
              username,
              password,
              role,
              display_name: displayName,
            })
      onAuthenticated(state)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div
      style={{
        minHeight: '100vh',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '2.5rem 1.5rem',
        position: 'relative',
        overflow: 'hidden',
      }}
    >
      {/* Subtle drifting botanical contour */}
      <svg
        className="leaf-float"
        viewBox="0 0 600 600"
        fill="none"
        aria-hidden="true"
        style={{
          position: 'fixed',
          right: '-120px',
          bottom: '-140px',
          width: '620px',
          height: '620px',
          opacity: 0.16,
          pointerEvents: 'none',
        }}
      >
        <path
          d="M110 490C110 250 250 110 490 110C490 350 350 490 110 490Z"
          stroke="#1e4d36"
          strokeWidth="1.5"
          fill="rgba(46,111,78,0.08)"
        />
        <path d="M130 470L465 135" stroke="#2a7b6f" strokeWidth="1.2" />
        <path
          d="M220 380L220 215M220 380L385 380M300 300L300 165M300 300L435 300"
          stroke="#2a7b6f"
          strokeWidth="0.9"
        />
      </svg>

      <div
        style={{
          maxWidth: '1160px',
          width: '100%',
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
          gap: '2.5rem',
          alignItems: 'center',
          position: 'relative',
          zIndex: 1,
        }}
      >
        {/* Left editorial hero */}
        <motion.div
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem', marginBottom: '2rem' }}>
            <BotanicalMark size={46} animate />
            <div>
              <div className="serif" style={{ fontSize: '1.5rem', fontWeight: 600 }}>
                FieldLeaf
              </div>
              <div
                className="mono"
                style={{
                  fontSize: '0.68rem',
                  letterSpacing: '0.16em',
                  textTransform: 'uppercase',
                  color: '#2a7b6f',
                }}
              >
                Botanical Vision Workstation
              </div>
            </div>
          </div>

          <div className="eyebrow" style={{ marginBottom: '1.25rem' }}>
            <Sparkles size={12} />
            MobileNetV3-Small · Species-Only Study
          </div>

          <h1
            className="serif"
            style={{
              fontSize: 'clamp(2.4rem, 4.4vw, 3.6rem)',
              lineHeight: 1.06,
              margin: '0 0 1.2rem 0',
              fontWeight: 600,
              color: '#13261c',
            }}
          >
            Where Plant Vision Meets{' '}
            <span style={{ color: '#1e4d36' }}>Field Intelligence.</span>
          </h1>

          <p className="muted" style={{ fontSize: '1.03rem', lineHeight: 1.65, maxWidth: '520px', marginBottom: '1.9rem' }}>
            Enter a calm, interactive botanical research lab built for 5-class winter leafy
            vegetable recognition, illumination &amp; background augmentation evaluation,
            and traceable ambient telemetry.
          </p>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(136px, 1fr))',
              gap: '0.85rem',
              maxWidth: '520px',
              marginBottom: '1.5rem',
            }}
          >
            {[
              { val: '5 Classes', lbl: 'Species-only scope' },
              { val: '1,344', lbl: 'Raw field images' },
              { val: 'CPU / CUDA', lbl: 'Local host inference' },
            ].map((s) => (
              <div key={s.lbl} className="panel-tight">
                <div className="mono" style={{ fontSize: '1.15rem', fontWeight: 600 }}>
                  {s.val}
                </div>
                <div className="muted" style={{ fontSize: '0.75rem', marginTop: '0.18rem' }}>
                  {s.lbl}
                </div>
              </div>
            ))}
          </div>

          <div
            className="subtle"
            style={{
              fontSize: '0.8rem',
              lineHeight: 1.55,
              borderTop: '1px solid #d8d2c5',
              paddingTop: '0.9rem',
              maxWidth: '520px',
            }}
          >
            Focused on true spinach (<em>Spinacia oleracea</em> L., distinct from{' '}
            <em>Basella alba</em>), Purslane, Radish Leaves, Red Amaranth, and Sweet Pumpkin
            Leaves. No disease, health grading, or edibility claims. ESP32 handles ambient
            telemetry prep only.
          </div>
        </motion.div>

        {/* Right glass auth card */}
        <motion.div
          className="panel"
          initial={{ opacity: 0, y: 20, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          transition={{ duration: 0.55, delay: 0.12, ease: [0.22, 1, 0.36, 1] }}
        >
          <div style={{ marginBottom: '1.15rem' }}>
            <h2 className="serif" style={{ margin: 0, fontSize: '1.55rem' }}>
              {mode === 'login' ? `${getLocalGreeting()}.` : 'Create researcher account'}
            </h2>
            <p className="muted" style={{ margin: '0.28rem 0 0 0', fontSize: '0.86rem' }}>
              {mode === 'login'
                ? 'Sign in to explore specimens, classify leaves, and review your research log.'
                : 'Accounts use PBKDF2-HMAC-SHA256 salted hashing and lockout protection.'}
            </p>
          </div>

          <div
            role="tablist"
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: '0.35rem',
              background: '#efeae0',
              padding: '0.3rem',
              borderRadius: '10px',
              border: '1px solid #d8d2c5',
              marginBottom: '1.25rem',
            }}
          >
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'login'}
              className={`btn ${mode === 'login' ? 'btn-primary' : 'btn-ghost'}`}
              style={{ padding: '0.48rem 0.8rem', fontSize: '0.84rem' }}
              onClick={() => {
                setMode('login')
                setError(null)
              }}
            >
              <LogIn size={15} /> Sign In
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'register'}
              className={`btn ${mode === 'register' ? 'btn-primary' : 'btn-ghost'}`}
              style={{ padding: '0.48rem 0.8rem', fontSize: '0.84rem' }}
              onClick={() => {
                setMode('register')
                setError(null)
              }}
            >
              <UserPlus size={15} /> Create Account
            </button>
          </div>

          <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '0.95rem' }}>
            <AnimatePresence mode="wait">
              {mode === 'register' && (
                <motion.div
                  key="reg-fields"
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.2 }}
                  style={{ overflow: 'hidden', display: 'flex', flexDirection: 'column', gap: '0.85rem' }}
                >
                  <div>
                    <label className="field-label" htmlFor="fl-display">
                      Display Name (optional)
                    </label>
                    <input
                      id="fl-display"
                      className="input"
                      value={displayName}
                      onChange={(e) => setDisplayName(e.target.value)}
                      placeholder="e.g., Dr. A. Khan"
                    />
                  </div>
                  <div>
                    <label className="field-label" htmlFor="fl-role">
                      Workspace Role
                    </label>
                    <select
                      id="fl-role"
                      className="select"
                      value={role}
                      onChange={(e) => setRole(e.target.value as 'researcher' | 'viewer')}
                    >
                      <option value="researcher">Researcher — logging, ground truth &amp; CSV export</option>
                      <option value="viewer">Viewer — read-only exploration</option>
                    </select>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            <div>
              <label className="field-label" htmlFor="fl-user">
                Username
              </label>
              <input
                id="fl-user"
                className="input"
                autoComplete="username"
                required
                minLength={3}
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="e.g., researcher_01"
              />
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: '0.35rem' }}>
                <label className="field-label" htmlFor="fl-pw" style={{ marginBottom: 0 }}>
                  Password
                </label>
                {mode === 'login' && (
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={() => setShowResetNotice((v) => !v)}
                    style={{
                      border: 'none',
                      padding: 0,
                      fontSize: '0.75rem',
                      color: '#2a7b6f',
                      cursor: 'pointer',
                      fontWeight: 500,
                      background: 'transparent',
                    }}
                  >
                    Forgot password?
                  </button>
                )}
              </div>
              <div style={{ position: 'relative' }}>
                <input
                  id="fl-pw"
                  className="input"
                  style={{ paddingRight: '2.6rem' }}
                  type={showPassword ? 'text' : 'password'}
                  autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                  required
                  minLength={mode === 'register' ? 8 : 1}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={mode === 'register' ? 'Minimum 8 characters' : 'Enter your password'}
                />
                <button
                  type="button"
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  aria-pressed={showPassword}
                  onClick={() => setShowPassword((v) => !v)}
                  style={{
                    position: 'absolute',
                    right: '0.45rem',
                    top: '50%',
                    transform: 'translateY(-50%)',
                    border: 'none',
                    background: 'transparent',
                    color: '#4b5d52',
                    cursor: 'pointer',
                    padding: '0.3rem',
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    borderRadius: '6px',
                  }}
                >
                  {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                </button>
              </div>
            </div>

            {mode === 'register' && (
              <div className="ivory-note" style={{ fontSize: '0.77rem', display: 'flex', gap: '0.48rem', alignItems: 'flex-start' }}>
                <Info size={14} style={{ flexShrink: 0, color: '#a16207', marginTop: '2px' }} />
                <span>
                  <strong>Local guarded signup:</strong> Accounts are stored locally in SQLite with no email verification. Admin role promotion and external cloud account approval are pending/disabled in this local viva build.
                </span>
              </div>
            )}

            {mode === 'login' && showResetNotice && (
              <div className="ivory-note" role="status" style={{ fontSize: '0.77rem', display: 'flex', flexDirection: 'column', gap: '0.55rem', borderLeftColor: '#a16207' }}>
                <div style={{ display: 'flex', gap: '0.48rem', alignItems: 'flex-start' }}>
                  <Info size={14} style={{ flexShrink: 0, color: '#a16207', marginTop: '2px' }} />
                  <span>
                    <strong>Local admin / CLI recovery only:</strong> No public unauthenticated reset
                    or SMTP email service exists. Ask a local admin to issue a single-use 15-minute
                    recovery token, or run <code>scripts/reset_password.py</code> on the workstation
                    (re-hashes with PBKDF2-SHA256 and revokes old sessions). Remote/static previews
                    have no live auth backend.
                  </span>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ padding: '0.35rem 0.65rem', fontSize: '0.74rem', alignSelf: 'flex-start' }}
                  onClick={() => {
                    setShowTokenForm((v) => !v)
                    setResetMsg(null)
                  }}
                >
                  {showTokenForm ? 'Hide token reset' : 'I have a one-time recovery token'}
                </button>
                {showTokenForm && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem', paddingTop: '0.2rem' }}>
                    <input
                      className="input"
                      type="text"
                      placeholder="One-time recovery token"
                      value={resetToken}
                      onChange={(e) => setResetToken(e.target.value)}
                      autoComplete="off"
                    />
                    <input
                      className="input"
                      type={showPassword ? 'text' : 'password'}
                      placeholder="New password (min 8 characters)"
                      value={resetNewPw}
                      onChange={(e) => setResetNewPw(e.target.value)}
                      minLength={8}
                      autoComplete="new-password"
                    />
                    <button
                      type="button"
                      className="btn btn-primary"
                      disabled={resetBusy}
                      style={{ padding: '0.45rem 0.8rem', fontSize: '0.78rem' }}
                      onClick={() => void handleTokenReset()}
                    >
                      {resetBusy ? 'Resetting…' : 'Reset Password & Revoke Old Sessions'}
                    </button>
                    {resetMsg && (
                      <div
                        role={resetMsg.tone === 'err' ? 'alert' : 'status'}
                        style={{
                          fontSize: '0.74rem',
                          color: resetMsg.tone === 'err' ? '#881337' : '#16442c',
                        }}
                      >
                        {resetMsg.text}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {error && (
              <motion.div
                initial={{ opacity: 0, y: -4 }}
                animate={{ opacity: 1, y: 0 }}
                role="alert"
                style={{
                  background: '#fff1f2',
                  border: '1px solid #fecdd3',
                  color: '#881337',
                  borderRadius: '10px',
                  padding: '0.68rem 0.85rem',
                  fontSize: '0.84rem',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.5rem',
                }}
              >
                <Lock size={15} /> {error}
              </motion.div>
            )}

            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading}
              style={{ width: '100%', padding: '0.78rem 1rem', marginTop: '0.2rem' }}
            >
              {loading
                ? 'Authenticating…'
                : mode === 'login'
                  ? 'Enter Botanical Workspace'
                  : 'Create Local Account'}
            </button>
          </form>

          <div
            className="subtle"
            style={{
              display: 'flex',
              alignItems: 'flex-start',
              gap: '0.5rem',
              fontSize: '0.76rem',
              lineHeight: 1.48,
              marginTop: '1.15rem',
              paddingTop: '0.9rem',
              borderTop: '1px solid #d8d2c5',
            }}
          >
            <ShieldCheck size={15} style={{ flexShrink: 0, color: '#2a7b6f', marginTop: '1px' }} />
            <span>
              Backend-enforced signed HttpOnly session cookies, PBKDF2-SHA256 salted password
              hashing, and failed-attempt lockout in local SQLite.
            </span>
          </div>
        </motion.div>
      </div>
    </div>
  )
}
