import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Compass,
  ScanLine,
  FlaskConical,
  GitCompare,
  History,
  Thermometer,
  LogOut,
  PanelLeftClose,
  PanelLeftOpen,
  Menu,
  X,
  Wind,
} from 'lucide-react'
import { api, type AuthState, type SensorResponse } from './api'
import { BotanicalMark } from './components/BotanicalMark'
import { IntroLoader } from './components/IntroLoader'
import { MossAssistant } from './components/MossAssistant'
import { AuthPage } from './pages/AuthPage'
import { OverviewPage } from './pages/OverviewPage'
import { IdentifyPage } from './pages/IdentifyPage'
import { ComparePage } from './pages/ComparePage'
import { ExternalLabPage } from './pages/ExternalLabPage'
import { HistoryPage } from './pages/HistoryPage'
import { SensorsPage } from './pages/SensorsPage'

const NAV_ITEMS = [
  { id: 'overview', label: 'Discover', icon: Compass },
  { id: 'identify', label: 'Identify', icon: ScanLine },
  { id: 'external', label: 'External Photo Lab', icon: FlaskConical },
  { id: 'compare', label: 'Experiments', icon: GitCompare },
  { id: 'history', label: 'Research Library', icon: History },
  { id: 'sensors', label: 'Environment', icon: Thermometer },
] as const

export default function App() {
  const [introDone, setIntroDone] = useState(false)
  const [auth, setAuth] = useState<AuthState>({ authenticated: false, user: null })
  const [authChecked, setAuthChecked] = useState(false)
  const [page, setPage] = useState<string>('overview')
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [reducedMotion, setReducedMotion] = useState(false)
  const [sensor, setSensor] = useState<SensorResponse | null>(null)
  const [toasts, setToasts] = useState<{ id: number; msg: string; tone: 'ok' | 'err' }[]>([])

  function pushToast(msg: string, tone: 'ok' | 'err' = 'ok') {
    const id = Date.now() + Math.random()
    setToasts((prev) => [...prev, { id, msg, tone }])
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id))
    }, 3600)
  }

  useEffect(() => {
    const timer = setTimeout(() => setIntroDone(true), 1450)
    api
      .me()
      .then((res) => setAuth(res))
      .catch(() => setAuth({ authenticated: false, user: null }))
      .finally(() => setAuthChecked(true))
    return () => clearTimeout(timer)
  }, [])

  useEffect(() => {
    if (auth.authenticated) {
      api
        .sensors()
        .then(setSensor)
        .catch(() => {})
    }
  }, [auth.authenticated])

  async function handleLogout() {
    await api.logout()
    setAuth({ authenticated: false, user: null })
    setPage('overview')
    pushToast('Signed out safely.')
  }

  const activeNav = NAV_ITEMS.find((n) => n.id === page) || NAV_ITEMS[0]
  const dotColor =
    sensor?.source_label === 'physical'
      ? '#2a7b6f'
      : sensor?.source_label === 'simulated'
        ? '#a16207'
        : '#6f7f75'

  return (
    <div className={reducedMotion ? 'reduced-motion' : ''}>
      {/* Subtle ambient botanical SVG motion layer (gated by reduced-motion CSS) */}
      <div className="ambient-botanical" aria-hidden="true">
        <svg className="ambient-leaf-1" viewBox="0 0 400 400" fill="none">
          <path
            d="M70 330C70 160 160 70 330 70C330 240 240 330 70 330Z"
            stroke="#1e4d36"
            strokeWidth="1.8"
            fill="rgba(46,111,78,0.12)"
          />
          <path d="M84 316L316 84" stroke="#2a7b6f" strokeWidth="1.2" />
          <path d="M150 250L150 140M150 250L260 250" stroke="#2a7b6f" strokeWidth="1" />
        </svg>
        <svg className="ambient-leaf-2" viewBox="0 0 400 400" fill="none">
          <path
            d="M330 330C330 160 240 70 70 70C70 240 160 330 330 330Z"
            stroke="#2a7b6f"
            strokeWidth="1.6"
            fill="rgba(42,123,111,0.1)"
          />
          <path d="M316 316L84 84" stroke="#1e4d36" strokeWidth="1.1" />
        </svg>
      </div>

      <AnimatePresence>
        {!introDone && !reducedMotion && (
          <IntroLoader onSkip={() => setIntroDone(true)} />
        )}
      </AnimatePresence>

      {authChecked && !auth.authenticated && (
        <AuthPage
          onAuthenticated={(state) => {
            setAuth(state)
            pushToast(`Welcome, ${state.user?.display_name || state.user?.username}`)
          }}
        />
      )}

      {authChecked && auth.authenticated && auth.user && (
        <div className="app-shell">
          <AnimatePresence>
            {mobileOpen && (
              <motion.div
                className="drawer-backdrop"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.18 }}
                aria-hidden="true"
                onClick={() => setMobileOpen(false)}
              />
            )}
          </AnimatePresence>

          <aside
            className={`sidebar ${sidebarCollapsed ? 'collapsed' : ''} ${
              mobileOpen ? 'mobile-open' : ''
            }`}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.35rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', overflow: 'hidden' }}>
                <BotanicalMark size={34} />
                {!sidebarCollapsed && (
                  <div>
                    <div className="serif" style={{ fontSize: '1.15rem', fontWeight: 600, lineHeight: 1.1 }}>
                      FieldLeaf
                    </div>
                    <div className="mono" style={{ fontSize: '0.6rem', letterSpacing: '0.14em', color: '#2a7b6f', textTransform: 'uppercase' }}>
                      Botanical Lab
                    </div>
                  </div>
                )}
              </div>
              <button
                type="button"
                className="btn btn-ghost mobile-only"
                aria-label="Close navigation"
                onClick={() => setMobileOpen(false)}
                style={{ padding: '0.35rem' }}
              >
                <X size={18} />
              </button>
            </div>

            <nav aria-label="Main navigation" style={{ display: 'flex', flexDirection: 'column', gap: '0.28rem', flex: 1 }}>
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon
                const active = page === item.id
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`nav-item ${active ? 'active' : ''}`}
                    title={sidebarCollapsed ? item.label : undefined}
                    onClick={() => {
                      setPage(item.id)
                      setMobileOpen(false)
                    }}
                  >
                    <Icon size={18} style={{ flexShrink: 0 }} />
                    {!sidebarCollapsed && <span>{item.label}</span>}
                  </button>
                )
              })}
            </nav>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem', paddingTop: '0.9rem', borderTop: '1px solid var(--border)' }}>
              {!sidebarCollapsed && (
                <div className="panel-tight" style={{ padding: '0.68rem 0.8rem' }}>
                  <div className="subtle mono" style={{ fontSize: '0.62rem', letterSpacing: '0.1em', textTransform: 'uppercase' }}>
                    Account
                  </div>
                  <div style={{ fontWeight: 600, fontSize: '0.88rem', marginTop: '0.12rem' }}>
                    {auth.user.display_name}
                  </div>
                  <div className="mono" style={{ fontSize: '0.68rem', color: '#2a7b6f', textTransform: 'uppercase' }}>
                    {auth.user.role}
                  </div>
                </div>
              )}

              <button
                type="button"
                className="nav-item"
                title="Toggle reduced motion"
                onClick={() => setReducedMotion((m) => !m)}
              >
                <Wind size={16} />
                {!sidebarCollapsed && (
                  <span>Motion: {reducedMotion ? 'Reduced' : 'Full'}</span>
                )}
              </button>

              <button
                type="button"
                className="nav-item"
                title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
                onClick={() => setSidebarCollapsed((c) => !c)}
              >
                {sidebarCollapsed ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
                {!sidebarCollapsed && <span>Collapse</span>}
              </button>

              <button type="button" className="nav-item" onClick={handleLogout}>
                <LogOut size={17} />
                {!sidebarCollapsed && <span>Sign Out</span>}
              </button>
            </div>
          </aside>

          <div className="main-area">
            <header className="topbar">
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.7rem' }}>
                <button
                  type="button"
                  className="btn btn-secondary mobile-only"
                  aria-label="Open navigation"
                  onClick={() => setMobileOpen(true)}
                  style={{ padding: '0.45rem' }}
                >
                  <Menu size={18} />
                </button>
                <div className="mono subtle" style={{ fontSize: '0.78rem' }}>
                  FieldLeaf / <span style={{ color: '#13261c', fontWeight: 600 }}>{activeNav.label}</span>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem' }}>
                <button
                  type="button"
                  className="badge"
                  style={{ cursor: 'pointer' }}
                  onClick={() => setPage('sensors')}
                >
                  <span className="dot" style={{ background: dotColor }} />
                  Sensor: {sensor?.state || 'Disconnected'}
                </button>
                <span className="badge badge-cyan" style={{ textTransform: 'uppercase' }}>
                  {auth.user.role}
                </span>
              </div>
            </header>

            <main className="page-container">
              <AnimatePresence mode="wait">
                <motion.div
                  key={page}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.24, ease: 'easeOut' }}
                >
                  {page === 'overview' && <OverviewPage onNavigate={setPage} />}
                  {page === 'identify' && (
                    <IdentifyPage
                      permissions={
                        auth.permissions || {
                          save_log: false,
                          edit_ground_truth: false,
                          export_csv: false,
                          manage_users: false,
                        }
                      }
                      sensor={sensor}
                      onToast={pushToast}
                    />
                  )}
                  {page === 'external' && <ExternalLabPage />}
                  {page === 'compare' && <ComparePage />}
                  {page === 'history' && (
                    <HistoryPage
                      permissions={
                        auth.permissions || {
                          save_log: false,
                          edit_ground_truth: false,
                          export_csv: false,
                          manage_users: false,
                        }
                      }
                      onToast={pushToast}
                    />
                  )}
                  {page === 'sensors' && (
                    <SensorsPage
                      sensor={sensor}
                      onSensorChange={setSensor}
                      onToast={pushToast}
                    />
                  )}
                </motion.div>
              </AnimatePresence>
            </main>
          </div>
        </div>
      )}

      {/* Moss botanical kitten companion (authenticated workspace) */}
      {authChecked && auth.authenticated && (
        <MossAssistant onNavigate={setPage} />
      )}

      {/* Toast notifications */}
      <div className="toast-container" aria-live="polite">
        <AnimatePresence>
          {toasts.map((t) => (
            <motion.div
              key={t.id}
              className="toast"
              initial={{ opacity: 0, y: 14, scale: 0.96 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8 }}
              style={{
                borderColor:
                  t.tone === 'err' ? '#fecdd3' : '#b7dfc2',
              }}
            >
              <span
                className="dot"
                style={{ background: t.tone === 'err' ? '#9f1239' : '#1e4d36' }}
              />
              {t.msg}
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
    </div>
  )
}
