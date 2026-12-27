import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  ChevronLeft,
  ChevronRight,
  ChevronDown,
  X,
  ZoomIn,
  ZoomOut,
  ArrowRight,
  Info,
  Microscope,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts'
import { api, type GalleryClass, type OverviewData } from '../api'

function getLocalGreeting(): { label: string; invite: string } {
  const hr = new Date().getHours()
  if (hr >= 5 && hr < 12) {
    return {
      label: 'Good morning',
      invite: 'Start a calm field session — inspect a specimen or classify a fresh leaf photo.',
    }
  }
  if (hr >= 12 && hr < 17) {
    return {
      label: 'Good afternoon',
      invite: 'Ready for a closer look — browse real field samples or run a quick comparison.',
    }
  }
  if (hr >= 17 && hr < 21) {
    return {
      label: 'Good evening',
      invite: 'Unwind with the herbarium — review experiments, specimens, or logged notes.',
    }
  }
  return {
    label: 'Good night',
    invite: 'Welcome back to the quiet lab — pick up any leaf or experiment right where you left off.',
  }
}

export function OverviewPage({ onNavigate }: { onNavigate: (page: string) => void }) {
  const [overview, setOverview] = useState<OverviewData | null>(null)
  const [gallery, setGallery] = useState<GalleryClass[]>([])
  const [selectedClass, setSelectedClass] = useState<GalleryClass | null>(null)
  const [sampleIdx, setSampleIdx] = useState(0)
  const [zoomed, setZoomed] = useState(false)
  const [showResearchNotes, setShowResearchNotes] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const greeting = getLocalGreeting()

  const loadOverview = () => {
    setError(null)
    Promise.all([api.overview(), api.gallery(6)])
      .then(([ov, gal]) => {
        setOverview(ov)
        setGallery(gal.classes)
      })
      .catch((e) => setError(e instanceof Error ? e.message : 'Failed to load overview.'))
  }

  useEffect(() => {
    loadOverview()
  }, [])

  function openClass(cls: GalleryClass) {
    setSelectedClass(cls)
    setSampleIdx(0)
    setZoomed(false)
  }

  if (error) {
    return (
      <div
        className="panel"
        role="alert"
        style={{
          color: '#881337',
          background: '#fff1f2',
          borderColor: '#fecdd3',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '0.75rem',
        }}
      >
        <span>{error}</span>
        <button type="button" className="btn btn-secondary" onClick={loadOverview}>
          Retry
        </button>
      </div>
    )
  }

  if (!overview) {
    return (
      <div className="panel muted" role="status" style={{ padding: '2rem', textAlign: 'center' }}>
        Loading botanical laboratory overview…
      </div>
    )
  }

  const activeSample =
    selectedClass && selectedClass.samples.length > 0
      ? selectedClass.samples[sampleIdx % selectedClass.samples.length]
      : null

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.8rem' }}>
      {/* Editorial Hero */}
      <motion.section
        className="panel"
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.45 }}
        style={{
          background:
            'radial-gradient(ellipse 65% 80% at 96% 12%, rgba(46, 111, 78, 0.08), transparent 62%), linear-gradient(135deg, #ffffff 0%, #f5f1e8 100%)',
          padding: '2.1rem 2.2rem',
        }}
      >
        <div className="eyebrow" style={{ marginBottom: '0.75rem' }}>
          <Microscope size={12} /> {greeting.label} · FieldLeaf Research Lab
        </div>
        <h1
          className="serif"
          style={{
            fontSize: 'clamp(2rem, 3.6vw, 2.95rem)',
            margin: '0 0 0.45rem 0',
            color: '#13261c',
            maxWidth: '820px',
            lineHeight: 1.08,
          }}
        >
          Explore the language of leaves.
        </h1>
        <p className="muted" style={{ fontSize: '0.98rem', margin: '0 0 1.25rem 0', maxWidth: '680px', lineHeight: 1.6 }}>
          {greeting.invite}
        </p>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.65rem', marginBottom: '1.5rem' }}>
          <button className="btn btn-primary" onClick={() => onNavigate('identify')}>
            Identify a Leaf <ArrowRight size={16} />
          </button>
          <button className="btn btn-secondary" onClick={() => onNavigate('compare')}>
            Explore Research
          </button>
          <span className={`badge ${overview.multi_seed_present ? 'badge-lime' : 'badge-amber'}`}>
            multi_seed_summary.json: {overview.multi_seed_present ? 'Present' : 'Absent (pending)'}
          </span>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
            gap: '0.85rem',
          }}
        >
          {[
            { label: 'Species Classes', val: String(overview.classes.length), sub: 'Canonical alphabetical order' },
            { label: 'Raw Field Images', val: overview.total_images.toLocaleString(), sub: 'AgroWinterLeaf-BD subset' },
            { label: 'Clean Test Acc', val: '98.51%', sub: 'Both Exp A & Exp B (seed=42)' },
            { label: 'Val Macro-F1', val: '1.0000', sub: 'Ceiling caveat applies' },
          ].map((m) => (
            <div key={m.label} className="panel-tight">
              <div className="muted" style={{ fontSize: '0.73rem', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                {m.label}
              </div>
              <div className="mono" style={{ fontSize: '1.5rem', fontWeight: 600, margin: '0.2rem 0' }}>
                {m.val}
              </div>
              <div className="subtle" style={{ fontSize: '0.74rem' }}>
                {m.sub}
              </div>
            </div>
          ))}
        </div>
      </motion.section>

      {/* Progressive Disclosure: dense caveats, RQ & dataset chart */}
      <section>
        <button
          type="button"
          className="disclosure-toggle"
          aria-expanded={showResearchNotes}
          onClick={() => setShowResearchNotes((open) => !open)}
        >
          <span>Research scope, dataset distribution &amp; honest caveats</span>
          <ChevronDown
            size={18}
            style={{
              color: '#4b5d52',
              transform: showResearchNotes ? 'rotate(180deg)' : 'rotate(0deg)',
              transition: 'transform 0.2s ease',
            }}
          />
        </button>

        <AnimatePresence initial={false}>
          {showResearchNotes && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.28, ease: 'easeOut' }}
              style={{ overflow: 'hidden', display: 'flex', flexDirection: 'column', gap: '1.1rem', marginTop: '0.9rem' }}
            >
              <div className="ivory-note" style={{ display: 'flex', gap: '0.7rem', alignItems: 'flex-start' }}>
                <Info size={17} style={{ flexShrink: 0, color: '#2a7b6f', marginTop: '2px' }} />
                <div>
                  <strong>Research Question:</strong> {overview.research_question}{' '}
                  <strong>Scope:</strong> {overview.taxonomy_note} {overview.scope_disclaimer}{' '}
                  {overview.hardware_caveat} {overview.ceiling_caveat}
                </div>
              </div>

              <div className="panel">
                <div style={{ marginBottom: '0.8rem' }}>
                  <div className="mono" style={{ fontSize: '0.71rem', color: '#2a7b6f', letterSpacing: '0.1em', textTransform: 'uppercase' }}>
                    Dataset Balance
                  </div>
                  <h3 className="serif" style={{ margin: '0.15rem 0 0 0', fontSize: '1.35rem' }}>
                    Raw Image Distribution ({overview.total_images.toLocaleString()} images)
                  </h3>
                </div>
                <div style={{ width: '100%', height: 270 }}>
                  <ResponsiveContainer>
                    <BarChart data={overview.classes} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2ddd1" vertical={false} />
                      <XAxis dataKey="class" tick={{ fill: '#4b5d52', fontSize: 12 }} axisLine={{ stroke: '#d8d2c5' }} />
                      <YAxis tick={{ fill: '#4b5d52', fontSize: 12 }} axisLine={false} tickLine={false} />
                      <Tooltip
                        cursor={{ fill: 'rgba(30,77,54,0.06)' }}
                        contentStyle={{
                          background: '#ffffff',
                          border: '1px solid #d8d2c5',
                          borderRadius: '10px',
                          color: '#13261c',
                        }}
                      />
                      <Bar dataKey="count" name="Images" fill="#1e4d36" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </section>
      <section>
        <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.5rem', marginBottom: '0.9rem' }}>
          <div>
            <div className="mono" style={{ fontSize: '0.71rem', color: '#1e4d36', letterSpacing: '0.1em', textTransform: 'uppercase' }}>
              Botanical Specimen Explorer
            </div>
            <h2 className="serif" style={{ margin: '0.15rem 0 0 0', fontSize: '1.55rem' }}>
              Five Winter Leafy Vegetable Classes
            </h2>
          </div>
          <span className="muted" style={{ fontSize: '0.84rem' }}>
            Click any specimen card to inspect real dataset photos &amp; botanical notes
          </span>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
            gap: '1rem',
          }}
        >
          {gallery.map((cls, i) => (
            <motion.button
              type="button"
              key={cls.class}
              className="gallery-card"
              onClick={() => openClass(cls)}
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.06, duration: 0.35 }}
            >
              {cls.samples[0] ? (
                <img src={cls.samples[0].url} alt={`${cls.class} field sample`} loading="lazy" />
              ) : (
                <div style={{ height: '185px', display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#4b5d52', background: '#efeae0' }}>
                  No preview available
                </div>
              )}
              <div style={{ padding: '0.9rem 1rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.4rem' }}>
                  <span style={{ fontWeight: 700, fontSize: '0.98rem' }}>{cls.class}</span>
                  <span className="badge mono">{cls.total_count}</span>
                </div>
                <div className="subtle" style={{ fontSize: '0.78rem', fontStyle: 'italic', marginTop: '0.2rem' }}>
                  {cls.scientific}
                </div>
                <p className="muted" style={{ fontSize: '0.78rem', lineHeight: 1.45, margin: '0.45rem 0 0 0' }}>
                  {cls.visual_cue}
                </p>
              </div>
            </motion.button>
          ))}
        </div>
      </section>

      {/* Class Detail + Zoom Modal */}
      <AnimatePresence>
        {selectedClass && (
          <motion.div
            className="modal-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setSelectedClass(null)}
          >
            <motion.div
              className="modal-card"
              initial={{ opacity: 0, scale: 0.94, y: 12 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.96, y: 8 }}
              transition={{ duration: 0.22 }}
              onClick={(e) => e.stopPropagation()}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '1rem', marginBottom: '1rem' }}>
                <div>
                  <span className="badge badge-cyan" style={{ marginBottom: '0.45rem' }}>
                    {selectedClass.scientific}
                  </span>
                  <h2 className="serif" style={{ margin: 0, fontSize: '1.8rem' }}>
                    {selectedClass.class}
                  </h2>
                  <div className="muted" style={{ fontSize: '0.86rem' }}>
                    {selectedClass.common} · {selectedClass.total_count} raw field images
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary"
                  aria-label="Close modal"
                  onClick={() => setSelectedClass(null)}
                >
                  <X size={18} />
                </button>
              </div>

              {activeSample && (
                <div>
                  <div
                    style={{
                      position: 'relative',
                      borderRadius: '12px',
                      overflow: 'auto',
                      background: '#efeae0',
                      border: '1px solid #d8d2c5',
                      maxHeight: '52vh',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                    }}
                  >
                    <img
                      src={activeSample.url}
                      alt={selectedClass.class}
                      style={{
                        maxWidth: zoomed ? 'none' : '100%',
                        width: zoomed ? '165%' : 'auto',
                        maxHeight: zoomed ? 'none' : '50vh',
                        objectFit: 'contain',
                        transition: 'width 0.25s ease',
                        display: 'block',
                      }}
                    />
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.7rem', marginTop: '0.85rem' }}>
                    <div style={{ display: 'flex', gap: '0.45rem' }}>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={() =>
                          setSampleIdx(
                            (sampleIdx - 1 + selectedClass.samples.length) %
                              selectedClass.samples.length
                          )
                        }
                      >
                        <ChevronLeft size={16} /> Prev
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={() =>
                          setSampleIdx((sampleIdx + 1) % selectedClass.samples.length)
                        }
                      >
                        Next <ChevronRight size={16} />
                      </button>
                    </div>
                    <span className="mono muted" style={{ fontSize: '0.78rem' }}>
                      {sampleIdx + 1} / {selectedClass.samples.length} · {activeSample.filename}
                    </span>
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={() => setZoomed((z) => !z)}
                    >
                      {zoomed ? <ZoomOut size={16} /> : <ZoomIn size={16} />}
                      {zoomed ? 'Reset Zoom' : 'Zoom In'}
                    </button>
                  </div>
                </div>
              )}

              <div className="ivory-note" style={{ marginTop: '1rem' }}>
                <p style={{ margin: '0 0 0.45rem 0' }}>{selectedClass.description}</p>
                <strong>Key visual cue:</strong> {selectedClass.visual_cue}
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.6rem', marginTop: '1rem', justifyContent: 'flex-end' }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => {
                    setSelectedClass(null)
                    onNavigate('compare')
                  }}
                >
                  Compare Exp A vs B
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => {
                    setSelectedClass(null)
                    onNavigate('identify')
                  }}
                >
                  Identify a Leaf <ArrowRight size={15} />
                </button>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
