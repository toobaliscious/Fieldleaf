import { useEffect, useRef, useState, type DragEvent } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  FlaskConical,
  Info,
  FolderLock,
  Upload,
  RefreshCw,
  Trash2,
  AlertTriangle,
  CheckCircle2,
  Sparkles,
  Cpu,
  Clock,
  ChevronDown,
} from 'lucide-react'
import { api, type PredictResponse } from '../api'

export function ExternalLabPage() {
  const fileRef = useRef<HTMLInputElement | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [experiment, setExperiment] = useState('exp_a_ordinary_aug')
  const [probeSourceNote, setProbeSourceNote] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [showTechDetails, setShowTechDetails] = useState(false)

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  function acceptFile(next: File | null) {
    setError(null)
    setResult(null)
    setShowTechDetails(false)
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    if (!next) {
      setFile(null)
      setPreviewUrl(null)
      return
    }
    setFile(next)
    setPreviewUrl(URL.createObjectURL(next))
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setDragging(false)
    const dropped = e.dataTransfer.files?.[0]
    if (dropped) acceptFile(dropped)
  }

  async function runIsolatedProbe() {
    if (!file) return
    setLoading(true)
    setError(null)
    setResult(null)
    setShowTechDetails(false)
    try {
      const pred = await api.predict(file, experiment, 'cpu')
      setResult(pred)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'External probe failed.')
    } finally {
      setLoading(false)
    }
  }

  const sortedProbs = result
    ? [...result.probabilities].sort((a, b) => b.probability_pct - a.probability_pct)
    : []
  const top1MarginPct =
    sortedProbs.length >= 2
      ? Math.max(0, sortedProbs[0].probability_pct - sortedProbs[1].probability_pct)
      : null

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.4rem' }}>
      <div>
        <div className="eyebrow" style={{ marginBottom: '0.6rem' }}>
          <FlaskConical size={12} /> Strict Evaluation Separation
        </div>
        <h1 className="serif" style={{ margin: '0 0 0.25rem 0', fontSize: '2rem' }}>
          External Photo Lab
        </h1>
        <p className="muted" style={{ margin: 0, maxWidth: '720px', fontSize: '0.94rem' }}>
          Isolated workspace for testing independent camera or out-of-scope photographs without
          modifying <code>Dataset/Extracted_RAW/</code>, <code>split_manifest_seed42.json</code>,
          or the locked seed=42 checkpoints.
        </p>
      </div>

      {/* Honest status & OOD fallback */}
      <div className="ivory-note" style={{ display: 'flex', gap: '0.65rem', alignItems: 'flex-start' }}>
        <Info size={16} style={{ color: '#2e6f4e', flexShrink: 0, marginTop: '2px' }} />
        <div>
          <strong>Honest Status:</strong> <code>Dataset/External_Eval/manifest.json</code> is not yet
          populated. No external evaluation metrics or unknown-species rejection rates have been
          fabricated. OOD abstention currently runs in uncalibrated{' '}
          <code>energy_confidence_fallback</code> mode (centroids not yet fitted).
        </div>
      </div>

      {/* Isolation & Hardware/Scope Guardrail Cards */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
          gap: '1rem',
        }}
      >
        <div className="panel">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
            <FolderLock size={17} style={{ color: '#1e4d36' }} />
            <h2 className="serif" style={{ margin: 0, fontSize: '1.2rem' }}>
              Isolation &amp; Retraining Rules
            </h2>
          </div>
          <p className="muted" style={{ fontSize: '0.86rem', lineHeight: 1.55, margin: 0 }}>
            Unverified external or camera photos are never written into{' '}
            <code>Dataset/Extracted_RAW/</code> or used to tune the locked seed=42 split. Any future
            retraining on new local photos belongs in a separate exploratory experiment (e.g.,{' '}
            <code>exp_c</code> / <code>exp_d</code>), leaving Exp A and Exp B untouched.{' '}
            <code>scripts/eval_external.py</code> checks SHA-256 and 8×8 dHash overlap automatically.
          </p>
        </div>

        <div className="panel">
          <h2 className="serif" style={{ margin: '0 0 0.5rem 0', fontSize: '1.2rem' }}>
            Planned External Probe Set &amp; Scope
          </h2>
          <p className="muted" style={{ fontSize: '0.86rem', lineHeight: 1.55, margin: 0 }}>
            Target diverse cameras, backgrounds, and lighting for all 5 classes plus unsupported
            leaves (<em>Mint</em>, <em>Coriander</em>, <em>Lettuce</em>, <em>Basil</em>,{' '}
            <em>Basella alba</em>) and non-leaf controls. Inference runs locally on laptop CPU/CUDA
            only — the ESP32 does not run MobileNetV3-Small. Species classification only; no disease,
            health, or edibility claims.
          </p>
        </div>
      </div>

      {/* Isolated In-Memory External Photo Probe */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))',
          gap: '1.25rem',
          alignItems: 'start',
        }}
      >
        <section className="panel" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div>
            <h2 className="serif" style={{ margin: 0, fontSize: '1.3rem' }}>
              Isolated External Photo Probe
            </h2>
            <p className="muted" style={{ margin: '0.2rem 0 0 0', fontSize: '0.82rem' }}>
              In-memory evaluation only. Validated server-side (JPG/JPEG/PNG, max 20 MB, 40 MP guard).
              Does not alter datasets, checkpoints, or session logs.
            </p>
          </div>

          <input
            ref={fileRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            capture="environment"
            style={{ display: 'none' }}
            onChange={(e) => acceptFile(e.target.files?.[0] ?? null)}
          />

          {!previewUrl ? (
            <div
              className={`dropzone ${dragging ? 'dragging' : ''}`}
              role="button"
              tabIndex={0}
              onClick={() => fileRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') fileRef.current?.click()
              }}
              onDragOver={(e) => {
                e.preventDefault()
                setDragging(true)
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
            >
              <Upload size={30} style={{ color: '#1e4d36', marginBottom: '0.55rem' }} />
              <div style={{ fontSize: '0.95rem', fontWeight: 600 }}>
                Drop an external or camera photo here, or browse
              </div>
              <div className="muted" style={{ fontSize: '0.8rem', marginTop: '0.25rem' }}>
                Supports unsupported plants (mint, basil, Basella alba) &amp; non-leaf controls
              </div>
            </div>
          ) : (
            <div>
              <img
                src={previewUrl}
                alt="Isolated external probe preview"
                style={{
                  width: '100%',
                  maxHeight: '280px',
                  objectFit: 'contain',
                  borderRadius: '12px',
                  background: '#efeae0',
                  border: '1px solid #d8d2c5',
                  display: 'block',
                }}
              />
              <div style={{ display: 'flex', gap: '0.5rem', marginTop: '0.6rem' }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ flex: 1 }}
                  onClick={() => fileRef.current?.click()}
                >
                  <RefreshCw size={14} /> Replace
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => acceptFile(null)}
                  aria-label="Remove external probe image"
                >
                  <Trash2 size={14} /> Remove
                </button>
              </div>
            </div>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.7rem' }}>
            <div>
              <label className="field-label" htmlFor="ext-model">
                Baseline Checkpoint
              </label>
              <select
                id="ext-model"
                className="select"
                value={experiment}
                onChange={(e) => setExperiment(e.target.value)}
              >
                <option value="exp_a_ordinary_aug">Exp A — Standard Aug</option>
                <option value="exp_b_illum_bg_aug">Exp B — Illum &amp; BG Aug</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="ext-source">
                Source Tag (optional)
              </label>
              <input
                id="ext-source"
                className="input"
                value={probeSourceNote}
                onChange={(e) => setProbeSourceNote(e.target.value)}
                placeholder="e.g., phone_cam, mint_ood"
              />
            </div>
          </div>

          {error && (
            <div
              role="alert"
              style={{
                background: '#fff1f2',
                border: '1px solid #fecdd3',
                borderRadius: '10px',
                padding: '0.68rem 0.9rem',
                color: '#881337',
                fontSize: '0.84rem',
              }}
            >
              {error}
            </div>
          )}

          <button
            type="button"
            className="btn btn-primary"
            disabled={!file || loading}
            onClick={runIsolatedProbe}
            style={{ width: '100%' }}
          >
            <Sparkles size={15} />
            {loading ? 'Running isolated probe…' : 'Run Isolated Probe (CPU)'}
          </button>

          <div className="subtle" style={{ fontSize: '0.75rem' }}>
            Staged in memory only. To record a manually verified researcher log entry (RBAC-enforced),
            use the <strong>Identify</strong> view.
          </div>
        </section>

        {/* Probe Output Panel */}
        <section
          className="panel"
          style={{
            minHeight: '340px',
            display: 'flex',
            flexDirection: 'column',
            justifyContent: loading || result ? 'flex-start' : 'center',
          }}
        >
          <AnimatePresence mode="wait">
            {loading && (
              <motion.div
                key="loading"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                style={{ textAlign: 'center', padding: '2.5rem 1rem' }}
              >
                <div className="serif" style={{ fontSize: '1.25rem' }}>
                  Scoring external image…
                </div>
                <p className="muted" style={{ fontSize: '0.84rem', margin: '0.35rem 0 0 0' }}>
                  Checking upload integrity, softmax distribution, and uncalibrated OOD fallback.
                </p>
              </motion.div>
            )}

            {!loading && !result && (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                style={{ textAlign: 'center', padding: '2rem 1rem' }}
              >
                <FlaskConical size={28} style={{ color: '#6f7f75', marginBottom: '0.55rem' }} />
                <div className="serif" style={{ fontSize: '1.22rem', marginBottom: '0.3rem' }}>
                  Ready for an isolated probe
                </div>
                <p className="muted" style={{ fontSize: '0.84rem', maxWidth: '320px', margin: '0 auto' }}>
                  Upload a new camera photo or out-of-scope leaf to inspect how locked Exp A or Exp B
                  responds without contaminating the training dataset.
                </p>
              </motion.div>
            )}

            {!loading && result && (() => {
              const isAbstained = Boolean(
                result.abstained || result.is_ood || result.low_confidence_warning,
              )
              const abstentionMsg =
                result.abstention_message ||
                "Unable to identify reliably — this image may be outside FieldLeaf's supported classes."
              return (
              <motion.div
                key="result"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                style={{ display: 'flex', flexDirection: 'column', gap: '0.95rem' }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                  <span className={`badge ${isAbstained ? 'badge-amber' : 'badge-lime'}`}>
                    {isAbstained ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} />}
                    {isAbstained ? 'Unpredicted / Outside Supported Classes' : 'Probe complete'}
                  </span>
                  <span className="badge mono">
                    <Clock size={12} /> {result.inference_time_ms.toFixed(0)} ms
                  </span>
                  <span className="badge mono">
                    <Cpu size={12} /> {result.device.toUpperCase()}
                  </span>
                  {probeSourceNote.trim() && (
                    <span className="badge badge-cyan">{probeSourceNote.trim()}</span>
                  )}
                </div>

                <div>
                  <div className="muted" style={{ fontSize: '0.78rem' }}>
                    {isAbstained ? 'Abstention Status' : 'Top-1 Softmax Label (Unverified)'}
                  </div>
                  <div
                    className="serif"
                    style={{
                      fontSize: isAbstained ? '1.5rem' : '1.95rem',
                      fontWeight: 600,
                      color: isAbstained ? '#a16207' : '#1e4d36',
                      lineHeight: 1.15,
                    }}
                  >
                    {isAbstained ? 'Unpredicted / Outside Supported Classes' : result.predicted_class}
                  </div>
                  {!isAbstained && (
                    <>
                      <div className="mono" style={{ fontSize: '0.95rem', marginTop: '0.15rem' }}>
                        {result.confidence_pct.toFixed(2)}% softmax confidence
                      </div>
                      {top1MarginPct !== null && (
                        <div className="subtle mono" style={{ fontSize: '0.76rem' }}>
                          Top-1 vs Top-2 margin: +{top1MarginPct.toFixed(2)} pts
                        </div>
                      )}
                    </>
                  )}
                </div>

                {isAbstained && (
                  <div
                    role="alert"
                    style={{
                      background: '#fef9c3',
                      border: '1px solid #fde047',
                      borderRadius: '10px',
                      padding: '0.72rem 0.9rem',
                      color: '#713f12',
                      fontSize: '0.83rem',
                      display: 'flex',
                      gap: '0.5rem',
                    }}
                  >
                    <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <span>{abstentionMsg}</span>
                  </div>
                )}

                {!isAbstained && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                    <div className="mono muted" style={{ fontSize: '0.7rem', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                      5-Class Softmax Distribution
                    </div>
                    {sortedProbs.map((p, idx) => (
                      <div key={p.class}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '0.18rem' }}>
                          <span style={{ fontWeight: idx === 0 ? 700 : 500 }}>{p.class}</span>
                          <span className="mono">{p.probability_pct.toFixed(2)}%</span>
                        </div>
                        <div style={{ height: '7px', borderRadius: '99px', background: '#efeae0', overflow: 'hidden' }}>
                          <div
                            style={{
                              width: `${Math.max(0.5, p.probability_pct)}%`,
                              height: '100%',
                              borderRadius: '99px',
                              background:
                                idx === 0
                                  ? 'linear-gradient(90deg, #1e4d36, #2e6f4e)'
                                  : 'rgba(42, 123, 111, 0.45)',
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                <div>
                  <button
                    type="button"
                    className="disclosure-toggle"
                    style={{ padding: '0.5rem 0.8rem', fontSize: '0.76rem' }}
                    aria-expanded={showTechDetails}
                    onClick={() => setShowTechDetails((open) => !open)}
                  >
                    <span>
                      {isAbstained
                        ? 'Raw 5-class probabilities, margin & OOD fallback (unverified)'
                        : 'OOD fallback & ground-truth guardrails'}
                    </span>
                    <ChevronDown
                      size={14}
                      style={{
                        color: '#4b5d52',
                        transform: showTechDetails ? 'rotate(180deg)' : 'rotate(0deg)',
                        transition: 'transform 0.18s ease-out',
                      }}
                    />
                  </button>
                  <AnimatePresence initial={false}>
                    {showTechDetails && (
                      <motion.div
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={{ opacity: 0 }}
                        transition={{ duration: 0.16 }}
                        style={{ marginTop: '0.45rem', display: 'flex', flexDirection: 'column', gap: '0.55rem' }}
                      >
                        {isAbstained && (
                          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                            <div className="subtle mono" style={{ fontSize: '0.74rem' }}>
                              Top-1 raw softmax: {result.confidence_pct.toFixed(2)}%
                              {top1MarginPct !== null && (
                                <> · Top-1 vs Top-2 margin: +{top1MarginPct.toFixed(2)} pts</>
                              )}
                            </div>
                            {sortedProbs.map((p) => (
                              <div key={p.class}>
                                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.15rem' }}>
                                  <span style={{ color: '#4b5d52' }}>{p.class}</span>
                                  <span className="mono">{p.probability_pct.toFixed(2)}%</span>
                                </div>
                                <div style={{ height: '6px', borderRadius: '99px', background: '#efeae0', overflow: 'hidden' }}>
                                  <div
                                    style={{
                                      width: `${Math.max(0.5, p.probability_pct)}%`,
                                      height: '100%',
                                      borderRadius: '99px',
                                      background: 'rgba(161, 98, 7, 0.55)',
                                    }}
                                  />
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                        <div className="ivory-note" style={{ fontSize: '0.76rem' }}>
                          <strong>Mode:</strong> <code>{result.ood_mode}</code> — {result.ood_note}
                          {result.energy_score !== null && (
                            <> · energy=<code>{result.energy_score.toFixed(2)}</code></>
                          )}
                          {result.max_cosine_similarity !== null && (
                            <> · max_cos=<code>{result.max_cosine_similarity.toFixed(3)}</code></>
                          )}
                          <br />
                          <strong>Provenance:</strong> High softmax does not prove in-distribution
                          membership; ground truth is never auto-populated from predictions.
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              </motion.div>
              )
            })()}
          </AnimatePresence>
        </section>
      </div>
    </div>
  )
}
