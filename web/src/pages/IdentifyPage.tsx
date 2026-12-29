import { useEffect, useRef, useState, type DragEvent } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Upload,
  Trash2,
  Sparkles,
  AlertTriangle,
  CheckCircle2,
  Save,
  Clock,
  Cpu,
  RefreshCw,
  ChevronDown,
} from 'lucide-react'
import {
  api,
  CANONICAL_CLASSES,
  type Permissions,
  type PredictResponse,
  type SensorResponse,
} from '../api'

export function IdentifyPage({
  permissions,
  sensor,
  onToast,
}: {
  permissions: Permissions
  sensor: SensorResponse | null
  onToast: (msg: string, tone?: 'ok' | 'err') => void
}) {
  const fileRef = useRef<HTMLInputElement | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [experiment, setExperiment] = useState('exp_a_ordinary_aug')
  const [availableDevices, setAvailableDevices] = useState<string[]>(['cpu'])
  const [device, setDevice] = useState('cpu')
  const [sampleId, setSampleId] = useState('')
  const [manualLux, setManualLux] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [groundTruth, setGroundTruth] = useState('')
  const [notes, setNotes] = useState('')
  const [saving, setSaving] = useState(false)
  const [savedRecordId, setSavedRecordId] = useState<string | null>(null)
  const [showTechDetails, setShowTechDetails] = useState(false)

  useEffect(() => {
    api
      .overview()
      .then((ov) => {
        if (Array.isArray(ov.devices) && ov.devices.length > 0) {
          setAvailableDevices(ov.devices)
          setDevice((prev) => (ov.devices.includes(prev) ? prev : ov.devices[0]))
        }
      })
      .catch(() => {
        setAvailableDevices(['cpu'])
      })
  }, [])

  function acceptFile(next: File | null) {
    setError(null)
    setResult(null)
    setSavedRecordId(null)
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

  async function runInference() {
    if (!file) return
    setLoading(true)
    setError(null)
    setResult(null)
    setSavedRecordId(null)
    setShowTechDetails(false)
    try {
      const pred = await api.predict(file, experiment, device)
      setResult(pred)
      setGroundTruth('')
      const isAbstained = Boolean(pred.abstained || pred.is_ood || pred.low_confidence_warning)
      onToast(
        isAbstained
          ? 'Unpredicted / Outside Supported Classes — unable to identify reliably.'
          : `Classified as ${pred.predicted_class} (${pred.confidence_pct.toFixed(1)}%)`,
        isAbstained ? 'err' : 'ok',
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Inference failed.')
    } finally {
      setLoading(false)
    }
  }

  async function handleSave() {
    if (!result) return
    setSaving(true)
    try {
      const reading = sensor?.ok ? sensor.reading : null
      const parsedLux = manualLux.trim() === '' ? null : Number(manualLux)
      const res = await api.saveSession({
        sample_id: sampleId.trim(),
        sensor_source_label: sensor?.source_label ?? 'disconnected',
        device_id: reading?.device_id ?? '',
        temperature_c: reading?.temperature_c ?? null,
        humidity_percent: reading?.humidity_percent ?? null,
        light_lux: reading?.light_lux ?? parsedLux,
        model_version: result.model_version,
        config_status: result.config_status,
        predicted_class: result.predicted_class,
        confidence: result.confidence,
        inference_time_ms: result.inference_time_ms,
        low_confidence_warning: result.low_confidence_warning,
        notes: notes.trim(),
        confirmed_ground_truth: groundTruth,
      })
      setSavedRecordId(res.record_id)
      onToast(`Saved record ${res.record_id.slice(0, 8)} to SQLite log.`)
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Save failed.', 'err')
    } finally {
      setSaving(false)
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
        <div className="mono" style={{ fontSize: '0.71rem', color: '#1e4d36', letterSpacing: '0.1em', textTransform: 'uppercase' }}>
          Live Inference Workstation
        </div>
        <h1 className="serif" style={{ margin: '0.18rem 0 0.25rem 0', fontSize: '1.95rem' }}>
          Identify a Leaf Specimen
        </h1>
        <p className="muted" style={{ margin: 0, fontSize: '0.9rem' }}>
          Upload a JPG, JPEG, or PNG photo to run real MobileNetV3-Small inference locally on the workstation.
        </p>
      </div>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
          gap: '1.4rem',
          alignItems: 'start',
        }}
      >
        {/* Input panel */}
        <div className="panel" style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
          <input
            ref={fileRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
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
              <Upload size={34} style={{ color: '#1e4d36', marginBottom: '0.7rem' }} />
              <div style={{ fontSize: '1rem', fontWeight: 600 }}>
                Drop your leaf image here, or browse
              </div>
              <div className="muted" style={{ fontSize: '0.82rem', marginTop: '0.3rem' }}>
                Validated server-side · JPG / JPEG / PNG · Max 20 MB · 40 MP guard
              </div>
            </div>
          ) : (
            <div style={{ position: 'relative' }}>
              <img
                src={previewUrl}
                alt="Leaf preview"
                style={{
                  width: '100%',
                  maxHeight: '320px',
                  objectFit: 'contain',
                  borderRadius: '12px',
                  background: '#efeae0',
                  border: '1px solid #d8d2c5',
                  display: 'block',
                }}
              />
              <div style={{ display: 'flex', gap: '0.5rem', marginTop: '0.65rem' }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ flex: 1 }}
                  onClick={() => fileRef.current?.click()}
                >
                  <RefreshCw size={15} /> Replace Image
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => acceptFile(null)}
                  aria-label="Remove image"
                >
                  <Trash2 size={15} /> Remove
                </button>
              </div>
            </div>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
            <div>
              <label className="field-label" htmlFor="id-model">
                Model Experiment
              </label>
              <select
                id="id-model"
                className="select"
                value={experiment}
                onChange={(e) => setExperiment(e.target.value)}
              >
                <option value="exp_a_ordinary_aug">Exp A — Standard Aug</option>
                <option value="exp_b_illum_bg_aug">Exp B — Illum &amp; BG Aug</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="id-device">
                Compute Device
              </label>
              <select
                id="id-device"
                className="select"
                value={device}
                onChange={(e) => setDevice(e.target.value)}
              >
                {availableDevices.map((dev) => (
                  <option key={dev} value={dev}>
                    {dev === 'cpu' ? 'CPU (recommended)' : dev.toUpperCase()}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
            <div>
              <label className="field-label" htmlFor="id-sample">
                Sample ID (optional)
              </label>
              <input
                id="id-sample"
                className="input"
                value={sampleId}
                onChange={(e) => setSampleId(e.target.value)}
                placeholder="e.g., PLOT-A-012"
              />
            </div>
            <div>
              <label className="field-label" htmlFor="id-lux">
                Manual Lux (optional)
              </label>
              <input
                id="id-lux"
                className="input"
                type="number"
                min="0"
                step="10"
                value={manualLux}
                onChange={(e) => setManualLux(e.target.value)}
                placeholder="e.g., 450"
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
            onClick={runInference}
            style={{ width: '100%', padding: '0.82rem' }}
          >
            <Sparkles size={16} />
            {loading ? 'Running MobileNetV3-Small…' : 'Classify Leaf Species'}
          </button>

          <div className="subtle" style={{ fontSize: '0.76rem' }}>
            Scope: 5-class species classification only. No disease, health, or edibility claims.
          </div>
        </div>

        {/* Result panel */}
        <div className="panel" style={{ minHeight: '420px', display: 'flex', flexDirection: 'column', justifyContent: loading || result ? 'flex-start' : 'center' }}>
          <AnimatePresence mode="wait">
            {loading && (
              <motion.div
                key="loading"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                style={{ padding: '3rem 1rem', textAlign: 'center' }}
              >
                <div
                  style={{
                    height: '4px',
                    width: '100%',
                    borderRadius: '99px',
                    overflow: 'hidden',
                    background: 'var(--bg-surface-2)',
                    marginBottom: '1.3rem',
                  }}
                >
                  <motion.div
                    initial={{ x: '-100%' }}
                    animate={{ x: '200%' }}
                    transition={{ repeat: Infinity, duration: 1.25, ease: 'easeInOut' }}
                    style={{
                      height: '100%',
                      width: '45%',
                      background: 'linear-gradient(90deg, transparent, #1e4d36, #2a7b6f, transparent)',
                    }}
                  />
                </div>
                <div className="serif" style={{ fontSize: '1.3rem' }}>
                  Analyzing leaf morphology…
                </div>
                <div className="muted" style={{ fontSize: '0.85rem', marginTop: '0.35rem' }}>
                  EXIF transpose → 224×224 RGB → MobileNetV3-Small forward pass
                </div>
              </motion.div>
            )}

            {!loading && !result && (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                style={{ textAlign: 'center', padding: '2.5rem 1.2rem' }}
              >
                <div className="serif" style={{ fontSize: '1.35rem', marginBottom: '0.45rem' }}>
                  Awaiting specimen
                </div>
                <p className="muted" style={{ fontSize: '0.88rem', maxWidth: '340px', margin: '0 auto' }}>
                  Select a leaf image and press <strong>Classify Leaf Species</strong> to inspect
                  predictions across all 5 botanical classes.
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
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.4 }}
                style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}
              >
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.4rem' }}>
                    <span className={`badge ${isAbstained ? 'badge-amber' : 'badge-lime'}`}>
                      {isAbstained ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} />}
                      {isAbstained ? 'Unpredicted / Outside Supported Classes' : 'Prediction ready'}
                    </span>
                    <span className="badge mono">
                      <Clock size={12} /> {result.inference_time_ms.toFixed(0)} ms
                    </span>
                    <span className="badge mono">
                      <Cpu size={12} /> {result.device.toUpperCase()}
                    </span>
                  </div>
                  <div className="muted" style={{ fontSize: '0.8rem' }}>
                    {isAbstained ? 'Abstention Status' : 'Top-1 Predicted Species'}
                  </div>
                  <div
                    className="serif"
                    style={{
                      fontSize: isAbstained ? '1.65rem' : '2.2rem',
                      fontWeight: 600,
                      color: isAbstained ? '#a16207' : '#1e4d36',
                      lineHeight: 1.15,
                    }}
                  >
                    {isAbstained ? 'Unpredicted / Outside Supported Classes' : result.predicted_class}
                  </div>
                  {!isAbstained && (
                    <>
                      <div className="mono" style={{ fontSize: '1.05rem', color: '#13261c', marginTop: '0.2rem' }}>
                        {result.confidence_pct.toFixed(2)}% softmax confidence
                      </div>
                      {top1MarginPct !== null && (
                        <div className="subtle mono" style={{ fontSize: '0.78rem', marginTop: '0.18rem' }}>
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
                      padding: '0.75rem 0.95rem',
                      color: '#713f12',
                      fontSize: '0.84rem',
                      display: 'flex',
                      gap: '0.55rem',
                    }}
                  >
                    <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <span>{abstentionMsg}</span>
                  </div>
                )}

                {/* When abstained, raw 5-class probabilities & margin live in secondary disclosure */}
                {!isAbstained ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.58rem' }}>
                    <div className="mono muted" style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                      All 5 Class Probabilities
                    </div>
                    {sortedProbs.map((p, idx) => {
                      const isTop = idx === 0
                      return (
                        <div key={p.class}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.84rem', marginBottom: '0.22rem' }}>
                            <span style={{ fontWeight: isTop ? 700 : 500, color: isTop ? '#13261c' : '#4b5d52' }}>
                              {p.class}
                            </span>
                            <span className="mono" style={{ color: isTop ? '#1e4d36' : '#4b5d52' }}>
                              {p.probability_pct.toFixed(2)}%
                            </span>
                          </div>
                          <div style={{ height: '8px', borderRadius: '99px', background: '#efeae0', overflow: 'hidden' }}>
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{ width: `${Math.max(0.5, p.probability_pct)}%` }}
                              transition={{ duration: 0.4, delay: idx * 0.04, ease: 'easeOut' }}
                              style={{
                                height: '100%',
                                borderRadius: '99px',
                                background: isTop
                                  ? 'linear-gradient(90deg, #1e4d36, #2e6f4e)'
                                  : 'rgba(42, 123, 111, 0.45)',
                              }}
                            />
                          </div>
                        </div>
                      )
                    })}
                  </div>
                ) : null}

                {/* Secondary disclosure: raw scores when abstained + OOD diagnostics */}
                <div>
                  <button
                    type="button"
                    className="disclosure-toggle"
                    style={{ padding: '0.55rem 0.85rem', fontSize: '0.78rem' }}
                    aria-expanded={showTechDetails}
                    onClick={() => setShowTechDetails((open) => !open)}
                  >
                    <span>
                      {isAbstained
                        ? 'Raw 5-class probabilities, margin & OOD diagnostics (unverified)'
                        : 'Technical diagnostics (OOD fallback & energy)'}
                    </span>
                    <ChevronDown
                      size={15}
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
                        style={{ marginTop: '0.55rem', display: 'flex', flexDirection: 'column', gap: '0.6rem' }}
                      >
                        {isAbstained && (
                          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
                            <div className="subtle mono" style={{ fontSize: '0.75rem' }}>
                              Top-1 raw softmax: {result.confidence_pct.toFixed(2)}%
                              {top1MarginPct !== null && (
                                <> · Top-1 vs Top-2 margin: +{top1MarginPct.toFixed(2)} pts</>
                              )}
                            </div>
                            {sortedProbs.map((p) => (
                              <div key={p.class}>
                                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.16rem' }}>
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
                        <div className="ivory-note" style={{ fontSize: '0.77rem' }}>
                          <strong>OOD Check Mode:</strong> <code>{result.ood_mode}</code> — {result.ood_note}
                          {result.energy_score !== null && (
                            <> · energy=<code>{result.energy_score.toFixed(2)}</code></>
                          )}
                          {result.max_cosine_similarity !== null && (
                            <> · max_cos=<code>{result.max_cosine_similarity.toFixed(3)}</code></>
                          )}
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>

                {/* Manual Ground Truth & Save */}
                <div style={{ borderTop: '1px solid var(--border)', paddingTop: '1rem', display: 'flex', flexDirection: 'column', gap: '0.7rem' }}>
                  <div style={{ fontWeight: 600, fontSize: '0.9rem' }}>
                    Researcher-Confirmed Ground Truth (Optional)
                  </div>
                  <div className="subtle" style={{ fontSize: '0.76rem' }}>
                    Never auto-populated from prediction. Leave blank if unverified.
                  </div>
                  <select
                    className="select"
                    value={groundTruth}
                    disabled={!permissions.save_log}
                    onChange={(e) => setGroundTruth(e.target.value)}
                  >
                    <option value="">Leave blank (unverified)</option>
                    {CANONICAL_CLASSES.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  <input
                    className="input"
                    value={notes}
                    disabled={!permissions.save_log}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="Optional field notes (lighting, orientation…)"
                  />
                  {permissions.save_log ? (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={saving}
                        onClick={handleSave}
                      >
                        <Save size={15} /> {saving ? 'Saving…' : 'Save to Research Session Log'}
                      </button>
                      {savedRecordId && (
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                          <span className="badge badge-lime">
                            <CheckCircle2 size={12} /> Saved to SQLite · {savedRecordId.slice(0, 8)}
                          </span>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="ivory-note">
                      Viewer accounts are read-only. Sign in as a <strong>researcher</strong> to
                      save records or record verified ground truth.
                    </div>
                  )}
                </div>
              </motion.div>
              )
            })()}
          </AnimatePresence>
        </div>
      </div>
    </div>
  )
}
