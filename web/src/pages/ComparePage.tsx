import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react'
import { motion } from 'framer-motion'
import {
  GitCompare,
  Upload,
  AlertCircle,
  CheckCircle2,
  Info,
  RefreshCw,
  Trash2,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts'
import { api, type CompareResponse, type ExperimentsResponse } from '../api'

type MetricKey = 'accuracy' | 'balanced_accuracy' | 'macro_f1' | 'spinach_f1'

const METRIC_LABELS: Record<MetricKey, string> = {
  accuracy: 'Accuracy',
  balanced_accuracy: 'Balanced Accuracy',
  macro_f1: 'Macro F1',
  spinach_f1: 'Spinach F1',
}

const STRESS_LABELS: Record<string, string> = {
  clean_test: 'Clean Test',
  brightness_low: 'Brightness Low',
  brightness_high: 'Brightness High',
  contrast_shift: 'Contrast Shift',
  occlusion_cutout: 'Occlusion Cutout',
}

export function ComparePage() {
  const fileRef = useRef<HTMLInputElement | null>(null)
  const [data, setData] = useState<ExperimentsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [metric, setMetric] = useState<MetricKey>('macro_f1')
  const [cmpFile, setCmpFile] = useState<File | null>(null)
  const [cmpPreviewUrl, setCmpPreviewUrl] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [cmpLoading, setCmpLoading] = useState(false)
  const [cmpResult, setCmpResult] = useState<CompareResponse | null>(null)
  const [cmpError, setCmpError] = useState<string | null>(null)

  const loadExperiments = useCallback(async () => {
    setLoading(true)
    setLoadError(null)
    try {
      const res = await api.experiments()
      setData(res)
    } catch (e) {
      setData(null)
      setLoadError(e instanceof Error ? e.message : 'Failed to load experiments.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadExperiments()
  }, [loadExperiments])

  useEffect(() => {
    return () => {
      if (cmpPreviewUrl) URL.revokeObjectURL(cmpPreviewUrl)
    }
  }, [cmpPreviewUrl])

  function acceptCompareFile(next: File | null) {
    setCmpError(null)
    setCmpResult(null)
    if (cmpPreviewUrl) URL.revokeObjectURL(cmpPreviewUrl)
    if (!next) {
      setCmpFile(null)
      setCmpPreviewUrl(null)
      return
    }
    setCmpFile(next)
    setCmpPreviewUrl(URL.createObjectURL(next))
  }

  function handleCompareDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setDragging(false)
    const dropped = e.dataTransfer.files?.[0]
    if (dropped) acceptCompareFile(dropped)
  }

  async function runLiveCompare() {
    if (!cmpFile) return
    setCmpLoading(true)
    setCmpError(null)
    setCmpResult(null)
    try {
      const res = await api.compare(cmpFile, 'cpu')
      setCmpResult(res)
    } catch (err) {
      setCmpError(err instanceof Error ? err.message : 'Comparison failed.')
    } finally {
      setCmpLoading(false)
    }
  }

  const expA = data?.experiments?.exp_a_ordinary_aug
  const expB = data?.experiments?.exp_b_illum_bg_aug

  const chartData =
    expA && expB
      ? ['clean_test', 'brightness_low', 'brightness_high', 'contrast_shift', 'occlusion_cutout'].map(
          (splitKey) => {
            const aVal =
              splitKey === 'clean_test'
                ? expA.clean_test[metric]
                : expA.synthetic_stress_tests[splitKey]?.[metric] ?? 0
            const bVal =
              splitKey === 'clean_test'
                ? expB.clean_test[metric]
                : expB.synthetic_stress_tests[splitKey]?.[metric] ?? 0
            return {
              condition: STRESS_LABELS[splitKey] ?? splitKey,
              'Exp A': Number((aVal * 100).toFixed(2)),
              'Exp B': Number((bVal * 100).toFixed(2)),
            }
          }
        )
      : []

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div>
        <div className="mono" style={{ fontSize: '0.71rem', color: '#2a7b6f', letterSpacing: '0.1em', textTransform: 'uppercase' }}>
          Empirical Augmentation Study
        </div>
        <h1 className="serif" style={{ margin: '0.18rem 0 0.25rem 0', fontSize: '1.95rem' }}>
          Compare Experiments A vs B
        </h1>
        <p className="muted" style={{ margin: 0, fontSize: '0.9rem' }}>
          Real held-out seed=42 benchmarks (clean test &amp; synthetic stress perturbations) plus live side-by-side inference.
        </p>
      </div>

      {/* Honest interpretation banner */}
      {data && (
        <div className="ivory-note" style={{ display: 'flex', gap: '0.65rem', alignItems: 'flex-start' }}>
          <Info size={16} style={{ color: '#2a7b6f', flexShrink: 0, marginTop: '2px' }} />
          <div>
            <strong>Honest Interpretation:</strong> {data.ceiling_caveat}{' '}
            <span className="badge badge-amber" style={{ marginLeft: '0.4rem' }}>
              multi_seed_summary.json: {data.multi_seed_present ? 'Present' : 'Absent'}
            </span>
          </div>
        </div>
      )}

      {/* Clean test summary cards */}
      {expA && expB && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '0.9rem' }}>
          {(['accuracy', 'balanced_accuracy', 'macro_f1', 'spinach_f1'] as MetricKey[]).map((m) => {
            const a = expA.clean_test[m] * 100
            const b = expB.clean_test[m] * 100
            const delta = b - a
            return (
              <div key={m} className="panel-tight">
                <div className="muted" style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.07em' }}>
                  Clean Test · {METRIC_LABELS[m]}
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginTop: '0.4rem' }}>
                  <div>
                    <div className="subtle" style={{ fontSize: '0.7rem' }}>Exp A</div>
                    <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 600, color: '#1e4d36' }}>
                      {a.toFixed(2)}%
                    </div>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <div className="subtle" style={{ fontSize: '0.7rem' }}>Exp B</div>
                    <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 600, color: '#2a7b6f' }}>
                      {b.toFixed(2)}%
                    </div>
                  </div>
                </div>
                <div className="mono subtle" style={{ fontSize: '0.74rem', marginTop: '0.35rem' }}>
                  Δ (B − A): {delta >= 0 ? `+${delta.toFixed(2)}` : delta.toFixed(2)} pts
                </div>
              </div>
            )
          })}
        </div>
      )}

      {/* Interactive Recharts Benchmark Chart */}
      <section className="panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.8rem', marginBottom: '1rem' }}>
          <div>
            <h2 className="serif" style={{ margin: 0, fontSize: '1.35rem' }}>
              Clean &amp; Synthetic Stress-Test Comparison
            </h2>
            <div className="subtle" style={{ fontSize: '0.78rem' }}>
              Derived from held-out test copies — not external field validation
            </div>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }}>
            {(['accuracy', 'balanced_accuracy', 'macro_f1', 'spinach_f1'] as MetricKey[]).map((m) => (
              <button
                type="button"
                key={m}
                className={`btn ${metric === m ? 'btn-primary' : 'btn-secondary'}`}
                style={{ padding: '0.42rem 0.78rem', fontSize: '0.8rem' }}
                onClick={() => setMetric(m)}
              >
                {METRIC_LABELS[m]}
              </button>
            ))}
          </div>
        </div>

        {loading ? (
          <div
            style={{
              height: 260,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              borderRadius: '12px',
              background: '#f5f1e8',
              border: '1px dashed #d8d2c5',
              color: '#4b5d52',
              fontSize: '0.9rem',
            }}
          >
            Loading seed=42 benchmark metrics…
          </div>
        ) : loadError ? (
          <div
            role="alert"
            style={{
              padding: '1.25rem',
              borderRadius: '12px',
              background: '#fff1f2',
              border: '1px solid #fecdd3',
              color: '#881337',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: '0.75rem',
              fontSize: '0.88rem',
            }}
          >
            <span>Could not load benchmark data: {loadError}</span>
            <button type="button" className="btn btn-secondary" onClick={loadExperiments}>
              <RefreshCw size={14} /> Retry
            </button>
          </div>
        ) : !data?.comparison_present || chartData.length === 0 ? (
          <div
            style={{
              padding: '2.2rem 1.2rem',
              textAlign: 'center',
              borderRadius: '12px',
              background: '#f5f1e8',
              border: '1px dashed #d8d2c5',
            }}
          >
            <AlertCircle size={24} style={{ color: '#a16207', marginBottom: '0.45rem' }} />
            <div className="serif" style={{ fontSize: '1.2rem', marginBottom: '0.25rem' }}>
              Comparison benchmark unavailable
            </div>
            <p className="muted" style={{ fontSize: '0.85rem', margin: 0 }}>
              <code>comparison_exp_a_vs_exp_b.json</code> is missing or incomplete. Chart is hidden
              rather than displaying empty axes.
            </p>
          </div>
        ) : (
          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer>
              <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2ddd1" vertical={false} />
                <XAxis dataKey="condition" tick={{ fill: '#4b5d52', fontSize: 12 }} axisLine={{ stroke: '#d8d2c5' }} />
                <YAxis domain={[0, 100]} tick={{ fill: '#4b5d52', fontSize: 12 }} unit="%" axisLine={false} tickLine={false} />
                <Tooltip
                  cursor={{ fill: 'rgba(30,77,54,0.06)' }}
                  contentStyle={{
                    background: '#ffffff',
                    border: '1px solid #d8d2c5',
                    borderRadius: '10px',
                    color: '#13261c',
                  }}
                  formatter={(val: number) => [`${val.toFixed(2)}%`, '']}
                />
                <Legend wrapperStyle={{ color: '#4b5d52', fontSize: '0.82rem' }} />
                <Bar dataKey="Exp A" fill="#1e4d36" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Exp B" fill="#2a7b6f" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      {/* Read-only calibration reference table */}
      {expA?.calibration && expB?.calibration && (
        <section className="panel">
          <h3 className="serif" style={{ margin: '0 0 0.7rem 0', fontSize: '1.25rem' }}>
            Read-Only Calibration &amp; Bootstrap Reference (seed=42)
          </h3>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Val Temp (T)</th>
                  <th>Raw ECE</th>
                  <th>Calibrated ECE</th>
                  <th>Test Acc 95% CI</th>
                  <th>Test Errors</th>
                </tr>
              </thead>
              <tbody>
                {[
                  { name: 'Exp A (ordinary aug)', cal: expA.calibration },
                  { name: 'Exp B (illum & bg aug)', cal: expB.calibration },
                ].map(({ name, cal }) => (
                  <tr key={name}>
                    <td style={{ fontWeight: 600 }}>{name}</td>
                    <td className="mono">{cal.val_temperature_T.toFixed(4)}</td>
                    <td className="mono">{cal.test_raw_ece.toFixed(4)}</td>
                    <td className="mono">{cal.test_cal_ece.toFixed(4)}</td>
                    <td className="mono">
                      [{cal.test_acc_bootstrap_95ci[0].toFixed(4)}, {cal.test_acc_bootstrap_95ci[1].toFixed(4)}]
                    </td>
                    <td className="mono">{cal.test_errors.length}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="subtle" style={{ fontSize: '0.76rem', marginTop: '0.55rem' }}>
            Read-only display from <code>outputs/experiments_seed42/calibration_and_bootstrap_seed42.json</code>.
            Runtime prediction confidence and heuristic threshold remain unchanged.
          </div>
        </section>
      )}

      {/* Live Side-by-Side Comparison on Uploaded Photo */}
      <section className="panel">
        <div style={{ marginBottom: '0.9rem' }}>
          <h3 className="serif" style={{ margin: 0, fontSize: '1.25rem' }}>
            Live Side-by-Side Image Comparison
          </h3>
          <div className="muted" style={{ fontSize: '0.84rem' }}>
            Upload or drop a leaf photo to run both checkpoints on the exact same specimen.
          </div>
        </div>

        <input
          ref={fileRef}
          type="file"
          accept=".jpg,.jpeg,.png,image/jpeg,image/png"
          style={{ display: 'none' }}
          onChange={(e) => acceptCompareFile(e.target.files?.[0] ?? null)}
        />

        {!cmpPreviewUrl ? (
          <div
            className={`dropzone ${dragging ? 'dragging' : ''}`}
            role="button"
            tabIndex={0}
            style={{ padding: '1.8rem 1.2rem', marginBottom: '0.9rem' }}
            onClick={() => fileRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') fileRef.current?.click()
            }}
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleCompareDrop}
          >
            <Upload size={26} style={{ color: '#1e4d36', marginBottom: '0.45rem' }} />
            <div style={{ fontSize: '0.94rem', fontWeight: 600 }}>
              Drop a leaf image here, or browse
            </div>
            <div className="muted" style={{ fontSize: '0.8rem', marginTop: '0.2rem' }}>
              JPG / JPEG / PNG · Runs Exp A and Exp B side by side on CPU
            </div>
          </div>
        ) : (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: '0.9rem',
              padding: '0.75rem',
              borderRadius: '12px',
              background: '#f5f1e8',
              border: '1px solid #d8d2c5',
              marginBottom: '0.9rem',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.8rem', minWidth: 0 }}>
              <img
                src={cmpPreviewUrl}
                alt="Comparison specimen preview"
                style={{
                  width: 68,
                  height: 68,
                  objectFit: 'cover',
                  borderRadius: '10px',
                  border: '1px solid #d8d2c5',
                  flexShrink: 0,
                }}
              />
              <div style={{ minWidth: 0 }}>
                <div style={{ fontWeight: 600, fontSize: '0.88rem', wordBreak: 'break-word' }}>
                  {cmpFile?.name}
                </div>
                <div className="subtle mono" style={{ fontSize: '0.74rem' }}>
                  {cmpFile ? `${(cmpFile.size / 1024).toFixed(1)} KB` : ''}
                </div>
              </div>
            </div>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => fileRef.current?.click()}
              >
                <RefreshCw size={14} /> Replace
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => acceptCompareFile(null)}
                aria-label="Remove comparison image"
              >
                <Trash2 size={14} /> Remove
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={!cmpFile || cmpLoading}
                onClick={runLiveCompare}
              >
                <GitCompare size={15} /> {cmpLoading ? 'Comparing…' : 'Run A vs B'}
              </button>
            </div>
          </div>
        )}

        {cmpError && (
          <div
            role="alert"
            style={{
              background: '#fff1f2',
              border: '1px solid #fecdd3',
              borderRadius: '10px',
              padding: '0.68rem 0.9rem',
              color: '#881337',
              fontSize: '0.84rem',
              marginBottom: '0.8rem',
            }}
          >
            {cmpError}
          </div>
        )}

        {cmpResult && (
          <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
            <div style={{ marginBottom: '0.8rem' }}>
              <span className={`badge ${cmpResult.top1_agreement ? 'badge-lime' : 'badge-amber'}`}>
                {cmpResult.top1_agreement ? <CheckCircle2 size={13} /> : <AlertCircle size={13} />}
                {cmpResult.top1_agreement ? 'Models Agree on Top-1' : 'Models Disagree on Top-1'}
              </span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '0.8rem', marginBottom: '1rem' }}>
              <div className="panel-tight">
                <div className="subtle mono" style={{ fontSize: '0.7rem' }}>EXP A · STANDARD</div>
                <div className="serif" style={{ fontSize: '1.45rem', color: '#1e4d36' }}>{cmpResult.exp_a.predicted_class}</div>
                <div className="mono muted" style={{ fontSize: '0.82rem' }}>{cmpResult.exp_a.confidence_pct.toFixed(2)}% · {cmpResult.exp_a.inference_time_ms.toFixed(0)} ms</div>
              </div>
              <div className="panel-tight">
                <div className="subtle mono" style={{ fontSize: '0.7rem' }}>EXP B · ILLUM &amp; BG</div>
                <div className="serif" style={{ fontSize: '1.45rem', color: '#2a7b6f' }}>{cmpResult.exp_b.predicted_class}</div>
                <div className="mono muted" style={{ fontSize: '0.82rem' }}>{cmpResult.exp_b.confidence_pct.toFixed(2)}% · {cmpResult.exp_b.inference_time_ms.toFixed(0)} ms</div>
              </div>
              <div className="panel-tight">
                <div className="subtle mono" style={{ fontSize: '0.7rem' }}>CONFIDENCE DELTA (B − A)</div>
                <div className="mono" style={{ fontSize: '1.45rem', fontWeight: 600 }}>
                  {cmpResult.confidence_delta_b_minus_a >= 0 ? '+' : ''}
                  {(cmpResult.confidence_delta_b_minus_a * 100).toFixed(2)} pts
                </div>
              </div>
            </div>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Species</th>
                    <th>Exp A (%)</th>
                    <th>Exp B (%)</th>
                    <th>Delta B − A (pts)</th>
                  </tr>
                </thead>
                <tbody>
                  {cmpResult.deltas.map((row) => (
                    <tr key={row.class}>
                      <td>{row.class}</td>
                      <td className="mono">{row.exp_a_pct.toFixed(2)}%</td>
                      <td className="mono">{row.exp_b_pct.toFixed(2)}%</td>
                      <td className="mono">
                        {row.delta_b_minus_a_pct >= 0 ? `+${row.delta_b_minus_a_pct.toFixed(2)}` : row.delta_b_minus_a_pct.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </motion.div>
        )}
      </section>
    </div>
  )
}
