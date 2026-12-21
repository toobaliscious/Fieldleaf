import { useEffect, useMemo, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Search, Download, X, Database, Edit3, AlertCircle, RefreshCw } from 'lucide-react'
import {
  api,
  CANONICAL_CLASSES,
  type Permissions,
  type SessionRecord,
} from '../api'

export function HistoryPage({
  permissions,
  onToast,
}: {
  permissions: Permissions
  onToast: (msg: string, tone?: 'ok' | 'err') => void
}) {
  const [records, setRecords] = useState<SessionRecord[]>([])
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [exporting, setExporting] = useState(false)
  const [exportError, setExportError] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [sourceFilter, setSourceFilter] = useState('all')
  const [speciesFilter, setSpeciesFilter] = useState('all')
  const [selected, setSelected] = useState<SessionRecord | null>(null)
  const [editGt, setEditGt] = useState('')
  const [editNotes, setEditNotes] = useState('')
  const [saving, setSaving] = useState(false)

  async function refresh() {
    setLoading(true)
    setLoadError(null)
    try {
      const res = await api.sessions(200)
      setRecords(res.records)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load sessions.'
      setLoadError(msg)
      onToast(msg, 'err')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    refresh()
  }, [])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return records.filter((r) => {
      if (sourceFilter !== 'all' && r.sensor_source_label !== sourceFilter) return false
      if (speciesFilter !== 'all' && r.predicted_class !== speciesFilter) return false
      if (!q) return true
      return (
        r.sample_id.toLowerCase().includes(q) ||
        r.predicted_class.toLowerCase().includes(q) ||
        (r.confirmed_ground_truth || '').toLowerCase().includes(q) ||
        r.notes.toLowerCase().includes(q) ||
        r.record_id.toLowerCase().includes(q)
      )
    })
  }, [records, query, sourceFilter, speciesFilter])

  function openDetail(r: SessionRecord) {
    setSelected(r)
    setEditGt(r.confirmed_ground_truth || '')
    setEditNotes(r.notes || '')
  }

  async function handleSaveGt() {
    if (!selected) return
    setSaving(true)
    try {
      await api.updateGroundTruth(selected.record_id, editGt, editNotes)
      onToast(`Updated ground truth for ${selected.record_id.slice(0, 8)}.`)
      await refresh()
      setSelected(null)
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Update failed.', 'err')
    } finally {
      setSaving(false)
    }
  }

  async function handleExportCsv() {
    if (!permissions.export_csv) {
      onToast('Export requires researcher or admin role.', 'err')
      return
    }
    setExporting(true)
    setExportError(null)
    try {
      const res = await fetch('/api/sessions/export.csv', { credentials: 'include' })
      if (!res.ok) {
        let msg = `CSV export failed (${res.status}).`
        const ct = res.headers.get('content-type') || ''
        if (ct.includes('application/json')) {
          const errData = (await res.json()) as { error?: string }
          if (errData?.error) msg = errData.error
        }
        throw new Error(msg)
      }
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = 'fieldleaf_session_log.csv'
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
      onToast('Exported sanitized CSV.')
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'CSV export failed.'
      setExportError(msg)
      onToast(msg, 'err')
    } finally {
      setExporting(false)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.35rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', flexWrap: 'wrap', gap: '0.8rem' }}>
        <div>
          <div className="mono" style={{ fontSize: '0.71rem', color: '#1e4d36', letterSpacing: '0.1em', textTransform: 'uppercase' }}>
            Traceable SQLite Log
          </div>
          <h1 className="serif" style={{ margin: '0.18rem 0 0.25rem 0', fontSize: '1.95rem' }}>
            Research Session History
          </h1>
          <p className="muted" style={{ margin: 0, fontSize: '0.88rem' }}>
            Search logged predictions, inspect telemetry provenance, and update manually verified ground truth.
          </p>
        </div>

        {!loading && !loadError && records.length > 0 && (
          <button
            type="button"
            className="btn btn-primary"
            disabled={!permissions.export_csv || exporting}
            title={!permissions.export_csv ? 'Researcher or admin role required' : 'Download sanitized CSV'}
            onClick={handleExportCsv}
          >
            <Download size={15} /> {exporting ? 'Exporting…' : 'Export Sanitized CSV'}
          </button>
        )}
      </div>

      {exportError && (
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
          {exportError}
        </div>
      )}

      {/* Filters (hidden when genuinely empty or failed to load) */}
      {!loading && !loadError && records.length > 0 && (
        <div className="panel-tight" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: '0.75rem' }}>
          <div style={{ position: 'relative' }}>
            <Search size={15} style={{ position: 'absolute', left: '0.75rem', top: '50%', transform: 'translateY(-50%)', color: '#6f7f75' }} />
            <input
              className="input"
              style={{ paddingLeft: '2.2rem' }}
              placeholder="Search sample ID, notes, species…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <select className="select" value={speciesFilter} onChange={(e) => setSpeciesFilter(e.target.value)}>
            <option value="all">All predicted species</option>
            {CANONICAL_CLASSES.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
          <select className="select" value={sourceFilter} onChange={(e) => setSourceFilter(e.target.value)}>
            <option value="all">All sensor sources</option>
            <option value="disconnected">Disconnected</option>
            <option value="simulated">Simulated</option>
            <option value="physical">Physical</option>
          </select>
        </div>
      )}

      {!permissions.edit_ground_truth && (
        <div className="ivory-note">
          Read-only viewer mode: you can inspect and filter logs, while ground-truth edits and CSV
          export require a <strong>researcher</strong> or <strong>admin</strong> account (enforced server-side).
        </div>
      )}

      {loading ? (
        <div className="muted">Loading persisted records…</div>
      ) : loadError ? (
        <div
          className="panel"
          role="alert"
          style={{
            textAlign: 'center',
            padding: '2.4rem 1.4rem',
            background: '#fff1f2',
            borderColor: '#fecdd3',
          }}
        >
          <AlertCircle size={30} style={{ color: '#9f1239', marginBottom: '0.6rem' }} />
          <div className="serif" style={{ fontSize: '1.28rem', color: '#881337', marginBottom: '0.3rem' }}>
            Could not load session history
          </div>
          <p style={{ fontSize: '0.86rem', color: '#881337', margin: '0 0 1rem 0' }}>
            {loadError}
          </p>
          <button type="button" className="btn btn-secondary" onClick={refresh}>
            <RefreshCw size={14} /> Retry
          </button>
        </div>
      ) : filtered.length === 0 ? (
        <div className="panel" style={{ textAlign: 'center', padding: '3rem 1.4rem' }}>
          <Database size={32} style={{ color: '#6f7f75', marginBottom: '0.7rem' }} />
          <div className="serif" style={{ fontSize: '1.3rem', marginBottom: '0.35rem' }}>
            {records.length === 0 ? 'No session records logged yet' : 'No records match your filters'}
          </div>
          <p className="muted" style={{ fontSize: '0.86rem', margin: 0 }}>
            {records.length === 0
              ? 'Head to Identify a Leaf to classify a specimen and save it to SQLite.'
              : 'Try clearing the search query or changing the species/sensor filters.'}
          </p>
        </div>
      ) : (
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Time (UTC)</th>
                <th>Sample ID</th>
                <th>Predicted</th>
                <th>Conf</th>
                <th>Ground Truth</th>
                <th>Sensor</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r) => (
                <tr key={r.record_id}>
                  <td className="mono" style={{ fontSize: '0.76rem', color: '#4b5d52' }}>
                    {r.timestamp_utc.replace('T', ' ').slice(0, 19)}
                  </td>
                  <td className="mono">{r.sample_id || '—'}</td>
                  <td style={{ fontWeight: 600 }}>{r.predicted_class}</td>
                  <td className="mono">
                    {r.confidence !== null ? `${(r.confidence * 100).toFixed(1)}%` : '—'}
                  </td>
                  <td>
                    {r.confirmed_ground_truth ? (
                      <span className="badge badge-lime">{r.confirmed_ground_truth}</span>
                    ) : (
                      <span className="badge">Unverified</span>
                    )}
                  </td>
                  <td>
                    <span
                      className={`badge ${
                        r.sensor_source_label === 'physical'
                          ? 'badge-cyan'
                          : r.sensor_source_label === 'simulated'
                            ? 'badge-amber'
                            : ''
                      }`}
                    >
                      {r.sensor_source_label}
                    </span>
                  </td>
                  <td>
                    <button type="button" className="btn btn-secondary" style={{ padding: '0.32rem 0.65rem', fontSize: '0.78rem' }} onClick={() => openDetail(r)}>
                      <Edit3 size={13} /> Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Detail & Manual Ground Truth Modal */}
      <AnimatePresence>
        {selected && (
          <motion.div
            className="modal-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setSelected(null)}
          >
            <motion.div
              className="modal-card"
              style={{ maxWidth: '580px' }}
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              onClick={(e) => e.stopPropagation()}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
                <div>
                  <div className="mono subtle" style={{ fontSize: '0.72rem' }}>RECORD {selected.record_id}</div>
                  <h2 className="serif" style={{ margin: '0.1rem 0 0 0', fontSize: '1.45rem' }}>
                    Session Detail
                  </h2>
                </div>
                <button type="button" className="btn btn-secondary" onClick={() => setSelected(null)}>
                  <X size={16} />
                </button>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.65rem', marginBottom: '1rem' }}>
                <div className="panel-tight">
                  <div className="subtle" style={{ fontSize: '0.72rem' }}>Predicted Species</div>
                  <div style={{ fontWeight: 700, color: '#1e4d36' }}>{selected.predicted_class}</div>
                </div>
                <div className="panel-tight">
                  <div className="subtle" style={{ fontSize: '0.72rem' }}>Confidence / Latency</div>
                  <div className="mono">
                    {selected.confidence !== null ? `${(selected.confidence * 100).toFixed(2)}%` : '—'} ·{' '}
                    {selected.inference_time_ms !== null ? `${selected.inference_time_ms.toFixed(0)} ms` : '—'}
                  </div>
                </div>
                <div className="panel-tight">
                  <div className="subtle" style={{ fontSize: '0.72rem' }}>Sensor Source</div>
                  <div className="mono">{selected.sensor_source_label}</div>
                </div>
                <div className="panel-tight">
                  <div className="subtle" style={{ fontSize: '0.72rem' }}>Temp / RH / Lux</div>
                  <div className="mono" style={{ fontSize: '0.82rem' }}>
                    {selected.temperature_c ?? '—'} °C / {selected.humidity_percent ?? '—'}% / {selected.light_lux ?? '—'}
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                <div>
                  <label className="field-label">Researcher-Confirmed Ground Truth</label>
                  <select
                    className="select"
                    value={editGt}
                    disabled={!permissions.edit_ground_truth}
                    onChange={(e) => setEditGt(e.target.value)}
                  >
                    <option value="">Leave blank (unverified)</option>
                    {CANONICAL_CLASSES.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="field-label">Notes</label>
                  <input
                    className="input"
                    value={editNotes}
                    disabled={!permissions.edit_ground_truth}
                    onChange={(e) => setEditNotes(e.target.value)}
                    placeholder="Manual verification notes…"
                  />
                </div>
                {permissions.edit_ground_truth && (
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={saving}
                    onClick={handleSaveGt}
                  >
                    {saving ? 'Updating…' : 'Save Verified Ground Truth'}
                  </button>
                )}
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
