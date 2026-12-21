import { useState } from 'react'
import { Thermometer, Droplets, Sun, Radio, RefreshCw, Info } from 'lucide-react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts'
import { api, type SensorResponse } from '../api'

export function SensorsPage({
  sensor,
  onSensorChange,
  onToast,
}: {
  sensor: SensorResponse | null
  onSensorChange: (next: SensorResponse) => void
  onToast: (msg: string, tone?: 'ok' | 'err') => void
}) {
  const [port, setPort] = useState(sensor?.serial_port || '')
  const [busy, setBusy] = useState(false)
  const [chartSeries, setChartSeries] = useState<'climate' | 'lux'>('climate')

  async function switchMode(mode: 'Disconnected' | 'Simulated' | 'Physical') {
    setBusy(true)
    try {
      const next = await api.setSensorMode(mode, mode === 'Physical' ? port : undefined)
      onSensorChange(next)
      onToast(`Sensor mode set to ${mode} (${next.source_label})`)
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Mode switch failed.', 'err')
    } finally {
      setBusy(false)
    }
  }

  async function sampleNow() {
    setBusy(true)
    try {
      const next = await api.sensors()
      onSensorChange(next)
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Read failed.', 'err')
    } finally {
      setBusy(false)
    }
  }

  const r = sensor?.reading
  const historyData = (sensor?.history || []).map((h, i) => ({
    idx: `#${i + 1}`,
    temp: h.temperature_c,
    humidity: h.humidity_percent,
    lux: Math.round(h.light_lux),
  }))

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.4rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', flexWrap: 'wrap', gap: '0.8rem' }}>
        <div>
          <div className="mono" style={{ fontSize: '0.71rem', color: '#2a7b6f', letterSpacing: '0.1em', textTransform: 'uppercase' }}>
            Hardware Abstraction Layer
          </div>
          <h1 className="serif" style={{ margin: '0.18rem 0 0.25rem 0', fontSize: '1.95rem' }}>
            Environmental Monitoring
          </h1>
          <p className="muted" style={{ margin: 0, fontSize: '0.88rem' }}>
            Explicitly labelled Disconnected, Simulated, and Physical ESP32 ambient telemetry streams.
          </p>
        </div>

        <button type="button" className="btn btn-secondary" disabled={busy} onClick={sampleNow}>
          <RefreshCw size={15} /> Sample Reading
        </button>
      </div>

      {/* Mode Switcher */}
      <div className="panel" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.6rem', alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
            {(['Disconnected', 'Simulated', 'Physical'] as const).map((m) => (
              <button
                type="button"
                key={m}
                disabled={busy}
                className={`btn ${sensor?.requested_state === m ? 'btn-primary' : 'btn-secondary'}`}
                onClick={() => switchMode(m)}
              >
                <Radio size={14} /> {m}
              </button>
            ))}
          </div>
          <span
            className={`badge ${
              sensor?.source_label === 'physical'
                ? 'badge-cyan'
                : sensor?.source_label === 'simulated'
                  ? 'badge-amber'
                  : ''
            }`}
          >
            source: {sensor?.source_label || 'disconnected'}
          </span>
        </div>

        {sensor?.requested_state === 'Physical' && (
          <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap', maxWidth: '420px' }}>
            <input
              className="input"
              placeholder="Serial port (e.g., COM3)"
              value={port}
              onChange={(e) => setPort(e.target.value)}
            />
            <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => switchMode('Physical')}>
              Apply Port
            </button>
          </div>
        )}

        {sensor?.source_label === 'simulated' && (
          <div className="ivory-note" style={{ borderLeftColor: '#a16207' }}>
            <strong>Simulated Mode:</strong> Values shown below are deterministically generated
            for software verification. They are <strong>never</strong> labelled as physical ESP32 measurements.
          </div>
        )}

        {sensor?.error && sensor.requested_state !== 'Disconnected' && (
          <div
            style={{
              background: '#fef9c3',
              border: '1px solid #fde047',
              borderRadius: '10px',
              padding: '0.68rem 0.9rem',
              color: '#713f12',
              fontSize: '0.84rem',
            }}
          >
            {sensor.error}
          </div>
        )}
      </div>

      {/* Live Metric Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem' }}>
        {[
          {
            label: 'Temperature',
            val: r ? `${r.temperature_c.toFixed(1)} °C` : '—',
            icon: Thermometer,
            color: '#1e4d36',
          },
          {
            label: 'Relative Humidity',
            val: r ? `${r.humidity_percent.toFixed(1)} %` : '—',
            icon: Droplets,
            color: '#2a7b6f',
          },
          {
            label: 'Ambient Light',
            val: r ? `${Math.round(r.light_lux).toLocaleString()} lux` : '—',
            icon: Sun,
            color: '#a16207',
          },
        ].map((card) => {
          const Icon = card.icon
          return (
            <div key={card.label} className="panel">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="muted" style={{ fontSize: '0.78rem', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                  {card.label}
                </span>
                <Icon size={18} style={{ color: card.color }} />
              </div>
              <div className="mono" style={{ fontSize: '2rem', fontWeight: 600, margin: '0.45rem 0 0.25rem' }}>
                {card.val}
              </div>
              <div className="subtle mono" style={{ fontSize: '0.72rem' }}>
                {r ? `${r.device_id} · ${sensor?.source_label}` : 'Awaiting connection'}
              </div>
            </div>
          )
        })}
      </div>

      {/* Rolling History Chart */}
      <section className="panel">
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: '0.7rem',
            marginBottom: '0.85rem',
          }}
        >
          <h3 className="serif" style={{ margin: 0, fontSize: '1.25rem' }}>
            Session Telemetry History ({historyData.length} sample{historyData.length === 1 ? '' : 's'})
          </h3>
          {historyData.length > 0 && (
            <div style={{ display: 'flex', gap: '0.4rem' }}>
              <button
                type="button"
                className={`btn ${chartSeries === 'climate' ? 'btn-primary' : 'btn-secondary'}`}
                style={{ padding: '0.38rem 0.72rem', fontSize: '0.78rem' }}
                onClick={() => setChartSeries('climate')}
              >
                Temp &amp; Humidity
              </button>
              <button
                type="button"
                className={`btn ${chartSeries === 'lux' ? 'btn-primary' : 'btn-secondary'}`}
                style={{ padding: '0.38rem 0.72rem', fontSize: '0.78rem' }}
                onClick={() => setChartSeries('lux')}
              >
                Ambient Light (lux)
              </button>
            </div>
          )}
        </div>

        {historyData.length === 0 ? (
          <div
            style={{
              padding: '2.1rem 1.2rem',
              textAlign: 'center',
              borderRadius: '12px',
              background: '#f5f1e8',
              border: '1px dashed #d8d2c5',
            }}
          >
            <Radio size={24} style={{ color: '#6f7f75', marginBottom: '0.45rem' }} />
            <div className="serif" style={{ fontSize: '1.15rem', marginBottom: '0.25rem' }}>
              No telemetry sampled yet
            </div>
            <p className="muted" style={{ fontSize: '0.84rem', margin: 0 }}>
              Switch to <strong>Simulated</strong> mode for deterministic test readings, or attach a
              configured <strong>Physical</strong> ESP32 serial port and click <strong>Sample Reading</strong>.
            </p>
          </div>
        ) : (
          <div style={{ width: '100%', height: 260 }}>
            <ResponsiveContainer>
              <LineChart data={historyData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2ddd1" vertical={false} />
                <XAxis dataKey="idx" tick={{ fill: '#4b5d52', fontSize: 12 }} axisLine={{ stroke: '#d8d2c5' }} />
                <YAxis tick={{ fill: '#4b5d52', fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{
                    background: '#ffffff',
                    border: '1px solid #d8d2c5',
                    borderRadius: '10px',
                    color: '#13261c',
                  }}
                />
                {chartSeries === 'climate' ? (
                  <>
                    <Line type="monotone" dataKey="temp" name="Temp (°C)" stroke="#1e4d36" strokeWidth={2.2} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="humidity" name="Humidity (%)" stroke="#2a7b6f" strokeWidth={2.2} dot={{ r: 3 }} />
                  </>
                ) : (
                  <Line type="monotone" dataKey="lux" name="Light (lux)" stroke="#a16207" strokeWidth={2.2} dot={{ r: 3 }} />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      <div className="ivory-note" style={{ display: 'flex', gap: '0.6rem', alignItems: 'flex-start' }}>
        <Info size={16} style={{ color: '#2a7b6f', flexShrink: 0, marginTop: '2px' }} />
        <span>
          <strong>Hardware Boundary:</strong> {sensor?.hardware_caveat ||
            'ESP32 firmware is unbuilt/untested ambient telemetry bench prep only. MobileNetV3-Small inference executes locally on this host workstation.'}
        </span>
      </div>
    </div>
  )
}
