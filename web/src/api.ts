export interface User {
  username: string
  role: 'viewer' | 'researcher' | 'admin'
  display_name: string
  created_utc: string
}

export interface Permissions {
  save_log: boolean
  edit_ground_truth: boolean
  export_csv: boolean
  manage_users: boolean
}

export interface AuthState {
  authenticated: boolean
  user: User | null
  permissions?: Permissions
}

export interface ClassMeta {
  class: string
  count: number
  scientific: string
  common: string
  description: string
  visual_cue: string
}

export interface OverviewData {
  title: string
  subtitle: string
  research_question: string
  taxonomy_note: string
  scope_disclaimer: string
  hardware_caveat: string
  ceiling_caveat: string
  multi_seed_present: boolean
  calibration_present: boolean
  comparison_present: boolean
  total_images: number
  classes: ClassMeta[]
  devices: string[]
  models: Record<
    string,
    { name: string; label: string; config_status: string; checkpoint_exists: boolean }
  >
}

export interface GalleryClass {
  class: string
  scientific: string
  common: string
  description: string
  visual_cue: string
  total_count: number
  samples: { filename: string; url: string }[]
}

export interface PredictResponse {
  experiment: string
  model_version: string
  config_status: string
  device: string
  predicted_class: string
  confidence: number
  confidence_pct: number
  inference_time_ms: number
  low_confidence_warning: boolean
  low_confidence_threshold: number
  confidence_threshold_note: string
  is_ood: boolean
  abstained?: boolean
  status_badge?: string
  display_label: string
  abstention_message: string
  ood_mode: string
  ood_note: string
  energy_score: number | null
  max_cosine_similarity: number | null
  probabilities: { class: string; probability: number; probability_pct: number }[]
  scope: string
  warnings: string[]
  image_info: { filename: string; width: number; height: number; byte_size: number }
}

export interface CompareResponse {
  top1_agreement: boolean
  confidence_delta_b_minus_a: number
  exp_a: {
    experiment: string
    predicted_class: string
    confidence: number
    confidence_pct: number
    inference_time_ms: number
    config_status: string
  }
  exp_b: {
    experiment: string
    predicted_class: string
    confidence: number
    confidence_pct: number
    inference_time_ms: number
    config_status: string
  }
  deltas: {
    class: string
    exp_a_pct: number
    exp_b_pct: number
    delta_b_minus_a_pct: number
  }[]
  warnings: string[]
}

export interface SplitMetrics {
  accuracy: number
  balanced_accuracy: number
  macro_f1: number
  spinach_f1: number
  spinach_precision: number
  spinach_recall: number
}

export interface ExperimentsResponse {
  seed: number
  comparison_present: boolean
  calibration_present: boolean
  multi_seed_present: boolean
  ceiling_caveat: string
  experiments: Record<
    string,
    {
      experiment: string
      best_val_macro_f1: number
      elapsed_sec: number
      note: string
      clean_test: SplitMetrics
      synthetic_stress_tests: Record<string, SplitMetrics>
      calibration: {
        val_temperature_T: number
        test_raw_ece: number
        test_cal_ece: number
        test_acc_bootstrap_95ci: number[]
        test_errors: { path: string; true: string; pred: string; conf: number }[]
      } | null
    }
  >
}

export interface SessionRecord {
  record_id: string
  timestamp_utc: string
  sample_id: string
  sensor_source_label: 'disconnected' | 'simulated' | 'physical'
  device_id: string
  temperature_c: number | null
  humidity_percent: number | null
  light_lux: number | null
  model_version: string
  config_status: string
  predicted_class: string
  confidence: number | null
  inference_time_ms: number | null
  low_confidence_warning: boolean
  notes: string
  confirmed_ground_truth: string | null
}

export interface SensorReading {
  device_id: string
  timestamp: string
  temperature_c: number
  humidity_percent: number
  light_lux: number
  source_label?: string
}

export interface SensorResponse {
  ok: boolean
  state: 'Disconnected' | 'Simulated' | 'Physical'
  requested_state: 'Disconnected' | 'Simulated' | 'Physical'
  source_label: 'disconnected' | 'simulated' | 'physical'
  serial_port: string
  reading: SensorReading | null
  error: string | null
  hardware_caveat: string
  history: SensorReading[]
}

export interface AssistantResponse {
  reply: string
  mode: 'gemini-live' | 'grounded-faq' | 'guarded-refusal'
  notice?: string
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    credentials: 'include',
    ...init,
  })
  const ct = res.headers.get('content-type') || ''
  const data = ct.includes('application/json') ? await res.json() : await res.text()
  if (!res.ok) {
    const msg =
      typeof data === 'object' && data && 'error' in data
        ? String((data as { error: string }).error)
        : `Request failed (${res.status})`
    throw new Error(msg)
  }
  return data as T
}

export const api = {
  me: () => req<AuthState>('/api/auth/me'),
  login: (username: string, password: string) =>
    req<AuthState>('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    }),
  register: (payload: {
    username: string
    password: string
    role: 'viewer' | 'researcher'
    display_name: string
  }) =>
    req<AuthState>('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  logout: () => req<AuthState>('/api/auth/logout', { method: 'POST' }),
  resetPasswordWithToken: (token: string, new_password: string) =>
    req<{ ok: boolean; message: string }>('/api/auth/recovery/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token, new_password }),
    }),
  overview: () => req<OverviewData>('/api/overview'),
  gallery: (perClass = 6) => req<{ classes: GalleryClass[] }>(`/api/gallery?per_class=${perClass}`),
  predict: (file: File, experiment: string, device: string) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('experiment', experiment)
    fd.append('device', device)
    return req<PredictResponse>('/api/predict', { method: 'POST', body: fd })
  },
  compare: (file: File, device: string) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('device', device)
    return req<CompareResponse>('/api/compare', { method: 'POST', body: fd })
  },
  experiments: () => req<ExperimentsResponse>('/api/experiments'),
  sessions: (limit = 200) =>
    req<{ records: SessionRecord[]; count: number }>(`/api/sessions?limit=${limit}`),
  saveSession: (payload: Record<string, unknown>) =>
    req<{ record_id: string; saved: boolean }>('/api/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  updateGroundTruth: (recordId: string, confirmed_ground_truth: string, notes: string) =>
    req<{ updated: boolean }>(`/api/sessions/${recordId}/ground-truth`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confirmed_ground_truth, notes }),
    }),
  sensors: () => req<SensorResponse>('/api/sensors'),
  setSensorMode: (mode: 'Disconnected' | 'Simulated' | 'Physical', serial_port?: string) =>
    req<SensorResponse>('/api/sensors/mode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode, ...(serial_port !== undefined ? { serial_port } : {}) }),
    }),
  askAssistant: (message: string) =>
    req<AssistantResponse>('/api/assistant', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
    }),
}

export const CANONICAL_CLASSES = [
  'Purslane',
  'Radish Leaves',
  'Red Amaranth',
  'Spinach',
  'Sweet Pumpkin Leaves',
] as const
