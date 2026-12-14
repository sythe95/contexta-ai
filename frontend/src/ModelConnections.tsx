import { useEffect, useState, type FormEvent } from 'react'

interface Provider {
  id: string
  label: string
  base_url: string
  model_example: string
}

interface Connection {
  id: string
  provider: string
  model: string
  base_url?: string
  has_api_key: boolean
}

interface ConnectionSettings {
  enabled: boolean
  providers: Provider[]
  active_id: string
  default: Connection
  connections: Connection[]
}

interface ConnectionForm {
  id?: string
  provider: string
  model: string
  base_url: string
  api_key: string
}

const emptyForm: ConnectionForm = { provider: 'nvidia', model: '', base_url: '', api_key: '' }
const endpoint = '/api/model-connections'

async function request<T>(path = '', options?: RequestInit): Promise<T> {
  const response = await fetch(endpoint + path, options)
  const data = await response.json()
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : 'Could not update model connections.')
  }
  return data as T
}

export default function ModelConnections() {
  const [settings, setSettings] = useState<ConnectionSettings>()
  const [form, setForm] = useState(emptyForm)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const [loadAttempt, setLoadAttempt] = useState(0)

  useEffect(() => {
    const abort = new AbortController()
    request<ConnectionSettings>('', { signal: abort.signal })
      .then(setSettings)
      .catch(() => {
        if (!abort.signal.aborted) setError('Could not load model connections.')
      })
    return () => abort.abort()
  }, [loadAttempt])

  function editForm(values: Partial<ConnectionForm>) {
    setForm(current => ({ ...current, ...values }))
    setMessage('')
    setError('')
  }

  async function perform(action: () => Promise<void>) {
    setBusy(true)
    setMessage('')
    setError('')
    try {
      await action()
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'The request failed.')
    } finally {
      setBusy(false)
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const testing = (event.nativeEvent as SubmitEvent).submitter?.getAttribute('value') === 'test'
    const options = {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(form),
    }
    void perform(async () => {
      if (testing) {
        const result = await request<{ message: string }>('/test', options)
        setMessage(result.message)
      } else {
        setSettings(await request<ConnectionSettings>('', options))
        setForm(emptyForm)
        setMessage('Connection saved and active for new questions.')
      }
    })
  }

  function activateConnection(id: string) {
    void perform(async () => {
      setSettings(await request<ConnectionSettings>(`/active/${id}`, { method: 'PUT' }))
      setMessage('Active model updated.')
    })
  }

  function removeConnection(id: string) {
    void perform(async () => {
      setSettings(await request<ConnectionSettings>(`/${id}`, { method: 'DELETE' }))
      if (form.id === id) setForm(emptyForm)
      setMessage('Connection removed.')
    })
  }

  if (!settings) {
    return (
      <div className="model-connections">
        {error ? <>
          <p role="alert">{error}</p>
          <button type="button" className="model-button" onClick={() => {
            setError('')
            setLoadAttempt(attempt => attempt + 1)
          }}>Retry</button>
        </> : <p role="status">Loading model connections…</p>}
      </div>
    )
  }
  if (!settings.enabled) {
    return <div className="model-connections"><p>Model connections are unavailable in demo mode. Open the normal app to connect a model.</p></div>
  }

  const provider = settings.providers.find(item => item.id === form.provider)
  const editing = settings.connections.find(item => item.id === form.id)
  const reuseKey = editing?.has_api_key && editing.provider === form.provider &&
    (form.provider !== 'custom' || editing.base_url === form.base_url.trim().replace(/\/+$/, ''))
  const connections = [settings.default, ...settings.connections]
  const name = (id: string) => settings.providers.find(item => item.id === id)?.label ?? 'Server default'

  return (
    <div className="model-connections">
      <section className="model-section" aria-labelledby="saved-connections">
        <h2 id="saved-connections">Saved connections</h2>
        <ul className="model-list">
          {connections.map(connection => {
            const active = connection.id === settings.active_id
            return (
              <li className={active ? 'model-row model-row-active' : 'model-row'} key={connection.id}>
                <div className="model-identity">
                  <strong>{name(connection.provider)}</strong>
                  <span>{connection.model}</span>
                </div>
                <div className="model-row-actions">
                  {active ? <span className="model-active-label">Active</span> :
                    <button type="button" className="model-button" disabled={busy}
                      aria-label={`Use ${connection.model}`} onClick={() => activateConnection(connection.id)}>Use model</button>}
                  {connection.id !== settings.default.id && <>
                    <button type="button" className="model-button" disabled={busy} aria-label={`Edit ${connection.model}`}
                      onClick={() => editForm({ id: connection.id, provider: connection.provider,
                        model: connection.model, base_url: connection.base_url ?? '', api_key: '' })}>Edit</button>
                    <button type="button" className="model-button" disabled={busy} aria-label={`Remove ${connection.model}`}
                      onClick={() => removeConnection(connection.id)}>Remove</button>
                  </>}
                </div>
              </li>
            )
          })}
        </ul>
      </section>

      <section className="model-section" aria-labelledby="connection-form-title">
        <h2 id="connection-form-title">{editing ? 'Edit connection' : 'Add a connection'}</h2>
        <form onSubmit={submit}>
          <fieldset className="model-fields" disabled={busy}>
            <div className="model-field">
              <label htmlFor="connection-provider">Provider</label>
              <select id="connection-provider" value={form.provider}
                onChange={event => editForm({ provider: event.target.value, api_key: '' })}>
                {settings.providers.map(item => <option value={item.id} key={item.id}>{item.label}</option>)}
              </select>
            </div>
            <div className="model-field">
              <label htmlFor="connection-model">Model ID</label>
              <input id="connection-model" value={form.model} required maxLength={250} placeholder={provider?.model_example}
                onChange={event => editForm({ model: event.target.value })} />
            </div>
            {form.provider === 'custom' ? <div className="model-field model-field-wide">
              <label htmlFor="connection-url">Base URL</label>
              <input id="connection-url" type="url" required value={form.base_url} placeholder="https://your-server.example/v1"
                onChange={event => editForm({ base_url: event.target.value })} />
            </div> : <p className="model-field-wide provider-endpoint">{provider?.base_url}</p>}
            {form.provider === 'ollama' ? <p className="model-field-wide">Start Ollama and enter an installed model ID.</p> :
              <div className="model-field model-field-wide">
                <label htmlFor="connection-key">API key{form.provider === 'custom' ? ' (optional for local servers)' : ''}</label>
                <input id="connection-key" type="password" autoComplete="off" value={form.api_key}
                  placeholder={reuseKey ? 'Leave blank to keep the saved key' : undefined}
                  required={!reuseKey && form.provider !== 'custom'}
                  onChange={event => editForm({ api_key: event.target.value })} />
              </div>}
            <div className="model-form-actions model-field-wide">
              <button type="submit" className="model-button" value="test">Test connection</button>
              <button type="submit" className="model-button model-primary" value="save">Save and use</button>
              {editing && <button type="button" className="model-button"
                onClick={() => editForm({ ...emptyForm, id: undefined })}>Cancel edit</button>}
            </div>
          </fieldset>
        </form>
        {busy && <p role="status">Working…</p>}
        {message && <p role="status">{message}</p>}
        {error && <p role="alert" className="model-error">{error}</p>}
      </section>
    </div>
  )
}
