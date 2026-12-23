import React, { useEffect, useState, useCallback, Component } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ShieldCheck, LayoutDashboard, Inbox, Users, Store, Activity, Package,
  ClipboardList, LogOut, ChevronRight, ChevronLeft, Search, ArrowUpRight,
  Info, UploadCloud, AlertTriangle, XCircle, Eye, EyeOff, Menu, X,
  Fingerprint, ScanLine, FileImage, RefreshCw, IndianRupee, CircleCheck,
  Database, ArrowLeft, LockKeyhole, ZoomIn, CheckCircle2, Sparkles
} from 'lucide-react'
import './style.css'

const reasons = {
  damaged_food: 'Damaged food',
  missing_item: 'Missing item',
  wrong_item: 'Wrong item',
  late_delivery: 'Late delivery',
  other: 'Other'
}
const statuses = {
  pending_review: 'Pending review',
  needs_evidence: 'Evidence requested',
  approved: 'Approved · simulated',
  declined: 'Declined · simulated',
  historical_pending: 'Historical pending',
  historical_refunded: 'Historical refunded',
  historical_closed: 'Historical closed'
}
const notePresets = {
  approved: [
    'Manual review completed; evidence and order history appear consistent. Simulated refund approved.',
    'Approved partial simulated refund after verifying complaint details.'
  ],
  needs_evidence: [
    'Please upload a clearer photo showing the full order and packaging.',
    'Submitted image matches an earlier order. Please provide a new original photo for this delivery.'
  ],
  declined: [
    'Insufficient supporting evidence after manual review of image signals and order history.',
    'Declined simulated refund following duplicate evidence verification.'
  ]
}

const fmt = new Intl.NumberFormat('en-IN')
const money = v => new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 2, minimumFractionDigits: 0 }).format((v || 0) / 100)
const pct = v => v == null ? '—' : (v * 100).toFixed(1) + '%'
const date = t => t ? new Date(t * 1000).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' }) : '—'
const datetime = t => t ? new Date(t * 1000).toLocaleString('en-IN', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZone: 'UTC' }) : '—'
const titleCase = k => k?.replaceAll('_', ' ').replace(/^./, s => s.toUpperCase()) || '—'

async function api(path, options = {}) {
  const headers = { 'X-ClaimGuard-Client': 'portal', ...(options.headers || {}) }
  if (options.body && !(options.body instanceof FormData)) {
    headers['Content-Type'] = 'application/json'
    options = { ...options, body: JSON.stringify(options.body) }
  }
  const res = await fetch('/api' + path, { ...options, headers, credentials: 'same-origin' })
  if (!res.ok) {
    let msg = 'Request failed. Please try again.'
    try {
      const j = await res.json()
      msg = typeof j.detail === 'string' ? j.detail : msg
    } catch {}
    const err = new Error(msg)
    err.status = res.status
    throw err
  }
  return res.json()
}

function useDebounced(value, delay = 200) {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), delay)
    return () => clearTimeout(id)
  }, [value, delay])
  return debounced
}

function useRemote(path, refresh = 0) {
  const [state, setState] = useState({ loading: true, data: null, error: null })
  useEffect(() => {
    let active = true
    setState(prev => ({ loading: true, data: prev.data, error: null }))
    if (!path) return () => { active = false }
    api(path)
      .then(data => active && setState({ loading: false, data, error: null }))
      .catch(e => active && setState({ loading: false, data: null, error: e.message }))
    return () => { active = false }
  }, [path, refresh])
  return state
}

class ErrorBoundary extends Component {
  constructor(props) {
    super(props)
    this.state = { error: null }
  }
  static getDerivedStateFromError(error) {
    return { error }
  }
  render() {
    if (this.state.error) {
      return (
        <div className="startup">
          <div className="card error-boundary">
            <AlertTriangle size={28} />
            <h2>Something went wrong</h2>
            <p className="muted">{this.state.error.message || 'An unexpected interface error occurred.'}</p>
            <button className="btn primary" onClick={() => window.location.reload()}>
              <RefreshCw size={16} /> Reload workspace
            </button>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}

function ToastStack({ toasts, onDismiss }) {
  if (!toasts.length) return null
  return (
    <div className="toast-stack" role="status" aria-live="polite">
      {toasts.map(t => (
        <div key={t.id} className={'toast ' + (t.tone || 'info')}>
          {t.tone === 'error' ? <AlertTriangle size={17} /> : <CheckCircle2 size={17} />}
          <span>{t.message}</span>
          <button className="icon-btn toast-close" onClick={() => onDismiss(t.id)} aria-label="Dismiss notification">
            <X size={15} />
          </button>
        </div>
      ))}
    </div>
  )
}

function Lightbox({ item, onClose }) {
  useEffect(() => {
    if (!item) return
    const onKey = e => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [item, onClose])
  if (!item) return null
  return (
    <div className="modal-backdrop lightbox-backdrop" onClick={e => { if (e.target === e.currentTarget) onClose() }}>
      <div className="lightbox" role="dialog" aria-modal="true" aria-label={item.title || 'Evidence preview'}>
        <div className="lightbox-head">
          <div>
            <b>{item.title || 'Evidence preview'}</b>
            {item.subtitle && <small>{item.subtitle}</small>}
          </div>
          <div className="lightbox-actions">
            <a className="btn secondary small" href={item.src} target="_blank" rel="noreferrer">
              Open raw <ArrowUpRight size={14} />
            </a>
            <button className="icon-btn" onClick={onClose} aria-label="Close preview">
              <X size={20} />
            </button>
          </div>
        </div>
        <div className="lightbox-body">
          <img src={item.src} alt={item.title || 'Evidence preview'} />
        </div>
      </div>
    </div>
  )
}

function Loading() { return <div className="empty"><span className="spinner" /> Loading…</div> }
function ErrorBox({ message }) { return <div className="error" role="alert"><AlertTriangle size={18} /><span>{message}</span></div> }
function Remote({ state, children }) {
  if (state.loading && !state.data) return <Loading />
  if (state.error) return <ErrorBox message={state.error} />
  return <div className={state.loading ? 'refreshing' : ''}>{children(state.data)}</div>
}
function Badge({ status }) {
  const tone = status?.includes('approved') || status?.includes('refunded')
    ? 'green'
    : status === 'declined'
      ? 'red'
      : status === 'needs_evidence'
        ? 'amber'
        : status === 'pending_review'
          ? 'blue'
          : 'neutral'
  return <span className={'badge ' + tone}><span className="dot" />{statuses[status] || titleCase(status)}</span>
}
function RiskTag({ value, priority }) {
  const safe = Math.max(0, Math.min(1, Number(value) || 0))
  return (
    <span className={'risk-tag ' + (priority === 'manual_review_priority' ? 'risk-high' : 'risk-normal')}>
      <span className="risk-meter"><i style={{ width: (safe * 100) + '%' }} /></span>
      {Math.round(safe * 100)}<small>/100</small>
    </span>
  )
}
function Brand() {
  return (
    <div className="brand">
      <span className="brand-icon"><ShieldCheck size={24} strokeWidth={2.25} /></span>
      <div>ClaimGuard<span>REFUND INTELLIGENCE</span></div>
    </div>
  )
}

function Login({ onLogin }) {
  const [username, setUsername] = useState('reviewer')
  const [password, setPassword] = useState('ClaimGuard!2026')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [show, setShow] = useState(false)

  async function handle(e) {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      onLogin(await api('/auth/login', { method: 'POST', body: { username, password } }))
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const accounts = [
    { u: 'reviewer', label: 'Reviewer', meta: 'Investigator', icon: ShieldCheck },
    { u: 'customer1', label: 'Customer 1', meta: 'C03417', icon: Users },
    { u: 'customer2', label: 'Customer 2', meta: 'C02350', icon: Users }
  ]

  return (
    <div className="login">
      <div className="login-left">
        <Brand />
        <div className="login-copy">
          <div className="login-illustration">
            <div className="orbit one" />
            <div className="orbit two" />
            <div className="scan-box"><ShieldCheck size={72} strokeWidth={1.35} /></div>
            <div className="float-icon f1"><ScanLine size={24} /></div>
            <div className="float-icon f2"><Fingerprint size={24} /></div>
            <div className="float-icon f3"><Activity size={24} /></div>
          </div>
          <h1>Evidence-driven<br />refund reviews.</h1>
          <p>Image provenance, duplicate matching and historical context united in one calm investigation workspace.</p>
          <div className="login-note"><LockKeyhole size={16} /> Local research demo · No real refunds</div>
        </div>
        <div className="login-footer">ClaimGuard AI · Research prototype</div>
      </div>
      <div className="login-right">
        <div className="form-login">
          <div className="eyebrow">SIGN IN</div>
          <h2>Welcome to ClaimGuard</h2>
          <p>Choose a fictional demo account to explore the full workflow.</p>
          <div className="account-select">
            {accounts.map(({ u, label, meta, icon: Icon }) => (
              <button
                type="button"
                key={u}
                className={'account ' + (username === u ? 'selected' : '')}
                onClick={() => { setUsername(u); setPassword('ClaimGuard!2026'); setError('') }}
              >
                <span className="account-top"><Icon size={18} />{username === u && <CircleCheck size={15} />}</span>
                <b>{label}</b>
                <small>{meta}</small>
              </button>
            ))}
          </div>
          <form onSubmit={handle}>
            <label>
              Username
              <input autoComplete="username" value={username} onChange={e => setUsername(e.target.value)} required />
            </label>
            <label>
              Password
              <div className="password">
                <input type={show ? 'text' : 'password'} value={password} onChange={e => setPassword(e.target.value)} autoComplete="current-password" required />
                <button type="button" title={show ? 'Hide password' : 'Show password'} aria-label={show ? 'Hide password' : 'Show password'} onClick={() => setShow(v => !v)}>
                  {show ? <EyeOff size={18} /> : <Eye size={18} />}
                </button>
              </div>
            </label>
            {error && <ErrorBox message={error} />}
            <button className="btn primary full" disabled={busy}>
              {busy ? <><span className="spinner" /> Signing in…</> : <>Sign in <ArrowUpRight size={18} /></>}
            </button>
          </form>
          <div className="login-disclaimer">
            <Info size={17} /> Demo accounts are fictional. Uploaded evidence and review notes remain strictly in your local database.
          </div>
        </div>
      </div>
    </div>
  )
}

const adminNav = [
  ['overview', 'Overview', LayoutDashboard],
  ['claims', 'Review inbox', Inbox],
  ['customers', 'Customers', Users],
  ['restaurants', 'Restaurants', Store],
  ['models', 'Model evaluation', Activity]
]
const customerNav = [
  ['orders', 'My orders', Package],
  ['myclaims', 'My claims', ClipboardList]
]

function Shell({ user, page, detailLabel, onNavigate, onLogout, children }) {
  const [open, setOpen] = useState(false)
  const nav = user.role === 'reviewer' ? adminNav : customerNav

  useEffect(() => {
    if (!open) return
    const onKey = e => { if (e.key === 'Escape') setOpen(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open])

  return (
    <div className="shell">
      {open && <div className="sidebar-backdrop" onClick={() => setOpen(false)} />}
      <aside className={'sidebar ' + (open ? 'mobile-open' : '')}>
        <Brand />
        <div className="nav-label">WORKSPACE</div>
        <nav>
          {nav.map(([key, label, Icon]) => (
            <button key={key} className={page === key ? 'nav active' : 'nav'} onClick={() => { onNavigate(key); setOpen(false) }}>
              <Icon size={19} />
              <span>{label}</span>
              {page === key && <ChevronRight size={15} />}
            </button>
          ))}
        </nav>
        <div className="side-bottom">
          <div className="mode">
            <span className="mode-icon"><Database size={17} /></span>
            <div>Research workspace<small>Synthetic transaction data</small></div>
          </div>
          <button className="nav logout" onClick={onLogout}><LogOut size={18} /> Sign out</button>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <div className="breadcrumb">
            <button className="icon-btn mobile-menu" onClick={() => setOpen(!open)} aria-label="Menu"><Menu /></button>
            <span>ClaimGuard</span>
            <ChevronRight size={15} />
            <strong>{detailLabel || nav.find(n => n[0] === page)?.[1] || 'Workspace'}</strong>
          </div>
          <div className="top-right">
            <span className="demo-pill"><span /> Demo mode</span>
            <span className="avatar">{user.role === 'reviewer' ? 'RA' : user.username === 'customer1' ? 'C1' : 'C2'}</span>
            <div className="header-user">
              <b>{user.display_name}</b>
              <small>{user.role === 'reviewer' ? 'Reviewer' : 'Customer'}</small>
            </div>
          </div>
        </header>
        <main>{children}</main>
      </div>
    </div>
  )
}

function PageHead({ title, desc, action }) {
  return <div className="page-head"><div><h1>{title}</h1><p>{desc}</p></div>{action}</div>
}
function Card({ children, className = '' }) { return <section className={'card ' + className}>{children}</section> }
function Stat({ label, value, sub, icon: Icon, tone = 'blue' }) {
  return (
    <Card className="stat">
      <div className="stat-top"><span>{label}</span><span className={'stat-icon ' + tone}><Icon size={20} /></span></div>
      <strong className="num">{value}</strong>
      <small>{sub}</small>
    </Card>
  )
}
function SectionTitle({ title, subtitle, action }) {
  return <div className="section-title"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{action}</div>
}
function Empty({ icon: Icon = Inbox, title = 'Nothing to show', text = 'No records match the current view.' }) {
  return <div className="empty"><Icon size={34} strokeWidth={1.4} /><strong>{title}</strong><span>{text}</span></div>
}
function SearchBox({ value, onChange, placeholder, ariaLabel }) {
  return (
    <div className="search">
      <Search size={17} />
      <input value={value} onChange={e => onChange(e.target.value)} placeholder={placeholder} aria-label={ariaLabel || placeholder} />
      {value && (
        <button type="button" className="icon-btn search-clear" onClick={() => onChange('')} aria-label="Clear search">
          <X size={14} />
        </button>
      )}
    </div>
  )
}

function ClaimTable({ items, onSelect }) {
  if (!items.length) return <Empty title="No matching claims" text="Try adjusting the status filter or search query." />
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Claim / order</th>
            <th>Customer</th>
            <th>Reason</th>
            <th>Requested</th>
            <th>Review score</th>
            <th>Status</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {items.map(r => (
            <tr key={r.claim_id} className="clickable" onClick={() => onSelect(r.claim_id)}>
              <td><b>{r.claim_id}</b><small>{r.order_id} · {datetime(r.submitted_at)}</small></td>
              <td>{r.customer_id}<small>{r.restaurant_id} · {r.cuisine}</small></td>
              <td>
                {reasons[r.reason] || r.reason}
                {r.duplicate_count > 0 && <small className="amber-text"><Fingerprint size={13} /> {r.duplicate_count} duplicate match{r.duplicate_count > 1 ? 'es' : ''}</small>}
              </td>
              <td className="money num">{money(r.requested_paise)}</td>
              <td><RiskTag value={r.risk_score} priority={r.priority} /></td>
              <td><Badge status={r.review_status} /></td>
              <td>
                <button className="icon-btn" aria-label={'Open claim ' + r.claim_id} onClick={e => { e.stopPropagation(); onSelect(r.claim_id) }}>
                  <ChevronRight size={18} />
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function TrendChart({ monthly }) {
  const history = monthly.filter(x => x.month.startsWith('2025'))
  const totalClaims = history.reduce((a, b) => a + b.claims, 0)
  const totalOrders = history.reduce((a, b) => a + b.orders, 0)
  const peak = Math.max(...history.map(x => x.claims), 1)
  return (
    <>
      <div className="chart-summary">
        <strong className="num">{fmt.format(totalClaims)}</strong>
        <span>historical claims ({pct(totalOrders ? totalClaims / totalOrders : 0)} of {fmt.format(totalOrders)} orders)</span>
        <span className="legend"><i /> Refund claims</span>
      </div>
      <div className="chart">
        <div className="chart-axis num">
          {[peak, Math.round(peak * 0.75), Math.round(peak * 0.5), Math.round(peak * 0.25), 0].map((v, i) => <span key={i}>{v}</span>)}
        </div>
        <div className="bars">
          {history.map(x => {
            const isPeak = x.claims === peak
            const rate = x.orders ? ((x.claims / x.orders) * 100).toFixed(1) : '0.0'
            return (
              <div className={'bar-unit' + (isPeak ? ' is-peak' : '')} key={x.month}>
                <div className="bar-area" title={`${x.month}: ${x.claims} claims / ${fmt.format(x.orders)} orders (${rate}%)`}>
                  <div className="bar-value num">{x.claims}</div>
                  <div className="chart-bar" style={{ height: Math.max(2, (x.claims / peak) * 100) + '%' }} />
                </div>
                <span>{new Date(x.month + '-02').toLocaleString('en', { month: 'short' })}</span>
              </div>
            )
          })}
        </div>
      </div>
    </>
  )
}

function Dashboard({ onSelect, onNavigate }) {
  const [refresh, setRefresh] = useState(0)
  const state = useRemote('/admin/dashboard', refresh)
  return (
    <>
      <PageHead
        title="Review overview"
        desc="Monitor refund requests, evidence signals and investigation activity."
        action={
          <button className="btn secondary" onClick={() => setRefresh(x => x + 1)}>
            <RefreshCw size={16} className={state.loading ? 'spin-icon' : ''} /> Refresh
          </button>
        }
      />
      <Remote state={state}>
        {d => {
          const totalLive = Math.max(0, d.counts.live_claims || 0)
          const pendingOnly = Math.max(0, (d.counts.awaiting || 0) - (d.counts.needs_evidence || 0))
          const needsEvidence = Math.max(0, d.counts.needs_evidence || 0)
          const approved = Math.max(0, d.counts.approved || 0)
          const declined = Math.max(0, d.counts.declined || 0)
          const p1 = totalLive ? (pendingOnly / totalLive) * 100 : 0
          const p2 = totalLive ? ((pendingOnly + needsEvidence) / totalLive) * 100 : 0
          const p3 = totalLive ? ((pendingOnly + needsEvidence + approved) / totalLive) * 100 : 0
          const donutBg = totalLive
            ? `conic-gradient(#3c6be6 0 ${p1}%, #b9ccf8 0 ${p2}%, #2e9a78 0 ${p3}%, #e09f54 0 100%)`
            : '#edf1f6'
          return (
            <>
              <div className="kpi-grid">
                <Stat label="Historical orders" value={fmt.format(d.counts.orders)} sub={fmt.format(d.counts.customers) + ' fictional customers'} icon={Package} />
                <Stat label="Historical claims" value={fmt.format(d.counts.historical_claims)} sub="Simulated marketplace" icon={ClipboardList} tone="purple" />
                <Stat label="Awaiting review" value={d.counts.awaiting} sub={needsEvidence + ' waiting for more evidence'} icon={Inbox} tone="amber" />
                <Stat label="Recorded refunds" value={money(d.counts.demo_refund_paise)} sub={approved + ' approved demo claims'} icon={IndianRupee} tone="green" />
              </div>
              <div className="overview-grid">
                <Card>
                  <SectionTitle title="Refund request activity" subtitle="Historical dataset · Jan–Dec 2025" />
                  <TrendChart monthly={d.monthly} />
                </Card>
                <Card>
                  <SectionTitle title="Live claim status" subtitle="Local review workspace" />
                  <div className="queue-summary">
                    <div className="donut" style={{ background: donutBg }}>
                      <div><strong className="num">{totalLive}</strong><small>Live claims</small></div>
                    </div>
                    <div className="status-list">
                      {[
                        ['Pending review', pendingOnly, '#3c6be6'],
                        ['Evidence requested', needsEvidence, '#b9ccf8'],
                        ['Approved', approved, '#2e9a78'],
                        ['Declined', declined, '#e09f54']
                      ].map(([k, v, c]) => (
                        <div key={k}><span style={{ background: c }} className="disc" /><span>{k}</span><b className="num">{v}</b></div>
                      ))}
                    </div>
                  </div>
                </Card>
              </div>
              <Card>
                <SectionTitle
                  title="Review inbox"
                  subtitle="Recent submissions and queued investigations"
                  action={<button className="btn secondary small" onClick={() => onNavigate('claims')}>View all <ChevronRight size={16} /></button>}
                />
                <ClaimTable items={d.queue} onSelect={onSelect} />
              </Card>
            </>
          )
        }}
      </Remote>
    </>
  )
}

function InboxPage({ onSelect }) {
  const [status, setStatus] = useState('all')
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState('priority')
  const [refresh, setRefresh] = useState(0)
  const debouncedQuery = useDebounced(query, 200)
  const state = useRemote('/admin/claims?status=' + status + '&sort=' + sort + '&q=' + encodeURIComponent(debouncedQuery), refresh)

  return (
    <>
      <PageHead
        title="Review inbox"
        desc="Investigate evidence and record human review decisions."
        action={
          <button className="btn secondary" onClick={() => setRefresh(x => x + 1)}>
            <RefreshCw size={16} className={state.loading ? 'spin-icon' : ''} /> Refresh
          </button>
        }
      />
      <Card>
        <div className="filter-row">
          <div className="tabs">
            {[['all', 'All claims'], ['pending_review', 'Pending'], ['needs_evidence', 'Evidence requested'], ['approved', 'Approved'], ['declined', 'Declined']].map(([v, k]) => (
              <button key={v} className={status === v ? 'tab selected' : 'tab'} onClick={() => setStatus(v)}>{k}</button>
            ))}
          </div>
          <div className="inbox-controls">
            <select aria-label="Order review inbox" value={sort} onChange={e => setSort(e.target.value)}>
              <option value="priority">Highest review score</option>
              <option value="newest">Newest first</option>
            </select>
            <SearchBox value={query} onChange={setQuery} placeholder="Search claim, order, customer…" ariaLabel="Search claims" />
          </div>
        </div>
        <Remote state={state}>
          {d => (
            <>
              <div className="result-meta"><small>{d.length} {d.length === 1 ? 'claim' : 'claims'} shown</small></div>
              <ClaimTable items={d} onSelect={onSelect} />
            </>
          )}
        </Remote>
      </Card>
    </>
  )
}

function ProfileMini({ label, data, id, icon: Icon, onClick }) {
  return (
    <Card className="mini-profile">
      <div className="profile-head">
        <span className="stat-icon blue"><Icon size={21} /></span>
        <div><small>{label}</small><h3>{id}</h3></div>
        {onClick && <button aria-label={'View ' + label + ' history'} className="icon-btn" onClick={onClick}><ArrowUpRight size={18} /></button>}
      </div>
      <div className="profile-grid num">
        <div><span>Lifetime orders</span><b>{fmt.format(data.orders)}</b></div>
        <div><span>Prior claims</span><b>{fmt.format(data.claims)}</b></div>
        <div><span>90-day claim rate*</span><b>{pct(data.claim_rate_90d)}</b></div>
        <div><span>Prior refunds</span><b>{money(data.refund_paise)}</b></div>
        <div><span>Confirmed valid</span><b>{data.valid_confirmed}</b></div>
        <div><span>Confirmed fraud</span><b>{data.fraud_confirmed}</b></div>
      </div>
      <small className="muted">* Smoothed rate, historical information as of analysis.</small>
    </Card>
  )
}

function AuditTrail({ events }) {
  if (!events?.length) return <Empty title="No events yet" />
  return (
    <div className="timeline">
      {events.map((e, i) => (
        <div className="event" key={i}>
          <span className="event-dot" />
          <div>
            <b>{titleCase(e.event_type)}</b>
            <small> {datetime(e.event_at)} · {e.actor}</small>
            <p>{e.note}</p>
          </div>
        </div>
      ))}
    </div>
  )
}

function RiskDetail({ snap }) {
  const r = snap.risk
  const modality = r.explanation || []
  const isPriority = r.priority === 'manual_review_priority'
  const ringColor = isPriority ? '#d9872b' : '#3463d8'
  const safeScore = Math.max(0, Math.min(1, Number(r.review_score) || 0))
  return (
    <Card>
      <SectionTitle title="Review signals" subtitle="Experimental claim prioritization" />
      <div className="review-score">
        <div className="score-ring" style={{ background: `conic-gradient(${ringColor} ${safeScore * 100}%, #edf1f7 0)` }}>
          <div><b className="num">{Math.round(safeScore * 100)}</b><small>/ 100</small></div>
        </div>
        <div>
          <span className={'badge ' + (isPriority ? 'amber' : 'blue')}>
            <span className="dot" />{isPriority ? 'Priority review' : 'Standard review'}
          </span>
          <h3>Claim review score</h3>
          <p>Threshold {Math.round(r.review_threshold * 100)}/100. Score is uncalibrated and does not determine refunds.</p>
        </div>
      </div>
      <div className="divider" />
      {modality.map((m, i) => (
        <div className="modality" key={i}>
          <div>
            <b>{titleCase(m.modality || m.feature)}</b>
            <small>{m.weight != null ? Math.round(m.weight * 100) + '% model weight' : ''}</small>
          </div>
          <div className="track"><i style={{ width: Math.max(0, Math.min(100, (m.component_score || 0) * 100)) + '%' }} /></div>
          <strong className="num">{m.component_score != null ? Math.round(m.component_score * 100) : '—'}</strong>
        </div>
      ))}
      <details className="explanation">
        <summary>Inspect model contributions</summary>
        {modality.map((m, i) => (
          <div key={i}>
            <h4>{titleCase(m.modality)}</h4>
            {(m.top_features || []).map((f, j) => {
              const val = f.log_odds_contribution ?? f.one_feature_local_score_delta ?? 0
              return (
                <div className="feature-row" key={j}>
                  <span>{titleCase(f.feature)}</span>
                  <b className={'num ' + (val > 0.001 ? 'contrib-pos' : val < -0.001 ? 'contrib-neg' : '')}>
                    {val > 0 ? '+' : ''}{val.toFixed(3)}
                  </b>
                </div>
              )
            })}
          </div>
        ))}
        <small>Positive contributions increase the component's score; negative contributions decrease it.</small>
      </details>
    </Card>
  )
}

function EvidenceCard({ d, admin = false, onPreview }) {
  const image = d.snapshot?.image
  return (
    <Card>
      <SectionTitle title="Evidence" subtitle={admin ? 'Experimental provenance and similarity analysis' : 'Images attached to your claim'} />
      {d.evidence?.length > 0 ? (
        <div className="evidence-grid">
          {d.evidence.map(e => (
            <button
              type="button"
              className="evidence-thumb"
              key={e.evidence_id}
              onClick={() => onPreview?.({
                src: '/api/evidence/' + e.evidence_id,
                title: 'Submitted claim evidence',
                subtitle: `${d.claim_id} · ${datetime(e.created_at)}`
              })}
            >
              <img src={'/api/evidence/' + e.evidence_id} alt="Submitted claim evidence" />
              <span className="evidence-caption">
                <span>{datetime(e.created_at)}</span>
                <span className="zoom-hint"><ZoomIn size={14} /> Preview</span>
              </span>
            </button>
          ))}
        </div>
      ) : (
        <div className="evidence-empty"><FileImage size={27} /><span>No image attached</span></div>
      )}
      {admin && (
        <>
          <div className="evidence-metrics num">
            <div>
              <span>Image score</span>
              <b>{image?.score == null ? 'No image' : Math.round(image.score * 100) + '/100'}</b>
              <small>{image?.image_review_flag ? 'Review signal present' : 'No image flag'}</small>
              {image?.model && <small>{titleCase(image.model)}</small>}
            </div>
            <div>
              <span>Duplicate matches</span>
              <b>{image?.duplicate_matches?.length || 0}</b>
              <small>Earlier order evidence</small>
            </div>
          </div>
          {image?.duplicate_matches?.map(m => (
            <div className="match-item" key={m.evidence_id}>
              {m.preview_available ? (
                <button
                  type="button"
                  className="thumb-btn"
                  title="Compare earlier evidence"
                  onClick={() => onPreview?.({
                    src: '/api/evidence/' + m.evidence_id,
                    title: 'Matched earlier evidence · ' + m.order_id,
                    subtitle: `${m.same_bytes ? 'Identical file' : m.same_pixels ? 'Identical decoded pixels' : 'Perceptually similar'} · distance ${m.distance}`
                  })}
                >
                  <img className="matched-thumbnail" src={'/api/evidence/' + m.evidence_id} alt="Earlier order evidence" />
                </button>
              ) : (
                <Fingerprint size={19} />
              )}
              <div>
                <b>{m.order_id}</b>
                <small>{m.same_bytes ? 'Identical file' : m.same_pixels ? 'Identical decoded pixels' : 'Perceptually similar'} · distance {m.distance}</small>
                <small>{m.preview_available ? 'Click thumbnail to inspect full-size' : 'Fingerprint matched (preview unavailable)'}</small>
              </div>
            </div>
          ))}
          <div className="subtle-note"><Info size={15} /> Image authenticity and similarity signals require manual verification.</div>
        </>
      )}
    </Card>
  )
}

function DecisionForm({ d, onDone, onToast }) {
  const [action, setAction] = useState('')
  const [note, setNote] = useState('')
  const [amount, setAmount] = useState((d.requested_paise / 100).toFixed(2))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const trimmedLen = note.trim().length
  const maxRupees = d.requested_paise / 100
  const parsedAmount = Number(amount)
  const amountValid = action !== 'approved' || (Number.isFinite(parsedAmount) && parsedAmount > 0 && parsedAmount <= maxRupees)

  async function save(e) {
    e.preventDefault()
    if (!amountValid) {
      setError(`Refund must be between ₹0.01 and ${money(d.requested_paise)}.`)
      return
    }
    setBusy(true)
    setError('')
    try {
      await api('/admin/claims/' + d.claim_id + '/decision', {
        method: 'POST',
        body: {
          outcome: action,
          note,
          refund_paise: action === 'approved' ? Math.round(parsedAmount * 100) : 0
        }
      })
      onToast?.(
        action === 'approved'
          ? 'Simulated approval recorded.'
          : action === 'declined'
            ? 'Simulated decline recorded.'
            : 'Additional evidence requested from customer.',
        'success'
      )
      onDone()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  if (d.review_status !== 'pending_review') {
    return (
      <Card>
        <SectionTitle title="Review status" />
        <Badge status={d.review_status} />
        {d.review_note && <p className="review-note">{d.review_note}</p>}
        {d.refund_paise > 0 && <p className="money num">Recorded refund: {money(d.refund_paise)}</p>}
      </Card>
    )
  }

  return (
    <Card>
      <SectionTitle title="Record a review" subtitle="Only a reviewer may resolve a claim." />
      <div className="decision-options">
        {[
          ['approved', 'Approve', CircleCheck, 'green'],
          ['needs_evidence', 'Request evidence', FileImage, 'blue'],
          ['declined', 'Decline', XCircle, 'red']
        ].map(([v, k, Icon, t]) => (
          <button type="button" className={'decision ' + t + (action === v ? ' chosen' : '')} key={v} onClick={() => { setAction(v); setError('') }}>
            <Icon size={19} />{k}
          </button>
        ))}
      </div>
      {action && (
        <form className="decision-form" onSubmit={save}>
          {action === 'approved' && (
            <label>
              Simulated refund amount (₹)
              <input type="number" min=".01" max={maxRupees} step=".01" value={amount} onChange={e => setAmount(e.target.value)} required />
              <small>Maximum eligible: {money(d.requested_paise)}</small>
            </label>
          )}
          <label>
            <span className="label-row">
              <span>Review note</span>
              <span className={'char-count num ' + (trimmedLen >= 8 ? 'ok' : '')}>{trimmedLen} / 1500{trimmedLen < 8 ? ' (min 8)' : ''}</span>
            </span>
            <textarea
              value={note}
              minLength={8}
              maxLength={1500}
              onChange={e => setNote(e.target.value)}
              placeholder={action === 'needs_evidence' ? 'Describe the additional evidence needed…' : 'Document your manual review findings…'}
              required
            />
          </label>
          <div className="preset-row">
            <small className="preset-label"><Sparkles size={12} /> Quick note:</small>
            {(notePresets[action] || []).map((preset, i) => (
              <button type="button" className="preset-chip" key={i} onClick={() => setNote(preset)}>
                Template {i + 1}
              </button>
            ))}
          </div>
          {error && <ErrorBox message={error} />}
          <button className="btn primary full" disabled={busy || trimmedLen < 8 || !amountValid}>
            {busy ? <><span className="spinner" /> Saving…</> : 'Record ' + (action === 'approved' ? 'approval' : action === 'declined' ? 'decline' : 'evidence request')}
          </button>
          <small className="muted">This action records a simulated decision. No funds move.</small>
        </form>
      )}
    </Card>
  )
}

function AnalysisHistory({ runs = [], onPreview }) {
  return (
    <Card>
      <SectionTitle title="Analysis history" subtitle="Previous results remain available after evidence updates." />
      {runs.length ? (
        <div className="analysis-list">
          {runs.map((r, i) => (
            <div className="analysis-item" key={r.run_id}>
              <div>
                <b>{i === 0 ? 'Latest analysis' : 'Earlier analysis'}</b>
                <small>{datetime(r.analyzed_at)}</small>
                {r.evidence_id && (
                  <button
                    type="button"
                    className="text-btn small-link"
                    onClick={() => onPreview?.({
                      src: '/api/evidence/' + r.evidence_id,
                      title: i === 0 ? 'Latest analyzed evidence' : 'Earlier analyzed evidence',
                      subtitle: datetime(r.analyzed_at)
                    })}
                  >
                    View this evidence <ZoomIn size={13} />
                  </button>
                )}
              </div>
              <div className="num"><small>Review score</small><b>{Math.round(r.review_score * 100)}/100</b></div>
              <div className="num"><small>Image score</small><b>{r.image_score == null ? '—' : Math.round(r.image_score * 100) + '/100'}</b></div>
              <div className="num"><small>Matches</small><b>{r.duplicate_count}</b></div>
              {r.flags.length > 0 && <div className="analysis-flags">{r.flags.join(' · ')}</div>}
            </div>
          ))}
        </div>
      ) : <Empty title="No stored runs" />}
    </Card>
  )
}

function AdminDetail({ cid, onBack, onProfile, onPreview, onToast }) {
  const [refresh, setRefresh] = useState(0)
  const state = useRemote('/admin/claims/' + cid, refresh)
  return (
    <>
      <button className="back" onClick={onBack}><ArrowLeft size={17} /> Review inbox</button>
      <Remote state={state}>
        {d => (
          <>
            <PageHead title={d.claim_id} desc={d.order_id + ' · ' + d.cuisine + ' · ' + datetime(d.submitted_at)} action={<Badge status={d.review_status} />} />
            <div className="claim-summary num">
              <div><span>Requested refund</span><b>{money(d.requested_paise)}</b></div>
              <div><span>Order value</span><b>{money(d.amount_paise)}</b></div>
              <div><span>Complaint</span><b>{reasons[d.reason]}</b></div>
              <div><span>Evidence flags</span><b>{d.snapshot.operator_flags.length}</b></div>
            </div>
            <div className="detail-grid">
              <div className="column">
                <EvidenceCard d={d} admin onPreview={onPreview} />
                <div className="profiles-two">
                  <ProfileMini label="Customer" id={d.customer_id} data={d.snapshot.customer_profile} icon={Users} onClick={() => onProfile('customer', d.customer_id)} />
                  <ProfileMini label="Restaurant" id={d.restaurant_id} data={d.snapshot.restaurant_profile} icon={Store} onClick={() => onProfile('restaurant', d.restaurant_id)} />
                </div>
                <Card><SectionTitle title="Audit trail" /><AuditTrail events={d.events} /></Card>
              </div>
              <div className="column">
                <RiskDetail snap={d.snapshot} />
                <AnalysisHistory runs={d.analysis_history} onPreview={onPreview} />
                <DecisionForm key={d.review_status + refresh} d={d} onDone={() => setRefresh(x => x + 1)} onToast={onToast} />
              </div>
            </div>
          </>
        )}
      </Remote>
    </>
  )
}

function Profiles({ kind, onSelect }) {
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(1)
  const debouncedQuery = useDebounced(query, 200)
  const state = useRemote('/admin/profiles/' + kind + '?q=' + encodeURIComponent(debouncedQuery) + '&page=' + page)
  const name = kind === 'customer' ? 'Customer' : 'Restaurant'
  return (
    <>
      <PageHead title={name + ' profiles'} desc={'Review historical ' + kind + ' activity and confirmed outcomes.'} />
      <Card>
        <div className="filter-row">
          <span className="soft-label">Synthetic profiles</span>
          <SearchBox value={query} onChange={v => { setQuery(v); setPage(1) }} placeholder={'Search ' + kind + ' ID…'} ariaLabel={'Search ' + kind + ' ID'} />
        </div>
        <Remote state={state}>
          {d => (
            <>
              <div className="table-scroll">
                <table className="num">
                  <thead>
                    <tr>
                      <th>{name}</th>
                      <th>Total orders</th>
                      <th>Claims</th>
                      <th>90-day claim rate*</th>
                      <th>Confirmed valid</th>
                      <th>Confirmed fraud</th>
                      <th>Refunds</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {d.items.map(x => (
                      <tr className="clickable" key={x[kind + '_id']} onClick={() => onSelect(kind, x[kind + '_id'])}>
                        <td><b>{x[kind + '_id']}</b>{x.cuisine && <small>{x.cuisine}</small>}</td>
                        <td>{x.orders}</td>
                        <td>{x.claims}</td>
                        <td>{pct(x.claim_rate_90d)}</td>
                        <td>{x.valid_confirmed}</td>
                        <td>{x.fraud_confirmed}</td>
                        <td className="money">{money(x.refund_paise)}</td>
                        <td><ChevronRight size={17} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {!d.items.length && <Empty title="No matching profiles" />}
              </div>
              <div className="pagination">
                <small>{fmt.format(d.total)} profiles · smoothed claim rate*</small>
                <button className="icon-btn" disabled={page === 1} onClick={() => setPage(p => p - 1)} aria-label="Previous page"><ChevronLeft size={19} /></button>
                <span className="num">Page {page}</span>
                <button className="icon-btn" disabled={page * d.page_size >= d.total} onClick={() => setPage(p => p + 1)} aria-label="Next page"><ChevronRight size={19} /></button>
              </div>
            </>
          )}
        </Remote>
      </Card>
    </>
  )
}

function ProfileDetail({ kind, id, onBack }) {
  const state = useRemote('/admin/profiles/' + kind + '/' + id)
  return (
    <>
      <button className="back" onClick={onBack}><ArrowLeft size={17} /> Back to profiles</button>
      <Remote state={state}>
        {d => (
          <>
            <PageHead title={titleCase(kind) + ' ' + id} desc="Fictional historical transactions and adjudicated claims." />
            <div className="kpi-grid">
              <Stat label="Lifetime orders" value={fmt.format(d.profile.orders)} sub="Delivered orders" icon={Package} />
              <Stat label="Prior claims" value={d.profile.claims} sub={d.profile.pending + ' unresolved'} icon={ClipboardList} tone="purple" />
              <Stat label="90-day claim rate" value={pct(d.profile.claim_rate_90d)} sub="Smoothed estimate" icon={Activity} tone="amber" />
              <Stat label="Recorded refunds" value={money(d.profile.refund_paise)} sub="Synthetic records" icon={IndianRupee} tone="green" />
            </div>
            <div className="overview-grid">
              <ProfileMini label={titleCase(kind)} data={d.profile} id={id} icon={kind === 'customer' ? Users : Store} />
              <Card>
                <SectionTitle title="Adjudication history" subtitle="Only historical resolved outcomes count" />
                <div className="large-list num">
                  {[
                    ['Confirmed valid', d.profile.valid_confirmed],
                    ['Confirmed fraud', d.profile.fraud_confirmed],
                    ['Inconclusive', d.profile.inconclusive],
                    ['Pending', d.profile.pending]
                  ].map(([k, v]) => <div key={k}><span>{k}</span><b>{v}</b></div>)}
                </div>
              </Card>
            </div>
            <Card>
              <SectionTitle title="Recent orders" />
              <div className="table-scroll">
                <table className="num">
                  <thead><tr><th>Order</th><th>Customer</th><th>Restaurant</th><th>Delivered</th><th>Amount</th></tr></thead>
                  <tbody>
                    {d.recent_orders.map(o => (
                      <tr key={o.order_id}>
                        <td><b>{o.order_id}</b></td>
                        <td>{o.customer_id}</td>
                        <td>{o.restaurant_id}<small>{o.cuisine}</small></td>
                        <td>{date(o.delivered_at)}</td>
                        <td className="money">{money(o.amount_paise)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </>
        )}
      </Remote>
    </>
  )
}

function ExperimentComparison({ experiment, holdout }) {
  if (!experiment) return null
  const comparisons = [['Delivery test (reused)', experiment.exploratory_evaluation.incumbent.delivery_test.standard, experiment.exploratory_evaluation.candidate.delivery_test.standard]]
  if (holdout) comparisons.push(['New hotel category', holdout.models.incumbent.views.standard, holdout.models.candidate.views.standard])
  const original = experiment.candidates.find(x => x.name === 'incumbent_original')
  return (
    <Card>
      <SectionTitle title="Phase 6 image experiment" subtitle="Frozen selection, not an automated refund classifier" />
      <div className="notice">
        <Info size={16} />
        <span>The selected experimental model combines {experiment.selected.sources.map(titleCase).join(', ')}. The portal's fusion model still uses the original EfficientNet image score; candidate results are research-only.</span>
      </div>
      <div className="large-list num">
        <div><span>Worst-view validation recall</span><b>{pct(original.objective[0])} → {pct(experiment.selected.objective[0])}</b></div>
        <div><span>Validation FPR targets</span><b>5% per genuine domain</b></div>
      </div>
      <div className="table-scroll">
        <table className="num">
          <thead><tr><th>Evaluation</th><th>Model</th><th>AUROC</th><th>Recall</th><th>Genuine false flags</th></tr></thead>
          <tbody>
            {comparisons.flatMap(([label, b, c]) => [['Incumbent', b], ['Candidate', c]].map(([name, m]) => (
              <tr key={label + name}>
                <td>{label}</td>
                <td><b>{name}</b></td>
                <td>{m.auc.toFixed(3)}</td>
                <td>{pct(m.recall)}</td>
                <td>{pct(m.false_positive_rate)}</td>
              </tr>
            )))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

function Models() {
  const state = useRemote('/admin/models')
  return (
    <>
      <PageHead title="Model evaluation" desc="Measured experimental results and known limitations." />
      <Remote state={state}>
        {d => {
          const r = d.risk.models[d.risk.selected_model].test
          const dup = d.duplicates.test
          const im = d.augmented.augmented_model.standard.fraudbench_test
          return (
            <>
              <div className="notice">
                <AlertTriangle size={19} />
                <span>Behavioural metrics use simulated transactions. The image classifier has limited generalization. These results do not validate real refund decisions.</span>
              </div>
              <div className="kpi-grid">
                <Stat label="Fusion AUROC" value={pct(r.auroc)} sub="Synthetic temporal test" icon={Activity} />
                <Stat label="Fusion recall" value={pct(r.recall)} sub="Validation-selected cutoff" icon={ScanLine} tone="purple" />
                <Stat label="Duplicate recall" value={pct(dup.recall)} sub={dup.matched_pairs + ' / ' + dup.positive_pairs + ' matched pairs'} icon={Fingerprint} tone="green" />
                <Stat label="Image-only recall" value={pct(im.recall)} sub="FraudBench test" icon={FileImage} tone="amber" />
              </div>
              <Card>
                <SectionTitle title="Fusion model comparison" subtitle="Same chronological synthetic test set" />
                <div className="table-scroll">
                  <table className="num">
                    <thead><tr><th>Model</th><th>AUROC</th><th>Recall</th><th>Valid false flags</th><th>Average precision</th></tr></thead>
                    <tbody>
                      {Object.entries(d.risk.models).map(([name, m]) => (
                        <tr key={name}>
                          <td><b>{titleCase(name)}</b>{name === d.risk.selected_model && <span className="tiny-label">Selected</span>}</td>
                          <td>{m.test.auroc.toFixed(3)}</td>
                          <td>{pct(m.test.recall)}</td>
                          <td>{pct(m.test.false_flag_rate)}</td>
                          <td>{m.test.average_precision.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
              <ExperimentComparison experiment={d.phase6} holdout={d.fresh_holdout} />
              <Card>
                <SectionTitle title="Image generalization" subtitle="Held-out grocery category" />
                <div className="large-list num">
                  <div><span>AUROC</span><b>{d.cross_category.metrics.auc.toFixed(3)}</b></div>
                  <div><span>Manipulated images detected</span><b>{d.cross_category.metrics.confusion_real_ai[1][1]} / {d.cross_category.metrics.confusion_real_ai[1].reduce((a, b) => a + b)}</b></div>
                  <div><span>Incorrect genuine flags</span><b>{d.cross_category.metrics.confusion_real_ai[0][1]}</b></div>
                </div>
              </Card>
            </>
          )
        }}
      </Remote>
    </>
  )
}

function UploadField({ file, setFile }) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    if (!file) { setUrl(''); return }
    const u = URL.createObjectURL(file)
    setUrl(u)
    return () => URL.revokeObjectURL(u)
  }, [file])
  return (
    <div>
      <label>Evidence image <span className="muted">(optional for initial claim)</span></label>
      <label className="upload">
        <input type="file" accept="image/jpeg,image/png,image/webp" onChange={e => setFile(e.target.files[0] || null)} />
        {file ? (
          <>
            <img src={url} alt="Selected evidence" />
            <div><b>{file.name}</b><small>{(file.size / 1024).toFixed(0)} KB · Click to replace</small></div>
          </>
        ) : (
          <>
            <UploadCloud size={27} />
            <div><b>Choose image</b><small>JPEG, PNG or WebP · Up to 8 MB</small></div>
          </>
        )}
      </label>
      {file && <button type="button" className="text-btn" onClick={() => setFile(null)}>Remove image</button>}
    </div>
  )
}

function SubmitModal({ order, onClose, onDone, onToast }) {
  const [reason, setReason] = useState('damaged_food')
  const [amount, setAmount] = useState((order.amount_paise / 100).toFixed(2))
  const [file, setFile] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const onKey = e => { if (e.key === 'Escape' && !busy) onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [busy, onClose])

  const maxRupees = order.amount_paise / 100
  const parsedAmount = Number(amount)
  const amountValid = Number.isFinite(parsedAmount) && parsedAmount > 0 && parsedAmount <= maxRupees

  async function submit(e) {
    e.preventDefault()
    if (!amountValid) {
      setError(`Amount must be between ₹0.01 and ${money(order.amount_paise)}.`)
      return
    }
    setBusy(true)
    setError('')
    try {
      const f = new FormData()
      f.append('order_id', order.order_id)
      f.append('requested_paise', Math.round(parsedAmount * 100))
      f.append('reason', reason)
      if (file) f.append('image', file)
      const res = await api('/customer/claims', { method: 'POST', body: f })
      onToast?.('Claim ' + res.claim_id + ' submitted for human review.', 'success')
      onDone(res.claim_id)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="modal-backdrop" onClick={e => { if (e.target === e.currentTarget && !busy) onClose() }}>
      <div className="modal" role="dialog" aria-modal="true" aria-label="Request a refund">
        <div className="modal-head">
          <div><h2>Request a refund</h2><p>{order.order_id} · {order.cuisine}</p></div>
          <button className="icon-btn" onClick={onClose} disabled={busy} aria-label="Close"><X size={22} /></button>
        </div>
        <form onSubmit={submit}>
          <label>
            Refund amount (₹)
            <input type="number" min=".01" step=".01" max={maxRupees} value={amount} onChange={e => setAmount(e.target.value)} required />
            <small>Maximum {money(order.amount_paise)}</small>
          </label>
          <label>
            Reason
            <select value={reason} onChange={e => setReason(e.target.value)}>
              {Object.entries(reasons).map(([k, v]) => <option value={k} key={k}>{v}</option>)}
            </select>
          </label>
          <UploadField file={file} setFile={setFile} />
          <div className="subtle-note"><Info size={16} /> An evidence preview is stored locally. A human reviewer will decide your simulated refund.</div>
          {error && <ErrorBox message={error} />}
          <div className="modal-actions">
            <button type="button" className="btn secondary" onClick={onClose} disabled={busy}>Cancel</button>
            <button className="btn primary" disabled={busy || !amountValid}>
              {busy ? <><span className="spinner" /> Analysing & submitting…</> : 'Submit claim'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}

function Orders({ onDone, onClaim, onToast }) {
  const [refresh, setRefresh] = useState(0)
  const state = useRemote('/customer/orders', refresh)
  const [selected, setSelected] = useState(null)
  const [q, setQ] = useState('')
  const [onlyAvailable, setOnlyAvailable] = useState(false)

  return (
    <>
      <PageHead
        title="My orders"
        desc="Review your simulated delivery history and request a refund."
        action={
          <button className="btn secondary" onClick={() => setRefresh(x => x + 1)}>
            <RefreshCw size={16} className={state.loading ? 'spin-icon' : ''} /> Refresh
          </button>
        }
      />
      <Remote state={state}>
        {d => {
          const term = q.trim().toLowerCase()
          const results = d.orders.filter(x =>
            (!onlyAvailable || !x.claim_id) &&
            (!term || x.order_id.toLowerCase().includes(term) || x.cuisine.toLowerCase().includes(term) || x.restaurant_id.toLowerCase().includes(term))
          )
          return (
            <>
              <div className="customer-kpis">
                <Stat label="Orders delivered" value={d.orders.length} sub="Across your synthetic history" icon={Package} />
                <Stat label="Refund claims" value={d.orders.filter(o => o.claim_id).length} sub="Prior and current claims" icon={ClipboardList} tone="purple" />
              </div>
              <Card>
                <div className="filter-row">
                  <label className="check-label">
                    <input type="checkbox" checked={onlyAvailable} onChange={e => setOnlyAvailable(e.target.checked)} />
                    Show orders without claims
                  </label>
                  <SearchBox value={q} onChange={setQ} placeholder="Search order, cuisine, restaurant…" ariaLabel="Search orders" />
                </div>
                <div className="order-list">
                  {results.length ? results.map(o => (
                    <div className="order" key={o.order_id}>
                      <div className="order-icon"><Package size={22} /></div>
                      <div className="order-info">
                        <b>{o.cuisine} delivery</b>
                        <span>{o.order_id} · {o.restaurant_id}</span>
                        <small>Delivered {date(o.delivered_at)}</small>
                      </div>
                      <div className="order-price num">
                        <b>{money(o.amount_paise)}</b>
                        <small>Delivered</small>
                      </div>
                      {o.claim_id ? (
                        <div className="order-action">
                          <Badge status={o.claim_status} />
                          {o.claim_id.startsWith('CG-') && (
                            <button className="text-btn" onClick={() => onClaim(o.claim_id)}>View claim</button>
                          )}
                        </div>
                      ) : (
                        <button className="btn secondary small" onClick={() => setSelected(o)}>
                          Request refund <ChevronRight size={15} />
                        </button>
                      )}
                    </div>
                  )) : <Empty title="No matching orders" text="Try clearing the search or filter." />}
                </div>
              </Card>
            </>
          )
        }}
      </Remote>
      {selected && (
        <SubmitModal
          order={selected}
          onClose={() => setSelected(null)}
          onToast={onToast}
          onDone={cid => { setSelected(null); onDone(cid) }}
        />
      )}
    </>
  )
}

function MyClaims({ onClaim }) {
  const [refresh, setRefresh] = useState(0)
  const state = useRemote('/customer/claims', refresh)
  return (
    <>
      <PageHead
        title="My claims"
        desc="Track submitted requests, reviewer notes and simulated refunds."
        action={
          <button className="btn secondary" onClick={() => setRefresh(x => x + 1)}>
            <RefreshCw size={16} className={state.loading ? 'spin-icon' : ''} /> Refresh
          </button>
        }
      />
      <Remote state={state}>
        {d => (
          <Card>
            {d.length ? (
              <div className="table-scroll">
                <table className="num">
                  <thead><tr><th>Claim / order</th><th>Reason</th><th>Requested</th><th>Status</th><th>Recorded refund</th><th /></tr></thead>
                  <tbody>
                    {d.map(x => (
                      <tr key={x.claim_id} className={x.source === 'live' ? 'clickable' : ''} onClick={() => x.source === 'live' && onClaim(x.claim_id)}>
                        <td><b>{x.claim_id}</b><small>{x.order_id} · {date(x.submitted_at)}</small></td>
                        <td>{reasons[x.reason]}</td>
                        <td className="money">{money(x.requested_paise)}</td>
                        <td><Badge status={x.review_status} /></td>
                        <td className="money">{x.refund_paise == null ? '—' : money(x.refund_paise)}</td>
                        <td>{x.source === 'live' && <button className="icon-btn" aria-label={'Open claim ' + x.claim_id}><ChevronRight size={19} /></button>}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : <Empty title="No refund claims yet" text="Select an eligible order under My orders to submit a claim." />}
          </Card>
        )}
      </Remote>
    </>
  )
}

function CustomerDetail({ cid, onBack, onPreview, onToast }) {
  const [refresh, setRefresh] = useState(0)
  const [file, setFile] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const state = useRemote('/customer/claims/' + cid, refresh)

  async function send(e) {
    e.preventDefault()
    if (!file) return
    setBusy(true)
    setError('')
    try {
      const f = new FormData()
      f.append('image', file)
      await api('/customer/claims/' + cid + '/evidence', { method: 'POST', body: f })
      setFile(null)
      onToast?.('Additional evidence uploaded and queued for review.', 'success')
      setRefresh(x => x + 1)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <button className="back" onClick={onBack}><ArrowLeft size={17} /> My claims</button>
      <Remote state={state}>
        {d => (
          <>
            <PageHead title={d.claim_id} desc={d.order_id + ' · ' + d.cuisine} action={<Badge status={d.review_status} />} />
            <div className="claim-summary num">
              <div><span>Requested refund</span><b>{money(d.requested_paise)}</b></div>
              <div><span>Recorded refund</span><b>{d.refund_paise == null ? '—' : money(d.refund_paise)}</b></div>
              <div><span>Complaint</span><b>{reasons[d.reason]}</b></div>
              <div><span>Submitted</span><b>{date(d.submitted_at)}</b></div>
            </div>
            <div className="detail-grid">
              <div className="column">
                <EvidenceCard d={d} onPreview={onPreview} />
                <Card><SectionTitle title="Claim activity" /><AuditTrail events={d.events} /></Card>
              </div>
              <Card>
                <SectionTitle title="Review update" />
                <Badge status={d.review_status} />
                <p className="review-note">
                  {d.review_note || (d.review_status === 'pending_review' ? 'Your claim is queued for review. Check this page for updates.' : 'Review completed.')}
                </p>
                {d.review_status === 'needs_evidence' && (
                  <form onSubmit={send}>
                    <UploadField file={file} setFile={setFile} />
                    {error && <ErrorBox message={error} />}
                    <button className="btn primary full" disabled={!file || busy}>
                      {busy ? <><span className="spinner" /> Analysing…</> : 'Submit additional evidence'}
                    </button>
                  </form>
                )}
                <div className="subtle-note"><Info size={16} /> This is a simulated claim, with no actual payment.</div>
              </Card>
            </div>
          </>
        )}
      </Remote>
    </>
  )
}

function App() {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(true)
  const [page, setPage] = useState('overview')
  const [detail, setDetail] = useState(null)
  const [preview, setPreview] = useState(null)
  const [toasts, setToasts] = useState([])

  const addToast = useCallback((message, tone = 'success') => {
    const id = Date.now() + Math.random()
    setToasts(prev => [...prev.slice(-3), { id, message, tone }])
    setTimeout(() => setToasts(prev => prev.filter(t => t.id !== id)), 4200)
  }, [])
  const dismissToast = useCallback(id => setToasts(prev => prev.filter(t => t.id !== id)), [])

  useEffect(() => {
    api('/me')
      .then(u => { setUser(u); setPage(u.role === 'reviewer' ? 'overview' : 'orders') })
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [])

  function login(u) {
    setUser(u)
    setDetail(null)
    setPage(u.role === 'reviewer' ? 'overview' : 'orders')
    addToast(`Signed in as ${u.display_name}.`, 'success')
  }
  async function logout() {
    try { await api('/auth/logout', { method: 'POST' }) }
    finally {
      setUser(null)
      setDetail(null)
      setPreview(null)
    }
  }
  function nav(k) { setPage(k); setDetail(null) }
  function selectClaim(cid) {
    setPage(user.role === 'reviewer' ? 'claims' : 'myclaims')
    setDetail({ type: 'claim', cid })
  }
  function selectProfile(kind, id) {
    setPage(kind === 'customer' ? 'customers' : 'restaurants')
    setDetail({ type: 'profile', kind, id })
  }

  if (loading) return <div className="startup"><Loading /></div>
  if (!user) return (
    <>
      <Login onLogin={login} />
      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </>
  )

  let content
  let detailLabel = null
  if (detail?.type === 'claim') {
    detailLabel = detail.cid
    content = user.role === 'reviewer'
      ? <AdminDetail key={detail.cid} cid={detail.cid} onBack={() => setDetail(null)} onProfile={selectProfile} onPreview={setPreview} onToast={addToast} />
      : <CustomerDetail key={detail.cid} cid={detail.cid} onBack={() => setDetail(null)} onPreview={setPreview} onToast={addToast} />
  } else if (detail?.type === 'profile') {
    detailLabel = detail.id
    content = <ProfileDetail kind={detail.kind} id={detail.id} onBack={() => setDetail(null)} />
  } else if (page === 'overview') {
    content = <Dashboard onSelect={selectClaim} onNavigate={nav} />
  } else if (page === 'claims') {
    content = <InboxPage onSelect={selectClaim} />
  } else if (page === 'customers' || page === 'restaurants') {
    content = <Profiles kind={page === 'customers' ? 'customer' : 'restaurant'} onSelect={selectProfile} />
  } else if (page === 'models') {
    content = <Models />
  } else if (page === 'orders') {
    content = <Orders onClaim={selectClaim} onDone={selectClaim} onToast={addToast} />
  } else {
    content = <MyClaims onClaim={selectClaim} />
  }

  return (
    <>
      <Shell user={user} page={page} detailLabel={detailLabel} onNavigate={nav} onLogout={logout}>
        {content}
      </Shell>
      <Lightbox item={preview} onClose={() => setPreview(null)} />
      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </>
  )
}

createRoot(document.getElementById('root')).render(
  <ErrorBoundary>
    <App />
  </ErrorBoundary>
)
