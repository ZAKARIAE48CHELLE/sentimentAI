import { api } from './api.js';
import { useEffect, useState } from 'react';
import { Area, AreaChart, ResponsiveContainer } from 'recharts';
// Shared small UI pieces.
export const LABELS = ['positif', 'neutre', 'negatif'];
// The one sentiment palette (emerald / amber / rose: distinct in lightness and hue; icons back it up). Mirrored into CSS variables below.
const PALETTE = {
  positif: { c: '#10b981', ink: '#047857', bg: '#d1fae5' },
  neutre: { c: '#f59e0b', ink: '#92400e', bg: '#fef3c7' },
  negatif: { c: '#f43f5e', ink: '#be123c', bg: '#ffe4e6' },
};
export const COLORS = Object.fromEntries(Object.entries(PALETTE).map(([k, v]) => [k, v.c]));
Object.entries(PALETTE).forEach(([k, v]) => {
  const st = document.documentElement.style;
  st.setProperty(`--c-${k}`, v.c); st.setProperty(`--c-${k}-ink`, v.ink); st.setProperty(`--c-${k}-bg`, v.bg);
});
export const ICON = { positif: '▲', neutre: '●', negatif: '▼' };

export function Label({ value }) {
  return <span className={`badge badge-${value}`}><span aria-hidden="true">{ICON[value]} </span>{value}</span>;
}

export function ErrorBox({ error }) {
  if (!error) return null;
  return (
    <div role="alert" className="error">
      <strong>{error.message}</strong>
      {error.errors?.length > 0 && (
        <ul>{error.errors.slice(0, 20).map((e, i) => (
          <li key={i}>{e.line ? `Ligne ${e.line} — ` : ''}{e.field || (e.loc || []).join('.')} : {e.message || e.msg}</li>
        ))}</ul>
      )}
    </div>
  );
}

const nf = new Intl.NumberFormat('fr-FR');
const nf2 = new Intl.NumberFormat('fr-FR', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
export const num = (v) => (v == null ? '—' : nf.format(v));
export const pct = (v) => (v == null ? '—' : `${nf2.format(v)} %`);
// Signed percentage-point delta with a true minus sign.
export function Delta({ v }) {
  if (v == null) return '—';
  const n = Number(v);
  const cls = n > 0 ? 'delta-up' : n < 0 ? 'delta-down' : 'delta-zero';
  const txt = `${n > 0 ? '+' : n < 0 ? '−' : '±'}${nf2.format(Math.abs(n))} pp`;
  return <span className={`delta ${cls}`}>{n > 0 && <span aria-hidden="true">▲ </span>}{n < 0 && <span aria-hidden="true">▼ </span>}{txt}</span>;
}

export function Swatch({ label }) {
  return <span className="swatch" aria-hidden="true" style={{ background: COLORS[label] }} />;
}

// Tooltip for sentiment charts: count and share of the hovered group.
export function ChartTip({ active, payload, label, percent, total: grand }) {
  if (!active || !payload?.length) return null;
  const total = grand ?? payload.reduce((a, p) => a + (Number(p.value) || 0), 0);
  return (
    <div className="chart-tip">
      {label != null && <p>{label}</p>}
      <ul>{payload.map((p) => (
        <li key={p.name}><span><Swatch label={p.payload?.label ?? p.dataKey ?? p.name} />{p.name}</span>
          <span>{percent ? pct(p.value) : `${num(p.value)} · ${pct(total ? (p.value / total) * 100 : 0)}`}</span></li>
      ))}</ul>
    </div>
  );
}

// Collapsible text alternative for a chart.
export function DataTable({ summary = 'Voir les données du graphique', head, rows }) {
  return (
    <details className="data">
      <summary>{summary}</summary>
      <div className="scroll"><table>
        <thead><tr>{head.map((h, i) => <th key={i} scope="col" className={i ? 'r' : ''}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => (j ? <td key={j} className="r">{c}</td> : <th key={j} scope="row">{c}</th>))}</tr>)}</tbody>
      </table></div>
    </details>
  );
}

export function Loading() { return <p className="loading" role="status">Chargement…</p>; }
export const fmtDate = (d) => (d ? new Date(d).toLocaleString('fr-FR') : '—');

export function ScoreBars({ scores }) {
  return (
    <dl className="scores">
      {LABELS.map((l) => (
        <div key={l} className="score-row">
          <dt><span aria-hidden="true" style={{ color: COLORS[l] }}>{ICON[l]} </span>{l}</dt>
          <dd>
            <div className="bar" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(scores[l] * 100)} aria-label={`Score ${l}`}>
              <div style={{ width: `${scores[l] * 100}%`, background: COLORS[l] }} />
            </div>
            <span>{nf.format(Math.round(scores[l] * 1000) / 10)} %</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}

export function SimBadge() {
  return <span className="sim-badge">SIMULÉ — scénario hypothétique</span>;
}

export function ProjBadge() {
  return <span className="proj-badge">PROJETÉ — tendance statistique, pas une certitude</span>;
}

export function ObsBadge() {
  return <span className="obs-badge">OBSERVÉ — données réelles</span>;
}

// SVG hatch patterns for simulated series (one per label); render once inside each chart.
export function HatchDefs() {
  return (
    <defs>
      {LABELS.map((l) => (
        <pattern key={l} id={`hatch-${l}`} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" fill="#fff" />
          <line x1="0" y1="0" x2="0" y2="6" stroke={COLORS[l]} strokeWidth="3" />
        </pattern>
      ))}
    </defs>
  );
}

// Registered model versions from /models/info, shared by the classify, import and model pages.
export function useModels() {
  const [info, setInfo] = useState(null);
  useEffect(() => { api('/models/info').then(setInfo).catch(() => setInfo({ versions: [] })); }, []);
  return info;
}

export function ModelSelect({ info, value, onChange }) {
  const versions = info?.versions || [];
  return (
    <label>Modèle
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">Par défaut ({info?.active_version || '…'})</option>
        {versions.map((v) => (
          <option key={v.version} value={v.version} disabled={!v.loaded}>
            {v.version} — {v.classifier}{v.metrics?.macro_f1 != null ? ` (F1 macro test ${v.metrics.macro_f1})` : ''}{v.loaded ? '' : ' — indisponible'}
          </option>
        ))}
      </select>
    </label>
  );
}

export function PageHeader({ title, subtitle }) {
  return <header className="page-head"><h1>{title}</h1>{subtitle && <p>{subtitle}</p>}</header>;
}

// Axis-less trend line for KPI cards; decorative, the KPI value is the text.
export function Sparkline({ data, color, id }) {
  if (!data?.length) return null;
  const k = Math.ceil(data.length / 40); // smooth long daily series into <= 40 buckets
  if (k > 1) data = Array.from({ length: Math.ceil(data.length / k) }, (_, i) => ({ v: data.slice(i * k, i * k + k).reduce((a, d) => a + d.v, 0) }));
  return (
    <div className="spark" aria-hidden="true">
      <ResponsiveContainer width="100%" height={40}>
        <AreaChart data={data} margin={{ top: 2, right: 0, left: 0, bottom: 0 }}>
          <defs><linearGradient id={`sp-${id}`} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={color} stopOpacity={0.35} /><stop offset="1" stopColor={color} stopOpacity={0} /></linearGradient></defs>
          <Area type="monotone" dataKey="v" stroke={color} strokeWidth={2} fill={`url(#sp-${id})`} isAnimationActive={false} dot={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

const I = {
  total: 'M4 19h16M7 16V9m5 7V5m5 11v-4',
  positif: 'M12 19V5m-6 6 6-6 6 6', neutre: 'M5 12h14', negatif: 'M12 5v14m-6-6 6 6 6-6',
  warn: 'M12 9v4m0 4h.01M10.3 4.2 2.6 18a2 2 0 0 0 1.7 3h15.4a2 2 0 0 0 1.7-3L13.7 4.2a2 2 0 0 0-3.4 0Z',
};
export function Icon({ name, d, size = 18 }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d={d || I[name]} /></svg>;
}

// KPI card: icon chip in the class colour, big value, muted label, optional sparkline.
export function Kpi({ label, value, sub, kind, spark }) {
  const color = COLORS[kind] || '#6366f1';
  return (
    <div className={`kpi ${kind ? `kpi-${kind}` : ''}`}>
      <div className="kpi-top"><span className="chip" style={{ background: kind ? `var(--c-${kind}-bg)` : '#e0e7ff', color: kind ? `var(--c-${kind}-ink)` : '#4338ca' }}><Icon name={kind && I[kind] ? kind : 'total'} /></span><span className="kpi-label">{label}</span></div>
      <strong>{value}</strong>{sub && <small>{sub}</small>}
      {spark && <Sparkline data={spark} color={color} id={kind || label.replace(/\W/g, '')} />}
    </div>
  );
}
