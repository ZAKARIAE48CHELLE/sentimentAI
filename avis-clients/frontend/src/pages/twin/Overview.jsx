import { useEffect, useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, qs } from '../../api.js';
import { ChartTip, COLORS, Delta, ErrorBox, fmtDate, Kpi, LABELS, Loading, num, ObsBadge, pct } from '../../ui.jsx';
import { axis, SharesTable, signed, Warnings } from './parts.jsx';

function History({ tick, onRefreshed }) {
  const [items, setItems] = useState(null);
  const [base, setBase] = useState('');
  const [diff, setDiff] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const load = (signal) => api('/digital-twin/history?limit=100', { signal }).then((r) => { setItems(r.items); setBase((b) => b || String(r.items[0]?.snapshot_id ?? '')); }).catch((e) => { if (e?.name !== 'AbortError') setError(e); });
  useEffect(() => {
    const ctrl = new AbortController();
    load(ctrl.signal);
    return () => ctrl.abort();
  }, [tick]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!base) { setDiff(null); return; }
    const ctrl = new AbortController();
    api('/digital-twin/diff' + qs({ base_snapshot_id: base }), { signal: ctrl.signal }).then(setDiff).catch((e) => { if (e?.name !== 'AbortError') setError(e); });
    return () => ctrl.abort();
  }, [base, items]);

  const refresh = async () => {
    setBusy(true); setError(null);
    try { await api('/digital-twin/refresh', { method: 'POST' }); await load(); onRefreshed(); } catch (e) { setError(e); } finally { setBusy(false); }
  };
  const data = useMemo(() => (items || []).map((s) => ({ ...s, label: `#${s.snapshot_id}`, date: fmtDate(s.created_at) })), [items]);
  const chartData = useMemo(() => data.map((d) => ({ label: d.label, ...d.shares })), [data]);

  return (
    <div className="card">
      <h2>Historique du jumeau <ObsBadge /></h2>
      <p className="muted">Un instantané est enregistré après chaque import ou classification validés ; chaque point est l'état cumulé à ce moment-là.</p>
      <div className="row">
        <button type="button" onClick={refresh} disabled={busy}>{busy ? 'Actualisation…' : 'Actualiser le jumeau maintenant'}</button>
        {items?.length > 0 && (
          <label>Comparer l'état actuel à l'instantané
            <select value={base} onChange={(e) => setBase(e.target.value)}>
              {items.map((s) => <option key={s.snapshot_id} value={s.snapshot_id}>#{s.snapshot_id} — {fmtDate(s.created_at)} — {num(s.total)} avis</option>)}
            </select>
          </label>
        )}
      </div>
      <ErrorBox error={error} />
      {!items ? <Loading /> : items.length === 0 ? <p className="empty">Aucun instantané : importez des avis pour initialiser le jumeau.</p> : (
        <>
          {diff && (
            <p className="diff-line">
              Depuis l'instantané #{diff.base.snapshot_id} : <strong>{signed(diff.added_reviews)} avis</strong> · indice <Delta v={diff.index_delta} /> ·
              {LABELS.map((l) => <span key={l} className="nowrap"> {l} <Delta v={diff.delta_pp[l]} /></span>)}
            </p>
          )}
          <figure>
            <figcaption>Parts (%) de chaque instantané</figcaption>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={chartData} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#eef0f5" /><XAxis dataKey="label" {...axis} minTickGap={16} /><YAxis unit=" %" domain={[0, 100]} {...axis} />
                <Tooltip content={<ChartTip percent />} /><Legend iconType="circle" />
                {LABELS.map((l) => <Line key={l} type="monotone" dataKey={l} stroke={COLORS[l]} strokeWidth={2} dot={data.length < 25} isAnimationActive={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </figure>
        </>
      )}
    </div>
  );
}

export default function Overview({ scope, tick, onRefreshed }) {
  const [state, setState] = useState(null);
  const [error, setError] = useState(null);
  const scopeKey = JSON.stringify(scope);
  useEffect(() => {
    const ctrl = new AbortController();
    setError(null); setState(null);
    api('/digital-twin/state' + qs(scope), { signal: ctrl.signal }).then(setState).catch((e) => { if (e?.name !== 'AbortError') setError(e); });
    return () => ctrl.abort();
  }, [scopeKey, tick]); // eslint-disable-line react-hooks/exhaustive-deps
  const periodChartData = useMemo(() => (state?.by_period || []).map((p) => ({ period: p.period, ...p.counts })), [state]);

  return (
    <>
      <ErrorBox error={error} />
      {!state && !error && <Loading />}
      {state && (
        <div className="card">
          <h2>État observé <ObsBadge /></h2>
          <p className="muted">Instantané {state.snapshot_id ?? '—'} · mis à jour {fmtDate(state.updated_at)} · {num(state.total)} avis
            {state.data_quality.earliest_review && <> · du {state.data_quality.earliest_review} au {state.data_quality.latest_review}</>}</p>
          <Warnings items={state.data_quality.warnings} />
          <div className="kpis">
            <Kpi label="Avis analysés" value={num(state.total)} sub={`${state.data_quality.periods} période(s)`} />
            <Kpi label="Indice de satisfaction" value={signed(state.index)} sub="% positifs − % négatifs" />
            {LABELS.map((l) => {
              const [lo, hi] = state.kpis.ci[l];
              return <Kpi key={l} kind={l} label={l} value={num(state.counts[l])} sub={`${pct(state.shares[l])} · IC 95 % [${lo.toLocaleString('fr-FR')} ; ${hi.toLocaleString('fr-FR')}]`}
                spark={state.by_period.map((p) => ({ v: p.counts[l] }))} />;
            })}
          </div>
          <p className="muted">Confiance moyenne du classifieur {pct(state.kpis.avg_confidence * 100)} · {num(state.kpis.low_confidence_count)} avis à faible confiance ({pct(state.kpis.low_confidence_share)}) ·
            modèle(s) : {Object.entries(state.kpis.models).map(([m, n]) => `${m} (${num(n)})`).join(', ') || '—'}.
            Les parts sont des estimations issues du classifieur, pas des étiquettes humaines.</p>
          {state.by_period.length > 0 && (
            <figure>
              <figcaption>Avis par période ({state.granularity === 'day' ? 'jour' : state.granularity === 'week' ? 'semaine' : 'mois'}), empilés par classe</figcaption>
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={periodChartData} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke="#eef0f5" /><XAxis dataKey="period" {...axis} minTickGap={16} /><YAxis allowDecimals={false} {...axis} tickFormatter={num} />
                  <Tooltip content={<ChartTip />} cursor={{ fill: 'rgba(99,102,241,.06)' }} /><Legend iconType="circle" />
                  {LABELS.map((l) => <Bar key={l} dataKey={l} stackId="a" fill={COLORS[l]} />)}
                </BarChart>
              </ResponsiveContainer>
            </figure>
          )}
          <div className="grid2" style={{ marginTop: 16 }}>
            <div className="scroll"><SharesTable caption="Par période" head="Période" rows={state.by_period.map((p) => [p.period, p])} /></div>
            <div className="scroll"><SharesTable caption="Par source" head="Source" rows={Object.entries(state.by_source || {})} /></div>
            <div className="scroll"><SharesTable caption="Par produit" head="Produit" rows={Object.entries(state.by_product || {})} /></div>
          </div>
        </div>
      )}
      <History tick={tick} onRefreshed={onRefreshed} />
    </>
  );
}
