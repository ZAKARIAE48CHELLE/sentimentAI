import { useEffect, useState } from 'react';
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Legend, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, qs } from '../api.js';
import { ChartTip, COLORS, DataTable, ErrorBox, ICON, LABELS, Kpi, Loading, num, pct, PageHeader } from '../ui.jsx';

const axis = { tick: { fontSize: 12, fill: '#64748b' }, tickLine: false, axisLine: false };
const grid = <CartesianGrid vertical={false} stroke="#eef0f5" />;

export default function Statistics() {
  const [f, setF] = useState({ date_from: '', date_to: '', source: '', label: '', model_version: '', granularity: 'day' });
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  const load = () => { setError(null); api('/sentiment/statistics' + qs(f)).then(setData).catch(setError); };
  useEffect(load, []); // eslint-disable-line react-hooks/exhaustive-deps
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value });

  const pie = data ? LABELS.map((l) => ({ name: l, label: l, value: data.counts[l], share: data.shares[l] })) : [];
  const bySource = data ? data.by_source.map((s) => ({ source: s.source, ...s.counts })) : [];
  const spark = (l) => (data?.timeseries || []).map((r) => ({ v: l ? r[l] : LABELS.reduce((a, k) => a + (r[k] || 0), 0) }));
  const dense = (data?.timeseries?.length || 0) > 31;
  const series = (rows, key) => rows.map((r) => [r[key], ...LABELS.map((l) => num(r[l])), num(LABELS.reduce((a, l) => a + (r[l] || 0), 0))]);

  return (
    <section>
      <PageHeader title="Statistiques" subtitle="Répartition et évolution du sentiment sur les avis observés." />
      <form className="card filters" onSubmit={(e) => { e.preventDefault(); load(); }}>
        <label>Du<input type="date" value={f.date_from} onChange={set('date_from')} /></label>
        <label>Au<input type="date" value={f.date_to} onChange={set('date_to')} /></label>
        <label>Source<select value={f.source} onChange={set('source')}><option value="">Toutes</option>{data?.sources?.map((s) => <option key={s}>{s}</option>)}</select></label>
        <label>Classe<select value={f.label} onChange={set('label')}><option value="">Toutes</option>{LABELS.map((l) => <option key={l}>{l}</option>)}</select></label>
        <label>Modèle<select value={f.model_version} onChange={set('model_version')}><option value="">Tous</option>{data?.model_versions?.map((m) => <option key={m}>{m}</option>)}</select></label>
        <label>Granularité<select value={f.granularity} onChange={set('granularity')}><option value="day">Jour</option><option value="week">Semaine</option><option value="month">Mois</option></select></label>
        <button type="submit">Appliquer</button>
      </form>
      <ErrorBox error={error} />
      {!data && !error && <Loading />}
      {data && (
        <>
          <div className="kpis">
            <Kpi label="Total avis" value={num(data.total)} sub={`${num(data.timeseries.length)} périodes`} spark={spark(null)} />
            {LABELS.map((l) => <Kpi key={l} kind={l} label={l} value={num(data.counts[l])} sub={`${pct(data.shares[l])} du total`} spark={spark(l)} />)}
            <Kpi label="Confiance faible (< 55 %)" value={num(data.low_confidence_count)} sub={`${pct(data.total ? (data.low_confidence_count / data.total) * 100 : 0)} des avis`} />
          </div>
          {data.total === 0 ? <p className="empty">Aucune donnée pour ces filtres.</p> : (
            <div className="grid2">
              <figure className="card wide">
                <figcaption>Évolution dans le temps <span className="muted">· avis par {({ day: 'jour', week: 'semaine', month: 'mois' })[f.granularity] || 'période'}, empilés par classe</span></figcaption>
                <ResponsiveContainer width="100%" height={300}>
                  {dense ? (
                    <AreaChart data={data.timeseries} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                      <defs>{LABELS.map((l) => <linearGradient key={l} id={`ts-${l}`} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={COLORS[l]} stopOpacity={0.45} /><stop offset="1" stopColor={COLORS[l]} stopOpacity={0.05} /></linearGradient>)}</defs>
                      {grid}<XAxis dataKey="period" {...axis} minTickGap={40} /><YAxis allowDecimals={false} {...axis} tickFormatter={num} />
                      <Tooltip content={<ChartTip />} /><Legend iconType="circle" />
                      {LABELS.map((l) => <Area key={l} type="monotone" dataKey={l} stackId="a" stroke={COLORS[l]} strokeWidth={1.5} fill={`url(#ts-${l})`} dot={false} />)}
                    </AreaChart>
                  ) : (
                    <BarChart data={data.timeseries} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                      {grid}<XAxis dataKey="period" {...axis} minTickGap={16} /><YAxis allowDecimals={false} {...axis} tickFormatter={num} />
                      <Tooltip content={<ChartTip />} cursor={{ fill: 'rgba(99,102,241,.06)' }} /><Legend iconType="circle" />
                      {LABELS.map((l, i) => <Bar key={l} dataKey={l} stackId="a" fill={COLORS[l]} radius={i === LABELS.length - 1 ? [6, 6, 0, 0] : 0} />)}
                    </BarChart>
                  )}
                </ResponsiveContainer>
                <DataTable head={['Période', ...LABELS, 'Total']} rows={series(data.timeseries, 'period')} />
              </figure>
              <figure className="card">
                <figcaption>Répartition des classes</figcaption>
                <div className="donut"><ResponsiveContainer width="100%" height={260}>
                  <PieChart>
                    <Pie data={pie} dataKey="value" nameKey="name" innerRadius="62%" outerRadius="88%" paddingAngle={2} cornerRadius={6} stroke="none">
                      {pie.map((p) => <Cell key={p.name} fill={COLORS[p.name]} />)}
                    </Pie>
                    <Tooltip content={<ChartTip total={data.total} />} /><Legend iconType="circle" formatter={(v) => `${v} · ${pct(data.shares[v])}`} />
                  </PieChart>
                </ResponsiveContainer><div className="donut-center" aria-hidden="true"><strong>{num(data.total)}</strong><span>avis</span></div></div>
                <DataTable head={['Classe', 'Avis', 'Part']} rows={pie.map((p) => [p.name, num(p.value), pct(p.share)])} />
              </figure>
              <figure className="card">
                <figcaption>Par source</figcaption>
                <ResponsiveContainer width="100%" height={260}>
                  <BarChart data={bySource} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                    {grid}
                    <XAxis dataKey="source" {...axis} interval={0} />
                    <YAxis allowDecimals={false} {...axis} tickFormatter={num} />
                    <Tooltip content={<ChartTip />} cursor={{ fill: 'rgba(99,102,241,.06)' }} /><Legend iconType="circle" />
                    {LABELS.map((l) => <Bar key={l} dataKey={l} fill={COLORS[l]} radius={[6, 6, 0, 0]} maxBarSize={28} />)}
                  </BarChart>
                </ResponsiveContainer>
                <DataTable head={['Source', ...LABELS, 'Total']} rows={series(bySource, 'source')} />
              </figure>
              {data.by_model?.length > 0 && (
                <div className="card"><h2>Par modèle</h2>
                  <table><thead><tr><th scope="col">Version</th><th scope="col" className="r">Avis</th><th scope="col" className="r">Part</th></tr></thead>
                    <tbody>{data.by_model.map((m) => <tr key={m.model_version}><td>{m.model_version}</td><td className="r">{num(m.total)}</td><td className="r">{pct(data.total ? (m.total / data.total) * 100 : 0)}</td></tr>)}</tbody></table>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </section>
  );
}
