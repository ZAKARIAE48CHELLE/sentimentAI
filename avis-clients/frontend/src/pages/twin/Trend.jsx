import { useEffect, useState } from 'react';
import { Area, CartesianGrid, ComposedChart, Legend, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, qs } from '../../api.js';
import { ChartTip, COLORS, ErrorBox, Loading, LABELS, num, ObsBadge, pct, ProjBadge, Swatch } from '../../ui.jsx';
import { axis, downloadCsv, downloadJson, Warnings } from './parts.jsx';

export default function Trend({ scope, tick }) {
  const [horizon, setHorizon] = useState(7);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const scopeKey = JSON.stringify(scope);
  useEffect(() => {
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      setError(null); setData(null);
      api('/digital-twin/forecast' + qs({ ...scope, horizon }), { signal: ctrl.signal }).then(setData).catch((e) => { if (e?.name !== 'AbortError') setError(e); });
    }, 250);
    return () => { clearTimeout(timer); ctrl.abort(); };
  }, [scopeKey, horizon, tick]); // eslint-disable-line react-hooks/exhaustive-deps

  let chart = [];
  if (data) {
    const last = data.history[data.history.length - 1];
    chart = [
      ...data.history.map((h, i) => ({ period: h.period, ...Object.fromEntries(LABELS.map((l) => [`obs_${l}`, h.shares[l]])), ...(i === data.history.length - 1 ? Object.fromEntries(LABELS.map((l) => [`proj_${l}`, h.shares[l]])) : {}) })),
      ...data.forecast.map((f) => ({ period: f.period, ...Object.fromEntries(LABELS.map((l) => [`proj_${l}`, f.shares[l]])), band_negatif: [f.lower.negatif, f.upper.negatif] })),
    ];
    chart[data.history.length - 1].band_negatif = [last.shares.negatif, last.shares.negatif];
  }
  const bt = data?.backtest;

  return (
    <>
      <div className="card">
        <h2>Tendance et projection <ObsBadge /> <ProjBadge /></h2>
        <p className="muted">Tendance linéaire pondérée par le volume de chaque période, avec intervalle de prédiction à 95 % et test sur les dernières périodes. Trait plein : observé · pointillé : projeté.</p>
        <div className="row"><label>Horizon (périodes)<input type="number" min="1" max="30" value={horizon} onChange={(e) => setHorizon(Math.min(30, Math.max(1, Number(e.target.value) || 1)))} /></label></div>
        <ErrorBox error={error} />
        {!data && !error && <Loading />}
        {error?.status === 422 && <p className="muted">Importez des avis couvrant davantage de périodes, ou choisissez une granularité plus fine.</p>}
      </div>
      {data && (
        <>
          <div className="card">
            <Warnings items={data.warnings} />
            <figure>
              <figcaption>Parts (%) par {data.granularity === 'day' ? 'jour' : data.granularity === 'week' ? 'semaine' : 'mois'} — {data.periods_used} périodes observées, {data.horizon} projetées. La bande violette est l'intervalle à 95 % des négatifs.</figcaption>
              <ResponsiveContainer width="100%" height={340}>
                <ComposedChart data={chart} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke="#eef0f5" /><XAxis dataKey="period" {...axis} minTickGap={16} /><YAxis unit=" %" domain={[0, 100]} {...axis} />
                  <Tooltip content={<ChartTip percent />} /><Legend iconType="circle" />
                  <Area dataKey="band_negatif" name="IC 95 % négatifs (projeté)" stroke="none" fill="#6d28d9" fillOpacity={0.15} isAnimationActive={false} legendType="none" />
                  <ReferenceLine x={data.history[data.history.length - 1].period} stroke="#94a3b8" strokeDasharray="2 4" label={{ value: 'dernier observé', fontSize: 11, fill: '#64748b', position: 'insideTopLeft' }} />
                  {LABELS.map((l) => <Line key={`o${l}`} dataKey={`obs_${l}`} name={`${l} (observé)`} stroke={COLORS[l]} strokeWidth={2} dot={chart.length < 40} isAnimationActive={false} connectNulls />)}
                  {LABELS.map((l) => <Line key={`p${l}`} dataKey={`proj_${l}`} name={`${l} (projeté)`} stroke={COLORS[l]} strokeWidth={2} strokeDasharray="6 4" dot={false} isAnimationActive={false} connectNulls legendType="none" />)}
                </ComposedChart>
              </ResponsiveContainer>
            </figure>
          </div>
          <div className="grid2">
            <div className="card">
              <h2>Pente de la tendance</h2>
              <table>
                <thead><tr><th scope="col">Classe</th><th scope="col" className="r">pp / période</th><th scope="col" className="r">p-value</th><th scope="col">Significative (5 %)</th></tr></thead>
                <tbody>{LABELS.map((l) => (
                  <tr key={l}><th scope="row"><Swatch label={l} />{l}</th><td className="r">{data.trend[l].slope_pp_per_period.toLocaleString('fr-FR')}</td>
                    <td className="r">{data.trend[l].p_value < 0.001 ? '< 0,001' : data.trend[l].p_value.toLocaleString('fr-FR')}</td><td>{data.trend[l].significant ? 'oui' : 'non'}</td></tr>
                ))}</tbody>
              </table>
            </div>
            <div className="card">
              <h2>Fiabilité (test sur l'historique)</h2>
              {bt.mae_pp == null ? <p className="muted">Historique trop court pour tester la projection.</p> : (
                <>
                  <p>Sur les {bt.holdout_periods} dernière(s) période(s) mises de côté, la projection se trompe en moyenne de <strong>{bt.mae_pp.toLocaleString('fr-FR')} pp</strong>,
                    contre <strong>{bt.naive_mae_pp.toLocaleString('fr-FR')} pp</strong> si l'on reconduit simplement la dernière valeur.</p>
                  <p><span className={`sev ${bt.beats_naive ? 'sev-ok' : 'sev-warning'}`}>{bt.beats_naive ? 'Meilleure que la reconduction' : 'Pas meilleure que la reconduction'}</span></p>
                </>
              )}
              <p className="muted">{data.disclaimer}</p>
            </div>
          </div>
          <div className="card">
            <h2>Valeurs projetées <ProjBadge /></h2>
            <div className="row">
              <button type="button" onClick={() => downloadCsv(
                ['period', 'volume', ...LABELS.flatMap((l) => [`${l}_pct`, `${l}_lower`, `${l}_upper`])],
                data.forecast.map((f) => [f.period, f.volume, ...LABELS.flatMap((l) => [f.shares[l], f.lower[l], f.upper[l]])]),
                'digital-twin-forecast.csv',
              )}>Exporter CSV</button>
              <button type="button" onClick={() => downloadJson(data, 'digital-twin-forecast.json')}>Exporter JSON</button>
            </div>
            <div className="scroll">
              <table>
                <thead><tr><th scope="col">Période</th><th scope="col" className="r">Volume attendu</th>{LABELS.map((l) => <th key={l} scope="col" className="r"><Swatch label={l} />{l}</th>)}</tr></thead>
                <tbody>{data.forecast.map((f) => (
                  <tr key={f.period}><th scope="row">{f.period}</th><td className="r">{num(Math.round(f.volume))}</td>
                    {LABELS.map((l) => <td key={l} className="r">{pct(f.shares[l])}<span className="cell-share">[{f.lower[l].toLocaleString('fr-FR')} ; {f.upper[l].toLocaleString('fr-FR')}]</span></td>)}</tr>
                ))}</tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </>
  );
}
