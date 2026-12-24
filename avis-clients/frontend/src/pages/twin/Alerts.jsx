import { useEffect, useState } from 'react';
import { api, qs } from '../../api.js';
import { ErrorBox, Loading, num, ObsBadge } from '../../ui.jsx';
import { downloadCsv, downloadJson } from './parts.jsx';

const SEV = { critical: 'Critique', warning: 'Attention', info: 'Information' };

export default function Alerts({ scope, tick }) {
  const [form, setForm] = useState({ negative_threshold: 50, z_threshold: 3, min_volume: 30 });
  const [params, setParams] = useState(form);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const scopeKey = JSON.stringify(scope);
  useEffect(() => {
    const ctrl = new AbortController();
    setError(null); setData(null);
    api('/digital-twin/alerts' + qs({ ...scope, ...params }), { signal: ctrl.signal }).then(setData).catch((e) => { if (e?.name !== 'AbortError') setError(e); });
    return () => ctrl.abort();
  }, [scopeKey, params, tick]); // eslint-disable-line react-hooks/exhaustive-deps
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value });

  return (
    <div className="card">
      <h2>Alertes <ObsBadge /></h2>
      <p className="muted">Calculées sur les prédictions enregistrées : dépassement du seuil de négatifs (avec intervalle de confiance) et écarts atypiques d'une période ou d'un segment par rapport aux autres (test z de comparaison de proportions).</p>
      <form className="row" onSubmit={(e) => { e.preventDefault(); setParams({ negative_threshold: Number(form.negative_threshold), z_threshold: Number(form.z_threshold), min_volume: Number(form.min_volume) }); }}>
        <label>Seuil de négatifs (%)<input type="number" min="0" max="100" step="0.5" value={form.negative_threshold} onChange={set('negative_threshold')} /></label>
        <label>Seuil |z| (sensibilité)<input type="number" min="1" max="10" step="0.5" value={form.z_threshold} onChange={set('z_threshold')} /></label>
        <label>Volume minimal par groupe<input type="number" min="5" step="5" value={form.min_volume} onChange={set('min_volume')} /></label>
        <button type="submit">Recalculer</button>
      </form>
      <ErrorBox error={error} />
      {!data && !error && <Loading />}
      {data && (
        <>
          <p className="chips">{Object.entries(SEV).map(([k, v]) => <span key={k} className={`sev sev-${k}`}>{num(data.summary[k])} {v.toLowerCase()}</span>)}
            <span className="muted">sur {num(data.total_reviews)} avis · granularité {data.granularity}</span></p>
          {data.alerts.length > 0 && (
            <div className="row">
              <button type="button" onClick={() => downloadCsv(
                ['id', 'severity', 'type', 'scope', 'message', 'z', 'p_value', 'adjusted_p_value'],
                data.alerts.map((a) => [a.id, a.severity, a.type, a.scope, a.message, a.metrics?.z, a.metrics?.p_value, a.metrics?.adjusted_p_value]),
                'digital-twin-alerts.csv',
              )}>Exporter CSV</button>
              <button type="button" onClick={() => downloadJson(data, 'digital-twin-alerts.json')}>Exporter JSON</button>
            </div>
          )}
          {data.alerts.length === 0 ? <p className="empty">Aucune alerte : aucun seuil dépassé ni écart atypique avec ces réglages.</p> : (
            <ul className="alerts">{data.alerts.map((a) => (
              <li key={a.id} className={`alert alert-${a.severity}`}>
                <span className={`sev sev-${a.severity}`}>{SEV[a.severity]}</span>
                <span>
                  {a.message}
                  {a.metrics?.adjusted_p_value != null && (
                    <span className="muted"> · p_adj (BH) = {a.metrics.adjusted_p_value < 0.001 ? '< 0,001' : a.metrics.adjusted_p_value.toLocaleString('fr-FR', { maximumFractionDigits: 4 })}</span>
                  )}
                </span>
              </li>
            ))}</ul>
          )}
        </>
      )}
    </div>
  );
}
