import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, qs } from '../api.js';
import { Label, ChartTip, COLORS, Delta, ErrorBox, fmtDate, HatchDefs, ICON, LABELS, Kpi, Loading, num, pct, SimBadge, Swatch, PageHeader } from '../ui.jsx';

const axis = { tick: { fontSize: 12, fill: '#64748b' }, tickLine: false, axisLine: false };

function SharesTable({ caption, rows }) {
  return (
    <table>
      <caption>{caption}</caption>
      <thead><tr><th scope="col">{caption.split(' ').pop()}</th><th scope="col" className="r">Total</th>{LABELS.map((l) => <th key={l} scope="col" className="r"><Swatch label={l} />{l}</th>)}</tr></thead>
      <tbody>{rows.map(([k, v]) => (
        <tr key={k}><th scope="row" className="nowrap">{k}</th><td className="r">{num(v.total)}</td>{LABELS.map((l) => <td key={l} className="r">{num(v.counts[l])}<span className="cell-share">{pct(v.shares[l])}</span></td>)}</tr>
      ))}</tbody>
    </table>
  );
}

const fmtParams = (p) => Object.entries(p || {}).filter(([, v]) => v != null && v !== '').map(([k, v]) => `${k}=${v}`).join(', ');

export default function Twin() {
  const [filters, setFilters] = useState({ date_from: '', date_to: '', source: '', product: '' });
  const [state, setState] = useState(null);
  const [sim, setSim] = useState({ type: 'add_reviews', label: 'negatif', percent: 10, from_label: 'positif', to_label: 'negatif', points: 5, name: '' });
  const [result, setResult] = useState(null);
  const [scenarios, setScenarios] = useState(null);
  const [page, setPage] = useState(1);
  const [error, setError] = useState(null);
  const [simError, setSimError] = useState(null);

  const loadState = () => { setError(null); api('/digital-twin/state' + qs(filters)).then(setState).catch(setError); };
  const loadScenarios = (p = page) => api('/digital-twin/scenarios' + qs({ page: p, page_size: 10 })).then(setScenarios).catch(setError);
  useEffect(loadState, []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { loadScenarios(page); }, [page]); // eslint-disable-line react-hooks/exhaustive-deps

  const setF = (k) => (e) => setFilters({ ...filters, [k]: e.target.value });
  const setS = (k) => (e) => setSim({ ...sim, [k]: e.target.value });

  const simulate = async (e) => {
    e.preventDefault(); setSimError(null); setResult(null);
    const scope = Object.fromEntries(Object.entries(filters).filter(([, v]) => v));
    const body = sim.type === 'add_reviews'
      ? { type: 'add_reviews', label: sim.label, percent: Number(sim.percent) }
      : { type: 'shift_share', from_label: sim.from_label, to_label: sim.to_label, points: Number(sim.points) };
    if (sim.name.trim()) body.name = sim.name.trim();
    try { setResult(await api('/digital-twin/simulate', { method: 'POST', body: { ...body, ...scope } })); loadScenarios(page); } catch (err) { setSimError(err); }
  };

  const compare = result ? LABELS.map((l) => ({ label: l, observe: result.observed.shares[l], simule: result.simulated.shares[l] })) : [];
  const items = Array.isArray(scenarios) ? scenarios : scenarios?.items || [];
  const totalPages = scenarios?.total ? Math.max(1, Math.ceil(scenarios.total / (scenarios.page_size || 10))) : 1;

  return (
    <section>
      <PageHeader title="Jumeau numérique" subtitle="État observé des avis et scénarios hypothétiques simulés." />
      <form className="card filters" onSubmit={(e) => { e.preventDefault(); loadState(); }}>
        <label>Du<input type="date" value={filters.date_from} onChange={setF('date_from')} /></label>
        <label>Au<input type="date" value={filters.date_to} onChange={setF('date_to')} /></label>
        <label>Source<input value={filters.source} onChange={setF('source')} /></label>
        <label>Produit<input value={filters.product} onChange={setF('product')} /></label>
        <button type="submit">Appliquer</button>
      </form>
      <ErrorBox error={error} />
      {!state && !error && <Loading />}

      {state && (
        <div className="card">
          <h2>État observé <span className="obs-badge">OBSERVÉ — données réelles</span></h2>
          <p className="muted">Instantané {state.snapshot_id ?? '—'} · mis à jour {fmtDate(state.updated_at)} · {num(state.total)} avis</p>
          <div className="kpis">{LABELS.map((l) => <Kpi key={l} kind={l} label={l} value={num(state.counts[l])} sub={`${pct(state.shares[l])} du total`} spark={state.by_period.map((p) => ({ v: p.counts[l] }))} />)}</div>
          {state.by_period.length > 0 && (
            <figure>
            <figcaption>Avis par mois, empilés par classe</figcaption>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={state.by_period.map((p) => ({ period: p.period, ...p.counts }))} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#eef0f5" /><XAxis dataKey="period" {...axis} minTickGap={16} /><YAxis allowDecimals={false} {...axis} axisLine={false} tickFormatter={num} /><Tooltip content={<ChartTip />} cursor={{ fill: 'rgba(99,102,241,.06)' }} /><Legend iconType="circle" />
                {LABELS.map((l) => <Bar key={l} dataKey={l} stackId="a" fill={COLORS[l]} />)}
              </BarChart>
            </ResponsiveContainer>
            </figure>
          )}
          <div className="grid2" style={{ marginTop: 16 }}>
            <div className="scroll"><SharesTable caption="Par période" rows={state.by_period.map((p) => [p.period, p])} /></div>
            <div className="scroll"><SharesTable caption="Par source" rows={Object.entries(state.by_source || {})} /></div>
            <div className="scroll"><SharesTable caption="Par produit" rows={Object.entries(state.by_product || {})} /></div>
          </div>
        </div>
      )}

      <form className="card" onSubmit={simulate}>
        <h2>Nouvelle simulation</h2>
        <p className="muted">Le scénario porte sur le périmètre filtré ci-dessus. Il n'altère jamais les données observées.</p>
        <fieldset>
          <legend>Type de scénario</legend>
          <label className="inline"><input type="radio" name="type" value="add_reviews" checked={sim.type === 'add_reviews'} onChange={setS('type')} /> Ajouter des avis</label>
          <label className="inline"><input type="radio" name="type" value="shift_share" checked={sim.type === 'shift_share'} onChange={setS('type')} /> Déplacer une part</label>
        </fieldset>
        <div className="row">
          {sim.type === 'add_reviews' ? (
            <>
              <label>Classe ajoutée<select value={sim.label} onChange={setS('label')}>{LABELS.map((l) => <option key={l}>{l}</option>)}</select></label>
              <label>Pourcentage du total (%)<input type="number" min="0.01" max="1000" step="0.01" required value={sim.percent} onChange={setS('percent')} /></label>
            </>
          ) : (
            <>
              <label>De<select value={sim.from_label} onChange={setS('from_label')}>{LABELS.map((l) => <option key={l}>{l}</option>)}</select></label>
              <label>Vers<select value={sim.to_label} onChange={setS('to_label')}>{LABELS.map((l) => <option key={l}>{l}</option>)}</select></label>
              <label>Points de pourcentage<input type="number" min="0.01" max="100" step="0.01" required value={sim.points} onChange={setS('points')} /></label>
            </>
          )}
          <label>Nom (optionnel)<input maxLength={100} value={sim.name} onChange={setS('name')} /></label>
        </div>
        <button type="submit">Simuler</button>
        <ErrorBox error={simError} />
      </form>

      {result && (
        <div className="vs" aria-live="polite">
          {[['observed', 'Observé', false], ['simulated', 'Simulé', true]].map(([k, title, isSim]) => (
            <div key={k} className={`card vs-card${isSim ? ' simulated' : ''}`}>
              <h2>{title} {isSim ? <SimBadge /> : <span className="obs-badge">OBSERVÉ — données réelles</span>}</h2>
              <p className="vs-total"><strong>{num(result[k].total)}</strong> avis</p>
              <ul className="vs-list">{LABELS.map((l) => (
                <li key={l}>
                  <span className="vs-label"><Label value={l} /></span>
                  <span className="vs-bar"><span style={{ width: `${result[k].shares[l]}%`, background: isSim ? `repeating-linear-gradient(135deg, ${COLORS[l]} 0 4px, #fff 4px 7px)` : COLORS[l], outline: isSim ? `1px dashed ${COLORS[l]}` : 'none' }} /></span>
                  <span className="vs-val">{num(result[k].counts[l])} · {pct(result[k].shares[l])}</span>
                  {isSim && <Delta v={result.delta_pp[l]} />}
                </li>
              ))}</ul>
            </div>
          ))}
        </div>
      )}

      {result && (
        <div className="card simulated">
          <h2>Comparaison détaillée <SimBadge /></h2>
          <p className="muted">Scénario #{result.scenario_id} {result.name && `« ${result.name} »`} · {fmtParams(result.params)} · {result.author} · {fmtDate(result.created_at)}</p>
          <div className="grid2">
            <table>
              <caption>Comparaison des parts</caption>
              <thead><tr><th scope="col">Classe</th><th scope="col" className="r">Observé</th><th scope="col" className="sim-col r">Simulé</th><th scope="col" className="r">Écart</th></tr></thead>
              <tbody>
                {LABELS.map((l) => (
                  <tr key={l}><th scope="row"><Swatch label={l} />{l}</th>
                    <td className="r">{num(result.observed.counts[l])}<span className="cell-share">{pct(result.observed.shares[l])}</span></td>
                    <td className="sim-col r">{num(result.simulated.counts[l])}<span className="cell-share">{pct(result.simulated.shares[l])}</span></td>
                    <td className="r"><Delta v={result.delta_pp[l]} /></td></tr>
                ))}
                <tr><th scope="row">Total</th><td className="r">{num(result.observed.total)}</td><td className="sim-col r">{num(result.simulated.total)}</td><td /></tr>
              </tbody>
            </table>
            <figure>
              <figcaption>Parts (%) — plein : observé, hachuré/pointillé : simulé</figcaption>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={compare}>
                  <HatchDefs />
                  <CartesianGrid vertical={false} stroke="#eef0f5" /><XAxis dataKey="label" {...axis} /><YAxis unit=" %" {...axis} axisLine={false} /><Tooltip content={<ChartTip percent />} cursor={{ fill: 'rgba(99,102,241,.06)' }} /><Legend iconType="circle" />
                  <Bar dataKey="observe" name="Observé" fill="#444">{compare.map((d) => <Cell key={d.label} fill={COLORS[d.label]} />)}</Bar>
                  <Bar dataKey="simule" name="Simulé (hypothétique)" fill="url(#hatch-neutre)" stroke="#222" strokeDasharray="4 3">
                    {compare.map((d) => <Cell key={d.label} fill={`url(#hatch-${d.label})`} stroke={COLORS[d.label]} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </figure>
          </div>
        </div>
      )}

      <div className="card simulated">
        <h2>Scénarios enregistrés <SimBadge /></h2>
        {!scenarios ? <Loading /> : items.length === 0 ? <p className="empty">Aucun scénario enregistré pour l'instant.</p> : (
          <div className="scroll">
            <table>
              <thead><tr><th scope="col">#</th><th scope="col">Nom</th><th scope="col">Paramètres</th><th scope="col">Écarts (pp)</th><th scope="col">Auteur</th><th scope="col">Date</th></tr></thead>
              <tbody>{items.map((s) => (
                <tr key={s.scenario_id ?? s.id}>
                  <td>{s.scenario_id ?? s.id}</td><td>{s.name || '—'}</td><td>{fmtParams(s.params)}</td>
                  <td>{s.delta_pp ? <span className="chips">{LABELS.map((l) => <span key={l} className="nowrap"><Swatch label={l} />{l} <Delta v={s.delta_pp[l]} /></span>)}</span> : '—'}</td>
                  <td>{s.author}</td><td className="nowrap">{fmtDate(s.created_at)}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        )}
        <div className="pager">
          <button disabled={page <= 1} onClick={() => setPage(page - 1)}>Précédent</button>
          <span>Page {page} / {totalPages}</span>
          <button disabled={page >= totalPages} onClick={() => setPage(page + 1)}>Suivant</button>
        </div>
      </div>
    </section>
  );
}
