import { Fragment, useEffect, useRef, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, qs } from '../../api.js';
import { ChartTip, COLORS, Delta, ErrorBox, fmtDate, LABELS, Loading, num, SimBadge, Swatch } from '../../ui.jsx';
import { axis, downloadCsv, downloadJson, fmtParams, ResultView, signed, TYPE_LABEL } from './parts.jsx';

export default function Scenarios({ tick, onChanged, me }) {
  const [page, setPage] = useState(1);
  const [data, setData] = useState(null);
  const [picked, setPicked] = useState([]);
  const [cmp, setCmp] = useState(null);
  const [open, setOpen] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(null);

  const cmpAbort = useRef(null);
  const load = (signal) => api('/digital-twin/scenarios' + qs({ page, page_size: 10 }), { signal }).then(setData).catch((e) => { if (e?.name !== 'AbortError') setError(e); });
  useEffect(() => {
    const ctrl = new AbortController();
    load(ctrl.signal);
    return () => ctrl.abort();
  }, [page, tick]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => cmpAbort.current?.abort(), []);

  const toggle = (id) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : p.length < 6 ? [...p, id] : p));
  const compare = () => {
    cmpAbort.current?.abort();
    const ctrl = new AbortController();
    cmpAbort.current = ctrl;
    setError(null);
    api('/digital-twin/scenarios/compare' + qs({ ids: picked.join(',') }), { signal: ctrl.signal }).then(setCmp).catch((e) => { if (e?.name !== 'AbortError') setError(e); });
  };
  const act = async (id, fn) => { setBusy(id); setError(null); try { await fn(); await load(); onChanged(); } catch (e) { setError(e); } finally { setBusy(null); } };
  const rerun = (s) => act(s.scenario_id, () => api(`/digital-twin/scenarios/${s.scenario_id}/rerun`, { method: 'POST' }));
  const remove = (s) => window.confirm(`Supprimer le scénario #${s.scenario_id} ? Les données observées ne sont pas touchées.`)
    && act(s.scenario_id, async () => { await api(`/digital-twin/scenarios/${s.scenario_id}`, { method: 'DELETE' }); setPicked((p) => p.filter((x) => x !== s.scenario_id)); setCmp(null); setOpen(null); });

  const items = data?.items || [];
  const totalPages = data?.total ? Math.max(1, Math.ceil(data.total / (data.page_size || 10))) : 1;
  const chart = cmp?.scenarios.map((s) => ({ name: `#${s.scenario_id} ${s.name}`.slice(0, 28), ...s.simulated.shares }));

  return (
    <>
      <div className="card simulated">
        <h2>Scénarios enregistrés <SimBadge /></h2>
        <ErrorBox error={error} />
        {!data ? <Loading /> : items.length === 0 ? <p className="empty">Aucun scénario enregistré pour l'instant.</p> : (
          <div className="scroll">
            <table>
              <thead><tr><th scope="col"><span className="sr">Comparer</span></th><th scope="col">#</th><th scope="col">Nom</th><th scope="col">Type</th><th scope="col">Écarts (pp)</th><th scope="col">Auteur</th><th scope="col">Date</th><th scope="col">Actions</th></tr></thead>
              <tbody>{items.map((s) => (
                <Fragment key={s.scenario_id}>
                  <tr>
                    <td><input type="checkbox" aria-label={`Comparer le scénario ${s.scenario_id}`} checked={picked.includes(s.scenario_id)} onChange={() => toggle(s.scenario_id)} /></td>
                    <td>{s.scenario_id}</td><td>{s.name}<span className="cell-share">{fmtParams(s.params)}</span></td><td>{TYPE_LABEL[s.params?.type] || s.params?.type}</td>
                    <td><span className="chips">{LABELS.map((l) => <span key={l} className="nowrap"><Swatch label={l} />{l} <Delta v={s.delta_pp[l]} /></span>)}</span></td>
                    <td>{s.author}</td><td className="nowrap">{fmtDate(s.created_at)}</td>
                    <td className="nowrap actions">
                      <button type="button" onClick={() => setOpen(open === s.scenario_id ? null : s.scenario_id)} aria-expanded={open === s.scenario_id}>{open === s.scenario_id ? 'Masquer' : 'Détail'}</button>{' '}
                      <button type="button" disabled={busy === s.scenario_id} onClick={() => rerun(s)} title="Appliquer la même hypothèse aux données d'aujourd'hui">Rejouer</button>{' '}
                      {(me?.isAdmin || me?.username === s.author) && <button type="button" disabled={busy === s.scenario_id} onClick={() => remove(s)}>Supprimer</button>}
                    </td>
                  </tr>
                  {open === s.scenario_id && <tr><td colSpan={8} className="expand"><ResultView result={s} /></td></tr>}
                </Fragment>
              ))}</tbody>
            </table>
          </div>
        )}
        <div className="pager">
          <button type="button" disabled={page <= 1} onClick={() => setPage(page - 1)}>Précédent</button>
          <span>Page {page} / {totalPages}</span>
          <button type="button" disabled={page >= totalPages} onClick={() => setPage(page + 1)}>Suivant</button>
          <button type="button" disabled={picked.length < 2} onClick={compare}>Comparer la sélection ({picked.length})</button>
        </div>
        <p className="muted">Cochez 2 à 6 scénarios pour les comparer. « Rejouer » applique la même hypothèse aux données observées d'aujourd'hui et crée un nouveau scénario.</p>
      </div>
      {cmp && (
        <div className="card simulated">
          <h2>Comparaison de scénarios <SimBadge /></h2>
          <div className="row">
            <button type="button" onClick={() => downloadCsv(
              ['scenario_id', 'name', 'type', 'author', 'observed_total', 'simulated_total', 'simulated_index', 'index_delta', ...LABELS.flatMap((l) => [`${l}_sim_pct`, `${l}_delta_pp`])],
              cmp.scenarios.map((s) => [s.scenario_id, s.name, s.params?.type, s.author, s.observed.total, s.simulated.total, s.simulated.index, s.details?.index_delta, ...LABELS.flatMap((l) => [s.simulated.shares[l], s.delta_pp[l]])]),
              'digital-twin-scenarios-compare.csv',
            )}>Exporter CSV</button>
            <button type="button" onClick={() => downloadJson(cmp, 'digital-twin-scenarios-compare.json')}>Exporter JSON</button>
          </div>
          <figure>
            <figcaption>Parts simulées (%) de chaque scénario</figcaption>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={chart} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke="#eef0f5" /><XAxis dataKey="name" {...axis} /><YAxis unit=" %" {...axis} /><Tooltip content={<ChartTip percent />} /><Legend iconType="circle" />
                {LABELS.map((l) => <Bar key={l} dataKey={l} fill={COLORS[l]} />)}
              </BarChart>
            </ResponsiveContainer>
          </figure>
          <div className="scroll">
            <table>
              <thead><tr><th scope="col">Scénario</th><th scope="col" className="r">Avis simulés</th><th scope="col" className="r">Indice</th>{LABELS.map((l) => <th key={l} scope="col" className="r"><Swatch label={l} />Δ {l}</th>)}</tr></thead>
              <tbody>{cmp.scenarios.map((s) => (
                <tr key={s.scenario_id}><th scope="row">#{s.scenario_id} {s.name}</th><td className="r">{num(s.simulated.total)}</td>
                  <td className="r">{signed(s.simulated.index)} <Delta v={s.details?.index_delta} /></td>
                  {LABELS.map((l) => <td key={l} className="r"><Delta v={s.delta_pp[l]} /></td>)}</tr>
              ))}</tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}
