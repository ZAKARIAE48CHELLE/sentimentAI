import { useEffect, useState } from 'react';
import { api, download, qs } from '../api.js';
import { useAuth } from '../main.jsx';
import { ErrorBox, fmtDate, Label, LABELS, Loading, num, PageHeader } from '../ui.jsx';

const PAGE_SIZE = 20;

export default function History() {
  const { isAdmin } = useAuth();
  const [f, setF] = useState({ label: '', source: '', date_from: '', date_to: '', job_id: '', all: false });
  const [page, setPage] = useState(1);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  const params = () => ({ label: f.label, source: f.source, date_from: f.date_from, date_to: f.date_to, job_id: f.job_id, scope: f.all ? 'all' : 'mine' });
  const load = (p = page) => { setError(null); api('/history' + qs({ ...params(), page: p, page_size: PAGE_SIZE })).then(setData).catch(setError); };
  useEffect(() => { load(page); }, [page]); // eslint-disable-line react-hooks/exhaustive-deps

  const set = (k) => (e) => setF({ ...f, [k]: e.target.type === 'checkbox' ? e.target.checked : e.target.value });
  const apply = (e) => { e.preventDefault(); if (page === 1) load(1); else setPage(1); };
  const exportCsv = () => download('/history/export' + qs({ ...params(), format: 'csv' }), 'historique.csv').catch(setError);
  const pages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;

  return (
    <section>
      <PageHeader title="Historique" subtitle="Toutes les prédictions enregistrées, filtrables et exportables." />
      <form className="card filters" onSubmit={apply}>
        <label>Classe<select value={f.label} onChange={set('label')}><option value="">Toutes</option>{LABELS.map((l) => <option key={l}>{l}</option>)}</select></label>
        <label>Source<input value={f.source} onChange={set('source')} /></label>
        <label>Du<input type="date" value={f.date_from} onChange={set('date_from')} /></label>
        <label>Au<input type="date" value={f.date_to} onChange={set('date_to')} /></label>
        <label>Job<input value={f.job_id} onChange={set('job_id')} /></label>
        {isAdmin && <label className="inline"><input type="checkbox" checked={f.all} onChange={set('all')} /> Tous les utilisateurs</label>}
        <button type="submit">Appliquer</button>
        <button type="button" onClick={exportCsv}>Exporter CSV</button>
      </form>
      <ErrorBox error={error} />
      {!data && !error && <Loading />}
      {data && data.total === 0 && <p className="empty">Aucune prédiction ne correspond à ces filtres.</p>}
      {data && data.total > 0 && (
        <>
          <p className="muted" role="status">{num(data.total)} résultat{data.total > 1 ? 's' : ''} · {num((page - 1) * data.page_size + 1)}–{num(Math.min(page * data.page_size, data.total))} affichés</p>
          <div className="scroll">
            <table>
              <thead><tr>{['Date', 'Utilisateur', 'Texte', 'Source', 'Produit', 'Période', 'Classe', 'Confiance', 'Modèle'].map((h) => <th key={h} scope="col" className={h === 'Confiance' ? 'r' : ''}>{h}</th>)}</tr></thead>
              <tbody>{data.items.map((r) => (
                <tr key={r.id}>
                  <td className="nowrap">{fmtDate(r.predicted_at)}</td><td>{r.user}</td><td className="text-cell" title={r.text}>{r.text}</td>
                  <td>{r.source || '—'}</td><td>{r.product || '—'}</td><td className="nowrap">{r.period_date}</td><td><Label value={r.label} /></td>
                  <td className="r nowrap">{(r.confidence * 100).toLocaleString('fr-FR', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} %{r.low_confidence && <span className="cell-share">⚠ faible</span>}</td><td className="nowrap">{r.model_version}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
          <nav className="pager" aria-label="Pagination">
            <button disabled={page <= 1} onClick={() => setPage(page - 1)}>Précédent</button>
            <span>Page {num(page)} / {num(pages)}</span>
            <button disabled={page >= pages} onClick={() => setPage(page + 1)}>Suivant</button>
          </nav>
        </>
      )}
    </section>
  );
}
