import { useState } from 'react';
import { api, qs } from '../api.js';
import { ErrorBox, Label, ModelSelect, useModels, PageHeader } from '../ui.jsx';

const MAX = 5 * 1024 * 1024;

export default function ImportCsv() {
  const [file, setFile] = useState(null);
  const [drag, setDrag] = useState(false);
  const [res, setRes] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const models = useModels();
  const [model, setModel] = useState('');

  const pick = (f) => {
    setRes(null); setError(null);
    if (!f) return setFile(null);
    if (f.size > MAX) { setFile(null); return setError(new Error(`Fichier trop volumineux (${(f.size / 1048576).toFixed(1)} Mo) : maximum 5 Mo.`)); }
    setFile(f);
  };

  const submit = async (e) => {
    e.preventDefault(); if (!file) return;
    setBusy(true); setError(null); setRes(null);
    const form = new FormData(); form.append('file', file);
    try { setRes(await api(`/sentiment/batch${qs({ model_version: model })}`, { method: 'POST', form })); } catch (err) { setError(err); }
    setBusy(false);
  };

  return (
    <section>
      <PageHeader title="Import CSV" subtitle="Classez un fichier CSV d'avis en une fois (5 Mo, 10 000 lignes max)." />
      <p className="muted">CSV UTF-8, séparateur virgule, en-tête obligatoire avec la colonne <code>text</code> ; colonnes optionnelles <code>id</code>, <code>date</code> (AAAA-MM-JJ), <code>source</code>, <code>product</code>. Maximum 5 Mo et 10 000 lignes.</p>
      <form onSubmit={submit} className="card">
        <label
          className={`drop${drag ? ' over' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]); }}
        >
          Déposez un fichier CSV ici ou cliquez pour choisir
          <input type="file" accept=".csv,text/csv" onChange={(e) => pick(e.target.files[0])} />
          {file && <span><strong>{file.name}</strong> ({(file.size / 1024).toFixed(1)} Ko)</span>}
        </label>
        <ModelSelect info={models} value={model} onChange={setModel} />
        <button type="submit" disabled={!file || busy}>{busy ? 'Import en cours…' : 'Importer'}</button>
      </form>
      <ErrorBox error={error} />
      {res && (
        <>
          <div className="kpis" aria-live="polite">
            <div className="kpi"><span>Lignes</span><strong>{res.total_rows}</strong></div>
            <div className="kpi"><span>Valides</span><strong>{res.valid_rows}</strong></div>
            <div className="kpi"><span>Invalides</span><strong>{res.invalid_rows}</strong></div>
            <div className="kpi"><span>Durée</span><strong>{res.duration_ms} ms</strong></div>
          </div>
          <p className="muted">Job {res.job_id} · modèle {res.model_version}</p>
          {res.errors.length > 0 && (
            <>
              <h2>Lignes invalides ({res.errors.length})</h2>
              <table><thead><tr><th scope="col">Ligne</th><th scope="col">Champ</th><th scope="col">Message</th></tr></thead>
                <tbody>{res.errors.map((e, i) => <tr key={i}><td>{e.line}</td><td>{e.field}</td><td>{e.message}</td></tr>)}</tbody></table>
            </>
          )}
          <h2>Résultats ({res.results.length})</h2>
          <div className="scroll">
            <table><thead><tr><th scope="col">Ligne</th><th scope="col">Id</th><th scope="col">Classe</th><th scope="col">Confiance</th></tr></thead>
              <tbody>{res.results.slice(0, 1000).map((r) => (
                <tr key={r.line}><td>{r.line}</td><td>{r.id ?? '—'}</td><td><Label value={r.label} /></td>
                  <td>{(r.confidence * 100).toFixed(1)} %{r.low_confidence && ' ⚠ faible'}</td></tr>
              ))}</tbody></table>
          </div>
          {res.results.length > 1000 && <p className="muted">1 000 premiers résultats affichés ; tous sont consultables dans l'Historique.</p>}
        </>
      )}
    </section>
  );
}
