import { useState } from 'react';
import { api, qs } from '../api.js';
import { ErrorBox, fmtDate, Label, LABELS, ModelSelect, ScoreBars, useModels, PageHeader } from '../ui.jsx';

const pct = (v) => `${(v * 100).toFixed(1)} %`;

export default function Classify() {
  const [f, setF] = useState({ text: '', source: '', product: '' });
  const [res, setRes] = useState(null);
  const [cmp, setCmp] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState('');
  const [fb, setFb] = useState(null);
  const models = useModels();
  const [model, setModel] = useState('');

  const submit = async (e) => {
    e.preventDefault(); setBusy('predict'); setError(null); setRes(null); setCmp(null); setFb(null);
    const body = { text: f.text };
    if (f.source.trim()) body.source = f.source.trim();
    if (f.product.trim()) body.product = f.product.trim();
    try { setRes(await api(`/sentiment/predict${qs({ model_version: model })}`, { method: 'POST', body })); } catch (err) { setError(err); }
    setBusy('');
  };

  const correct = async (label) => {
    setError(null);
    try { setFb(await api('/sentiment/feedback', { method: 'POST', body: { review_id: res.id, label } })); } catch (err) { setError(err); }
  };

  const compare = async () => {
    setBusy('compare'); setError(null); setRes(null); setCmp(null);
    try { setCmp(await api('/sentiment/compare', { method: 'POST', body: { text: f.text } })); } catch (err) { setError(err); }
    setBusy('');
  };

  return (
    <section>
      <PageHeader title="Classer un avis" subtitle="Analysez le sentiment d'un avis ou comparez les trois modèles." />
      <form onSubmit={submit} className="card">
        <label>Texte de l'avis<textarea required maxLength={5000} rows={5} value={f.text} onChange={(e) => setF({ ...f, text: e.target.value })} /></label>
        <div className="row">
          <label>Source (optionnel)<input maxLength={100} value={f.source} onChange={(e) => setF({ ...f, source: e.target.value })} /></label>
          <label>Produit (optionnel)<input maxLength={100} value={f.product} onChange={(e) => setF({ ...f, product: e.target.value })} /></label>
          <ModelSelect info={models} value={model} onChange={setModel} />
        </div>
        <div className="row">
          <button type="submit" disabled={!!busy || !f.text.trim()}>{busy === 'predict' ? 'Classification…' : 'Classer'}</button>
          <button type="button" onClick={compare} disabled={!!busy || !f.text.trim()}>
            {busy === 'compare' ? 'Comparaison…' : 'Comparer tous les modèles'}
          </button>
        </div>
        <p className="muted">« Classer » enregistre l'avis (historique, statistiques, jumeau). « Comparer » interroge tous les modèles sans rien enregistrer.</p>
      </form>
      <ErrorBox error={error} />
      {res && (
        <div className="card" aria-live="polite">
          <h2>Résultat : <Label value={res.label} /></h2>
          <ScoreBars scores={res.scores} />
          <p>Confiance : <strong>{pct(res.confidence)}</strong></p>
          {res.low_confidence && <p className="warn" role="status">⚠ Confiance faible (&lt; 55 %) : à vérifier manuellement.</p>}
          <div className="row" role="group" aria-label="Corriger la classe">
            <span className="muted">Ce n'est pas la bonne classe ? Corrigez :</span>
            {LABELS.filter((l) => l !== res.label).map((l) => <button key={l} type="button" className="secondary" onClick={() => correct(l)}>{l}</button>)}
          </div>
          {fb && <p role="status">✔ Correction enregistrée : <Label value={fb.corrected_label} />. Elle servira au prochain réentraînement et aux statistiques de désaccord.</p>}
          <p className="muted">Modèle {res.model_version} · {fmtDate(res.predicted_at)} · {res.inference_ms?.toFixed?.(1) ?? res.inference_ms} ms</p>
        </div>
      )}
      {cmp && (
        <div className="card" aria-live="polite">
          <h2>Comparaison des modèles</h2>
          <p role="status" className={cmp.agreement ? '' : 'warn'}>
            {cmp.agreement ? '✔ Tous les modèles disponibles donnent la même classe.' : '⚠ Les modèles ne sont pas d\'accord sur cet avis.'}
          </p>
          <div className="scroll"><table>
            <caption>Même avis passé à tous les modèles disponibles · rien n'est enregistré dans l'historique</caption>
            <thead><tr>
              <th scope="col">Modèle</th><th scope="col">Classe</th><th scope="col">Scores</th>
              <th scope="col">Confiance</th><th scope="col">Temps</th><th scope="col">F1 macro (test)</th>
            </tr></thead>
            <tbody>{cmp.results.map((r) => (
              <tr key={r.model_version}>
                <th scope="row">{r.model_version}<br /><span className="muted">{r.classifier}</span></th>
                {r.error ? <td colSpan={4} className="warn">{r.error}</td> : (
                  <>
                    <td><Label value={r.label} />{r.low_confidence && <span className="warn"> ⚠ faible</span>}</td>
                    <td style={{ minWidth: 220 }}><ScoreBars scores={r.scores} /></td>
                    <td>{pct(r.confidence)}</td>
                    <td>{r.inference_ms?.toFixed?.(1)} ms</td>
                  </>
                )}
                <td>{r.test_macro_f1 ?? '—'}</td>
              </tr>
            ))}</tbody>
          </table></div>
        </div>
      )}
    </section>
  );
}
