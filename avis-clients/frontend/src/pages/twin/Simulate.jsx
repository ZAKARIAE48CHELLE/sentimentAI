import { useState } from 'react';
import { api } from '../../api.js';
import { ErrorBox, LABELS, useModels } from '../../ui.jsx';
import { ResultView } from './parts.jsx';

const TYPES = [
  ['add_reviews', 'Ajouter des avis', "Que devient la répartition si N % d'avis d'une classe s'ajoutent ?"],
  ['shift_share', 'Déplacer une part', "Que devient-elle si X points de pourcentage passent d'une classe à une autre ?"],
  ['reach_target', 'Atteindre une cible', "Combien d'avis faudrait-il ajouter pour qu'une classe atteigne X % ?"],
  ['model_counterfactual', 'Autre modèle', "Que serait la répartition si un autre modèle avait classé un échantillon réel ?"],
  ['inject_reviews', 'Avis injectés', "Que devient la répartition si ces avis (que vous écrivez) arrivaient ? Ils sont classés par le vrai modèle."],
  ['monte_carlo', 'Monte-Carlo', "Tirages aléatoires du prochain lot d'avis, avec l'incertitude de la répartition observée, pour estimer un risque."],
];

export default function Simulate({ scope, onCreated }) {
  const models = useModels();
  const [f, setF] = useState({ type: 'add_reviews', label: 'negatif', percent: 10, from_label: 'positif', to_label: 'negatif', points: 5, target_pct: 70, model_version: '', sample_size: 500, texts: '', batch_size: 500, draws: 2000, negative_boost: 1, threshold_pct: 50, name: '' });
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value });
  const versions = (models?.versions || []).filter((v) => v.loaded);
  const model = f.model_version || versions.find((v) => !v.active)?.version || versions[0]?.version || '';

  const submit = async (e) => {
    e.preventDefault(); setError(null); setResult(null); setBusy(true);
    const { date_from, date_to, source, product } = scope;
    const body = { type: f.type, ...(date_from && { date_from }), ...(date_to && { date_to }), ...(source && { source }), ...(product && { product }) };
    if (f.type === 'add_reviews') Object.assign(body, { label: f.label, percent: Number(f.percent) });
    if (f.type === 'shift_share') Object.assign(body, { from_label: f.from_label, to_label: f.to_label, points: Number(f.points) });
    if (f.type === 'reach_target') Object.assign(body, { label: f.label, target_pct: Number(f.target_pct) });
    if (f.type === 'model_counterfactual') Object.assign(body, { model_version: model, sample_size: Number(f.sample_size) });
    if (f.type === 'inject_reviews') Object.assign(body, { texts: f.texts.split('\n').map((t) => t.trim()).filter(Boolean), ...(f.model_version && { model_version: f.model_version }) });
    if (f.type === 'monte_carlo') Object.assign(body, { batch_size: Number(f.batch_size), draws: Number(f.draws), negative_boost: Number(f.negative_boost), threshold_pct: Number(f.threshold_pct) });
    if (f.name.trim()) body.name = f.name.trim();
    try { setResult(await api('/digital-twin/simulate', { method: 'POST', body })); onCreated(); } catch (err) { setError(err); } finally { setBusy(false); }
  };
  const labelSelect = (key, text) => <label>{text}<select value={f[key]} onChange={set(key)}>{LABELS.map((l) => <option key={l}>{l}</option>)}</select></label>;

  return (
    <>
      <form className="card" onSubmit={submit}>
        <h2>Nouvelle simulation</h2>
        <p className="muted">Le scénario porte sur le périmètre filtré en haut de page. Il est enregistré à part et ne modifie jamais les données observées.</p>
        <fieldset>
          <legend>Type de scénario</legend>
          {TYPES.map(([v, t]) => <label key={v} className="inline"><input type="radio" name="type" value={v} checked={f.type === v} onChange={set('type')} /> {t}</label>)}
        </fieldset>
        <p className="muted">{TYPES.find(([v]) => v === f.type)[2]}</p>
        <div className="row">
          {f.type === 'add_reviews' && <>{labelSelect('label', 'Classe ajoutée')}<label>Pourcentage du total (%)<input type="number" min="0.01" max="1000" step="0.01" required value={f.percent} onChange={set('percent')} /></label></>}
          {f.type === 'shift_share' && <>{labelSelect('from_label', 'De')}{labelSelect('to_label', 'Vers')}<label>Points de pourcentage<input type="number" min="0.01" max="100" step="0.01" required value={f.points} onChange={set('points')} /></label></>}
          {f.type === 'reach_target' && <>{labelSelect('label', 'Classe visée')}<label>Part cible (%)<input type="number" min="0.1" max="99.9" step="0.1" required value={f.target_pct} onChange={set('target_pct')} /></label></>}
          {f.type === 'model_counterfactual' && (
            <>
              <label>Autre modèle
                <select value={model} onChange={set('model_version')}>{versions.map((v) => <option key={v.version} value={v.version}>{v.version} — {v.classifier}{v.active ? ' (actif)' : ''}</option>)}</select>
              </label>
              <label>Taille de l'échantillon (30–2000)<input type="number" min="30" max="2000" step="10" required value={f.sample_size} onChange={set('sample_size')} /></label>
            </>
          )}
          {f.type === 'inject_reviews' && (
            <>
              <label className="wide">Un avis par ligne (max 200)<textarea required rows={5} maxLength={100000} value={f.texts} onChange={set('texts')} placeholder={'9lawi, service khayb\nLivraison rapide, merci bzaf'} /></label>
              <label>Modèle
                <select value={f.model_version} onChange={set('model_version')}><option value="">Modèle actif</option>{versions.map((v) => <option key={v.version} value={v.version}>{v.version}</option>)}</select>
              </label>
            </>
          )}
          {f.type === 'monte_carlo' && (
            <>
              <label>Taille du lot d'avis<input type="number" min="1" max="1000000" required value={f.batch_size} onChange={set('batch_size')} /></label>
              <label>Tirages (200–20000)<input type="number" min="200" max="20000" step="100" required value={f.draws} onChange={set('draws')} /></label>
              <label>Coefficient de négatifs (0,1–10)<input type="number" min="0.1" max="10" step="0.1" required value={f.negative_boost} onChange={set('negative_boost')} /></label>
              <label>Seuil de négatifs (%)<input type="number" min="0" max="100" step="1" required value={f.threshold_pct} onChange={set('threshold_pct')} /></label>
            </>
          )}
          <label>Nom (optionnel)<input maxLength={100} value={f.name} onChange={set('name')} /></label>
        </div>
        {f.type === 'model_counterfactual' && <p className="muted">Les avis de l'échantillon sont réellement reclassés par le modèle choisi : le modèle XLM-R peut prendre plusieurs dizaines de secondes.</p>}
        <button type="submit" disabled={busy || (f.type === 'model_counterfactual' && !model)}>{busy ? 'Calcul en cours…' : 'Simuler'}</button>
        <ErrorBox error={error} />
      </form>
      {result && <ResultView result={result} />}
    </>
  );
}
