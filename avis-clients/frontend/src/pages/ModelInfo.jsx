import { useEffect, useState } from 'react';
import { Bar, BarChart, LabelList, ResponsiveContainer, XAxis, YAxis } from 'recharts';
import { api } from '../api.js';
import { ErrorBox, fmtDate, Loading, num, PageHeader, Kpi, Label, LABELS, COLORS } from '../ui.jsx';

const dec = (v, d = 4) => (v == null ? '—' : typeof v === 'number' ? v.toLocaleString('fr-FR', { maximumFractionDigits: d }) : v);
const batchMs = (inf) => inf?.batch_1000_ms ?? (inf?.ms_per_review_batch != null ? inf.ms_per_review_batch * 1000 : null);

// metrics.json shape is owned by the AI engineer: render scalars, nested objects as tables, and a confusion matrix if found.
function findMatrix(m) {
  const cm = m?.confusion_matrix ?? m?.test?.confusion_matrix;
  if (!cm) return null;
  if (Array.isArray(cm)) return { labels: m.labels || [], matrix: cm };
  return { labels: cm.labels || [], matrix: cm.matrix || cm.values || [] };
}

const KNOWN = ['model_version', 'classifier', 'n_test', 'accuracy', 'macro_f1', 'per_class', 'per_language_macro_f1', 'inference', 'device', 'leakage_removed', 'split_sizes', 'confusion_matrix', 'labels'];
const isObj = (v) => v && typeof v === 'object' && !Array.isArray(v);
const LEAK = { val_in_train: 'validation ∩ train', test_in_train: 'test ∩ train', val_in_test: 'validation ∩ test' };

function Tile({ label, value, hint, strong }) {
  return <div className={`stat${strong ? ' stat-main' : ''}`}><span>{label}</span><strong>{value}</strong>{hint && <small>{hint}</small>}</div>;
}

function Metrics({ m, version }) {
  const pc = isObj(m.per_class) ? m.per_class : {};
  const langs = isObj(m.per_language_macro_f1)
    ? Object.entries(m.per_language_macro_f1).map(([k, v]) => ({ lang: k, f1: isObj(v) ? v.macro_f1 : v, n: isObj(v) ? v.n : null }))
      .filter((d) => typeof d.f1 === 'number').sort((a, b) => b.f1 - a.f1)
    : [];
  const inf = isObj(m.inference) ? m.inference : {};
  const split = isObj(m.split_sizes) ? m.split_sizes : null;
  const leak = isObj(m.leakage_removed) ? m.leakage_removed : null;
  const rest = Object.fromEntries(Object.entries(m).filter(([k]) => !KNOWN.includes(k)).concat(
    Object.entries(inf).filter(([k]) => !['single_median_ms', 'batch_1000_ms'].includes(k)).map(([k, v]) => [`inference.${k}`, v])));
  return (
    <div className="card">
      <h2>Métriques — {version}</h2>
      <div className="stats">
        <Tile strong label="F1 macro (métrique principale)" value={dec(m.macro_f1)} />
        <Tile label="Accuracy" value={dec(m.accuracy)} />
        <Tile label="Avis de test" value={num(m.n_test)} />
        <Tile label="Matériel" value={m.device ?? '—'} />
      </div>
      <div className="metrics-grid">
        {Object.keys(pc).length > 0 && (
          <section className="mcard"><h3>Par classe</h3>
            {LABELS.filter((l) => pc[l]).map((l) => (
              <div key={l} className="pc-block">
                <div className="pc-head"><Label value={l} /><span className="muted">{num(pc[l].support)} avis</span></div>
                {[['precision', 'Précision'], ['recall', 'Rappel'], ['f1', 'F1']].map(([k, t]) => (
                  <div key={k} className="hbar"><span>{t}</span><span className="mini"><span style={{ width: `${(pc[l][k] || 0) * 100}%`, background: COLORS[l] }} /></span><span className="num">{dec(pc[l][k], 3)}</span></div>
                ))}
              </div>
            ))}
          </section>
        )}
        {langs.length > 0 && (
          <section className="mcard"><h3>F1 macro par langue</h3>
            <ResponsiveContainer width="100%" height={Math.max(160, langs.length * 38)}>
              <BarChart data={langs} layout="vertical" margin={{ top: 0, right: 48, left: 0, bottom: 0 }}>
                <XAxis type="number" domain={[0, 1]} hide />
                <YAxis type="category" dataKey="lang" width={110} tickLine={false} axisLine={false} tick={{ fontSize: 12, fill: '#475569' }} />
                <Bar dataKey="f1" fill="#6366f1" radius={[0, 6, 6, 0]} barSize={16} isAnimationActive={false}>
                  <LabelList dataKey="f1" position="right" formatter={(v) => dec(v, 3)} style={{ fontSize: 12, fill: '#0f172a' }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <table className="lang-table"><caption className="muted">Valeurs et nombre d'avis par langue</caption>
              <thead><tr><th scope="col">Langue</th><th scope="col" className="r">F1 macro</th><th scope="col" className="r">n</th></tr></thead>
              <tbody>{langs.map((d) => <tr key={d.lang}><th scope="row">{d.lang}{d.n != null && d.n < 100 && ' ⚠'}</th><td className="r">{dec(d.f1, 3)}</td><td className="r">{num(d.n)}</td></tr>)}</tbody>
            </table>
            <p className="muted">⚠ Les groupes de moins de 100 avis (n &lt; 100) donnent un score peu fiable.</p>
          </section>
        )}
        {(inf.single_median_ms != null || batchMs(inf) != null) && (
          <section className="mcard"><h3>Inférence</h3>
            <div className="stats stats-2">
              <Tile label="1 avis (médiane)" value={`${dec(inf.single_median_ms, 1)} ms`} />
              <Tile label="Lot de 1 000 avis" value={`${dec(batchMs(inf), 1)} ms`} hint={inf.batch_1000_ms == null && inf.ms_per_review_batch != null ? 'estimé depuis ms_per_review_batch' : undefined} />
            </div>
          </section>
        )}
        {(split || leak) && (
          <section className="mcard"><h3>Données</h3>
            {split && <div className="stats stats-3">
              {[['train', 'Entraînement'], ['val', 'Validation'], ['test', 'Test']].map(([k, t]) => <Tile key={k} label={t} value={num(split[k])} />)}
            </div>}
            {leak && <>
              <p className="muted">Fuite supprimée : avis en double entre deux jeux, retirés pour que le test reste inédit.</p>
              <div className="stats stats-3">{Object.entries(leak).map(([k, v]) => <Tile key={k} label={LEAK[k] || k} value={num(v)} />)}</div>
            </>}
          </section>
        )}
      </div>
      {Object.keys(rest).length > 0 && (
        <details className="data"><summary>Données brutes</summary><pre className="raw">{JSON.stringify(rest, null, 2)}</pre></details>
      )}
    </div>
  );
}

export default function ModelInfo() {
  const [info, setInfo] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { api('/models/info').then(setInfo).catch(setError); }, []);
  const [sel, setSel] = useState('');
  const versions = info?.versions || [];
  const shown = versions.find((v) => v.version === (sel || info?.active_version));
  const metrics = shown?.metrics || info?.metrics;
  const cm = info && findMatrix(metrics);
  const labels = cm?.labels?.length ? cm.labels : info?.labels || [];
  const best = Math.max(...versions.map((v) => v.metrics?.macro_f1 ?? -1));
  const rowSum = (r) => r.reduce((a, b) => a + b, 0);

  return (
    <section>
      <PageHeader title="Modèle" subtitle="Performances des versions de modèle sur le même jeu de test." />
      <ErrorBox error={error} />
      {!info && !error && <Loading />}
      {info && (
        <>
          <div className="kpis">
            <Kpi label="Version active" value={info.active_version} />
            <Kpi label="État" value={info.loaded ? '✔ Chargé' : '✖ Non chargé'} />
            <Kpi label="Entraîné le" value={fmtDate(info.trained_at)} />
            <Kpi label="Classes" value={(info.labels || []).join(', ')} />
          </div>
          {!info.loaded && <p className="warn" role="status">Le modèle n'est pas chargé : la classification renverra « service NLP indisponible » (503).</p>}
          {versions.length > 0 && (
            <div className="card">
              <h2>Comparaison des modèles (même jeu de test)</h2>
              <p className="muted">F1 macro = métrique principale · temps mesurés lors de l'évaluation</p>
              <div className="model-cards">{versions.map((v) => {
                const m = v.metrics || {}; const pc = m.per_class || {}; const inf = m.inference || {};
                const top = m.macro_f1 != null && m.macro_f1 === best;
                return (
                  <article key={v.version} className={`model-card${top ? ' best' : ''}${(sel || info.active_version) === v.version ? ' selected' : ''}`} aria-label={`Modèle ${v.version}`}>
                    <header>
                      <h3>{v.version}</h3>
                      <span className="mc-tags">{top && <span className="tag tag-best">★ Meilleur F1</span>}{v.active && <span className="tag">par défaut</span>}</span>
                    </header>
                    <p className="muted">{v.classifier} · {v.loaded ? '✔ chargé' : '✖ indisponible'}</p>
                    <div className="mc-f1"><span>F1 macro</span><strong>{dec(m.macro_f1)}</strong></div>
                    <div className="meter" role="meter" aria-label={`F1 macro ${v.version}`} aria-valuemin={0} aria-valuemax={1} aria-valuenow={m.macro_f1 ?? 0}><span style={{ width: `${(m.macro_f1 || 0) * 100}%` }} /></div>
                    <dl className="mc-stats">
                      <div><dt>Accuracy</dt><dd>{dec(m.accuracy)}</dd></div>
                      <div><dt>1 avis</dt><dd>{dec(inf.single_median_ms, 1)} ms</dd></div>
                      <div><dt>1 000 avis</dt><dd>{dec(batchMs(inf), 1)} ms</dd></div>
                    </dl>
                    <dl className="mc-classes">{LABELS.map((l) => (
                      <div key={l}><dt><Label value={l} /></dt><dd><span className="mini"><span style={{ width: `${(pc[l]?.f1 || 0) * 100}%`, background: COLORS[l] }} /></span><span>{dec(pc[l]?.f1, 3)}</span></dd></div>
                    ))}</dl>
                  </article>
                );
              })}</div>
              <label>Détails du modèle
                <select value={sel || info.active_version || ''} onChange={(e) => setSel(e.target.value)}>
                  {versions.map((v) => <option key={v.version} value={v.version}>{v.version}</option>)}
                </select>
              </label>
            </div>
          )}
          {cm && (
            <div className="card">
              <h2>Matrice de confusion — {shown?.version || info.active_version}</h2>
              <div className="scroll"><table className="cm">
                <caption>Lignes : classe réelle · colonnes : classe prédite · teinte = part de la ligne</caption>
                <thead><tr><th scope="col">Réel \ Prédit</th>{labels.map((l) => <th key={l} scope="col" className="r">{l}</th>)}</tr></thead>
                <tbody>{cm.matrix.map((row, i) => (
                  <tr key={i}><th scope="row">{labels[i]}</th>{row.map((c, j) => { const sh = rowSum(row) ? c / rowSum(row) : 0; return <td key={j} className={i === j ? 'diag' : ''} style={{ background: `rgba(79,70,229,${(0.06 + sh * 0.8).toFixed(3)})`, color: sh > 0.5 ? '#fff' : undefined }}>{num(c)}<span className="cell-share" style={sh > 0.5 ? { color: '#e8eef7' } : undefined}>{(sh * 100).toLocaleString('fr-FR', { maximumFractionDigits: 1 })} %</span></td>; })}</tr>
                ))}</tbody>
              </table></div>
            </div>
          )}
          <Metrics m={metrics || {}} version={shown?.version || info.active_version} />
        </>
      )}
    </section>
  );
}
