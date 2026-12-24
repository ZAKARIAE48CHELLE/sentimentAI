import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Label, ChartTip, COLORS, Delta, fmtDate, HatchDefs, LABELS, num, pct, SimBadge, Swatch, ObsBadge } from '../../ui.jsx';

export const axis = { tick: { fontSize: 12, fill: '#64748b' }, tickLine: false, axisLine: false };
export const fmtParams = (p) => Object.entries(p || {}).filter(([k, v]) => v != null && v !== '' && k !== 'name' && k !== 'type').map(([k, v]) => `${k}=${v}`).join(', ');
export const signed = (v) => (v == null ? '—' : `${v > 0 ? '+' : v < 0 ? '−' : '±'}${Math.abs(v).toLocaleString('fr-FR', { maximumFractionDigits: 2 })}`);

export const TYPE_LABEL = {
  add_reviews: 'Ajouter des avis', shift_share: 'Déplacer une part', reach_target: 'Atteindre une cible', model_counterfactual: 'Autre modèle',
  inject_reviews: 'Avis injectés', monte_carlo: 'Monte-Carlo',
};

export function Warnings({ items }) {
  if (!items?.length) return null;
  return <ul className="warn-list" role="status">{items.map((w, i) => <li key={i}>{w}</li>)}</ul>;
}

const csvCell = (v) => {
  const s = v == null ? '' : String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

export function downloadJson(data, filename) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement('a'), { href: url, download: filename });
  document.body.appendChild(a); a.click(); a.remove();
  URL.revokeObjectURL(url);
}

export function downloadCsv(headers, rows, filename) {
  const lines = [headers.map(csvCell).join(','), ...rows.map((r) => r.map(csvCell).join(','))];
  const blob = new Blob(['\uFEFF' + lines.join('\n')], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement('a'), { href: url, download: filename });
  document.body.appendChild(a); a.click(); a.remove();
  URL.revokeObjectURL(url);
}

export function SharesTable({ caption, head, rows }) {
  return (
    <table>
      <caption>{caption}</caption>
      <thead><tr><th scope="col">{head}</th><th scope="col" className="r">Total</th><th scope="col" className="r">Indice</th>
        {LABELS.map((l) => <th key={l} scope="col" className="r"><Swatch label={l} />{l}</th>)}</tr></thead>
      <tbody>{rows.map(([k, v]) => (
        <tr key={k}><th scope="row" className="nowrap">{k}</th><td className="r">{num(v.total)}</td><td className="r">{signed(v.index)}</td>
          {LABELS.map((l) => <td key={l} className="r">{num(v.counts[l])}<span className="cell-share">{pct(v.shares[l])}</span></td>)}</tr>
      ))}</tbody>
    </table>
  );
}

function Transitions({ moves }) {
  return (
    <table>
      <caption>Changements de classe (ligne : modèle d'origine, colonne : autre modèle)</caption>
      <thead><tr><th scope="col" />{LABELS.map((l) => <th key={l} scope="col" className="r"><Swatch label={l} />{l}</th>)}</tr></thead>
      <tbody>{LABELS.map((a) => (
        <tr key={a}><th scope="row"><Swatch label={a} />{a}</th>{LABELS.map((b) => <td key={b} className={`r${a === b ? ' diag' : ''}`}>{num(moves[a][b])}</td>)}</tr>
      ))}</tbody>
    </table>
  );
}

function Details({ result }) {
  const d = result.details || {};
  const t = result.params?.type;
  if (t === 'reach_target') {
    return (
      <div className="detail-box">
        <p><strong>{num(d.required_reviews)} avis</strong> {d.direction === 'up' ? <>de classe <Label value={d.label} /> </> : 'd\'autres classes '}
          seraient nécessaires ({pct(d.required_pct_of_volume)} du volume actuel) pour passer de {pct(d.current_pct)} à {pct(d.target_pct)} de <Label value={d.label} />.</p>
        {d.required_reviews > 0 && <p className="muted">Ajout simulé : {LABELS.filter((l) => d.added?.[l] > 0).map((l) => `${num(d.added[l])} ${l}`).join(', ')}.</p>}
      </div>
    );
  }
  if (t === 'model_counterfactual') {
    return (
      <div className="detail-box">
        <p>Échantillon réel de <strong>{num(d.sample_size)}</strong> avis sur {num(d.population)} reclassés avec <strong>{d.model_version}</strong> ·
          accord avec les étiquettes enregistrées : <strong>{pct(d.agreement_pct)}</strong> · confiance moyenne {pct((d.avg_confidence ?? 0) * 100)}.</p>
        {d.transitions && <div className="scroll"><Transitions moves={d.transitions} /></div>}
        <p className="muted">{d.note}</p>
      </div>
    );
  }
  if (t === 'inject_reviews') {
    return (
      <div className="detail-box">
        <p><strong>{num(d.injected)}</strong> avis rédigés par vous, classés réellement par <strong>{d.model_version}</strong> ({d.inference_ms?.toFixed?.(0)} ms)
          {d.low_confidence_count > 0 && <> · <span className="warn">{d.low_confidence_count} à confiance faible</span></>}.</p>
        <div className="scroll"><table>
          <caption>Classement de chaque avis injecté</caption>
          <thead><tr><th scope="col">Avis</th><th scope="col">Classe</th><th scope="col" className="r">Confiance</th></tr></thead>
          <tbody>{d.items?.map((it, i) => (
            <tr key={i}><td>{it.text}</td><td><Label value={it.label} />{it.low_confidence && <span className="warn"> ⚠</span>}</td><td className="r">{pct(it.confidence * 100)}</td></tr>
          ))}</tbody>
        </table></div>
        <p className="muted">{d.note}</p>
      </div>
    );
  }
  if (t === 'monte_carlo') {
    const b = d.batch_share_p2_5_p50_p97_5 || {};
    return (
      <div className="detail-box">
        <p>{num(d.draws)} tirages aléatoires d'un lot de <strong>{num(d.batch_size)}</strong> avis{d.negative_boost !== 1 && <> (négatifs ×{d.negative_boost})</>}.
          Probabilité que le lot dépasse {d.threshold_pct} % de négatifs : <strong>{pct((d.prob_batch_negative_above_threshold ?? 0) * 100)}</strong> ·
          que l'ensemble les dépasse : <strong>{pct((d.prob_combined_negative_above_threshold ?? 0) * 100)}</strong>.</p>
        <table>
          <caption>Part du prochain lot : médiane et intervalle à 95 %</caption>
          <thead><tr><th scope="col">Classe</th><th scope="col" className="r">2,5 %</th><th scope="col" className="r">Médiane</th><th scope="col" className="r">97,5 %</th></tr></thead>
          <tbody>{LABELS.map((l) => b[l] && <tr key={l}><th scope="row"><Swatch label={l} />{l}</th><td className="r">{pct(b[l][0])}</td><td className="r">{pct(b[l][1])}</td><td className="r">{pct(b[l][2])}</td></tr>)}</tbody>
        </table>
        <p className="muted">{d.note}</p>
      </div>
    );
  }
  return null;
}

// Observed vs simulated side by side + detailed comparison; used right after a simulation and when expanding a saved scenario.
export function ResultView({ result }) {
  const compare = LABELS.map((l) => ({ label: l, observe: result.observed.shares[l], simule: result.simulated.shares[l] }));
  return (
    <>
      <div className="vs" aria-live="polite">
        {[['observed', 'Observé', false], ['simulated', 'Simulé', true]].map(([k, title, isSim]) => (
          <div key={k} className={`card vs-card${isSim ? ' simulated' : ''}`}>
            <h2>{title} {isSim ? <SimBadge /> : <ObsBadge />}</h2>
            <p className="vs-total"><strong>{num(result[k].total)}</strong> avis · indice {signed(result[k].index)}</p>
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
      <div className="card simulated">
        <h2>Comparaison détaillée <SimBadge /></h2>
        <p className="muted">Scénario #{result.scenario_id} {result.name && `« ${result.name} »`} · {TYPE_LABEL[result.params?.type]} · {fmtParams(result.params) || 'tout le périmètre'} · {result.author} · {fmtDate(result.created_at)}</p>
        <Details result={result} />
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
              <tr><th scope="row">Indice de satisfaction</th><td className="r">{signed(result.observed.index)}</td><td className="sim-col r">{signed(result.simulated.index)}</td>
                <td className="r"><Delta v={result.details?.index_delta} /></td></tr>
              <tr><th scope="row">Total</th><td className="r">{num(result.observed.total)}</td><td className="sim-col r">{num(result.simulated.total)}</td><td /></tr>
            </tbody>
          </table>
          <figure>
            <figcaption>Parts (%) — plein : observé, hachuré : simulé</figcaption>
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={compare}>
                <HatchDefs />
                <CartesianGrid vertical={false} stroke="#eef0f5" /><XAxis dataKey="label" {...axis} /><YAxis unit=" %" {...axis} /><Tooltip content={<ChartTip percent />} cursor={{ fill: 'rgba(99,102,241,.06)' }} /><Legend iconType="circle" />
                <Bar dataKey="observe" name="Observé" fill="#444">{compare.map((d) => <Cell key={d.label} fill={COLORS[d.label]} />)}</Bar>
                <Bar dataKey="simule" name="Simulé (hypothétique)" fill="url(#hatch-neutre)" stroke="#222" strokeDasharray="4 3">
                  {compare.map((d) => <Cell key={d.label} fill={`url(#hatch-${d.label})`} stroke={COLORS[d.label]} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </figure>
        </div>
      </div>
    </>
  );
}
