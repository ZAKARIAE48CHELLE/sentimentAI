import { useState } from 'react';
import { useAuth } from '../main.jsx';
import { PageHeader } from '../ui.jsx';
import Alerts from './twin/Alerts.jsx';
import Overview from './twin/Overview.jsx';
import Scenarios from './twin/Scenarios.jsx';
import Simulate from './twin/Simulate.jsx';
import Trend from './twin/Trend.jsx';

const TABS = [['overview', "Vue d'ensemble"], ['trend', 'Tendance et projection'], ['alerts', 'Alertes'], ['simulate', 'Simulation'], ['scenarios', 'Scénarios']];
const EMPTY = { date_from: '', date_to: '', source: '', product: '', granularity: 'auto' };

export default function Twin() {
  const { user, isAdmin } = useAuth();
  const [form, setForm] = useState(EMPTY);
  const [scope, setScope] = useState(EMPTY);
  const [tab, setTab] = useState('overview');
  const [tick, setTick] = useState(0);   // bumps when data or scenarios change, so open tabs reload
  const bump = () => setTick((t) => t + 1);
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value });
  const applied = Object.fromEntries(Object.entries(scope).filter(([, v]) => v));

  return (
    <section>
      <PageHeader title="Jumeau numérique" subtitle="État observé des avis, tendance projetée, alertes et scénarios hypothétiques — toujours distingués visuellement." />
      <form className="card filters" onSubmit={(e) => { e.preventDefault(); setScope(form); }}>
        <label>Du<input type="date" value={form.date_from} onChange={set('date_from')} /></label>
        <label>Au<input type="date" value={form.date_to} onChange={set('date_to')} /></label>
        <label>Source<input value={form.source} onChange={set('source')} /></label>
        <label>Produit<input value={form.product} onChange={set('product')} /></label>
        <label>Granularité
          <select value={form.granularity} onChange={set('granularity')}>
            <option value="auto">Automatique</option><option value="day">Jour</option><option value="week">Semaine</option><option value="month">Mois</option>
          </select>
        </label>
        <button type="submit">Appliquer</button>
      </form>
      <div className="tabs" role="tablist" aria-label="Sections du jumeau numérique">
        {TABS.map(([id, label]) => (
          <button key={id} type="button" role="tab" id={`tab-${id}`} aria-selected={tab === id} aria-controls="twin-panel" className={tab === id ? 'on' : ''} onClick={() => setTab(id)}>{label}</button>
        ))}
      </div>
      <div id="twin-panel" role="tabpanel" aria-labelledby={`tab-${tab}`}>
        {tab === 'overview' && <Overview scope={applied} tick={tick} onRefreshed={bump} />}
        {tab === 'trend' && <Trend scope={applied} tick={tick} />}
        {tab === 'alerts' && <Alerts scope={applied} tick={tick} />}
        {tab === 'simulate' && <Simulate scope={applied} onCreated={bump} />}
        {tab === 'scenarios' && <Scenarios tick={tick} onChanged={bump} me={{ username: user.username, isAdmin }} />}
      </div>
    </section>
  );
}
