import { useState } from 'react';
import { useAuth } from '../main.jsx';
import { ErrorBox } from '../ui.jsx';

export default function Login() {
  const { login } = useAuth();
  const [f, setF] = useState({ username: '', password: '' });
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const submit = async (e) => {
    e.preventDefault(); setBusy(true); setError(null);
    try { await login(f.username, f.password); } catch (err) { setError(err); setBusy(false); }
  };
  return (
    <main id="main" className="login">
      <div className="login-art">
        <span className="brand"><span className="brand-mark" aria-hidden="true">A</span>Avis clients</span>
        <p className="login-pitch">Le sentiment de vos clients, classé et suivi au jour le jour.</p>
        <ul><li>3 modèles comparables</li><li>Statistiques et jumeau numérique</li><li>Import CSV jusqu'à 10 000 avis</li></ul>
      </div>
      <div className="login-side">
      <form onSubmit={submit} className="card">
        <h1>Connexion</h1>
        <label>Identifiant<input autoComplete="username" required value={f.username} onChange={(e) => setF({ ...f, username: e.target.value })} /></label>
        <label>Mot de passe<input type="password" autoComplete="current-password" required value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} /></label>
        <ErrorBox error={error} />
        <button type="submit" disabled={busy}>{busy ? 'Connexion…' : 'Se connecter'}</button>
      </form>
      </div>
    </main>
  );
}
