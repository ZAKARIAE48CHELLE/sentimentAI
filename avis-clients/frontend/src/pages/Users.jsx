import { useEffect, useState } from 'react';
import { api } from '../api.js';
import { ErrorBox, fmtDate, PageHeader } from '../ui.jsx';

export default function Users() {
  const [users, setUsers] = useState([]);
  const [f, setF] = useState({ username: '', password: '', role: 'analyst' });
  const [error, setError] = useState(null);
  const [msg, setMsg] = useState('');

  const load = () => api('/admin/users').then((r) => setUsers(Array.isArray(r) ? r : r.items || [])).catch(setError);
  useEffect(() => { load(); }, []);

  const create = async (e) => {
    e.preventDefault(); setError(null); setMsg('');
    try { await api('/admin/users', { method: 'POST', body: f }); setMsg(`Utilisateur « ${f.username} » créé.`); setF({ username: '', password: '', role: 'analyst' }); load(); } catch (err) { setError(err); }
  };
  const toggle = async (u) => {
    setError(null);
    try { await api(`/admin/users/${u.id}`, { method: 'PATCH', body: { is_active: !u.is_active } }); load(); } catch (err) { setError(err); }
  };

  return (
    <section>
      <PageHeader title="Utilisateurs" subtitle="Comptes et rôles des personnes qui utilisent l'outil." />
      <form className="card filters" onSubmit={create}>
        <label>Identifiant<input required value={f.username} onChange={(e) => setF({ ...f, username: e.target.value })} /></label>
        <label>Mot de passe (8 car. min.)<input type="password" minLength={8} required autoComplete="new-password" value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} /></label>
        <label>Rôle<select value={f.role} onChange={(e) => setF({ ...f, role: e.target.value })}><option value="analyst">analyste</option><option value="admin">administrateur</option></select></label>
        <button type="submit">Créer</button>
      </form>
      {msg && <p role="status" className="ok">{msg}</p>}
      <ErrorBox error={error} />
      <table>
        <thead><tr><th scope="col">Id</th><th scope="col">Identifiant</th><th scope="col">Rôle</th><th scope="col">Statut</th><th scope="col">Créé le</th><th scope="col">Action</th></tr></thead>
        <tbody>{users.map((u) => (
          <tr key={u.id}><td>{u.id}</td><td>{u.username}</td><td>{u.role}</td><td>{u.is_active === false ? '✖ inactif' : '✔ actif'}</td><td>{fmtDate(u.created_at)}</td>
            <td><button onClick={() => toggle(u)}>{u.is_active === false ? 'Réactiver' : 'Désactiver'}</button></td></tr>
        ))}</tbody>
      </table>
    </section>
  );
}
