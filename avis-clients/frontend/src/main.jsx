import React, { createContext, useContext, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Navigate, NavLink, Route, Routes, useNavigate } from 'react-router-dom';
import { api, getToken, setToken, setUnauthorizedHandler } from './api.js';
import './styles.css';
import Login from './pages/Login.jsx';
import Classify from './pages/Classify.jsx';
import ImportCsv from './pages/ImportCsv.jsx';
import Statistics from './pages/Statistics.jsx';
import Twin from './pages/Twin.jsx';
import History from './pages/History.jsx';
import ModelInfo from './pages/ModelInfo.jsx';
import Users from './pages/Users.jsx';

const AuthCtx = createContext(null);
export const useAuth = () => useContext(AuthCtx);

function App() {
  const [user, setUser] = useState(null);
  const [menu, setMenu] = useState(false);
  const [ready, setReady] = useState(!getToken());
  const navigate = useNavigate();

  const logout = () => { setToken(null); setUser(null); navigate('/login'); };
  useEffect(() => {
    setUnauthorizedHandler(() => { setUser(null); navigate('/login'); });
    if (getToken()) api('/auth/me').then(setUser).catch(() => setToken(null)).finally(() => setReady(true));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const login = async (username, password) => {
    const r = await api('/auth/login', { method: 'POST', body: { username, password } });
    setToken(r.access_token);
    setUser(await api('/auth/me'));
    navigate('/');
  };

  if (!ready) return <p className="center">Chargement…</p>;
  if (!user) return (
    <AuthCtx.Provider value={{ login }}>
      <Routes><Route path="*" element={<Login />} /></Routes>
    </AuthCtx.Provider>
  );

  const isAdmin = user.role === 'admin';
  const links = [['/', 'Classer un avis', 'M4 6h16M4 12h10M4 18h6'], ['/import', 'Import CSV', 'M12 15V3m-5 5 5-5 5 5M5 21h14'],
    ['/statistiques', 'Statistiques', 'M4 19h16M7 16V9m5 7V5m5 11v-4'], ['/jumeau', 'Jumeau numérique', 'M4 12a8 8 0 0 1 14-5.3M20 12a8 8 0 0 1-14 5.3M18 3v4h-4M6 21v-4h4'],
    ['/historique', 'Historique', 'M12 7v5l3 2M3 12a9 9 0 1 0 3-6.7L3 8m0-5v5h5'], ['/modele', 'Modèle', 'M12 3 3 8l9 5 9-5-9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5'],
    ...(isAdmin ? [['/utilisateurs', 'Utilisateurs', 'M16 19v-1a4 4 0 0 0-4-4H7a4 4 0 0 0-4 4v1m17 0v-1a4 4 0 0 0-3-3.9M14 3.1a4 4 0 0 1 0 7.8M9.5 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8Z']] : [])];

  return (
    <AuthCtx.Provider value={{ user, isAdmin, logout }}>
      <a href="#main" className="skip">Aller au contenu</a>
      <div className={`shell${menu ? ' menu-open' : ''}`}>
      <aside className="sidebar">
        <div className="sb-head">
          <span className="brand"><span className="brand-mark" aria-hidden="true">A</span>Avis clients</span>
          <button type="button" className="menu-btn" aria-expanded={menu} aria-controls="sb-nav" onClick={() => setMenu(!menu)}>{menu ? 'Fermer' : 'Menu'}</button>
        </div>
        <nav id="sb-nav" aria-label="Navigation principale" onClick={() => setMenu(false)}>
          {links.map(([to, label, d]) => (
            <NavLink key={to} to={to} end>
              <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d={d} /></svg>{label}
            </NavLink>
          ))}
        </nav>
        <div className="sb-user">
          <span className="avatar" aria-hidden="true">{user.username.slice(0, 1).toUpperCase()}</span>
          <span className="who"><strong>{user.username}</strong><small>{isAdmin ? 'administrateur' : 'analyste'}</small></span>
          <button type="button" onClick={logout}>Déconnexion</button>
        </div>
      </aside>
      <main id="main">
        <Routes>
          <Route path="/" element={<Classify />} />
          <Route path="/import" element={<ImportCsv />} />
          <Route path="/statistiques" element={<Statistics />} />
          <Route path="/jumeau" element={<Twin />} />
          <Route path="/historique" element={<History />} />
          <Route path="/modele" element={<ModelInfo />} />
          {isAdmin && <Route path="/utilisateurs" element={<Users />} />}
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
      </div>
    </AuthCtx.Provider>
  );
}

createRoot(document.getElementById('root')).render(
  <React.StrictMode><BrowserRouter><App /></BrowserRouter></React.StrictMode>,
);
