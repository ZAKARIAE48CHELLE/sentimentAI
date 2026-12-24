// Minimal API client: bearer token in memory + sessionStorage, 401 -> logout.
export const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8100';

let token = sessionStorage.getItem('token');
let onUnauthorized = () => {};

export const getToken = () => token;
export function setToken(t) {
  token = t;
  if (t) sessionStorage.setItem('token', t);
  else sessionStorage.removeItem('token');
}
export function setUnauthorizedHandler(fn) { onUnauthorized = fn; }

export class ApiError extends Error {
  constructor(status, body) {
    const detail = typeof body?.detail === 'string' ? body.detail : null;
    super(status === 503 ? `Service NLP indisponible${detail ? ` : ${detail}` : ''}` : detail || `Erreur ${status}`);
    this.status = status;
    this.errors = Array.isArray(body?.errors) ? body.errors : Array.isArray(body?.detail) ? body.detail : [];
  }
}

export function qs(params) {
  const p = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => { if (v !== '' && v != null && v !== false) p.set(k, v); });
  const s = p.toString();
  return s ? `?${s}` : '';
}

async function raw(path, { method = 'GET', body, form, signal } = {}) {
  const headers = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  let res;
  try {
    res = await fetch(API_URL + path, { method, headers, body: form ?? (body !== undefined ? JSON.stringify(body) : undefined), signal });
  } catch (err) {
    if (err?.name === 'AbortError') throw err;
    throw new ApiError(0, { detail: 'Serveur injoignable' });
  }
  if (res.status === 401 && path !== '/auth/login') { setToken(null); onUnauthorized(); }
  if (!res.ok) {
    let b = null;
    try { b = await res.json(); } catch { /* non-JSON error body */ }
    throw new ApiError(res.status, b);
  }
  return res;
}

export const api = async (path, opts) => {
  const res = await raw(path, opts);
  return res.status === 204 ? null : res.json();
};

export async function download(path, filename) {
  const blob = await (await raw(path)).blob();
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement('a'), { href: url, download: filename });
  document.body.appendChild(a); a.click(); a.remove();
  URL.revokeObjectURL(url);
}
