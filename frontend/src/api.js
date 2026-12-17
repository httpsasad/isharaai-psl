export const API_BASE = import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? 'http://localhost:8000' : '');

let token = localStorage.getItem('isharaai_token') || '';
export const setToken = (t) => {
  token = t || '';
  if (t) localStorage.setItem('isharaai_token', t);
  else localStorage.removeItem('isharaai_token');
};
export const getToken = () => token;

export async function api(path, options = {}) {
  let res;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...(options.headers || {}),
      },
    });
  } catch {
    throw new Error('Cannot reach the IsharaAI server. It may be waking up or not running yet — please wait a moment and try again.');
  }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!res.ok) {
    const detail = (data && (data.detail || data.message || data.error)) || `Request failed (${res.status})`;
    const err = new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
    err.status = res.status;
    throw err;
  }
  return data;
}

// Multipart upload (e.g. photo recognition). Do not set Content-Type —
// the browser adds the multipart boundary itself.
export async function apiForm(path, formData) {
  let res;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method: 'POST',
      headers: { ...(token ? { Authorization: `Bearer ${token}` } : {}) },
      body: formData,
    });
  } catch {
    throw new Error('Cannot reach the IsharaAI server. It may be waking up or not running yet — please wait a moment and try again.');
  }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!res.ok) {
    const detail = (data && (data.detail || data.message || data.error)) || `Request failed (${res.status})`;
    const err = new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
    err.status = res.status;
    throw err;
  }
  return data;
}

export const asArray = (data, ...keys) => {
  if (Array.isArray(data)) return data;
  for (const k of keys) if (Array.isArray(data?.[k])) return data[k];
  return [];
};

export function speak(text, urduText) {
  if (!('speechSynthesis' in window)) return false;
  window.speechSynthesis.cancel();
  const useUrdu = Boolean(urduText);
  const utter = new SpeechSynthesisUtterance(useUrdu ? urduText : text);
  const voices = window.speechSynthesis.getVoices();
  const voice = useUrdu
    ? voices.find((v) => v.lang?.toLowerCase().startsWith('ur'))
    : voices.find((v) => v.lang?.toLowerCase().startsWith('en'));
  if (voice) utter.voice = voice;
  utter.lang = voice?.lang || (useUrdu ? 'ur-PK' : 'en-US');
  utter.rate = 0.92;
  window.speechSynthesis.speak(utter);
  return true;
}
