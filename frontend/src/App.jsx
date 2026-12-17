import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api, apiForm, asArray, setToken, speak } from './api.js';
import { FALLBACK_SIGNS, FALLBACK_EMERGENCY, generateDemoSequence, DEMO_SIGNS } from './demo.js';

const NAV = [
  ['recognize', '✋', 'Recognize', 'پہچان'],
  ['learn', '📚', 'Learn', 'سیکھیں'],
  ['phrases', '🧩', 'Phrases', 'جملے'],
  ['emergency', '🚨', 'Emergency', 'ہنگامی'],
  ['contribute', '🤲', 'Contribute', 'تعاون'],
  ['progress', '📈', 'Progress', 'پیش رفت'],
];

const pct = (v) => {
  const n = Number(v) || 0;
  return Math.round(n <= 1 ? n * 100 : n);
};
const titleCase = (s) => String(s || '').replace(/[_-]+/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());

function Banner({ kind = 'info', children }) {
  if (!children) return null;
  return <div className={`banner banner-${kind}`} role="status">{children}</div>;
}
function Urdu({ children, className = '' }) {
  return <span dir="rtl" lang="ur" className={`urdu ${className}`}>{children}</span>;
}
function SpeakBtn({ english, urdu, label = '🔊 Speak', className = 'btn btn-ghost btn-sm' }) {
  const [note, setNote] = useState('');
  return (
    <>
      <button type="button" className={className} onClick={() => { if (!speak(english, urdu)) setNote('Speech is not supported in this browser.'); }}>
        {label}
      </button>
      {note && <span className="muted small"> {note}</span>}
    </>
  );
}

export default function App() {
  const [user, setUser] = useState(() => {
    try { return JSON.parse(localStorage.getItem('isharaai_user') || 'null'); } catch { return null; }
  });
  const [page, setPage] = useState('recognize');
  const [signs, setSigns] = useState(FALLBACK_SIGNS);
  const [categories, setCategories] = useState([]);
  const [catalogOffline, setCatalogOffline] = useState(false);

  const loadCatalog = useCallback(async () => {
    try {
      const [signData, catData] = await Promise.all([
        api('/api/signs'),
        api('/api/categories').catch(() => null),
      ]);
      const list = asArray(signData, 'signs', 'items', 'results');
      if (list.length) { setSigns(list); setCatalogOffline(false); }
      const cats = asArray(catData, 'categories', 'items').map((c) => (typeof c === 'string' ? c : c.name || c.category || c.slug)).filter(Boolean);
      setCategories(cats.length ? cats : [...new Set((list.length ? list : FALLBACK_SIGNS).map((s) => s.category).filter(Boolean))]);
    } catch {
      setSigns(FALLBACK_SIGNS);
      setCategories([...new Set(FALLBACK_SIGNS.map((s) => s.category))]);
      setCatalogOffline(true);
    }
  }, []);

  useEffect(() => { if (user) loadCatalog(); }, [user, loadCatalog]);

  const signBySlug = useMemo(() => Object.fromEntries(signs.map((s) => [s.slug, s])), [signs]);

  if (!user) {
    return <Login onLogin={(u) => { setUser(u); localStorage.setItem('isharaai_user', JSON.stringify(u)); }} />;
  }

  const logout = () => { setToken(''); localStorage.removeItem('isharaai_user'); setUser(null); };

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">✋</div>
          <div>
            <div className="brand-name">Ishara<span>AI</span></div>
            <Urdu className="brand-urdu">اشارہ اے آئی</Urdu>
          </div>
        </div>
        <nav className="nav" aria-label="Main">
          {NAV.map(([id, icon, label, urdu]) => (
            <button key={id} className={`nav-item ${page === id ? 'active' : ''}`} onClick={() => setPage(id)}>
              <span aria-hidden="true">{icon}</span> {label} <Urdu className="nav-urdu">{urdu}</Urdu>
            </button>
          ))}
          {user.is_admin && (
            <button className={`nav-item ${page === 'admin' ? 'active' : ''}`} onClick={() => setPage('admin')}>
              <span aria-hidden="true">🛡️</span> Admin <Urdu className="nav-urdu">انتظامیہ</Urdu>
            </button>
          )}
        </nav>
        <div className="sidebar-foot">
          <div className="user-chip">
            <div className="avatar">{(user.name || user.email || 'U').slice(0, 1).toUpperCase()}</div>
            <div className="user-meta">
              <strong>{user.name || 'IsharaAI user'}</strong>
              <span>{user.email}{user.is_admin ? ' · Admin' : ''}{user.offline ? ' · Offline demo' : ''}</span>
            </div>
          </div>
          <button className="btn btn-ghost btn-sm" onClick={logout}>Log out</button>
        </div>
      </aside>

      <main className="main">
        {catalogOffline && (
          <Banner kind="warn">
            Server unreachable — showing a small offline demo catalog. Live signs, recognition and saving need the backend (it may be waking up).{' '}
            <button className="link-btn" onClick={loadCatalog}>Retry</button>
          </Banner>
        )}
        {page === 'recognize' && <Recognize signs={signs} signBySlug={signBySlug} />}
        {page === 'learn' && <Learn signs={signs} categories={categories} signBySlug={signBySlug} />}
        {page === 'phrases' && <Phrases signs={signs} signBySlug={signBySlug} />}
        {page === 'emergency' && <Emergency />}
        {page === 'contribute' && <Contribute signs={signs} user={user} />}
        {page === 'progress' && <Progress goLearn={() => setPage('learn')} />}
        {page === 'admin' && user.is_admin && <AdminPanel />}
        <footer className="footer">
          IsharaAI · Pakistan Sign Language (PSL) recognition &amp; learning · Alphabet recognition uses a real PSL alphabet model; dynamic word-sign data collection with the Deaf community is in progress.
        </footer>
      </main>
    </div>
  );
}

function Login({ onLogin }) {
  const [email, setEmail] = useState('demo@isharaai.pk');
  const [password, setPassword] = useState('Demo123!');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true); setError('');
    try {
      const data = await api('/api/auth/login', { method: 'POST', body: JSON.stringify({ email, password }) });
      if (data?.token) setToken(data.token);
      onLogin(data?.user || { email, name: email.split('@')[0] });
    } catch (err) {
      setError(err.message);
    } finally { setBusy(false); }
  };

  return (
    <div className="login-wrap">
      <section className="login-hero">
        <div className="brand-mark big" aria-hidden="true">✋</div>
        <h1>Ishara<span>AI</span></h1>
        <p className="hero-urdu"><Urdu>پاکستانی اشاروں کی زبان، اب ہر کسی کے لیے</Urdu></p>
        <p className="hero-sub">
          Pakistan Sign Language recognition &amp; learning — sign to the camera, learn PSL signs with quizzes,
          build phrases, and speak them aloud in Urdu.
        </p>
        <ul className="hero-points">
          <li>✋ PSL alphabet recognition from a photo</li>
          <li>📚 Learn signs by category, with quizzes</li>
          <li>🚨 One-tap emergency phrases</li>
          <li>🤲 Contribute data with the Deaf community</li>
        </ul>
      </section>
      <section className="login-card card">
        <h2>Welcome back <Urdu className="h-urdu">خوش آمدید</Urdu></h2>
        <p className="muted">Sign in to continue. The demo account is prefilled for you.</p>
        <form onSubmit={submit}>
          <label>Email
            <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoComplete="email" />
          </label>
          <label>Password
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required autoComplete="current-password" />
          </label>
          <Banner kind="error">{error}</Banner>
          <button className="btn btn-primary btn-block" disabled={busy}>{busy ? 'Signing in…' : 'Sign in'}</button>
        </form>
        <div className="demo-box">
          <strong>Demo account</strong> (prefilled above): demo@isharaai.pk / Demo123!
          <br /><strong>Admin:</strong> admin@isharaai.pk / Admin123!
        </div>
        <button className="btn btn-ghost btn-block" onClick={() => onLogin({ email: 'demo@isharaai.pk', name: 'Demo User (offline)', offline: true })}>
          Continue in offline demo mode
        </button>
        <p className="muted small">Offline mode lets you explore the interface; recognition and saving need the server.</p>
      </section>
    </div>
  );
}

function PageHead({ title, urdu, sub }) {
  return (
    <header className="page-head">
      <h1>{title} {urdu && <Urdu className="h-urdu">{urdu}</Urdu>}</h1>
      {sub && <p className="muted">{sub}</p>}
    </header>
  );
}

function normalizeLetterResult(data) {
  const top = asArray(data, 'top3', 'top_3', 'predictions').map((t) => ({
    urdu: t.urdu || t.letter_urdu || t.letter || '',
    name: t.letter_name || t.name || t.english || t.roman_urdu || t.slug || '',
    confidence: t.confidence ?? t.probability ?? t.score,
  }));
  return {
    urdu: data?.urdu || data?.letter_urdu || data?.predicted_letter || data?.letter || top[0]?.urdu || '',
    name: data?.letter_name || data?.name || data?.english || data?.roman_urdu || data?.predicted_sign || top[0]?.name || '',
    confidence: data?.confidence ?? top[0]?.confidence,
    top3: top,
    model_status: data?.model_status,
  };
}

function Recognize({ signs, signBySlug }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const fileRef = useRef(null);
  const [camOn, setCamOn] = useState(false);
  const [camError, setCamError] = useState('');
  const [dragging, setDragging] = useState(false);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [modelStatus, setModelStatus] = useState(null);
  const [statusError, setStatusError] = useState(false);
  // Secondary dynamic-signs pipeline test
  const [dynResult, setDynResult] = useState(null);
  const [dynError, setDynError] = useState('');
  const [dynBusy, setDynBusy] = useState('');

  useEffect(() => {
    api('/api/model/status')
      .then((d) => { setModelStatus(d); setStatusError(false); })
      .catch(() => setStatusError(true));
    return () => { streamRef.current?.getTracks().forEach((t) => t.stop()); };
  }, []);

  const recognizeBlob = async (blob, previewUrl) => {
    setBusy(true); setError(''); setResult(null);
    if (previewUrl) setPreview(previewUrl);
    try {
      const form = new FormData();
      form.append('file', blob, 'sign.jpg');
      const data = await apiForm('/api/recognize/image', form);
      setResult(normalizeLetterResult(data));
      if (data?.model_status) setModelStatus(data.model_status);
    } catch (err) {
      setError(err.status === 503
        ? `The alphabet recognition model is not available on the server right now. ${err.message} Please try again shortly — no prediction was made.`
        : err.message);
    } finally { setBusy(false); }
  };

  const onFile = (file) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) { setError('Please choose an image file (JPG or PNG) of a PSL alphabet sign.'); return; }
    recognizeBlob(file, URL.createObjectURL(file));
  };

  const toggleCam = async () => {
    if (camOn) {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null; setCamOn(false); return;
    }
    setCamError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
      streamRef.current = stream;
      if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play(); }
      setCamOn(true);
    } catch {
      setCamError('Camera permission was denied or no camera is available. You can upload a photo instead.');
    }
  };

  const snapshot = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth) { setCamError('Camera is not ready yet — give it a second and try again.'); return; }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (blob) recognizeBlob(blob, URL.createObjectURL(blob));
      else setCamError('Could not capture a photo from the camera.');
    }, 'image/jpeg', 0.92);
  };

  const runDynamicDemo = async (slug) => {
    setDynBusy(slug); setDynError(''); setDynResult(null);
    try {
      const frames = generateDemoSequence(slug);
      const data = await api('/api/recognize', { method: 'POST', body: JSON.stringify({ frames }) });
      setDynResult({ ...data, sentSlug: slug });
    } catch (err) {
      setDynError(err.status === 503
        ? `Dynamic model not available on the server right now. ${err.message}`
        : err.message);
    } finally { setDynBusy(''); }
  };

  const demoSigns = DEMO_SIGNS.map((slug) => signBySlug[slug] || { slug, english: titleCase(slug), urdu: '' });
  const statusLines = (() => {
    if (statusError) return ['Model status unavailable — server may be waking up.'];
    if (!modelStatus) return ['Checking model status…'];
    if (typeof modelStatus === 'string') return [modelStatus];
    const lines = [];
    const pick = (...keys) => keys.map((k) => modelStatus[k]).find((v) => typeof v === 'string' && v);
    const alphabet = pick('alphabet_model', 'image_model', 'model', 'status', 'model_status');
    if (alphabet) lines.push(`Alphabet model: ${alphabet}`);
    const dataset = pick('dataset', 'dataset_note', 'data', 'training_data');
    if (dataset) lines.push(`Dataset: ${dataset}`);
    const dynamic = pick('dynamic_model', 'dynamic_status');
    if (dynamic) lines.push(`Dynamic signs: ${dynamic}`);
    if (!lines.length) {
      Object.entries(modelStatus)
        .filter(([, v]) => ['string', 'number', 'boolean'].includes(typeof v))
        .slice(0, 4)
        .forEach(([k, v]) => lines.push(`${titleCase(k)}: ${v}`));
    }
    return lines.length ? lines : ['Model status connected.'];
  })();

  return (
    <>
      <PageHead title="Recognize a PSL alphabet sign" urdu="حرف پہچانیں" sub="Upload a photo — or snap one with your camera — and IsharaAI reads the Urdu letter." />
      <div className="grid-2">
        <section className="card">
          <h3>📸 Photo of the sign</h3>
          <div
            className={`dropzone ${dragging ? 'dragging' : ''}`}
            role="button" tabIndex={0}
            onClick={() => fileRef.current?.click()}
            onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') fileRef.current?.click(); }}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); onFile(e.dataTransfer.files?.[0]); }}
          >
            <span className="dz-icon" aria-hidden="true">🖐️</span>
            <strong>Drag &amp; drop a photo here</strong>
            <p className="muted small">or click to choose a file · one hand, PSL alphabet letter, good light works best</p>
          </div>
          <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => onFile(e.target.files?.[0])} />
          {preview && <img className="photo-preview" src={preview} alt="Your uploaded sign" />}

          <div className="cam-frame">
            <video ref={videoRef} playsInline muted className={camOn ? 'show' : ''} />
            {!camOn && (
              <div className="cam-placeholder">
                <span className="cam-icon" aria-hidden="true">📷</span>
                <p>Or use your camera</p>
                <p className="muted small">Show the alphabet sign, then tap “Capture &amp; recognize”.</p>
              </div>
            )}
            {camOn && <span className="live-dot">● CAMERA ON</span>}
          </div>
          <div className="row-actions">
            <button className="btn btn-primary" onClick={toggleCam}>{camOn ? 'Turn camera off' : 'Turn camera on'}</button>
            {camOn && <button className="btn btn-amber" disabled={busy} onClick={snapshot}>{busy ? 'Recognizing…' : '📸 Capture & recognize'}</button>}
          </div>
          <Banner kind="error">{camError}</Banner>
        </section>

        <section className="card result-card" aria-live="polite">
          <div className="result-head">
            <h3>Prediction</h3>
            <span className="badge badge-teal">PSL alphabet · photo</span>
          </div>
          {!result && !busy && <p className="muted">No prediction yet — upload a photo or capture one with the camera.</p>}
          {busy && <p className="muted">Reading your sign…</p>}
          <Banner kind="error">{error}</Banner>
          {result && (
            <>
              <div className="prediction">
                <Urdu className="prediction-urdu">{result.urdu}</Urdu>
                <div className="prediction-en">{result.name}</div>
                <div className="muted">{pct(result.confidence)}% confidence</div>
                <SpeakBtn english={result.name} urdu={result.urdu} className="btn btn-amber" />
              </div>
              {result.top3.length > 0 && <h4>Top 3</h4>}
              {result.top3.map((t, i) => (
                <div key={`${t.urdu}-${i}`} className="conf-row">
                  <span className="conf-label">{t.name} {t.urdu && <Urdu>{t.urdu}</Urdu>}</span>
                  <span className="conf-track"><span className="conf-fill" style={{ width: `${pct(t.confidence)}%` }} /></span>
                  <span className="conf-val">{pct(t.confidence)}%</span>
                </div>
              ))}
            </>
          )}
          <div className="banner banner-info">
            <strong>Model status</strong>
            {statusLines.map((line) => <div key={line} className="small">{line}</div>)}
          </div>
        </section>
      </div>

      <section className="card dynamic-section">
        <h3>Dynamic word signs — real model (70 PSL words)</h3>
        <p className="muted">
          Word-level dynamic signs need video landmark sequences. The full pipeline
          (30 frames × 126 hand-landmark values → <code>/api/recognize</code>) is built and testable below with
          labelled demo sequences — this is a <strong>pipeline test, not real recognition</strong>, until a real
          dynamic PSL dataset is collected with the Deaf community.
        </p>
        <div className="chip-row">
          {demoSigns.map((s) => (
            <button key={s.slug} className="btn btn-chip" disabled={Boolean(dynBusy)} onClick={() => runDynamicDemo(s.slug)}>
              {dynBusy === s.slug ? 'Recognizing…' : `${s.english}${s.urdu ? ' · ' : ''}`}{s.urdu && <Urdu>{s.urdu}</Urdu>}
              <span className="badge badge-amber">demo</span>
            </button>
          ))}
        </div>
        <Banner kind="error">{dynError}</Banner>
        {dynResult && (
          <p className="muted">
            Sent a demo-generated sequence for “{titleCase(dynResult.sentSlug)}” → server responded:{' '}
            <strong>{dynResult.english || titleCase(dynResult.predicted_sign)}</strong>{' '}
            {dynResult.urdu && <Urdu>{dynResult.urdu}</Urdu>} ({pct(dynResult.confidence)}%).
            Treat this as a connectivity check only.
          </p>
        )}
      </section>
    </>
  );
}

function SignCard({ sign }) {
  return (
    <article className="card sign-card">
      <div className="sign-top">
        <h3>{sign.english}</h3>
        <span className="badge badge-teal">{sign.category}</span>
      </div>
      <Urdu className="sign-urdu">{sign.urdu}</Urdu>
      <div className="roman">{sign.roman_urdu}</div>
      <p className="muted small">{sign.description}</p>
      <div className="sign-foot">
        <span className="muted small">{sign.is_dynamic ? '↔ Dynamic sign' : '✋ Static sign'}</span>
        <SpeakBtn english={sign.english} urdu={sign.urdu} />
      </div>
    </article>
  );
}

function Learn({ signs, categories, signBySlug }) {
  const [category, setCategory] = useState('All');
  const [q, setQ] = useState('');
  const [lessons, setLessons] = useState(null);
  const [progress, setProgress] = useState(null);
  const cats = ['All', ...categories];
  const filtered = signs.filter((s) =>
    (category === 'All' || s.category === category) &&
    (!q || `${s.english} ${s.urdu} ${s.roman_urdu}`.toLowerCase().includes(q.toLowerCase())));

  useEffect(() => {
    api('/api/learn/lessons').then((d) => setLessons(asArray(d, 'lessons', 'items'))).catch(() => setLessons([]));
    api('/api/learn/progress').then(setProgress).catch(() => setProgress(null));
  }, []);

  return (
    <>
      <PageHead title="Learn PSL signs" urdu="سیکھیں" sub="Browse signs by category, then test yourself with a quiz." />
      {progress && (
        <section className="stat-row">
          <div className="card stat"><span>{progress.attempts ?? progress.total_attempts ?? 0}</span><label>Quiz attempts</label></div>
          <div className="card stat"><span>{pct(progress.accuracy)}%</span><label>Accuracy</label></div>
          <div className="card stat"><span>{progress.streak ?? progress.current_streak ?? 0} 🔥</span><label>Day streak</label></div>
        </section>
      )}
      {lessons?.length > 0 && (
        <section className="card">
          <h3>Lessons</h3>
          <div className="chip-row">
            {lessons.map((l, i) => (
              <span key={l.id || i} className="lesson-chip">
                {l.title || l.name || `Lesson ${i + 1}`}{l.category ? ` · ${l.category}` : ''}
                {l.completed ? ' ✓' : ''}
              </span>
            ))}
          </div>
        </section>
      )}
      <div className="toolbar">
        <div className="chip-row" role="tablist" aria-label="Categories">
          {cats.map((c) => (
            <button key={c} className={`btn btn-chip ${category === c ? 'selected' : ''}`} onClick={() => setCategory(c)}>
              {c} {c !== 'All' && <span className="muted">({signs.filter((s) => s.category === c).length})</span>}
            </button>
          ))}
        </div>
        <input className="search" placeholder="Search English, Urdu, Roman Urdu…" value={q} onChange={(e) => setQ(e.target.value)} />
      </div>
      {filtered.length === 0
        ? <div className="card"><p className="muted">No signs match your search.</p></div>
        : <div className="grid-cards">{filtered.map((s) => <SignCard key={s.slug} sign={s} />)}</div>}
      <Quiz signs={signs} categories={categories} signBySlug={signBySlug} />
    </>
  );
}

function normalizeQuestion(q, signBySlug) {
  const rawOptions = q.options || q.choices || q.option_slugs || [];
  const options = rawOptions.map((o) => (typeof o === 'string'
    ? { slug: o, english: signBySlug[o]?.english || titleCase(o), urdu: signBySlug[o]?.urdu || '' }
    : { slug: o.slug || o.sign_slug, english: o.english || signBySlug[o.slug]?.english || titleCase(o.slug), urdu: o.urdu || signBySlug[o.slug]?.urdu || '' }));
  return {
    promptEnglish: q.prompt_english || q.english || q.prompt || q.question || '',
    promptUrdu: q.prompt_urdu || q.urdu || '',
    promptSlug: q.sign_slug || q.slug || q.correct_slug || '',
    options,
  };
}

function Quiz({ signs, categories, signBySlug }) {
  const [category, setCategory] = useState('');
  const [mode, setMode] = useState('sign_to_meaning');
  const [quiz, setQuiz] = useState(null); // {id, questions, offline}
  const [idx, setIdx] = useState(0);
  const [feedback, setFeedback] = useState(null);
  const [score, setScore] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const startOffline = () => {
    const pool = signs.filter((s) => !category || s.category === category);
    const shuffled = [...pool].sort(() => Math.random() - 0.5).slice(0, Math.min(5, pool.length));
    const questions = shuffled.map((s) => {
      const distractors = signs.filter((x) => x.slug !== s.slug).sort(() => Math.random() - 0.5).slice(0, 3);
      return {
        promptEnglish: mode === 'meaning_to_sign' ? s.english : '',
        promptUrdu: mode === 'meaning_to_sign' ? '' : s.urdu,
        promptSlug: s.slug,
        options: [s, ...distractors].sort(() => Math.random() - 0.5)
          .map((o) => ({ slug: o.slug, english: o.english, urdu: o.urdu })),
      };
    });
    setQuiz({ id: null, questions, offline: true, correct: 0 });
    setIdx(0); setFeedback(null); setScore(null);
  };

  const start = async () => {
    setBusy(true); setError(''); setScore(null); setFeedback(null);
    try {
      const data = await api('/api/learn/quiz/start', {
        method: 'POST',
        body: JSON.stringify({ category: category || null, mode, count: 5 }),
      });
      const questions = asArray(data, 'questions', 'items').map((q) => normalizeQuestion(q, signBySlug));
      if (!questions.length) throw new Error('The server returned an empty quiz.');
      setQuiz({ id: data.id || data.quiz_id || data.session_id, questions, offline: false, correct: 0 });
      setIdx(0);
    } catch (err) {
      setError(`${err.message} You can practise with an offline quiz instead.`);
    } finally { setBusy(false); }
  };

  const answer = async (chosen) => {
    if (feedback || !quiz) return;
    const q = quiz.questions[idx];
    if (quiz.offline) {
      const correct = chosen === q.promptSlug;
      setFeedback({ chosen, correct, correctSlug: q.promptSlug });
      setQuiz({ ...quiz, correct: quiz.correct + (correct ? 1 : 0) });
      return;
    }
    setBusy(true);
    try {
      const data = await api(`/api/learn/quiz/${quiz.id}/answer`, {
        method: 'POST',
        body: JSON.stringify({ question_index: idx, chosen_slug: chosen }),
      });
      const correct = Boolean(data?.correct ?? data?.is_correct);
      setFeedback({ chosen, correct, correctSlug: data?.correct_slug || data?.correct_answer || '' });
      setQuiz({ ...quiz, correct: quiz.correct + (correct ? 1 : 0) });
    } catch (err) { setError(err.message); } finally { setBusy(false); }
  };

  const next = async () => {
    setFeedback(null);
    if (idx + 1 < quiz.questions.length) { setIdx(idx + 1); return; }
    if (quiz.offline) {
      setScore({ score: quiz.correct, total: quiz.questions.length });
      setQuiz(null); return;
    }
    setBusy(true);
    try {
      const data = await api(`/api/learn/quiz/${quiz.id}/finish`, { method: 'POST', body: '{}' });
      setScore({
        score: data?.score ?? data?.correct ?? quiz.correct,
        total: data?.total ?? data?.total_questions ?? quiz.questions.length,
        accuracy: data?.accuracy,
      });
    } catch (err) {
      setError(err.message);
      setScore({ score: quiz.correct, total: quiz.questions.length });
    } finally { setBusy(false); setQuiz(null); }
  };

  const q = quiz?.questions[idx];
  return (
    <section className="card quiz-card">
      <h2>Quiz <Urdu className="h-urdu">آزمائش</Urdu></h2>
      {!quiz && !score && (
        <>
          <div className="form-row">
            <label>Category
              <select value={category} onChange={(e) => setCategory(e.target.value)}>
                <option value="">All categories</option>
                {categories.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
            <label>Mode
              <select value={mode} onChange={(e) => setMode(e.target.value)}>
                <option value="sign_to_meaning">Sign → meaning</option>
                <option value="meaning_to_sign">Meaning → sign</option>
              </select>
            </label>
            <button className="btn btn-primary" disabled={busy} onClick={start}>{busy ? 'Starting…' : 'Start quiz (5 questions)'}</button>
            <button className="btn btn-ghost" onClick={startOffline}>Offline practice quiz</button>
          </div>
          <Banner kind="error">{error}</Banner>
        </>
      )}
      {quiz && q && (
        <>
          <div className="quiz-meta">
            <span>Question {idx + 1} of {quiz.questions.length}{quiz.offline ? ' · offline practice' : ''}</span>
            <span className="conf-track quiz-track"><span className="conf-fill" style={{ width: `${((idx + (feedback ? 1 : 0)) / quiz.questions.length) * 100}%` }} /></span>
          </div>
          <p className="muted">{mode === 'meaning_to_sign' ? 'Which sign means:' : 'What does this sign mean?'}</p>
          <div className="quiz-prompt">
            {q.promptUrdu && <Urdu className="prediction-urdu">{q.promptUrdu}</Urdu>}
            {q.promptEnglish && <span className="prediction-en">{q.promptEnglish}</span>}
            {!q.promptUrdu && !q.promptEnglish && <span className="prediction-en">{titleCase(q.promptSlug)}</span>}
          </div>
          <div className="quiz-options">
            {q.options.map((o) => {
              const state = feedback
                ? (o.slug === feedback.correctSlug ? 'correct' : o.slug === feedback.chosen ? 'wrong' : '')
                : '';
              return (
                <button key={o.slug} className={`quiz-option ${state}`} disabled={Boolean(feedback) || busy} onClick={() => answer(o.slug)}>
                  {o.english} {o.urdu && <Urdu>{o.urdu}</Urdu>}
                </button>
              );
            })}
          </div>
          {feedback && (
            <div className="quiz-feedback">
              <Banner kind={feedback.correct ? 'success' : 'error'}>
                {feedback.correct ? '✓ Correct — shabash!' : `✗ Not quite. Correct answer: ${signBySlug[feedback.correctSlug]?.english || titleCase(feedback.correctSlug)}`}
              </Banner>
              <button className="btn btn-primary" disabled={busy} onClick={next}>
                {idx + 1 < quiz.questions.length ? 'Next question' : 'Finish quiz'}
              </button>
            </div>
          )}
          <Banner kind="error">{error}</Banner>
        </>
      )}
      {score && (
        <div className="quiz-score">
          <div className="score-big">{score.score}/{score.total}</div>
          <p>{score.accuracy != null ? `${pct(score.accuracy)}% accuracy · ` : ''}{score.score === score.total ? 'Perfect — mashallah! 🎉' : 'Keep practising, you are getting there.'}</p>
          <button className="btn btn-primary" onClick={() => setScore(null)}>Play again</button>
        </div>
      )}
    </section>
  );
}

function phraseText(phrase, signBySlug) {
  const slugs = phrase.sign_slugs || phrase.signs?.map((s) => (typeof s === 'string' ? s : s.slug)) || [];
  return {
    slugs,
    english: slugs.map((s) => signBySlug[s]?.english || titleCase(s)).join(' '),
    urdu: slugs.map((s) => signBySlug[s]?.urdu || '').filter(Boolean).join(' '),
  };
}

function Phrases({ signs, signBySlug }) {
  const [q, setQ] = useState('');
  const [sequence, setSequence] = useState([]);
  const [title, setTitle] = useState('');
  const [saved, setSaved] = useState([]);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const data = await api('/api/phrases');
      setSaved(asArray(data, 'phrases', 'items'));
    } catch {
      try { setSaved(JSON.parse(localStorage.getItem('isharaai_local_phrases') || '[]')); } catch { setSaved([]); }
    }
  }, []);
  useEffect(() => { load(); }, [load]);

  const catalog = signs.filter((s) => !q || `${s.english} ${s.urdu} ${s.roman_urdu}`.toLowerCase().includes(q.toLowerCase()));
  const preview = phraseText({ sign_slugs: sequence }, signBySlug);

  const save = async () => {
    if (!sequence.length) { setError('Add at least one sign to your phrase first.'); return; }
    setBusy(true); setError(''); setNotice('');
    const payload = { title: title.trim() || preview.english, sign_slugs: sequence };
    try {
      await api('/api/phrases', { method: 'POST', body: JSON.stringify(payload) });
      setNotice('Phrase saved to your account.');
      setSequence([]); setTitle('');
      load();
    } catch (err) {
      const local = { id: `local-${Date.now()}`, ...payload, local: true };
      const next = [local, ...saved];
      setSaved(next);
      localStorage.setItem('isharaai_local_phrases', JSON.stringify(next.filter((p) => p.local)));
      setNotice(`Server unreachable (${err.message}) Saved on this device only.`);
      setSequence([]); setTitle('');
    } finally { setBusy(false); }
  };

  const remove = async (phrase) => {
    setError('');
    if (phrase.local) {
      const next = saved.filter((p) => p.id !== phrase.id);
      setSaved(next);
      localStorage.setItem('isharaai_local_phrases', JSON.stringify(next.filter((p) => p.local)));
      return;
    }
    try {
      await api(`/api/phrases/${phrase.id}`, { method: 'DELETE' });
      setSaved(saved.filter((p) => p.id !== phrase.id));
    } catch (err) { setError(err.message); }
  };

  return (
    <>
      <PageHead title="Phrase builder" urdu="جملہ بنائیں" sub="Tap signs to build a sentence, save it, and speak it aloud." />
      <div className="grid-2">
        <section className="card">
          <h3>1 · Pick signs</h3>
          <input className="search block" placeholder="Search signs…" value={q} onChange={(e) => setQ(e.target.value)} />
          <div className="picker">
            {catalog.map((s) => (
              <button key={s.slug} className="picker-item" onClick={() => setSequence([...sequence, s.slug])}>
                <strong>{s.english}</strong> <Urdu>{s.urdu}</Urdu>
                <span className="muted small">{s.category}</span>
              </button>
            ))}
            {catalog.length === 0 && <p className="muted">No signs match.</p>}
          </div>
        </section>
        <section className="card">
          <h3>2 · Your phrase</h3>
          {sequence.length === 0
            ? <p className="muted">No signs yet — tap signs on the left to build your phrase.</p>
            : (
              <div className="chip-row">
                {sequence.map((slug, i) => (
                  <span key={`${slug}-${i}`} className="seq-chip">
                    {signBySlug[slug]?.english || titleCase(slug)} <Urdu>{signBySlug[slug]?.urdu}</Urdu>
                    <button aria-label={`Remove ${slug}`} onClick={() => setSequence(sequence.filter((_, j) => j !== i))}>×</button>
                  </span>
                ))}
              </div>
            )}
          {sequence.length > 0 && (
            <div className="phrase-preview">
              <Urdu className="sign-urdu">{preview.urdu}</Urdu>
              <div>{preview.english}</div>
              <SpeakBtn english={preview.english} urdu={preview.urdu} className="btn btn-amber btn-sm" />
              <button className="btn btn-ghost btn-sm" onClick={() => setSequence([])}>Clear</button>
            </div>
          )}
          <label>Phrase title
            <input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="e.g. Asking for water" />
          </label>
          <Banner kind="error">{error}</Banner>
          <Banner kind="success">{notice}</Banner>
          <button className="btn btn-primary" disabled={busy || !sequence.length} onClick={save}>{busy ? 'Saving…' : 'Save phrase'}</button>
        </section>
      </div>
      <section className="card">
        <h3>Saved phrases</h3>
        {saved.length === 0 && <p className="muted">Nothing saved yet.</p>}
        <div className="list">
          {saved.map((p) => {
            const t = phraseText(p, signBySlug);
            return (
              <div key={p.id} className="list-row">
                <div>
                  <strong>{p.title || t.english}</strong>{p.local && <span className="badge badge-amber"> on this device</span>}
                  <div><Urdu>{t.urdu}</Urdu> <span className="muted">· {t.english}</span></div>
                </div>
                <div className="row-actions">
                  <SpeakBtn english={t.english} urdu={t.urdu} />
                  <button className="btn btn-danger btn-sm" onClick={() => remove(p)}>Delete</button>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </>
  );
}

function Emergency() {
  const [items, setItems] = useState(FALLBACK_EMERGENCY);
  const [offline, setOffline] = useState(false);
  const [shown, setShown] = useState(null);

  useEffect(() => {
    api('/api/emergency')
      .then((d) => { const list = asArray(d, 'phrases', 'items', 'emergency'); if (list.length) { setItems(list); setOffline(false); } })
      .catch(() => setOffline(true));
  }, []);

  const open = (item) => { setShown(item); speak(item.english, item.urdu); };

  return (
    <>
      <PageHead title="Emergency phrases" urdu="ہنگامی جملے" sub="Tap a card to speak it aloud and show it in large text." />
      {offline && <Banner kind="warn">Server unreachable — showing built-in emergency phrases so they always work.</Banner>}
      <div className="emergency-grid">
        {items.map((item, i) => (
          <button key={item.id || i} className="emergency-card" onClick={() => open(item)}>
            <span className="emergency-icon" aria-hidden="true">🚨</span>
            <Urdu className="emergency-urdu">{item.urdu}</Urdu>
            <span className="emergency-en">{item.english}</span>
            <span className="emergency-roman">{item.roman_urdu}</span>
            <span className="emergency-tap">Tap to speak 🔊</span>
          </button>
        ))}
      </div>
      {shown && (
        <div className="overlay" role="dialog" aria-modal="true" onClick={() => setShown(null)}>
          <div className="overlay-card" onClick={(e) => e.stopPropagation()}>
            <Urdu className="overlay-urdu">{shown.urdu}</Urdu>
            <div className="overlay-en">{shown.english}</div>
            <div className="muted">{shown.roman_urdu}</div>
            <div className="row-actions center">
              <SpeakBtn english={shown.english} urdu={shown.urdu} label="🔊 Speak again" className="btn btn-amber" />
              <button className="btn btn-primary" onClick={() => setShown(null)}>Close</button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

function Contribute({ signs, user }) {
  const [slug, setSlug] = useState(signs[0]?.slug || 'hello');
  const [frames, setFrames] = useState(null);
  const [paste, setPaste] = useState('');
  const [usePaste, setUsePaste] = useState(false);
  const [consent, setConsent] = useState(false);
  const [mine, setMine] = useState([]);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);

  const loadMine = useCallback(async () => {
    try {
      const data = await api('/api/contribute/mine');
      setMine(asArray(data, 'contributions', 'items'));
    } catch { setMine([]); }
  }, []);
  useEffect(() => { loadMine(); }, [loadMine]);
  useEffect(() => { if (!signs.some((s) => s.slug === slug) && signs[0]) setSlug(signs[0].slug); }, [signs, slug]);

  const submit = async () => {
    setError(''); setNotice('');
    if (!consent) { setError('Please tick the consent box — contributions are only accepted with consent.'); return; }
    let payloadFrames = frames;
    if (usePaste) {
      try {
        payloadFrames = JSON.parse(paste);
        if (!Array.isArray(payloadFrames) || !payloadFrames.every((f) => Array.isArray(f) && f.length === 126)) {
          throw new Error('Frames must be an array of 126-number arrays.');
        }
      } catch (err) { setError(`Invalid frames JSON: ${err.message}`); return; }
    }
    if (!payloadFrames?.length) { setError('Generate a demo sequence or paste frames JSON first.'); return; }
    setBusy(true);
    try {
      await api('/api/contribute', {
        method: 'POST',
        body: JSON.stringify({ sign_slug: slug, frames: payloadFrames, consent: true }),
      });
      setNotice('Thank you! Your contribution was submitted for review.');
      setFrames(null); setPaste(''); setConsent(false);
      loadMine();
    } catch (err) { setError(err.message); } finally { setBusy(false); }
  };

  return (
    <>
      <PageHead title="Contribute a sign" urdu="تعاون کریں" sub="Help grow real PSL data — with consent, reviewed by admins before training." />
      <div className="grid-2">
        <section className="card">
          <label>Sign
            <select value={slug} onChange={(e) => { setSlug(e.target.value); setFrames(null); }}>
              {signs.map((s) => <option key={s.slug} value={s.slug}>{s.english} — {s.category}</option>)}
            </select>
          </label>
          <div className="chip-row">
            <button className={`btn btn-chip ${!usePaste ? 'selected' : ''}`} onClick={() => setUsePaste(false)}>Demo sequence</button>
            <button className={`btn btn-chip ${usePaste ? 'selected' : ''}`} onClick={() => setUsePaste(true)}>Paste frames JSON</button>
          </div>
          {!usePaste ? (
            <>
              <p className="muted small">
                In the full version you record with the camera and MediaPipe extracts landmarks on-device.
                Here you can generate a labelled synthetic demo sequence (30×126) to test the contribution pipeline.
              </p>
              <button className="btn btn-ghost" onClick={() => setFrames(generateDemoSequence(slug))}>
                {frames ? 'Regenerate demo sequence' : 'Generate demo sequence'}
              </button>
              {frames && <p className="muted small">✓ {frames.length} frames × {frames[0].length} values ready for “{titleCase(slug)}” (synthetic demo).</p>}
            </>
          ) : (
            <label>Frames JSON — array of 126-number frames
              <textarea rows={6} value={paste} onChange={(e) => setPaste(e.target.value)} placeholder="[[0.1, 0.2, … ×126], …]" />
            </label>
          )}
          <label className="consent">
            <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
            <span>I consent to this landmark sequence being stored and used to train IsharaAI's PSL model. No video is uploaded — only hand landmark numbers.</span>
          </label>
          <Banner kind="error">{error}</Banner>
          <Banner kind="success">{notice}</Banner>
          <button className="btn btn-primary" disabled={busy || !consent} onClick={submit}>{busy ? 'Submitting…' : 'Submit contribution'}</button>
        </section>
        <section className="card">
          <h3>My contributions</h3>
          {mine.length === 0 && <p className="muted">No contributions yet (or the server is unreachable).</p>}
          <div className="list">
            {mine.map((c, i) => (
              <div key={c.id || i} className="list-row">
                <div>
                  <strong>{c.english || titleCase(c.sign_slug || c.slug)}</strong>
                  <div className="muted small">{c.created_at ? new Date(c.created_at).toLocaleString() : ''}</div>
                </div>
                <span className={`badge badge-status-${c.status || 'pending'}`}>{c.status || 'pending'}</span>
              </div>
            ))}
          </div>
        </section>
      </div>
      {user.is_admin && <AdminPanel />}
    </>
  );
}

function AdminPanel() {
  const [stats, setStats] = useState(null);
  const [items, setItems] = useState([]);
  const [status, setStatus] = useState('pending');
  const [error, setError] = useState('');
  const [busyId, setBusyId] = useState(null);

  const load = useCallback(async () => {
    setError('');
    try {
      const [s, c] = await Promise.all([
        api('/api/admin/stats').catch(() => null),
        api(`/api/admin/contributions?status=${encodeURIComponent(status)}`),
      ]);
      setStats(s);
      setItems(asArray(c, 'contributions', 'items'));
    } catch (err) { setError(err.message); setItems([]); }
  }, [status]);
  useEffect(() => { load(); }, [load]);

  const review = async (id, decision) => {
    setBusyId(id); setError('');
    try {
      await api(`/api/admin/contributions/${id}/review`, { method: 'POST', body: JSON.stringify({ decision }) });
      setItems(items.filter((c) => c.id !== id));
      load();
    } catch (err) { setError(err.message); } finally { setBusyId(null); }
  };

  const statEntries = stats ? Object.entries(stats).filter(([, v]) => ['number', 'string'].includes(typeof v)) : [];
  return (
    <section className="card admin-card">
      <h2>🛡️ Admin <Urdu className="h-urdu">انتظامیہ</Urdu></h2>
      <Banner kind="error">{error}</Banner>
      {statEntries.length > 0 ? (
        <div className="stat-row">
          {statEntries.slice(0, 6).map(([k, v]) => (
            <div key={k} className="card stat"><span>{v}</span><label>{titleCase(k)}</label></div>
          ))}
        </div>
      ) : <p className="muted">Stats unavailable (server may be waking up).</p>}
      <div className="toolbar">
        <h3>Contributions</h3>
        <div className="chip-row">
          {['pending', 'approved', 'rejected', 'all'].map((s) => (
            <button key={s} className={`btn btn-chip ${status === s ? 'selected' : ''}`} onClick={() => setStatus(s)}>{titleCase(s)}</button>
          ))}
        </div>
      </div>
      {items.length === 0 && <p className="muted">No {status} contributions.</p>}
      <div className="list">
        {items.map((c) => (
          <div key={c.id} className="list-row">
            <div>
              <strong>{c.english || titleCase(c.sign_slug || c.slug)}</strong>
              <div className="muted small">
                #{c.id}{c.user_email ? ` · ${c.user_email}` : ''}{c.frames_count || c.frame_count ? ` · ${c.frames_count || c.frame_count} frames` : ''}
                {c.created_at ? ` · ${new Date(c.created_at).toLocaleString()}` : ''}
              </div>
            </div>
            <div className="row-actions">
              <span className={`badge badge-status-${c.status || 'pending'}`}>{c.status || 'pending'}</span>
              <button className="btn btn-primary btn-sm" disabled={busyId === c.id} onClick={() => review(c.id, 'approved')}>Approve</button>
              <button className="btn btn-danger btn-sm" disabled={busyId === c.id} onClick={() => review(c.id, 'rejected')}>Reject</button>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

function Progress({ goLearn }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api('/api/learn/progress')
      .then(setData)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  const byCategory = useMemo(() => {
    const raw = data?.by_category || data?.categories || data?.category_progress || {};
    if (Array.isArray(raw)) return raw.map((c) => ({ name: c.category || c.name, accuracy: c.accuracy, attempts: c.attempts ?? c.total }));
    return Object.entries(raw).map(([name, v]) => (typeof v === 'number'
      ? { name, accuracy: v, attempts: null }
      : { name, accuracy: v.accuracy, attempts: v.attempts ?? v.total }));
  }, [data]);

  return (
    <>
      <PageHead title="Your progress" urdu="پیش رفت" sub="Quiz attempts, accuracy and streak — keep the streak alive!" />
      {loading && <div className="card"><p className="muted">Loading progress…</p></div>}
      <Banner kind="error">{error && `${error} Progress will appear once the server is reachable and you have taken a quiz.`}</Banner>
      {data && (
        <>
          <section className="stat-row">
            <div className="card stat"><span>{data.attempts ?? data.total_attempts ?? data.quizzes_taken ?? 0}</span><label>Attempts</label></div>
            <div className="card stat"><span>{pct(data.accuracy)}%</span><label>Accuracy</label></div>
            <div className="card stat"><span>{data.streak ?? data.current_streak ?? 0} 🔥</span><label>Day streak</label></div>
            {(data.correct ?? data.total_correct) != null && (
              <div className="card stat"><span>{data.correct ?? data.total_correct}</span><label>Correct answers</label></div>
            )}
          </section>
          <section className="card">
            <h3>Accuracy by category</h3>
            {byCategory.length === 0
              ? <p className="muted">No category data yet — take a quiz to start building your progress.</p>
              : byCategory.map((c) => (
                <div key={c.name} className="conf-row">
                  <span className="conf-label">{c.name}{c.attempts != null ? ` (${c.attempts})` : ''}</span>
                  <span className="conf-track"><span className="conf-fill" style={{ width: `${pct(c.accuracy)}%` }} /></span>
                  <span className="conf-val">{pct(c.accuracy)}%</span>
                </div>
              ))}
            <button className="btn btn-primary" onClick={goLearn}>Take a quiz</button>
          </section>
        </>
      )}
      {!loading && !data && (
        <section className="card">
          <p className="muted">No progress to show yet.</p>
          <button className="btn btn-primary" onClick={goLearn}>Go to Learn &amp; take a quiz</button>
        </section>
      )}
    </>
  );
}
