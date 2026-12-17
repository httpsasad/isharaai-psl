# IsharaAI Frontend

React + Vite web app for IsharaAI (Pakistan Sign Language recognition & learning).

## Run

```bash
npm install
npm run dev      # http://localhost:5175 (proxies /api and /health to localhost:8000)
npm run build    # production build into dist/ (same-origin API, no localhost)
npm run preview  # preview the production build on port 5175
```

Set `VITE_API_URL` at build time only if the API is hosted on a different origin.

## Pages

- **Login** — demo account prefilled (`demo@isharaai.pk` / `Demo123!`, labelled demo; admin `admin@isharaai.pk` / `Admin123!`). Offline demo mode explores the UI without a backend.
- **Recognize** — primary: real static PSL alphabet recognition from a photo (drag/drop, file picker, or webcam snapshot → `POST /api/recognize/image` multipart). Predicted Urdu letter (RTL), letter name, top-3 confidence bars, Speak (Web Speech, ur-PK preferred). 503 model-not-available handled honestly. Secondary: dynamic-signs section labelled “pipeline ready, real dynamic dataset collection in progress” with demo-sequence pipeline tests to `POST /api/recognize`.
- **Learn** — category grid of sign cards (English/Urdu/Roman/description), lessons, quiz (category + mode, 4 options, immediate feedback, final score, offline practice fallback), progress summary.
- **Phrases** — searchable sign picker, sequence chips, save/list/speak/delete (local fallback if server unreachable, labelled).
- **Emergency** — large high-contrast tap-to-speak cards with fullscreen-style large-text overlay; built-in phrases work offline.
- **Contribute** — sign picker, demo-sequence generator or pasted 126-float frames JSON, required consent checkbox, my contributions with status.
- **Progress** — attempts, accuracy, streak, by-category bars.
- **Admin** (admins only) — stats cards, contribution review (approve/reject) with status filter.

Design: deep teal/emerald + warm amber, Noto Nastaliq Urdu (Google Fonts, system-font fallback), RTL Urdu spans, responsive (sidebar collapses to top nav on mobile). All API errors surface honest messages; a small labelled offline demo catalog keeps pages rendering when the backend is waking/not running.
