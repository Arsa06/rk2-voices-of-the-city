"""Self-contained interactive web testing UI served at GET / (zero external CDN assets)."""

from __future__ import annotations

INDEX_HTML: str = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Voices of the City — Multilingual Citizen Feedback Router</title>
  <style>
    :root {
      --navy: #0F3D3E;
      --forest-mid: #134E4A;
      --forest-dark: #042F2E;
      --teal: #0D9488;
      --blue: #14B8A6;
      --bg: #F4F9F8;
      --card: #FFFFFF;
      --border: #CBE2DF;
      --text: #0F172A;
      --muted: #475569;
      --urgent-bg: #FEF2F2;
      --urgent-fg: #B91C1C;
      --urgent-bd: #FECACA;
      --std-bg: #F0FDFA;
      --std-fg: #0F766E;
      --std-bd: #99F6E4;
      --warn-bg: #FFFBEB;
      --warn-bd: #FDE68A;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "DejaVu Sans", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    header {
      background: linear-gradient(135deg, #134E4A 0%, #0F3D3E 52%, #042F2E 100%);
      color: #FFFFFF;
      border-bottom: 4px solid #14B8A6;
      padding: 16px 24px;
    }
    .header-inner {
      max-width: 1140px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    h1 {
      margin: 0;
      font-size: 1.28rem;
      letter-spacing: -0.01em;
    }
    .subtitle {
      margin: 3px 0 0;
      font-size: 0.85rem;
      color: #CBD5E1;
    }
    .header-badges {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
      background: rgba(255, 255, 255, 0.12);
      color: #F8FAFC;
      text-decoration: none;
      border: 1px solid rgba(255, 255, 255, 0.22);
    }
    .pill:hover { background: rgba(255, 255, 255, 0.22); }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #2DD4BF;
      display: inline-block;
    }
    main {
      max-width: 1140px;
      margin: 22px auto;
      padding: 0 18px 28px;
      display: grid;
      grid-template-columns: 1.05fr 0.95fr;
      gap: 18px;
    }
    @media (max-width: 880px) {
      main { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px 20px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .card-title {
      margin: 0 0 12px;
      font-size: 1rem;
      color: var(--navy);
      font-weight: 700;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .presets {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
      margin-bottom: 12px;
    }
    .preset-btn {
      background: #ECFDF5;
      color: var(--navy);
      border: 1px solid #A7F3D0;
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
    }
    .preset-btn:hover { background: #D1FAE5; }
    label.field-label {
      display: block;
      font-size: 0.8rem;
      font-weight: 700;
      color: var(--muted);
      margin: 10px 0 5px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    textarea {
      width: 100%;
      min-height: 96px;
      resize: vertical;
      padding: 10px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-family: inherit;
      font-size: 0.94rem;
      color: var(--text);
    }
    textarea:focus, select:focus {
      outline: 2px solid rgba(13, 148, 136, 0.3);
      border-color: var(--teal);
    }
    .controls-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 6px;
    }
    @media (max-width: 560px) {
      .controls-grid { grid-template-columns: 1fr; }
    }
    select {
      width: 100%;
      padding: 8px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      font-size: 0.88rem;
      background: #FFFFFF;
      color: var(--text);
    }
    .mode-group {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 6px;
    }
    .mode-option {
      display: flex;
      align-items: flex-start;
      gap: 8px;
      padding: 9px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      cursor: pointer;
      background: #F8FAFC;
      font-size: 0.83rem;
    }
    .mode-option.active {
      border-color: var(--teal);
      background: var(--std-bg);
    }
    .mode-option.disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }
    .mode-option strong { display: block; color: var(--navy); font-size: 0.84rem; }
    .mode-option span { color: var(--muted); font-size: 0.76rem; }
    .actions {
      display: flex;
      gap: 10px;
      margin-top: 16px;
      flex-wrap: wrap;
    }
    .btn-primary {
      flex: 1 1 160px;
      background: var(--teal);
      color: #FFFFFF;
      border: none;
      border-radius: 8px;
      padding: 10px 16px;
      font-size: 0.92rem;
      font-weight: 700;
      cursor: pointer;
    }
    .btn-primary:hover { background: var(--navy); }
    .btn-secondary {
      flex: 1 1 160px;
      background: linear-gradient(135deg, #134E4A, #042F2E);
      color: #FFFFFF;
      border: none;
      border-radius: 8px;
      padding: 10px 16px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-secondary:hover { background: #042F2E; }
    .btn-primary:disabled, .btn-secondary:disabled {
      opacity: 0.6;
      cursor: wait;
    }
    .result-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    .topic-name {
      font-size: 1.4rem;
      font-weight: 800;
      color: var(--navy);
      text-transform: capitalize;
    }
    .queue-badge {
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 800;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }
    .queue-urgent {
      background: var(--urgent-bg);
      color: var(--urgent-fg);
      border: 1px solid var(--urgent-bd);
    }
    .queue-standard {
      background: var(--std-bg);
      color: var(--std-fg);
      border: 1px solid var(--std-bd);
    }
    .meta-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin: 12px 0;
    }
    @media (max-width: 520px) {
      .meta-grid { grid-template-columns: repeat(2, 1fr); }
    }
    .meta-box {
      background: #F8FAFC;
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 7px 9px;
    }
    .meta-box .k {
      font-size: 0.7rem;
      text-transform: uppercase;
      color: var(--muted);
      font-weight: 700;
    }
    .meta-box .v {
      font-size: 0.84rem;
      font-weight: 700;
      color: var(--text);
      margin-top: 2px;
      word-break: break-word;
    }
    .probs-list { margin-top: 10px; }
    .prob-row {
      display: grid;
      grid-template-columns: 122px 1fr 48px;
      align-items: center;
      gap: 8px;
      margin-bottom: 7px;
      font-size: 0.82rem;
    }
    .prob-bar-wrap {
      background: #E2E8F0;
      border-radius: 999px;
      height: 10px;
      overflow: hidden;
    }
    .prob-bar-fill {
      height: 100%;
      background: #2DD4BF;
      border-radius: 999px;
      transition: width 0.25s ease;
    }
    .prob-bar-fill.top { background: var(--navy); }
    .disclaimer {
      margin-top: 12px;
      padding: 9px 11px;
      border-radius: 8px;
      background: var(--warn-bg);
      border: 1px solid var(--warn-bd);
      font-size: 0.78rem;
      color: #78350F;
    }
    .compare-box {
      margin-top: 14px;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .compare-card {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      background: #F8FAFC;
      font-size: 0.81rem;
    }
    .compare-card h4 {
      margin: 0 0 6px;
      color: var(--navy);
      font-size: 0.84rem;
    }
    .error-banner {
      display: none;
      margin-top: 10px;
      padding: 9px 11px;
      border-radius: 8px;
      background: var(--urgent-bg);
      border: 1px solid var(--urgent-bd);
      color: var(--urgent-fg);
      font-size: 0.82rem;
      font-weight: 600;
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div>
        <h1>Voices of the City — Multilingual Citizen Feedback Router</h1>
        <p class="subtitle">ML II RK2 (Variant 3) · Fairness-Audited Triage API &amp; Stage 3 Language-Centered Router</p>
      </div>
      <div class="header-badges">
        <span class="pill" id="healthPill"><span class="dot"></span><span id="healthText">Checking API...</span></span>
        <a class="pill" href="/docs" target="_blank" rel="noopener">Swagger /docs</a>
      </div>
    </div>
  </header>

  <main>
    <section class="card">
      <h2 class="card-title">1. Citizen Message Input</h2>
      <div class="presets" id="presetBar">
        <button type="button" class="preset-btn" data-lang="kk" data-text="Дәрігерлер мен ауруханаларда жедел жәрдем қызметі күшейтілді.">KK Urgent (Health)</button>
        <button type="button" class="preset-btn" data-lang="en" data-text="Severe hospital emergency crowding and medicine shortage reported downtown.">EN Urgent (Health)</button>
        <button type="button" class="preset-btn" data-lang="ru" data-text="Национальная сборная выиграла важный футбольный матч на стадионе.">RU Sports</button>
        <button type="button" class="preset-btn" data-lang="de" data-text="Neue wissenschaftliche Entdeckungen in der Medizin und Computertechnik.">DE Sci/Tech</button>
        <button type="button" class="preset-btn" data-lang="kk" data-text="Қала тұрғындары жаңа заң жобасы мен әкімдік шешіміне наразылық білдірді.">KK Urgent (Politics)</button>
      </div>

      <label class="field-label" for="msgInput">Citizen Message (en / ru / kk / de)</label>
      <textarea id="msgInput" maxlength="2000">Дәрігерлер мен ауруханаларда жедел жәрдем қызметі күшейтілді.</textarea>

      <div class="controls-grid">
        <div>
          <label class="field-label" for="langHint">Language Hint</label>
          <select id="langHint">
            <option value="">Auto-detect (char probe)</option>
            <option value="kk">Kazakh (kk)</option>
            <option value="ru">Russian (ru)</option>
            <option value="en">English (en)</option>
            <option value="de">German (de)</option>
          </select>
        </div>
        <div>
          <label class="field-label" for="modelVer">Router Model Version</label>
          <select id="modelVer">
            <option value="v1">v1.0-fair-mitigated (Default)</option>
            <option value="v0">v0.9-raw-baseline (Rollback)</option>
          </select>
        </div>
      </div>

      <label class="field-label">Inference Engine</label>
      <div class="mode-group">
        <label class="mode-option active" id="optTfidf">
          <input type="radio" name="engine" value="tfidf" checked />
          <div>
            <strong>Fast TF-IDF</strong>
            <span>1 MB container · &lt;15 ms</span>
          </div>
        </label>
        <label class="mode-option" id="optMinilm">
          <input type="radio" name="engine" value="minilm" id="radioMinilm" />
          <div>
            <strong>Live MiniLM-384D</strong>
            <span id="minilmNote">Stage 3 centering + 384D vector</span>
          </div>
        </label>
      </div>

      <div class="actions">
        <button type="button" class="btn-primary" id="routeBtn">Route Message</button>
        <button type="button" class="btn-secondary" id="compareBtn">Compare v1 vs v0</button>
      </div>
      <div class="error-banner" id="errorBanner"></div>
    </section>

    <section class="card">
      <h2 class="card-title">2. Triage Routing Decision</h2>
      <div class="result-head">
        <div class="topic-name" id="predTopic">—</div>
        <div class="queue-badge queue-standard" id="queueBadge">WAITING</div>
      </div>

      <div class="meta-grid">
        <div class="meta-box"><div class="k">Confidence</div><div class="v" id="metaConf">—</div></div>
        <div class="meta-box"><div class="k">Script</div><div class="v" id="metaScript">—</div></div>
        <div class="meta-box"><div class="k">Engine</div><div class="v" id="metaMode">—</div></div>
        <div class="meta-box"><div class="k">Version / ms</div><div class="v" id="metaVerLat">—</div></div>
      </div>

      <label class="field-label">Topic Probability Distribution (7 Classes)</label>
      <div class="probs-list" id="probsList"></div>

      <div class="compare-box" id="compareBox" style="display: none;">
        <div class="compare-card" id="cmpV1"></div>
        <div class="compare-card" id="cmpV0"></div>
      </div>

      <div class="disclaimer" id="disclaimerBox">
        Automated triage assistance only. Human review is mandatory before acting on urgent health/politics queues.
      </div>
    </section>
  </main>

  <script>
    const msgInput = document.getElementById("msgInput");
    const langHint = document.getElementById("langHint");
    const modelVer = document.getElementById("modelVer");
    const routeBtn = document.getElementById("routeBtn");
    const compareBtn = document.getElementById("compareBtn");
    const errorBanner = document.getElementById("errorBanner");
    const optTfidf = document.getElementById("optTfidf");
    const optMinilm = document.getElementById("optMinilm");
    const radioMinilm = document.getElementById("radioMinilm");
    const minilmNote = document.getElementById("minilmNote");

    function selectedEngine() {
      const el = document.querySelector('input[name="engine"]:checked');
      return el ? el.value : "tfidf";
    }

    document.querySelectorAll('input[name="engine"]').forEach((r) => {
      r.addEventListener("change", () => {
        optTfidf.classList.toggle("active", selectedEngine() === "tfidf");
        optMinilm.classList.toggle("active", selectedEngine() === "minilm");
      });
    });

    document.getElementById("presetBar").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".preset-btn");
      if (!btn) return;
      msgInput.value = btn.dataset.text || "";
      langHint.value = btn.dataset.lang || "";
      runSingle();
    });

    function showError(msg) {
      if (!msg) {
        errorBanner.style.display = "none";
        errorBanner.textContent = "";
      } else {
        errorBanner.style.display = "block";
        errorBanner.textContent = msg;
      }
    }

    function renderResult(data) {
      document.getElementById("predTopic").textContent = data.predicted_topic;
      const badge = document.getElementById("queueBadge");
      const isUrgent = data.priority_queue === "urgent";
      badge.textContent = isUrgent ? "URGENT QUEUE" : "STANDARD QUEUE";
      badge.className = "queue-badge " + (isUrgent ? "queue-urgent" : "queue-standard");

      document.getElementById("metaConf").textContent = (data.confidence * 100).toFixed(1) + "%";
      document.getElementById("metaScript").textContent = data.detected_script;
      document.getElementById("metaMode").textContent = data.inference_mode;
      document.getElementById("metaVerLat").textContent =
        data.model_version.replace("-fair-mitigated", "").replace("-raw-baseline", "") + " · " + data.latency_ms.toFixed(1) + " ms";
      document.getElementById("disclaimerBox").textContent = data.disclaimer;

      const list = document.getElementById("probsList");
      list.innerHTML = "";
      const entries = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
      entries.forEach(([topic, prob], idx) => {
        const row = document.createElement("div");
        row.className = "prob-row";

        const lbl = document.createElement("span");
        lbl.textContent = topic;
        lbl.style.fontWeight = idx === 0 ? "700" : "500";

        const wrap = document.createElement("div");
        wrap.className = "prob-bar-wrap";
        const fill = document.createElement("div");
        fill.className = "prob-bar-fill" + (idx === 0 ? " top" : "");
        fill.style.width = Math.max(2, prob * 100).toFixed(1) + "%";
        wrap.appendChild(fill);

        const pct = document.createElement("span");
        pct.textContent = (prob * 100).toFixed(1) + "%";
        pct.style.textAlign = "right";
        pct.style.fontWeight = idx === 0 ? "700" : "500";

        row.append(lbl, wrap, pct);
        list.appendChild(row);
      });
    }

    async function callPredict(verOverride) {
      const payload = {
        text: msgInput.value,
        use_minilm: selectedEngine() === "minilm",
        model_version: verOverride || modelVer.value,
      };
      if (langHint.value) payload.lang_hint = langHint.value;

      const resp = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await resp.json();
      if (!resp.ok) {
        const msg = body.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : "Request failed";
        throw new Error(msg);
      }
      return body;
    }

    async function runSingle() {
      showError("");
      document.getElementById("compareBox").style.display = "none";
      routeBtn.disabled = true;
      try {
        const data = await callPredict(null);
        renderResult(data);
      } catch (err) {
        showError(String(err.message || err));
      } finally {
        routeBtn.disabled = false;
      }
    }

    function fillCompareCard(el, title, data) {
      el.innerHTML = "";
      const h = document.createElement("h4");
      h.textContent = title;
      const p1 = document.createElement("div");
      p1.textContent = "Topic: " + data.predicted_topic + " (" + (data.confidence * 100).toFixed(1) + "%)";
      p1.style.fontWeight = "700";
      const p2 = document.createElement("div");
      p2.textContent = "Queue: " + data.priority_queue.toUpperCase() + " · Mode: " + data.inference_mode;
      const p3 = document.createElement("div");
      p3.textContent = "Latency: " + data.latency_ms.toFixed(1) + " ms";
      el.append(h, p1, p2, p3);
    }

    async function runCompare() {
      showError("");
      compareBtn.disabled = true;
      try {
        const [d1, d0] = await Promise.all([callPredict("v1"), callPredict("v0")]);
        renderResult(d1);
        const box = document.getElementById("compareBox");
        box.style.display = "grid";
        fillCompareCard(document.getElementById("cmpV1"), "v1.0-fair-mitigated", d1);
        fillCompareCard(document.getElementById("cmpV0"), "v0.9-raw-baseline", d0);
      } catch (err) {
        showError(String(err.message || err));
      } finally {
        compareBtn.disabled = false;
      }
    }

    routeBtn.addEventListener("click", runSingle);
    compareBtn.addEventListener("click", runCompare);

    (async function init() {
      try {
        const [rH, rI] = await Promise.all([fetch("/health"), fetch("/model-info")]);
        const h = await rH.json();
        const info = await rI.json();
        document.getElementById("healthText").textContent = "Healthy · " + h.model_version;
        if (!info.minilm_available) {
          radioMinilm.disabled = true;
          optMinilm.classList.add("disabled");
          minilmNote.textContent = "Local PyTorch only (disabled in lean container)";
        }
      } catch (e) {
        document.getElementById("healthText").textContent = "API check failed";
      }
      runSingle();
    })();
  </script>
</body>
</html>
"""
