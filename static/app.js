/* Feathersight — page behaviour, charts, demo and gallery.
   Consumes the same payload the server has always returned; adds nothing the backend must send. */

(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const THEME_KEY = 'feathersight-theme';
  const RUN_TIMEOUT_MS = 150000;
  const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const state = { payload: null, index: 0, playing: false, timer: null, file: null, busy: false };

  /* ------------------------------------------------------------------ theme */

  function applyTheme(t) {
    const theme = t === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', theme);
    document.documentElement.style.colorScheme = theme;
    const btn = $('theme-toggle');
    const next = theme === 'dark' ? 'light' : 'dark';
    if (btn) {
      btn.setAttribute('aria-pressed', String(theme === 'light'));
      btn.setAttribute('aria-label', 'Switch to ' + next + ' theme');
      btn.title = 'Switch to ' + next + ' theme';
      const label = btn.querySelector('.theme-label');
      if (label) label.textContent = theme;
    }
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', theme === 'light' ? '#f4f2ee' : '#0a0c11');
  }

  applyTheme(document.documentElement.getAttribute('data-theme') || 'dark');

  const themeBtn = $('theme-toggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      const next = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
      applyTheme(next);
      try { localStorage.setItem(THEME_KEY, next); } catch (e) { /* private mode */ }
    });
  }

  window.addEventListener('storage', (e) => {
    if (e.key === THEME_KEY && (e.newValue === 'light' || e.newValue === 'dark')) applyTheme(e.newValue);
  });

  /* --------------------------------------------------------- nav + progress */

  const nav = $('nav');
  const progressBar = $('scroll-progress');
  function onScroll() {
    const y = window.scrollY || document.documentElement.scrollTop;
    if (nav) nav.classList.toggle('is-stuck', y > 8);
    if (progressBar) {
      const h = document.documentElement.scrollHeight - window.innerHeight;
      progressBar.style.width = (h > 0 ? Math.min(100, (y / h) * 100) : 0) + '%';
    }
  }
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  /* --------------------------------------------------------------- helpers */

  const fmt = (ms) => ((ms || 0) / 1000).toFixed(2);
  const clamp01 = (x) => Math.max(0, Math.min(1, x));

  function svgEl(name, attrs, text) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', name);
    if (attrs) for (const k in attrs) el.setAttribute(k, attrs[k]);
    if (text != null) el.textContent = text;
    return el;
  }

  function easeOutCubic(t) { return 1 - Math.pow(1 - t, 3); }

  function countUp(el) {
    const target = parseFloat(el.dataset.count);
    if (!isFinite(target)) return;
    const dec = parseInt(el.dataset.dec || '0', 10);
    const done = () => { el.textContent = target.toFixed(dec); };
    if (reduced()) { done(); return; }
    // The markup already holds the final value: only overwrite it once frames are
    // actually being produced, so a throttled or paused tab never shows a zero.
    const dur = 1150;
    let t0 = null;
    let finished = false;
    const finish = () => { if (finished) return; finished = true; done(); };
    requestAnimationFrame(function step(now) {
      if (t0 === null) t0 = now;
      const p = clamp01((now - t0) / dur);
      el.textContent = (target * easeOutCubic(p)).toFixed(dec);
      if (p < 1) requestAnimationFrame(step); else finish();
    });
    setTimeout(finish, dur + 200);
  }

  function animatePanel(el) {
    el.querySelectorAll('[data-count]').forEach(countUp);
    el.querySelectorAll('[data-fill]').forEach((bar) => {
      const v = parseFloat(bar.dataset.fill);
      if (isFinite(v)) bar.style.width = Math.max(0, Math.min(100, v)) + '%';
    });
    el.querySelectorAll('[data-grow]').forEach((g) => g.classList.add('grow'));
  }

  /* --------------------------------------------------------------- reveals */

  const revealables = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window && !reduced()) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('is-in');
        animatePanel(entry.target);
        io.unobserve(entry.target);
      });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    revealables.forEach((el) => io.observe(el));
  } else {
    revealables.forEach((el) => { el.classList.add('is-in'); animatePanel(el); });
  }

  /* ---------------------------------------------------------------- charts */

  const DATA = {
    closed: { from: 67.15, to: 87.42, fromF1: 0.6701, toF1: 0.8744 },
    d1: { base1: 93.50, base5: 96.76, novel1: 90.10, novel5: 95.32 },
    d2: { base1: 89.73, base5: 95.09, novel1: 84.85, novel5: 92.05 }
  };

  const compact = () => window.innerWidth < 620;

  function closedChart() {
    const host = $('chart-closed');
    if (!host) return;
    const small = compact();
    const W = small ? 344 : 480, H = small ? 200 : 210;
    const padL = small ? 44 : 60;
    const xL = small ? 82 : 88, xR = small ? 296 : 396;
    const svg = svgEl('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Slope chart: top-1 accuracy rises from 67.15 percent with frozen prototypes to 87.42 percent with a fine-tuned backbone.' });
    const yOf = (v) => 168 - ((v - 60) / 35) * 130;
    const labelY = H - 16;

    [70, 80, 90].forEach((v) => {
      const y = yOf(v);
      svg.appendChild(svgEl('line', { x1: padL, y1: y, x2: W - 6, y2: y, stroke: 'var(--line)', 'stroke-width': 1, 'stroke-dasharray': '2 5' }));
      svg.appendChild(svgEl('text', { x: padL - 8, y: y + 4, 'text-anchor': 'end', fill: 'var(--ink-3)', 'font-size': 11, 'font-family': 'var(--mono)' }, v + '%'));
    });

    const yL = yOf(DATA.closed.from), yR = yOf(DATA.closed.to);
    svg.appendChild(svgEl('line', { x1: padL, y1: yL, x2: xL, y2: yL, stroke: 'var(--ink-3)', 'stroke-width': 1, 'stroke-dasharray': '2 4', 'stroke-opacity': '0.55' }));
    svg.appendChild(svgEl('line', { x1: xR, y1: yR, x2: W - 6, y2: yR, stroke: 'var(--accent)', 'stroke-width': 1, 'stroke-dasharray': '2 4', 'stroke-opacity': '0.45' }));

    const grad = svgEl('linearGradient', { id: 'slopeGrad', x1: '0', y1: '0', x2: '1', y2: '0' });
    grad.appendChild(svgEl('stop', { offset: '0%', 'stop-color': 'var(--ink-3)', 'stop-opacity': '0.9' }));
    grad.appendChild(svgEl('stop', { offset: '100%', 'stop-color': 'var(--accent)', 'stop-opacity': '1' }));
    const defs = svgEl('defs');
    defs.appendChild(grad);
    svg.appendChild(defs);

    const line = svgEl('line', {
      x1: xL, y1: yL, x2: xR, y2: yR, stroke: 'url(#slopeGrad)', 'stroke-width': 3,
      'stroke-linecap': 'round', pathLength: 1, 'stroke-dasharray': 1, 'stroke-dashoffset': reduced() ? 0 : 1,
      style: 'transition: stroke-dashoffset 1.1s cubic-bezier(.2,.8,.25,1)'
    });
    line.dataset.grow = '';
    svg.appendChild(line);

    svg.appendChild(svgEl('circle', { cx: xL, cy: yL, r: 5, fill: 'var(--bg)', stroke: 'var(--ink-3)', 'stroke-width': 2 }));
    svg.appendChild(svgEl('circle', { cx: xR, cy: yR, r: 6.5, fill: 'var(--accent)' }));
    svg.appendChild(svgEl('circle', { cx: xR, cy: yR, r: 13, fill: 'none', stroke: 'var(--accent)', 'stroke-opacity': '0.28', 'stroke-width': 1.4 }));

    svg.appendChild(svgEl('text', { x: xL, y: yL - 16, 'text-anchor': 'middle', fill: 'var(--ink-2)', 'font-size': 17, 'font-family': 'var(--serif)' }, '67.15%'));
    svg.appendChild(svgEl('text', { x: xR, y: yR - 18, 'text-anchor': 'middle', fill: 'var(--ink)', 'font-size': 20, 'font-family': 'var(--serif)' }, '87.42%'));
    svg.appendChild(svgEl('text', { x: xL, y: labelY, 'text-anchor': 'middle', fill: 'var(--ink-3)', 'font-size': 10.5, 'font-family': 'var(--mono)' }, 'frozen prototypes'));
    svg.appendChild(svgEl('text', { x: xR, y: labelY, 'text-anchor': 'middle', fill: 'var(--ink-3)', 'font-size': 10.5, 'font-family': 'var(--mono)' }, 'fine-tuned backbone'));

    host.appendChild(svg);
  }

  function radialChart() {
    const host = $('chart-radial');
    if (!host || host.querySelector('svg')) return;
    const pct = 99.86;
    const R = 42, C = 2 * Math.PI * R;
    const svg = svgEl('svg', { viewBox: '0 0 100 100', role: 'img', 'aria-label': 'Radial meter: parent classifier validation accuracy 99.86 percent.' });
    svg.appendChild(svgEl('circle', { cx: 50, cy: 50, r: R, fill: 'none', stroke: 'var(--line-strong)', 'stroke-width': 5 }));
    const arc = svgEl('circle', {
      cx: 50, cy: 50, r: R, fill: 'none', stroke: 'var(--accent)', 'stroke-width': 5, 'stroke-linecap': 'round',
      'stroke-dasharray': C, 'stroke-dashoffset': reduced() ? C * (1 - pct / 100) : C,
      style: 'transition: stroke-dashoffset 1.4s cubic-bezier(.2,.8,.25,1)'
    });
    svg.appendChild(arc);
    svg.appendChild(svgEl('circle', { cx: 50, cy: 50, r: 31, fill: 'none', stroke: 'var(--line)', 'stroke-width': 1, 'stroke-dasharray': '1 6' }));
    host.insertBefore(svg, host.firstChild);
    const target = C * (1 - pct / 100);
    const go = () => { arc.style.strokeDashoffset = target; };
    requestAnimationFrame(() => {
      const panel = host.closest('.panel');
      if (panel && panel.classList.contains('is-in')) { setTimeout(go, 120); return; }
      if (!('IntersectionObserver' in window)) { go(); return; }
      const obs = new IntersectionObserver((es) => {
        es.forEach((e) => { if (e.isIntersecting) { setTimeout(go, 140); obs.disconnect(); } });
      }, { threshold: 0.3 });
      obs.observe(host);
    });
  }

  function groupedChart() {
    const host = $('chart-grouped');
    if (!host) return;
    const small = compact();
    const series = [
      { key: 'd1', label: 'D1 · crop', color: 'var(--accent)' },
      { key: 'd2', label: 'D2 · segmented', color: 'var(--accent-2)' }
    ];
    const cats = [['base', '1-shot', 'base1'], ['base', '5-shot', 'base5'], ['novel', '1-shot', 'novel1'], ['novel', '5-shot', 'novel5']];

    if (small) {
      const W = 340, H = 452;
      const svg = svgEl('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Grouped bars: D1 scores 93.50 base 1-shot, 96.76 base 5-shot, 90.10 novel 1-shot, 95.32 novel 5-shot; D2 scores 89.73, 95.09, 84.85 and 92.05.' });
      series.forEach((se, si) => {
        const top = 44 + si * 212, bottom = top + 150;
        const yOf = (v) => bottom - (v / 100) * (bottom - top);
        svg.appendChild(svgEl('text', { x: 4, y: top - 14, fill: 'var(--ink-2)', 'font-size': 11.5, 'font-family': 'var(--mono)' }, se.label));
        [0, 50, 100].forEach((v) => {
          const y = yOf(v);
          svg.appendChild(svgEl('line', { x1: 34, y1: y, x2: W - 6, y2: y, stroke: 'var(--line)', 'stroke-width': 1, 'stroke-dasharray': v === 0 ? '' : '2 5' }));
          svg.appendChild(svgEl('text', { x: 30, y: y + 4, 'text-anchor': 'end', fill: 'var(--ink-3)', 'font-size': 10, 'font-family': 'var(--mono)' }, v + '%'));
        });
        const gw = (W - 6 - 34) / 4;
        cats.forEach((cat, i) => {
          const cx = 34 + gw * (i + 0.5);
          const v = DATA[se.key][cat[2]];
          const h = Math.max(2, (v / 100) * (bottom - top));
          const rect = svgEl('rect', {
            x: cx - 23, y: bottom - h, width: 46, height: h, rx: 3, fill: se.color, 'fill-opacity': '0.9',
            style: reduced() ? '' : 'transform-box: fill-box; transform-origin: bottom; transform: scaleY(0); transition: transform .9s cubic-bezier(.2,.8,.25,1)'
          });
          rect.dataset.grow = '';
          svg.appendChild(rect);
          svg.appendChild(svgEl('text', { x: cx, y: bottom - h - 7, 'text-anchor': 'middle', fill: 'var(--ink-2)', 'font-size': 11, 'font-family': 'var(--mono)' }, v.toFixed(2)));
          svg.appendChild(svgEl('text', { x: cx, y: bottom + 20, 'text-anchor': 'middle', fill: 'var(--ink-3)', 'font-size': 10.5, 'font-family': 'var(--mono)' }, cat[0]));
          svg.appendChild(svgEl('text', { x: cx, y: bottom + 34, 'text-anchor': 'middle', fill: 'var(--ink-2)', 'font-size': 10.5, 'font-family': 'var(--mono)' }, cat[1]));
        });
      });
      host.appendChild(svg);
      return;
    }

    const W = 480, H = 300;
    const svg = svgEl('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Grouped bars: D1 scores 93.50 base 1-shot, 96.76 base 5-shot, 90.10 novel 1-shot, 95.32 novel 5-shot; D2 scores 89.73, 95.09, 84.85 and 92.05.' });
    const top = 34, bottom = 240, left = 42, right = W - 8;
    const yOf = (v) => bottom - (v / 100) * (bottom - top);

    [0, 25, 50, 75, 100].forEach((v) => {
      const y = yOf(v);
      svg.appendChild(svgEl('line', { x1: left, y1: y, x2: right, y2: y, stroke: 'var(--line)', 'stroke-width': 1, 'stroke-dasharray': v === 0 ? '' : '2 5' }));
      svg.appendChild(svgEl('text', { x: left - 8, y: y + 4, 'text-anchor': 'end', fill: 'var(--ink-3)', 'font-size': 10.5, 'font-family': 'var(--mono)' }, v + '%'));
    });

    const gw = (right - left) / cats.length;
    const bw = 30, gap = 7;

    cats.forEach((cat, i) => {
      const cx = left + gw * (i + 0.5);
      const xa = cx - bw - gap / 2, xb = cx + gap / 2;
      [[xa, DATA.d1[cat[2]], 'var(--accent)'], [xb, DATA.d2[cat[2]], 'var(--accent-2)']].forEach(([x, v, fill]) => {
        const h = Math.max(2, (v / 100) * (bottom - top));
        const rect = svgEl('rect', {
          x: x, y: bottom - h, width: bw, height: h, rx: 3, fill: fill, 'fill-opacity': '0.9',
          style: reduced() ? '' : 'transform-box: fill-box; transform-origin: bottom; transform: scaleY(0); transition: transform .9s cubic-bezier(.2,.8,.25,1)'
        });
        rect.dataset.grow = '';
        svg.appendChild(rect);
        svg.appendChild(svgEl('text', { x: x + bw / 2, y: bottom - h - 7, 'text-anchor': 'middle', fill: 'var(--ink-2)', 'font-size': 10.5, 'font-family': 'var(--mono)' }, v.toFixed(2)));
      });
      svg.appendChild(svgEl('text', { x: cx, y: 264, 'text-anchor': 'middle', fill: 'var(--ink-3)', 'font-size': 11, 'font-family': 'var(--mono)' }, cat[0]));
      svg.appendChild(svgEl('text', { x: cx, y: 280, 'text-anchor': 'middle', fill: 'var(--ink-2)', 'font-size': 11, 'font-family': 'var(--mono)' }, cat[1]));
    });

    host.appendChild(svg);
  }

  // bars that grow when their panel is revealed
  const growStyle = document.createElement('style');
  growStyle.textContent = '[data-grow].grow { stroke-dashoffset: 0 !important; transform: scaleY(1) !important; }';
  document.head.appendChild(growStyle);

  function buildCharts() {
    const closed = $('chart-closed');
    if (closed) { closed.innerHTML = ''; closedChart(); }
    const grouped = $('chart-grouped');
    if (grouped) { grouped.innerHTML = ''; groupedChart(); }
    radialChart();
    document.querySelectorAll('#chart-closed [data-grow], #chart-grouped [data-grow]').forEach((g) => {
      const panel = g.closest('.panel');
      if (!panel || panel.classList.contains('is-in')) g.classList.add('grow');
    });
  }
  buildCharts();
  radialChart();
  let chartTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(chartTimer);
    chartTimer = setTimeout(() => {
      buildCharts();
      document.querySelectorAll('[data-fill]').forEach((b) => {
        const v = parseFloat(b.dataset.fill);
        if (isFinite(v)) b.style.width = Math.max(0, Math.min(100, v)) + '%';
      });
    }, 260);
  });

  /* ------------------------------------------------------------------ demo */

  const SHORT = { input: 'input', parent: 'parent', detect: 'detect', mask: 'mask', embed: 'embed', knn: 'species', threshold: 'thr' };

  function setStatus(text, isError) {
    const el = $('status');
    if (!el) return;
    el.textContent = text || '';
    el.classList.toggle('is-error', Boolean(isError));
  }

  function setBar(el, value) {
    if (!el) return;
    el.style.width = '0%';
    requestAnimationFrame(() => requestAnimationFrame(() => { el.style.width = value; }));
  }

  function setFile(file) {
    state.file = file || null;
    const fname = $('fname');
    const runBtn = $('run');
    if (fname) fname.textContent = file ? file.name + ' · ' + Math.round(file.size / 1024) + ' KB' : 'no image yet';
    if (runBtn) runBtn.disabled = !file || state.busy;
    const frame = $('frame');
    if (frame) frame.classList.remove('is-error');
    const img = $('viewer-img');
    if (file && img) {
      img.src = URL.createObjectURL(file);
      img.hidden = false;
      frame.classList.add('has-image');
      $('caption').textContent = 'ready to run';
      $('sub').textContent = 'one upload · three branches · seven cached frames';
      $('m1').textContent = '';
      $('m2').textContent = '';
      setStatus('image loaded · press run');
    } else {
      setStatus('');
    }
  }

  let busyTimer = null, busyStart = 0;

  function setBusy(on, note) {
    state.busy = on;
    const prog = $('progress');
    if (prog) prog.hidden = !on;
    const frame = $('frame');
    if (frame) frame.classList.toggle('is-busy', on);
    const status = $('status');
    if (status) status.setAttribute('aria-live', on ? 'off' : 'polite');
    const btn = $('run');
    if (btn) {
      btn.disabled = on || !state.file;
      btn.textContent = on ? 'Running' : 'Run';
    }
    if (on) {
      $('caption').textContent = 'running the pipeline';
      $('sub').textContent = 'all three branches run once · frames appear when it finishes';
      $('m1').textContent = '';
      $('m2').textContent = '';
      busyStart = performance.now();
      setStatus('running the pipeline · 0.0 s');
      clearInterval(busyTimer);
      busyTimer = setInterval(() => {
        const s = (performance.now() - busyStart) / 1000;
        setStatus('running the pipeline · ' + s.toFixed(1) + ' s');
      }, 100);
    } else {
      clearInterval(busyTimer);
      busyTimer = null;
      setStatus(note || '');
    }
  }

  async function runPipeline() {
    if (!state.file || state.busy) return;
    const body = new FormData();
    body.append('file', state.file);
    const ctl = new AbortController();
    const guard = setTimeout(() => ctl.abort(), RUN_TIMEOUT_MS);
    let note = '';

    setBusy(true);
    $('frame').classList.remove('is-error');
    try {
      const res = await fetch('/run', { method: 'POST', body, signal: ctl.signal });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || 'HTTP ' + res.status);
      render(data, { autoplay: true });
      note = 'done in ' + fmt(data.total_ms) + ' s · ' + data.stages.length + ' cached frames';
    } catch (err) {
      const aborted = err && err.name === 'AbortError';
      const msg = aborted
        ? 'the run took longer than ' + RUN_TIMEOUT_MS / 1000 + ' s and was stopped'
        : String((err && err.message) || err);
      $('frame').classList.add('is-error');
      $('caption').textContent = 'run failed';
      $('sub').textContent = msg.length > 110 ? msg.slice(0, 110).trimEnd() + '…' : msg;
      $('m1').textContent = '';
      $('m2').textContent = '';
      note = 'run failed · ' + msg;
    } finally {
      clearTimeout(guard);
      setBusy(false, note);
      const s = $('status');
      if (s) s.classList.toggle('is-error', note.indexOf('failed') === 0);
    }
  }

  function render(p, opts) {
    if (!p || !p.stages || !p.stages.length) return;
    state.payload = p;
    const timeline = $('timeline');
    if (timeline) timeline.classList.add('has-run');
    const pill = $('run-pill');
    if (pill) { pill.hidden = false; pill.textContent = 'run #' + p.run_id + ' · ' + fmt(p.total_ms) + ' s'; }
    if ($('clock-total')) $('clock-total').textContent = fmt(p.total_ms);
    if ($('tl-total')) $('tl-total').textContent = fmt(p.total_ms) + ' s';

    const list = $('stage-list');
    list.innerHTML = '';
    p.stages.forEach((s, i) => {
      const li = document.createElement('li');
      li.className = 'stage-row' + (i === state.index ? ' active' : '');
      li.dataset.i = i;
      const num = document.createElement('span');
      num.className = 'stage-num';
      num.textContent = String(i + 1).padStart(2, '0');
      const mid = document.createElement('span');
      const nm = document.createElement('span');
      nm.className = 'stage-name';
      nm.textContent = s.name;
      const dt = document.createElement('div');
      dt.className = 'stage-detail';
      dt.textContent = s.detail;
      mid.appendChild(nm);
      mid.appendChild(dt);
      const ms = document.createElement('span');
      ms.className = 'stage-ms';
      ms.textContent = (s.ms || 0) + ' ms';
      li.appendChild(num);
      li.appendChild(mid);
      li.appendChild(ms);
      li.addEventListener('click', () => select(i));
      if (!reduced()) {
        li.style.animationDelay = i * 26 + 'ms';
        li.classList.add('in');
      }
      list.appendChild(li);
    });

    const play = $('play');
    if (play) play.disabled = false;

    renderBranches(p);
    renderDots();
    if (opts && opts.autoplay) {
      select(0);
      if (!reduced()) autoplay();
      else select(p.stages.length - 1);
    } else {
      select(Math.min(3, p.stages.length - 1));
    }
  }

  function renderBranches(p) {
    const a = p.branch_a || {};
    const b = p.branch_b || {};
    const v = p.verdict || {};

    if ($('name-a')) $('name-a').textContent = a.name || '—';
    if ($('name-b')) $('name-b').textContent = b.name || '—';

    const thumbA = $('thumb-a');
    if (thumbA && a.image) { thumbA.src = a.image; thumbA.hidden = false; const e = thumbA.parentNode.querySelector('.thumb-empty'); if (e) e.hidden = true; }
    const thumbB = $('thumb-b');
    if (thumbB && b.image) { thumbB.src = b.image; thumbB.hidden = false; const e = thumbB.parentNode.querySelector('.thumb-empty'); if (e) e.hidden = true; }

    const aScore = a.score_kind === 'softmax' ? 'confidence' : 'cosine';
    if ($('cos-a')) {
      $('cos-a').textContent = a.threshold == null
        ? 'confidence ' + Number(a.cosine || 0).toFixed(3)
        : aScore + ' ' + Number(a.cosine || 0).toFixed(3) + ' · ' + (a.passed ? 'above' : 'below') + ' ' + Number(a.threshold).toFixed(2);
    }
    if ($('cos-b')) {
      $('cos-b').textContent = b.threshold == null
        ? (b.name === 'not applicable' ? 'not applicable' : 'confidence ' + Number(b.cosine || 0).toFixed(3))
        : 'cosine ' + Number(b.cosine || 0).toFixed(3) + ' · ' + (b.passed ? 'above' : 'below') + ' ' + Number(b.threshold).toFixed(2);
    }
    setBar($('bar-a'), clamp01(Number(a.cosine || 0)) * 100 + '%');
    setBar($('bar-b'), clamp01(Number(b.cosine || 0)) * 100 + '%');

    if ($('note-a')) $('note-a').textContent = a.note || '';
    if ($('note-b')) $('note-b').textContent = b.note || '';

    const det = p.detect || {};
    if ($('det-count')) $('det-count').textContent = det.count != null ? det.count : '—';
    if ($('det-conf')) $('det-conf').textContent = det.best_confidence != null ? Number(det.best_confidence).toFixed(2) : '—';
    if ($('mask-kept')) $('mask-kept').textContent = p.mask && p.mask.pixels_kept != null ? Number(p.mask.pixels_kept).toFixed(1) + '%' : '—';
    if ($('note-c')) {
      $('note-c').textContent = p.kind === 'bird'
        ? 'YOLOv8s proposes the box, U-Net masks what is inside it.'
        : 'This image routed to the ' + (p.kind || 'other') + ' branch, so no bird crop was needed.';
    }

    const badge = $('verdict');
    if (badge) {
      badge.textContent = v.label || 'no run';
      badge.className = 'verdict' + (v.label === 'agree' ? ' agree' : v.label === 'disagree' ? ' disagree' : '');
    }
    if ($('delta')) $('delta').textContent = v.delta != null ? 'Δ similarity ' + Number(v.delta).toFixed(3) : 'Δ similarity —';
    if ($('verdict-note')) $('verdict-note').textContent = v.note || '';
  }

  function dotX(i) {
    const n = state.payload.stages.length;
    return n <= 1 ? 0 : (i / (n - 1)) * 100;
  }

  function renderDots() {
    const dots = $('dots');
    if (!dots) return;
    dots.innerHTML = '';
    state.payload.stages.forEach((s, i) => {
      const d = document.createElement('button');
      d.type = 'button';
      d.className = 'dot' + (i === state.index ? ' on' : '');
      d.style.left = dotX(i) + '%';
      d.setAttribute('aria-label', 'stage ' + (i + 1) + ': ' + s.name);
      d.addEventListener('click', (e) => { e.stopPropagation(); select(i); });
      dots.appendChild(d);
      const l = document.createElement('div');
      l.className = 'dot-label' + (i === state.index ? ' on' : '');
      l.style.left = dotX(i) + '%';
      l.textContent = SHORT[s.key] || s.name.toLowerCase();
      dots.appendChild(l);
    });
  }

  function cumulative(i) {
    let ms = 0;
    for (let k = 0; k <= i; k++) ms += state.payload.stages[k].ms || 0;
    return ms;
  }

  function select(i) {
    const p = state.payload;
    if (!p) return;
    state.index = Math.max(0, Math.min(p.stages.length - 1, i));
    const s = p.stages[state.index];
    const img = $('viewer-img');
    if (img) {
      if (img.getAttribute('src') !== s.image) {
        img.classList.remove('fade');
        void img.offsetWidth;
        img.classList.add('fade');
      }
      img.src = s.image;
      img.hidden = false;
    }
    const frame = $('frame');
    if (frame) { frame.classList.add('has-image'); frame.classList.remove('is-error'); }
    if ($('caption')) $('caption').textContent = s.caption || s.name;
    if ($('sub')) $('sub').textContent = s.sub || '';
    if ($('m1')) $('m1').textContent = (s.metrics && s.metrics[0]) || '';
    if ($('m2')) $('m2').textContent = (s.metrics && s.metrics[1]) || '';
    if ($('stage-pill')) $('stage-pill').textContent = 'stage ' + (state.index + 1) + ' of ' + p.stages.length;
    if ($('clock-now')) $('clock-now').textContent = fmt(cumulative(state.index));
    if ($('track-fill')) $('track-fill').style.width = dotX(state.index) + '%';
    const handle = $('handle');
    if (handle) {
      handle.style.left = dotX(state.index) + '%';
      handle.setAttribute('aria-valuemax', String(p.stages.length));
      handle.setAttribute('aria-valuenow', String(state.index + 1));
      handle.setAttribute('aria-valuetext', 'stage ' + (state.index + 1) + ' of ' + p.stages.length + ': ' + s.name);
    }
    document.querySelectorAll('.stage-row').forEach((el) => {
      el.classList.toggle('active', Number(el.dataset.i) === state.index);
    });
    document.querySelectorAll('.dot').forEach((el, k) => el.classList.toggle('on', k === state.index));
    document.querySelectorAll('.dot-label').forEach((el, k) => el.classList.toggle('on', k === state.index));
  }

  function autoplay() {
    state.playing = true;
    setPlayIcon(true);
    clearTimeout(state.timer);
    const step = () => {
      if (!state.playing) return;
      const next = state.index + 1;
      if (next >= state.payload.stages.length) {
        state.playing = false;
        setPlayIcon(false);
        return;
      }
      select(next);
      state.timer = setTimeout(step, Math.max(420, state.payload.stages[next].ms || 0));
    };
    state.timer = setTimeout(step, 420);
  }

  function setPlayIcon(playing) {
    const btn = $('play');
    if (!btn) return;
    btn.innerHTML = playing
      ? '<svg viewBox="0 0 16 16" width="11" height="11" fill="currentColor" aria-hidden="true"><rect x="3" y="2" width="3.4" height="12"/><rect x="9.6" y="2" width="3.4" height="12"/></svg>'
      : '<svg viewBox="0 0 16 16" width="11" height="11" fill="currentColor" aria-hidden="true"><path d="M4 2l10 6-10 6z"/></svg>';
    btn.setAttribute('aria-label', playing ? 'Pause the stages' : 'Play the stages');
  }

  function togglePlay() {
    if (!state.payload) return;
    if (state.playing) {
      state.playing = false;
      clearTimeout(state.timer);
      setPlayIcon(false);
      return;
    }
    if (state.index >= state.payload.stages.length - 1) select(0);
    autoplay();
  }

  function trackSelect(clientX) {
    const track = $('track');
    if (!track || !state.payload) return;
    const rect = track.getBoundingClientRect();
    const t = clamp01((clientX - rect.left) / rect.width);
    select(Math.round(t * (state.payload.stages.length - 1)));
  }

  /* demo wiring */

  if ($('choose')) $('choose').addEventListener('click', () => $('file').click());
  if ($('file')) {
    $('file').addEventListener('change', (e) => {
      setFile(e.target.files[0]);
      e.target.value = '';
    });
  }
  if ($('run')) $('run').addEventListener('click', runPipeline);
  if ($('play')) $('play').addEventListener('click', togglePlay);

  const viewer = $('viewer');
  let dragDepth = 0;
  if (viewer) {
    ['dragenter', 'dragover'].forEach((ev) => viewer.addEventListener(ev, (e) => {
      e.preventDefault();
      if (ev === 'dragenter') dragDepth++;
      $('frame').classList.add('is-drag');
    }));
    viewer.addEventListener('dragleave', (e) => {
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (!dragDepth) $('frame').classList.remove('is-drag');
    });
    viewer.addEventListener('drop', (e) => {
      e.preventDefault();
      dragDepth = 0;
      $('frame').classList.remove('is-drag');
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) setFile(f);
    });
    viewer.addEventListener('click', () => {
      if (!state.file && !state.payload) $('file').click();
    });
  }

  let dragging = false;
  if ($('track')) {
    $('track').addEventListener('pointerdown', (e) => {
      if (!state.payload) return;
      dragging = true;
      trackSelect(e.clientX);
    });
  }
  if ($('handle')) {
    $('handle').addEventListener('pointerdown', (e) => {
      if (!state.payload) return;
      dragging = true;
      e.stopPropagation();
    });
    $('handle').addEventListener('keydown', (e) => {
      if (!state.payload) return;
      if (e.key === 'ArrowRight') { select(state.index + 1); e.preventDefault(); }
      if (e.key === 'ArrowLeft') { select(state.index - 1); e.preventDefault(); }
    });
  }
  window.addEventListener('pointermove', (e) => { if (dragging) trackSelect(e.clientX); });
  window.addEventListener('pointerup', () => { dragging = false; });

  /* ---------------------------------------------------------------- health */

  fetch('/healthz')
    .then((r) => (r.ok ? r.json() : null))
    .then((h) => {
      if (!h || h.ready) return;
      const missing = Array.isArray(h.missing) ? h.missing.length : 0;
      const notice = $('engine-notice');
      const text = $('engine-text');
      if (text) {
        text.textContent = 'The pipeline is not loaded yet' + (missing ? ' (' + missing + ' model file' + (missing === 1 ? '' : 's') + ' missing)' : '') +
          '. Uploads will fail until the checkpoints are in models/.';
      }
      if (notice) notice.hidden = false;
    })
    .catch(() => { /* offline: the page still works */ });

  /* --------------------------------------------------------------- gallery */

  function runLabel(id) {
    const s = String(id || '');
    return /^\d+$/.test(s) ? 'run #' + s : String(id);
  }

  function galleryCard(run) {
    const card = document.createElement('article');
    card.className = 'card run';

    const head = document.createElement('div');
    head.className = 'run-head';
    const id = document.createElement('span');
    id.className = 'run-id';
    id.textContent = runLabel(run.run_id);
    head.appendChild(id);
    const kind = document.createElement('span');
    kind.className = 'pill pill-quiet';
    kind.textContent = run.kind || 'run';
    head.appendChild(kind);
    const meta = document.createElement('span');
    meta.className = 'run-meta';
    const stages = run.stages || [];
    meta.textContent = stages.length + ' frames · ' + fmt(run.total_ms) + ' s';
    head.appendChild(meta);
    card.appendChild(head);

    const stage = document.createElement('div');
    stage.className = 'run-stage';
    const img = document.createElement('img');
    img.alt = runLabel(run.run_id) + ' stage frame';
    img.loading = 'lazy';
    stage.appendChild(img);
    const cap = document.createElement('div');
    cap.className = 'run-cap';
    const capLeft = document.createElement('span');
    const capRight = document.createElement('span');
    cap.appendChild(capLeft);
    cap.appendChild(capRight);
    stage.appendChild(cap);
    card.appendChild(stage);

    const strip = document.createElement('div');
    strip.className = 'filmstrip';
    const thumbs = [];
    const pick = (i) => {
      const s = stages[i];
      if (!s) return;
      img.src = s.image;
      capLeft.textContent = s.name;
      capRight.textContent = s.caption || '';
      thumbs.forEach((t, k) => t.classList.toggle('on', k === i));
    };
    stages.forEach((s, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'film';
      b.setAttribute('aria-label', 'show stage ' + (i + 1) + ': ' + s.name);
      const t = document.createElement('img');
      t.src = s.image;
      t.alt = '';
      t.loading = 'lazy';
      b.appendChild(t);
      b.addEventListener('click', () => pick(i));
      strip.appendChild(b);
      thumbs.push(b);
    });
    card.appendChild(strip);

    const foot = document.createElement('div');
    foot.className = 'run-foot';
    const tags = document.createElement('div');
    tags.className = 'run-tags';
    const species = (run.branch_a && run.branch_a.name) || '';
    if (species) {
      const sp = document.createElement('span');
      sp.className = 'pill';
      sp.textContent = species;
      tags.appendChild(sp);
    }
    if (run.verdict && run.verdict.label) {
      const vd = document.createElement('span');
      vd.className = 'pill pill-quiet';
      vd.textContent = run.verdict.label;
      tags.appendChild(vd);
    }
    foot.appendChild(tags);
    const link = document.createElement('a');
    link.className = 'run-link';
    link.href = '/?run=' + String(run.run_id).replace(/^run-/, '');
    link.textContent = 'replay →';
    foot.appendChild(link);
    card.appendChild(foot);

    pick(stages.length > 3 ? 3 : 0);
    return card;
  }

  function renderGallery(runs) {
    const grid = $('gallery-grid');
    const empty = $('gallery-empty');
    if (!grid) return;
    const usable = (runs || []).filter((r) => r && Array.isArray(r.stages) && r.stages.length);
    if (!usable.length) {
      grid.hidden = true;
      if (empty) empty.hidden = false;
      return;
    }
    grid.innerHTML = '';
    usable.slice(0, 12).forEach((r) => grid.appendChild(galleryCard(r)));
    grid.hidden = false;
    if (empty) empty.hidden = true;
  }

  fetch('/api/runs')
    .then((r) => (r.ok ? r.json() : { runs: [] }))
    .then((d) => renderGallery(d && d.runs))
    .catch(() => renderGallery([]));

  /* ------------------------------------------- replay a recorded run (?run=) */

  const params = new URLSearchParams(location.search);
  if (params.get('run')) {
    const id = String(params.get('run')).replace(/^run-/, '');
    fetch('/runs/run-' + id + '/result.json')
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error('no run ' + id))))
      .then((data) => {
        render(data, { autoplay: false });
        if ($('fname')) $('fname').textContent = 'replay · run ' + data.run_id;
        setStatus('replaying recorded run #' + data.run_id + ' · ' + data.stages.length + ' cached frames');
        const target = document.getElementById('demo');
        if (target && !location.hash) {
          // leave the scroll position to the visitor; the URL alone is the replay link
        }
      })
      .catch((err) => {
        if ($('sub')) $('sub').textContent = String(err.message || err);
        setStatus('could not replay that run · ' + (err.message || err), true);
      });
  }
})();
