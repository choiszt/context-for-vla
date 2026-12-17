(function () {
  'use strict';
  var data = JSON.parse(document.getElementById('examples').textContent);
  var LEVEL_VAR = { 'L1 Perception': '--l1', 'L2 Knowledge': '--l2', 'L3 Memory': '--l3', 'L4 Prediction': '--l4' };
  function $(id) { return document.getElementById(id); }
  function color(level) { return LEVEL_VAR[level] ? 'var(' + LEVEL_VAR[level] + ')' : 'var(--muted)'; }
  function tab(text, onClick) {
    var b = document.createElement('button');
    b.type = 'button'; b.setAttribute('role', 'tab'); b.textContent = text;
    b.addEventListener('click', onClick);
    return b;
  }
  function select(container, button) {
    Array.prototype.forEach.call(container.querySelectorAll('button'), function (x) {
      x.setAttribute('aria-selected', x === button ? 'true' : 'false');
    });
  }

  // Keep the caption clear of the controls on small screens and when paused.
  // Only replace the embedded caption strip once the timed text has loaded.
  function showVideoSubtitles(figure) {
    var video = figure.querySelector('video');
    var source = video.querySelector('track[kind="metadata"]');
    var line = figure.querySelector('.video-subtitle');
    var links = figure.querySelector('.end-links');
    if (!source || !source.track || !line || !window.CSS ||
        !CSS.supports('aspect-ratio', '1920 / 974') || !CSS.supports('object-fit', 'cover')) return;
    var track = source.track;
    function updateLinks() {
      // Wait for the printed URLs to appear after the closing narration.
      if (links) links.hidden = video.currentTime < 133 || figure.classList.contains('with-subtitles');
    }
    function update() {
      var cue = track.activeCues && track.activeCues[0];
      // Show the full title card after the last line, including on replay and seek.
      if (!track.cues || !track.cues.length) return;
      var credits = !cue && video.currentTime >= track.cues[track.cues.length - 1].endTime - 0.01;
      figure.classList.toggle('with-subtitles', !credits);
      line.hidden = credits;
      updateLinks();
      line.textContent = cue ? cue.text : (!video.currentTime && video.paused
        ? 'What Should a Planner Tell an Action Model?' : '');
    }
    // Keep browser controls off the authors' names on the stopped frame.
    var replay = document.createElement('button');
    replay.type = 'button';
    replay.className = 'replay-film';
    replay.textContent = 'Replay';
    replay.hidden = true;
    figure.after(replay);
    function resetReplay() {
      if (replay.hidden) return;
      video.controls = true;
      if (document.activeElement === replay) video.focus({preventScroll: true});
      replay.hidden = true;
    }
    replay.addEventListener('click', function () {
      video.currentTime = 0;
      video.play().catch(resetReplay);
    });
    video.addEventListener('ended', function () {
      if (document.fullscreenElement === video) return;
      video.controls = false;
      replay.hidden = false;
    });
    video.addEventListener('play', resetReplay);
    video.addEventListener('seeking', resetReplay);
    var initialized = false;
    function ready() {
      if (initialized || !track.cues || !track.cues.length) return;
      initialized = true;
      update();

      // Avoid covering the last row of the poster with the native controls.
      if (!video.paused || video.currentTime) return;
      var start = document.createElement('button');
      start.type = 'button';
      start.className = 'start-film';
      start.textContent = 'Play overview · 2:18';
      function restoreControls() {
        video.controls = true;
        if (document.activeElement === start) video.focus({preventScroll: true});
        start.remove();
      }
      video.addEventListener('play', restoreControls, {once: true});
      start.addEventListener('click', function () {
        video.play().catch(restoreControls);
      });
      video.controls = false;
      figure.appendChild(start);
    }
    source.addEventListener('load', ready);
    track.addEventListener('cuechange', update);
    video.addEventListener('timeupdate', updateLinks);
    ['play', 'seeked', 'ended'].forEach(function (event) { video.addEventListener(event, update); });
    track.mode = 'hidden';
    if (source.readyState === 2) ready();
  }
  if ($('video')) showVideoSubtitles($('video'));

  var menu = document.querySelector('.menu');
  function closeMenu() { menu.setAttribute('aria-expanded', 'false'); }
  menu.addEventListener('click', function () {
    menu.setAttribute('aria-expanded', String(menu.getAttribute('aria-expanded') !== 'true'));
  });
  $('sections').addEventListener('click', closeMenu);
  document.addEventListener('click', function (ev) { if (!ev.target.closest('nav.top')) closeMenu(); });
  document.addEventListener('keydown', function (ev) {
    if (ev.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') { closeMenu(); menu.focus(); }
  });

  // which kind of context each benchmark opens on: the one its largest gains come from
  var START = { 'LIBERO': 'Displacement', 'RoboMME': 'Past observations', 'RoboCasa365': 'Displacement',
                'LIBERO-Mem': 'Past actions and observations' };
  var benchBox = $('ex-bench'), listBox = $('ex-list');

  function showItem(bench, item, button) {
    select(listBox, button);
    $('ex-inst').textContent = bench.instruction;
    var ctx = $('ex-ctx');
    ctx.style.setProperty('--c', color(item.level));
    if (item.context) { ctx.textContent = item.context; ctx.className = 'ctx'; }
    else { ctx.textContent = 'nothing is added'; ctx.className = 'ctx empty'; }
    $('ex-says').textContent = item.says;
    $('ex-tok').innerHTML = '<b>' + item.tokens + '</b> tokens';
    $('ex-info').innerHTML = item.info === null || item.info === undefined ? '<span style="color:var(--muted)">not measured</span>'
      : '<b>' + item.info.toFixed(2) + '</b> nats';
  }
  function showBench(bench, button) {
    select(benchBox, button);
    listBox.textContent = '';
    var last = null, first = null, start = null;
    bench.items.forEach(function (item) {
      var level = item.level || 'Baseline';
      if (level !== last) {
        var g = document.createElement('div');
        g.className = 'grp'; g.textContent = level; g.style.color = color(item.level);
        listBox.appendChild(g); last = level;
      }
      var b = document.createElement('button');
      b.type = 'button'; b.setAttribute('role', 'option'); b.textContent = item.name;
      b.style.setProperty('--c', color(item.level));
      b.addEventListener('click', function () { showItem(bench, item, b); });
      listBox.appendChild(b);
      first = first || [item, b];
      if (item.name === START[bench.name]) { start = [item, b]; }
    });
    var pick = start || first;
    showItem(bench, pick[0], pick[1]);
  }
  data.benchmarks.forEach(function (bench, i) {
    var b = tab(bench.name, function () { showBench(bench, b); });
    benchBox.appendChild(b);
    if (bench.name === 'RoboMME' || (i === 0 && !data.benchmarks.some(function (x) { return x.name === 'RoboMME'; }))) {
      showBench(bench, b);
    }
  });

  var fmBox = $('fm-tabs');
  $('fm-inst').textContent = data.benchmarks.find(function (b) { return b.name === 'RoboMME'; }).instruction;
  function showFormat(f, button) {
    select(fmBox, button);
    $('fm-ctx').textContent = f.context;
    $('fm-tok').textContent = f.tokens + ' tokens including the instruction.' +
      (f.context.includes('[...]') ? ' The paper shows three excerpts. Brackets mark omitted padding.' : '');
  }
  data.formats.forEach(function (f, i) {
    var b = tab(f.name, function () { showFormat(f, b); });
    fmBox.appendChild(b);
    if (i === 0) { showFormat(f, b); }
  });

  // The three views come from the same successful episode shown in the appendix.
  var captions = {
    0: 'The red cube is on the left in the front camera.',
    100: 'The cubes are hidden. Select Earlier to see them.',
    240: 'The gripper lifts the left container, revealing the red cube.'
  };
  var views = document.querySelectorAll('.replay button');
  views.forEach(function (button) {
    button.addEventListener('click', function () {
      var step = Number(button.dataset.step);
      var frame = data.cases[0].frames.find(function (f) { return f.step === step; });
      views.forEach(function (b) { b.setAttribute('aria-pressed', String(b === button)); });
      $('demo-frame').src = frame.src;
      $('demo-frame').alt = captions[step];
      $('demo-caption').textContent = 'Step ' + step + ' · ' + captions[step];
    });
  });

  // ---- case studies: closed-loop episodes ----------------------------------------------------------------
  var caseTabs = $('case-tabs');
  function showCase(c, button) {
    select(caseTabs, button);
    var head = $('case-outcome');
    head.textContent = '';
    var b = document.createElement('b'); b.textContent = c.policy;
    head.appendChild(b); head.appendChild(document.createTextNode(' · ' + c.outcome));
    $('case-inst').textContent = '“' + c.instruction + '”';
    var frames = $('case-frames'); frames.textContent = '';
    var notes = {
      'Correct target': 'The planner remembers the locations to within four pixels. The robot lifts the container hiding the red cube.',
      'Premature completion': 'At step 550 the planner declares completion while the target is still on the table. The robot later lifts the container hiding the blue cube.',
      'Wrong container': 'The robot lifts the container hiding the green cube first. At step 260 the planner moves on to putting it down, although the red cube is still hidden.'
    };
    $('case-note').textContent = notes[c.title];
    frames.style.setProperty('--count', c.frames.length);
    c.frames.forEach(function (f) {
      var fig = document.createElement('figure'), img = document.createElement('img'), cap = document.createElement('figcaption');
      if (f.shown) { fig.className = 'shown'; }
      img.src = f.src; img.loading = 'lazy'; img.alt = c.title + ', camera view at step ' + f.step;
      cap.textContent = 'step ' + f.step + (f.shown ? ' (the call shown)' : '');
      fig.appendChild(img); fig.appendChild(cap); frames.appendChild(fig);
    });
    $('case-ph').textContent = c.planner_head; $('case-th').textContent = c.truth_head;
    var rows = $('case-rows'); rows.textContent = '';
    c.rows.forEach(function (r) {
      var tr = document.createElement('tr'), th = document.createElement('th'), a = document.createElement('td'),
          g = document.createElement('td'), m = document.createElement('td');
      th.textContent = r.line;
      a.innerHTML = r.planner; g.innerHTML = r.truth;   // markup written by the build from the paper source
      m.textContent = r.mark; m.className = r.mark === '=' ? 'eq' : r.mark === '≈' ? 'ap' : 'ne';
      tr.appendChild(th); tr.appendChild(a); tr.appendChild(g); tr.appendChild(m); rows.appendChild(tr);
    });
  }
  (data.cases || []).forEach(function (c, i) {
    var b = tab(c.title, function () { showCase(c, b); });
    caseTabs.appendChild(b);
    if (i === 0) { showCase(c, b); }
  });

  // ---- training curves: small multiples by level, one shared loss axis ----------------------------------
  var CV = window.CVLA_CURVES || [];
  var LEVELS = ['L1 Perception', 'L2 Knowledge', 'L3 Memory', 'L4 Prediction'];
  // a kind of context keeps its colour whatever the selection is
  var SLOT = { 'Appearance': 1, 'State, layout, robot': 2, 'Object properties': 1, 'Past actions': 1, 'Past observations': 2,
               'Past actions and observations': 3, 'Next step': 1, 'Remaining steps': 2, 'Motion direction': 3, 'Displacement': 4 };
  var NS = 'http://www.w3.org/2000/svg';
  var W = 460, H = 232, ML = 42, MR = 10, MT = 10, MB = 24;
  var cvState = { bench: 'RoboMME', family: 'π0.5' };
  var root = $('curves'), tip = $('cv-tip');
  function svg(name, attrs, parent) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) { e.setAttribute(k, attrs[k]); }
    if (parent) { parent.appendChild(e); }
    return e;
  }
  function niceTicks(lo, hi, n) {
    var span = (hi - lo) || 1, step = Math.pow(10, Math.floor(Math.log10(span / n))), err = span / n / step;
    if (err >= 7.5) { step *= 10; } else if (err >= 3.5) { step *= 5; } else if (err >= 1.5) { step *= 2; }
    var out = [];
    for (var v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) { out.push(v); }
    return { ticks: out, step: step };
  }
  function seriesColor(s) { return s.name === 'Instruction only' ? 'var(--baseline)' : 'var(--series-' + SLOT[s.name] + ')'; }
  function fmtStep(v) { return v >= 1000 ? (Math.round(v / 100) / 10) + 'k' : String(v); }
  function supExp(k) {
    return '×10' + String(k).replace('-', '⁻').replace(/[0-9]/g, function (d) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d]; });
  }

  function renderCurves() {
    var groups = CV.filter(function (g) { return g.benchmark === cvState.bench; });
    if (!groups.length) { return; }
    var g = groups.filter(function (x) { return x.family === cvState.family; })[0] || groups[0];
    cvState.family = g.family;
    Array.prototype.forEach.call($('cv-family').querySelectorAll('button'), function (b) {
      var ok = groups.some(function (x) { return x.family === b.textContent; });
      b.disabled = !ok; b.style.opacity = ok ? '' : '.35'; b.style.cursor = ok ? '' : 'default';
      b.setAttribute('aria-selected', b.textContent === g.family ? 'true' : 'false');
    });
    Array.prototype.forEach.call($('cv-bench').querySelectorAll('button'), function (b) {
      b.setAttribute('aria-selected', b.textContent === g.benchmark ? 'true' : 'false');
    });
    var lo = Infinity, hi = -Infinity;
    g.series.forEach(function (s) { s.loss.forEach(function (v) { lo = Math.min(lo, v); hi = Math.max(hi, v); }); });
    var pad = (hi - lo) * 0.05; lo -= pad; hi += pad;
    var k = Math.floor(Math.log10(hi)); if (k >= -1) { k = 0; }
    var unit = Math.pow(10, k), yt = niceTicks(lo, hi, 4), xt = niceTicks(g.steps[0], g.steps[g.steps.length - 1], 4);
    var dec = Math.max(0, Math.min(3, -Math.floor(Math.log10(yt.step / unit) + 1e-9)));
    function fmt(v, extra) { return (v / unit).toFixed(dec + (extra || 0)); }
    function X(v) { return ML + (v - g.steps[0]) / (g.steps[g.steps.length - 1] - g.steps[0]) * (W - ML - MR); }
    function Y(v) { return MT + (hi - v) / (hi - lo) * (H - MT - MB); }
    var base = g.series.filter(function (s) { return s.name === 'Instruction only'; })[0];
    var box = $('cv-panels'); box.textContent = '';
    var cap = document.createElement('p');
    cap.className = 'note'; cap.style.cssText = 'grid-column:1/-1;margin:14px 0 0';
    cap.textContent = g.benchmark + ' · ' + g.family + ' · training loss' + (k ? ' (' + supExp(k) + ')' : '') + ' against training steps';
    box.appendChild(cap);

    LEVELS.forEach(function (level) {
      var mine = g.series.filter(function (s) { return s.level === level; });
      if (!mine.length) { return; }
      var shown = (base ? [base] : []).concat(mine);
      var panel = document.createElement('div'); panel.className = 'panel';
      var h = document.createElement('h4'); h.textContent = level; panel.appendChild(h);
      var lg = document.createElement('ul'); lg.className = 'legend';
      shown.forEach(function (s) {
        var li = document.createElement('li'), key = document.createElement('span');
        key.className = 'key'; key.style.setProperty('--k', seriesColor(s));
        li.appendChild(key); li.appendChild(document.createTextNode(s.name)); lg.appendChild(li);
      });
      panel.appendChild(lg);
      var el = svg('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', tabindex: '0',
        'aria-label': 'Training loss of ' + g.family + ' on ' + g.benchmark + ', ' + level + ' contexts against the instruction-only policy' });
      yt.ticks.forEach(function (v) {
        svg('line', { class: 'grid', x1: ML, x2: W - MR, y1: Y(v), y2: Y(v) }, el);
        svg('text', { class: 'tick', x: ML - 7, y: Y(v) + 4, 'text-anchor': 'end' }, el).textContent = fmt(v);
      });
      svg('line', { class: 'axis', x1: ML, x2: W - MR, y1: H - MB, y2: H - MB }, el);
      xt.ticks.forEach(function (v) {
        svg('text', { class: 'tick', x: X(v), y: H - 6, 'text-anchor': 'middle' }, el).textContent = fmtStep(v);
      });
      shown.forEach(function (s) {
        var d = s.loss.map(function (v, i) { return (i ? 'L' : 'M') + X(g.steps[i]).toFixed(1) + ' ' + Y(v).toFixed(1); }).join('');
        svg('path', { class: 'line', d: d, style: 'stroke:' + seriesColor(s) }, el);
      });
      var cross = svg('line', { class: 'cross', y1: MT, y2: H - MB, visibility: 'hidden' }, el);
      var dots = shown.map(function (s) {
        return svg('circle', { r: 4, style: 'fill:' + seriesColor(s) + ';stroke:var(--surface-1);stroke-width:2', visibility: 'hidden' }, el);
      });
      var hit = svg('rect', { x: ML, y: MT, width: W - ML - MR, height: H - MT - MB, fill: 'transparent' }, el);
      var idx = g.steps.length - 1;
      function show(i, clientX, clientY) {
        idx = Math.max(0, Math.min(g.steps.length - 1, i));
        var x = X(g.steps[idx]);
        cross.setAttribute('x1', x); cross.setAttribute('x2', x); cross.setAttribute('visibility', 'visible');
        shown.forEach(function (s, j) {
          dots[j].setAttribute('cx', x); dots[j].setAttribute('cy', Y(s.loss[idx])); dots[j].setAttribute('visibility', 'visible');
        });
        tip.textContent = '';
        var t = document.createElement('div'); t.className = 't';
        t.textContent = level + ' · step ' + g.steps[idx].toLocaleString('en-US') + (k ? ' · loss ' + supExp(k) : ' · loss');
        tip.appendChild(t);
        shown.slice().sort(function (a, b) { return b.loss[idx] - a.loss[idx]; }).forEach(function (s) {
          var r = document.createElement('div'), key = document.createElement('span'), val = document.createElement('b'), nm = document.createElement('span');
          r.className = 'r'; key.className = 'key'; key.style.setProperty('--k', seriesColor(s));
          val.textContent = fmt(s.loss[idx], 2); nm.textContent = s.name;
          r.appendChild(key); r.appendChild(val); r.appendChild(nm); tip.appendChild(r);
        });
        tip.hidden = false;
        var rr = root.getBoundingClientRect(), er = el.getBoundingClientRect();
        var px = clientX === undefined ? er.left + x / W * er.width : clientX;
        var py = clientY === undefined ? er.top + er.height * 0.25 : clientY;
        var left = px - rr.left + 16, top = py - rr.top - 12;
        if (left + tip.offsetWidth > rr.width - 8) { left = px - rr.left - tip.offsetWidth - 16; }
        tip.style.left = Math.max(8, left) + 'px'; tip.style.top = Math.max(8, top) + 'px';
      }
      function hide() {
        cross.setAttribute('visibility', 'hidden');
        dots.forEach(function (d) { d.setAttribute('visibility', 'hidden'); });
        tip.hidden = true;
      }
      hit.addEventListener('pointermove', function (e) {
        var er = el.getBoundingClientRect(), vx = (e.clientX - er.left) / er.width * W;
        var frac = (vx - ML) / (W - ML - MR);
        show(Math.round(frac * (g.steps.length - 1)), e.clientX, e.clientY);
      });
      hit.addEventListener('pointerleave', hide);
      el.addEventListener('focus', function () { show(idx); });
      el.addEventListener('blur', hide);
      el.addEventListener('keydown', function (e) {
        if (e.key === 'ArrowLeft') { show(idx - 1); e.preventDefault(); }
        if (e.key === 'ArrowRight') { show(idx + 1); e.preventDefault(); }
      });
      panel.appendChild(el); box.appendChild(panel);
    });

    var tb = $('cv-table').querySelector('tbody'); tb.textContent = '';
    $('cv-table').querySelector('thead th:nth-child(3)').textContent = 'Final loss' + (k ? ' (' + supExp(k) + ')' : '');
    var last = g.steps.length - 1;
    g.series.forEach(function (s) {
      var tr = document.createElement('tr'), cells = [s.name, s.level || '', fmt(s.loss[last], 2), ''];
      if (base && s !== base) {
        var p = (s.loss[last] - base.loss[last]) / base.loss[last] * 100;
        cells[3] = Math.abs(p) < 0.5 ? '0%' : (p < 0 ? '−' : '+') + Math.abs(p).toFixed(0) + '%';
      }
      cells.forEach(function (c, i) {
        var td = document.createElement(i === 0 ? 'th' : 'td'); if (i === 0) { td.className = 'fam'; }
        td.textContent = c; tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
  }
  if (CV.length && root) {
    var seenB = [], seenF = [];
    CV.forEach(function (g) {
      if (seenB.indexOf(g.benchmark) < 0) { seenB.push(g.benchmark); }
      if (seenF.indexOf(g.family) < 0) { seenF.push(g.family); }
    });
    seenB.forEach(function (name) {
      $('cv-bench').appendChild(tab(name, function () { cvState.bench = name; renderCurves(); }));
    });
    seenF.forEach(function (name) {
      $('cv-family').appendChild(tab(name, function (e) { if (!e.currentTarget.disabled) { cvState.family = name; renderCurves(); } }));
    });
    renderCurves();
  }

  // The start times come from the narrated video chapters. Deep links never autoplay.
  var movie = $('video').querySelector('video');
  var chapters = Array.from(document.querySelectorAll('.chapters button'));
  var activeChapter;
  function highlight(current) {
    if (current === activeChapter) return;
    activeChapter = current;
    $('study-size').hidden = !!current;
    chapters.forEach(function (button) {
      if (button === current) button.setAttribute('aria-current', 'true');
      else button.removeAttribute('aria-current');
      $('compare-' + button.parentElement.id).hidden = button !== current;
    });
  }
  function syncChapters() {
    var current = null;
    if (movie.currentTime < 111.855) {
      chapters.forEach(function (button) {
        if (movie.currentTime >= Number(button.dataset.start)) current = button;
      });
    }
    highlight(current);
  }
  chapters.forEach(function (button) {
    button.addEventListener('click', function () {
      movie.currentTime = Number(button.dataset.start);
      highlight(button);
      movie.play().catch(function () { /* Native controls remain available. */ });
      if (movie.getBoundingClientRect().top < 55) $('video').scrollIntoView({block: 'start'});
    });
  });
  movie.addEventListener('timeupdate', syncChapters);
  movie.addEventListener('seeked', syncChapters);

  // Keep each experiment's controls and selections intact when switching panels.
  var resultTabs = Array.from(document.querySelectorAll('.result-tabs button'));
  function showPanel(id) {
    resultTabs.forEach(function (button) {
      var panel = $(button.getAttribute('aria-controls'));
      var selected = panel.id === id;
      panel.hidden = !selected;
      button.tabIndex = selected ? 0 : -1;
      button.setAttribute('aria-selected', String(selected));
    });
  }
  resultTabs.forEach(function (button, index) {
    button.addEventListener('click', function () {
      var id = button.getAttribute('aria-controls');
      showPanel(id);
      history.replaceState(null, '', '#' + id);
    });
    button.addEventListener('keydown', function (event) {
      var n = resultTabs.length;
      var next = {ArrowRight: (index+1)%n, ArrowLeft: (index+n-1)%n, Home: 0, End: n-1}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      resultTabs[next].focus();
      resultTabs[next].click();
    });
  });
  function revealSection() {
    var target = $(location.hash.slice(1));
    if (!target) return;
    var panel = target.closest('[role="tabpanel"]');
    if (panel) {
      showPanel(panel.id);
      var fold = target.closest('details');
      if (fold) fold.open = true;
      (target === panel ? $('results') : target).scrollIntoView({behavior: 'instant'});
    }
    var chapter = target.matches('.chapters li') && target.querySelector('button[data-start]');
    if (chapter && movie.paused) {
      highlight(chapter);
      $('takeaways').scrollIntoView({behavior: 'instant'});
    }
  }
  revealSection();
  window.addEventListener('hashchange', revealSection);

  var copy = $('copybib');
  copy.addEventListener('click', function () {
    var text = $('bibtex').textContent;
    var done = function () { copy.textContent = 'Copied'; setTimeout(function () { copy.textContent = 'Copy'; }, 1600); };
    function selectCitation() {
      var r = document.createRange(); r.selectNodeContents($('bibtex'));
      var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
      try { if (document.execCommand('copy')) { done(); return; } } catch (e) { /* keep selection */ }
      copy.textContent = 'Selected';
      setTimeout(function () { copy.textContent = 'Copy'; }, 1600);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, selectCitation);
    } else { selectCitation(); }
  });
})();
