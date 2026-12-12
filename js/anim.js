/*!
 * anim.js — step-through animations for hand-written SVG figures.
 *
 * Not in the bundle: js/figures.js loads it only on pages that have an
 * `img[data-steps]` (written by `{% include anim.html %}`).
 *
 *   <img src="/img/in-post/<name>.svg" data-steps="/img/in-post/<name>.steps.json">
 *
 * The SVG file is the finished state (what no-JS, RSS, print and the exports
 * show). The step table lists, per step, the ids of the <g> elements that
 * appear in it:
 *
 *   { "version": 1, "steps": [ { "caption": "…", "code": "…",
 *       "show": ["id", …],            // elements that appear in this step
 *       "move": { "id": "fromId" },   // of those, the ones that fly in from another element
 *       "merge": { "id": ["fromA", "fromB"] },  // of those, the ones several values combine into:
 *                                     // a copy of each source flies to the element, which then appears
 *       "fx":   ["id", …] } ] }       // of those, connectors that fade once the step is over
 *
 * An element no step shows is scenery: always visible. Step 0 is the finished
 * picture (before 播放 and after 重置). The player puts a control bar under
 * the picture and, on first use, swaps the <img> for an <object> of the same
 * file, whose document it scripts: the SVG's own styles, ids and embedded
 * fonts stay isolated from the page.
 *
 * window.StepAnim.check() steps every animation on the page through all its
 * steps and resolves to a list of problems (tools/check-render.cjs).
 */
(function () {
  'use strict';
  if (window.StepAnim) return;

  var REDUCED = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  var SVG_CSS = '.sa{transition:opacity .35s ease,transform .7s cubic-bezier(.4,0,.2,1)}' +
    '.sa-new>rect{stroke:#d9480f;stroke-width:2.2}.sa-old{opacity:.32}.sa-off{opacity:0}' +
    '.sa-ghost>rect{stroke:#d9480f;stroke-width:2.2}.sa-jump,.sa-still .sa{transition:none!important}';
  var ICONS = {
    play: '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M4 2.5v11l9.5-5.5z"/></svg>',
    pause: '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>'
  };
  var instances = [];

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text) e.textContent = text;
    return e;
  }

  function Player(img) {
    var self = this;
    this.img = img;
    this.url = img.getAttribute('data-steps');
    this.media = img.closest('.fig-media') || img.parentNode;
    this.host = img.closest('figure.post-figure') || this.media;
    this.steps = [];
    this.cur = 0;
    this.doc = null;
    this.timer = null;
    this.playing = false;
    this.problems = [];
    this.ready = null;

    var bar = this.bar = el('div', 'sa-bar');
    bar.setAttribute('role', 'group');
    bar.setAttribute('aria-label', '逐步演示');
    var ctl = el('div', 'sa-ctl');
    this.bPlay = el('button', 'sa-btn sa-play'); this.bPlay.type = 'button';
    this.bPrev = el('button', 'sa-btn', '上一步'); this.bPrev.type = 'button';
    this.bNext = el('button', 'sa-btn', '下一步'); this.bNext.type = 'button';
    this.bReset = el('button', 'sa-btn', '重置'); this.bReset.type = 'button';
    this.prog = el('div', 'sa-prog');
    this.count = el('span', 'sa-count');
    [this.bPlay, this.bPrev, this.bNext, this.bReset, this.prog, this.count].forEach(function (n) { ctl.appendChild(n); });
    this.cap = el('div', 'sa-cap');
    this.cap.setAttribute('aria-live', 'polite');
    this.text = el('span', 'sa-text');
    this.code = el('code', 'sa-code');
    this.cap.appendChild(this.text); this.cap.appendChild(this.code);
    bar.appendChild(ctl); bar.appendChild(this.cap);
    if (this.media.nextSibling) this.media.parentNode.insertBefore(bar, this.media.nextSibling);
    else this.media.parentNode.appendChild(bar);

    this.bPlay.addEventListener('click', function () { self.toggle(); });
    this.bPrev.addEventListener('click', function () { self.pause(); self.go(self.cur - 1); });
    this.bNext.addEventListener('click', function () { self.pause(); self.go(self.cur + 1); });
    this.bReset.addEventListener('click', function () { self.pause(); self.go(0); });
    this.prog.addEventListener('click', function (e) {
      var b = e.target.closest('button[data-step]');
      if (b) { self.pause(); self.go(+b.getAttribute('data-step')); }
    });
    bar.addEventListener('keydown', function (e) {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === 'ArrowRight') { self.pause(); self.go(self.cur + 1); }
      else if (e.key === 'ArrowLeft') { self.pause(); self.go(self.cur - 1); }
      else if (e.key === 'Home') { self.pause(); self.go(0); }
      else if (e.key === ' ' && e.target.tagName !== 'BUTTON') self.toggle();
      else return;
      e.preventDefault();
    });
    if (window.IntersectionObserver) {
      new IntersectionObserver(function (entries) {
        if (!entries[entries.length - 1].isIntersecting) self.pause();
      }).observe(this.host);
    }

    this.table = fetch(this.url, { credentials: 'same-origin' }).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    }).then(function (data) {
      self.steps = (data && data.steps) || [];
      if (!self.steps.length) throw new Error('no steps');
      self.steps.forEach(function (s, i) {
        var b = el('button'); b.type = 'button';
        b.setAttribute('data-step', i + 1);
        b.setAttribute('aria-label', '第 ' + (i + 1) + ' 步');
        b.title = '第 ' + (i + 1) + ' 步';
        self.prog.appendChild(b);
      });
      self.ui();
    }).catch(function (err) { self.fail('步骤表加载失败（' + err.message + '）'); });
    this.ui();
  }

  Player.prototype.fail = function (msg) {
    this.problems.push(this.url + ': ' + msg);
    this.broken = true;
    this.pause();
    this.text.textContent = '动画加载失败，上图是全部步骤走完后的状态。';
    this.code.textContent = '';
    [this.bPlay, this.bPrev, this.bNext, this.bReset].forEach(function (b) { b.disabled = true; });
  };

  // First use: an <object> of the same SVG replaces the <img>; resolves once
  // its document is scriptable and every id in the step table has been found.
  Player.prototype.load = function () {
    var self = this;
    if (this.ready) return this.ready;
    this.ready = this.table.then(function () {
      return new Promise(function (resolve, reject) {
        var img = self.img, o = document.createElement('object');
        o.className = 'sa-stage';
        o.type = 'image/svg+xml';
        o.setAttribute('aria-label', img.alt || '');
        o.setAttribute('tabindex', '-1');
        var w = img.naturalWidth || img.width || 760, h = img.naturalHeight || img.height || 480;
        o.style.width = w + 'px';
        o.style.aspectRatio = w + ' / ' + h;
        o.addEventListener('load', function () {
          var doc = null;
          try { doc = o.contentDocument; } catch (e) { /* cross-origin */ }
          var root = doc && doc.documentElement;
          if (!root || root.nodeName.toLowerCase() !== 'svg') return reject(new Error('svg not scriptable'));
          root.setAttribute('width', '100%'); root.setAttribute('height', '100%');
          var st = doc.createElementNS('http://www.w3.org/2000/svg', 'style');
          st.textContent = SVG_CSS;
          root.appendChild(st);
          self.doc = doc; self.root = root;
          self.nodes = {}; self.at = {}; self.fxAt = {};
          self.steps.forEach(function (s, i) {
            (s.show || []).forEach(function (id) {
              var n = doc.getElementById(id);
              if (!n) { self.problems.push(self.url + ': step ' + (i + 1) + ' shows unknown id "' + id + '"'); return; }
              if (self.at[id]) self.problems.push(self.url + ': id "' + id + '" is shown by steps ' + self.at[id] + ' and ' + (i + 1));
              n.classList.add('sa');
              self.nodes[id] = n; self.at[id] = i + 1;
            });
            (s.fx || []).forEach(function (id) { self.fxAt[id] = true; });
            Object.keys(s.move || {}).forEach(function (id) {
              if (!doc.getElementById(s.move[id])) self.problems.push(self.url + ': step ' + (i + 1) + ' moves "' + id + '" from unknown id "' + s.move[id] + '"');
            });
            Object.keys(s.merge || {}).forEach(function (id) {
              (s.merge[id] || []).forEach(function (src) {
                if (!doc.getElementById(src)) self.problems.push(self.url + ': step ' + (i + 1) + ' merges unknown id "' + src + '" into "' + id + '"');
              });
            });
          });
          self.media.classList.add('sa-live');
          resolve();
        });
        o.addEventListener('error', function () { reject(new Error('svg failed to load')); });
        o.data = img.currentSrc || img.src;
        self.media.insertBefore(o, img);
      });
    });
    this.ready.catch(function (err) { self.fail(err.message); });
    return this.ready;
  };

  function centre(n) { var b = n.getBBox(); return { x: b.x + b.width / 2, y: b.y + b.height / 2 }; }

  // Draw step k (0 = the finished picture). `fly`: play this step's entrance.
  Player.prototype.draw = function (k, fly) {
    var self = this, doc = this.doc, still = REDUCED.matches;
    this.root.classList.toggle('sa-still', still);
    // copies still in flight from the previous step
    (this.ghosts || []).forEach(function (g) { if (g.parentNode) g.parentNode.removeChild(g); });
    (this.ghostTimers || []).forEach(clearTimeout);
    this.ghosts = []; this.ghostTimers = [];
    var step = k > 0 && this.steps[k - 1];
    var merge = (fly && !still && step && step.merge) || {};
    Object.keys(this.nodes).forEach(function (id) {
      var n = self.nodes[id], at = self.at[id];
      // a merge target waits for its sources to land (set before anything forces a style pass)
      n.style.transform = ''; n.style.transitionDelay = merge[id] ? '620ms' : '';
      n.classList.toggle('sa-off', k > 0 && at > k);
      n.classList.toggle('sa-new', k > 0 && at === k && !self.fxAt[id]);
      n.classList.toggle('sa-old', k > 0 && at < k && !!self.fxAt[id]);
    });
    if (!fly || still || !step || !(step.move || step.merge)) return;
    var ids = Object.keys(step.move || {}), moved = [], ghosts = [];
    // merge: a copy of every source flies to the target, which fades in as they land
    Object.keys(step.merge || {}).forEach(function (id) {
      var n = self.nodes[id];
      if (!n) return;
      var b = centre(n);
      (step.merge[id] || []).forEach(function (src) {
        var from = doc.getElementById(src);
        if (!from) return;
        var a = centre(from), g = from.cloneNode(true);
        g.removeAttribute('id');
        g.setAttribute('class', 'sa sa-ghost');
        g.style.transform = '';
        self.root.appendChild(g);
        ghosts.push([g, 'translate(' + (b.x - a.x) + 'px,' + (b.y - a.y) + 'px)']);
        self.ghosts.push(g);
      });
    });
    ids.forEach(function (id, i) {
      var n = self.nodes[id], from = doc.getElementById(step.move[id]);
      if (!n || !from) return;
      var a = centre(from), b = centre(n);
      n.classList.add('sa-jump');
      n.style.transform = 'translate(' + (a.x - b.x) + 'px,' + (a.y - b.y) + 'px)';
      moved.push([n, Math.min(i * 18, 360)]);
    });
    void this.root.getBoundingClientRect();   // commit the start positions
    ghosts.forEach(function (g) { g[0].style.transform = g[1]; });
    if (ghosts.length) {
      this.ghostTimers.push(setTimeout(function () { ghosts.forEach(function (g) { g[0].classList.add('sa-off'); }); }, 700));
      this.ghostTimers.push(setTimeout(function () { ghosts.forEach(function (g) { if (g[0].parentNode) g[0].parentNode.removeChild(g[0]); }); }, 1150));
    }
    moved.forEach(function (m) {
      m[0].classList.remove('sa-jump');
      m[0].style.transitionDelay = m[1] + 'ms';
      m[0].style.transform = '';
    });
  };

  Player.prototype.go = function (k) {
    var self = this, n = this.steps.length;
    if (this.broken || !n) return Promise.resolve();
    k = Math.max(0, Math.min(n, k));
    var fly = k === this.cur + 1;
    return this.load().then(function () {
      self.cur = k;
      self.draw(k, fly);
      self.ui();
    }, function () {});
  };

  Player.prototype.ui = function () {
    var n = this.steps.length, k = this.cur, step = k > 0 && this.steps[k - 1];
    if (this.broken) return;
    this.bPlay.innerHTML = (this.playing ? ICONS.pause : ICONS.play) + '<span>' + (this.playing ? '暂停' : (k >= n && n ? '重播' : '播放')) + '</span>';
    this.bPrev.disabled = k <= 0;
    this.bNext.disabled = !n || k >= n;
    this.bReset.disabled = k <= 0;
    this.count.textContent = n ? (k + ' / ' + n) : '';
    Array.prototype.forEach.call(this.prog.children, function (b, i) {
      b.classList.toggle('is-done', i + 1 < k);
      b.classList.toggle('is-cur', i + 1 === k);
      if (i + 1 === k) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
    });
    this.cap.classList.toggle('is-intro', !step);
    this.text.textContent = step ? step.caption : (n ? '上图是全部 ' + n + ' 步走完后的状态。点「播放」或「下一步」从第 1 步看起；焦点在控制条上时，← → 逐步，空格播放 / 暂停。' : '');
    this.code.textContent = step && step.code ? step.code : '';
  };

  Player.prototype.toggle = function () { if (this.playing) this.pause(); else this.play(); };
  Player.prototype.pause = function () {
    if (this.timer) { clearTimeout(this.timer); this.timer = null; }
    if (this.playing) { this.playing = false; this.ui(); }
  };
  Player.prototype.play = function () {
    var self = this, n = this.steps.length;
    if (this.broken || !n) return;
    this.playing = true;
    var r = this.host.getBoundingClientRect(), vh = window.innerHeight || document.documentElement.clientHeight;
    if (r.bottom > vh || r.top < 0) this.bar.scrollIntoView({ block: 'end', behavior: REDUCED.matches ? 'auto' : 'smooth' });
    (function tick(first) {
      var k = (first && self.cur >= n) ? 1 : self.cur + 1;
      self.go(k).then(function () {
        if (!self.playing) return;
        if (self.cur >= n) { self.playing = false; self.ui(); return; }
        var words = (self.steps[self.cur - 1].caption || '').length;
        self.timer = setTimeout(function () { tick(false); }, Math.min(7000, 1800 + 55 * words));
      });
    })(true);
  };

  function init() {
    Array.prototype.forEach.call(document.querySelectorAll('img[data-steps]'), function (img) {
      if (img.getAttribute('data-sa')) return;
      img.setAttribute('data-sa', '1');
      instances.push(new Player(img));
    });
  }

  window.StepAnim = {
    init: init,
    instances: instances,
    // every animation, every step; resolves to a list of problems ([] = fine)
    check: function () {
      init();
      return Promise.all(instances.map(function (p) {
        return p.load().then(function () {
          var chain = Promise.resolve();
          p.steps.forEach(function (s, i) {
            chain = chain.then(function () { return p.go(i + 1); }).then(function () {
              if (p.cur !== i + 1) p.problems.push(p.url + ': step ' + (i + 1) + ' did not draw');
              if (!s.caption) p.problems.push(p.url + ': step ' + (i + 1) + ' has no caption');
              (s.show || []).forEach(function (id) {
                var n = p.nodes[id];
                if (n && n.classList.contains('sa-off')) p.problems.push(p.url + ': "' + id + '" still hidden at step ' + (i + 1));
              });
            });
          });
          return chain.then(function () { return p.go(0); });
        }, function () {}).then(function () { return p.problems; });
      })).then(function (lists) { return [].concat.apply([], lists); });
    }
  };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
