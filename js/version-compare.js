// 新旧对比页 (_layouts/version-compare.html): two same-origin iframes; clicking a row of
// the list scrolls the old page to it and the new side to where it is now, opening the post
// it was moved to when that is another one.
(function () {
  var root = document.querySelector('.vc');
  if (!root) return;
  var body = root.querySelector('.vc-body');
  var oldFrame = root.querySelector('.vc-old'), newFrame = root.querySelector('.vc-new');

  // not loaded for a visitor who only sees the author gate
  function load() {
    if (!document.documentElement.classList.contains('author-ok')) return;
    [oldFrame, newFrame].forEach(function (f) { if (f && !f.src) f.src = f.getAttribute('data-src'); });
  }
  load();
  document.addEventListener('blog:viewer', function () { setTimeout(load, 0); });

  function norm(s) {
    return (s || '').replace(/[\s`*_$]/g, '').replace(/^(?:第?[\d〇零一二三四五六七八九十]+(?:[.．]\d+)*(?:[、.．:：)）章节]|(?=\D)))+/, '').toLowerCase();
  }
  function find(frame, item) {
    var doc = frame && frame.contentDocument, art = doc && doc.querySelector('.post-container');
    if (!art) return null;
    var title = norm(item.title), file = item.file, hit = null;
    if (file) {
      hit = Array.prototype.find.call(art.querySelectorAll('img'), function (i) {
        return (i.getAttribute('src') || '').split(/[?#]/)[0].split('/').pop() === file;
      });
      if (hit) return hit;
    }
    var sel = item.kind === 'section' ? 'h2, h3, h4' : '.post-figcaption, figcaption, caption';
    return Array.prototype.find.call(art.querySelectorAll(sel), function (el) {
      var t = norm(el.textContent.replace(/^\s*[图表]\s*\d+\s*[:：]?/, ''));
      return title && t.indexOf(title) === 0;
    }) || null;
  }
  function go(frame, item) {
    var el = find(frame, item);
    if (!el) return false;
    var win = frame.contentWindow, doc = frame.contentDocument;
    // a caption is under its figure: show the figure too
    var from = el.matches('caption') ? el.closest('table') : el.matches('.post-figcaption, figcaption') && el.previousElementSibling || el;
    function top() { win.scrollTo(0, Math.max(0, from.getBoundingClientRect().top + win.pageYOffset - 24)); }
    top();
    setTimeout(top, 500); // lazy images / diagrams above it have taken their height
    var old = doc.querySelector('.vc-hit');
    if (old) old.classList.remove('vc-hit');
    el.classList.add('vc-hit');
    return true;
  }
  function posts() {
    return Array.prototype.map.call(root.querySelectorAll('.vc-post option'), function (o) { return o.value; });
  }
  function shown() { return (newFrame.getAttribute('src') || '').split('?')[0]; }
  // Show the first of `urls` that has `item`, scrolled to it.
  function openNew(urls, item) {
    if (!urls.length) return;
    var url = urls[0], select = root.querySelector('.vc-post');
    function found() { if (!go(newFrame, item)) openNew(urls.slice(1), item); }
    if (url === shown()) { found(); return; }
    var known = posts().indexOf(url) >= 0;
    if (known) select.value = url;
    root.querySelector('.vc-new-name').textContent = known ? '新版' : '另一篇文章';
    root.querySelector('.vc-open-new').href = url;
    newFrame.onload = function () { newFrame.onload = null; found(); };
    newFrame.src = url + '?pane=1';
  }
  function show(name) {
    body.setAttribute('data-show', name);
    Array.prototype.forEach.call(root.querySelectorAll('.vc-tabs button'), function (b) {
      b.setAttribute('aria-selected', String(b.getAttribute('data-pane') === name));
    });
  }
  show('list');

  root.addEventListener('click', function (e) {
    var tab = e.target.closest('.vc-tabs button');
    if (tab) { show(tab.getAttribute('data-pane')); return; }
    var row = e.target.closest('.vc-list li button');
    if (!row) return;
    var on = root.querySelector('.vc-list .is-active');
    if (on) on.classList.remove('is-active');
    row.classList.add('is-active');
    show('old');
    var item = { kind: row.getAttribute('data-kind'), title: row.getAttribute('data-title'), file: row.getAttribute('data-file') };
    go(oldFrame, item);
    if (!newFrame) return;
    var to = row.getAttribute('data-to');
    if (to) item = { kind: item.kind, title: row.getAttribute('data-to-title'), file: row.getAttribute('data-to-file') };
    var urls = to ? [to] : posts();
    // the post on screen first, then the other posts the old one was split into
    if (!to && go(newFrame, item)) return;
    openNew(urls.filter(function (u) { return to || u !== shown(); }), item);
  });
  root.addEventListener('change', function (e) {
    if (e.target.matches('.vc-version')) location.href = e.target.value;
    if (e.target.matches('.vc-post')) {
      openNew([e.target.value], { kind: 'section', title: '', file: '' });
    }
  });
})();
