/*
 * Theme picker — light + three GitHub-derived dark flavors, remembered
 * across visits. On a first visit it follows the OS
 * (prefers-color-scheme); an explicit menu choice overrides it.
 *
 * Load this in <head> WITHOUT defer so the attribute lands before first
 * paint (no flash of the wrong theme). The toggle button + its menu inject
 * themselves once the body exists, so no page needs extra markup.
 */
(function () {
  var KEY = 'asca-theme';
  var root = document.documentElement;
  var BLOT = new Image();
  var INK = new URL('../images/studio/blot.webp', document.currentScript.src).href;

  var MOON = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';
  var SUN = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.2v2.2M12 19.6v2.2M4.2 12H2M22 12h-2.2M5.6 5.6 4 4M20 20l-1.6-1.6M18.4 5.6 20 4M4 20l1.6-1.6"/></svg>';

  /* mode: which structural CSS applies ([data-theme]); dot: the menu's
     swatch preview. Order here is the order the menu renders in. */
  var THEMES = [
    { key: 'light', mode: 'light', label: 'Light', dot: '#ffffff' },
    { key: 'gh-dark', mode: 'dark', label: 'GitHub Dark', dot: '#0d1117' },
    { key: 'gh-dimmed', mode: 'dark', label: 'GitHub Dark Dimmed', dot: '#22272e' },
    { key: 'gh-hc', mode: 'dark', label: 'GitHub Dark High Contrast', dot: '#0a0c10' }
  ];

  /* First visit: follow the OS — dark OS gets GitHub Dark Dimmed
     (warmer, lower-contrast than plain gh-dark), light OS gets light.
     Only an explicit choice made in the menu sticks (localStorage). */
  var DEFAULT_DARK_KEY = 'gh-dimmed';

  function themeFor(key) {
    for (var i = 0; i < THEMES.length; i++) {
      if (THEMES[i].key === key) return THEMES[i];
    }
    return null;
  }

  function stored() {
    try {
      return localStorage.getItem(KEY);
    } catch (e) {
      return null;
    }
  }

  function save(key) {
    try {
      localStorage.setItem(KEY, key);
    } catch (e) {
      /* private mode — the choice just won't persist */
    }
  }

  function resolveInitial() {
    var v = stored();
    if (v === 'dark') return DEFAULT_DARK_KEY; /* migrate the old matte-black value */
    if (v && themeFor(v)) return v;
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
      return DEFAULT_DARK_KEY;
    }
    return 'light';
  }

  function apply(key) {
    var t = themeFor(key) || themeFor(DEFAULT_DARK_KEY);
    root.setAttribute('data-theme', t.mode);
    if (t.mode === 'dark') {
      root.setAttribute('data-flavor', t.key);
    } else {
      root.removeAttribute('data-flavor');
    }
    root.style.colorScheme = t.mode;
    return t;
  }

  var current = apply(resolveInitial());

  function flip() {
    current = apply(current.mode === 'dark' ? 'light' : DEFAULT_DARK_KEY);
    save(current.key);
  }

  /* the click point, or the middle of the thing when it came from a key */
  function spot(e, el) {
    var b = el.getBoundingClientRect();
    return e.detail ? [e.clientX, e.clientY] : [b.left + b.width / 2, b.top + b.height / 2];
  }

  /* An ink blot growing from a point until it covers the page. The blot is
     solid across 60% of its width, so this size reaches the far corner. */
  function ink(x, y) {
    var size = 2 * Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y)) / 0.6;
    return {
      maskImage: ['url(' + INK + ')', 'url(' + INK + ')'],
      maskRepeat: ['no-repeat', 'no-repeat'],
      maskSize: ['0px 0px', size + 'px ' + size + 'px'],
      maskPosition: [x + 'px ' + y + 'px', x - size / 2 + 'px ' + (y - size / 2) + 'px']
    };
  }

  function animate(side, frames, options) {
    return root.animate(frames, Object.assign({ fill: 'both', pseudoElement: '::view-transition-' + side }, options));
  }

  /* finished animations keep their last frame and would leak into the next turn */
  function tidy() {
    document.getAnimations({ subtree: true }).forEach(function (a) {
      if ((a.effect.pseudoElement || '').startsWith('::view-transition')) a.cancel();
    });
  }

  /* Load the other half of each drawing on screen. Runs as the pointer
     reaches the button, so the turn can start the moment it is clicked. */
  function warm() {
    var dark = current.mode === 'dark';
    return Array.from(document.querySelectorAll(dark ? 'img.night' : 'img.day')).filter(function (img) {
      var b = img.getBoundingClientRect();
      return b.bottom > 0 && b.top < innerHeight;
    }).map(function (img) {
      var other = dark ? img.previousElementSibling : img.nextElementSibling;
      other.loading = 'eager';
      return other.decode();
    });
  }

  var turning = false;

  async function dayNight(e) {
    if (turning) return;
    if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) return flip();
    turning = true;
    var from = spot(e, e.currentTarget);
    await Promise.allSettled(warm().concat(BLOT.decode()));

    var turn = document.startViewTransition(flip);
    turn.finished.then(function () {
      tidy();
      turning = false;
    });
    await turn.ready;

    /* one motion: the sun is tugged and flies up, the ink spreads from the
       click, the moon comes down on its thread and swings to rest */
    var solid = { opacity: [1, 1], mixBlendMode: ['normal', 'normal'] };
    animate('old(sky)', Object.assign({ transform: ['none', 'translateY(14px)', 'translateY(-170px)'], offset: [0, 0.35, 1] }, solid),
      { duration: 460, easing: 'ease-in-out' });
    animate('new(root)', ink(from[0], from[1]), { duration: 1250, delay: 80, easing: 'cubic-bezier(.45, 0, .55, 1)' });
    animate('new(sky)', Object.assign({
      transform: ['translateY(-170px) rotate(0deg)', 'translateY(8px) rotate(6deg)', 'translateY(0px) rotate(-4deg)', 'translateY(0px) rotate(2deg)', 'translateY(0px) rotate(0deg)'],
      offset: [0, 0.4, 0.62, 0.82, 1], easing: ['cubic-bezier(.2, .7, .4, 1)', 'ease-in-out', 'ease-in-out', 'ease-in-out']
    }, solid), { duration: 1000, delay: 330 });
  }

  /* Page to page. A page opens out of the picture that links to it: the
     canvas, the bookcase, the whiteboard, a post's drawing. picture() finds
     that thing on the page with the link, or its match on the page it opens. */
  var at = [innerWidth / 2, innerHeight / 2];

  function path(url) {
    return new URL(url).pathname.replace(/index\.html$/, '');
  }

  function picture(other) {
    var link = Array.from(document.querySelectorAll('.stage a, .article-title')).find(function (a) {
      return path(a.href) === path(other);
    });
    var item = link && link.closest('.article-item');
    var found = item ? item.querySelectorAll('img') : link ? [link]
      : document.querySelectorAll('.lead .photo, .shelf, .masthead img, .sketch img');
    var el = Array.from(found).find(function (e) { return e.offsetWidth; });
    if (!el) return null;
    var b = el.getBoundingClientRect();
    var l = Math.max(b.left, 0), r = Math.min(b.right, innerWidth);
    var u = Math.max(b.top, 0), d = Math.min(b.bottom, innerHeight);
    return { hasLink: !!link, middle: b.left + b.width / 2, x: (l + r) / 2, y: (u + d) / 2, w: r - l, h: d - u, seen: r > l && d > u };
  }

  /* The camera arrives first, then the ink soaks out to the page's edges. */
  var CAMERA = 800;
  var SOAK = 1100;
  var SHARP = 2.4;

  /* the zoom, but never so little that the room's edges come into view */
  function reach(from, to, k) {
    return Math.max(
      1.01, k, to.x / from.x, to.y / from.y,
      (innerWidth - to.x) / (innerWidth - from.x), (innerHeight - to.y) / (innerHeight - from.y)
    );
  }

  /* A zoom feels even when every moment magnifies by the same factor, so its
     progress follows k^t, slowed at both ends. */
  function zoom(k) {
    var stops = [];
    for (var i = 0; i <= 40; i++) {
      var s = i / 40;
      stops.push(((Math.pow(k, s * s * (3 - 2 * s)) - 1) / (k - 1)).toFixed(4));
    }
    return 'linear(' + stops.join(', ') + ')';
  }

  function move(from, to, k) {
    return 'translate(' + (to.x - k * from.x) + 'px, ' + (to.y - k * from.y) + 'px) scale(' + k + ')';
  }

  addEventListener('pageswap', function (e) {
    if (!e.viewTransition) return;
    sessionStorage.setItem('asca-step', JSON.stringify({ from: location.href, at: at, was: picture(e.activation.entry.url) }));
  });

  addEventListener('pagereveal', async function (e) {
    if (!e.viewTransition) return;
    var step = JSON.parse(sessionStorage.getItem('asca-step'));
    e.viewTransition.finished.then(tidy);
    await e.viewTransition.ready;

    /* keep the old page up while the pictures on screen load, so nothing pops
       in or stutters mid-move; if the main one is still missing after 0.6 s,
       just open the page */
    var hold = animate('old(root)', { zIndex: [2, 2] }, { duration: 1000 });
    hold.pause();
    /* paint with the ink once, out of sight, so its first real frame is not blank */
    var prime = animate('new(root)', ink(0, 0), { duration: 1000 });
    prime.pause();
    prime.currentTime = 500;
    BLOT.src = INK;
    var seen = Array.from(document.images).filter(function (img) {
      return img.offsetWidth && img.getBoundingClientRect().top < innerHeight;
    });
    var needed = [BLOT].concat(seen.filter(function (img) {
      return img.closest('.stage, .lead, .masthead, .sketch');
    }));
    await Promise.race([
      Promise.allSettled([BLOT].concat(seen).map(function (img) { return img.decode(); })),
      new Promise(function (done) { setTimeout(done, 600); })
    ]);
    if (!needed.every(function (img) { return img.naturalWidth && img.complete; })) return e.viewTransition.skipTransition();

    /* on a phone the studio slides sideways: bring the thing back into view */
    var now = picture(step.from);
    var room = document.querySelector('.room');
    if (room && now && now.hasLink) {
      room.scrollLeft += now.middle - innerWidth / 2;
      now = picture(step.from);
    }
    await new Promise(function (done) { requestAnimationFrame(function () { requestAnimationFrame(done); }); });
    prime.cancel();
    hold.cancel();

    var was = step.was;
    if (!was || !now || !was.seen || !now.seen || was.hasLink === now.hasLink) {
      return animate('new(root)', ink(step.at[0], step.at[1]), { duration: 1000, easing: 'cubic-bezier(.45, 0, .55, 1)' });
    }

    /* both pages move as one camera, so the thing and its match stay aligned;
       going back plays the same move in reverse */
    var back = now.hasLink;
    var small = back ? now : was;
    var large = back ? was : now;
    /* Zoom until the two match. If that would magnify the room past the point
       where it stays sharp, push in less and meet the picture halfway. */
    var k = reach(small, large, Math.max(large.w / small.w, large.h / small.h));
    if (k > SHARP) {
      large.x = (large.x + small.x) / 2;
      large.y = (large.y + small.y) / 2;
      k = reach(small, large, SHARP);
    }
    var roomSide = back ? 'new(root)' : 'old(root)';
    var pageSide = back ? 'old(root)' : 'new(root)';
    var play = { duration: CAMERA, easing: zoom(k), direction: back ? 'reverse' : 'normal', delay: back ? SOAK - CAMERA : 0 };
    animate(roomSide, { transform: ['none', move(small, large, k)] }, play);
    animate(pageSide, { transform: [move(large, small, 1 / k), 'none'], zIndex: [1, 1] }, play);
    animate(pageSide, ink(large.x, large.y), { duration: SOAK, easing: 'cubic-bezier(.24, 0, .6, .2)', direction: play.direction });
  });

  function mount() {
    if (document.querySelector('.theme-picker')) return;

    /* Studio pages (css/studio.css) have one day and one night, switched by
       the hanging sun or moon and by the studio's lamps, not by this menu. */
    var lights = document.querySelectorAll('.day-night');
    if (lights.length) {
      BLOT.src = INK;
      lights.forEach(function (b) {
        b.addEventListener('click', dayNight);
        b.addEventListener('pointerenter', warm);
      });
      document.addEventListener('click', function (e) { at = spot(e, e.target); }, true);
      return;
    }

    var wrap = document.createElement('div');
    wrap.className = 'theme-picker';

    var btn = document.createElement('button');
    btn.className = 'theme-toggle';
    btn.type = 'button';
    btn.setAttribute('aria-haspopup', 'menu');
    btn.setAttribute('aria-expanded', 'false');

    var menu = document.createElement('div');
    menu.className = 'theme-menu';
    menu.setAttribute('role', 'menu');
    menu.hidden = true;

    var items = THEMES.map(function (t) {
      var item = document.createElement('button');
      item.type = 'button';
      item.setAttribute('role', 'menuitemradio');
      item.dataset.key = t.key;

      var dot = document.createElement('span');
      dot.className = 'theme-dot';
      dot.style.background = t.dot;

      var label = document.createElement('span');
      label.className = 'theme-label';
      label.textContent = t.label;

      var check = document.createElement('span');
      check.className = 'theme-check';
      check.textContent = '✓';
      check.setAttribute('aria-hidden', 'true');

      item.appendChild(dot);
      item.appendChild(label);
      item.appendChild(check);

      item.addEventListener('click', function () {
        current = apply(t.key);
        save(t.key);
        syncButton();
        syncMenu();
        closeMenu();
        btn.focus();
      });

      menu.appendChild(item);
      return item;
    });

    function syncButton() {
      var dark = current.mode === 'dark';
      btn.innerHTML = dark ? MOON : SUN;
      var label = 'Theme: ' + current.label + '. Choose a theme';
      btn.setAttribute('aria-label', label);
      btn.title = label;
    }

    function syncMenu() {
      items.forEach(function (item) {
        item.setAttribute('aria-checked', String(item.dataset.key === current.key));
      });
    }

    function onDocClick(e) {
      if (!wrap.contains(e.target)) closeMenu();
    }

    function onKeydown(e) {
      if (e.key === 'Escape') {
        closeMenu();
        btn.focus();
      }
    }

    function openMenu() {
      menu.hidden = false;
      btn.setAttribute('aria-expanded', 'true');
      document.addEventListener('click', onDocClick, true);
      document.addEventListener('keydown', onKeydown);
    }

    function closeMenu() {
      menu.hidden = true;
      btn.setAttribute('aria-expanded', 'false');
      document.removeEventListener('click', onDocClick, true);
      document.removeEventListener('keydown', onKeydown);
    }

    btn.addEventListener('click', function () {
      if (menu.hidden) openMenu();
      else closeMenu();
    });

    syncButton();
    syncMenu();

    wrap.appendChild(btn);
    wrap.appendChild(menu);
    document.body.appendChild(wrap);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount);
  else mount();
})();
