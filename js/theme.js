/*
 * Day and night, and the moves between pages. The first visit follows the
 * OS; a click on the sun or moon is remembered after that.
 *
 * Load this in <head> WITHOUT defer so the attribute lands before first
 * paint (no flash of the wrong theme).
 */
(function () {
  var KEY = 'asca-theme';
  var root = document.documentElement;
  var BLOT = new Image();
  var INK = new URL('../images/studio/blot.webp', document.currentScript.src).href;

  function stored() {
    try {
      return localStorage.getItem(KEY);
    } catch (e) {
      return null;
    }
  }

  function apply(mode) {
    root.dataset.theme = root.style.colorScheme = mode;
    return mode;
  }

  /* Older visits may have stored one of three dark flavours (gh-dark,
     gh-dimmed, gh-hc): anything that is not 'light' is night now. */
  var first = stored() || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  var current = apply(first === 'light' ? 'light' : 'dark');

  function flip() {
    current = apply(current === 'dark' ? 'light' : 'dark');
    try {
      localStorage.setItem(KEY, current);
    } catch (e) {
      /* private mode: the choice just won't persist */
    }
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
    var dark = current === 'dark';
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

  /* Every <button class="day-night">: the hanging sun or moon, and the
     studio's two lamps. */
  function mount() {
    BLOT.src = INK;
    document.querySelectorAll('.day-night').forEach(function (b) {
      b.addEventListener('click', dayNight);
      b.addEventListener('pointerenter', warm);
    });
    document.addEventListener('click', function (e) { at = spot(e, e.target); }, true);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount);
  else mount();
})();
