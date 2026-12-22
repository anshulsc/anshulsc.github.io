/*
 * Passphrase gate for the locked notes series.
 *
 * This is a courtesy lock, not security: the page content still ships to the
 * browser and is visible in view-source / devtools. It keeps casual visitors
 * out of the drafts, nothing more. Do not put anything genuinely private here.
 *
 * Unlocking is remembered in localStorage and covers every gated page.
 */
(function () {
  var KEY = 'asca-notes-unlocked';
  var HASH = 'e0f895872d65b2528feec97350a3a212b3d4ab88748e25d022a34641d338216b';

  var ROOT = new URL('..', document.currentScript.src).href;

  if (typeof localStorage !== 'undefined' && localStorage.getItem(KEY) === HASH) return;

  /* colours and fonts come from css/studio.css, which every page here loads */
  var STYLE = [
    'body.gate-lock > *:not(.gate){visibility:hidden}',
    'body.gate-lock{overflow:hidden}',
    '.gate{position:fixed;inset:0;z-index:9;display:grid;place-items:center;padding:24px;background:var(--paper)}',
    '.gate-box{width:100%;max-width:400px;text-align:center}',
    '.gate-mark{width:72px;margin:0 auto 18px;border-radius:50%}',
    '.gate h1{font-size:2.2rem}',
    '.gate p{margin:10px 0 20px;color:var(--soft)}',
    '.gate form{display:flex;gap:10px}',
    '.gate input{flex:1;min-width:0;padding:8px 2px;border:0;border-bottom:1.5px solid var(--ink);border-radius:0;background:none;color:inherit;font:inherit}',
    '.gate button{padding:8px 18px;border:1.5px solid var(--ink);border-radius:3px 8px 4px 7px;background:var(--ink);color:var(--paper);font:inherit;font-weight:500;cursor:pointer}',
    '.gate .gate-msg{min-height:1.5em;margin:12px 0;color:var(--red)}'
  ].join('');

  function sha256(text) {
    if (window.crypto && window.crypto.subtle && window.TextEncoder) {
      return window.crypto.subtle
        .digest('SHA-256', new TextEncoder().encode(text))
        .then(function (buf) {
          return Array.prototype.map
            .call(new Uint8Array(buf), function (b) {
              return ('0' + b.toString(16)).slice(-2);
            })
            .join('');
        });
    }
    return Promise.resolve(null);
  }

  function mount() {
    var style = document.createElement('style');
    style.textContent = STYLE;
    document.head.appendChild(style);

    var gate = document.createElement('div');
    gate.className = 'gate';
    gate.innerHTML =
      '<div class="gate-box">' +
      '<img class="gate-mark" src="' + ROOT + 'images/avatar.png" alt="">' +
      '<h1>These notes are locked</h1>' +
      '<p>Course notes in progress. Drop in the passphrase to read on.</p>' +
      '<form><input type="password" autocomplete="current-password" ' +
      'placeholder="passphrase" aria-label="Passphrase" autofocus>' +
      '<button type="submit">Unlock</button></form>' +
      '<p class="gate-msg" role="status"></p>' +
      '<a href="' + ROOT + 'writing/">Back to writing</a>' +
      '</div>';

    document.body.classList.add('gate-lock');
    document.body.appendChild(gate);

    var form = gate.querySelector('form');
    var input = gate.querySelector('input');
    var msg = gate.querySelector('.gate-msg');
    input.focus();

    form.addEventListener('submit', function (e) {
      e.preventDefault();
      sha256(input.value).then(function (hex) {
        if (hex === null) {
          msg.textContent = 'This gate needs a browser with SubtleCrypto support.';
          return;
        }
        if (hex !== HASH) {
          msg.textContent = 'Not quite. Try again.';
          input.select();
          return;
        }
        try {
          localStorage.setItem(KEY, HASH);
        } catch (err) {
          /* private mode: unlocked for this page view only */
        }
        document.body.classList.remove('gate-lock');
        gate.remove();
      });
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount);
  else mount();
})();
