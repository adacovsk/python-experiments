"""A review page for every finished icon: labelled, grouped by ability type,
click-to-select, with the `--reroll` command for the selection ready to copy.

Written next to the icons as `gallery.html` after builds. Opened from disk it is a
snapshot of the icons at the time it was written. Served by `serve.py`
(`pixi run icons-gallery`) it is live: it polls `gallery.json`, which the server
reads fresh from disk, so icons appear as a running batch finishes them and a
re-rolled icon refreshes in place. Nothing is uploaded anywhere either way.

Live, each icon can also be approved (moved from the To review tab to Approved) and
have its prompt edited: the editor shows the full prompt the next repaint sends, and
the style line every prompt in its sets ends with (prompts.py, styles.json). A review mark is the icon's mtime, kept in
`<set>/reviewed.json`, so a regenerated icon comes back up for review on its own.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from abilities import Ability
from compose import look

REPO = Path(__file__).resolve().parents[2]

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Icon review</title>
<style>
:root { --bg:#16161b; --card:#202028; --text:#e8e4dc; --muted:#9a968e; --pick:#e0a040; --new:#5fbf7f; }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.4 system-ui, sans-serif; }
header { position:sticky; top:0; z-index:2; background:#101014ee; padding:12px 16px; border-bottom:1px solid #333; }
header h1 { font-size:16px; margin:0 0 8px; }
.bar { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
input[type=search] { flex:1; min-width:180px; padding:6px 8px; background:#222; color:var(--text); border:1px solid #444; border-radius:6px; }
button { padding:6px 10px; background:#333; color:var(--text); border:1px solid #555; border-radius:6px; cursor:pointer; }
#cmd { width:100%; box-sizing:border-box; margin-top:8px; padding:6px 8px; background:#0c0c10; color:var(--pick);
       border:1px solid #444; border-radius:6px; font:12px ui-monospace, monospace; }
#live { font-size:12px; color:var(--muted); }
details { padding:4px 16px; }
summary { font-size:14px; color:var(--muted); margin:12px 0 8px; cursor:pointer; user-select:none; }
summary:hover { color:var(--text); }
.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(128px, 1fr)); gap:10px; }
figure { margin:0; background:var(--card); border:2px solid transparent; border-radius:8px; padding:6px; cursor:pointer; }
figure.picked { border-color:var(--pick); }
figure.queued, figure.rendering, figure.edit-queued, figure.editing { border-color:var(--pick); position:relative; }
figure.queued::after, figure.rendering::after, figure.edit-queued::after, figure.editing::after { position:absolute;
  top:10px; right:10px; padding:2px 6px; border-radius:4px; background:var(--pick); color:#111; font-size:11px; font-weight:600; }
figure.queued::after { content:"queued"; }
figure.rendering::after { content:"regenerating…"; }
figure.edit-queued::after { content:"edit queued"; }
figure.editing::after { content:"editing…"; }
figure.refused { border-color:#c05050; position:relative; }
figure.refused::after { position:absolute; top:10px; right:10px; padding:2px 6px; border-radius:4px; background:#c05050; color:#111;
  font-size:11px; font-weight:600; content:"refused: reword concept"; }
figcaption i { color:var(--pick); font-style:normal; }
dialog ol { margin:4px 0; padding-left:20px; color:var(--muted); font-size:12px; }
figure.fresh { box-shadow:0 0 0 2px var(--new); }
figure img { width:100%; aspect-ratio:1; display:block; }
figcaption { font-size:11px; margin-top:4px; overflow-wrap:anywhere; }
figcaption b { display:block; font-size:12px; }
figcaption span { color:var(--muted); }
/* What the ability does, so the picture can be judged against it; clamped on the card,
   whole in its tooltip and in the editor. */
figcaption p { margin:4px 0 0; color:var(--muted); display:-webkit-box; -webkit-line-clamp:5;
  -webkit-box-orient:vertical; overflow:hidden; overflow-wrap:normal; }
figure { position:relative; }
/* Over the image's top-left corner: the caption's height varies with the description,
   and the queue badge has the top-right. */
.tools { position:absolute; top:10px; left:10px; display:none; gap:4px; }
figure:hover .tools { display:flex; }
.tools button { padding:2px 7px; font-size:13px; background:#111d; }
.tools .unflag { display:none; }
figure.queued .tools .unflag, figure.edit-queued .tools .unflag, figure.refused .tools .unflag { display:inline-block; }
summary button { margin-left:12px; font-size:12px; padding:2px 8px; }
.tabs { display:flex; gap:4px; margin-bottom:8px; }
.tabs button { border-radius:6px 6px 0 0; border-bottom:2px solid transparent; background:transparent; }
.tabs button.on { border-bottom-color:var(--pick); color:var(--pick); background:#222; }
dialog { background:var(--card); color:var(--text); border:1px solid #555; border-radius:10px; width:min(720px, 92vw); }
dialog::backdrop { background:#000a; }
dialog h2 { font-size:15px; margin:0 0 4px; }
dialog img { width:160px; float:right; margin:0 0 8px 12px; border-radius:8px; }
dialog .part { clear:both; margin-top:12px; }
dialog .part b { font-size:12px; color:var(--muted); font-weight:400; }
dialog textarea { width:100%; box-sizing:border-box; min-height:84px; margin:4px 0; padding:6px; background:#111;
  color:var(--text); border:1px solid #444; border-radius:6px; font:13px/1.4 system-ui, sans-serif; }
dialog .row { display:flex; gap:6px; flex-wrap:wrap; }
dialog .note { color:var(--muted); font-size:12px; }
dialog .desc { margin:4px 0 0; font-size:13px; white-space:pre-wrap; max-height:30vh; overflow:auto; }
dialog pre { white-space:pre-wrap; margin:4px 0; padding:6px; background:#0c0c10; border:1px solid #333; border-radius:6px;
  font:12px/1.45 ui-monospace, monospace; }
dialog .subject { color:var(--text); }
dialog .colours { color:var(--pick); }
dialog .style { color:#8fb0d8; }
</style></head><body>
<header>
  <h1 id="title">Icon review</h1>
  <div class="tabs"><button id="tab-pending">To review (<span id="npend">0</span>)</button><button id="tab-approved">Approved (<span id="nrev">0</span>)</button></div>
  <p id="how" style="margin:0 0 8px;color:var(--muted);font-size:12px"></p>
  <div class="bar">
    <input type="search" id="q" placeholder="Filter by key, name, concept or description">
    <button id="copy">Copy reroll command</button>
    <button id="clear">Clear selection</button>
    <button id="fold">Collapse all</button>
    <button id="unfold">Expand all</button>
    <span id="n">0 selected</span>
    <span id="live"></span>
    <label id="local-wrap" style="display:none" title="The local FLUX.2 renderer (icon-gen-local service). It keeps a CPU core busy while on. Starts or stops it now; whether it runs after a reboot is left to its systemd setup.">
      <input type="checkbox" id="local"> Local renders</label>
  </div>
  <input id="cmd" readonly value="">
</header>
<main id="main"></main>
<dialog id="edit"><form method="dialog">
  <img id="eimg" alt="">
  <h2 id="ename"></h2>
  <p id="edesc" class="desc"></p>
  <div class="part">
    <b>Improve this picture</b>
    <p class="note">Say what to change ("make the flame blue", "remove the second hand"); the rest of the
      picture is kept. Done by the Cloudflare build, so it waits for the daily allowance if that is spent.
      Every earlier version is kept, so you can step back one edit or revert to the original.
      "Previous picture" brings back the one a repaint replaced (edits and all), and asked again swaps back.
      "Open in image editor" opens a working copy of the picture: save it there
      and it becomes the picture within a few seconds, as one more edit that can be undone. Keep the
      background plain black; the subject is cut out against it.</p>
    <ol id="ehistory"></ol>
    <textarea id="eimprove" placeholder="What to change"></textarea>
    <div class="row"><button type="button" id="eimprove-go">Improve</button><button type="button" id="eundo">Undo last edit</button><button type="button" id="erevert">Revert to original</button><button type="button" id="eprevious">Previous picture</button><button type="button" id="eopen">Open in image editor</button></div>
  </div>
  <div class="part"><b>Prompt — repaints from scratch</b></div>
  <p class="note">Edits the concept line in the concept files. Leave a line empty to fall back to the
    record's own name and description. A concept shared by several records changes all of them;
    the ones not regenerated now pick it up the next time a build reaches them, except pictures that
    were improved or brought back, which keep theirs until regenerated. Regenerating sets the old
    picture aside under glyphs/history/replaced/; "Previous picture" brings it back.</p>
  <div id="eparts"></div>
  <div class="part">
    <b id="estylehead"></b>
    <textarea id="estyle"></textarea>
    <div class="row"><button type="button" id="estyle-this">Save &amp; regenerate this</button><button type="button" id="estyle-save">Save only</button></div>
    <p class="note">Appended to every prompt in these sets. Approved and improved pictures keep theirs;
      the rest pick up a saved style the next time an <code>--all</code> pass reaches them. Keep it asking
      for a plain black background: the subject is cut out by its difference from the backdrop.</p>
  </div>
  <div class="part">
    <b>Full prompt — what the next repaint sends: <span class="subject">subject</span>,
      <span class="colours">palette colours</span>, <span class="style">style</span></b>
    <pre id="efull"></pre>
    <div id="epainted"><b>This picture was painted from</b><pre></pre></div>
  </div>
  <div class="row" style="margin-top:12px"><button value="close">Close</button><span id="estatus" class="note"></span></div>
</form></dialog>
<script>
const SNAPSHOT = __DATA__;
const BACKEND = __BACKEND__, REPO = __REPO__;
const picked = new Set(), seen = new Map();
// Collapsed sections survive live re-renders and reloads; storage can be unavailable
// (private windows), in which case they simply start expanded.
let collapsed = new Set();
try { collapsed = new Set(JSON.parse(localStorage.getItem('icon-gallery-collapsed') || '[]')); } catch {}
const remember = () => { try { localStorage.setItem('icon-gallery-collapsed', JSON.stringify([...collapsed])); } catch {} };
// Two tabs over one list: icons still to look at, and the ones approved.
let tab = 'pending';
try { tab = localStorage.getItem('icon-gallery-tab') === 'approved' ? 'approved' : 'pending'; } catch {}
let current = SNAPSHOT;
const post = (path, body) => fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
const LIVE = location.protocol.startsWith('http');
let first = true;
const $ = id => document.getElementById(id);

function card(e) {
  const f = document.createElement('figure');
  f.dataset.key = e.key;
  f.dataset.text = `${e.members.join(" ")} ${e.name} ${e.concept} ${e.description}`.toLowerCase();
  f.title = e.description ? `${e.description}\n\nConcept: ${e.concept}` : e.concept;
  f.innerHTML = `<img loading="lazy" alt=""><figcaption><b></b><span></span></figcaption>`;
  f.querySelector('img').src = `${e.src}?v=${e.mtime}`;
  f.querySelector('b').textContent = e.name;
  f.querySelector('span').textContent = e.members.length > 1 ? `${e.key} + ${e.members.length - 1} more grades` : e.key;
  if (e.description) {
    const desc = document.createElement('p');
    desc.textContent = e.description;
    f.querySelector('figcaption').appendChild(desc);
  }
  if (e.edits.length) {
    const mark = document.createElement('i');
    mark.textContent = ` · ${e.edits.length} edit${e.edits.length > 1 ? 's' : ''}`;
    mark.title = e.edits.join('\\n');
    f.querySelector('span').after(mark);
  }
  if (LIVE) {
    if (e.queue) f.classList.add(e.queue);
    const tools = document.createElement('div');
    tools.className = 'tools';
    tools.innerHTML = `<button></button><button title="Improve this picture, or edit its prompt">✎</button>` +
      `<button title="Open this picture in the image editor; saving over the file there replaces it">🖌</button>` +
      `<button class="unflag" title="Cancel the queued regeneration or edit">✕</button>`;
    const [ok, edit, paint, unflag] = tools.querySelectorAll('button');
    unflag.addEventListener('click', async ev => {
      ev.stopPropagation();
      f.classList.remove('queued', 'edit-queued', 'refused');
      await fetch('queue', {method: 'POST', headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({set: e.set, key: e.key, queued: false})});
    });
    paint.addEventListener('click', async ev => {
      ev.stopPropagation();
      const r = await post('open', {set: e.set, key: e.key});
      if (!r.ok) alert(`Could not open the editor: ${await r.text()}`);
    });
    ok.textContent = e.reviewed ? '↶' : '✓';
    ok.title = e.reviewed ? 'Send back to review' : 'Looks good: approve';
    ok.addEventListener('click', ev => { ev.stopPropagation(); review([e], !e.reviewed); });
    edit.addEventListener('click', ev => { ev.stopPropagation(); openEditor(e); });
    f.appendChild(tools);
    // Live: a click flags it for regeneration on disk; a running build repaints it and
    // the flag clears itself. A click only ever flags: as a toggle, clicking "regenerate"
    // again on a queued icon silently cancelled the request. ✕ is the one way to un-flag.
    f.addEventListener('click', async () => {
      if (['queued', 'edit-queued', 'rendering', 'editing'].some(c => f.classList.contains(c))) return;
      f.classList.remove('refused');
      f.classList.add('queued');
      await fetch('queue', {method: 'POST', headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({set: e.set, key: e.key, queued: true})});
    });
  } else {
    if (picked.has(e.key)) f.classList.add('picked');
    f.addEventListener('click', () => {
      picked.has(e.key) ? picked.delete(e.key) : picked.add(e.key);
      f.classList.toggle('picked'); refresh();
    });
  }
  return f;
}

function render(entries) {
  current = entries;
  const reviewedCount = entries.filter(e => e.reviewed).length;
  $('nrev').textContent = reviewedCount;
  $('npend').textContent = entries.length - reviewedCount;
  $('tab-pending').classList.toggle('on', tab === 'pending');
  $('tab-approved').classList.toggle('on', tab === 'approved');
  const groups = new Map(), order = new Map();
  for (const e of entries) {
    if (e.reviewed !== (tab === 'approved')) continue;
    if (!groups.has(e.kind)) { groups.set(e.kind, []); order.set(e.kind, e.section); }
    groups.get(e.kind).push(e);
  }
  const main = $('main');
  main.replaceChildren();
  // Abilities by type first, then the other sets, each as its own section.
  const kinds = [...groups.keys()].sort((a, b) => (order.get(a) - order.get(b)) || a.localeCompare(b));
  for (const kind of kinds) {
    const s = document.createElement('details');
    s.open = !collapsed.has(kind);
    s.innerHTML = `<summary></summary><div class="grid"></div>`;
    const queued = groups.get(kind).filter(e => e.queue).length;
    const summary = s.querySelector('summary');
    summary.textContent = `${kind} · ${groups.get(kind).length}${queued ? ` · ${queued} flagged` : ''}`;
    if (LIVE && tab === 'pending') {
      // Review a section by flagging the bad ones, then clearing the rest in one go.
      const rest = document.createElement('button');
      rest.textContent = 'Approve the rest';
      rest.title = 'Every icon in this section that is not flagged and matches the filter';
      rest.addEventListener('click', ev => {
        ev.preventDefault(); ev.stopPropagation();
        const q = $('q').value.toLowerCase();
        const keep = groups.get(kind).filter(e => !e.queue && !e.reviewed && `${e.key} ${e.name} ${e.concept} ${e.description}`.toLowerCase().includes(q));
        if (keep.length && confirm(`Approve ${keep.length} icon(s) in "${kind}"?`)) review(keep, true);
      });
      summary.appendChild(rest);
    }
    s.addEventListener('toggle', () => { s.open ? collapsed.delete(kind) : collapsed.add(kind); remember(); });
    const grid = s.querySelector('.grid');
    for (const e of groups.get(kind)) {
      const f = card(e);
      // Highlight what arrived or changed since the page opened.
      if (!first && seen.get(e.key) !== e.mtime) f.classList.add('fresh');
      grid.appendChild(f);
    }
    main.appendChild(s);
  }
  for (const e of entries) seen.set(e.key, e.mtime);
  first = false;
  $('title').textContent = `Icon review — ${entries.length} icons · click the bad ones`;
  filter();
}

function refresh() {
  const keys = [...picked].sort();
  $('cmd').value = keys.length ? `cd ${REPO} && pixi run icons ${BACKEND}--reroll ${keys.join(',')}` : '';
  $('n').textContent = `${keys.length} selected`;
}
function filter() {
  const q = $('q').value.toLowerCase();
  document.querySelectorAll('figure').forEach(f => f.style.display = f.dataset.text.includes(q) ? '' : 'none');
}
$('q').oninput = filter;
$('fold').onclick = () => document.querySelectorAll('details').forEach(d => d.open = false);
$('unfold').onclick = () => document.querySelectorAll('details').forEach(d => d.open = true);
$('copy').onclick = () => { $('cmd').select(); navigator.clipboard?.writeText($('cmd').value); };
$('clear').onclick = () => { picked.clear(); document.querySelectorAll('figure.picked').forEach(f => f.classList.remove('picked')); refresh(); };

// Moves the icons between tabs at once and saves in the background; the next poll
// confirms. Waiting on the save and a full refetch made every click lag.
function review(list, reviewed) {
  const bySet = new Map();
  for (const e of list) {
    e.reviewed = reviewed;
    if (!bySet.has(e.set)) bySet.set(e.set, []);
    // A card stands for every grade of its item (`_one_per_look`).
    bySet.get(e.set).push(...e.members);
  }
  const y = scrollY;
  render(current);
  scrollTo(0, y);
  for (const [set, keys] of bySet) post('review', {set, keys, reviewed});
}

function openEditor(e) {
  $('ename').textContent = `${e.name} — ${e.key}`;
  $('edesc').textContent = e.description;
  $('edesc').hidden = !e.description;
  $('eimg').src = `${e.src}?v=${e.mtime}`;
  $('estatus').textContent = '';
  const history = $('ehistory');
  history.replaceChildren(...e.edits.map(text => Object.assign(document.createElement('li'), {textContent: text})));
  $('eimprove').value = '';
  $('eundo').disabled = $('erevert').disabled = !e.edits.length;
  $('eprevious').disabled = !e.previous;
  const ask = async (path, body, label) => {
    $('estatus').textContent = 'saving…';
    const r = await post(path, {set: e.set, key: e.key, ...body});
    $('estatus').textContent = r.ok ? label : `failed: ${await r.text()}`;
    poll();
  };
  $('eimprove-go').onclick = () => {
    if ($('eimprove').value.trim()) ask('improve', {text: $('eimprove').value}, 'edit queued');
  };
  $('eundo').onclick = () => ask('undo', {}, 'undo queued');
  $('erevert').onclick = () => {
    if (confirm(`Revert to the original picture, before all ${e.edits.length} edit(s)?`)) ask('undo', {revert: true}, 'revert queued');
  };
  $('eprevious').onclick = () => ask('undo', {previous: true}, 'previous picture queued');
  $('eopen').onclick = () => ask('open', {}, 'opened in the image editor: save over the file to use it');
  const box = $('eparts');
  box.replaceChildren();
  // The prompt as the build assembles it (prompts.prompt), redrawn as the concept and
  // style are edited. A portrait's subject is put together from its parts by the
  // server, so it updates on save rather than as you type.
  let info = null;
  const single = e.edit.length === 1 && e.edit[0].part === null;
  const full = () => {
    if (!info) return;
    const concept = single ? box.querySelector('textarea').value.trim() : '';
    const pieces = [['subject', concept || info.subject], ['colours', info.colours], ['style', `, ${$('estyle').value.trim()}`]];
    $('efull').replaceChildren(...pieces.map(([cls, text]) => Object.assign(document.createElement('span'), {className: cls, textContent: text})));
    const next = pieces.map(p => p[1]).join('');
    $('epainted').hidden = !info.painted || info.painted === next;
    $('epainted').querySelector('pre').textContent = info.painted;
  };
  const load = async () => {
    const r = await fetch(`prompt.json?set=${encodeURIComponent(e.set)}&key=${encodeURIComponent(e.key)}`, {cache: 'no-store'});
    if (!r.ok) { $('efull').textContent = `could not load the prompt: ${await r.text()}`; return; }
    const keepStyle = info && $('estyle').value !== info.style;
    info = await r.json();
    $('estylehead').textContent = `style · ${info.style_key} — shared by every picture in ${info.style_sets.join(', ')}`;
    if (!keepStyle) $('estyle').value = info.style;
    full();
  };
  $('estyle').oninput = full;
  const saveStyle = async regenerate => {
    $('estatus').textContent = 'saving…';
    const r = await post('style', {set: e.set, key: e.key, text: $('estyle').value, regenerate});
    $('estatus').textContent = r.ok ? `style saved${regenerate === 'this' ? ', flagged for regeneration' : ''}` : `failed: ${await r.text()}`;
    info = null; load(); poll();
  };
  $('estyle-this').onclick = () => saveStyle('this');
  $('estyle-save').onclick = () => saveStyle('none');
  $('efull').textContent = 'loading…';
  $('estyle').value = '';
  $('epainted').hidden = true;
  for (const p of e.edit) {
    const d = document.createElement('div');
    d.className = 'part';
    d.innerHTML = `<b></b><textarea></textarea><div class="row"></div>`;
    d.querySelector('b').textContent = p.part
      ? `${p.part} · ${p.key}${p.uses > 1 ? ` — shared by ${p.uses} in this set` : ''}`
      : `concept · ${p.key}${p.uses > 1 ? ` — shared by ${p.uses}` : ''}`;
    const text = d.querySelector('textarea');
    text.value = p.text;
    text.placeholder = p.fallback || '(empty: falls back to the name)';
    text.addEventListener('input', full);
    const row = d.querySelector('.row');
    const save = async regenerate => {
      $('estatus').textContent = 'saving…';
      const r = await post('concept', {set: e.set, key: e.key, part: p.part, part_key: p.key, text: text.value, regenerate});
      $('estatus').textContent = r.ok ? `saved${(await r.json()).flagged ? ', flagged for regeneration' : ''}` : `failed: ${await r.text()}`;
      load(); poll();
    };
    const buttons = [['Save & regenerate this', 'this']];
    if (p.uses > 1) buttons.push([`Save & regenerate all ${p.uses}`, 'all']);
    buttons.push(['Save only', 'none']);
    for (const [label, mode] of buttons) {
      const b = document.createElement('button');
      b.type = 'button'; b.textContent = label;
      b.addEventListener('click', () => save(mode));
      row.appendChild(b);
    }
    box.appendChild(d);
  }
  load();
  $('edit').showModal();
}

for (const name of ['pending', 'approved']) {
  $(`tab-${name}`).onclick = () => {
    tab = name;
    try { localStorage.setItem('icon-gallery-tab', tab); } catch {}
    render(current);
  };
}

let last = '';
async function poll() {
  if (!LIVE) return;
  try {
    const entries = await (await fetch('gallery.json', {cache: 'no-store'})).json();
    const sig = JSON.stringify(entries.map(e => [e.key, e.mtime, e.queue, e.reviewed, e.concept, e.edits.length, e.previous]));
    if (sig !== last) { last = sig; render(entries); }
    $('live').textContent = `live · ${new Date().toLocaleTimeString()}`;
  } catch { $('live').textContent = 'live · server not responding'; }
  pollLocal();
}

// The checkbox follows the service, so a change made outside the page shows up too;
// a poll landing mid-switch leaves it alone.
let switching = false;
async function pollLocal() {
  if (switching) return;
  try { $('local').checked = (await (await fetch('local.json', {cache: 'no-store'})).json()).enabled; } catch {}
}
$('local').onchange = async () => {
  const box = $('local');
  switching = true; box.disabled = true;
  try {
    const r = await post('local', {enabled: box.checked});
    if (r.ok) box.checked = (await r.json()).enabled;
    else { box.checked = !box.checked; alert(`Could not switch local renders: ${r.status} ${r.statusText}`); }
  } catch { box.checked = !box.checked; }
  switching = false; box.disabled = false;
};

render(SNAPSHOT);
if (LIVE) {
  for (const id of ['copy', 'clear', 'n', 'cmd']) $(id).style.display = 'none';
  $('local-wrap').style.display = '';
  $('how').textContent = 'Click an icon to flag it for regeneration; ✕ on a flagged one cancels it. ' +
    'Hover for ✓ (approve), ✎ (improve this picture or edit its prompt) and 🖌 (open it in the image editor). A running build repaints flagged icons first; ' +
    'the new one swaps in with a green outline, and a regenerated approved icon moves back to To review.';
  last = JSON.stringify(SNAPSHOT.map(e => [e.key, e.mtime, e.queue, e.reviewed, e.concept, e.edits.length, e.previous]));
  poll(); setInterval(poll, 5000);
} else {
  $('live').textContent = 'snapshot — run `pixi run icons-gallery` for live updates';
}
</script></body></html>
"""


def queue_states(icons_dir: Path) -> dict[str, str]:
    """key -> "queued" while waiting, "rendering" once a build has claimed it, and
    "edit-queued" / "editing" for an improve or undo request (a flag with content);
    unflagged keys are absent. One listing of the folder, not a glob per icon: compiling
    a pattern for each of hundreds of keys was most of a gallery poll's time."""
    queue = icons_dir.parent.parent / "queue"
    states: dict[str, str] = {}
    for flag in queue.iterdir() if queue.is_dir() else ():
        key, claimed, suffix = flag.name.partition(".")
        if suffix == "refused":
            # The last request was refused by the content filter (build.drain); any live
            # flag or claim for the key says more.
            states.setdefault(key, "refused")
            continue
        # A plain flag outranks a claim: re-flagged while rendering means "do it again".
        if not claimed or states.get(key) in (None, "refused"):
            try:
                edit = flag.stat().st_size > 0
            except FileNotFoundError:
                continue  # claimed or finished between the listing and this look
            states[key] = ("editing" if edit else "rendering") if claimed else ("edit-queued" if edit else "queued")
    return states


def replaced_versions(history: Path) -> dict[str, list[int]]:
    """picture -> the timestamps of its set-aside versions in `history/replaced/`
    (`<picture>@<ns>/`), for "Previous picture"."""
    versions: dict[str, list[int]] = {}
    replaced = history / "replaced"
    for directory in replaced.iterdir() if replaced.is_dir() else ():
        picture, _, stamp = directory.name.rpartition("@")
        if picture and stamp.isdigit():
            versions.setdefault(picture, []).append(int(stamp))
    return versions


def reviewed_path(icons_dir: Path) -> Path:
    return icons_dir.parent.parent / "reviewed.json"


def reviewed_marks(icons_dir: Path) -> dict[str, int]:
    """key -> the mtime of the icon that was reviewed."""
    path = reviewed_path(icons_dir)
    return json.loads(path.read_text()) if path.exists() else {}


def entries(icons_dir: Path, base: Path, abilities: dict[str, Ability], concepts: dict[str, str],
            set_name: str = "", section: int = 0, heading: str | None = None,
            parts: dict[str, dict[str, str]] | None = None) -> list[dict]:
    """Every icon on disk whose key is still a record, as the page renders them.

    `heading` groups the whole set under one title (Conditions); without it each
    record's own type is its group (Spell, Class...). `section` orders the sets.
    `parts` holds a portrait set's per-part concept lines (`{"ancestry": {...}}`);
    an icon set's lines are `concepts`, one per picture."""
    marks = reviewed_marks(icons_dir)
    queued = queue_states(icons_dir)
    manifest_path = icons_dir.parent.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    previous = replaced_versions(icons_dir.parent.parent / "glyphs" / "history")
    uses = Counter(p for ability in abilities.values() for p in ability.parts)
    shared = Counter(ability.picture for ability in abilities.values() if ability.picture)
    found = []
    # "*.png" alone would also match a half-written "<key>.<pid>.part"-style temp file
    # only if it ended in .png; the stem check keeps any dotted name out regardless.
    for path in sorted(icons_dir.glob("*.png")):
        if "." in path.stem:
            continue
        ability = abilities.get(path.stem)
        if ability is None:
            continue
        mtime = int(path.stat().st_mtime)
        if ability.parts:
            edit = [{"part": part, "key": key, "text": (parts or {}).get(part, {}).get(key, ""),
                     "uses": uses[(part, key)], "fallback": ""} for part, key in ability.parts]
        else:
            picture = ability.picture or path.stem
            edit = [{"part": None, "key": picture, "text": concepts.get(picture, ""),
                     "uses": shared[picture] or 1,
                     "fallback": ability.prompt_subject()}]
        found.append({
            "key": path.stem,
            "name": ability.name,
            "kind": heading or ability.kind,
            "set": set_name,
            "section": section,
            "concept": concepts.get(ability.picture or path.stem) or ability.subject or "",
            "description": ability.shown,
            "src": path.relative_to(base).as_posix(),
            # Changes when an icon is re-rolled, so the page reloads that one image.
            "mtime": mtime,
            "queue": queued.get(path.stem, ""),
            # A mark on an older picture does not count: the new one has not been seen.
            "reviewed": marks.get(path.stem) == mtime,
            "edit": edit,
            # The improvements applied to the current picture, oldest first.
            "edits": manifest.get(ability.picture or path.stem, {}).get("edits", []),
            # How many pictures a repaint replaced and "Previous picture" can bring back.
            "previous": len(previous.get(ability.picture or path.stem, [])),
        })
    return _one_per_look(found, abilities)


def _one_per_look(found: list[dict], abilities: dict[str, Ability]) -> list[dict]:
    """`found` with the grades of one item folded into a single card.

    A graded family's members share a picture and differ only by their grade stars
    (`compose.look`), so they are reviewed as one: the card shows the family's own
    member (the key its picture is named after), else its lowest grade, and approving
    it approves every member. It counts as reviewed only once every member's current icon is."""
    groups: dict[tuple, list[dict]] = {}
    for entry in found:
        groups.setdefault(look(abilities[entry["key"]]), []).append(entry)
    folded = []
    for members in groups.values():
        shown = min(members, key=lambda e: (e["key"] != abilities[e["key"]].picture, abilities[e["key"]].grade))
        folded.append({
            **shown,
            "members": [e["key"] for e in members],
            "mtime": max(e["mtime"] for e in members),
            "queue": next((e["queue"] for e in members if e["queue"]), ""),
            "reviewed": all(e["reviewed"] for e in members),
        })
    return folded


def write(dest: Path, icons_dir: Path, abilities: dict[str, Ability], concepts: dict[str, str], backend: str) -> Path:
    """A static snapshot of one set (written by builds next to its icons)."""
    return write_page(dest, entries(icons_dir, dest.parent, abilities, concepts, dest.parent.name), backend)


def write_page(dest: Path, data: list[dict], backend: str) -> Path:
    flag = "--backend cloudflare " if backend == "cloudflare" else ""
    page = (PAGE
            # "</" cannot appear inside the inline script, or a concept could end it early.
            .replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
            .replace("__BACKEND__", json.dumps(flag))
            # The command is pasted into whatever terminal is open, so it carries its own cd.
            .replace("__REPO__", json.dumps(str(REPO))))
    dest.write_text(page)
    return dest
