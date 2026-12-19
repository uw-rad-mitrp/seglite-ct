// Benchmark mode: run several examinations one after another through the same worker the app
// uses, and record timings, memory and agreement with a reference label map in one file.

import { gpuWatch, stallError } from './gpuwatch.js';
import { startWatch, startError } from './startwatch.js';

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const KEY = 'seglite-ct-bench-v1';
const FORMAT = 'seglite-ct-bench/1';   // 'totalseg-small-bench/1' before the rename: same content
const REF_SUFFIX = /_(ref|python|seg|refined|nearest)$/;
const stem = (name) => name.replace(/\.nii(\.gz)?$/i, '');
const round = (v, d = 1) => (v == null ? null : Number(v.toFixed(d)));
const params = new URLSearchParams(location.search);
const SET_URL = new URL('../testdata/bench10/manifest.json', import.meta.url);

const state = { standard: null, names: {}, cases: [], list: null, out: null, interrupted: null, running: false, stop: false,
                worker: null, waiting: null, labels: [], hidden: false, wake: null, device: null, countdown: null, noGpu: null };
const ENDED = 'Page ended by the browser (probably memory)';
// Memory mode asked for: 'auto' (fast; if a scan fails in it, the whole run is done again in low memory), 'fast' or 'low' (that mode, no fallback).
const MEMORY = ['auto', 'fast', 'low'];
const memoryChoice = (v) => (MEMORY.includes(v) ? v : 'auto');
const MODE_TEXT = { fast: 'fast', low: 'low memory' };
// A sign of life, kept apart from the results so that it can be written often: when the browser
// ends the page, this is the last moment the examination was known to be running.
const ALIVE = KEY + '-alive';
let aliveAt = 0;
function alive(force) {
  const now = Date.now();
  if (!force && now - aliveAt < 500) return;
  aliveAt = now;
  try { localStorage.setItem(ALIVE, String(now)); } catch { /* not kept */ }
}
const lastAlive = () => { try { return Number(localStorage.getItem(ALIVE)) || null; } catch { return null; } };

function setStatus(text, value = null) {
  $('status').textContent = text;
  $('progress').hidden = value === null;
  if (value !== null) $('progress').value = value;
}
function showError(message) {
  $('error').textContent = message;
  $('error').hidden = !message;
}
function refresh() {
  $('btn-run').disabled = state.running || !state.cases.length || !window.isSecureContext;
  $('btn-std').disabled = state.running || !state.standard || !window.isSecureContext;
  for (const id of ['btn-files', 'btn-list', 'list-url', 'backend', 'mode', 'threads', 'limit', 'label', 'keep', 'resume', 'set', 'fresh', 'memory']) $(id).disabled = state.running;
  $('btn-stop').hidden = !state.running;
}

// ---------------------------------------------------------------------------------- device
async function deviceInfo() {
  const d = {
    user_agent: navigator.userAgent,
    platform: navigator.platform || null,
    hardware_concurrency: navigator.hardwareConcurrency ?? null,
    device_memory_gb: navigator.deviceMemory ?? null,
    max_touch_points: navigator.maxTouchPoints ?? null,
    screen: `${screen.width}x${screen.height} @${window.devicePixelRatio}`,
    secure_context: window.isSecureContext,
    cross_origin_isolated: window.crossOriginIsolated,
    protocol: location.protocol,
    ua_data: null, webgpu: { available: !!navigator.gpu, adapter: null, error: null }, battery: null,
    memory_api: typeof performance.measureUserAgentSpecificMemory === 'function' && window.crossOriginIsolated,
  };
  // none of these questions to the browser may hold the page up
  const within = (promise, ms = 5000) => Promise.race([promise, new Promise((_, rej) => setTimeout(() => rej(new Error(`no answer within ${ms / 1000} s`)), ms))]);
  try {
    d.ua_data = await within(navigator.userAgentData?.getHighEntropyValues(['architecture', 'bitness', 'model', 'platformVersion', 'fullVersionList'])) ?? null;
  } catch { /* not offered */ }
  if (navigator.gpu) {
    try {
      const adapter = await within(navigator.gpu.requestAdapter());
      if (!adapter) d.webgpu.error = 'no adapter';
      else {
        const i = adapter.info || {};
        d.webgpu.adapter = {
          vendor: i.vendor || '', architecture: i.architecture || '', device: i.device || '', description: i.description || '',
          fallback: !!(i.isFallbackAdapter ?? adapter.isFallbackAdapter),
          max_buffer_size: adapter.limits?.maxBufferSize ?? null,
          max_storage_buffer_binding_size: adapter.limits?.maxStorageBufferBindingSize ?? null,
        };
      }
    } catch (e) { d.webgpu.error = String(e.message || e); }
  }
  try {
    const b = await within(navigator.getBattery?.());
    if (b) d.battery = { charging: b.charging, level: b.level };
  } catch { /* not offered */ }
  return d;
}

function showDevice(d) {
  const gpu = d.webgpu.adapter;
  const rows = [
    ['Browser', d.user_agent],
    ['CPU threads reported', d.hardware_concurrency ?? 'not reported'],
    ['Memory reported', d.device_memory_gb ? `${d.device_memory_gb} GB (the browser rounds this down and caps it)` : 'not reported by this browser'],
    ['Secure context', d.secure_context ? 'yes' : 'no'],
    ['Cross-origin isolated', d.cross_origin_isolated ? 'yes (WebAssembly threads available)' : 'no (WebAssembly runs on one thread)'],
    ['WebGPU', !d.webgpu.available ? 'not available' : gpu ? `${[gpu.vendor, gpu.architecture, gpu.device, gpu.description].filter(Boolean).join(' · ') || 'adapter with no description'}${gpu.fallback ? ' (software adapter)' : ''}` : `available, but ${d.webgpu.error}`],
    ['Memory measurement', d.memory_api ? 'sampled during each examination, plus the runtime\'s WebAssembly memory' : 'this browser does not report it; only the runtime\'s WebAssembly memory is recorded'],
  ];
  $('env').replaceChildren(...rows.flatMap(([k, v]) => [el('dt', { textContent: k }), el('dd', { textContent: String(v) })]));
  const warn = [];
  if (!d.secure_context) warn.push('This page was not opened over https:// (or from localhost), so the browser withholds what it needs and nothing can run. See "Running on a phone or tablet" in DEVELOPMENT.md.');
  else if (!d.cross_origin_isolated) warn.push('The server does not send the cross-origin isolation headers, so WebAssembly will run on a single thread. Timings from this page will not reflect the multi-threaded speed.');
  $('env-warnings').replaceChildren(...warn.map((t) => el('li', { className: 'warn', textContent: t })));
  $('env-warnings').hidden = !warn.length;
}

// ---------------------------------------------------------------------------------- cases
function casesFromFiles(files) {
  const nii = files.filter((f) => /\.nii(\.gz)?$/i.test(f.name));
  const refs = new Map(), cases = [];
  for (const f of nii) {
    const m = REF_SUFFIX.exec(stem(f.name));
    if (m) { const k = stem(f.name).replace(REF_SUFFIX, ''); refs.set(k, { ...(refs.get(k) || {}), [m[1]]: f }); }
  }
  for (const f of nii) {
    const name = stem(f.name);
    if (REF_SUFFIX.test(name) && nii.some((g) => stem(g.name) === name.replace(REF_SUFFIX, ''))) continue;   // a reference, not a scan
    cases.push({ name, file: f, ref: refs.get(name) || null });
  }
  cases.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  return cases;
}

async function casesFromList(url) {
  const abs = new URL(url, location.href);
  if (abs.origin !== location.origin) throw new Error('The list has to be on this site.');
  const r = await fetch(abs, { cache: 'no-store' });
  if (!r.ok) throw new Error(`The list could not be loaded (HTTP ${r.status}).`);
  const json = await r.json();
  const items = Array.isArray(json) ? json : json.cases;
  if (!Array.isArray(items) || !items.length) throw new Error('The list holds no examinations (expected {"cases": [{"name", "ct", "ref"}]}).');
  return items.map((c, i) => {
    if (!c || typeof c.ct !== 'string') throw new Error(`Entry ${i + 1} of the list has no "ct".`);
    const resolve = (u) => new URL(u, abs).href;
    const ref = !c.ref ? null : typeof c.ref === 'string' ? { ref: resolve(c.ref) } : Object.fromEntries(Object.entries(c.ref).map(([k, u]) => [k, resolve(u)]));
    return { name: String(c.name || stem(c.ct.split('/').pop())), url: resolve(c.ct), ref };
  });
}

function setCases(cases, list = null) {
  state.cases = cases; state.list = list;
  const withRef = cases.filter((c) => c.ref).length;
  $('cases-summary').textContent = !cases.length ? 'No examinations chosen.'
    : `${cases.length} examination${cases.length === 1 ? '' : 's'}${list ? ` from ${list}` : ''}; ${withRef ? `${withRef} with a Python label map to compare against` : 'none with a Python label map, so agreement will not be computed (the checksum and voxel counts still are)'}.`;
  if (cases.length && !state.running) setStatus('Ready to run the chosen examinations.');
  refresh();
}

// the reference for the chosen output detail: an exact match first, then the generic names
const pickRef = (ref, mode) => (ref ? ref[mode] || ref.ref || ref.python || ref.seg || null : null);

// Fetch one file from this site. `expect` ({bytes, sha256}, from the manifest) catches a truncated
// or altered download. Nothing is cached, so a 232 MB set does not pile up on a phone.
async function fetchFile(url, name, expect = null) {
  const r = await fetch(url, { cache: 'no-store' });
  if (!r.ok) throw new Error(`${name} could not be downloaded (HTTP ${r.status})`);
  const buf = await r.arrayBuffer();
  if (expect) {
    if (buf.byteLength !== expect.bytes) throw new Error(`${name} was not downloaded completely (${buf.byteLength} of ${expect.bytes} bytes)`);
    const digest = [...new Uint8Array(await crypto.subtle.digest('SHA-256', buf))].map((b) => b.toString(16).padStart(2, '0')).join('');
    if (digest !== expect.sha256) throw new Error(`${name} does not match its checksum in the benchmark set`);
  }
  const file = String(url).split('/').pop().split('?')[0];
  return new File([buf], /\.nii(\.gz)?$/i.test(file) ? file : `${name}.nii.gz`);
}

// ---------------------------------------------------------------------------------- standard set
async function loadStandard() {
  const note = $('std-note');
  try {
    const r = await fetch(SET_URL, { cache: 'no-store' });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const m = await r.json();
    if (!['seglite-ct-benchset/1', 'totalseg-small-benchset/1'].includes(m.format) || !Array.isArray(m.scans) || !m.scans.length) throw new Error('unrecognised manifest');
    state.standard = m;
    const mb = (list) => Math.round(list.reduce((a, c) => a + c.bytes, 0) / 1e6);
    for (const o of $('set').options) {
      const n = m.subsets?.[o.value];
      if (!n) { o.disabled = true; continue; }
      o.textContent = `${o.value === 'all' ? `All ${n} examinations` : `First ${n} examinations`} (${mb(m.scans.slice(0, n))} MB)`;
    }
    note.textContent = `Set ${m.id}, version ${m.version}: ${m.description} Each examination is downloaded from this site when its turn comes, checked against its checksum, and released afterwards.`;
    if (!state.running) setStatus('Ready. One tap runs the standard benchmark.');
  } catch (e) {
    state.standard = null;
    note.textContent = `The standard set is not available on this site (${e.message || e}). Use the manual mode below.`;
    $('manual').open = true;
    if (!state.running) setStatus('Choose examinations to begin.');
  }
  refresh();
}
function standardCases(subset) {
  const m = state.standard, n = m.subsets[subset] || m.scans.length;
  return m.scans.slice(0, n).map((c) => ({
    name: c.name, url: new URL(c.file, SET_URL).href, expect: { bytes: c.bytes, sha256: c.sha256 }, dims: c.dims, voxels: c.voxels,
    ref: c.reference ? { ref: new URL(c.reference.file, SET_URL).href } : null,
    refExpect: c.reference ? { bytes: c.reference.bytes, sha256: c.reference.sha256 } : null,
    reference: c.reference || null,
  }));
}
// Compare with the Python result using only what the manifest holds: the checksum of the label
// array and the voxel count of every structure.
function referenceCheck(rec, reference) {
  const ids = [...new Set([...Object.keys(rec.counts), ...Object.keys(reference.counts)])].map(Number).sort((a, b) => a - b);
  const differences = [];
  for (const id of ids) {
    const b = rec.counts[id] || 0, r = reference.counts[id] || 0;
    if (b !== r) differences.push({ id, name: state.names[id] || `label_${id}`, browser: b, reference: r, difference: b - r });
  }
  return { sha256_match: rec.label_sha256 === reference.label_sha256, structures: ids.length, structures_differing: differences.length,
           sum_abs_difference: differences.reduce((a, d) => a + Math.abs(d.difference), 0), differences };
}

// ---------------------------------------------------------------------------------- worker
// WebGPU that stops answering raises no error: the pending request is failed from here instead.
const watch = gpuWatch((stall) => {
  const p = state.waiting;
  state.waiting = null;
  p?.reject(Object.assign(new Error(stallError(stall.phase, stall.seconds)), { gpuTimeout: stall }));
});
function startWorker(threads, memory) {
  const url = new URL('./worker.js', import.meta.url);
  if (state.noGpu) url.searchParams.set('nogpu', state.noGpu);
  url.searchParams.set('bench', '1');
  url.searchParams.set('memory', memory);
  if (threads) url.searchParams.set('threads', String(threads));
  const t0 = performance.now();
  return new Promise((resolve, reject) => {
    const w = new Worker(url, { type: 'module' });
    state.worker = w;
    let started = false;
    const fail = (e) => { timer.stop(); const p = state.waiting; state.waiting = null; (started && p ? p.reject : reject)(e); };
    // a browser that blocks the runtime's own worker scripts (an untrusted certificate does) never answers
    // a start-up step that hangs raises no error (see startwatch.js); the step and its time are shown while waiting
    const starting = startWatch({
      tick: (step, s) => { if (s >= 2) state.loading?.(`loading the model: ${step}, ${s} s so far`); },
      onStall: (stall) => { if (!started) reject(Object.assign(new Error(startError(stall)), { startStall: stall })); },
    });
    const timer = { stop: () => { starting.stop(); state.abortStart = null; } };
    state.abortStart = () => { timer.stop(); if (!started) reject(Object.assign(new Error('stopped'), { stopped: true })); };
    w.onerror = (ev) => fail(Object.assign(new Error(`The processing thread stopped unexpectedly${ev.message ? ': ' + ev.message : ''}`), { fatal: true }));
    w.onmessage = (ev) => {
      const m = ev.data;
      watch.seen(m);
      starting.seen(m);
      if (m.type === 'ready') { started = true; timer.stop(); resolve({ ...m, startup_ms: performance.now() - t0 }); return; }
      if (m.type === 'progress') { if (state.progress) state.progress(m); return; }
      if (m.type === 'error' && m.during === 'start') { timer.stop(); reject(new Error(m.message)); return; }
      const p = state.waiting;
      if (!p) return;
      if (m.type === 'error') { state.waiting = null; p.reject(new Error(m.message)); }
      else if (p.types.includes(m.type)) { state.waiting = null; p.resolve(m); }
    };
  });
}
function ask(msg, types) {
  return new Promise((resolve, reject) => {
    state.waiting = { types, resolve, reject };
    state.worker.postMessage(msg);
  });
}
function stopWorker() {
  watch.clear();
  state.abortStart?.();
  state.worker?.terminate();
  state.worker = null;
  const p = state.waiting;
  state.waiting = null;
  p?.reject(Object.assign(new Error('stopped'), { stopped: true }));
}

// Where the browser offers it (Chromium, cross-origin isolated), sample the page's memory while
// an examination runs. The browser answers when it chooses to, so this is a lower bound on the peak.
function sampleMemory() {
  const s = { on: true, max: null, samples: 0 };
  if (typeof performance.measureUserAgentSpecificMemory !== 'function' || !window.crossOriginIsolated) return s;
  (async () => {
    while (s.on) {
      try {
        const r = await performance.measureUserAgentSpecificMemory();
        if (!s.on) break;
        s.max = Math.max(s.max ?? 0, r.bytes); s.samples++;
      } catch { break; }
      await new Promise((res) => setTimeout(res, 250));
    }
  })();
  return s;
}

async function holdWakeLock() {
  try { state.wake = await navigator.wakeLock?.request('screen') ?? null; } catch { state.wake = null; }
  return !!state.wake;
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) state.hidden = true;
  else if (state.running) holdWakeLock();
});
const warnUnload = (e) => { e.preventDefault(); e.returnValue = ''; };

// ---------------------------------------------------------------------------------- storage
// Progress is kept in localStorage after every examination, so that a tab the browser ends
// (out of memory on a phone) does not take the finished examinations with it.
function save(out) {
  try { localStorage.setItem(KEY, JSON.stringify(out)); return true; } catch { return false; }
}
function loadSaved() {
  try {
    const out = JSON.parse(localStorage.getItem(KEY) || 'null');
    return out && out.format === FORMAT && !out.finished ? out : null;
  } catch { return null; }
}
function forget() { try { localStorage.removeItem(KEY); } catch { /* nothing stored */ } }

function showInterrupted() {
  const out = state.interrupted;
  $('interrupted').hidden = !out;
  $('resume-wrap').hidden = !out;
  if (!out) return;
  const n = out.examinations.length, ok = out.examinations.filter((e) => !e.error).length, fb = out.fallback, during = out.interrupted_during;
  $('interrupted-text').textContent = 'An earlier benchmark run on this device did not finish'
    + (fb && !n ? `: it failed in fast mode at "${fb.scan}" (${fb.reason === 'page_ended' ? 'the page was ended or reloaded' : 'an error'}), so the whole benchmark starts again from the first examination in low memory`
      : `: ${n} examination${n === 1 ? ' is' : 's are'} recorded${fb ? ' in low memory' : ''}, ${ok} of them completed`
        + (during ? `. The page was ended or reloaded while "${during}" was running; that one is recorded as "${ENDED}"` : ''))
    + (state.countdown != null ? `. Continuing in ${state.countdown} s.`
      : `. ${out.settings.standard ? 'Run the standard benchmark again' : 'Choose the same examinations and run again'} to continue it, or download or discard it.`);
  $('int-stay').hidden = state.countdown == null;
}

// ---------------------------------------------------------------------------------- run
function settings(standard) {
  const int = (id) => { const v = Math.floor(Number($(id).value)); return v >= 1 ? v : null; };
  if (standard) {
    return { standard: $('set').value, backend: $('backend').value, mode: state.standard.mode || 'refined', threads: int('threads'),
             limit: null, keep_label_maps: false, list: null, fresh_worker: $('fresh').checked, memory: memoryChoice($('memory').value) };
  }
  return { standard: null, backend: $('backend').value, mode: $('mode').value, threads: int('threads'), limit: int('limit'),
           keep_label_maps: $('keep').checked, list: state.list, fresh_worker: $('fresh').checked, memory: memoryChoice($('memory').value) };
}

async function runOne(c, s, rec, ready, memory) {
  let file = c.file, ref = pickRef(c.ref, s.mode);
  if (c.url) {
    const t = performance.now();
    try { file = await fetchFile(c.url, c.name, c.expect); } catch (e) { throw Object.assign(e, { noRetry: true }); }   // nothing to do with the memory mode
    rec.fetch_ms = round(performance.now() - t);          // download and checksum; not part of any total
    rec.download_verified = !!c.expect;
  }
  rec.file = file.name; rec.bytes = file.size;
  state.hidden = document.hidden;
  const mem = sampleMemory();
  try {
    const t0 = performance.now();
    let loaded = await ask({ type: 'load', files: [file] }, ['loaded', 'series']);
    file = null;                                         // the worker has what it needs; let the download go
    if (loaded.type !== 'loaded') throw new Error('not a single CT volume');
    rec.load_ms = round(performance.now() - t0);
    rec.stages = [...(loaded.marks || [])];
    const i = loaded.info, tooLarge = loaded.tooLarge;
    loaded = null;
    rec.dims = i.srcDims; rec.voxels = i.srcDims[0] * i.srcDims[1] * i.srcDims[2];
    rec.spacing_mm = i.spacing.map((v) => round(v, 4)); rec.grid = i.shape;
    if (i.warnings.length) rec.warnings = i.warnings;
    if (tooLarge) throw Object.assign(new Error(i.warnings[i.warnings.length - 1]), { noRetry: true });
    if (state.out) { state.out.current_info = { dims: rec.dims, voxels: rec.voxels }; save(state.out); }
    const t1 = performance.now();
    const res = await ask({ type: 'run', mode: s.mode, backend: s.backend, cleanup: false, memory }, ['result']);
    const t2 = performance.now();
    const r = res.run;
    rec.run_ms = round(t2 - t1); rec.total_ms = round(t2 - t0);
    if (rec.startup_ms != null) rec.total_with_startup_ms = round(rec.startup_ms + rec.total_ms);
    rec.backend = r.backend; rec.threads = r.threads ?? ready.threads; rec.backend_note = r.note || null;
    rec.padded = r.padded; rec.grid_voxels = r.padded[0] * r.padded[1] * r.padded[2];
    rec.timings_ms = Object.fromEntries(Object.entries(r.timings).map(([k, v]) => [k, round(v)]));
    rec.wasm_heap_bytes = r.wasmHeapBytes; rec.memory_mode = r.memory ?? null; rec.trunk = r.trunk ?? null;
    rec.stages.push(...(r.marks || []));
    rec.structures = res.stats.length;
    rec.counts = Object.fromEntries(res.stats.map((st) => [st.id, st.voxels]));
    if (s.keep_label_maps) state.labels.push({ name: `${c.name}_browser_${s.mode}.nii.gz`, blob: res.nifti });
  } finally {
    mem.on = false;
    rec.memory_sampled_bytes = mem.max; rec.memory_samples = mem.samples;
    rec.page_hidden = state.hidden;
  }
  // not part of the timing: checksum and agreement with the Python label map
  try {
    let refError = null;
    if (ref && typeof ref === 'string') {
      try { ref = await fetchFile(ref, `${c.name}_ref`, c.refExpect); } catch (e) { refError = String(e.message || e); ref = null; }
    }
    const chk = await ask({ type: 'check', ref }, ['checked']);
    if (refError) rec.agreement_error = refError;
    rec.label_sha256 = chk.sha256;
    if (rec.stages) rec.stages.push(...(chk.marks || []));
    if (c.reference) rec.reference_check = referenceCheck(rec, c.reference);
    rec.reference = ref ? ref.name : null;
    rec.agreement = chk.agreement;
    if (chk.agreementError) rec.agreement_error = chk.agreementError;
  } catch (e) {
    if (e.stopped || e.fatal) throw e;
    rec.agreement_error = String(e.message || e);
  }
}

// Automatic mode, a failure in fast: set aside everything done so far (the failed examination is
// the last in it) and switch the run to low memory. The caller starts again from the first examination.
function abandon(out, f) {
  const spent = out.attempt_started ? Math.max(0, f.at - out.attempt_started) : null;
  out.fallback = { from: 'fast', to: 'low', reason: f.reason, scan: f.scan, during: f.during ?? null, error: f.error,
                   time_spent_ms: spent, time_spent_ms_is_lower_bound: f.reason === 'page_ended' };
  out.abandoned_attempt = { memory_mode: 'fast', started: out.attempt_started ? new Date(out.attempt_started).toISOString() : out.started,
    failed_scan: f.scan, failed_during: f.during ?? null, reason: f.reason, error: f.error,
    time_spent_ms: spent, time_spent_ms_is_lower_bound: f.reason === 'page_ended',
    completed_before_failure: out.examinations.filter((e) => !e.error).length,
    startup_stalled: out.examinations.at(-1)?.startup_stalled ?? null,
    worker_starts: out.worker_starts, examinations: out.examinations };
  out.examinations = []; out.worker_starts = []; out.memory_mode = 'low'; out.attempt_started = null;
}

async function run(standard) {
  cancelCountdown();
  const s = settings(standard);
  if (standard) { state.cases = standardCases(s.standard); state.list = null; }
  const resume = !!state.interrupted && $('resume').checked && state.interrupted.body_crop === true && (state.interrupted.settings.standard || null) === s.standard;
  const out = resume ? state.interrupted : {
    format: FORMAT, started: new Date().toISOString(), finished: null, label: '', settings: s,
    // the network is run on the bounding box of the body (results files without this field: on the whole volume)
    body_crop: true,
    device: null, model: null, runtime: null, worker_starts: [], examinations: [], current: null,
  };
  out.label = $('label').value.trim() || out.label;
  if (standard) {
    const m = state.standard;
    out.benchmark_set = { id: m.id, version: m.version, digest: m.digest, subset: s.standard, scans: state.cases.map((c) => c.name), source: m.source };
  }
  out.device = state.device = await deviceInfo();
  if (resume) out.resumed = (out.resumed || 0) + 1;
  state.out = out; state.interrupted = null; state.labels = []; state.stop = false; state.running = true;
  showInterrupted(); showError('');
  $('results-section').hidden = false;
  renderTable();
  refresh();
  window.addEventListener('beforeunload', warnUnload);
  out.wake_lock = await holdWakeLock();

  // One memory mode for the whole run, never a mixture. Automatic starts in fast; if an examination
  // fails in it (an error, or the browser ending the page), what was done so far is set aside as
  // `abandoned_attempt` and the run starts again from the first examination in low memory.
  const auto = s.memory === 'auto';
  out.memory_requested = s.memory;
  if (!out.memory_mode) out.memory_mode = auto ? 'fast' : s.memory;
  if (!out.fallback) out.fallback = null;
  const planned = state.cases.slice(0, s.limit || state.cases.length);
  const done = new Set(out.examinations.map((e) => e.name));
  let todo = planned.filter((c) => !done.has(c.name));
  if (!out.attempt_started) out.attempt_started = Date.now();
  // WebGPU ruled out earlier in this run (it stopped answering): not tried again, also after a reload
  state.noGpu = out.webgpu_ruled_out || null;
  let ready = null;
  for (let n = 0; n < todo.length; n++) {
    if (state.stop) break;
    const c = todo[n], memory = out.memory_mode;
    const rec = { name: c.name, backend_requested: s.backend, mode: s.mode, memory_mode: memory, first_after_start: !ready, error: null };
    const head = `${n + 1} of ${todo.length}: ${c.name}`, tail = out.fallback ? ' (low memory, after fast failed)' : '';
    // the stage reached is kept in storage, so that it is known if the browser ends the page here
    const reached = (text) => { if (out.current_stage !== text) { out.current_stage = text; save(out); alive(true); } };
    state.progress = (m) => { setStatus(`${head} — ${m.text}${tail}`, (n + (m.value ?? 0)) / todo.length); reached(m.text); alive(); };
    out.current = c.name; out.current_stage = 'starting'; out.current_started = Date.now();
    out.current_info = c.voxels ? { dims: c.dims, voxels: c.voxels } : null; save(out); alive(true);
    let again = false, halt = false;
    state.loading = (text) => setStatus(`${head} — ${text}${tail}`, n / todo.length);
    try {
      if (!ready) {
        setStatus(`${head} — loading the model${tail}`, n / todo.length);
        reached('Loading the model');
        ready = await startWorker(s.threads, memory);
        rec.startup_ms = round(ready.startup_ms);
        state.names = ready.bench.labels || {};
        out.model = ready.bench.model; out.runtime = { name: ready.bench.runtime, threads: ready.threads, cross_origin_isolated: ready.isolated, thread_workers: ready.bench.thread_workers ?? null };
        out.worker_starts.push({ before: c.name, startup_ms: rec.startup_ms, thread_workers: ready.bench.thread_workers ?? null, steps: ready.bench.startup_steps ?? null, fetched: ready.bench.fetched });
      }
      setStatus(`${head} — ${c.url ? `downloading${c.expect ? ` (${Math.round(c.expect.bytes / 1e6)} MB)` : ''}` : 'reading'}${tail}`, n / todo.length);
      reached(c.url ? 'Downloading' : 'Reading');
      await runOne(c, s, rec, ready, memory);
    } catch (e) {
      if (e.stopped) break;
      rec.error = String(e.message || e);
      // the model never got ready: which step it was at, how long that took, and the steps before it
      if (e.startStall) rec.startup_stalled = e.startStall;
      // a failed run can leave the runtime's memory in an unknown state: start a fresh worker
      stopWorker(); ready = null;
      if (e.gpuTimeout) {
        // WebGPU stopped answering. Recorded for the run; distinct from a WebGPU error such as a shader that does not compile.
        const g = e.gpuTimeout;
        (out.webgpu_timeouts ||= []).push({ scan: c.name, phase: g.phase, seconds: g.seconds, backend_requested: s.backend,
                                            time_lost_ms: Date.now() - out.current_started });
        if (s.backend === 'auto') {
          // automatic: WebGPU is ruled out for the rest of the run and this examination starts again on WebAssembly
          state.noGpu = out.webgpu_ruled_out = g.text;
          out.current = null; out.current_stage = null; out.current_info = null; out.current_started = null;
          save(out);
          n--;
          continue;
        }
        // WebGPU was chosen outright: every further examination would wait just as long, so the run ends here
        rec.webgpu_timed_out = g.phase;
        halt = true;
      }
      again = auto && memory === 'fast' && !e.noRetry && !e.gpuTimeout;
    }
    // optional: a fresh engine for every examination
    if (s.fresh_worker && ready) { stopWorker(); ready = null; }
    const stage = out.current_stage;
    out.examinations.push(rec); out.current = null; out.current_stage = null; out.current_info = null; out.current_started = null;
    if (again) {
      abandon(out, { scan: c.name, reason: 'error', error: rec.error, during: stage, at: Date.now() });
      out.attempt_started = Date.now();
      todo = planned; n = -1;
    }
    if (!save(out)) out.storage_note = 'progress could not be saved in this browser; a reload loses the results';
    renderTable();
    if (halt) { out.ended_early = rec.error; showError(`${rec.error} The remaining examinations were not run.`); break; }
  }

  stopWorker();
  state.progress = null; state.loading = null;
  out.current = null; out.current_stage = null; out.current_info = null; out.current_started = null; out.stopped = state.stop || undefined;
  out.finished = new Date().toISOString();
  save(out); forget();
  try { localStorage.removeItem(ALIVE); } catch { /* nothing stored */ }
  state.wake?.release().catch(() => {}); state.wake = null;
  window.removeEventListener('beforeunload', warnUnload);
  state.running = false;
  const ok = out.examinations.filter((e) => !e.error).length;
  setStatus(`${state.stop ? 'Stopped' : 'Finished'}: ${ok} of ${out.examinations.length} examination${out.examinations.length === 1 ? '' : 's'} completed. Download the results below.`);
  document.title = `${state.stop ? 'Stopped' : 'Done'} · Benchmark · SegLite-CT`;
  $('dl-tar').hidden = !state.labels.length;
  renderTable();
  refresh();
  document.documentElement.dataset.done = String(Date.now());
}

// ---------------------------------------------------------------------------------- output
const sec = (ms) => (ms == null ? '' : (ms / 1000).toFixed(1));
function renderTable() {
  const out = state.out;
  if (!out) return;
  const rows = out.examinations.map((e) => {
    const notes = [e.error, e.backend_note, e.agreement_error && `not compared: ${e.agreement_error}`, e.page_hidden && 'page was hidden during the run'].filter(Boolean).join('; ');
    return el('tr', {}, el('th', { scope: 'row', textContent: e.name }),
      el('td', { className: 'num', textContent: e.voxels ? (e.voxels / 1e6).toFixed(1) : '' }),
      el('td', { className: 'num', textContent: e.grid_voxels ? (e.grid_voxels / 1e6).toFixed(1) : '' }),
      el('td', { textContent: e.backend ? (e.backend === 'webgpu' ? 'WebGPU' : `WebAssembly ×${e.threads}`) : '' }),
      el('td', { className: 'num', textContent: sec(e.startup_ms) }),
      el('td', { className: 'num', textContent: sec(e.total_ms) }),
      el('td', { className: 'num', textContent: sec(e.timings_ms?.network) }),
      el('td', { className: 'num', textContent: e.agreement ? e.agreement.differ.toLocaleString('en') : '' }),
      el('td', { className: 'num', textContent: e.agreement?.mean_dice != null ? e.agreement.mean_dice.toFixed(4) : '' }),
      el('td', { textContent: notes }));
  });
  document.querySelector('#table tbody').replaceChildren(...rows);
  out.summary = summarise(out);
  renderSummary(out);
}

const median = (v) => { const a = [...v].sort((x, y) => x - y), n = a.length; return n ? (n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2) : null; };
// The figures for the on-screen summary; also written into the results file as `summary`.
function summarise(out) {
  const ex = out.examinations, ok = ex.filter((e) => !e.error && e.total_ms != null);
  const first = ex[0] && !ex[0].error && ex[0].total_ms != null ? ex[0] : null;
  // With a fresh engine for every examination each one pays the same start-up (kept out of total_ms),
  // so only the very first of the run, which also warms the browser's caches, is left out.
  const rest = ok.filter((e) => (out.settings.fresh_worker ? e !== ex[0] : !e.first_after_start));
  const agreed = ok.filter((e) => e.agreement);
  const checked = ok.filter((e) => e.reference_check);
  const used = [...new Set(ok.map((e) => (e.backend === 'webgpu' ? 'WebGPU' : `WebAssembly, ${e.threads} thread${e.threads === 1 ? '' : 's'}`)))];
  return {
    planned: state.running || !out.finished ? Math.min(state.cases.length, out.settings.limit || state.cases.length) : ex.length,
    completed: ok.length, failed: ex.filter((e) => e.error && !e.ended_by_browser).map((e) => e.name),
    ended_by_browser: ex.filter((e) => e.ended_by_browser).map((e) => ({ name: e.name, voxels: e.voxels ?? null, during: e.ended_during ?? null })),
    backend_used: used,
    // WebGPU tried and given up because it stopped answering (not the same as a WebGPU error, which is in backend_note)
    webgpu_timed_out: out.webgpu_timeouts?.length ? out.webgpu_timeouts : null,
    // one mode for the whole run; `fallback` says whether automatic got to low memory by a failure in fast
    memory_requested: out.memory_requested ?? out.settings.memory, memory_mode: out.memory_mode ?? null,
    fell_back: !!out.fallback, fallback: out.fallback ?? null,
    first_scan_ms: first ? first.total_ms : null, first_scan_startup_ms: first ? first.startup_ms ?? null : null,
    first_scan_with_startup_ms: first ? first.total_with_startup_ms ?? null : null,
    // every completed scan that did not also pay for a worker start (the first, and the one after a failure)
    median_ms_excluding_first: rest.length ? round(median(rest.map((e) => e.total_ms))) : null, scans_in_median: rest.length,
    min_ms: rest.length ? Math.min(...rest.map((e) => e.total_ms)) : null, max_ms: rest.length ? Math.max(...rest.map((e) => e.total_ms)) : null,
    compared: agreed.length,
    voxels_differing: agreed.length ? agreed.reduce((a, e) => a + e.agreement.differ, 0) : null,
    voxels_compared: agreed.length ? agreed.reduce((a, e) => a + e.agreement.voxels, 0) : null,
    mean_dice_min: agreed.length ? Math.min(...agreed.map((e) => e.agreement.mean_dice)) : null,
    mean_dice_median: agreed.length ? median(agreed.map((e) => e.agreement.mean_dice)) : null,
    checksum_matches: checked.length ? checked.filter((e) => e.reference_check.sha256_match).length : null, checksums_checked: checked.length,
    page_hidden: ex.filter((e) => e.page_hidden).map((e) => e.name),
  };
}
function renderSummary(out) {
  const s = out.summary, set = out.benchmark_set, d = out.device || {};
  const rows = [
    ['Device', [out.label, d.user_agent].filter(Boolean).join(' — ')],
    ['Set', set ? `${set.id} v${set.version}, ${set.subset === 'all' ? `all ${set.scans.length}` : `first ${set.scans.length}`} (${set.digest.slice(0, 12)})` : `manual selection${out.settings.list ? ` from ${out.settings.list}` : ''}, ${out.settings.mode}`],
    ['Backend', `${s.backend_used.join('; ') || '—'} (asked for ${{ wasm: 'WebAssembly', webgpu: 'WebGPU', auto: 'Automatic' }[out.settings.backend]})`
      + (s.webgpu_timed_out ? `; WebGPU was tried and did not respond within ${s.webgpu_timed_out[0].seconds} s ${s.webgpu_timed_out[0].phase === 'self-test' ? 'in its self-test' : 'while running the network'} (${s.webgpu_timed_out[0].scan})` : '')],
    ['Memory use', `${{ auto: 'Automatic', fast: 'Fast only', low: 'Low memory only' }[memoryChoice(s.memory_requested)]}; the whole run in ${MODE_TEXT[s.memory_mode] || '—'}`
      + (!s.fell_back ? (s.memory_requested === 'auto' ? ' (no fallback was needed)' : '')
        : ` after fast failed at ${s.fallback.scan} (${s.fallback.reason === 'page_ended' ? 'page ended by the browser' : s.fallback.error.split('. ')[0].replace(/\.$/, '')}${s.fallback.during ? `, during "${s.fallback.during}"` : ''})`
          + `. The fast attempt (${out.abandoned_attempt.completed_before_failure} completed, ${s.fallback.time_spent_ms == null ? 'time not known' : `${s.fallback.time_spent_ms_is_lower_bound ? 'at least ' : ''}${sec(s.fallback.time_spent_ms)} s`}) is not counted here; it is in the results file as abandoned_attempt`)],
    ['Completed', `${s.completed} of ${Math.max(s.planned, out.examinations.length)}${out.finished ? '' : ' so far'}`
      + (s.ended_by_browser.length ? `; page ended by the browser during: ${s.ended_by_browser.map((e) => `${e.name}${e.voxels ? ` (${(e.voxels / 1e6).toFixed(1)} M voxels)` : ''}`).join(', ')}` : '')
      + (s.failed.length ? `; failed: ${s.failed.join(', ')}` : '')],
    ['First scan', s.first_scan_ms == null ? '—' : `${sec(s.first_scan_ms)} s${s.first_scan_startup_ms != null ? ` + ${sec(s.first_scan_startup_ms)} s to load the model = ${sec(s.first_scan_with_startup_ms)} s` : ''}`],
    ['Median, later scans', s.median_ms_excluding_first == null ? '—' : `${sec(s.median_ms_excluding_first)} s over ${s.scans_in_median} (${sec(s.min_ms)} to ${sec(s.max_ms)} s)`],
    ['Agreement with Python', !s.compared ? (s.checksums_checked ? `label checksum matches for ${s.checksum_matches} of ${s.checksums_checked}` : 'not compared')
      : `${s.voxels_differing.toLocaleString('en')} of ${s.voxels_compared.toLocaleString('en')} voxels differ (${(100 * s.voxels_differing / s.voxels_compared).toFixed(4)}%); mean Dice per scan at least ${s.mean_dice_min.toFixed(4)}`],
  ];
  if (s.page_hidden.length) rows.push(['Discard', `page was hidden during ${s.page_hidden.join(', ')}`]);
  $('summary').replaceChildren(...rows.flatMap(([k, v]) => [el('dt', { textContent: k }), el('dd', { textContent: v })]));
}

const CSV_COLUMNS = ['name', 'file', 'bytes', 'voxels', 'grid_voxels', 'backend_requested', 'backend', 'threads', 'mode', 'memory_mode', 'trunk', 'first_after_start',
  'startup_ms', 'fetch_ms', 'load_ms', 'run_ms', 'total_ms', 'total_with_startup_ms', 'ended_by_browser', 'ended_during',
  't_model_ms', 't_resample_ms', 't_network_ms', 't_classify_ms', 't_upsample_ms', 't_finish_ms',
  'wasm_heap_bytes', 'memory_sampled_bytes', 'memory_samples', 'structures', 'differ_voxels', 'differ_fraction', 'mean_dice', 'min_dice',
  'label_sha256', 'page_hidden', 'backend_note', 'agreement_error', 'error'];
function toCsv(out) {
  const cell = (v) => { const t = v == null ? '' : String(v); return /[",\r\n]/.test(t) ? `"${t.replaceAll('"', '""')}"` : t; };
  const lines = [CSV_COLUMNS.join(',')];
  for (const e of out.examinations) {
    const flat = { ...e, differ_voxels: e.agreement?.differ, differ_fraction: e.agreement?.fraction, mean_dice: e.agreement?.mean_dice, min_dice: e.agreement?.min_dice };
    for (const [k, v] of Object.entries(e.timings_ms || {})) flat[`t_${k}_ms`] = v;
    lines.push(CSV_COLUMNS.map((k) => cell(flat[k])).join(','));
  }
  return lines.join('\r\n') + '\r\n';
}

// Uncompressed tar of the label maps, so that they arrive as one download.
function toTar(items) {
  const enc = new TextEncoder(), parts = [];
  for (const { name, blob } of items) {
    const h = new Uint8Array(512);
    const put = (text, at) => h.set(enc.encode(text), at);
    put(name.slice(0, 99), 0);
    put('0000644\0', 100); put('0000000\0', 108); put('0000000\0', 116);
    put(blob.size.toString(8).padStart(11, '0') + '\0', 124);
    put(Math.floor(Date.now() / 1000).toString(8).padStart(11, '0') + '\0', 136);
    put('        ', 148); put('0', 156); put('ustar\0' + '00', 257);
    let sum = 0;
    for (const b of h) sum += b;
    put(sum.toString(8).padStart(6, '0') + '\0 ', 148);
    parts.push(h, blob, new Uint8Array((512 - (blob.size % 512)) % 512));
  }
  parts.push(new Uint8Array(1024));
  return new Blob(parts, { type: 'application/x-tar' });
}

function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = el('a', { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
function fileName(out, ext) {
  const tag = (out.label || 'device').replace(/[^\w.-]+/g, '_').slice(0, 40);
  return `seglite-ct-bench_${tag}_${out.settings.backend}_${out.started.slice(0, 19).replace(/[:T]/g, '-')}.${ext}`;
}
const asJson = (out) => new Blob([JSON.stringify(out, null, 1)], { type: 'application/json' });

$('dl-json').addEventListener('click', () => state.out && download(asJson(state.out), fileName(state.out, 'json')));
$('dl-csv').addEventListener('click', () => state.out && download(new Blob([toCsv(state.out)], { type: 'text/csv' }), fileName(state.out, 'csv')));
$('dl-tar').addEventListener('click', () => state.labels.length && download(toTar(state.labels), fileName(state.out, 'tar')));
$('copy-json').addEventListener('click', async () => {
  if (!state.out) return;
  try { await navigator.clipboard.writeText(JSON.stringify(state.out)); $('copy-json').textContent = 'Copied'; }
  catch { $('copy-json').textContent = 'Could not copy'; }
  setTimeout(() => { $('copy-json').textContent = 'Copy results'; }, 2000);
});
$('int-json').addEventListener('click', () => state.interrupted && download(asJson(state.interrupted), fileName(state.interrupted, 'json')));
const cancelCountdown = () => { clearInterval(state.timer); state.countdown = null; };
$('int-discard').addEventListener('click', () => { cancelCountdown(); forget(); state.interrupted = null; showInterrupted(); });
$('int-stay').addEventListener('click', () => { cancelCountdown(); showInterrupted(); });

// ---------------------------------------------------------------------------------- input
$('btn-files').addEventListener('click', () => $('in-files').click());
$('in-files').addEventListener('change', (e) => {
  showError('');
  const cases = casesFromFiles([...e.target.files]);
  e.target.value = '';
  if (!cases.length) showError('None of the chosen files is a .nii or .nii.gz file.');
  setCases(cases);
});
async function loadList(url) {
  showError('');
  try { setCases(await casesFromList(url), url); return true; }
  catch (e) { showError(String(e.message || e)); setCases([]); return false; }
}
$('btn-list').addEventListener('click', () => loadList($('list-url').value.trim() || $('list-url').placeholder));
$('list-url').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); $('btn-list').click(); } });
const start = (standard) => run(standard).catch((err) => { showError(String(err.message || err)); state.running = false; refresh(); });
$('std-form').addEventListener('submit', (e) => { e.preventDefault(); if (!$('btn-std').disabled) start(true); });
$('btn-run').addEventListener('click', () => { if (!$('btn-run').disabled) start(false); });
$('btn-stop').addEventListener('click', () => { state.stop = true; setStatus('Stopping…'); stopWorker(); });

// ---------------------------------------------------------------------------------- start
(async () => {
  state.device = await deviceInfo();
  showDevice(state.device);
  const saved = loadSaved();
  if (saved) {
    if (saved.current) {
      // The page went away in the middle of an examination. A browser that ends a page for using too
      // much memory gives it no chance to say so; a reload by hand looks the same from here.
      const stage = saved.current_stage || null, info = saved.current_info || {};
      const seen = lastAlive(), startedAt = saved.current_started || null;
      const was = saved.memory_mode || (saved.settings.memory === 'low' ? 'low' : 'fast');
      const error = `${ENDED}${stage ? ` during "${stage}"` : ''}`;
      saved.examinations.push({ name: saved.current, backend_requested: saved.settings.backend, mode: saved.settings.mode, memory_mode: was,
        dims: info.dims ?? null, voxels: info.voxels ?? null, ended_by_browser: true, ended_during: stage,
        attempt_ms_at_least: seen && startedAt ? Math.max(0, seen - startedAt) : null, error });
      // automatic mode, and it happened in fast: the whole run is done again in low memory
      if (memoryChoice(saved.settings.memory) === 'auto' && was === 'fast') abandon(saved, { scan: saved.current, reason: 'page_ended', error, during: stage, at: seen || Date.now() });
      saved.interrupted_during = saved.current;
      saved.page_ended = (saved.page_ended || 0) + 1;
      saved.current = null; saved.current_stage = null; saved.current_info = null; saved.current_started = null;
      save(saved);
    }
    state.interrupted = saved;
    const s = saved.settings;
    if (s.standard) $('set').value = s.standard;
    $('backend').value = s.backend; $('mode').value = s.mode; $('threads').value = s.threads || ''; $('limit').value = s.limit || '';
    $('keep').checked = !!s.keep_label_maps; $('label').value = saved.label || ''; $('fresh').checked = s.fresh_worker === true; $('memory').value = memoryChoice(s.memory);
    showInterrupted();
  }
  for (const [id, key] of [['backend', 'backend'], ['mode', 'mode'], ['threads', 'threads'], ['limit', 'limit'], ['label', 'label']]) {
    if (params.has(key) && !saved) $(id).value = params.get(key);
  }
  if (params.has('keep') && !saved) $('keep').checked = true;
  if (params.get('fresh') === '1' && !saved) $('fresh').checked = true;
  if (params.has('memory') && !saved) $('memory').value = memoryChoice(params.get('memory'));
  if (params.has('set') && !saved && [...$('set').options].some((o) => o.value === params.get('set'))) $('set').value = params.get('set');
  refresh();
  await loadStandard();
  // An interrupted standard run carries on by itself when the page comes back: at once with &resume=1,
  // otherwise after a few seconds in which it can be called off.
  if (saved?.settings.standard && state.standard && window.isSecureContext) {
    if (saved.benchmark_set && saved.benchmark_set.digest !== state.standard.digest) {
      $('interrupted-text').textContent += ' The standard set on this site has changed since, so it cannot be continued.';
      $('resume').checked = false;
      return;
    }
    if (params.get('resume') === '1') { $('std-form').requestSubmit(); return; }
    state.countdown = 5;
    showInterrupted();
    state.timer = setInterval(() => {
      state.countdown -= 1;
      if (state.countdown > 0) { showInterrupted(); return; }
      cancelCountdown();
      if (state.interrupted && !state.running) $('std-form').requestSubmit();
    }, 1000);
    return;
  }
  // bench.html?list=benchdata/list.json loads a list straight away; with &resume=1 an interrupted
  // run on that list carries on by itself after the browser reloads the page.
  const list = params.get('list') || saved?.settings.list;
  if (list) {
    $('list-url').value = list;
    const ok = await loadList(list);
    $('manual').open = true;
    if (ok && saved && params.get('resume') === '1' && saved.settings.list === list) $('btn-run').click();
  }
})();
