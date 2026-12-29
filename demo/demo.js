'use strict';
if (document.documentElement.className === 'open') {
const $ = id => document.getElementById(id);
const AUTO = {fan: 4, traffic: 4, keyboard: 2};          // what Hush's own Auto picked for each sample
const LOOP_AT = 0.1, LOOP = 8.57;                        // sample files repeat their first half second, so they loop without a gap
const REC_SECONDS = 6;
const S = {scene: 'fan', level: 0, on: false, playing: false, busy: false, vol: 1};
let ctx, rawG, cleanG, volG, analyser, cur = null, job = 0;
const files = {};
let mic = null;                                          // {raw, den, clean:{level:AudioBuffer}, rawBuf}

// ---------- sound output
function audio() {
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    rawG = ctx.createGain(); cleanG = ctx.createGain(); volG = ctx.createGain(); analyser = ctx.createAnalyser();
    analyser.fftSize = 1024; analyser.smoothingTimeConstant = 0.7;
    const half = ctx.createGain(); half.gain.value = 0.5;       // the curve covers -2..2, so 2x volume is rounded off, never cut
    const lim = ctx.createWaveShaper(), c = new Float32Array(4097);
    for (let i = 0; i < c.length; i++) {
      const x = (i / 2048 - 1) * 2, m = Math.abs(x);
      c[i] = m > 0.8 ? Math.sign(x) * (0.8 + 0.2 * Math.tanh((m - 0.8) / 0.2)) : x;
    }
    lim.curve = c;
    cleanG.connect(volG); volG.connect(half); half.connect(lim); lim.connect(analyser);
    rawG.connect(analyser); analyser.connect(ctx.destination);
    mixer(true);
  }
  if (ctx.state !== 'running') ctx.resume();
  return ctx;
}
function mixer(now) {
  if (!ctx) return;
  const t = ctx.currentTime, k = now ? 0.001 : 0.03;
  rawG.gain.setTargetAtTime(S.on ? 0 : 1, t, k);
  cleanG.gain.setTargetAtTime(S.on ? 1 : 0, t, k);
  volG.gain.setTargetAtTime(S.vol, t, k);
}
function decode(buf) { return new Promise((ok, no) => { const p = ctx.decodeAudioData(buf, ok, no); if (p && p.catch) p.catch(no); }); }
function sample(name) {
  if (!files[name]) {
    files[name] = fetch('snd/' + name + '.m4a').then(r => { if (!r.ok) throw Error(r.status); return r.arrayBuffer(); }).then(decode);
    files[name].catch(() => { delete files[name]; });
  }
  return files[name];
}
const levelNow = () => S.level || (S.scene === 'mic' ? mic.auto : AUTO[S.scene]);
function pair() {
  if (S.scene === 'mic') {
    const l = levelNow();
    if (!mic.clean[l]) mic.clean[l] = toBuffer(clean(mic.raw, mic.den, l), 48000);
    return Promise.resolve([mic.rawBuf, mic.clean[l]]);
  }
  return Promise.all([sample(S.scene + '-off'), sample(S.scene + '-' + levelNow())]);
}
function stop() {
  job++; S.playing = false;
  if (cur) { cur.nodes.forEach(n => { try { n.stop(); } catch (e) {} }); cur = null; }
}
async function start(keep) {
  const mine = ++job; audio();
  let bufs;
  try { bufs = await pair(); }
  catch (e) { if (mine === job) { stop(); say('The sound did not load. Check your connection and tap Play again.'); paint(); } return; }
  if (mine !== job) return;
  const files_ = S.scene !== 'mic', a = files_ ? LOOP_AT : 0;
  const len = files_ ? LOOP : bufs[0].duration;
  const t = ctx.currentTime + 0.03;
  const at = keep && cur ? (((t - cur.t0) % len) + len) % len : 0;     // changing the strength carries on from the same word
  if (cur) cur.nodes.forEach(n => { try { n.stop(t); } catch (e) {} });
  const nodes = bufs.map((b, i) => {
    const n = ctx.createBufferSource(); n.buffer = b; n.loop = true;
    n.loopStart = a; n.loopEnd = a + len;
    n.connect(i ? cleanG : rawG); n.start(t, a + at); return n;
  });
  cur = {nodes, t0: t - at}; S.playing = true; paint();
}

// ---------- the noise engine, on this phone or computer
const STATES = [['erb_norm_state',[32]],['band_unit_norm_state',[1,96,1]],['analysis_mem',[512]],['synthesis_mem',[512]],['rolling_erb_buf',[1,1,3,32]],
  ['rolling_feat_spec_buf',[1,2,3,96]],['rolling_c0_buf',[1,64,5,96]],['rolling_spec_buf_x',[5,513,2]],['rolling_spec_buf_y',[7,513,2]],
  ['enc_hidden',[1,1,256]],['erb_dec_hidden',[2,1,256]],['df_dec_hidden',[2,1,256]]];
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const N = 512, DELAY = 3;                                // samples per step; steps between a sound going in and coming out
let engine = null;
function loadEngine() {
  if (!engine) {
    engine = (async () => {
      await new Promise((ok, no) => { const s = document.createElement('script'); s.src = ORT + 'ort.wasm.min.js'; s.onload = ok; s.onerror = no; document.head.appendChild(s); });
      ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1;
      const get = u => fetch(u).then(r => { if (!r.ok) throw Error(r.status); return r.arrayBuffer(); });
      const [m1, m2, st] = await Promise.all([get('model/hush-1.bin'), get('model/hush-2.bin'), get('model/states.bin')]);
      const m = new Uint8Array(m1.byteLength + m2.byteLength); m.set(new Uint8Array(m1)); m.set(new Uint8Array(m2), m1.byteLength);
      return {ses: await ort.InferenceSession.create(m, {executionProviders: ['wasm']}), init: new Float32Array(st)};
    })();
    engine.catch(() => { engine = null; });
  }
  return engine;
}
async function denoise(x, tell) {
  const {ses, init} = await loadEngine(), feeds = {};
  let o = 0;
  for (const [n, d] of STATES) { const k = d.reduce((a, b) => a * b, 1); feeds[n] = new ort.Tensor('float32', init.slice(o, o + k), d); o += k; }
  const steps = Math.ceil(x.length / N), y = new Float32Array(steps * N);
  let breath = performance.now();
  for (let i = 0; i < steps + DELAY; i++) {
    const f = new Float32Array(N); if (i < steps) f.set(x.subarray(i * N, (i + 1) * N));
    feeds.input_frame = new ort.Tensor('float32', f, [N]);
    const r = await ses.run(feeds);
    for (const [n] of STATES) feeds[n] = r['new_' + n];
    if (i >= DELAY) y.set(r.enhanced_audio_frame.data, (i - DELAY) * N);
    if (performance.now() - breath > 60) { tell(i / (steps + DELAY)); await new Promise(z => setTimeout(z)); breath = performance.now(); }
  }
  return y;
}
// in-place FFT, 1024 points
const W = 1024, COS = new Float32Array(W / 2), SIN = new Float32Array(W / 2), HANN = new Float32Array(W);
for (let i = 0; i < W / 2; i++) { COS[i] = Math.cos(2 * Math.PI * i / W); SIN[i] = Math.sin(2 * Math.PI * i / W); }
for (let i = 0; i < W; i++) HANN[i] = Math.sqrt(0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 0.5) / W));
function fft(re, im, inv) {
  for (let i = 1, j = 0; i < W; i++) { let b = W >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let l = 2; l <= W; l <<= 1) for (let i = 0, h = l >> 1, s = W / l; i < W; i += l) for (let k = 0; k < h; k++) {
    const c = COS[k * s], d = inv ? SIN[k * s] : -SIN[k * s], a = i + k, b = a + h, x = re[b] * c - im[b] * d, y = re[b] * d + im[b] * c;
    re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
  }
  if (inv) for (let i = 0; i < W; i++) { re[i] /= W; im[i] /= W; }
}
const BETA = {1: 0, 2: 0, 4: 0.002, 8: 0.01}, PAUSE = {1: -18, 2: -36, 4: -48, 8: -60}, FAR = {1: 6, 2: 15, 4: 20, 8: 25};
const clip = (x, a, b) => Math.min(b, Math.max(a, x));
const rms = (x, a, b) => { let s = 0; for (let i = a; i < b; i++) s += x[i] * x[i]; return Math.sqrt(s / Math.max(1, b - a)); };
// Strength, pauses and steady loudness: the steps Hush does after the neural network.
function clean(raw, den, level, probs) {
  const T = den.length / N, out = new Float32Array(den.length + W), H = W / 2 + 1, m2 = new Float32Array(H).fill(1);
  const xr = new Float32Array(W), xi = new Float32Array(W), yr = new Float32Array(W), yi = new Float32Array(W), px = new Float32Array(H), py = new Float32Array(H), g = new Float32Array(H);
  let hold = 0, env = 1, talk = null, peak = -120, far = 0; const speech = [];
  for (let t = 0; t < T - 1; t++) {
    for (let i = 0; i < W; i++) { xr[i] = (raw[t * N + i] || 0) * HANN[i]; yr[i] = den[t * N + i] * HANN[i]; }
    xi.fill(0); yi.fill(0); fft(xr, xi); fft(yr, yi);
    for (let k = 0; k < H; k++) { px[k] = xr[k] * xr[k] + xi[k] * xi[k] + 1e-9; py[k] = yr[k] * yr[k] + yi[k] * yi[k]; }
    let kept = 0, lv = 0;
    for (const [a, b] of [[2, 17], [17, 53], [53, 171]]) { let sx = 0, sy = 0; for (let k = a; k < b; k++) { sx += px[k]; sy += py[k]; } lv += sy; if (sy > 1e-3) kept = Math.max(kept, sy / sx); }
    const p = kept ? clip((10 * Math.log10(kept) + 24) / 12, 0, 1) : 0;
    if (probs) probs.push(p);
    const beta = BETA[level];
    for (let k = 0; k < H; k++) {
      const a = k ? k - 1 : 0, b = k < H - 1 ? k + 1 : k;
      m2[k] = 0.4 * m2[k] + 0.6 * Math.min(1, (py[a] + 2 * py[k] + py[b]) / (px[a] + 2 * px[k] + px[b]));
      const s = Math.max(Math.sin(Math.PI / 2 * Math.sqrt(m2[k])), 1e-3);
      g[k] = beta ? (1 + beta) / (1 + beta / (s * s)) : 1;
    }
    const lvl = 10 * Math.log10(lv + 1e-9);
    if (p > 0.5) { talk = talk === null ? lvl : talk + (lvl > talk ? 0.3 : 0.003) * (lvl - talk); speech.push(t); }
    peak = Math.max(lvl, peak - 1);
    if (talk !== null) { const w = clip(talk - 20 - peak, 0, FAR[level]); far += (w - far) * (w < far ? 0.8 : 0.2); }
    hold = p > 0.25 ? 10 : Math.max(0, hold - 1);
    env = hold ? 1 : Math.max(10 ** (PAUSE[level] / 20), env * 0.7);
    const all = env * 10 ** (-far / 20);
    for (let k = 0; k < H; k++) { const q = g[k] * all; yr[k] *= q; yi[k] *= q; if (k && k < H - 1) { yr[W - k] *= q; yi[W - k] *= q; } }
    fft(yr, yi, true);
    for (let i = 0; i < W; i++) out[t * N + i] += yr[i] * HANN[i];
  }
  let e = 0, top = 1e-9;
  for (const t of speech) { e += rms(out, t * N, t * N + N) ** 2; for (let i = t * N; i < t * N + N; i++) top = Math.max(top, Math.abs(out[i])); }
  const gain = speech.length ? Math.min(clip(0.08 / (Math.sqrt(e / speech.length) + 1e-9), 0.5, 4), 0.75 / top) : 1;
  const y = out.slice(0, den.length); for (let i = 0; i < y.length; i++) y[i] *= gain;
  return y;
}
function autoLevel(raw, probs) {
  const q = probs.map((p, t) => p < 0.2 ? 20 * Math.log10(rms(raw, t * N, Math.min(raw.length, t * N + N)) + 1e-9) : 0).filter(d => d < 0 && d > -100).sort((a, b) => a - b);
  const db = q.length ? q[q.length >> 1] : -50;
  return db < -55 ? 1 : db < -40 ? 2 : 4;
}
function toBuffer(x, rate) { const b = ctx.createBuffer(1, x.length, rate); b.getChannelData(0).set(x); return b; }
async function to48k(x, rate) {
  if (rate === 48000) return x;
  const O = window.OfflineAudioContext || window.webkitOfflineAudioContext, o = new O(1, Math.round(x.length * 48000 / rate), 48000);
  const n = o.createBufferSource(); n.buffer = toBuffer(x, rate); n.connect(o.destination); n.start();
  return (await o.startRendering()).getChannelData(0);
}
async function useRecording(x, rate, tell) {
  const raw = await to48k(x, rate), den = await denoise(raw, tell), probs = [];
  clean(raw, den, 2, probs);
  if (probs.filter(p => p > 0.5).length < 20) return false;
  mic = {raw, den, clean: {}, auto: autoLevel(raw, probs)};
  const same = new Float32Array(den.length); same.set(raw.subarray(0, den.length));
  mic.rawBuf = toBuffer(same, 48000); return true;
}
async function record() {
  audio(); stop(); S.busy = true; label('Allow the microphone to start'); say('');
  let stream;
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw Error('none');
    stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
  } catch (e) {
    S.busy = false; paint();
    return say('The microphone is not available here. Facebook on some phones does not allow it. The Fan, Traffic and Typing samples still work.');
  }
  loadEngine().catch(() => {});                          // load while the person is talking
  const src = ctx.createMediaStreamSource(stream), tap = ctx.createScriptProcessor(4096, 1, 1), parts = [], mute = ctx.createGain();
  mute.gain.value = 0; let got = 0; const need = REC_SECONDS * ctx.sampleRate;
  say('Talk normally. To test it well, have a fan or some noise on near you.');
  let quiet;
  await new Promise(done => {
    tap.onaudioprocess = e => {
      const d = e.inputBuffer.getChannelData(0); parts.push(new Float32Array(d)); got += d.length; clearTimeout(quiet); quiet = setTimeout(done, 3000);
      label('Recording, ' + Math.max(1, Math.ceil((need - got) / ctx.sampleRate)) + ' s left');
      if (got >= need) done();
    };
    quiet = setTimeout(done, 5000);
    src.connect(tap); tap.connect(mute); mute.connect(ctx.destination); src.connect(analyser2());
  });
  clearTimeout(quiet); tap.onaudioprocess = null; src.disconnect(); tap.disconnect(); mute.disconnect(); stream.getTracks().forEach(t => t.stop()); live = null;
  const x = new Float32Array(got); let o = 0; for (const p of parts) { x.set(p, o); o += p.length; }
  label('Cleaning your recording'); say('The first time loads about 16 MB. Your recording stays on this device.');
  let good = false, err = false;
  try { good = got > ctx.sampleRate && await useRecording(x, ctx.sampleRate, f => label('Cleaning your recording, ' + Math.round(f * 100) + '%')); }
  catch (e) { console.error(e); err = true; }
  S.busy = false;
  if (S.scene !== 'mic') return paint();
  if (err) { paint(); return say('The noise engine did not load. Check your connection and try again.'); }
  if (!good) { paint(); return say('We could not hear a voice. Move closer to the microphone and record again.'); }
  setOn(false); await start(); say('This is your mic without Hush. Turn Hush on to hear the difference.');
}

// ---------- screen
let live = null;
function analyser2() { live = ctx.createAnalyser(); live.fftSize = 1024; return live; }
const label = t => { $('play').textContent = t; };
const say = t => { $('note').textContent = t; };
const press = (id, v) => $(id).querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.v === String(v)));
function paint() {
  $('app').classList.toggle('on', S.on); $('power').setAttribute('aria-checked', S.on);
  $('title').textContent = S.on ? 'Hush is on' : 'Hush is off';
  $('state').textContent = S.on ? 'Callers hear your voice' : 'Callers hear the noise';
  $('play').disabled = S.busy;
  if (!S.busy) label(S.playing ? 'Stop' : S.scene === 'mic' ? (mic ? 'Record again' : 'Record ' + REC_SECONDS + ' seconds') : 'Play the noisy call');
  press('scenes', S.scene); press('levels', S.level);
  $('vol').value = S.vol; $('volt').textContent = S.vol.toFixed(2) + 'x';
}
function setOn(v) { S.on = v; mixer(); paint(); }
$('power').onclick = () => { setOn(!S.on); if (S.playing) say(S.on ? 'Same call, same moment. Turn it off to compare.' : 'This is the call without Hush.'); };
$('play').onclick = () => {
  if (S.busy) return;
  if (S.playing) { stop(); return paint(); }
  if (S.scene === 'mic') return record();
  say('No sound? Turn up the volume, and turn off silent mode on iPhone.'); start();
};
$('scenes').onclick = e => {
  const v = e.target.dataset.v; if (!v || S.busy || v === S.scene) return;
  const was = S.playing; stop(); S.scene = v; paint();
  if (v === 'mic') say('Record yourself, then hear it with and without Hush. Your recording stays on this device. The first time loads about 16 MB.');
  else { say(was ? '' : 'Play it, then turn Hush on with the switch.'); if (was) start(); }
};
$('levels').onclick = e => {
  const v = e.target.dataset.v; if (!v || S.busy) return;
  S.level = +v; paint(); if (S.playing) start(true);
  say(!S.on ? 'Turn Hush on to hear this setting.' : S.scene === 'mic' ? 'Higher levels make the pauses quieter.' : 'These samples sound clean at every level. Higher levels help more in a louder room.');
};
const vol = v => { S.vol = v; mixer(); paint(); if (!S.on) say('Volume works on the cleaned voice. Turn Hush on to hear it.'); };
$('vol').oninput = e => vol(+e.target.value);
$('two').onclick = () => vol(S.vol === 2 ? 1 : 2);
document.addEventListener('visibilitychange', () => { if (document.hidden && S.playing) { stop(); paint(); } });

const cv = $('meter'), g2 = cv.getContext('2d'), BARS = 28, h = new Float32Array(BARS), bins = new Uint8Array(512);
(function draw() {
  requestAnimationFrame(draw);
  const w = cv.clientWidth, H = cv.clientHeight, r = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(w * r)) { cv.width = Math.round(w * r); cv.height = Math.round(H * r); }
  g2.setTransform(r, 0, 0, r, 0, 0); g2.clearRect(0, 0, w, H);
  const an = live || (S.playing ? analyser : null); if (an) an.getByteFrequencyData(bins); else bins.fill(0);
  const gap = w / BARS, bw = gap * 0.58; g2.fillStyle = S.on && !live ? '#a48bff' : '#ff9d3d';
  for (let i = 0; i < BARS; i++) {
    const a = Math.floor(2 * Math.pow(60, i / BARS)), b = Math.max(a + 1, Math.floor(2 * Math.pow(60, (i + 1) / BARS)));
    let m = 0; for (let k = a; k < b; k++) m = Math.max(m, bins[k]);
    h[i] += (Math.max(0, m - 60) / 195 - h[i]) * 0.35;
    const y = Math.max(bw, h[i] * H), x = i * gap + (gap - bw) / 2;
    g2.beginPath(); g2.arc(x + bw / 2, (H - y) / 2 + bw / 2, bw / 2, Math.PI, 0); g2.arc(x + bw / 2, (H + y) / 2 - bw / 2, bw / 2, 0, Math.PI); g2.fill();
  }
})();
paint();
window.hushTest = {S, useRecording, clean, get mic() { return mic; }, audio, start, sample, get ctx() { return ctx; }};
}
