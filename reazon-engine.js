// ReazonSpeech（日本語専用の音声認識・reazonspeech-k2-v2）を、ブラウザの中だけで動かす。
// 音声の特徴（Kaldi 方式の fbank）を取り出し、Zipformer の RNN-T を貪欲法で文字に直す。
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.wasm.min.mjs';

const REPO = 'https://huggingface.co/reazon-research/reazonspeech-k2-v2/resolve/main/';
const FILES = {
  encoder: 'encoder-epoch-99-avg-1.int8.onnx',
  decoder: 'decoder-epoch-99-avg-1.int8.onnx',
  joiner: 'joiner-epoch-99-avg-1.int8.onnx',
  tokens: 'tokens.txt',
};
const CACHE_NAME = 'reazonspeech-k2-v2';
const SR = 16000;
const PAD = Math.round(0.9 * SR); // 公式ライブラリと同じく、前後に 0.9 秒の無音を足す

// ---------- ファイルの読み込み（2回目からは端末に保存したものを使う） ----------
async function fetchCached(name, onProgress) {
  const url = REPO + name;
  let cache = null;
  try { cache = await caches.open(CACHE_NAME); } catch (e) {}
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onProgress && onProgress(name, buf.byteLength, buf.byteLength);
      return buf;
    }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${name} を読み込めませんでした（${res.status}）`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    onProgress && onProgress(name, loaded, total);
  }
  const buf = new Uint8Array(loaded);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  if (cache) {
    try { await cache.put(url, new Response(buf, { headers: { 'content-type': 'application/octet-stream' } })); } catch (e) {}
  }
  return buf.buffer;
}

// ---------- Kaldi 方式の fbank（80次元） ----------
const FRAME_LEN = 400, FRAME_SHIFT = 160, NFFT = 512, NBINS = 80;
const melScale = (f) => 1127 * Math.log(1 + f / 700);

const WINDOW = (() => {
  const w = new Float32Array(FRAME_LEN);
  for (let i = 0; i < FRAME_LEN; i++) w[i] = Math.pow(0.5 - 0.5 * Math.cos(2 * Math.PI * i / (FRAME_LEN - 1)), 0.85);
  return w;
})();

// 三角形のメルフィルタ（低い方 20Hz、高い方 8000-400=7600Hz）
const MEL = (() => {
  const nFft = NFFT / 2, binW = SR / NFFT;
  const lo = melScale(20), hi = melScale(SR / 2 - 400), d = (hi - lo) / (NBINS + 1);
  const banks = [];
  for (let b = 0; b < NBINS; b++) {
    const l = lo + b * d, c = l + d, r = c + d;
    const w = new Float32Array(nFft);
    let first = -1, last = -1;
    for (let i = 0; i < nFft; i++) {
      const m = melScale(i * binW);
      if (m > l && m < r) {
        w[i] = m <= c ? (m - l) / (c - l) : (r - m) / (r - c);
        if (first < 0) first = i;
        last = i;
      }
    }
    banks.push({ w, first, last });
  }
  return banks;
})();

// 512点の高速フーリエ変換（実部・虚部を直接書き換える）
const fft = (() => {
  const n = NFFT, levels = Math.log2(n);
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i, y = 0;
    for (let j = 0; j < levels; j++) { y = (y << 1) | (x & 1); x >>= 1; }
    rev[i] = y;
  }
  const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = Math.sin(2 * Math.PI * i / n); }
  return (re, im) => {
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1, step = n / size;
      for (let i = 0; i < n; i += size) {
        for (let j = i, k = 0; j < i + half; j++, k += step) {
          const tre = re[j + half] * cos[k] + im[j + half] * sin[k];
          const tim = -re[j + half] * sin[k] + im[j + half] * cos[k];
          re[j + half] = re[j] - tre; im[j + half] = im[j] - tim;
          re[j] += tre; im[j] += tim;
        }
      }
    }
  };
})();

export function fbank(samples) {
  const n = samples.length;
  const numFrames = Math.floor((n + FRAME_SHIFT / 2) / FRAME_SHIFT);
  const out = new Float32Array(numFrames * NBINS);
  const frame = new Float64Array(FRAME_LEN);
  const re = new Float64Array(NFFT), im = new Float64Array(NFFT);
  const power = new Float64Array(NFFT / 2);
  const EPS = 1.1920928955078125e-7;
  for (let f = 0; f < numFrames; f++) {
    // 端は折り返して取る（snip_edges = false）
    const start = f * FRAME_SHIFT + FRAME_SHIFT / 2 - FRAME_LEN / 2;
    let mean = 0;
    for (let i = 0; i < FRAME_LEN; i++) {
      let s = start + i;
      while (s < 0 || s >= n) s = s < 0 ? -s - 1 : 2 * n - 1 - s;
      frame[i] = samples[s];
      mean += frame[i];
    }
    mean /= FRAME_LEN;
    for (let i = 0; i < FRAME_LEN; i++) frame[i] -= mean;
    for (let i = FRAME_LEN - 1; i > 0; i--) frame[i] -= 0.97 * frame[i - 1];
    frame[0] -= 0.97 * frame[0];
    re.fill(0); im.fill(0);
    for (let i = 0; i < FRAME_LEN; i++) re[i] = frame[i] * WINDOW[i];
    fft(re, im);
    for (let i = 0; i < NFFT / 2; i++) power[i] = re[i] * re[i] + im[i] * im[i];
    for (let b = 0; b < NBINS; b++) {
      const { w, first, last } = MEL[b];
      let e = 0;
      for (let i = first; i <= last; i++) e += w[i] * power[i];
      out[f * NBINS + b] = Math.log(Math.max(e, EPS));
    }
  }
  return { data: out, frames: numFrames };
}

// ---------- 認識の本体 ----------
export class ReazonASR {
  constructor() { this.ready = false; }

  // threads：CPU を何個使うか（使えないときは 1）
  async load({ threads = 1, onProgress } = {}) {
    ort.env.wasm.numThreads = threads;
    const [enc, dec, joi, tok] = await Promise.all([
      fetchCached(FILES.encoder, onProgress),
      fetchCached(FILES.decoder, onProgress),
      fetchCached(FILES.joiner, onProgress),
      fetchCached(FILES.tokens, onProgress),
    ]);
    const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    this.encoder = await ort.InferenceSession.create(new Uint8Array(enc), opt);
    this.decoder = await ort.InferenceSession.create(new Uint8Array(dec), opt);
    this.joiner = await ort.InferenceSession.create(new Uint8Array(joi), opt);
    this.tokens = [];
    new TextDecoder().decode(tok).split('\n').forEach((line) => {
      const m = line.match(/^(.*)\s(\d+)$/);
      if (m) this.tokens[Number(m[2])] = m[1];
    });
    this.contextSize = 2;
    this.ready = true;
    return {
      encoder: [this.encoder.inputNames, this.encoder.outputNames],
      decoder: [this.decoder.inputNames, this.decoder.outputNames],
      joiner: [this.joiner.inputNames, this.joiner.outputNames],
    };
  }

  async runDecoder(ctx) {
    const y = new ort.Tensor('int64', BigInt64Array.from(ctx.map(BigInt)), [1, this.contextSize]);
    const out = await this.decoder.run({ [this.decoder.inputNames[0]]: y });
    return out[this.decoder.outputNames[0]];
  }

  // 探し方の設定。beam：候補をいくつ残すか（1 なら貪欲法）。hotwords：後押しする言葉、score：1文字ごとの加点
  setOptions({ beam = 1, hotwords = [], score = 1.5 } = {}) {
    this.beam = Math.max(1, beam | 0);
    this.hotScore = score;
    const id = new Map();
    this.tokens.forEach((t, i) => { if (t && !id.has(t)) id.set(t, i); });
    this.root = { ch: new Map(), depth: 0, end: false };
    let n = 0;
    for (const w of hotwords) {
      const ids = [...w.trim()].map((c) => id.get(c));
      if (ids.length < 2 || ids.some((x) => x === undefined)) continue;
      let node = this.root;
      ids.forEach((x, k) => {
        if (!node.ch.has(x)) node.ch.set(x, { ch: new Map(), depth: k + 1, end: false });
        node = node.ch.get(x);
      });
      node.end = true;
      n++;
    }
    return n;
  }

  // 後押しの言葉の木を1文字進める。途中で外れたら、それまでの加点を取り消す
  hotStep(node, tok) {
    const s = this.hotScore;
    let bonus = 0;
    if (node.ch.has(tok)) {
      const n = node.ch.get(tok);
      return n.end ? { node: this.root, bonus: s } : { node: n, bonus: s };
    }
    bonus -= node.depth * s;
    const r = this.root.ch.get(tok);
    if (r) return r.end ? { node: this.root, bonus: bonus + s } : { node: r, bonus: bonus + s };
    return { node: this.root, bonus };
  }

  // 16kHz・モノラルの音声（-1〜1）を文字にする。30秒までが目安
  // fast：処理が追いつかないときは候補1・用語の後押しなしで速く出す
  async transcribe(audio, fast) {
    if (!fast && ((this.beam || 1) > 1 || (this.root && this.root.ch.size))) return this.transcribeBeam(audio);
    const padded = new Float32Array(audio.length + PAD * 2);
    padded.set(audio, PAD);
    const feat = fbank(padded);
    const x = new ort.Tensor('float32', feat.data, [1, feat.frames, NBINS]);
    const xLens = new ort.Tensor('int64', BigInt64Array.from([BigInt(feat.frames)]), [1]);
    const encOut = await this.encoder.run({ [this.encoder.inputNames[0]]: x, [this.encoder.inputNames[1]]: xLens });
    const enc = encOut[this.encoder.outputNames[0]];
    const [, T, C] = enc.dims;
    const lens = encOut[this.encoder.outputNames[1]];
    const validT = lens ? Number(lens.data[0]) : T;

    // 貪欲法：フレームごとに、いちばん確からしい文字を選ぶ（0 は「文字なし」）
    const hyp = new Array(this.contextSize).fill(0);
    let decOut = await this.runDecoder(hyp.slice(-this.contextSize));
    const out = [];
    for (let t = 0; t < validT; t++) {
      const frame = new ort.Tensor('float32', enc.data.subarray(t * C, (t + 1) * C), [1, C]);
      const d = new ort.Tensor('float32', decOut.data, [1, decOut.data.length]);
      const r = await this.joiner.run({ [this.joiner.inputNames[0]]: frame, [this.joiner.inputNames[1]]: d });
      const logit = r[this.joiner.outputNames[0]].data;
      let best = 0, bv = -Infinity;
      for (let k = 0; k < logit.length; k++) if (logit[k] > bv) { bv = logit[k]; best = k; }
      if (best !== 0) {
        hyp.push(best);
        out.push(best);
        decOut = await this.runDecoder(hyp.slice(-this.contextSize));
      }
    }
    return out.map((id) => this.tokens[id] || '').join('').replace(/▁/g, ' ').trim();
  }

  async encode(audio) {
    const padded = new Float32Array(audio.length + PAD * 2);
    padded.set(audio, PAD);
    const feat = fbank(padded);
    const x = new ort.Tensor('float32', feat.data, [1, feat.frames, NBINS]);
    const xLens = new ort.Tensor('int64', BigInt64Array.from([BigInt(feat.frames)]), [1]);
    const encOut = await this.encoder.run({ [this.encoder.inputNames[0]]: x, [this.encoder.inputNames[1]]: xLens });
    const enc = encOut[this.encoder.outputNames[0]];
    const [, T, C] = enc.dims;
    const lens = encOut[this.encoder.outputNames[1]];
    return { data: enc.data, T: lens ? Number(lens.data[0]) : T, C };
  }

  // ビーム探索（1フレームに1文字まで）。候補を beam 個残し、後押しの言葉に加点する
  async transcribeBeam(audio) {
    const B = this.beam || 4;
    const { data, T, C } = await this.encode(audio);
    const ctxN = this.contextSize;
    const decCache = new Map();
    const decOf = async (list) => {
      // まだ計算していない文脈だけをまとめて計算する
      const need = [...new Set(list.filter((k) => !decCache.has(k)))];
      if (need.length) {
        const ids = new BigInt64Array(need.length * ctxN);
        need.forEach((k, i) => k.split(',').forEach((v, j) => { ids[i * ctxN + j] = BigInt(v); }));
        const out = await this.decoder.run({ [this.decoder.inputNames[0]]: new ort.Tensor('int64', ids, [need.length, ctxN]) });
        const o = out[this.decoder.outputNames[0]], D = o.dims[o.dims.length - 1];
        need.forEach((k, i) => decCache.set(k, o.data.slice(i * D, (i + 1) * D)));
      }
      return list.map((k) => decCache.get(k));
    };
    const ctxKey = (ys) => ys.slice(-ctxN).join(',');
    let hyps = [{ ys: new Array(ctxN).fill(0), key: '', logp: 0, hot: 0, node: this.root }];
    for (let t = 0; t < T; t++) {
      const n = hyps.length;
      const decs = await decOf(hyps.map((h) => ctxKey(h.ys)));
      const D = decs[0].length;
      const encB = new Float32Array(n * C), decB = new Float32Array(n * D);
      const frame = data.subarray(t * C, (t + 1) * C);
      for (let i = 0; i < n; i++) { encB.set(frame, i * C); decB.set(decs[i], i * D); }
      const r = await this.joiner.run({
        [this.joiner.inputNames[0]]: new ort.Tensor('float32', encB, [n, C]),
        [this.joiner.inputNames[1]]: new ort.Tensor('float32', decB, [n, D]),
      });
      const logits = r[this.joiner.outputNames[0]].data, V = logits.length / n;
      // 候補を軽い形で集める：[元の候補, 文字, 確率の対数, 加点の合計, 用語の木の位置]
      const tuples = [];
      const starts = this.root.ch;
      for (let i = 0; i < n; i++) {
        const h = hyps[i], row = logits.subarray(i * V, (i + 1) * V);
        let mx = -Infinity; for (let k = 0; k < V; k++) if (row[k] > mx) mx = row[k];
        let se = 0; for (let k = 0; k < V; k++) se += Math.exp(row[k] - mx);
        const lz = mx + Math.log(se);
        // 上位 B 個の文字（0 は文字なし）
        const top = [];
        for (let k = 0; k < V; k++) {
          const v = row[k];
          if (top.length < B) { top.push(k); top.sort((a, b) => row[b] - row[a]); }
          else if (v > row[top[B - 1]]) { top[B - 1] = k; top.sort((a, b) => row[b] - row[a]); }
        }
        // 上位に入らなくても、用語の続きの文字と用語の最初の文字は候補にする（加点で逆転できるように）
        const set = new Set(top);
        if (starts.size) { for (const k of h.node.ch.keys()) set.add(k); for (const k of starts.keys()) set.add(k); }
        for (const k of set) {
          const lp = h.logp + row[k] - lz;
          if (k === 0) { tuples.push([i, 0, lp, h.hot, h.node]); continue; }
          const st = this.hotStep(h.node, k);
          tuples.push([i, k, lp, h.hot + st.bonus, st.node]);
        }
      }
      tuples.sort((a, b) => (b[2] + b[3]) - (a[2] + a[3]));
      const cands = new Map();
      for (const [i, k, lp, hot, node] of tuples.slice(0, B * 3)) {
        const h = hyps[i], key = k === 0 ? h.key : h.key + ',' + k;
        const old = cands.get(key);
        if (old) { // 同じ文字列になる候補は確率を足し合わせる
          const m = Math.max(old.logp, lp);
          old.logp = m + Math.log(Math.exp(old.logp - m) + Math.exp(lp - m));
        } else cands.set(key, { ys: k === 0 ? h.ys : h.ys.concat(k), key, logp: lp, hot, node });
      }
      hyps = [...cands.values()].sort((a, b) => (b.logp + b.hot) - (a.logp + a.hot)).slice(0, B);
    }
    // 言葉の途中で終わった候補は、途中までの加点を取り消して比べる
    const fin = (h) => h.logp + h.hot - h.node.depth * this.hotScore;
    const best = hyps.reduce((a, b) => (fin(b) > fin(a) ? b : a));
    return best.ys.slice(ctxN).map((id) => this.tokens[id] || '').join('').replace(/▁/g, ' ').trim();
  }
}
