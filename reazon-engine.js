// ReazonSpeech（日本語専用の音声認識・reazonspeech-k2-v2）を、ブラウザの中だけで動かす。
// 音声の特徴（Kaldi 方式の fbank）を取り出し、Zipformer の RNN-T を貪欲法で文字に直す。
// 計算の部品は、始めの import ではなく、使うときに読み込む。始めの import だと、複数の CPU を使う仕組み（coi-sw.js）が
// 入っているとき、Safari が別の場所の部品を止めてしまい、作業場ごと動かなくなる（2026-12-30 に確認）
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.wasm.min.mjs';
let ort = null;
const loadOrt = async () => { ort ||= await import(ORT); };

const REPO = 'https://huggingface.co/reazon-research/reazonspeech-k2-v2/resolve/main/';
const FILES = {
  encoder: 'encoder-epoch-99-avg-1.int8.onnx',
  decoder: 'decoder-epoch-99-avg-1.int8.onnx',
  joiner: 'joiner-epoch-99-avg-1.int8.onnx',
  tokens: 'tokens.txt',
};
const CACHE_NAME = 'reazonspeech-k2-v2';
const SR = 16000;
// 清書で「文字なし」（0番）の点数をこれだけ下げ、聞き取りにくい言葉の抜けを減らす。2以上にすると、言っていない言葉が増える
const BLANK_PENALTY = 1;
// 登録した言葉（人の名前など）と1文字一致するごとの加点。途中で外れたら取り消す
const WORD_BONUS = 2;
// 聞き直す所の決まり（秒）：前の文字の after 秒後から次の文字の before 秒前までに、声が mid 秒以上（文の端では edge 秒以上）ある所。前後に pad 秒ずつ足して聞く。
// min 文字より短い答え（「はい」「えっ」など）は、物音の聞き違いが多いので使わない
const GAP = { after: 0.25, before: 0.1, mid: 0.5, edge: 0.3, pad: 0.25, min: 4 };
const PAD = Math.round(0.9 * SR); // 公式ライブラリと同じく、前後に 0.9 秒の無音を足す

// ---------- ファイルの読み込み（2回目からは端末に保存したものを使う） ----------
async function fetchCached(name, onProgress, url = REPO + name) {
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

// ---------- 擦れる音を静かにする（GTCRN） ----------
// ポケットの中などで布や物が擦れる音は、声のない所で「ない言葉」のもとになる。
// 小さなモデル（gtcrn.onnx）で声を取り出し、声のある所を見分ける。声の所は元の音のまま使い、擦れる音だけの所をモデルの音（ほぼ無音）に替える。
// モデル：GTCRN（https://github.com/Xiaobin-Rong/gtcrn）。MIT License, Copyright (c) 2024 Rong Xiaobin
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
// persons to whom the Software is furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
// WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
const HOP = 256, FR = 320; // モデルの刻み（16ms）、音量を見る刻み（20ms）
const SQ_HANN = Float64Array.from({ length: NFFT }, (_, i) => Math.sqrt(0.5 - 0.5 * Math.cos(2 * Math.PI * i / NFFT)));
export class RubCleaner {
  async load() {
    await loadOrt();
    const buf = await fetchCached('gtcrn.onnx', null, new URL('gtcrn.onnx', import.meta.url).href);
    this.net = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  }
  // 声だけを取り出した音
  async voiceOnly(x) {
    const T = (n, d) => new ort.Tensor('float32', new Float32Array(n), d);
    let conv = T(16896, [2, 1, 16, 16, 33]), tra = T(96, [2, 3, 1, 1, 16]), inter = T(1056, [2, 1, 33, 16]);
    const y = new Float32Array(x.length), re = new Float64Array(NFFT), im = new Float64Array(NFFT), K = NFFT / 2;
    // はじめの1秒を先に一度通し、モデルを音に慣らす
    const warm = Math.min(Math.floor(SR / HOP), Math.floor(x.length / HOP));
    for (let k = -warm; (k - 1) * HOP < x.length; k++) {
      const s = (k < 0 ? k + warm : k - 1) * HOP;
      for (let i = 0; i < NFFT; i++) { re[i] = (x[s + i] || 0) * SQ_HANN[i]; im[i] = 0; }
      fft(re, im);
      const mix = new Float32Array((K + 1) * 2);
      for (let b = 0; b <= K; b++) { mix[2 * b] = re[b]; mix[2 * b + 1] = im[b]; }
      const o = await this.net.run({ mix: new ort.Tensor('float32', mix, [1, K + 1, 1, 2]), conv_cache: conv, tra_cache: tra, inter_cache: inter });
      conv = o.conv_cache_out; tra = o.tra_cache_out; inter = o.inter_cache_out;
      if (k < 0) continue;
      // 逆変換（虚部の符号を反対にして同じ計算を使う）
      const e = o.enh.data;
      for (let b = 0; b <= K; b++) {
        re[b] = e[2 * b]; im[b] = -e[2 * b + 1];
        if (b > 0 && b < K) { re[NFFT - b] = re[b]; im[NFFT - b] = -im[b]; }
      }
      fft(re, im);
      for (let i = 0; i < NFFT; i++) if (s + i >= 0 && s + i < y.length) y[s + i] += re[i] / NFFT * SQ_HANN[i];
    }
    return y;
  }
  // 書き出し用：声を取り出した音に、元の音を1割だけ残す（声が不自然に途切れるのをやわらげる）
  async voice(h) {
    if (!this.net) await this.load();
    let pk = 0;
    for (let i = 0; i < h.length; i++) pk = Math.max(pk, Math.abs(h[i]));
    if (pk < 1e-6) return h;
    const k = 0.9 / pk, g = await this.voiceOnly(h.map((v) => v * k));
    return h.map((v, i) => v * 0.1 + g[i] / k * 0.9);
  }
  // 低い音を切った音 h を受け取り、擦れる音だけの所を静かにした音と、その場所（20ms ごとの 0/1）を返す
  async clean(h) {
    if (!this.net) await this.load();
    const n = Math.floor(h.length / FR), mask = new Uint8Array(n);
    // モデルに合う大きさにそろえる
    let pk = 0;
    for (let i = 0; i < h.length; i++) pk = Math.max(pk, Math.abs(h[i]));
    if (n < 25 || pk < 1e-6) return { audio: h, mask };
    const k = 0.9 / pk, x = h.map((v) => v * k), g = await this.voiceOnly(x);
    const rms = (a) => Float32Array.from({ length: n }, (_, i) => { let s = 0; for (let j = i * FR; j < (i + 1) * FR; j++) s += a[j] * a[j]; return Math.sqrt(s / FR); });
    const rg = rms(g), rh = rms(x);
    const at = (a, p) => { const s = Array.from(a).sort((p1, p2) => p1 - p2); return s.length ? s[Math.floor((s.length - 1) * p)] : 0; };
    const near = (a, i, w) => { for (let j = Math.max(0, i - w); j <= Math.min(n - 1, i + w); j++) if (a[j]) return true; return false; };
    const level = at(rg.filter((v) => v > 1e-4), 0.9) * 0.12;
    const loud = rg.map((v) => (level && v > level ? 1 : 0));
    // 0.18秒のうち0.08秒以上に声が残っていれば声とみなし、前後0.24秒も声に含める
    const voice = loud.map((_, i) => { let c = 0; for (let j = Math.max(0, i - 4); j <= Math.min(n - 1, i + 4); j++) c += loud[j]; return c >= 4 ? 1 : 0; });
    const on = voice.map((_, i) => (near(voice, i, 12) ? 1 : 0));
    const base = at(rh.filter((_, i) => voice[i]), 0.7) * 0.2;
    // 声がないのに音が大きい所と、その前後0.3秒が「擦れる音だけの所」
    const noisy = rh.map((v, i) => (!on[i] && v > base ? 1 : 0));
    for (let i = 0; i < n; i++) mask[i] = !on[i] && near(noisy, i, 15) ? 1 : 0;
    const out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const p = i / FR - 0.5, a = Math.max(0, Math.min(n - 1, Math.floor(p))), b = Math.min(n - 1, a + 1), t = Math.max(0, Math.min(1, p - a));
      const w = mask[a] * (1 - t) + mask[b] * t;
      out[i] = h[i] * (1 - w) + g[i] / k * w;
    }
    return { audio: out, mask };
  }
}

// ---------- 登録した言葉を選びやすくする ----------
// 言葉を文字の木にして、候補の終わりが言葉の途中と一致している間だけ加点する（Aho-Corasick）
class WordTree {
  constructor(words, tokens, bonus) {
    const ids = new Map();
    tokens.forEach((t, i) => { if (t && i) ids.set(t, i); });
    const node = (sum) => ({ next: new Map(), sum, kept: 0, end: false, fail: null });
    this.root = node(0);
    this.root.fail = this.root;
    this.size = 0;
    for (const w of words) {
      const list = [];
      let s = w.normalize('NFKC').replace(/\s/g, '');
      while (s) { // モデルの文字の表にある、いちばん長いまとまりから当てる
        let n = Math.min(8, s.length);
        while (n && !ids.has(s.slice(0, n))) n--;
        if (!n) break;
        list.push(ids.get(s.slice(0, n)));
        s = s.slice(n);
      }
      if (s || list.length < 2) continue; // 表にない文字を含む言葉と、1文字の言葉は使わない
      let p = this.root;
      for (const id of list) {
        if (!p.next.has(id)) p.next.set(id, node(p.sum + bonus));
        p = p.next.get(id);
      }
      p.end = true;
      this.size++;
    }
    const q = [this.root];
    for (let i = 0; i < q.length; i++) {
      const p = q[i];
      for (const [id, c] of p.next) {
        let f = p.fail;
        while (f !== this.root && !f.next.has(id)) f = f.fail;
        c.fail = p !== this.root && f.next.has(id) ? f.next.get(id) : this.root;
        c.kept = c.end ? c.sum : p.kept; // 言い終えた言葉の分は取り消さない
        q.push(c);
      }
    }
  }
  // 状態 p のあとに文字 id が来たときの、次の状態と点数の増減
  step(p, id) {
    let n = p;
    while (n !== this.root && !n.next.has(id)) n = n.fail;
    const m = n.next.get(id) || this.root;
    return n === p && m !== this.root ? [m, m.sum - p.sum] : [m, m.sum - (p.sum - p.kept)];
  }
  // 状態 p から言葉が続く文字
  nexts(p) {
    const out = [...p.next.keys()];
    for (let n = p; n !== this.root;) { n = n.fail; out.push(...n.next.keys()); }
    return out;
  }
}

// ---------- 認識の本体 ----------
export class ReazonASR {
  constructor() { this.ready = false; }

  // threads：CPU を何個使うか（使えないときは 1）
  async load({ threads = 1, onProgress } = {}) {
    await loadOrt();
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

  // 16kHz・モノラルの音声（-1〜1）を文字にする。30秒までが目安
  // beam：候補をいくつ残すか。1 なら貪欲法（速い。下書き用）、2 以上ならビーム探索（遅いが正確。清書用）
  // words：優先する言葉（ビーム探索のときだけ使う）
  // thr：声とみなす音量。渡すと、声があるのに文字が出なかった所をもう一度聞き取る
  async transcribe(audio, beam = 1, words = [], thr = 0, bonus = WORD_BONUS) {
    if ((beam | 0) > 1) return this.textOf(await this.beamFilled(audio, beam | 0, this.treeOf(words, bonus), thr));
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

  treeOf(words, bonus) {
    const key = bonus + '\n' + words.join('\n');
    if (key !== this.treeKey) {
      const t = words.length ? new WordTree(words, this.tokens, bonus) : null;
      this.tree = t && t.size ? t : null;
      this.treeKey = key;
    }
    return this.tree;
  }

  textOf(list) { return list.map((x) => this.tokens[x.id] || '').join('').replace(/▁/g, ' ').trim(); }

  // 清書の本体。RNN-T は、間のあとの短い言葉や小さい声を丸ごと飛ばすことがあるので、
  // 声が続いているのに文字が出なかった所だけを切り出して、もう一度聞き取り、間に入れる
  async beamFilled(audio, B, tree, thr) {
    const out = await this.beamTokens(audio, B, tree);
    if (!thr) return out;
    const n = Math.floor(audio.length / 320), on = new Uint8Array(n);
    for (let i = 0; i < n; i++) { let s = 0; for (let j = i * 320; j < i * 320 + 320; j++) s += audio[j] * audio[j]; on[i] = Math.sqrt(s / 320) > thr ? 1 : 0; }
    const sec = audio.length / SR, res = [], late = [];
    const eq = (p, q) => p.length && p.every((x, j) => x.id === q[j].id);
    // 続きの2文字の組の半分以上が b にあれば、同じ所をもう一度文字にしたとみなす
    const same = (g, b) => { let c = 0; for (let j = 1; j < g.length; j++) if (b.some((x, k) => k && x.id === g[j].id && b[k - 1].id === g[j - 1].id)) c++; return c >= (g.length - 1) / 2; };
    for (let i = 0; i <= out.length; i++) {
      const a = i ? out[i - 1].s + GAP.after : 0, b = i < out.length ? out[i].s - GAP.before : sec;
      let v = 0;
      for (let k = Math.max(0, Math.floor(a * 50)); k < Math.min(n, b * 50); k++) v += on[k];
      if (out.length && v / 50 >= (i && i < out.length ? GAP.mid : GAP.edge)) {
        const from = Math.max(0, a - GAP.pad), got = await this.beamTokens(audio.slice(Math.round(from * SR), Math.round(Math.min(sec, b + GAP.pad) * SR)), B, tree);
        got.forEach((x) => { x.s += from; });
        // 切り出した所の端で、前後の文字と同じ文字がもう一度出ることがあるので外す
        // 文の始めの1文字は、本当の時刻より早く出ることがある（「大」…「丈夫」）。聞き直した言葉がその文字で始まらないときは、その文字の前に入れる
        let head = i === 1 && out.length > 1;
        for (let k = Math.min(3, got.length, i); k > 0; k--) if (eq(got.slice(0, k), out.slice(i - k, i))) { got.splice(0, k); head = false; break; }
        for (let k = Math.min(3, got.length, out.length - i); k > 0; k--) if (eq(got.slice(-k), out.slice(i, i + k))) { got.splice(-k, k); break; }
        if (head) for (let k = Math.min(3, got.length); k > 0; k--) if (eq(got.slice(-k), out.slice(0, k))) { got.splice(-k, k); break; }
        // 文の最後の1〜2文字が、次の言葉の終わりまで遅れて出ていることがある。そのときは、その文字の後ろに入れる
        const tail = i && i < out.length && out.length - i <= 2 && out[i].s > sec - 1;
        const ok = this.textOf(got).length >= GAP.min && !same(got, out.slice(Math.max(0, i - got.length - 6), i + (tail ? 2 : 0))) && !same(got, out.slice(i, i + got.length + 6));
        if (ok && head) res.splice(res.length - 1, 0, ...got);
        else if (ok) (tail ? late : res).push(...got);
      }
      if (i < out.length) res.push(out[i]);
    }
    res.push(...late);
    return res;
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

  // ビーム探索（1フレームに1文字まで）。候補を B 個残す。返すのは [{ id：文字の番号, s：その文字が出た時刻（秒） }]
  async beamTokens(audio, B = 4, tree = null) {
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
    let hyps = [{ ys: new Array(ctxN).fill(0), at: [], key: '', logp: 0, w: tree && tree.root }];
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
      // 候補を軽い形で集める：[元の候補, 文字, 確率の対数]
      const tuples = [];
      for (let i = 0; i < n; i++) {
        const h = hyps[i], row = logits.subarray(i * V, (i + 1) * V);
        row[0] -= BLANK_PENALTY;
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
        if (tree) for (const k of tree.nexts(h.w)) if (row[k] > mx - 8 && !top.includes(k)) top.push(k);
        for (const k of top) {
          const [w, add] = tree && k ? tree.step(h.w, k) : [h.w, 0];
          tuples.push([i, k, h.logp + row[k] - lz + add, w]);
        }
      }
      tuples.sort((a, b) => b[2] - a[2]);
      const cands = new Map();
      for (const [i, k, lp, w] of tuples.slice(0, B * 3)) {
        const h = hyps[i], key = k === 0 ? h.key : h.key + ',' + k;
        const old = cands.get(key);
        if (old) { // 同じ文字列になる候補は確率を足し合わせる
          const m = Math.max(old.logp, lp);
          old.logp = m + Math.log(Math.exp(old.logp - m) + Math.exp(lp - m));
        } else cands.set(key, { ys: k === 0 ? h.ys : h.ys.concat(k), at: k === 0 ? h.at : h.at.concat(t), key, logp: lp, w });
      }
      hyps = [...cands.values()].sort((a, b) => b.logp - a.logp).slice(0, B);
    }
    // 言葉の途中で終わった分の加点を取り消してから、いちばんよい候補を選ぶ
    if (tree) { hyps.forEach((h) => { h.logp -= h.w.sum - h.w.kept; }); hyps.sort((a, b) => b.logp - a.logp); }
    const best = hyps[0];
    return best.ys.slice(ctxN).map((id, i) => ({ id, s: Math.max(0, best.at[i] * 0.04 - PAD / SR) }));
  }
}
