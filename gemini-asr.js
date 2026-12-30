// Gemini（Google の文字おこし専用モデル）に録音を送って文字にする部品。画面には触らず、計算と通信だけを行う。
// 流れ：短い区切り（40〜58秒）で言葉を、長い区切り（14分・2分ずつ重ねる）で話した人を調べ、時刻で合わせる。
// 短く区切ると言葉の抜けが減り、長いと同じ人に同じ番号が付きやすいため、両方を使う。
// それでも抜けた所はさらに短く、話した人がわからない所は前後を付けて、1回だけ送り直す
(function (root) {
  const SR = 16000, FR = 320; // 20ms
  const MODEL = 'gemini-transcribe-1';
  const API = 'https://generativelanguage.googleapis.com/v1beta/';
  const LONG = 14 * 60, HOP = 12 * 60;       // 話した人を調べる区切り（秒）。モデルの上限は15分
  const PIECE_MIN = 40, PIECE_MAX = 58;      // 言葉を調べる区切り（秒）
  const AGAIN = { max: 25, gap: 4, pad: 1, total: 600 };                        // 抜けた所の聞き直し（秒）
  const WHO = { max: 300, hop: 240, gap: 20, pad: 45, min: 5, total: 1800 };    // 話した人の調べ直し（秒）
  const RPM = 25, TPM = 90000, TOK = 25;     // 無料枠（1分30回・10万トークン）より少し控えめに送る。音は1秒25トークン
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const err = (code, msg) => Object.assign(new Error(msg), { code });

  // ---------- 音 ----------
  // 音の大きさをなめらかにそろえながら（目標 -20dB・最大30倍）、8bit の μ-law にする（通信量が半分になる）。
  // 返す関数に、音を前から順に渡す
  const leveler = (gain) => { let e = 1e-4; return (a) => {
    const out = new Uint8Array(a.length);
    for (let i = 0; i < a.length; i++) {
      const x = a[i] * gain;
      e += (x * x - e) / (SR * 1.5);
      let v = Math.max(-0.98, Math.min(0.98, x * Math.min(30, 0.1 / Math.sqrt(e + 1e-9)))) * 32767;
      const sign = v < 0 ? 0x80 : 0;
      v = Math.min(32635, Math.abs(v)) + 132;
      const ex = 31 - Math.clz32(v) - 7;
      out[i] = ~(sign | (ex << 4) | ((v >> (ex + 3)) & 15)) & 255;
    }
    return out;
  }; };
  const wavUlaw = (u) => {
    const b = new Uint8Array(58 + u.length), h = new DataView(b.buffer);
    const w = (o, s) => { for (let i = 0; i < s.length; i++) b[o + i] = s.charCodeAt(i); };
    w(0, 'RIFF'); h.setUint32(4, 50 + u.length, true); w(8, 'WAVEfmt '); h.setUint32(16, 18, true);
    h.setUint16(20, 7, true); h.setUint16(22, 1, true); h.setUint32(24, SR, true); h.setUint32(28, SR, true);
    h.setUint16(32, 1, true); h.setUint16(34, 8, true); h.setUint16(36, 0, true);
    w(38, 'fact'); h.setUint32(42, 4, true); h.setUint32(46, u.length, true); w(50, 'data'); h.setUint32(54, u.length, true);
    b.set(u, 58);
    return b;
  };
  const base64 = (b) => {
    const parts = [], n = 3 * 8192;
    for (let i = 0; i < b.length; i += n) parts.push(btoa(String.fromCharCode.apply(null, b.subarray(i, i + n))));
    return parts;
  };

  // ---------- 区切り（単位はサンプル） ----------
  const planBlocks = (len, long = LONG, hop = HOP) => {
    const out = [];
    for (let s = 0; ; s += hop * SR) {
      const e = Math.min(len, s + long * SR);
      out.push([s, e]);
      if (e >= len) return out;
    }
  };
  // fr（20ms ごとの音量）の中で、40〜58秒のいちばん静かな0.3秒の真ん中で区切る
  const planPieces = (fr, len) => {
    const out = [];
    let s = 0;
    while (len - s * FR > PIECE_MAX * SR) {
      let best = -1, bv = Infinity;
      for (let i = s + PIECE_MIN * 50; i + 15 <= Math.min(fr.length, s + PIECE_MAX * 50); i++) {
        let v = 0;
        for (let k = 0; k < 15; k++) v += fr[i + k];
        if (v < bv) { bv = v; best = i + 7; }
      }
      if (best < 0) best = s + PIECE_MAX * 50;
      out.push([s * FR, best * FR]);
      s = best;
    }
    if (len > s * FR) out.push([s * FR, len]);
    return out;
  };

  // ---------- 通信 ----------
  // 1分あたりの回数と量を守る
  class Limiter {
    constructor() { this.log = []; this.until = 0; }
    async take(tok, isCancel) {
      for (;;) {
        if (isCancel()) throw err('cancel', 'cancel');
        const now = Date.now();
        this.log = this.log.filter((x) => now - x[0] < 61000);
        const sum = this.log.reduce((t, x) => t + x[1], 0);
        if (now >= this.until && this.log.length < RPM && (sum + tok <= TPM || !this.log.length)) { this.log.push([now, tok]); return; }
        await sleep(400);
      }
    }
  }
  const limiter = new Limiter();
  const secOf = (s) => (s == null ? NaN : parseFloat(s));
  // 返ってきた文字を、時刻と話した人の付いた言葉の並びにする。位置は UTF-8 のバイト数で示される
  const parse = (j) => {
    const words = [];
    const enc = new TextEncoder(), dec = new TextDecoder();
    for (const st of j.steps || []) for (const c of st.content || []) {
      if (typeof c.text !== 'string') continue;
      const b = enc.encode(c.text);
      const an = (c.annotations || []).filter((a) => a.type === 'word_info').sort((x, y) => (x.start_index || 0) - (y.start_index || 0));
      if (!an.length) { if (c.text.trim()) words.push({ t: c.text, s: NaN, e: NaN, k: '' }); continue; }
      an.forEach((a, i) => {
        // 言葉と言葉の間の句読点や空白は、前の言葉に付ける
        const from = i ? a.start_index || 0 : 0, to = i + 1 < an.length ? an[i + 1].start_index : b.length;
        words.push({ t: dec.decode(b.subarray(from, to)), s: secOf(a.start_offset), e: secOf(a.end_offset), k: a.speaker || '' });
      });
    }
    return words;
  };
  const waitOf = (body) => { const m = /"retryDelay":\s*"([\d.]+)s"|retry in ([\d.]+)\s*s/i.exec(body); return m ? Math.min(90, parseFloat(m[1] || m[2]) + 1) : 30; };
  // 1つの区切りを文字にする。混雑や通信の失敗は、間をあけて5回までやり直す
  const transcribe = async (o) => {
    const { key, wav, sec, isCancel = () => false, log = () => {} } = o;
    const cfg = { language_codes: ['ja-JP'], mode: { type: 'verbatim', diarization_mode: 'speaker', timestamp_granularities: ['word'] } };
    // 登録した言葉（custom_vocabulary）は送らない。話した人の区別や時刻と一緒に送ると、受け付けられずに失敗する（Google の説明にある決まり）
    const head = JSON.stringify({ model: MODEL, store: false, generation_config: { transcription_config: cfg } }).slice(0, -1);
    const body = new Blob([head, ',"input":[{"type":"audio","mime_type":"audio/wav","data":"', ...base64(wav), '"}]}']);
    let last = null;
    for (let n = 0; n < 5; n++) {
      await limiter.take(Math.ceil(sec * TOK), isCancel);
      const ac = new AbortController(), t0 = Date.now(), limit = 60000 + sec * 400;
      const wd = setInterval(() => { if (isCancel() || Date.now() - t0 > limit) ac.abort(); }, 500);
      let wait = [4, 10, 20, 40, 0][n];
      try {
        const r = await fetch(API + 'interactions', { method: 'POST', signal: ac.signal, headers: { 'x-goog-api-key': key, 'Content-Type': 'application/json' }, body });
        const s = await r.text();
        if (r.ok) {
          const j = JSON.parse(s);
          if (j.status && j.status !== 'completed') throw err('busy', '途中で終わりました（' + j.status + '）');
          return parse(j);
        }
        if (r.status === 429) {
          if (/PerDay|per day/i.test(s)) throw err('day', '今日の無料枠を使い切りました');
          last = err('busy', '送る量が多すぎます'); wait = waitOf(s);
          limiter.until = Date.now() + wait * 1000;
        } else if (r.status === 401 || r.status === 403 || /API[ _]key/i.test(s)) throw err('key', 'キーが使えません');
        else if (r.status >= 500 || r.status === 408) last = err('busy', '混み合っています（' + r.status + '）');
        else throw err('bad', '受け付けられませんでした（' + r.status + '）');
      } catch (e) {
        if (isCancel()) throw err('cancel', 'cancel');
        if (e.code && e.code !== 'busy') throw e;
        last = e.code ? e : err('net', '通信できませんでした');
      } finally { clearInterval(wd); }
      log(`Gemini やり直し ${n + 1}回目 ${last.message}`);
      for (const t = Date.now(); n < 4 && Date.now() - t < wait * 1000;) { if (isCancel()) throw err('cancel', 'cancel'); await sleep(300); }
    }
    throw last;
  };
  // キーが使えるかを、録音を送らずに確かめる
  const checkKey = async (key) => {
    let r;
    try { r = await fetch(API + 'models/' + MODEL, { headers: { 'x-goog-api-key': key } }); }
    catch (e) { throw err('net', '通信できませんでした'); }
    if (!r.ok) throw err(r.status === 404 ? 'bad' : 'key', r.status === 404 ? 'このキーでは文字おこし専用モデルを使えません' : 'キーが使えません');
  };

  // ---------- 合わせる（時刻は録音の始めからの秒） ----------
  const overlap = (a, b) => Math.max(0, Math.min(a.e, b.e) - Math.max(a.s, b.s));
  // 言葉の並びを、同じ人が続けて話した所ごとにまとめる（bySentence：文の終わりでも分ける）
  const toTurns = (words, bySentence) => {
    const out = [];
    for (const w of words) {
      const p = out[out.length - 1];
      if (p && p.k === w.k && !(w.s - p.e > 1.5) && !(bySentence && /[。？！?!]\s*$/.test(p.t))) { p.t += w.t; if (w.e > p.e) p.e = w.e; } else out.push({ ...w });
    }
    return out;
  };
  // 長い区切りどうしを、重なった2分の話し方で見比べ、録音全体で同じ人に同じ番号を付ける。
  // who：話した人の調べ直し。前後のわかっている所と見比べて番号を付け、わからなかった所だけに使う
  const linkSpeakers = (blocks, who = []) => {
    const line = [];
    let count = 0, prev = null;
    blocks.forEach((b, i) => {
      const turns = toTurns(b.words).filter((t) => t.e > t.s), map = {};
      if (prev) {
        const pairs = {};
        for (const t of turns) for (const p of prev.turns) { const v = overlap(t, p); if (v > 0) pairs[t.k + '\t' + p.g] = (pairs[t.k + '\t' + p.g] || 0) + v; }
        const used = new Set();
        Object.entries(pairs).sort((x, y) => y[1] - x[1]).forEach(([k, v]) => {
          const [a, g] = k.split('\t');
          if (v >= 0.8 && map[a] == null && !used.has(g)) { map[a] = +g; used.add(g); }
        });
      }
      for (const t of turns) { if (map[t.k] == null) map[t.k] = count++; t.g = map[t.k]; }
      // 重なった所は、真ん中までを前の区切り、その先を後の区切りから取る
      const from = prev ? (b.s + prev.e) / 2 : -Infinity, next = blocks[i + 1], to = next ? (next.s + b.e) / 2 : Infinity;
      for (const t of turns) { const m = (t.s + t.e) / 2; if (m >= from && m < to) line.push(t); }
      prev = { turns, e: b.e };
    });
    for (const b of who) {
      const turns = toTurns(b.words).filter((t) => t.e > t.s), pairs = {}, len = {}, map = {}, used = new Set();
      for (const t of turns) {
        len[t.k] = (len[t.k] || 0) + t.e - t.s;
        for (const p of line) { const v = overlap(t, p); if (v > 0) pairs[t.k + '\t' + p.g] = (pairs[t.k + '\t' + p.g] || 0) + v; }
      }
      Object.entries(pairs).sort((x, y) => y[1] - x[1]).forEach(([k, v]) => {
        const [a, g] = k.split('\t');
        if (v >= 0.8 && map[a] == null && !used.has(g)) { map[a] = +g; used.add(g); }
      });
      const add = [];
      for (const t of turns) {
        // 前後にいない人は新しい番号にする。ごく短い声だけの人は、わからないままにする
        if (map[t.k] == null) { if (len[t.k] < 3) continue; map[t.k] = count++; }
        if (line.reduce((s, p) => s + overlap(t, p), 0) < 0.2 * (t.e - t.s)) add.push({ ...t, g: map[t.k] });
      }
      line.push(...add);
    }
    return line.sort((x, y) => x.s - y.s);
  };
  const plain = (s) => s.replace(/[\s、。？！?!…「」〔〕]/g, '');
  // 2文字ずつの組が、b の中にどれだけあるか（同じ言葉を二度書かないため）
  const alike = (a, b) => {
    a = plain(a); b = plain(b);
    if (a.length < 2) return b.includes(a) ? 1 : 0;
    let c = 0;
    for (let i = 0; i + 2 <= a.length; i++) if (b.includes(a.slice(i, i + 2))) c++;
    return c / (a.length - 1);
  };
  // pieces：短い区切り {s,e,words}（失敗した所は words が null）、blocks：長い区切り {s,e,words}、
  // local：端末の中で文字にした分 {s,e,t}。返すのは {s,e,t,g,fill}（g は人の番号、わからなければ -1。fill は端末の文字で補った所）
  // again：抜けた所の聞き直し {s,e,from,to,words}（from〜to が抜けた所）、who：話した人の調べ直し {s,e,words}
  const merge = ({ pieces, blocks, local, again = [], who = [] }) => {
    const some = (list) => list.filter((b) => b.words && b.words.length);
    const line = linkSpeakers(some(blocks), some(who).sort((x, y) => x.s - y.s));
    const out = [];
    const put = (p) => {
      // 短い区切りでは、短いあいづちの前後で人を取り違えやすいので、文ごとに長い区切りの結果と見比べる
      const turns = toTurns(p.words, true), votes = {};
      const vote = (t) => { const v = {}; for (const x of line) { const o = overlap(t, x); if (o > 0) v[x.g] = (v[x.g] || 0) + o; } return v; };
      const top = (v) => Object.entries(v).sort((x, y) => y[1] - x[1])[0];
      const each = turns.map(vote);
      turns.forEach((t, i) => { const m = (votes[t.k] ||= {}); for (const g in each[i]) m[g] = (m[g] || 0) + each[i][g]; });
      turns.forEach((t, i) => {
        // その話の時間の6割以上が1人と重なればその人、そうでなければ、同じ番号の話をまとめて多数決にする
        const a = top(each[i]), b = top(votes[t.k]);
        const g = a && a[1] >= 0.6 * (t.e - t.s) ? +a[0] : b && b[1] >= 0.3 ? +b[0] : -1;
        out.push({ s: Number.isFinite(t.s) ? t.s : p.s, e: Number.isFinite(t.e) ? t.e : p.e, t: t.t, g });
      });
    };
    some(pieces).forEach(put);
    // 聞き直した分は、抜けていた所の言葉だけを使う（前後に付けた音の言葉は、もう文字になっている）
    const had = out.slice();
    for (const p of some(again)) {
      const words = p.words.filter((w) => {
        if (!Number.isFinite(w.s) || !Number.isFinite(w.e)) return alike(w.t, had.filter((x) => x.e > p.s - 6 && x.s < p.e + 6).map((x) => x.t).join('')) < 0.4;
        const m = (w.s + w.e) / 2;
        return m >= p.from - 0.5 && m <= p.to + 0.5 && !had.some((x) => m > x.s && m < x.e);
      });
      const near = had.filter((x) => x.e > p.s - 3 && x.s < p.e + 3).map((x) => x.t).join('');
      const fresh = toTurns(words, true).filter((t) => plain(t.t).length < 4 || alike(t.t, near) < 0.6);
      if (fresh.length) put({ ...p, words: fresh });
    }
    out.sort((x, y) => x.s - y.s);
    // Gemini が文字にしなかった所を、端末の文字で補う
    const fills = [];
    for (const u of local || []) {
      if (plain(u.t).length < 4) continue; // 「はい」などの短い言葉は、物音の聞き違いが多いので補わない
      const failed = pieces.some((p) => !p.words && (u.s + u.e) / 2 >= p.s && (u.s + u.e) / 2 < p.e);
      let cover = 0, near = '';
      for (const x of out) { cover += overlap(u, { s: x.s - 0.3, e: x.e + 0.3 }); if (x.e > u.s - 6 && x.s < u.e + 6) near += x.t; }
      if (failed || (cover < 0.3 * (u.e - u.s) && alike(u.t, near) < 0.4)) fills.push({ s: u.s, e: u.e, t: u.t, g: -1, fill: true, failed, known: line.some((x) => overlap(u, x) > 0.3) });
    }
    return out.concat(fills).sort((x, y) => x.s - y.s);
  };
  // 合わせた結果から、送り直す所を決める（単位は秒。len：録音の長さ）。
  // again：端末の文字で補った所を25秒まで、who：話した人がわからない所を前後45秒を付けて5分まで
  const planExtra = (lines, len) => {
    const again = [], who = [], runs = [];
    let sum = 0, c = null;
    for (const x of lines.filter((l) => l.fill)) {
      if (c && x.s - c.to <= AGAIN.gap && x.e - c.from <= AGAIN.max) c.to = Math.max(c.to, x.e);
      else again.push(c = { from: x.s, to: x.e });
    }
    for (const x of again) { x.s = Math.max(0, x.from - AGAIN.pad); x.e = Math.min(len, x.to + AGAIN.pad); }
    for (const x of lines.filter((l) => (l.fill ? !l.known : l.g < 0))) {
      const p = runs[runs.length - 1];
      if (p && x.s - p.e <= WHO.gap) { p.e = Math.max(p.e, x.e); p.n += x.e - x.s; } else runs.push({ s: x.s, e: x.e, n: x.e - x.s });
    }
    for (const x of runs.filter((r) => r.n >= WHO.min)) {
      const s = Math.max(0, x.s - WHO.pad), e = Math.min(len, x.e + WHO.pad), p = who[who.length - 1];
      if (p && s <= p.e && e - p.s <= WHO.max) { p.e = Math.max(p.e, e); continue; }
      for (let a = s; ; a += WHO.hop) { const b = Math.min(e, a + WHO.max); who.push({ s: a, e: b }); if (b >= e) break; }
    }
    // 無料枠を使いすぎないよう、合わせた長さに上限を付ける
    const within = (list, max) => { sum = 0; return list.filter((x) => (sum += x.e - x.s) <= max); };
    return { again: within(again, AGAIN.total), who: within(who, WHO.total) };
  };

  root.GeminiASR = { MODEL, PIECE_MAX, leveler, wavUlaw, base64, planBlocks, planPieces, transcribe, checkKey, parse, toTurns, linkSpeakers, merge, planExtra };
})(typeof self !== 'undefined' ? self : globalThis);
