/*
 * clone.js - signal processing around the OpenVoice V2 tone converter.
 * Plain script: defines one global, `Clone` (also module.exports in node).
 * Everything works on mono Float32Array in the range -1..1.
 */
(function (root, factory) {
  var api = factory();
  if (typeof module === 'object' && module && module.exports) module.exports = api;
  root.Clone = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const SR = 22050;      // sample rate of the converter
  const N_FFT = 1024;
  const HOP = 256;
  const BINS = 513;
  const PAD = 384;       // (N_FFT - HOP) / 2
  const EMB = 256;

  const F0_MIN = 65;
  const F0_MAX = 400;

  // ------------------------------------------------------------ helpers

  function fail(code, message) {
    const e = new Error(message);
    e.code = code;
    return e;
  }

  function rmsOf(x) {
    let s = 0;
    for (let i = 0; i < x.length; i++) s += x[i] * x[i];
    return x.length ? Math.sqrt(s / x.length) : 0;
  }

  function percentile(arr, p) {
    if (!arr.length) return 0;
    const a = Float64Array.from(arr).sort();
    const pos = p * (a.length - 1);
    const i = Math.floor(pos);
    return i + 1 < a.length ? a[i] + (a[i + 1] - a[i]) * (pos - i) : a[i];
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function nextTick() {
    return new Promise(function (r) { setTimeout(r, 0); });
  }

  // ------------------------------------------------------------ resampling

  function gcd(a, b) {
    while (b) { const t = a % b; a = b; b = t; }
    return a;
  }

  function besselI0(x) {
    let sum = 1, term = 1;
    const q = x * x / 4;
    for (let k = 1; k < 60; k++) {
      term *= q / (k * k);
      sum += term;
      if (term < sum * 1e-12) break;
    }
    return sum;
  }

  const firCache = new Map();

  // One row of filter taps for every phase the rate ratio can produce.
  function polyphase(up, down, fc, zeros) {
    const key = up + '/' + down + '/' + fc + '/' + zeros;
    let f = firCache.get(key);
    if (f) return f;
    const half = zeros / (2 * fc);
    const side = Math.ceil(half);
    const taps = 2 * side;
    const table = new Float32Array(up * taps);
    const beta = 9;
    const norm = 1 / besselI0(beta);
    for (let p = 0; p < up; p++) {
      const frac = p / up;
      const row = new Float64Array(taps);
      let sum = 0;
      for (let k = 0; k < taps; k++) {
        const t = k - side + 1 - frac;
        const u = t / half;
        if (u <= -1 || u >= 1) continue;
        const a = 2 * Math.PI * fc * t;
        const v = (Math.abs(a) < 1e-9 ? 1 : Math.sin(a) / a) *
          besselI0(beta * Math.sqrt(1 - u * u)) * norm;
        row[k] = v;
        sum += v;
      }
      for (let k = 0; k < taps; k++) table[p * taps + k] = row[k] / sum;
    }
    f = { table: table, taps: taps, side: side };
    if (firCache.size > 12) firCache.clear();
    firCache.set(key, f);
    return f;
  }

  function resampleWith(x, srIn, srOut, cutHz, zeros) {
    const g = gcd(srIn, srOut);
    const up = srOut / g;
    const down = srIn / g;
    const f = polyphase(up, down, cutHz / srIn, zeros);
    const taps = f.taps, table = f.table;
    const n = x.length;
    const m = Math.round(n * srOut / srIn);
    const out = new Float32Array(m);
    const whole = Math.floor(down / up);
    const rest = down - whole * up;
    let base = 0, phase = 0;
    for (let i = 0; i < m; i++) {
      const start = base - f.side + 1;
      const from = start < 0 ? -start : 0;
      const to = start + taps > n ? n - start : taps;
      const r = phase * taps;
      let s = 0;
      for (let k = from; k < to; k++) s += x[start + k] * table[r + k];
      out[i] = s;
      base += whole;
      phase += rest;
      if (phase >= up) { phase -= up; base++; }
    }
    return out;
  }

  /** Windowed-sinc sample rate conversion. Output length = round(n * srOut / srIn). */
  function resample(x, srIn, srOut) {
    srIn = Math.round(srIn);
    srOut = Math.round(srOut);
    if (!(srIn > 0) || !(srOut > 0)) throw fail('BAD_RATE', 'Bad sample rate');
    if (srIn === srOut) return Float32Array.from(x);
    return resampleWith(x, srIn, srOut, 0.48 * Math.min(srIn, srOut), 48);
  }

  // ------------------------------------------------------------ spectrogram

  // Real FFT of size 1024 done as a complex FFT of size 512.
  const fft = (function () {
    const N = N_FFT, M = N / 2;
    const cos = new Float64Array(M), sin = new Float64Array(M);
    for (let i = 0; i < M; i++) {
      cos[i] = Math.cos(2 * Math.PI * i / N);
      sin[i] = Math.sin(2 * Math.PI * i / N);
    }
    const rev = new Uint16Array(M);
    for (let i = 0; i < M; i++) {
      let r = 0;
      for (let b = 1, v = i; b < M; b <<= 1, v >>= 1) r = (r << 1) | (v & 1);
      rev[i] = r;
    }
    const win = new Float64Array(N);
    for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N);
    return {
      N: N, M: M, cos: cos, sin: sin, rev: rev, win: win,
      re: new Float64Array(M), im: new Float64Array(M), frame: new Float64Array(N)
    };
  })();

  // Magnitudes of fft.frame (already windowed) into out[offset + k * stride].
  function magnitudes(out, offset, stride) {
    const M = fft.M, re = fft.re, im = fft.im, rev = fft.rev;
    const cos = fft.cos, sin = fft.sin, frame = fft.frame;
    for (let i = 0; i < M; i++) {
      const j = rev[i] * 2;
      re[i] = frame[j];
      im[i] = frame[j + 1];
    }
    for (let i = 0; i < M; i += 2) {
      const r = re[i + 1], q = im[i + 1];
      re[i + 1] = re[i] - r; im[i + 1] = im[i] - q;
      re[i] += r; im[i] += q;
    }
    for (let size = 4; size <= M; size <<= 1) {
      const h = size >> 1, step = fft.N / size;
      for (let k = 0, tw = 0; k < h; k++, tw += step) {
        const c = cos[tw], s = sin[tw];
        for (let a = k; a < M; a += size) {
          const b = a + h;
          const r = re[b] * c + im[b] * s;
          const q = im[b] * c - re[b] * s;
          re[b] = re[a] - r; im[b] = im[a] - q;
          re[a] += r; im[a] += q;
        }
      }
    }
    let v = re[0] + im[0];
    out[offset] = Math.sqrt(v * v + 1e-6);
    v = re[0] - im[0];
    out[offset + M * stride] = Math.sqrt(v * v + 1e-6);
    for (let k = 1; k < M; k++) {
      const j = M - k;
      const er = 0.5 * (re[k] + re[j]), ei = 0.5 * (im[k] - im[j]);
      const or = 0.5 * (im[k] + im[j]), oi = 0.5 * (re[j] - re[k]);
      const c = cos[k], s = sin[k];
      const xr = er + or * c + oi * s;
      const xi = ei + oi * c - or * s;
      out[offset + k * stride] = Math.sqrt(xr * xr + xi * xi + 1e-6);
    }
  }

  // Frames t0..t1-1 of the spectrogram of the whole signal x. A chunk made
  // this way is identical to the same columns of the full spectrogram.
  function specRange(x, t0, t1) {
    const n = x.length, T = t1 - t0;
    const data = new Float32Array(BINS * T);
    const frame = fft.frame, win = fft.win;
    for (let t = 0; t < T; t++) {
      const start = (t0 + t) * HOP - PAD;
      if (start >= 0 && start + N_FFT <= n) {
        for (let i = 0; i < N_FFT; i++) frame[i] = x[start + i] * win[i];
      } else {
        for (let i = 0; i < N_FFT; i++) {
          let j = start + i;
          if (j < 0) j = -j;
          if (j >= n) j = 2 * (n - 1) - j;
          frame[i] = x[j] * win[i];
        }
      }
      magnitudes(data, t, T);
    }
    return { data: data, T: T };
  }

  /** Linear magnitude spectrogram, dims [513, T], T = floor(n / 256). */
  function spec(x) {
    if (x.length <= PAD) throw fail('TOO_SHORT', 'Signal is too short for a spectrogram');
    return specRange(x, 0, Math.floor(x.length / HOP));
  }

  // ------------------------------------------------------------ pitch

  const TRACK_SR = 6000;
  const TRACK_STEP = 0.005;

  // Second-order Butterworth high-pass, in place: removes rumble and DC.
  function highpass(x, sr, hz) {
    const w = Math.tan(Math.PI * hz / sr);
    const n = 1 / (1 + Math.SQRT2 * w + w * w);
    const a1 = 2 * (w * w - 1) * n, a2 = (1 - Math.SQRT2 * w + w * w) * n;
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      const y = n * (v - 2 * x1 + x2) - a1 * y1 - a2 * y2;
      x2 = x1; x1 = v; y2 = y1; y1 = y;
      x[i] = y;
    }
    return x;
  }

  // Pitch track: normalised cross-correlation candidates for every 5 ms,
  // joined by a Viterbi search that makes octave jumps expensive.
  // Returns Float32Array of Hz, 0 = unvoiced; frame k is at k * 5 ms.
  function track(x, sr) {
    sr = Math.round(sr);
    const step = TRACK_STEP * TRACK_SR;
    const y = highpass(resampleWith(x, sr, TRACK_SR, Math.min(1000, 0.45 * sr), 8), TRACK_SR, 50);
    const n = y.length;
    const frames = Math.floor(n / step) + 1;
    const out = new Float32Array(frames);
    if (n < 300) return out;

    const minLag = Math.floor(TRACK_SR / F0_MAX);
    const maxLag = Math.ceil(TRACK_SR / F0_MIN);
    const W = 160;                                   // about 27 ms
    const energy = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) energy[i + 1] = energy[i] + y[i] * y[i];

    const level = new Float64Array(frames);
    for (let k = 0; k < frames; k++) {
      const c = k * step;
      const a = Math.max(0, c - W / 2), b = Math.min(n, c + W / 2);
      level[k] = b > a ? Math.sqrt((energy[b] - energy[a]) / (b - a)) : 0;
    }
    const ref = percentile(level, 0.95);
    if (ref < 1e-5) return out;

    const C = 7;                                     // 0 = unvoiced, then 6 pitches
    const candF = new Float64Array(frames * C);
    const candS = new Float64Array(frames * C).fill(-1e9);
    const r = new Float64Array(maxLag + 2);
    for (let k = 0; k < frames; k++) {
      const quiet = level[k] / ref;
      candS[k * C] = 0.5 + Math.max(0, 1 - quiet / 0.05);
      const c = k * step;
      if (quiet < 0.02) continue;
      for (let lag = minLag - 1; lag <= maxLag + 1; lag++) {
        const a = c - ((lag + W) >> 1);
        const b = a + lag;
        if (a < 0 || b + W > n) { r[lag] = 0; continue; }
        let s = 0;
        for (let i = 0; i < W; i++) s += y[a + i] * y[b + i];
        const e = (energy[a + W] - energy[a]) * (energy[b + W] - energy[b]);
        r[lag] = e > 0 ? s / Math.sqrt(e) : 0;
      }
      for (let lag = minLag; lag <= maxLag; lag++) {
        const p = r[lag];
        if (p < 0.3 || p < r[lag - 1] || p <= r[lag + 1]) continue;
        const q = r[lag - 1] - 2 * p + r[lag + 1];
        const d = q < 0 ? 0.5 * (r[lag - 1] - r[lag + 1]) / q : 0;
        const f = TRACK_SR / (lag + d);
        if (f < F0_MIN || f > F0_MAX) continue;
        const peak = Math.min(1, p - 0.25 * (r[lag - 1] - r[lag + 1]) * d);
        const score = peak + 0.03 * Math.log2(f / F0_MIN);
        let worst = 1;
        for (let j = 2; j < C; j++) if (candS[k * C + j] < candS[k * C + worst]) worst = j;
        if (score > candS[k * C + worst]) {
          candS[k * C + worst] = score;
          candF[k * C + worst] = f;
        }
      }
    }

    const back = new Uint8Array(frames * C);
    const lg = candF.map(function (f) { return f > 0 ? Math.log2(f) : 0; });
    let prev = new Float64Array(C), cur = new Float64Array(C);
    for (let j = 0; j < C; j++) prev[j] = candS[j];
    for (let k = 1; k < frames; k++) {
      for (let j = 0; j < C; j++) {
        const own = candS[k * C + j];
        if (own < -1e8) { cur[j] = -1e9; continue; }
        let best = -1e18, bi = 0;
        for (let i = 0; i < C; i++) {
          if (candS[(k - 1) * C + i] < -1e8) continue;
          let cost = 0;
          if ((i === 0) !== (j === 0)) cost = 0.25;
          else if (j !== 0) cost = 0.7 * Math.abs(lg[k * C + j] - lg[(k - 1) * C + i]);
          const v = prev[i] - cost;
          if (v > best) { best = v; bi = i; }
        }
        cur[j] = best + own;
        back[k * C + j] = bi;
      }
      const t = prev; prev = cur; cur = t;
    }
    let j = 0;
    for (let i = 1; i < C; i++) if (prev[i] > prev[j]) j = i;
    for (let k = frames - 1; k >= 0; k--) {
      out[k] = j ? candF[k * C + j] : 0;
      j = back[k * C + j];
    }
    return out;
  }

  function summary(f) {
    const voiced = f.filter(function (v) { return v > 0; });
    return {
      median: voiced.length ? percentile(voiced, 0.5) : 0,
      voicedRatio: f.length ? voiced.length / f.length : 0
    };
  }

  /** {median: Hz (0 when nothing is voiced), voicedRatio: voiced share of all frames}. */
  function f0(x, sr) {
    return summary(track(x, sr));
  }

  // ------------------------------------------------------------ pitch shift

  // Short windowed-sinc kernels for moving a grain by a fraction of a sample.
  const FD_TAPS = 16, FD_PHASES = 128;
  const fdTable = (function () {
    const t = new Float32Array((FD_PHASES + 1) * FD_TAPS);
    for (let p = 0; p <= FD_PHASES; p++) {
      let sum = 0;
      for (let k = 0; k < FD_TAPS; k++) {
        const d = k - (FD_TAPS / 2 - 1) - p / FD_PHASES;
        const u = d / (FD_TAPS / 2);
        const w = Math.abs(u) < 1 ? Math.pow(Math.cos(Math.PI * u / 2), 2) : 0;
        const v = (Math.abs(d) < 1e-9 ? 1 : Math.sin(Math.PI * d) / (Math.PI * d)) * w;
        t[p * FD_TAPS + k] = v;
        sum += v;
      }
      for (let k = 0; k < FD_TAPS; k++) t[p * FD_TAPS + k] /= sum;
    }
    return t;
  })();

  // Next pitch mark: the place about one period from `mark` whose surroundings
  // look most like those of `mark`. dir is +1 or -1.
  function nextMark(x, mark, period, dir) {
    const c = Math.round(mark), n = x.length;
    const h = Math.round(period / 2);
    const lo = Math.max(1, Math.floor(period * 0.8)), hi = Math.ceil(period * 1.2);
    const guess = mark + dir * period;
    const far = c + dir * (hi + 1);
    if (c - h < 0 || c + h >= n || far - h < 0 || far + h >= n) return guess;
    const r = new Float64Array(hi - lo + 3);
    let ea = 0;
    for (let i = -h; i <= h; i++) ea += x[c + i] * x[c + i];
    if (ea <= 0) return guess;
    let best = -1, bi = 0;
    for (let q = 0; q < r.length; q++) {
      const o = c + dir * (lo - 1 + q);
      let s = 0, eb = 0;
      for (let i = -h; i <= h; i++) { const b = x[o + i]; s += x[c + i] * b; eb += b * b; }
      r[q] = eb > 0 ? s / Math.sqrt(ea * eb) : 0;
      if (q > 0 && q < r.length - 1) {
        const v = r[q] - 0.1 * Math.abs(lo - 1 + q - period) / period;
        if (v > best) { best = v; bi = q; }
      }
    }
    if (best < 0.2) return guess;
    const a = r[bi - 1], b = r[bi], d = r[bi + 1];
    const curve = a - 2 * b + d;
    const off = curve < 0 ? clamp(0.5 * (a - d) / curve, -0.5, 0.5) : 0;
    return mark + dir * (lo - 1 + bi + off);
  }

  // Smoothed local energy over about `len` samples (box filter).
  function boxEnergy(x, len) {
    const n = x.length, out = new Float64Array(n), h = len >> 1;
    let s = 0;
    for (let i = 0; i < Math.min(h, n); i++) s += x[i] * x[i];
    for (let i = 0; i < n; i++) {
      if (i + h < n) s += x[i + h] * x[i + h];
      if (i - h - 1 >= 0) s -= x[i - h - 1] * x[i - h - 1];
      out[i] = Math.max(0, s);
    }
    return out;
  }

  /**
   * TD-PSOLA pitch change; the length is unchanged and so are the formants.
   * Unvoiced parts are copied sample for sample.
   */
  function pitchShift(x, sr, ratio) {
    ratio = clamp(ratio, 0.6, 1.6);
    if (!(ratio > 0) || Math.abs(ratio - 1) < 0.005 || x.length < sr * 0.06) return Float32Array.from(x);
    const f = track(x, sr);
    const n = x.length;
    const wet = new Float32Array(n);
    const dry = new Float32Array(n).fill(1);
    const step = TRACK_STEP * sr;
    const energy = boxEnergy(x, Math.round(sr * 0.0015));

    for (let k = 0; k < f.length; k++) {
      if (!f[k]) continue;
      const k0 = k;
      while (k + 1 < f.length && f[k + 1]) k++;
      shiftRegion(k0, k);
    }

    function shiftRegion(k0, k1) {
      const periodAt = function (t) {
        const p = clamp(t / step, k0, k1);
        const i = Math.floor(p);
        const a = f[i], b = i < k1 ? f[i + 1] : a;
        return sr / (a + (b - a) * (p - i));
      };
      const from = Math.max(0, Math.floor((k0 - 0.5) * step));
      const to = Math.min(n - 1, Math.ceil((k1 + 0.5) * step));

      // Pitch marks, grown both ways from the loudest pulse of the region.
      let anchor = from;
      for (let i = from; i <= to; i++) if (energy[i] > energy[anchor]) anchor = i;
      const marks = [anchor];
      for (let m = anchor; ;) {
        m = nextMark(x, m, periodAt(m), -1);
        if (m < from) break;
        marks.push(m);
      }
      marks.reverse();
      for (let m = anchor; ;) {
        m = nextMark(x, m, periodAt(m), 1);
        if (m > to) break;
        marks.push(m);
      }
      // New pulse i sits where the original has done i / ratio periods. The region
      // must end on an original mark so that the join is in phase: take the late
      // pulse that falls closest to one and stretch the rest by the small remainder.
      const periods = marks.length - 1;
      const total = Math.floor(periods * ratio + 0.5);
      if (periods < 4 || total < 4) return;
      let endMark = periods, count = total, bestCost = Infinity;
      for (let i = total; i >= Math.max(4, total - 3); i--) {
        const at = i / ratio, near = Math.min(periods, Math.round(at));
        const cost = Math.abs(at - near) + 0.12 * (periods - near);
        if (cost < bestCost) { bestCost = cost; endMark = near; count = i; }
      }
      // Lightly smoothed mark times, so that placement errors do not roughen the voice.
      let even = marks.slice(0, endMark + 1);
      for (let pass = 0; pass < 2; pass++) {
        even = even.map(function (v, k, a) {
          return k && k < endMark ? (a[k - 1] + 2 * v + a[k + 1]) / 4 : v;
        });
      }
      const syn = [];
      for (let i = 0; i <= count; i++) {
        const at = i * endMark / count, k = Math.min(endMark - 1, Math.floor(at));
        syn.push(even[k] + (even[k + 1] - even[k]) * (at - k));
      }
      const first = marks[0], last = marks[endMark];

      let m = 0;
      for (let i = 0; i < syn.length; i++) {
        const s = syn[i];
        while (m + 1 < marks.length && Math.abs(marks[m + 1] - s) <= Math.abs(marks[m] - s)) m++;
        const T = periodAt(marks[m]);
        const left = i ? Math.min(T, s - first) : T;
        const right = i < syn.length - 1 ? Math.min(T, last - s) : T;
        addGrain(marks[m], s, left, right);
      }
      fade(first, periodAt(first), -1);
      fade(last, periodAt(last), 1);
      const a = Math.max(0, Math.ceil(first)), b = Math.min(n - 1, Math.floor(last));
      for (let i = a; i <= b; i++) dry[i] = 0;
    }

    function addGrain(from, to, left, right) {
      const shift = from - to;                       // read position - write position
      let whole = Math.floor(shift);
      let phase = Math.round((shift - whole) * FD_PHASES);
      if (phase === FD_PHASES) { phase = 0; whole++; }
      const row = phase * FD_TAPS, lead = FD_TAPS / 2 - 1;
      const a = Math.max(0, Math.ceil(to - left)), b = Math.min(n - 1, Math.floor(to + right));
      for (let i = a; i <= b; i++) {
        const d = i - to;
        const w = 0.5 + 0.5 * Math.cos(Math.PI * (d < 0 ? d / left : d / right));
        const p = i + whole;
        let v = 0;
        if (phase === 0) v = p >= 0 && p < n ? x[p] : 0;
        else {
          for (let k = 0; k < FD_TAPS; k++) {
            const q = p + k - lead;
            if (q >= 0 && q < n) v += x[q] * fdTable[row + k];
          }
        }
        wet[i] += w * v;
      }
    }

    // Original signal fades out/in as the complement of the outermost grains.
    function fade(mark, T, dir) {
      const a = Math.max(0, Math.ceil(dir < 0 ? mark - T : mark));
      const b = Math.min(n - 1, Math.floor(dir < 0 ? mark : mark + T));
      for (let i = a; i <= b; i++) {
        dry[i] *= 0.5 - 0.5 * Math.cos(Math.PI * (i - mark) / T);
      }
    }

    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = dry[i] === 1 ? x[i] + wet[i] : wet[i] + dry[i] * x[i];

    // Pulses placed closer or wider change the level: restore the local loudness.
    const len = Math.round(sr * 0.03);
    const ex = boxEnergy(x, len), ey = boxEnergy(out, len);
    const eps = 1e-9 * len;
    for (let i = 0; i < n; i++) {
      out[i] *= clamp(Math.sqrt((ex[i] + eps) / (ey[i] + eps)), 0.5, 2);
    }
    return out;
  }

  // ------------------------------------------------------------ speech activity

  // Speech segments [{from, to}] in 10 ms frames, plus levels in dBFS.
  function activity(x, sr) {
    const hop = Math.round(sr * 0.01);
    const y = highpass(Float32Array.from(x), sr, 80);
    const count = Math.floor(y.length / hop);
    const db = new Float64Array(count);
    for (let k = 0; k < count; k++) {
      const a = Math.max(0, k * hop - (hop >> 1)), b = Math.min(y.length, a + 2 * hop);
      let s = 0;
      for (let i = a; i < b; i++) s += y[i] * y[i];
      db[k] = 10 * Math.log10(s / (b - a) + 1e-10);
    }
    const noise = percentile(db, 0.05);
    const speech = percentile(db, 0.95);
    const range = speech - noise;
    const segs = [];
    if (count && speech > -65) {
      const thr = Math.min(speech - 6, Math.max(noise + 0.3 * range, speech - 35));
      const f = track(x, sr);
      let from = -1, lastOn = -1, voiced = 0;
      const close = function () {
        if (from >= 0 && voiced >= 6) segs.push({ from: from, to: lastOn + 1 });
        from = -1; voiced = 0;
      };
      for (let k = 0; k < count; k++) {
        if (db[k] < thr) continue;
        if (from >= 0 && k - lastOn > 30) close();
        if (from < 0) from = k;
        lastOn = k;
        if (f[2 * k] > 0) voiced++;
        if (f[2 * k + 1] > 0) voiced++;
      }
      close();
    }
    return { hop: hop, count: count, db: db, segs: segs, noise: noise, speech: speech };
  }

  /**
   * Reference recording only: cuts silence at both ends and shortens inner
   * pauses to 0.35 s. Returns the input copied when no speech is found.
   */
  function trim(x, sr) {
    return trimBy(x, sr, activity(x, sr));
  }

  function trimBy(x, sr, act) {
    if (!act.segs.length) return Float32Array.from(x);
    const before = Math.round(0.08 * sr), after = Math.round(0.15 * sr);
    const pause = Math.round(0.35 * sr), xf = Math.round(0.01 * sr);
    const parts = [];
    for (const s of act.segs) {
      const a = s.from * act.hop, b = Math.min(x.length, s.to * act.hop);
      const prev = parts[parts.length - 1];
      if (prev && a - prev.end <= pause) prev.end = b;       // short pause: keep as is
      else parts.push({ start: a, end: b });
    }
    // Half of a shortened pause comes from each side; xf samples overlap in the join.
    const half = Math.ceil((pause + xf) / 2);
    let total = 0;
    parts.forEach(function (p, i) {
      p.a = i ? p.start - half : Math.max(0, p.start - before);
      p.b = i < parts.length - 1 ? p.end + half : Math.min(x.length, p.end + after);
      if (p.a < 0) p.a = 0;
      total += p.b - p.a - (i ? xf : 0);
    });
    const out = new Float32Array(total);
    let pos = 0;
    parts.forEach(function (p, i) {
      if (i) pos -= xf;
      for (let j = p.a; j < p.b; j++, pos++) {
        const d = j - p.a, e = p.b - 1 - j;
        let w = 1;
        if (i && d < xf) w = (d + 0.5) / xf;
        else if (i < parts.length - 1 && e < xf) w = (e + 0.5) / xf;
        out[pos] += w * x[j];
      }
    });
    return out;
  }

  /**
   * {seconds, speechSeconds, clipped: boolean, noiseDb: background level in
   *  dBFS, tooQuiet: boolean} plus speechDb and snrDb.
   */
  function quality(x, sr) {
    const act = activity(x, sr);
    let frames = 0;
    const loud = [];
    const inside = new Uint8Array(act.count);
    for (const s of act.segs) {
      frames += s.to - s.from;
      for (let k = s.from; k < s.to; k++) { inside[k] = 1; loud.push(act.db[k]); }
    }
    let peak = 0;
    for (let i = 0; i < x.length; i++) { const v = Math.abs(x[i]); if (v > peak) peak = v; }
    // Clipping: flat tops, i.e. runs of 3+ samples stuck near the highest level.
    let flat = 0, run = 0;
    if (peak > 0.5) {
      const top = Math.max(peak * 0.99, 0.5);
      for (let i = 0; i < x.length; i++) {
        if (Math.abs(x[i]) >= top) { if (++run === 3) flat += 3; else if (run > 3) flat++; } else run = 0;
      }
    }
    // Background: the pauses when there are enough of them, else the quietest frames.
    const gaps = [];
    for (let k = 3; k < act.count - 3; k++) if (!inside[k - 3] && !inside[k] && !inside[k + 3]) gaps.push(act.db[k]);
    const noiseDb = act.segs.length && gaps.length >= 20 ? percentile(gaps, 0.5) : act.noise;
    const speechDb = loud.length ? percentile(loud, 0.75) : act.speech;
    return {
      seconds: x.length / sr,
      speechSeconds: frames * act.hop / sr,
      clipped: flat > Math.max(8, x.length * 2e-5),
      noiseDb: noiseDb,
      tooQuiet: speechDb < -38,
      speechDb: speechDb,
      snrDb: speechDb - noiseDb
    };
  }

  // ------------------------------------------------------------ loudness

  /**
   * Scale to an RMS level. Peaks above `peak` are held down by a smooth
   * look-ahead limiter; the gain is never so high that it must take off over 6 dB.
   */
  function normalize(x, targetRms, peak) {
    if (targetRms === undefined) targetRms = 0.1;
    if (peak === undefined) peak = 0.95;
    const n = x.length, out = new Float32Array(n);
    const level = rmsOf(x);
    if (!(level > 1e-7)) { out.set(x); return out; }
    let top = 0;
    for (let i = 0; i < n; i++) { const v = Math.abs(x[i]); if (v > top) top = v; }
    let gain = Math.min(targetRms / level, 2 * peak / top);
    for (let pass = 0; ; pass++) {
      for (let i = 0; i < n; i++) out[i] = x[i] * gain;
      if (top * gain <= peak) return out;
      limit(out, peak);
      // The limiter takes some level away: aim a little higher and repeat.
      const more = Math.min(targetRms / rmsOf(out), 2 * peak / (top * gain));
      if (pass === 3 || more < 1.005) return out;
      gain *= more;
    }
  }

  function limit(out, peak) {
    const n = out.length;
    // Gain needed by each sample, spread over +-w by a sliding minimum, then averaged.
    const w = 128, size = 2 * w + 1;
    const queue = new Int32Array(n + 1);
    const low = new Float32Array(n);
    const need = new Float32Array(n);
    for (let i = 0; i < n; i++) { const v = Math.abs(out[i]); need[i] = v > peak ? peak / v : 1; }
    let head = 0, tail = 0;
    for (let i = 0; i < n + w; i++) {
      if (i < n) {
        while (tail > head && need[queue[tail - 1]] >= need[i]) tail--;
        queue[tail++] = i;
      }
      if (i >= w) {
        while (queue[head] < i - 2 * w) head++;
        low[i - w] = need[queue[head]];
      }
    }
    let sum = 0;
    const at = function (i) { return i < 0 || i >= n ? 1 : low[i]; };
    for (let i = -w; i <= w; i++) sum += at(i);
    for (let i = 0; i < n; i++) {
      out[i] = clamp(out[i] * sum / size, -peak, peak);
      sum += at(i + w + 1) - at(i - w);
    }
  }

  // ------------------------------------------------------------ models

  // Average embedding of a 22050 Hz signal, in equal pieces of at most 15 s.
  async function averageEmbedding(x, runEnc, tick) {
    const T = Math.floor(x.length / HOP);
    const pieces = Math.max(1, Math.ceil(T * HOP / (15 * SR)));
    const sum = new Float64Array(EMB);
    for (let i = 0; i < pieces; i++) {
      const a = Math.round(T * i / pieces), b = Math.round(T * (i + 1) / pieces);
      const s = specRange(x, a, b);
      const e = await runEnc(s.data, s.T);
      if (!e || e.length !== EMB) throw fail('BAD_MODEL', 'Speaker encoder returned a wrong size');
      for (let k = 0; k < EMB; k++) {
        if (!isFinite(e[k])) throw fail('BAD_MODEL', 'Speaker encoder returned invalid numbers');
        sum[k] += e[k];
      }
      if (tick) tick((i + 1) / pieces);
      await nextTick();
    }
    return Float32Array.from(sum, function (v) { return v / pieces; });
  }

  /** Voice of a reference recording: {emb: Float32Array(256), f0: Hz}. */
  async function embed(x, sr, runEnc) {
    const act = activity(x, sr);
    let frames = 0;
    for (const s of act.segs) frames += s.to - s.from;
    if (frames < 50) throw fail('NO_SPEECH', 'No speech found in the recording');
    let y = resample(trimBy(x, sr, act), sr, SR);
    if (y.length > 60 * SR) y = y.subarray(0, 60 * SR);
    await nextTick();
    const pitch = f0(y, SR).median;
    const emb = await averageEmbedding(y, runEnc);
    return { emb: emb, f0: pitch };
  }

  // Chunk borders in frames: about 6 s apart, at the quietest place nearby.
  function cutPoints(x, T) {
    const sec = SR / HOP;
    const db = new Float64Array(T);
    for (let t = 0; t < T; t++) {
      // 70 ms of signal centred on the frame border t * HOP
      const a = Math.max(0, t * HOP - 3 * HOP), b = Math.min(x.length, t * HOP + 3 * HOP);
      let s = 0;
      for (let i = a; i < b; i++) s += x[i] * x[i];
      db[t] = Math.max(-70, 10 * Math.log10(s / (b - a) + 1e-10));
    }
    const cuts = [0];
    let at = 0;
    while (T - at > 7.5 * sec) {
      const lo = at + Math.round(4.5 * sec);
      const hi = Math.min(at + Math.round(7.5 * sec), T - Math.round(1.5 * sec));
      let best = lo, bv = Infinity;
      for (let t = lo; t <= hi; t++) {
        const v = db[t] + 3 * Math.abs(t - at - 6 * sec) / sec;
        if (v < bv) { bv = v; best = t; }
      }
      cuts.push(best);
      at = best;
    }
    cuts.push(T);
    return cuts;
  }

  /**
   * Convert source speech to the target voice. Returns Float32Array at 22050 Hz
   * with exactly round(x.length * 22050 / sr) samples.
   */
  async function convert(o) {
    const runEnc = o.runEnc, runVc = o.runVc;
    const report = function (p) { if (o.onProgress) o.onProgress(clamp(p, 0, 1)); };
    if (!o.target || o.target.length !== EMB) throw fail('BAD_TARGET', 'Target embedding must have 256 values');
    report(0);
    const src = resample(o.x, o.sr, SR);
    const n = src.length;
    const loudness = rmsOf(src);
    if (loudness < 1e-5) { report(1); return new Float32Array(n); }
    await nextTick();

    const pitch = f0(src, SR).median;
    const ratio = pitch > 0 && o.targetF0 > 0 ? clamp(o.targetF0 / pitch, 0.6, 1.6) : 1;
    await nextTick();
    const shifted = pitchShift(src, SR, ratio);

    // Whole frames, and enough of them for the model on very short input.
    const T = Math.max(8, Math.ceil(n / HOP));
    const y = new Float32Array(T * HOP);
    y.set(shifted);
    report(0.03);
    await nextTick();

    let voice = trim(y, SR);
    if (voice.length < 8 * HOP) voice = y;
    if (voice.length > 30 * SR) voice = voice.subarray(0, 30 * SR);
    const srcEmb = await averageEmbedding(voice, runEnc, function (p) { report(0.03 + 0.07 * p); });

    const ctx = Math.round(0.25 * SR / HOP);         // context frames on each side
    const xf = 2 * HOP;                              // half length of a crossfade, 23 ms
    const cuts = cutPoints(y, T);
    const out = new Float32Array(T * HOP);
    let tail = null;                                 // previous chunk around the join
    for (let c = 0; c + 1 < cuts.length; c++) {
      const a = cuts[c], b = cuts[c + 1];
      const t0 = Math.max(0, a - ctx), t1 = Math.min(T, b + ctx);
      const s = specRange(y, t0, t1);
      const w = await runVc(s.data, s.T, srcEmb, o.target);
      if (!w || w.length !== s.T * HOP) throw fail('BAD_MODEL', 'Converter returned a wrong length');
      const base = t0 * HOP;
      for (let i = 0; i < w.length; i++) {
        if (!isFinite(w[i])) throw fail('BAD_MODEL', 'Converter returned invalid numbers');
      }
      const from = tail ? a * HOP + xf : 0;
      const to = b < T ? b * HOP - xf : T * HOP;
      out.set(w.subarray(from - base, to - base), from);
      if (tail) join(out, a * HOP - xf, tail, w.subarray(a * HOP - xf - base, a * HOP + xf - base));
      tail = b < T ? w.slice(b * HOP - xf - base, b * HOP + xf - base) : null;
      report(0.1 + 0.89 * b / T);
      await nextTick();
    }
    const done = normalize(out.subarray(0, n), loudness, 0.98);
    report(1);
    return done;
  }

  // Crossfade that keeps the level whether or not the two sides are in phase.
  function join(out, at, p, q) {
    let pp = 0, qq = 0, pq = 0;
    for (let i = 0; i < p.length; i++) { pp += p[i] * p[i]; qq += q[i] * q[i]; pq += p[i] * q[i]; }
    const r = pp > 0 && qq > 0 ? clamp(pq / Math.sqrt(pp * qq), 0, 1) : 1;
    for (let i = 0; i < p.length; i++) {
      const b = 0.5 - 0.5 * Math.cos(Math.PI * (i + 0.5) / p.length), a = 1 - b;
      const g = 1 / Math.sqrt(a * a + b * b + 2 * a * b * r);
      out[at + i] = g * (a * p[i] + b * q[i]);
    }
  }

  return {
    SR: SR, HOP: HOP,
    resample: resample, spec: spec, f0: f0, pitchShift: pitchShift,
    trim: trim, quality: quality, normalize: normalize,
    convert: convert, embed: embed
  };
});
