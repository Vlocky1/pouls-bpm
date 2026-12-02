/*
 * bpm-core.js — moteur de détection de tempo (sans dépendance).
 * 1. OnsetDetector : flux spectral (FFT 1024, hop 256) -> enveloppe d'attaques (~187 images/s à 48 kHz)
 * 2. TempoEstimator : autocorrélation de l'enveloppe + filtre en peigne (4 harmoniques)
 *    + recherche fine au 0,05 BPM + interpolation parabolique + estimation de la phase du temps.
 * 3. TapTempo : régression linéaire des instants de tap (plus précis qu'une moyenne d'intervalles).
 * Utilisable dans le navigateur (window.BPMCore) et sous Node (module.exports).
 */
(function (root) {
  'use strict';

  // ---------- FFT radix-2 ----------
  function FFT(n) {
    this.n = n;
    this.rev = new Uint32Array(n);
    var bits = Math.log2(n);
    for (var i = 0; i < n; i++) {
      var r = 0, x = i;
      for (var b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
      this.rev[i] = r;
    }
    this.cos = new Float32Array(n / 2);
    this.sin = new Float32Array(n / 2);
    for (var k = 0; k < n / 2; k++) {
      this.cos[k] = Math.cos(-2 * Math.PI * k / n);
      this.sin[k] = Math.sin(-2 * Math.PI * k / n);
    }
  }
  FFT.prototype.transform = function (re, im) {
    var n = this.n, rev = this.rev, i, j, t;
    for (i = 0; i < n; i++) {
      j = rev[i];
      if (j > i) { t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (var size = 2; size <= n; size <<= 1) {
      var half = size >> 1, step = n / size;
      for (i = 0; i < n; i += size) {
        for (j = 0; j < half; j++) {
          var k = j * step, wr = this.cos[k], wi = this.sin[k];
          var a = i + j, b2 = a + half;
          var tr = re[b2] * wr - im[b2] * wi;
          var ti = re[b2] * wi + im[b2] * wr;
          re[b2] = re[a] - tr; im[b2] = im[a] - ti;
          re[a] += tr; im[a] += ti;
        }
      }
    }
  };

  // ---------- Détection d'attaques ----------
  function OnsetDetector(sampleRate, opts) {
    opts = opts || {};
    this.sampleRate = sampleRate;
    this.N = opts.fftSize || 1024;
    this.hop = opts.hop || 256;
    this.frameRate = sampleRate / this.hop;
    this.fft = new FFT(this.N);
    this.win = new Float32Array(this.N);
    for (var i = 0; i < this.N; i++) this.win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (this.N - 1));
    this.re = new Float32Array(this.N);
    this.im = new Float32Array(this.N);
    this.maxBin = Math.min(this.N / 2, Math.round(12000 / sampleRate * this.N));
    this.prev = new Float32Array(this.maxBin);
    this.pending = new Float32Array(this.N * 8);
    this.len = 0;
    this.level = 0; // RMS lissé pour le vumètre
  }
  // Ajoute des échantillons ; appelle onFrame(flux) pour chaque image produite.
  OnsetDetector.prototype.process = function (samples, onFrame) {
    var need = this.len + samples.length;
    if (need > this.pending.length) {
      var bigger = new Float32Array(Math.max(need, this.pending.length * 2));
      bigger.set(this.pending.subarray(0, this.len));
      this.pending = bigger;
    }
    this.pending.set(samples, this.len);
    this.len = need;
    var off = 0, N = this.N, re = this.re, im = this.im;
    while (this.len - off >= N) {
      var sq = 0;
      for (var i = 0; i < N; i++) {
        var s = this.pending[off + i];
        re[i] = s * this.win[i]; im[i] = 0;
        if (i >= N - this.hop) sq += s * s;
      }
      this.level = this.level * 0.9 + Math.sqrt(sq / this.hop) * 0.1;
      this.fft.transform(re, im);
      var flux = 0;
      for (var k = 1; k < this.maxBin; k++) {
        var m = Math.log(1 + 1000 * Math.sqrt(re[k] * re[k] + im[k] * im[k]));
        var d = m - this.prev[k];
        if (d > 0) flux += d;
        this.prev[k] = m;
      }
      onFrame(flux);
      off += this.hop;
    }
    if (off > 0) {
      this.pending.copyWithin(0, off, this.len);
      this.len -= off;
    }
  };

  // ---------- Estimation du tempo ----------
  function TempoEstimator(frameRate, opts) {
    opts = opts || {};
    this.fr = frameRate;
    this.cap = Math.round((opts.maxSeconds || 20) * frameRate);
    this.buf = new Float32Array(this.cap);
    this.count = 0; // images reçues au total
  }
  TempoEstimator.prototype.push = function (v) {
    this.buf[this.count % this.cap] = v;
    this.count++;
  };
  TempoEstimator.prototype.reset = function () { this.count = 0; };
  TempoEstimator.prototype.seconds = function () { return Math.min(this.count, this.cap) / this.fr; };
  // Renvoie les n dernières valeurs, dans l'ordre chronologique.
  TempoEstimator.prototype.recent = function (n) {
    n = Math.min(n, this.count, this.cap);
    var out = new Float32Array(n), start = this.count - n;
    for (var i = 0; i < n; i++) out[i] = this.buf[(start + i) % this.cap];
    return out;
  };

  function interp(a, x) {
    var i = Math.floor(x), f = x - i;
    if (i + 1 >= a.length) return a[a.length - 1];
    return a[i] * (1 - f) + a[i + 1] * f;
  }

  /*
   * opts: { minBpm, maxBpm, prior (bool), minSeconds }
   * -> { bpm, confidence (0..1), beatAgoSec, frames } ou null
   */
  TempoEstimator.prototype.estimate = function (opts) {
    var fr = this.fr, minBpm = opts.minBpm, maxBpm = opts.maxBpm;
    var n = Math.min(this.count, this.cap);
    if (n < (opts.minSeconds || 3) * fr) return null;
    var x = this.recent(n);

    // Retrait de la moyenne locale (fenêtre ~1 s) puis redressement mono-alternance
    var w = Math.round(fr * 0.5), cs = new Float64Array(n + 1), i;
    for (i = 0; i < n; i++) cs[i + 1] = cs[i] + x[i];
    var y = new Float32Array(n), mean = 0;
    for (i = 0; i < n; i++) {
      var a = Math.max(0, i - w), b = Math.min(n, i + w + 1);
      var v = x[i] - (cs[b] - cs[a]) / (b - a);
      y[i] = v > 0 ? v : 0;
      mean += y[i];
    }
    mean /= n;
    var energy = 0;
    for (i = 0; i < n; i++) { y[i] -= mean; energy += y[i] * y[i]; }
    if (energy < 1e-9) return null;

    var lagMax = 60 * fr / minBpm;
    var maxLagEff = Math.floor(n * 0.5);
    var K = Math.max(1, Math.min(4, Math.floor(maxLagEff / lagMax)));
    var L = Math.min(maxLagEff, Math.ceil(K * lagMax) + 2);

    // Autocorrélation non biaisée, normalisée
    var acf = new Float32Array(L + 1);
    for (var lag = 0; lag <= L; lag++) {
      var s = 0;
      for (i = lag; i < n; i++) s += y[i] * y[i - lag];
      acf[lag] = s / (n - lag);
    }
    var a0 = acf[0] || 1;
    for (lag = 0; lag <= L; lag++) acf[lag] /= a0;

    // Filtre en peigne sur une grille fine de BPM
    var step = 0.05, nb = Math.floor((maxBpm - minBpm) / step) + 1;
    var scores = new Float32Array(nb), best = -1, bestScore = -Infinity, sum = 0, sum2 = 0;
    for (var j = 0; j < nb; j++) {
      var bpm = minBpm + j * step, lagF = 60 * fr / bpm, sc = 0;
      for (var k = 1; k <= K; k++) sc += interp(acf, k * lagF);
      sc /= K;
      if (opts.prior) {
        var o = Math.log2(bpm / 120);
        sc = sc - 0.08 * o * o; // léger biais vers ~120 pour lever l'ambiguïté d'octave
      }
      scores[j] = sc; sum += sc; sum2 += sc * sc;
      if (sc > bestScore) { bestScore = sc; best = j; }
    }
    var refined = best;
    if (best > 0 && best < nb - 1) {
      var s0 = scores[best - 1], s1 = scores[best], s2 = scores[best + 1];
      var den = s0 - 2 * s1 + s2;
      if (den < 0) refined = best + 0.5 * (s0 - s2) / den;
    }
    var bpmOut = minBpm + refined * step;

    // Affinage : localise chaque pic d'autocorrélation près de k·P (interp. parabolique)
    // puis régression des positions -> période sous-image, beaucoup plus précise.
    var acfAt = function (lg) {
      var s = 0;
      for (var q = lg; q < n; q++) s += y[q] * y[q - lg];
      return s / (n - lg);
    };
    var P0 = 60 * fr / bpmOut, skk = 0, skp = 0, used = 0;
    for (var kk = 1; kk * P0 + 3 < n * 0.6; kk++) {
      var c = Math.round(kk * P0), bl = c, bv = -Infinity, vals = {};
      for (var d = -3; d <= 3; d++) { vals[c + d] = acfAt(c + d); if (vals[c + d] > bv) { bv = vals[c + d]; bl = c + d; } }
      if (bl === c - 3 || bl === c + 3) continue;
      var v0 = vals[bl - 1], v1 = vals[bl], v2 = vals[bl + 1], dn = v0 - 2 * v1 + v2;
      if (!(dn < 0) || v1 <= 0) continue;
      var pk = bl + 0.5 * (v0 - v2) / dn;
      skk += kk * kk; skp += kk * pk; used++;
    }
    if (used >= 2) {
      var Pf = skp / skk, bf = 60 * fr / Pf;
      if (Math.abs(bf - bpmOut) < 1.5) bpmOut = bf;
    }

    var mu = sum / nb, sd = Math.sqrt(Math.max(1e-12, sum2 / nb - mu * mu));
    var z = (bestScore - mu) / sd;
    var confidence = Math.max(0, Math.min(1, (z - 1.5) / 3)) * Math.max(0, Math.min(1, bestScore * 4));

    // Phase : où tombait le dernier temps ?
    var P = 60 * fr / bpmOut, seg = Math.min(n, Math.round(fr * 8)), bestO = 0, bestPh = -Infinity;
    for (var off = 0; off < Math.floor(P); off++) {
      var ph = 0;
      for (var t = n - 1 - off; t >= n - seg; t -= P) {
        var ti = Math.round(t);
        ph += y[ti] + 0.5 * ((ti > 0 ? y[ti - 1] : 0) + (ti < n - 1 ? y[ti + 1] : 0));
      }
      if (ph > bestPh) { bestPh = ph; bestO = off; }
    }

    return { bpm: bpmOut, confidence: confidence, beatAgoSec: bestO / fr, frames: n };
  };

  // ---------- Tap tempo ----------
  function TapTempo(opts) {
    opts = opts || {};
    this.timeout = opts.timeout || 2500;
    this.maxTaps = opts.maxTaps || 64;
    this.taps = [];
  }
  TapTempo.prototype.reset = function () { this.taps = []; };
  // t en millisecondes. Renvoie le résultat courant.
  TapTempo.prototype.tap = function (t) {
    var taps = this.taps, last = taps[taps.length - 1];
    if (last !== undefined) {
      var dt = t - last;
      if (dt > this.timeout || dt < 150) { if (dt > this.timeout) taps.length = 0; else return this.result(); }
      else {
        var cur = this.result();
        if (cur && Math.abs(dt - cur.periodMs) / cur.periodMs > 0.4) taps.length = 0;
      }
    }
    taps.push(t);
    if (taps.length > this.maxTaps) taps.shift();
    return this.result();
  };
  TapTempo.prototype.result = function () {
    var taps = this.taps, n = taps.length;
    if (n < 2) return null;
    var ib = (n - 1) / 2, tb = 0, i;
    for (i = 0; i < n; i++) tb += taps[i];
    tb /= n;
    var sxx = 0, sxy = 0;
    for (i = 0; i < n; i++) { sxx += (i - ib) * (i - ib); sxy += (i - ib) * (taps[i] - tb); }
    var slope = sxy / sxx, icpt = tb - slope * ib;
    var err = null;
    if (n >= 3) {
      var ss = 0;
      for (i = 0; i < n; i++) { var r = taps[i] - (icpt + slope * i); ss += r * r; }
      var se = Math.sqrt(ss / (n - 2)) / Math.sqrt(sxx);
      err = 60000 * se / (slope * slope);
    }
    return { bpm: 60000 / slope, periodMs: slope, errBpm: err, count: n, lastBeat: icpt + slope * (n - 1) };
  };

  var api = { FFT: FFT, OnsetDetector: OnsetDetector, TempoEstimator: TempoEstimator, TapTempo: TapTempo };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.BPMCore = api;
})(typeof self !== 'undefined' ? self : this);
