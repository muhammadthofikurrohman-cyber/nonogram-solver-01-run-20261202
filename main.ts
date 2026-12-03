// Nonogram solver: exact DP line propagation + loopy belief propagation +
// decimation search with failed-literal probing. Work-budgeted (line-DP calls),
// deterministic. Own implementation.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function makeSolver(p, budget) {
  const W = p.width, H = p.height, N = W * H;
  const maxL = Math.max(W, H);
  let work = 0;
  const empB = new Int32Array(maxL + 1), filB = new Int32Array(maxL + 1);
  const fwdB = new Uint8Array(90 * 90), bwdB = new Uint8Array(90 * 90);
  const fwdC = new Float64Array(90 * 90), bwdC = new Float64Array(90 * 90);
  const wf = new Float64Array(maxL), we = new Float64Array(maxL);
  const zc = new Int32Array(maxL + 1), lp = new Float64Array(maxL + 1);
  const fillCnt = new Float64Array(maxL + 1);
  const fillProb = new Float64Array(maxL);
  const rowBuf = new Int8Array(maxL), rowOut = new Int8Array(maxL);
  const canEbuf = new Uint8Array(maxL), fmbuf = new Int32Array(maxL + 1);
  const colBuf = new Int8Array(maxL), colOut = new Int8Array(maxL);
  const wbuf = new Float64Array(maxL);
  const rowL = new Float64Array(N), colL = new Float64Array(N);
  const belief = new Float64Array(N);
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const sig = x => 1 / (1 + Math.exp(-clamp(x, -30, 30)));
  const logit = x => { const c = clamp(x, 1e-9, 1 - 1e-9); return Math.log(c / (1 - c)); };

  function solveLineB(buf, clue, out, L) {
    const k = clue.length;
    for (let i = 0; i < L; i++) { empB[i + 1] = empB[i] + (buf[i] === 2 ? 1 : 0); filB[i + 1] = filB[i] + (buf[i] === 1 ? 1 : 0); }
    const noE = (a, b) => empB[b] - empB[a] === 0, noF = (a, b) => filB[b] - filB[a] === 0;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwdB[i] = noF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) fwdB[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      for (let i = 1; i <= L; i++) {
        let ok = (buf[i - 1] !== 1 && fwdB[j * W1 + i - 1]) ? 1 : 0;
        const s = i - len;
        if (!ok && s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwdB[s] ? 1 : 0;
          else ok = (s >= 1 && buf[s - 1] !== 1 && fwdB[(j - 1) * W1 + s - 1]) ? 1 : 0;
        }
        fwdB[j * W1 + i] = ok;
      }
    }
    if (!fwdB[k * W1 + L]) return false;
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwdB[k * W2 + i] = noF(i, L) ? 1 : 0;
    for (let j = 0; j < k; j++) bwdB[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      for (let i = L - 1; i >= 0; i--) {
        let ok = (buf[i] !== 1 && bwdB[j * W2 + i + 1]) ? 1 : 0;
        const e = i + len;
        if (!ok && e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwdB[k * W2 + e] ? 1 : 0;
          else ok = (e < L && buf[e] !== 1 && bwdB[(j + 1) * W2 + e + 1]) ? 1 : 0;
        }
        bwdB[j * W2 + i] = ok;
      }
    }
    const canE = canEbuf; canE.fill(0);
    for (let c = 0; c < L; c++) {
      if (buf[c] === 1) continue;
      for (let j = 0; j <= k; j++) if (fwdB[j * W1 + c] && bwdB[j * W2 + c + 1]) { canE[c] = 1; break; }
    }
    const fm = fmbuf; fm.fill(0);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noE(s, s + len)) continue;
        const left = j === 0 ? fwdB[s] : (s >= 1 && buf[s - 1] !== 1 && fwdB[j * W1 + s - 1]);
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwdB[k * W2 + e] : (e < L && buf[e] !== 1 && bwdB[(j + 1) * W2 + e + 1]);
        if (!right) continue;
        fm[s]++; fm[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fm[c];
      const f = run > 0, e = canE[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? 0 : (f ? 1 : 2);
    }
    return true;
  }

  function wlineDP(buf, clue, w, L) {
    const k = clue.length;
    for (let i = 0; i < L; i++) { wf[i] = buf[i] === 1 ? 1 : (buf[i] === 2 ? 0 : w[i]); we[i] = 1 - wf[i]; }
    zc[0] = 0; lp[0] = 0;
    for (let i = 0; i < L; i++) { zc[i + 1] = zc[i] + (wf[i] === 0 ? 1 : 0); lp[i + 1] = lp[i] + (wf[i] > 0 ? Math.log(wf[i]) : 0); }
    const bprod = (s, e) => (zc[e] - zc[s] > 0) ? 0 : Math.exp(lp[e] - lp[s]);
    const W1 = L + 1;
    fwdC[0] = 1;
    for (let i = 1; i <= L; i++) fwdC[i] = fwdC[i - 1] * we[i - 1];
    for (let j = 1; j <= k; j++) fwdC[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      for (let i = 1; i <= L; i++) {
        let v = fwdC[j * W1 + i - 1] * we[i - 1];
        const s = i - len;
        if (s >= 0) {
          let left = 0;
          if (j === 1) left = fwdC[s];
          else if (s >= 1) left = fwdC[(j - 1) * W1 + s - 1] * we[s - 1];
          v += left * bprod(s, i);
        }
        fwdC[j * W1 + i] = v;
      }
    }
    const total = fwdC[k * W1 + L];
    if (total === 0) return 0;
    const W2 = L + 2;
    bwdC[k * W2 + L] = 1;
    for (let i = L - 1; i >= 0; i--) bwdC[k * W2 + i] = bwdC[k * W2 + i + 1] * we[i];
    for (let j = 0; j < k; j++) bwdC[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      for (let i = L - 1; i >= 0; i--) {
        let v = bwdC[j * W2 + i + 1] * we[i];
        const e = i + len;
        if (e <= L) {
          let right = 0;
          if (j === k - 1) right = bwdC[k * W2 + e];
          else if (e < L) right = bwdC[(j + 1) * W2 + e + 1] * we[e];
          v += bprod(i, e) * right;
        }
        bwdC[j * W2 + i] = v;
      }
    }
    for (let i = 0; i <= L + 1; i++) fillCnt[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        let left = 0;
        if (j === 0) left = fwdC[s];
        else if (s >= 1) left = fwdC[j * W1 + s - 1] * we[s - 1];
        if (!left) continue;
        const e = s + len;
        let right = 0;
        if (j === k - 1) right = bwdC[k * W2 + e];
        else if (e < L) right = bwdC[(j + 1) * W2 + e + 1] * we[e];
        if (!right) continue;
        const prod = left * bprod(s, e) * right;
        fillCnt[s] += prod; fillCnt[e] -= prod;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) { run += fillCnt[c]; fillProb[c] = Math.min(1, Math.max(0, run / total)); }
    return total;
  }

  function verifyAll(g) {
    for (let y = 0; y < H; y++) {
      let run = 0, bi = 0;
      for (let x = 0; x < W; x++) {
        if (g[y * W + x] === 1) run++;
        else if (run > 0) { if (bi >= p.rows[y].length || p.rows[y][bi++] !== run) return false; run = 0; }
      }
      if (run > 0) { if (bi >= p.rows[y].length || p.rows[y][bi++] !== run) return false; }
      if (bi !== p.rows[y].length) return false;
    }
    for (let x = 0; x < W; x++) {
      let run = 0, bi = 0;
      for (let y = 0; y < H; y++) {
        if (g[y * W + x] === 1) run++;
        else if (run > 0) { if (bi >= p.cols[x].length || p.cols[x][bi++] !== run) return false; run = 0; }
      }
      if (run > 0) { if (bi >= p.cols[x].length || p.cols[x][bi++] !== run) return false; }
      if (bi !== p.cols[x].length) return false;
    }
    return true;
  }

  function propagate(g, rd, cd) {
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rd[y]) continue; rd[y] = 0;
        let unk = 0; for (let x = 0; x < W; x++) { rowBuf[x] = g[y * W + x]; if (!rowBuf[x]) unk++; }
        if (!unk) continue;
        work++;
        if (!solveLineB(rowBuf, p.rows[y], rowOut, W)) return 'contra';
        for (let x = 0; x < W; x++) if (rowOut[x] !== rowBuf[x]) { g[y * W + x] = rowOut[x]; cd[x] = 1; more = true; }
      }
      for (let x = 0; x < W; x++) {
        if (!cd[x]) continue; cd[x] = 0;
        let unk = 0; for (let y = 0; y < H; y++) { colBuf[y] = g[y * W + x]; if (!colBuf[y]) unk++; }
        if (!unk) continue;
        work++;
        if (!solveLineB(colBuf, p.cols[x], colOut, H)) return 'contra';
        for (let y = 0; y < H; y++) if (colOut[y] !== colBuf[y]) { g[y * W + x] = colOut[y]; rd[y] = 1; more = true; }
      }
    }
    for (let i = 0; i < N; i++) if (!g[i]) return 'stuck';
    return verifyAll(g) ? 'solved' : 'contra';
  }

  function runBP(g, maxIter) {
    for (let it = 0; it < maxIter; it++) {
      let maxD = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { rowBuf[x] = g[y * W + x]; wbuf[x] = clamp(sig(colL[y * W + x]), 0.02, 0.98); }
        const tot = wlineDP(rowBuf, p.rows[y], wbuf, W);
        work++;
        if (tot === 0) return false;
        for (let x = 0; x < W; x++) {
          if (g[y * W + x]) continue;
          const nl = logit(fillProb[x]) - colL[y * W + x];
          const d = Math.abs(nl - rowL[y * W + x]); if (d > maxD) maxD = d;
          rowL[y * W + x] = 0.5 * rowL[y * W + x] + 0.5 * nl;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { colBuf[y] = g[y * W + x]; wbuf[y] = clamp(sig(rowL[y * W + x]), 0.02, 0.98); }
        const tot = wlineDP(colBuf, p.cols[x], wbuf, H);
        work++;
        if (tot === 0) return false;
        for (let y = 0; y < H; y++) {
          if (g[y * W + x]) continue;
          const nl = logit(fillProb[y]) - rowL[y * W + x];
          const d = Math.abs(nl - colL[y * W + x]); if (d > maxD) maxD = d;
          colL[y * W + x] = 0.5 * colL[y * W + x] + 0.5 * nl;
        }
      }
      if (maxD < 0.001) break;
      if (work > budget) return false;
    }
    for (let i = 0; i < N; i++) belief[i] = g[i] === 1 ? 1 : (g[i] === 2 ? 0 : sig(rowL[i] + colL[i]));
    return true;
  }

  function probePass(g) {
    const rdF = new Uint8Array(H), cdF = new Uint8Array(W);
    for (let pass = 0; pass < 20; pass++) {
      rdF.fill(1); cdF.fill(1);
      const st0 = propagate(g, rdF, cdF);
      if (st0 === 'solved') return 'solved';
      if (st0 === 'contra') return 'contra';
      let moved = false;
      for (let cell = 0; cell < N; cell++) {
        if (g[cell]) continue;
        if (work > budget) return 'stuck';
        const gA = g.slice(); gA[cell] = 1;
        const rdA = new Uint8Array(H), cdA = new Uint8Array(W); rdA[(cell / W) | 0] = 1; cdA[cell % W] = 1;
        const sA = propagate(gA, rdA, cdA);
        if (sA === 'solved') { g.set(gA); return 'solved'; }
        const gB = g.slice(); gB[cell] = 2;
        const rdB = new Uint8Array(H), cdB = new Uint8Array(W); rdB[(cell / W) | 0] = 1; cdB[cell % W] = 1;
        const sB = propagate(gB, rdB, cdB);
        if (sB === 'solved') { g.set(gB); return 'solved'; }
        if (sA === 'contra' && sB === 'contra') return 'contra';
        if (sA === 'contra') { g.set(gB); moved = true; continue; }
        if (sB === 'contra') { g.set(gA); moved = true; continue; }
        let changed = false;
        for (let i = 0; i < N; i++) if (!g[i] && gA[i] && gA[i] === gB[i]) { g[i] = gA[i]; changed = true; }
        if (changed) moved = true;
      }
      if (!moved) return 'stuck';
    }
    return 'stuck';
  }

  function backtrack(stack, g, rd, cd) {
    while (stack.length) {
      const top = stack.pop();
      if (!top.triedFlip) {
        top.triedFlip = true;
        g.set(top.snap);
        g[top.cell] = top.val === 1 ? 2 : 1;
        rd.fill(0); cd.fill(0);
        rd[(top.cell / W) | 0] = 1; cd[top.cell % W] = 1;
        stack.push(top);
        return true;
      }
    }
    return false;
  }

  function solve() {
    work = 0;
    const g = new Int8Array(N);
    const stack = [];
    let bpFresh = false, fixesSinceBP = 0, bpRuns = 0, probes = 0, lastProbeUnk = 1e9;
    const rd = new Uint8Array(H).fill(1), cd = new Uint8Array(W).fill(1);
    let nodes = 0;
    const fallback = () => {
      const out = g.slice();
      for (let i = 0; i < N; i++) if (!out[i]) out[i] = belief[i] >= 0.5 ? 1 : 2;
      return out;
    };
    while (true) {
      nodes++;
      if (work > budget) return { grid: fallback(), solved: false, work, nodes, why: 'budget' };
      const st = propagate(g, rd, cd);
      if (st === 'contra') {
        if (!backtrack(stack, g, rd, cd)) return { grid: fallback(), solved: false, work, nodes, why: 'exhausted' };
        bpFresh = false;
        continue;
      }
      if (st === 'solved') return { grid: g, solved: true, work, nodes, why: 'solved' };
      {
        let unk = 0; for (let i = 0; i < N; i++) if (!g[i]) unk++;
        if (unk < 800 && probes < 6 && unk < lastProbeUnk - 50) {
          probes++; lastProbeUnk = unk;
          const pr = probePass(g);
          rd.fill(1); cd.fill(1);
          if (pr === 'solved') return { grid: g, solved: true, work, nodes, why: 'solved-probe' };
          if (pr === 'contra') {
            if (!backtrack(stack, g, rd, cd)) return { grid: fallback(), solved: false, work, nodes, why: 'probe-contra-exhausted' };
            bpFresh = false;
            continue;
          }
          continue;
        }
      }
      if (!bpFresh || fixesSinceBP > 200) {
        if (!runBP(g, bpRuns++ === 0 ? 80 : 12)) {
          if (!backtrack(stack, g, rd, cd)) return { grid: fallback(), solved: false, work, nodes, why: 'bp-contra-exhausted' };
          bpFresh = false;
          continue;
        }
        bpFresh = true; fixesSinceBP = 0;
      }
      let cell = -1, bestD = -1, val = 1;
      for (let i = 0; i < N; i++) {
        if (g[i]) continue;
        const d = Math.abs(belief[i] - 0.5);
        if (d > bestD) { bestD = d; cell = i; val = belief[i] >= 0.5 ? 1 : 2; }
      }
      if (cell < 0) return { grid: fallback(), solved: false, work, nodes, why: 'no-cell' };
      stack.push({ cell, val, snap: g.slice(), triedFlip: false });
      g[cell] = val;
      rd.fill(0); cd.fill(0);
      rd[(cell / W) | 0] = 1; cd[cell % W] = 1;
      fixesSinceBP++;
      if (work > budget) return { grid: fallback(), solved: false, work, nodes, why: 'budget' };
    }
  }
  return { solve };
}

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = l => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { width: w, height: h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

const ids = readdirSync(I).sort();
const puzzles = ids.map(id => ({ id, ...readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => (a.width * a.height) - (b.width * b.height));
let pool = 400000;
for (const p of puzzles) {
  try {
    const cap = Math.min(150000, Math.max(20000, p.width * p.height * 30));
    const budget = Math.max(5000, Math.min(cap, pool));
    const r = makeSolver(p, budget).solve();
    pool = Math.max(0, pool - r.work);
    const lines = [];
    for (let y = 0; y < p.height; y++) {
      let s = '';
      for (let x = 0; x < p.width; x++) s += r.grid[y * p.width + x] === 1 ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(O, p.id), { recursive: true });
    writeFileSync(join(O, p.id, 'solution.txt'), lines.join('\n') + '\n');
  } catch {
    const lines = Array.from({ length: p.height }, () => '.'.repeat(p.width));
    mkdirSync(join(O, p.id), { recursive: true });
    writeFileSync(join(O, p.id, 'solution.txt'), lines.join('\n') + '\n');
  }
}
