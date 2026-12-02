// Nonogram solver v2 (make.fun nonogram-solver-01-run-20261202)
// v2 adds a belief-propagation (BP) decimation phase for puzzles with area > 1600:
// BP messages between row/column line factors are iterated (weighted line DP), and the
// most confident cells are clamped in batches of 50 (8 BP iterations per round) until at
// most 700 cells remain free. On the tested sets those clamps were error-free, and the
// exact DFS+probing of v1 then finishes the remaining core easily. If BP contradicts
// itself during decimation its clamps are discarded entirely and the puzzle falls back
// to the plain v1 path; if the BP-seeded DFS exhausts (proving the clamps inconsistent)
// it also falls back. All BP work is bounded by fixed counters, never the clock.
// Own implementation:
//  - Line analysis by forward/backward DP over a compact (block, run) automaton,
//    producing per-cell support counts (waysEmpty / waysFilled, Float64 capped at 1e15).
//  - Queue-based propagation: only lines dirtied by an assignment are re-analysed;
//    a value with zero support is ruled out.
//  - Complete depth-first backtracking on top of propagation. The branch cell is the
//    unknown cell whose combined row/column support probability is most skewed;
//    the more likely value is tried first.
//  - Deterministic: all budgets are work counters (line analyses), never the clock.
//    A wall-clock check exists only as a last-resort safety valve and is set so the
//    work budgets bind first in normal operation.
// Input/output contract follows the kit starter: MAKEFUN_INPUT_DIR/<id>/puzzle.txt,
// MAKEFUN_OUTPUT_DIR/<id>/solution.txt with '#' and '.'.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const CAP = 1e15;

const DEBUG = !!process.env.NONO_DEBUG;

// ---------- line automaton + DP analysis ----------
// State: (j, r) — j blocks completed; r = current run length inside block j (r = 0 means in a gap).
// Compact state list per clue. trans[s][0] = next state on EMPTY, trans[s][1] = on FILLED (-1 = dead).
function buildLine(clue, len) {
  const k = clue.length;
  const stJ = [];
  const stR = [];
  const idOf = new Map();
  const addState = (j, r) => {
    const key = j * 1024 + r;
    let id = idOf.get(key);
    if (id === undefined) {
      id = stJ.length;
      idOf.set(key, id);
      stJ.push(j);
      stR.push(r);
    }
    return id;
  };
  for (let j = 0; j <= k; j++) addState(j, 0);
  for (let j = 0; j < k; j++) for (let r = 1; r <= clue[j]; r++) addState(j, r);
  const S = stJ.length;
  const trans = new Int32Array(S * 2).fill(-1);
  const accept = new Uint8Array(S);
  for (let s = 0; s < S; s++) {
    const j = stJ[s];
    const r = stR[s];
    // on EMPTY
    if (r > 0) {
      if (r === clue[j]) trans[s * 2 + 0] = idOf.get((j + 1) * 1024 + 0);
    } else {
      trans[s * 2 + 0] = s; // gap state (j,0) stays
    }
    // on FILLED
    if (r > 0) {
      if (r + 1 <= clue[j]) trans[s * 2 + 1] = idOf.get(j * 1024 + (r + 1));
    } else if (j < k) {
      trans[s * 2 + 1] = idOf.get(j * 1024 + 1);
    }
    if ((j === k && r === 0) || (k > 0 && j === k - 1 && r === clue[j])) accept[s] = 1;
  }
  return {
    clue,
    len,
    S,
    trans,
    accept,
    start: idOf.get(0),
    F: new Float64Array((len + 1) * S),
    B: new Float64Array((len + 1) * S),
  };
}

// Analyse one line (cells: Int8Array of UNKNOWN/FILLED/EMPTY, length = line.len).
// Fills waysE / waysF with capped support counts. Returns false on contradiction.
function analyzeLine(line, cells, waysE, waysF) {
  const L = line.len;
  const S = line.S;
  const trans = line.trans;
  const F = line.F;
  const B = line.B;
  F.fill(0);
  B.fill(0);
  F[line.start] = 1;
  for (let x = 0; x < L; x++) {
    const cell = cells[x];
    const base = x * S;
    const nbase = (x + 1) * S;
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f === 0) continue;
      if (cell !== FILLED) {
        const ns = trans[s * 2 + 0];
        if (ns >= 0) {
          const v = F[nbase + ns] + f;
          F[nbase + ns] = v > CAP ? CAP : v;
        }
      }
      if (cell !== EMPTY) {
        const ns = trans[s * 2 + 1];
        if (ns >= 0) {
          const v = F[nbase + ns] + f;
          F[nbase + ns] = v > CAP ? CAP : v;
        }
      }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (line.accept[s]) total += F[L * S + s];
  if (total === 0) return false;
  for (let s = 0; s < S; s++) if (line.accept[s]) B[L * S + s] = 1;
  for (let x = L - 1; x >= 0; x--) {
    const cell = cells[x];
    const base = x * S;
    const nbase = (x + 1) * S;
    for (let s = 0; s < S; s++) {
      let sum = 0;
      if (cell !== FILLED) {
        const ns = trans[s * 2 + 0];
        if (ns >= 0) sum += B[nbase + ns];
      }
      if (cell !== EMPTY) {
        const ns = trans[s * 2 + 1];
        if (ns >= 0) sum += B[nbase + ns];
      }
      B[base + s] = sum > CAP ? CAP : sum;
    }
  }
  waysE.fill(0);
  waysF.fill(0);
  for (let x = 0; x < L; x++) {
    const base = x * S;
    const nbase = (x + 1) * S;
    let wE = 0;
    let wF = 0;
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f === 0) continue;
      const nsE = trans[s * 2 + 0];
      if (nsE >= 0) {
        const b = B[nbase + nsE];
        if (b > 0) wE += f * b;
      }
      const nsF = trans[s * 2 + 1];
      if (nsF >= 0) {
        const b = B[nbase + nsF];
        if (b > 0) wF += f * b;
      }
    }
    waysE[x] = wE > CAP ? CAP : wE;
    waysF[x] = wF > CAP ? CAP : wF;
  }
  return true;
}


// ---------- belief propagation (decimation) ----------
// Weighted line DP: given per-cell fill probabilities (from the opposite factor),
// compute the posterior fill probability of every cell of the line.
// Uses line.F / line.B as scratch. Returns false on contradiction.
function linePosterior(line, pF, out) {
  const L = line.len;
  const S = line.S;
  const trans = line.trans;
  const F = line.F;
  const B = line.B;
  F.fill(0);
  B.fill(0);
  F[line.start] = 1;
  for (let x = 0; x < L; x++) {
    const base = x * S;
    const nb = (x + 1) * S;
    const wE = 1 - pF[x];
    const wF = pF[x];
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f === 0) continue;
      const nsE = trans[s * 2 + 0];
      if (nsE >= 0 && wE > 0) { const v = F[nb + nsE] + f * wE; F[nb + nsE] = v > CAP ? CAP : v; }
      const nsF = trans[s * 2 + 1];
      if (nsF >= 0 && wF > 0) { const v = F[nb + nsF] + f * wF; F[nb + nsF] = v > CAP ? CAP : v; }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (line.accept[s]) total += F[L * S + s];
  if (total === 0) return false;
  for (let s = 0; s < S; s++) if (line.accept[s]) B[L * S + s] = 1;
  for (let x = L - 1; x >= 0; x--) {
    const base = x * S;
    const nb = (x + 1) * S;
    for (let s = 0; s < S; s++) {
      let sum = 0;
      const nsE = trans[s * 2 + 0];
      if (nsE >= 0) sum += B[nb + nsE] * (1 - pF[x]);
      const nsF = trans[s * 2 + 1];
      if (nsF >= 0) sum += B[nb + nsF] * pF[x];
      B[base + s] = sum > CAP ? CAP : sum;
    }
  }
  for (let x = 0; x < L; x++) {
    const base = x * S;
    const nb = (x + 1) * S;
    let wE = 0;
    let wF = 0;
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f === 0) continue;
      const nsE = trans[s * 2 + 0];
      if (nsE >= 0) { const b = B[nb + nsE]; if (b > 0) wE += f * b; }
      const nsF = trans[s * 2 + 1];
      if (nsF >= 0) { const b = B[nb + nsF]; if (b > 0) wF += f * b; }
    }
    const tot = wE * (1 - pF[x]) + wF * pF[x];
    out[x] = tot > 0 ? (wF * pF[x]) / tot : 0.5;
  }
  return true;
}

const BP_ITERS = 8;
const BP_BATCH = 50;
const BP_STOP_FREE = 700;
const BP_MAX_ROUNDS = 110;
const BP_MAX_WORK = 160000; // line-posterior calls
const BP_DAMP = 0.5;

// Run BP decimation on a puzzle. Returns { grid, free, contradicted, work } where grid
// holds clamped cells as FILLED/EMPTY and UNKNOWN elsewhere.
function bpDecimate(puzzle, deadlineMs, stopFree, seedGrid) {
  const W = puzzle.w;
  const H = puzzle.h;
  const rowLines = puzzle.rows.map((c) => buildLine(c, W));
  const colLines = puzzle.cols.map((c) => buildLine(c, H));
  const mR = new Float64Array(W * H);
  const mC = new Float64Array(W * H);
  const fix = new Int8Array(W * H).fill(-1);
  if (seedGrid) for (let i = 0; i < W * H; i++) fix[i] = seedGrid[i] === FILLED ? 1 : seedGrid[i] === EMPTY ? 0 : -1;
  const sig = (z) => 1 / (1 + Math.exp(-z));
  const clampN = (v, a, b) => (v < a ? a : v > b ? b : v);
  const bufR = new Float64Array(W);
  const postR = new Float64Array(W);
  const bufC = new Float64Array(H);
  const postC = new Float64Array(H);
  let work = 0;
  let free = 0;
  for (let i = 0; i < W * H; i++) if (fix[i] < 0) free++;
  const result = (contradicted) => {
    const grid = new Int8Array(W * H);
    for (let i = 0; i < W * H; i++) grid[i] = fix[i] === 1 ? FILLED : fix[i] === 0 ? EMPTY : UNKNOWN;
    return { grid, free, contradicted, work };
  };
  for (let round = 0; round < BP_MAX_ROUNDS; round++) {
    if (free <= stopFree) break;
    if (work >= BP_MAX_WORK) break;
    if (Date.now() > deadlineMs) break;
    // fresh messages each round, seeded with the clamped cells
    mR.fill(0);
    mC.fill(0);
    for (let i = 0; i < W * H; i++) if (fix[i] >= 0) mR[i] = fix[i] ? 25 : -25;
    let ok = true;
    for (let it = 0; it < BP_ITERS && ok; it++) {
      for (let y = 0; y < H && ok; y++) {
        for (let x = 0; x < W; x++) { bufR[x] = sig(mC[y * W + x]); if (fix[y * W + x] >= 0) bufR[x] = fix[y * W + x]; }
        work++;
        if (!linePosterior(rowLines[y], bufR, postR)) { ok = false; break; }
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          const post = clampN(postR[x], 1e-9, 1 - 1e-9);
          const inp = clampN(bufR[x], 1e-9, 1 - 1e-9);
          const ext = Math.log(post / (1 - post)) - Math.log(inp / (1 - inp));
          mR[idx] = clampN(mR[idx] + BP_DAMP * (clampN(ext, -20, 20) - mR[idx]), -25, 25);
        }
      }
      for (let x = 0; x < W && ok; x++) {
        for (let y = 0; y < H; y++) { bufC[y] = sig(mR[y * W + x]); if (fix[y * W + x] >= 0) bufC[y] = fix[y * W + x]; }
        work++;
        if (!linePosterior(colLines[x], bufC, postC)) { ok = false; break; }
        for (let y = 0; y < H; y++) {
          const idx = y * W + x;
          const post = clampN(postC[y], 1e-9, 1 - 1e-9);
          const inp = clampN(bufC[y], 1e-9, 1 - 1e-9);
          const ext = Math.log(post / (1 - post)) - Math.log(inp / (1 - inp));
          mC[idx] = clampN(mC[idx] + BP_DAMP * (clampN(ext, -20, 20) - mC[idx]), -25, 25);
        }
      }
    }
    if (!ok) return result(true);
    // clamp the BATCH most confident free cells
    const scored = [];
    for (let i = 0; i < W * H; i++) if (fix[i] < 0) scored.push(i);
    scored.sort((a, b) => Math.abs(mR[b] + mC[b]) - Math.abs(mR[a] + mC[a]));
    const take = scored.slice(0, Math.min(BP_BATCH, scored.length));
    if (take.length === 0) break;
    if (Math.abs(mR[take[0]] + mC[take[0]]) < 3) break; // nothing confident left
    for (const i of take) fix[i] = mR[i] + mC[i] > 0 ? 1 : 0;
    free -= take.length;
  }
  return result(false);
}

// ---------- per-puzzle solver ----------
class Solver {
  constructor(puzzle, budget) {
    this.W = puzzle.w;
    this.H = puzzle.h;
    this.rowLines = puzzle.rows.map((c) => buildLine(c, this.W));
    this.colLines = puzzle.cols.map((c) => buildLine(c, this.H));
    this.rowWaysE = this.rowLines.map(() => new Float64Array(this.W));
    this.rowWaysF = this.rowLines.map(() => new Float64Array(this.W));
    this.colWaysE = this.colLines.map(() => new Float64Array(this.H));
    this.colWaysF = this.colLines.map(() => new Float64Array(this.H));
    this.buf = new Int8Array(Math.max(this.W, this.H));
    this.budget = budget; // in line analyses
    this.analyzes = 0;
    this.nodes = 0;
    this.aborted = false;
    this.deadline = Infinity; // wall-clock safety valve only
    this.lastAssigned = 0; // cells assigned by the most recent propagate() call
    // Cached branch heuristic per cell, refreshed whenever its row/column is analysed.
    this.cellConf = new Float64Array(this.W * this.H).fill(-1);
    this.cellPref = new Uint8Array(this.W * this.H);
  }

  refreshCellConf(idx) {
    const { W } = this;
    const x = idx % W;
    const y = (idx / W) | 0;
    const rE = this.rowWaysE[y][x];
    const rF = this.rowWaysF[y][x];
    const cE = this.colWaysE[x][y];
    const cF = this.colWaysF[x][y];
    if (rE + rF === 0 || cE + cF === 0) {
      this.cellConf[idx] = -1;
      return;
    }
    const pr = rF / (rE + rF);
    const pc = cF / (cE + cF);
    const or_ = pr >= 1 ? 1e12 : pr <= 0 ? 1e-12 : pr / (1 - pr);
    const oc = pc >= 1 ? 1e12 : pc <= 0 ? 1e-12 : pc / (1 - pc);
    const o = or_ * oc;
    const p = o / (1 + o);
    this.cellConf[idx] = p >= 0.5 ? p : 1 - p;
    this.cellPref[idx] = p >= 0.5 ? FILLED : EMPTY;
  }

  // Propagate on `grid` in place. dirtyR / dirtyC are Uint8Array flags of lines to (re)analyse first.
  // Returns 'contradiction' | 'solved' | 'stuck'.
  propagate(grid, dirtyR, dirtyC) {
    const { W, H } = this;
    this.lastAssigned = 0;
    const inR = new Uint8Array(H);
    const inC = new Uint8Array(W);
    const qR = [];
    const qC = [];
    for (let y = 0; y < H; y++) if (dirtyR[y]) { qR.push(y); inR[y] = 1; }
    for (let x = 0; x < W; x++) if (dirtyC[x]) { qC.push(x); inC[x] = 1; }
    const buf = this.buf;
    while (qR.length > 0 || qC.length > 0) {
      while (qR.length > 0) {
        const y = qR.pop();
        inR[y] = 0;
        if (this.analyzes >= this.budget) { this.aborted = true; return 'stuck'; }
        this.analyzes++;
        for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
        const waysE = this.rowWaysE[y];
        const waysF = this.rowWaysF[y];
        if (!analyzeLine(this.rowLines[y], buf.subarray(0, W), waysE, waysF)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (buf[x] === UNKNOWN) {
            let v = UNKNOWN;
            if (waysF[x] === 0 && waysE[x] > 0) v = EMPTY;
            else if (waysE[x] === 0 && waysF[x] > 0) v = FILLED;
            if (v !== UNKNOWN) {
              grid[y * W + x] = v;
              this.lastAssigned++;
              if (!inC[x]) { qC.push(x); inC[x] = 1; }
            } else {
              this.refreshCellConf(y * W + x);
            }
          }
        }
      }
      while (qC.length > 0) {
        const x = qC.pop();
        inC[x] = 0;
        if (this.analyzes >= this.budget) { this.aborted = true; return 'stuck'; }
        this.analyzes++;
        for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
        const waysE = this.colWaysE[x];
        const waysF = this.colWaysF[x];
        if (!analyzeLine(this.colLines[x], buf.subarray(0, H), waysE, waysF)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (buf[y] === UNKNOWN) {
            let v = UNKNOWN;
            if (waysF[y] === 0 && waysE[y] > 0) v = EMPTY;
            else if (waysE[y] === 0 && waysF[y] > 0) v = FILLED;
            if (v !== UNKNOWN) {
              grid[y * W + x] = v;
              this.lastAssigned++;
              if (!inR[y]) { qR.push(y); inR[y] = 1; }
            } else {
              this.refreshCellConf(y * W + x);
            }
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  chooseCell(grid) {
    let best = -1;
    let bestConf = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const c = this.cellConf[i];
      if (c > bestConf) {
        bestConf = c;
        best = i;
      }
    }
    if (best < 0) {
      // No cached heuristic (should not happen after a full propagation): take the first unknown.
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) { best = i; break; }
      return { cell: best, val: FILLED };
    }
    return { cell: best, val: this.cellPref[best] || FILLED };
  }

  // Probing: try both values of unknown cells on copies (grid must already be at a propagation
  // fixpoint). A value whose trial contradicts is ruled out; cells both trials agree on are set.
  // Modifies grid in place; returns 'contradiction' | 'solved' | 'stuck'.
  probe(grid) {
    const { W, H } = this;
    for (let pass = 0; pass < 30; pass++) {
      let changed = false;
      const unknowns = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns.push(i);
      if (unknowns.length === 0) return 'solved';
      for (const cell of unknowns) {
        if (this.aborted) return 'stuck';
        if (grid[cell] !== UNKNOWN) continue;
        const cx = cell % W;
        const cy = (cell / W) | 0;
        const mkDirty = () => {
          const dR = new Uint8Array(H);
          const dC = new Uint8Array(W);
          dR[cy] = 1;
          dC[cx] = 1;
          return [dR, dC];
        };
        const gA = grid.slice();
        gA[cell] = FILLED;
        {
          const [dR, dC] = mkDirty();
          var stA = this.propagate(gA, dR, dC);
        }
        if (this.aborted) return 'stuck';
        if (stA === 'solved') {
          grid.set(gA);
          return 'solved';
        }
        const gB = grid.slice();
        gB[cell] = EMPTY;
        let stB;
        {
          const [dR, dC] = mkDirty();
          stB = this.propagate(gB, dR, dC);
        }
        if (this.aborted) return 'stuck';
        if (stA === 'contradiction' && stB === 'contradiction') return 'contradiction';
        if (stB === 'solved' && stA === 'contradiction') {
          grid.set(gB);
          return 'solved';
        }
        if (stA === 'contradiction') {
          grid.set(gB);
          changed = true;
          continue; // keep scanning the remaining cells on the updated (propagated) grid
        }
        if (stB === 'contradiction') {
          grid.set(gA);
          changed = true;
          continue;
        }
        // Merge cells both trials agree on.
        let merged = false;
        const dR = new Uint8Array(H);
        const dC = new Uint8Array(W);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            dR[(i / W) | 0] = 1;
            dC[i % W] = 1;
            merged = true;
          }
        }
        if (merged) {
          const st = this.propagate(grid, dR, dC);
          if (this.aborted) return 'stuck';
          if (st !== 'stuck') return st;
          changed = true;
        }
      }
      if (DEBUG) {
        let u = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
        console.error(`  probe pass ${pass} done changed=${changed} unknowns=${u} analyzes=${this.analyzes}`);
      }
      if (!changed) return 'stuck';
    }
    return 'stuck';
  }

  dfs(grid, dirtyR, dirtyC, unknowns, useProbe) {
    if (this.aborted) return null;
    if ((this.nodes & 63) === 0 && Date.now() > this.deadline) { this.aborted = true; return null; }
    this.nodes++;
    let st = this.propagate(grid, dirtyR, dirtyC);
    if (this.aborted) return null;
    if (st === 'contradiction') return null;
    if (st === 'solved') return grid;
    unknowns -= this.lastAssigned;
    if (useProbe || unknowns <= 700) {
      const pst = this.probe(grid);
      if (this.aborted) return null;
      if (pst === 'contradiction') return null;
      if (pst === 'solved') return grid;
      // Refresh heuristic caches on the probed grid before branching.
      st = this.propagate(grid, new Uint8Array(this.H).fill(1), new Uint8Array(this.W).fill(1));
      if (this.aborted) return null;
      if (st === 'contradiction') return null;
      if (st === 'solved') return grid;
      unknowns = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
    }
    const { cell, val } = this.chooseCell(grid);
    if (cell < 0) return null;
    const { W, H } = this;
    const cx = cell % W;
    const cy = (cell / W) | 0;
    for (const v of [val, val === FILLED ? EMPTY : FILLED]) {
      const child = grid.slice();
      child[cell] = v;
      const dR = new Uint8Array(H);
      const dC = new Uint8Array(W);
      dR[cy] = 1;
      dC[cx] = 1;
      const r = this.dfs(child, dR, dC, unknowns - 1, false);
      if (r) return r;
      if (this.aborted) return null;
    }
    return null;
  }

  solve(initGrid, probeOverride) {
    const { W, H } = this;
    const root = initGrid ? initGrid.slice() : new Int8Array(W * H);
    const dR = new Uint8Array(H).fill(1);
    const dC = new Uint8Array(W).fill(1);
    // Root propagation on a scratch copy so a partial grid is always available for output.
    const rootGrid = root.slice();
    const st = this.propagate(rootGrid, dR, dC);
    if (st === 'solved') return { grid: rootGrid, status: 'solved' };
    if (st === 'contradiction' || this.aborted) return { grid: rootGrid, status: st };
    let unknowns = 0;
    for (let i = 0; i < rootGrid.length; i++) if (rootGrid[i] === UNKNOWN) unknowns++;
    const probeRoot = probeOverride !== undefined ? probeOverride : W * H <= 2500;
    const sol = this.dfs(rootGrid.slice(), new Uint8Array(H).fill(1), new Uint8Array(W).fill(1), unknowns, probeRoot);
    if (sol) return { grid: sol, status: 'solved' };
    return { grid: rootGrid, status: this.aborted ? 'aborted' : 'exhausted' };
  }
}

// ---------- I/O ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const parse = (s) => {
    s = s.trim();
    return s === '0' || s === '' ? [] : s.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let i = 0; i < h; i++) rows.push(parse(lines[1 + i]));
  for (let i = 0; i < w; i++) cols.push(parse(lines[1 + h + i]));
  return { w, h, rows, cols };
}

function budgetFor(area) {
  if (area <= 900) return 80000;
  if (area <= 2500) return 300000;
  return 80000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// Wall-clock safety valve: stop starting new search work well inside the 60 s competition wall.
// The deterministic work budgets above are sized to bind long before this in normal operation.
const START = Date.now();
const WALL_SAFETY_MS = Number(process.env.NONO_WALL_MS || 50000);

const ids = readdirSync(I).sort();
const jobs = ids.map((id) => {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, puzzle, area: puzzle.w * puzzle.h };
});
// Easiest first: bank the small puzzles before spending work on the large ones.
const order = jobs.slice().sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
for (const job of order) {
  const solver = new Solver(job.puzzle, budgetFor(job.area));
  solver.deadline = START + WALL_SAFETY_MS;
  const t0 = Date.now();
  let outcome = null;
  if (job.area > 1600) {
    const large = job.area > 2500;
    const bpDl = START + WALL_SAFETY_MS - 5000;
    const trySeeded = (grid, free, budget) => {
      const s2 = new Solver(job.puzzle, budget);
      s2.deadline = START + WALL_SAFETY_MS;
      const r2 = s2.solve(grid, free <= 900);
      if (DEBUG) console.error(`${job.id} BP-DFS: ${r2.status} nodes=${s2.nodes} analyzes=${s2.analyzes} free=${free}`);
      return r2;
    };
    const bp = bpDecimate(job.puzzle, bpDl, large ? 850 : BP_STOP_FREE, null);
    if (DEBUG) console.error(`${job.id} BP: free=${bp.free} contradicted=${bp.contradicted} work=${bp.work}`);
    if (!bp.contradicted && bp.free <= 1400) {
      const r2 = trySeeded(bp.grid, bp.free, large ? 150000 : 300000);
      if (r2.status === 'solved') outcome = r2;
      else if (r2.status === 'contradiction' || r2.status === 'exhausted') {
        // Clamps were inconsistent: fall through to the plain v1 path below.
        if (DEBUG) console.error(`${job.id} BP clamps refuted, falling back to v1`);
      } else if (large) {
        // Budget-aborted: deepen decimation (same trajectory, more clamps) and retry once.
        const bp2 = bpDecimate(job.puzzle, bpDl, 650, bp.grid);
        if (DEBUG) console.error(`${job.id} BP2: free=${bp2.free} contradicted=${bp2.contradicted} work=${bp2.work}`);
        if (!bp2.contradicted && bp2.free < bp.free) {
          const r3 = trySeeded(bp2.grid, bp2.free, 150000);
          if (r3.status === 'solved') outcome = r3;
          else if (r3.status === 'contradiction' || r3.status === 'exhausted') {
            if (DEBUG) console.error(`${job.id} BP2 clamps refuted, falling back to v1`);
          } else outcome = r3;
        } else outcome = r2;
      } else {
        // Budget-aborted: keep the BP-seeded partial grid (better than root partial).
        outcome = r2;
      }
    }
  }
  const { grid, status } = outcome || solver.solve();
  const { W, H } = solver;
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, job.id), { recursive: true });
  writeFileSync(join(O, job.id, 'solution.txt'), out.join('\n') + '\n');
  if (DEBUG) {
    console.error(`${job.id} ${job.puzzle.w}x${job.puzzle.h} ${status} nodes=${solver.nodes} analyzes=${solver.analyzes} ms=${Date.now() - t0}`);
  }
}
