// Nonogram solver v3 (make.fun nonogram-solver-01-run-20261202)
// v3 keeps the v2 architecture (BP decimation front end + exact DFS/probing core) and
// adds exact verification to decimation: BP only proposes clamps, each batch is applied
// through exact line propagation, contradictions are sanitised by bisection (only the
// parts that verify against the verified base are kept; a refuted cell is dropped, never
// flipped), and decimation stops early — handing the verified grid to the DFS — when a
// batch sanitises to nothing. If the seeded DFS nevertheless proves the deep clamp set
// unsatisfiable, one retry is made from a verified snapshot captured mid-decimation at
// 1600 free cells (same trajectory, shallower). Stop-free targets are unchanged from v2
// (850 large / 700
// medium, 650 on the deepen retry). Verification work is bounded by a deterministic
// line-analysis counter. The v2 design was:
// v2 adds a belief-propagation (BP) decimation phase for puzzles with area > 1600:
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
const BP_MIN_CONF = 3; // stop clamping when even the most confident free cell is below this |mR+mC|
const VERIFY_MAX_WORK = 400000; // line analyses allowed for verification propagations per decimation run
const SNAPSHOT_FREE = 1600; // capture a verified snapshot at this depth for one shallower DFS retry

// Run BP decimation on a puzzle with *verified* clamping (v3, revised design).
// BP only proposes candidate cells; every clamp batch is applied through exact line
// propagation (Solver.propagate) against the verified base grid:
//  - if the batch propagates without contradiction it is committed together with every
//    cell the propagation forced (exact consequences of verified assignments);
//  - if it contradicts, the batch is sanitised by bisection: only the parts that verify
//    against the (growing) verified base are kept. A cell that contradicts on its own is
//    dropped and excluded from further candidacy — it is NEVER clamped to the opposite
//    value (a flip would be an unverified inference, and with several correlated errors
//    in one batch the attribution can be wrong);
//  - if a whole batch sanitises to nothing, decimation stops there and the verified grid
//    is handed to the exact DFS (verification as an early-stop trigger);
//  - if BP's own iterations contradict, decimation likewise stops and returns the
//    verified prefix instead of discarding it.
// Verification work is bounded by the deterministic VERIFY_MAX_WORK counter of line
// analyses, never the clock. Returns { grid, free, contradicted, work, verifyAnalyzes,
// kept, rejected } where grid holds the verified clamps (UNKNOWN elsewhere).
function bpDecimate(puzzle, deadlineMs, stopFree, seedGrid) {
  const W = puzzle.w;
  const H = puzzle.h;
  const rowLines = puzzle.rows.map((c) => buildLine(c, W));
  const colLines = puzzle.cols.map((c) => buildLine(c, H));
  const verifier = new Solver(puzzle, Number.MAX_SAFE_INTEGER);
  const mR = new Float64Array(W * H);
  const mC = new Float64Array(W * H);
  const fix = new Int8Array(W * H).fill(-1);
  const rejected = new Uint8Array(W * H);
  let baseGrid = new Int8Array(W * H);
  let snapshot = null; // verified base grid captured when free first drops to SNAPSHOT_FREE
  let snapshotFree = -1;
  let free = W * H;
  let work = 0;
  let keptTotal = 0;
  let rejectedTotal = 0;
  const sig = (z) => 1 / (1 + Math.exp(-z));
  const clampN = (v, a, b) => (v < a ? a : v > b ? b : v);
  const bufR = new Float64Array(W);
  const postR = new Float64Array(W);
  const bufC = new Float64Array(H);
  const postC = new Float64Array(H);

  // Sync fix[]/free with a propagated grid and adopt it as the new verified base.
  function commitGrid(g) {
    baseGrid = g;
    free = 0;
    for (let i = 0; i < W * H; i++) {
      if (g[i] === UNKNOWN) { fix[i] = -1; free++; }
      else fix[i] = g[i] === FILLED ? 1 : 0;
    }
    if (snapshot === null && free <= SNAPSHOT_FREE) {
      snapshot = g.slice();
      snapshotFree = free;
    }
  }
  // Propagate baseGrid + cells ([idx, val01] pairs) on a copy; returns { grid, status }.
  function propagateFrom(cells) {
    const g = baseGrid.slice();
    const dR = new Uint8Array(H);
    const dC = new Uint8Array(W);
    for (const [idx, v] of cells) {
      g[idx] = v ? FILLED : EMPTY;
      dR[(idx / W) | 0] = 1;
      dC[idx % W] = 1;
    }
    const st = verifier.propagate(g, dR, dC);
    return { g, st };
  }
  // Apply candidate clamps with exact verification, sanitising by bisection on
  // contradiction. Returns 'ok' (at least one cell kept) | 'stop' (nothing kept, or the
  // grid was solved by propagation) | 'budget' (verification work cap reached).
  function tryApply(cells) {
    const pending = cells.filter(([idx]) => baseGrid[idx] === UNKNOWN && !rejected[idx]);
    if (pending.length === 0) return 'stop';
    if (verifier.analyzes > VERIFY_MAX_WORK) return 'budget';
    const { g, st } = propagateFrom(pending);
    if (st !== 'contradiction') {
      commitGrid(g);
      keptTotal += pending.length;
      return st === 'solved' ? 'stop' : 'ok';
    }
    if (pending.length === 1) {
      // Single cell refuted against the verified base: drop it. No flip — the opposite
      // value is not asserted anywhere; the cell simply stays free and unproposed.
      rejected[pending[0][0]] = 1;
      rejectedTotal++;
      return 'stop';
    }
    const mid = pending.length >> 1;
    const a = tryApply(pending.slice(0, mid));
    if (a === 'budget') return 'budget';
    const b = tryApply(pending.slice(mid));
    if (b === 'budget') return 'budget';
    return a === 'ok' || b === 'ok' ? 'ok' : 'stop';
  }
  const result = (contradicted) => {
    const grid = new Int8Array(W * H);
    for (let i = 0; i < W * H; i++) grid[i] = fix[i] === 1 ? FILLED : fix[i] === 0 ? EMPTY : UNKNOWN;
    return { grid, free, contradicted, work, verifyAnalyzes: verifier.analyzes, kept: keptTotal, rejected: rejectedTotal, snapshot, snapshotFree };
  };
  // Seed: propagate the seed grid (or the empty grid) to the initial verified fixpoint.
  {
    const g0 = new Int8Array(W * H);
    if (seedGrid) g0.set(seedGrid);
    const st0 = verifier.propagate(g0, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    if (st0 === 'contradiction') return result(true);
    commitGrid(g0);
  }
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
    if (!ok) break; // BP lost consistency: stop decimating, keep the verified prefix
    // propose the BATCH most confident free cells; verification decides what is committed
    const scored = [];
    for (let i = 0; i < W * H; i++) if (fix[i] < 0 && !rejected[i]) scored.push(i);
    scored.sort((a, b) => Math.abs(mR[b] + mC[b]) - Math.abs(mR[a] + mC[a]));
    const take = scored.slice(0, Math.min(BP_BATCH, scored.length));
    if (take.length === 0) break;
    if (Math.abs(mR[take[0]] + mC[take[0]]) < BP_MIN_CONF) break; // nothing confident left
    const cells = take.map((i) => [i, mR[i] + mC[i] > 0 ? 1 : 0]);
    if (tryApply(cells) !== 'ok') break; // sanitised to nothing / solved / verify budget spent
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
    const trySeeded = (grid, free, budget, probe) => {
      const s2 = new Solver(job.puzzle, budget);
      s2.deadline = START + WALL_SAFETY_MS;
      const r2 = s2.solve(grid, probe !== undefined ? probe : free <= 900);
      if (DEBUG) console.error(`${job.id} BP-DFS: ${r2.status} nodes=${s2.nodes} analyzes=${s2.analyzes} free=${free}`);
      return r2;
    };
    const bp = bpDecimate(job.puzzle, bpDl, large ? 850 : BP_STOP_FREE, null);
    if (DEBUG) console.error(`${job.id} BP: free=${bp.free} contradicted=${bp.contradicted} work=${bp.work} verifyAnalyzes=${bp.verifyAnalyzes} kept=${bp.kept} rejected=${bp.rejected}`);
    if (!bp.contradicted && bp.free <= 1400) {
      const r2 = trySeeded(bp.grid, bp.free, large ? 150000 : 300000);
      if (r2.status === 'solved') outcome = r2;
      else if (r2.status === 'contradiction' || r2.status === 'exhausted') {
        // The deep clamp set is proven unsatisfiable. One retry from the verified
        // snapshot taken at SNAPSHOT_FREE (same decimation trajectory, shallower):
        // poison that entered below that depth is absent there.
        if (bp.snapshot && bp.snapshotFree > bp.free) {
          const rS = trySeeded(bp.snapshot, bp.snapshotFree, 200000, true);
          if (DEBUG) console.error(`${job.id} BP-snapshot-DFS: ${rS.status} free=${bp.snapshotFree}`);
          if (rS.status === 'solved') outcome = rS;
        }
        // Still unsolved: fall through to the plain v1 path below.
        if (!outcome && DEBUG) console.error(`${job.id} BP clamps refuted, falling back to v1`);
      } else if (large) {
        // Budget-aborted: deepen decimation (same trajectory, more clamps) and retry once.
        const bp2 = bpDecimate(job.puzzle, bpDl, 650, bp.grid);
        if (DEBUG) console.error(`${job.id} BP2: free=${bp2.free} contradicted=${bp2.contradicted} work=${bp2.work} verifyAnalyzes=${bp2.verifyAnalyzes} kept=${bp2.kept} rejected=${bp2.rejected}`);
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
