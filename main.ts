// Nonogram solver for the make.fun nonogram-solver-01 run. Two engines,
// chosen per puzzle by area in the driver at the bottom:
//
// * A propagation + probing search (Solver): exact line solving over a
//   dirty queue, probing of unknown cells (a value whose propagated trial
//   contradicts is ruled out; cells both trials agree on are set), and
//   depth-first branching over the placements of the most constrained
//   line. This is the decisive engine up to the mid-size tiers.
// * An automaton construction (solveByAutomaton): every clue is compiled
//   to a small automaton with exact completion-count tables, and a grid
//   is constructed cell by cell, always keeping both lines' completions
//   alive, preferring the value that keeps the most completions, with an
//   exact line-solving propagation at hard row boundaries. This settles
//   the dense small tiers in a few hundred attempts.
//
// A cell is 0 (unknown), 1 (filled) or 2 (empty) in an Int8Array,
// row-major. solveLine() decides, for one row or column, which cells are
// filled in every arrangement of the clue blocks that respects the
// already-known cells and which are empty in every such arrangement,
// using a forward/backward dynamic program over block placements, so it
// is exact, not a heuristic.
//
// Determinism: the program never reads the clock as a source of
// variation. All search effort is capped by deterministic work counters
// (line solves, automaton attempts), never by time, so two executions
// write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split("\n");
  const head = lines[0]!.trim().split(/\s+/).map(Number);
  const width = head[0]!;
  const height = head[1]!;
  const clue = (s: string): number[] => {
    const t = s.trim();
    return t === "0" || t === "" ? [] : t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let y = 0; y < height; y++) rowClues.push(clue(lines[1 + y]!));
  for (let x = 0; x < width; x++) colClues.push(clue(lines[1 + height + x]!));
  return { width, height, rowClues, colClues };
}

// ---------------------------------------------------------------------------
// Exact line solving
// ---------------------------------------------------------------------------

// Scratch buffers shared by every line solve. They are sized once for the
// largest line and the largest clue count of the current puzzle, so a line
// solve performs no allocation at all.
class LineScratch {
  filledPrefix: Int32Array;
  emptyPrefix: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  canFill: Uint8Array;
  placePref: Int32Array;
  maxL: number;
  maxK: number;

  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.filledPrefix = new Int32Array(maxL + 1);
    this.emptyPrefix = new Int32Array(maxL + 1);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.canEmpty = new Uint8Array(maxL);
    this.canFill = new Uint8Array(maxL);
    this.placePref = new Int32Array(maxL + 2);
  }
}

// Decide every cell of `line` that is the same in all valid arrangements.
// Writes the result into `out` (UNKNOWN where both values remain possible).
// Returns false when no arrangement fits: the line is a contradiction.
function solveLine(
  sc: LineScratch,
  line: Int8Array,
  clue: number[],
  out: Int8Array,
): boolean {
  const L = line.length;
  const k = clue.length;
  const fp = sc.filledPrefix;
  const ep = sc.emptyPrefix;
  for (let i = 0; i < L; i++) {
    fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
    ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => fp[b] - fp[a] === 0;
  const noEmpty = (a: number, b: number): boolean => ep[b] - ep[a] === 0;

  // fwd[j * W1 + i]: blocks 0..j-1 can be placed inside [0, i).
  const W1 = L + 1;
  const fwd = sc.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else {
            ok =
              s >= 1 &&
              line[s - 1] !== FILLED &&
              fwd[prev + s - 1] === 1;
          }
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j * W2 + i]: blocks j..k-1 can be placed inside [i, L).
  const W2 = L + 2;
  const bwd = sc.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  bwd[k * W2 + L + 1] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0;
    bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else {
            ok =
              e < L &&
              line[e] !== FILLED &&
              bwd[next + e + 1] === 1;
          }
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can stay empty when some split of the blocks around it is feasible
  // in both directions: j blocks fit before it and the rest fit after it.
  const canEmpty = sc.canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }

  // A cell can be filled when some block placement covering it is feasible:
  // the block's span holds no known-empty cell, the blocks before it fit to
  // its left (with a separating empty cell unless it is the first block) and
  // the blocks after it fit to its right. For each block, the feasible
  // starts form a boolean array; its prefix sums answer "does any feasible
  // placement of this block cover cell c" in O(1), keeping the whole line
  // solve at O(k * L) instead of O(k * L^2).
  const canFill = sc.canFill;
  const placePref = sc.placePref;
  for (let c = 0; c < L; c++) canFill[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const lastStart = L - len;
    placePref[0] = 0;
    for (let s = 0; s <= lastStart; s++) {
      let ok = noEmpty(s, s + len);
      if (ok) {
        ok =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      }
      if (ok) {
        const e = s + len;
        ok =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      placePref[s + 1] = placePref[s]! + (ok ? 1 : 0);
    }
    for (let c = 0; c < L; c++) {
      if (canFill[c] === 1) continue;
      const lo = Math.max(0, c - len + 1);
      const hi = Math.min(c, lastStart);
      if (hi >= lo && placePref[hi + 1]! - placePref[lo]! > 0) canFill[c] = 1;
    }
  }

  for (let c = 0; c < L; c++) {
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation over the whole grid
// ---------------------------------------------------------------------------

type Status = "solved" | "stuck" | "contradiction";

class Solver {
  puzzle: Puzzle;
  scratch: LineScratch;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  lineBuf: Int8Array;
  countBuf: Int32Array;
  // Deterministic work counter: one unit per line solve. The search budget
  // is expressed in these units so behaviour never depends on the clock.
  work: number;
  workLimit: number;

  constructor(puzzle: Puzzle) {
    this.puzzle = puzzle;
    const maxL = Math.max(puzzle.width, puzzle.height);
    let maxK = 0;
    for (const c of puzzle.rowClues) maxK = Math.max(maxK, c.length);
    for (const c of puzzle.colClues) maxK = Math.max(maxK, c.length);
    this.scratch = new LineScratch(maxL, maxK);
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
    this.lineBuf = new Int8Array(maxL);
    this.countBuf = new Int32Array((maxK + 1) * (maxL + 1));
    this.work = 0;
    this.workLimit = Number.POSITIVE_INFINITY;
  }

  // Run line solving to a fixed point on `grid` (modified in place).
  // dirtyRows/dirtyCols, when given, restrict the first sweep to those lines.
  propagate(
    grid: Int8Array,
    dirtyRows: Uint8Array | null,
    dirtyCols: Uint8Array | null,
  ): Status {
    const { width: W, height: H, rowClues, colClues } = this.puzzle;
    const limit = Math.min(this.workLimit, this.softCap);
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    // A simple array used as a stack of pending lines: bit 0x100 marks a
    // column, the low bits hold the line index. Each line is pushed only
    // when it transitions from clean to dirty, so the stack stays small.
    const stack: number[] = [];
    for (let y = H - 1; y >= 0; y--) if (rowDirty[y]) stack.push(y);
    for (let x = W - 1; x >= 0; x--) if (colDirty[x]) stack.push(0x100 | x);

    while (stack.length > 0) {
      const item = stack.pop()!;
      if (item & 0x100) {
        const x = item & 0xff;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > limit) return "stuck";
        if (!solveLine(this.scratch, this.colBuf, colClues[x]!, this.colOut)) {
          return "contradiction";
        }
        for (let y = 0; y < H; y++) {
          const nv = this.colOut[y]!;
          if (nv !== this.colBuf[y]) {
            grid[y * W + x] = nv;
            if (!rowDirty[y]) {
              rowDirty[y] = 1;
              stack.push(y);
            }
          }
        }
      } else {
        const y = item;
        rowDirty[y] = 0;
        let unknown = 0;
        const base = y * W;
        for (let x = 0; x < W; x++) {
          const v = grid[base + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > limit) return "stuck";
        if (!solveLine(this.scratch, this.rowBuf, rowClues[y]!, this.rowOut)) {
          return "contradiction";
        }
        for (let x = 0; x < W; x++) {
          const nv = this.rowOut[x]!;
          if (nv !== this.rowBuf[x]) {
            grid[base + x] = nv;
            if (!colDirty[x]) {
              colDirty[x] = 1;
              stack.push(0x100 | x);
            }
          }
        }
      }
    }

    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return "stuck";
    }
    return this.verify(grid) ? "solved" : "contradiction";
  }

  // Check a fully decided grid against every clue, by recomputing the run
  // lengths of each line. Used to confirm a "solved" propagation result.
  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rowClues, colClues } = this.puzzle;
    for (let y = 0; y < H; y++) {
      const clue = rowClues[y]!;
      let ci = 0;
      let run = 0;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === FILLED) {
          run++;
        } else if (run > 0) {
          if (ci >= clue.length || clue[ci] !== run) return false;
          ci++;
          run = 0;
        }
      }
      if (run > 0) {
        if (ci >= clue.length || clue[ci] !== run) return false;
        ci++;
      }
      if (ci !== clue.length) return false;
    }
    for (let x = 0; x < W; x++) {
      const clue = colClues[x]!;
      let ci = 0;
      let run = 0;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === FILLED) {
          run++;
        } else if (run > 0) {
          if (ci >= clue.length || clue[ci] !== run) return false;
          ci++;
          run = 0;
        }
      }
      if (run > 0) {
        if (ci >= clue.length || clue[ci] !== run) return false;
        ci++;
      }
      if (ci !== clue.length) return false;
    }
    return true;
  }

  // The branch cell: the first unknown cell of the row or column holding the
  // fewest unknown cells. Branching inside the most constrained line makes
  // propagation after the guess as strong as possible.
  branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.puzzle;
    let best = -1;
    let bestCount = Number.POSITIVE_INFINITY;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        if (grid[base + x] === UNKNOWN) {
          n++;
          if (first < 0) first = base + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
        if (n === 1) return best;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
        if (n === 1) return best;
      }
    }
    return best;
  }

  // Count the placements of a line's clue that respect its known cells,
  // capped at `cap` (counting stops once the cap is reached). This is the
  // counting twin of the forward DP in solveLine: cf[j][i] counts the ways
  // blocks 0..j-1 fit inside [0, i), either by leaving cell i-1 empty or by
  // ending block j exactly at i.
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const fp = this.scratch.filledPrefix;
    const ep = this.scratch.emptyPrefix;
    for (let i = 0; i < L; i++) {
      fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
      ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const noFilled = (a: number, b: number): boolean => fp[b] - fp[a] === 0;
    const noEmpty = (a: number, b: number): boolean => ep[b] - ep[a] === 0;
    const W1 = L + 1;
    const cf = this.countBuf;
    for (let i = 0; i <= L; i++) cf[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      cf[base] = 0;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? cf[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) n += cf[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) n += cf[prev + s - 1]!;
        }
        cf[base + i] = n > cap ? cap : n;
      }
    }
    return cf[k * W1 + L]!;
  }

  // Enumerate a line's placements (each a full line of FILLED/EMPTY cells),
  // at most `cap` of them, by placing the blocks left to right: the gap
  // before a block may hold no known-filled cell, the block's span no
  // known-empty cell, and the cell after a block (its separator) may not be
  // known-filled either.
  enumeratePlacements(
    line: Int8Array,
    clue: number[],
    cap: number,
  ): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    const fp = this.scratch.filledPrefix;
    const ep = this.scratch.emptyPrefix;
    for (let i = 0; i < L; i++) {
      fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
      ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const out: Int8Array[] = [];
    const acc = new Int8Array(L).fill(EMPTY);
    const place = (j: number, pos: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        // The tail after the last block must hold no known-filled cell.
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
        out.push(acc.slice());
        return;
      }
      const len = clue[j]!;
      for (let s = pos; s + len <= L; s++) {
        // The gap [pos, s) becomes empty: it may hold no known-filled cell.
        if (fp[s]! - fp[pos]! > 0) break;
        // The block's span [s, s+len) may hold no known-empty cell.
        if (ep[s + len]! - ep[s]! > 0) continue;
        const e = s + len;
        // The separator cell after the block may not be known-filled.
        if (e < L && line[e] === FILLED) continue;
        for (let i = s; i < e; i++) acc[i] = FILLED;
        place(j + 1, e + 1);
        for (let i = s; i < e; i++) acc[i] = EMPTY;
        if (out.length >= cap) return;
      }
    };
    place(0, 0);
    return out;
  }

  // Extract one line (isCol=false: row y; isCol=true: column x) of `grid`
  // into `buf` and return it.
  extractLine(grid: Int8Array, isCol: boolean, idx: number): Int8Array {
    const { width: W, height: H } = this.puzzle;
    if (!isCol) {
      const base = idx * W;
      for (let x = 0; x < W; x++) this.lineBuf[x] = grid[base + x]!;
      return this.lineBuf.subarray(0, W);
    }
    for (let y = 0; y < H; y++) this.lineBuf[y] = grid[y * W + idx]!;
    return this.lineBuf.subarray(0, H);
  }

  // Soft work cap for a single propagation: propagate() stops (reporting
  // "stuck") once the work counter passes this, even when the puzzle's hard
  // budget has room. Used to bound probing trials; see probe().
  softCap = Number.POSITIVE_INFINITY;
  softCapped = false;

  // One probing trial: copy the grid, set one cell, and propagate only from
  // that cell's row and column (the cascade reaches everything it affects),
  // under a soft cap of `cap` line solves. A capped trial is still sound:
  // propagation only ever sets cells that are forced under the trial value,
  // and a contradiction it does reach is a real one. It is just weaker: it
  // may report "stuck" for a value full propagation would have killed.
  trial(
    grid: Int8Array,
    cell: number,
    value: number,
    cap: number,
  ): { grid: Int8Array; status: Status } {
    const { width: W, height: H } = this.puzzle;
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    this.softCap = this.work + cap;
    const status = this.propagate(g, dr, dc);
    this.softCap = Number.POSITIVE_INFINITY;
    return { grid: g, status };
  }

  // Probing (grid changed in place): line solving, then every unknown cell
  // tried both ways. A value that contradicts is ruled out and the other
  // trial's grid, already propagated, takes over; cells both trials agree
  // on are set too (they hold whichever value the probed cell takes, so
  // they hold unconditionally). Passes repeat until one moves nothing.
  // Cells are probed most-constrained first (fewest unknowns in their row
  // plus column), so forced cells surface early and later trials run on a
  // more decided grid. Two deterministic budgets keep large grids viable:
  // each trial is soft-capped, and probing at one node stops after a fixed
  // amount of work, leaving the rest to branching.
  probe(grid: Int8Array): Status {
    const { width: W, height: H } = this.puzzle;
    let status = this.propagate(grid, null, null);
    if (status !== "stuck") return status;
    const area = W * H;
    const trialCap = area > 2500 ? 300 : Number.POSITIVE_INFINITY;
    const nodeBudget = area > 2500 ? 250_000 : Number.POSITIVE_INFINITY;
    const nodeStart = this.work;
    // Small puzzles profit from repeated probing passes; on large ones a
    // pass is so expensive that the search should branch after one pass
    // and let the child nodes probe again on their tighter grids.
    const maxPasses = area > 2500 ? 1 : 10;
    let passes = 0;
    for (let moved = true; moved && passes < maxPasses; ) {
      moved = false;
      passes++;
      // Order the unknown cells by the unknown counts of their lines.
      const rowU = new Int32Array(H);
      const colU = new Int32Array(W);
      const cells: number[] = [];
      for (let y = 0; y < H; y++) {
        const base = y * W;
        for (let x = 0; x < W; x++) {
          if (grid[base + x] === UNKNOWN) {
            rowU[y]!++;
            colU[x]!++;
            cells.push(base + x);
          }
        }
      }
      cells.sort(
        (a, b) =>
          rowU[(a / W) | 0]! + colU[a % W]! - (rowU[(b / W) | 0]! + colU[b % W]!),
      );
      for (const cell of cells) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > this.workLimit) return "stuck";
        if (this.work - nodeStart > nodeBudget) return "stuck";
        const a = this.trial(grid, cell, FILLED, trialCap);
        if (a.status === "solved") {
          grid.set(a.grid);
          return "solved";
        }
        const b = this.trial(grid, cell, EMPTY, trialCap);
        if (b.status === "solved" && a.status === "contradiction") {
          grid.set(b.grid);
          return "solved";
        }
        if (a.status === "contradiction" && b.status === "contradiction") {
          return "contradiction";
        }
        let changed = false;
        if (a.status === "contradiction") {
          // Apply the surviving trial, fully propagated this time.
          const full = this.trial(grid, cell, EMPTY, Number.POSITIVE_INFINITY);
          grid.set(full.grid);
          changed = true;
        } else if (b.status === "contradiction") {
          const full = this.trial(grid, cell, FILLED, Number.POSITIVE_INFINITY);
          grid.set(full.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (
              grid[i] === UNKNOWN &&
              a.grid[i] !== UNKNOWN &&
              a.grid[i] === b.grid[i]
            ) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            status = this.propagate(grid, null, null);
            if (status !== "stuck") return status;
          }
        }
        if (changed) moved = true;
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return "stuck";
    }
    return this.verify(grid) ? "solved" : "contradiction";
  }

  // Depth-first search: propagate, then branch on a whole line. The line
  // chosen is, among the six lines with the fewest unknown cells, the one
  // with the fewest feasible placements (counted with a cap); branching
  // over its placements decides a full line per guess, which makes the
  // following propagation far stronger than a single-cell guess. When every
  // candidate line has more placements than the cap, the search falls back
  // to branching on one cell of the most constrained line.
  exhausted = false;

  search(grid: Int8Array): Int8Array | null {
    this.nodes++;
    const status = this.probe(grid);
    if (this.work > this.workLimit) {
      this.exhausted = true;
      return null;
    }
    if (status === "contradiction") return null;
    if (status === "solved") return grid;

    const { width: W, height: H, rowClues, colClues } = this.puzzle;
    // Candidate lines by unknown count, fewest first.
    const cand: { isCol: boolean; idx: number; unknowns: number }[] = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) n++;
      if (n > 0) cand.push({ isCol: false, idx: y, unknowns: n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cand.push({ isCol: true, idx: x, unknowns: n });
    }
    cand.sort((a, b) => a.unknowns - b.unknowns);

    const CAP = 24;
    let best: { isCol: boolean; idx: number } | null = null;
    let bestCount = Number.POSITIVE_INFINITY;
    for (const c of cand.slice(0, 6)) {
      const line = this.extractLine(grid, c.isCol, c.idx);
      const clue = c.isCol ? colClues[c.idx]! : rowClues[c.idx]!;
      // Count with a CAP+1 sentinel: a result of CAP+1 means "more than
      // CAP", never an exact count to branch on.
      const n = this.countPlacements(line, clue, CAP + 1);
      if (n < bestCount) {
        bestCount = n;
        best = c;
        if (n === 2) break;
      }
    }

    if (best !== null && bestCount <= CAP) {
      const line = this.extractLine(grid, best.isCol, best.idx);
      const clue = best.isCol ? colClues[best.idx]! : rowClues[best.idx]!;
      // bestCount is exact here, so enumeration must yield all of them.
      const placements = this.enumeratePlacements(line, clue, bestCount);
      for (const p of placements) {
        const child = grid.slice();
        if (!best.isCol) {
          const base = best.idx * W;
          for (let x = 0; x < W; x++) child[base + x] = p[x]!;
        } else {
          for (let y = 0; y < H; y++) child[y * W + best.idx] = p[y]!;
        }
        const found = this.search(child);
        if (found !== null) return found;
        if (this.exhausted) return null;
      }
      return null;
    }

    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    for (const value of [FILLED, EMPTY]) {
      const child = grid.slice();
      child[cell] = value;
      const found = this.search(child);
      if (found !== null) return found;
      if (this.exhausted) return null;
    }
    return null;
  }

  nodes = 0;

  // Solve one puzzle within `workLimit` line solves. On failure the most
  // propagated grid seen is returned with solved=false, so the caller can
  // still emit a well-formed answer for the instance.
  solve(workLimit: number): { grid: Int8Array; solved: boolean } {
    this.work = 0;
    this.workLimit = workLimit;
    this.exhausted = false;
    this.nodes = 0;
    const root = new Int8Array(this.puzzle.width * this.puzzle.height);
    const found = this.search(root);
    if (found !== null) return { grid: found, solved: true };
    // Fall back to a plain propagation of the empty grid: deterministic and
    // well-formed even when the search budget was not enough.
    const partial = new Int8Array(this.puzzle.width * this.puzzle.height);
    this.workLimit = Number.POSITIVE_INFINITY;
    this.propagate(partial, null, null);
    return { grid: partial, solved: false };
  }
}

// ---------------------------------------------------------------------------
// Automaton construction search
// ---------------------------------------------------------------------------
//
// The large puzzles are heavily underdetermined: line solving settles almost
// nothing, but the checker accepts ANY grid satisfying the clues, so a
// solution can simply be constructed cell by cell. Each line's clue is
// compiled into a small automaton whose state is (blocks closed, length of
// the open block); a backward pass then tabulates, for every position and
// state, whether the rest of the line can still be completed. The search
// assigns cells in row-major order and, for each tentative value, checks
// the row and column transitions plus both feasibility tables: a value that
// would strand either line is rejected on the spot. Wrong choices therefore
// surface within a few cells instead of after a full propagation, which is
// what makes the 60-70 puzzles tractable at all.

interface LineAutomaton {
  states: number;
  transFilled: Int16Array;
  transEmpty: Int16Array;
  // feas[(pos * states) + s]: cells pos..L-1 can complete the clue from
  // state s. Row L (pos == L) holds the accepting states.
  feas: Uint8Array;
  // count[(pos * states) + s]: how many completions of the line exist from
  // state s at pos, capped at COUNT_CAP. Drives the value ordering: a value
  // whose row and column both keep many completions alive is tried first.
  // The cap must be huge: real completion counts for a 70-wide line are
  // astronomically larger than any small cap, and a saturating cap makes
  // every state score the same, blinding the search.
  count: Float64Array;
  length: number;
}

const COUNT_CAP = 1e15;

function buildAutomaton(clue: number[], length: number): LineAutomaton {
  const k = clue.length;
  // State ids: block j contributes run values 0..clue[j] at offset[j]; one
  // extra final state (all blocks closed) follows.
  const offset: number[] = [];
  let states = 0;
  for (let j = 0; j < k; j++) {
    offset.push(states);
    states += clue[j]! + 1;
  }
  const finalState = states;
  states += 1;
  const transFilled = new Int16Array(states).fill(-1);
  const transEmpty = new Int16Array(states).fill(-1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let run = 0; run <= len; run++) {
      const s = offset[j]! + run;
      if (run < len) transFilled[s] = s + 1;
      if (run === 0) transEmpty[s] = s;
      else if (run === len) {
        transEmpty[s] = j + 1 < k ? offset[j + 1]! : finalState;
      }
    }
  }
  transEmpty[finalState] = finalState;
  const feas = new Uint8Array((length + 1) * states);
  for (let s = 0; s < states; s++) {
    const accepting =
      s === finalState ||
      (k > 0 && s === offset[k - 1]! + clue[k - 1]!);
    feas[length * states + s] = accepting ? 1 : 0;
  }
  const count = new Float64Array((length + 1) * states);
  for (let s = 0; s < states; s++) {
    count[length * states + s] = feas[length * states + s] === 1 ? 1 : 0;
  }
  for (let pos = length - 1; pos >= 0; pos--) {
    const base = pos * states;
    const next = (pos + 1) * states;
    for (let s = 0; s < states; s++) {
      const tf = transFilled[s]!;
      const te = transEmpty[s]!;
      feas[base + s] =
        (tf >= 0 && feas[next + tf] === 1) || (te >= 0 && feas[next + te] === 1)
          ? 1
          : 0;
      let n = 0;
      if (tf >= 0) n += count[next + tf]!;
      if (te >= 0) n += count[next + te]!;
      count[base + s] = n > COUNT_CAP ? COUNT_CAP : n;
    }
  }
  return { states, transFilled, transEmpty, feas, count, length };
}

// A tiny deterministic PRNG (mulberry32). Restart attempts seed it with
// fixed constants, so a jittered run is exactly reproducible: the same
// seed walks the same path on every execution.
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Construct one solution with the automaton search, or report failure after
// `nodeCap` cell-value attempts (a deterministic cap, never a clock).
// With seed 0 the value ordering is the pure completion-count product;
// with a nonzero seed the scores are jittered multiplicatively, which
// walks a different path through the same tree: the standard cure for the
// heavy-tailed thrashing plain depth-first search shows on these puzzles.
//
// The automaton checks are per-line, so on their own they notice a doomed
// choice late. To couple the lines, every completed row triggers one exact
// line-solving propagation over the partial grid (assigned prefix, forced
// cells, the rest unknown): a contradiction backtracks at once, and every
// cell the propagation decides becomes a forced cell for the cells below.
// Forced cells are trailed with the frontier depth that created them and
// are withdrawn when the search backtracks above that depth.
function solveByAutomaton(
  puzzle: Puzzle,
  nodeCap: number,
  seed = 0,
): { grid: Int8Array; solved: boolean; nodes: number } {
  const rand = seed === 0 ? null : mulberry32(seed);
  const { width: W, height: H, rowClues, colClues } = puzzle;
  const rowAuto = rowClues.map((c) => buildAutomaton(c, W));
  const colAuto = colClues.map((c) => buildAutomaton(c, H));
  const N = W * H;
  const grid = new Int8Array(N);
  const colState = new Int16Array(W); // every column starts in state 0
  const tried = new Uint8Array(N); // bit 1: FILLED tried, bit 2: EMPTY tried
  const saveCol = new Int16Array(N);
  const saveRow = new Int16Array(N);
  const forced = new Int8Array(N);
  const forcedTrail: { cell: number; atD: number }[] = [];
  const propagator = new Solver(puzzle);
  const scratch = new Int8Array(N);
  let nodes = 0;
  let d = 0;
  let rowState = 0; // row automaton state before cell d
  let rowStartNodes = 0; // node count when the current row was entered

  // Withdraw forced cells created at a frontier deeper than the current d.
  const unwindForced = (): void => {
    while (
      forcedTrail.length > 0 &&
      forcedTrail[forcedTrail.length - 1]!.atD > d
    ) {
      forced[forcedTrail.pop()!.cell] = UNKNOWN;
    }
  };

  // One propagation over the current partial assignment. Returns false on
  // contradiction; otherwise records newly decided cells as forced (and
  // reports a full solve through `solvedOut`).
  const boundaryPropagate = (): { ok: boolean; solved: boolean } => {
    for (let i = 0; i < d; i++) scratch[i] = grid[i]!;
    for (let i = d; i < N; i++) scratch[i] = forced[i]!;
    const status = propagator.propagate(scratch, null, null);
    if (status === "contradiction") return { ok: false, solved: false };
    if (status === "solved") {
      grid.set(scratch);
      return { ok: true, solved: true };
    }
    for (let i = d; i < N; i++) {
      if (scratch[i] !== UNKNOWN && forced[i] === UNKNOWN) {
        forced[i] = scratch[i]!;
        forcedTrail.push({ cell: i, atD: d });
      }
    }
    return { ok: true, solved: false };
  };

  // Seed the forced cells with a propagation of the empty grid.
  {
    const seed = boundaryPropagate();
    if (!seed.ok) return { grid, solved: false, nodes };
    if (seed.solved) return { grid, solved: true, nodes };
  }
  while (d >= 0 && d < N) {
    const x = d % W;
    const y = (d / W) | 0;
    const ra = rowAuto[y]!;
    const ca = colAuto[x]!;
    let advanced = false;
    for (;;) {
      // Pick the untried value keeping the most completions alive: the
      // product of the row's and the column's completion counts from the
      // states this value leads to. A zero count is exactly the feasibility
      // check (no completion exists), so such values are never tried.
      let bestV = -1;
      let bestScore = -1;
      let bestNsr = -1;
      let bestNsc = -1;
      for (const v of [FILLED, EMPTY]) {
        if (tried[d]! & (v === FILLED ? 1 : 2)) continue;
        if (forced[d] !== UNKNOWN && v !== forced[d]) continue;
        const nsr =
          v === FILLED ? ra.transFilled[rowState]! : ra.transEmpty[rowState]!;
        if (nsr < 0) continue;
        const rc = ra.count[(x + 1) * ra.states + nsr]!;
        if (rc === 0) continue;
        const cs = colState[x]!;
        const nsc =
          v === FILLED ? ca.transFilled[cs]! : ca.transEmpty[cs]!;
        if (nsc < 0) continue;
        const cc = ca.count[(y + 1) * ca.states + nsc]!;
        if (cc === 0) continue;
        const score = rand === null ? rc * cc : rc * cc * (0.3 + 1.4 * rand());
        if (score > bestScore) {
          bestScore = score;
          bestV = v;
          bestNsr = nsr;
          bestNsc = nsc;
        }
      }
      if (bestV < 0) break;
      tried[d] = tried[d]! | (bestV === FILLED ? 1 : 2);
      if (++nodes > nodeCap) return { grid, solved: false, nodes };
      saveCol[d] = colState[x]!;
      saveRow[d] = rowState;
      colState[x] = bestNsc;
      grid[d] = bestV;
      d++;
      rowState = d % W === 0 ? 0 : bestNsr;
      advanced = true;
      break;
    }
    if (advanced && d < N && d % W === 0) {
      // A row just completed. Couple the lines with one exact propagation,
      // but only when this row was hard (many attempts): on easy rows the
      // propagation would mostly re-derive what the automata already know,
      // and its cost, paid per row completion, would swamp the search.
      const hardRow = nodes - rowStartNodes > 250;
      rowStartNodes = nodes;
      if (!hardRow) continue;
      const bp = boundaryPropagate();
      if (bp.solved) return { grid, solved: true, nodes };
      if (!bp.ok) {
        // The completed row dooms the grid: undo its last cell and let the
        // loop try that cell's next value.
        d--;
        colState[d % W] = saveCol[d]!;
        rowState = saveRow[d]!;
        unwindForced();
        continue;
      }
    }
    if (!advanced) {
      tried[d] = 0;
      d--;
      if (d >= 0) {
        colState[d % W] = saveCol[d]!;
        rowState = saveRow[d]!;
        unwindForced();
      }
    }
  }
  return { grid, solved: d === N, nodes };
}

// ---------------------------------------------------------------------------
// Driver: answer every instance of the set, in sorted id order
// ---------------------------------------------------------------------------

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = "";
    const base = y * puzzle.width;
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[base + x] === FILLED ? "#" : ".";
    }
    rows.push(row);
  }
  return rows.join("\n") + "\n";
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

// The set is processed in id order; the tiers grow with the id, so the
// small puzzles come first. Every cap below is a deterministic work
// budget (automaton attempts or line solves), never a clock reading, so
// two executions always write the same bytes. The caps are sized so the
// whole set finishes well inside the 60-second wall on one CPU: the
// engines that solve a tier are given room there, and the large puzzles,
// where only the probing search makes real progress, get a bounded slice
// each instead of starving the rest of the set.
// A global probing budget for the whole set, in line solves: per-puzzle
// caps are generous enough for the searches that succeed, but the global
// cap bounds the total work (and therefore the wall time) no matter how
// the individual draws behave.
let probeBudgetLeft = 1_100_000;

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(
    readFileSync(join(INPUT_DIR, id, "puzzle.txt"), "utf8"),
  );
  const area = puzzle.width * puzzle.height;
  let grid: Int8Array | null = null;

  if (area <= 2500) {
    // Small and mid-size puzzles: the automaton construction first (it
    // settles the dense small tiers in a few hundred attempts), then the
    // propagation + probing search, which is decisive at this size.
    const auto = solveByAutomaton(puzzle, 150_000 + area * 250);
    if (auto.solved) {
      grid = auto.grid;
    } else {
      const solver = new Solver(puzzle);
      grid = solver.solve(Math.min(600_000, probeBudgetLeft)).grid;
      probeBudgetLeft = Math.max(0, probeBudgetLeft - solver.work);
    }
  } else {
    // Large sparse puzzles: a short automaton attempt in case the draw is
    // kind, then the probing search with a bounded work slice.
    const auto = solveByAutomaton(puzzle, 150_000);
    if (auto.solved) {
      grid = auto.grid;
    } else {
      const solver = new Solver(puzzle);
      grid = solver.solve(Math.min(60_000, probeBudgetLeft)).grid;
      probeBudgetLeft = Math.max(0, probeBudgetLeft - solver.work);
    }
  }

  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, "solution.txt"), gridText(puzzle, grid));
}
