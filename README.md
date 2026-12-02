# nonogram-solver-01

A nonogram solver built for the make.fun bounty "Build the best nonogram solver"
(nonogram-solver-01-run-20261202).

## Run

Node 22 runs `node main.ts` (the entry file is `main.ts`, plain JavaScript syntax,
no dependencies). It reads puzzles from `$MAKEFUN_INPUT_DIR` (default `/input`),
each instance folder holding a `puzzle.txt`, and writes `solution.txt`
('#' filled, '.' empty) into the matching folder under `$MAKEFUN_OUTPUT_DIR`
(default `/output`).

## Approach

- Exact line analysis with forward/backward DP (per-cell support counts)
- Belief-propagation decimation as a front end for large puzzles
- Complete backtracking search with probing for the remaining core
- Deterministic work budgets (no wall-clock cutoffs in normal operation)
