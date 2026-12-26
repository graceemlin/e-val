# E-Val

[![CI](https://github.com/graceemlin/e-val/actions/workflows/ci.yml/badge.svg)](https://github.com/graceemlin/e-val/actions/workflows/ci.yml)

CLI tool to analyze Go (Baduk / Weiqi) SGF files with KataGo's Parallel
Analysis Engine and export annotated variation SGFs or Anki study decks.

## Features

- **Resilient SGF FF[4] parsing**: No KataGo git submodule or `numpy`
  required. Handles UTF-8/BOM/UTF-16/GBK/GB18030/Shift-JIS/EUC-KR/Latin-1
  charsets, missing player metadata, square boards from 2x2 to 25x25,
  `SZ[N:N]`, pass moves (`B[]`, `B[tt]`), comment-only nodes, root moves,
  handicap games, `PL` properties, multi-game SGF collections (including mixed
  charsets), and mid-game `AB`/`AW`/`AE` setup edits.
- **Parallel KataGo batching**: Submits requested turns together so KataGo
  can batch positions on GPU/CPU rather than analyzing one turn at a time.
- **Flexible move selection**: Specify single moves (`10 25`), inclusive
  ranges (`40-50`), stepped ranges (`10-30:2`), turn `0` (initial position),
  or `-f`/`--full-game`.
- **Clean output**: Exports UTF-8 SGFs with readable winrate/score/visit
  comments, optional board truncation (`-t`/`--truncate`), variation limits
  (`--max-variations`, `--min-visits`), and single-line Anki decks
  (`-v`/`--anki`).
- **Fast validation**: Validates SGFs and move numbers before starting KataGo,
  and supports `--dry-run` to inspect any SGF without KataGo installed.

## Setup

Install Python dependencies (Python 3.10+):

```bash
pip install -e .
```

Or install runtime dependencies directly:

```bash
pip install sgfmill tqdm
```

Download a [KataGo](https://github.com/lightvector/KataGo/releases) binary and
neural network model (`.bin.gz` or `.txt.gz`). Placing the binary,
`analysis_example.cfg`, and a model inside `./katago_bin/` matches the default
CLI options (a `katago` executable on your `PATH`, plus a sibling
`analysis_example.cfg` and model alongside it, are also detected
automatically).

## Usage

Run using the installed `e-val` command, `python3 -m e_val`, or directly with
`python3 e-val.py`:

```bash
# Inspect an SGF without launching KataGo
e-val --dry-run game.sgf

# Analyze specific moves and inclusive ranges
e-val game.sgf 15 30 45-50 -o output/

# Analyze every move in a game with a visit cap and truncated SGFs
e-val -f -t --max-visits 200 --max-variations 5 game.sgf -o study/

# Export variations as Anki deck files
e-val -v -t game.sgf 42 88 -o anki_decks/

# Override rules, komi, and KataGo paths
e-val -r chinese --komi 7.5 -k /usr/local/bin/katago \
  -a ./analysis.cfg -m ./model.bin.gz game.sgf 20
```

Run `e-val -h` to see all options. Turn `0` analyzes the initial position
before move 1, `-v` exports Anki decks, and `--outDir` is an alias for
`--out-dir`.

Exported winrates and score leads use KataGo's configured
`reportAnalysisWinratesAs` perspective.

## Development

Install development tools and run the test suite and linters:

```bash
pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
mypy e_val
```
