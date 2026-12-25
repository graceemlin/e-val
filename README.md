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

Run via the installed `e-val` command, `python3 -m e_val`, or directly with
`python3 e-val.py`:

```bash
# Inspect an SGF without launching KataGo
python3 e-val.py --dry-run game.sgf

# Analyze specific moves and inclusive ranges
python3 e-val.py game.sgf 15 30 45-50 -o output/

# Analyze every move in a game with a visit cap and truncated SGFs
python3 e-val.py -f -t --max-visits 200 --max-variations 5 game.sgf -o study/

# Export variations as Anki deck files
python3 e-val.py -v -t game.sgf 42 88 -o anki_decks/

# Override rules, komi, and KataGo paths
python3 e-val.py -r chinese --komi 7.5 -k /usr/local/bin/katago \
  -a ./analysis.cfg -m ./model.bin.gz game.sgf 20
```

Run `python3 e-val.py -h` to see all available options:

| Option | Description |
| --- | --- |
| `sgf_file` | Input SGF file to analyze |
| `move ...` | Move numbers or ranges (`10`, `10-20`, `10-20:2`; `0` = initial position) |
| `-f, --full-game` | Analyze turns `1..N` (or turn `0` if empty); cannot be combined with explicit `move` args |
| `-r, --rules RULES` | Override KataGo ruleset (`japanese`, `chinese`, `chinese-ogs`, `chinese-kgs`, `tromp-taylor`, `korean`, `stone-scoring`, `aga`, `bga`, `new-zealand`, `ancient-area`, `ancient-territory`). Inferred from SGF `RU` or defaults to `japanese` |
| `--komi KOMI` | Override komi (integer or half-integer in `[-150, 150]`). Uses SGF `KM` when valid |
| `--game-index N` | Select a game from a multi-game SGF collection (default: `0`) |
| `-k, --katago PATH` | Path to KataGo executable (default: `./katago_bin/katago`, falling back to `PATH`) |
| `-a, --analysis-config PATH` | Path to KataGo analysis `.cfg` file (default: `./katago_bin/analysis_example.cfg`, falling back to KataGo's directory) |
| `-m, --model PATH` | Path to KataGo model (auto-detected if omitted) |
| `--max-visits N` | Override KataGo `maxVisits` per turn |
| `--pv-len N` | Override KataGo `analysisPVLen` |
| `--startup-timeout SECS` | Seconds to wait for KataGo startup readiness (default: `120.0`) |
| `-o, --out-dir DIR` | Output directory, created automatically (default: `.`; `--outDir` alias supported) |
| `-v, --anki` | Export Anki deck `*_deck.txt` files (one SGF per line) |
| `-t, --truncate` | Flatten moves prior to each analyzed turn into root setup stones |
| `--max-variations N` | Limit number of exported variations per turn |
| `--min-visits N` | Only export variations with at least this many visits |
| `--dry-run` | Parse SGF and show summary without launching KataGo |
| `--verbose / --quiet` | Increase or suppress diagnostic output |

## Development

Install development tools and run the test suite and linters:

```bash
pip install -e ".[dev]"
pytest
ruff check .
mypy e_val
```
