"""Command-line interface for E-Val."""

from __future__ import annotations

import argparse
import functools
import logging
import math
import pathlib
import re
import shutil
import sys
from collections.abc import Sequence

import tqdm

from e_val import analysis_engine
from e_val import analysis_query
from e_val import game as game_module
from e_val import sgf_parser

_LOGGER = logging.getLogger(__name__)

DEFAULT_KATAGO_PATH = "./katago_bin/katago"
DEFAULT_ANALYSIS_CONFIG = "./katago_bin/analysis_example.cfg"

_ASCII_INT_RE = re.compile(r"^-?\d+$", re.ASCII)
_RANGE_SPEC_RE = re.compile(r"^(\d+)-(\d+)(?::(\d+))?$", re.ASCII)


def parse_move_specs(specs: Sequence[str], max_turn: int) -> list[int]:
    """Parses move numbers and inclusive ranges into deduplicated turns.

    Accepts single non-negative ASCII integers (``"15"``), inclusive ranges
    (``"10-20"``), and stepped inclusive ranges (``"10-20:2"``). Preserves
    first-seen order while removing duplicates.

    Args:
        specs: Raw move specification strings from CLI arguments.
        max_turn: Maximum valid turn number (``game.num_turns``).

    Returns:
        Ordered list of unique valid turn numbers.

    Raises:
        ValueError: If any specification is malformed or out of bounds.
    """
    turns: list[int] = []
    seen: set[int] = set()

    def _add(turn: int) -> None:
        if not 0 <= turn <= max_turn:
            raise ValueError(
                f"Move number {turn} is out of range [0, {max_turn}]."
            )
        if turn not in seen:
            seen.add(turn)
            turns.append(turn)

    for raw_spec in specs:
        spec = raw_spec.strip()
        if not spec:
            raise ValueError("Empty move specification is not allowed.")

        range_match = _RANGE_SPEC_RE.match(spec)
        if range_match:
            start = int(range_match.group(1))
            end = int(range_match.group(2))
            step = int(range_match.group(3)) if range_match.group(3) else 1
            if step < 1:
                raise ValueError(
                    f"Range step must be >= 1 in move spec {raw_spec!r}."
                )
            if start > end:
                raise ValueError(
                    f"Range start ({start}) exceeds end ({end}) in move spec "
                    f"{raw_spec!r}."
                )
            for turn in range(start, end + 1, step):
                _add(turn)
            continue

        if not _ASCII_INT_RE.match(spec):
            raise ValueError(
                f"Invalid move specification {raw_spec!r}; expected a "
                "non-negative integer or range like '10-20' or '10-20:2'."
            )
        turn = int(spec)
        if turn < 0:
            raise ValueError(
                f"Move number {turn} must be non-negative "
                f"(valid: 0..{max_turn})."
            )
        _add(turn)

    return turns


def resolve_turns(
    game: game_module.Game,
    move_specs: Sequence[str],
    *,
    full_game: bool,
) -> list[int]:
    """Resolves the list of turns to analyze from CLI arguments.

    Args:
        game: Loaded game.
        move_specs: Positional move specifications.
        full_game: Whether ``--full-game`` was enabled.

    Returns:
        Non-empty list of valid turn numbers.

    Raises:
        ValueError: If arguments conflict or specify no turns.
    """
    if full_game and move_specs:
        raise ValueError(
            "Cannot combine -f/--full-game with explicit move numbers."
        )
    if full_game:
        if game.num_turns == 0:
            return [0]
        return list(range(1, game.num_turns + 1))
    if not move_specs:
        raise ValueError(
            "Specify at least one move number/range (e.g., 10 25 40-50) or "
            "pass -f/--full-game."
        )
    return parse_move_specs(move_specs, game.num_turns)


def build_argument_parser() -> argparse.ArgumentParser:
    """Constructs the E-Val CLI argument parser."""
    rules_list = ", ".join(sgf_parser.SUPPORTED_RULES)
    parser = argparse.ArgumentParser(
        prog="e-val",
        description=(
            "Generate SGF files or Anki decks with KataGo analysis variations "
            "from a base Go SGF file."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "sgf_file",
        help="Path to the input Go SGF file to analyze.",
    )
    parser.add_argument(
        "moves",
        nargs="*",
        default=argparse.SUPPRESS,
        metavar="move",
        help=(
            "One or more move numbers or inclusive ranges to analyze "
            "(e.g., 10 25 40-50 or 10-30:2). Turn 0 analyzes the initial "
            "position before move 1."
        ),
    )

    game_group = parser.add_argument_group("Game options")
    game_group.add_argument(
        "-r",
        "--rules",
        choices=sgf_parser.SUPPORTED_RULES,
        metavar="RULES",
        default=None,
        help=(
            "KataGo ruleset override. When omitted, inferred from the SGF RU "
            f"property or defaults to japanese. Choices: {rules_list}."
        ),
    )
    game_group.add_argument(
        "--komi",
        type=float,
        default=None,
        help=(
            "Explicit komi override (integer or half-integer in [-150, 150]). "
            "When omitted, uses SGF KM if valid."
        ),
    )
    game_group.add_argument(
        "--game-index",
        type=int,
        default=0,
        help="Zero-based game index when the input SGF is a multi-game file.",
    )
    game_group.add_argument(
        "-f",
        "--full-game",
        action="store_true",
        default=False,
        help="Analyze every move in the game (turns 1..N, or turn 0 if empty).",
    )

    engine_group = parser.add_argument_group("KataGo engine options")
    engine_group.add_argument(
        "-k",
        "--katago",
        default=DEFAULT_KATAGO_PATH,
        help=(
            "Path to the KataGo executable (or 'katago' on PATH). If the "
            "default path is missing, PATH is searched automatically."
        ),
    )
    engine_group.add_argument(
        "-a",
        "--analysis-config",
        default=DEFAULT_ANALYSIS_CONFIG,
        help=(
            "Path to the KataGo analysis config (.cfg) file. If the default "
            "path is missing, checks alongside the KataGo binary."
        ),
    )
    engine_group.add_argument(
        "-m",
        "--model",
        default=None,
        help=(
            "Path to a KataGo model (.bin.gz or .txt.gz). Auto-detected if "
            "omitted."
        ),
    )
    engine_group.add_argument(
        "--max-visits",
        type=int,
        default=None,
        help="Override KataGo maxVisits per analyzed turn.",
    )
    engine_group.add_argument(
        "--pv-len",
        type=int,
        default=None,
        help="Override KataGo analysisPVLen (maximum variation length).",
    )
    engine_group.add_argument(
        "--startup-timeout",
        type=float,
        default=analysis_engine.DEFAULT_STARTUP_TIMEOUT_SECS,
        help="Seconds to wait for KataGo to become ready before aborting.",
    )

    output_group = parser.add_argument_group("Output options")
    output_group.add_argument(
        "-o",
        "--out-dir",
        "--outDir",
        dest="out_dir",
        default=".",
        help="Directory to write generated SGF or Anki files (created if new).",
    )
    output_group.add_argument(
        "-v",
        "--anki",
        action="store_true",
        default=False,
        help="Output variations as Anki deck .txt files (one SGF per line).",
    )
    output_group.add_argument(
        "-t",
        "--truncate",
        action="store_true",
        default=False,
        help=(
            "Flatten moves prior to each analyzed turn into root setup stones."
        ),
    )
    output_group.add_argument(
        "--max-variations",
        type=int,
        default=None,
        help="Maximum number of KataGo variations to export per turn.",
    )
    output_group.add_argument(
        "--min-visits",
        type=int,
        default=None,
        help="Minimum KataGo visits required for a variation to be exported.",
    )

    ux_group = parser.add_argument_group("Diagnostics")
    ux_group.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help=(
            "Parse and validate the SGF and requested turns, print a summary, "
            "and exit without launching KataGo."
        ),
    )
    verbosity = ux_group.add_mutually_exclusive_group()
    verbosity.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable debug logging (including KataGo engine stderr logs).",
    )
    verbosity.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress informational output and progress bars.",
    )

    return parser


def _configure_logging(*, verbose: bool, quiet: bool) -> None:
    """Configures root logging verbosity."""
    if verbose:
        level = logging.DEBUG
    elif quiet:
        level = logging.ERROR
    else:
        level = logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
        force=True,
    )


def _format_game_summary(
    game: game_module.Game,
    turns: Sequence[int] | None,
    *,
    model_path: pathlib.Path | None = None,
) -> str:
    """Formats a concise human-readable summary of a parsed Go game."""
    meta = game.metadata
    black = meta.black_player or "Unknown"
    if meta.black_rank:
        black = f"{black} ({meta.black_rank})"
    white = meta.white_player or "Unknown"
    if meta.white_rank:
        white = f"{white} ({meta.white_rank})"
    komi_str = f"{game.komi:g}" if game.komi is not None else "default"

    lines = [
        f"SGF: {game.source_path}",
        f"Players: Black={black} vs White={white}",
        (
            f"Board: {game.board_size}x{game.board_size} | "
            f"Rules: {game.rules} | Komi: {komi_str} | "
            f"Initial stones: {len(game.parsed.initial_stones)} | "
            f"Moves: {game.num_turns}"
        ),
    ]
    if meta.result:
        lines.append(f"Result: {meta.result}")
    if turns is not None:
        preview = ", ".join(str(t) for t in turns[:15])
        if len(turns) > 15:
            preview += f", ... ({len(turns)} total)"
        lines.append(f"Turns selected: {preview}")
    if model_path is not None:
        lines.append(f"Model: {model_path}")
    return "\n".join(lines)


def _resolve_default_katago_path(katago_arg: str) -> str:
    """Resolves the KataGo executable path with a ``PATH`` default fallback."""
    if (
        katago_arg == DEFAULT_KATAGO_PATH
        and not pathlib.Path(katago_arg).is_file()
    ):
        on_path = shutil.which("katago")
        if on_path:
            return str(pathlib.Path(on_path).absolute())
    return analysis_engine.resolve_katago_executable(katago_arg)


def _resolve_default_config_path(config_arg: str, katago_exec: str) -> str:
    """Checks beside the KataGo binary if the default config path is absent."""
    if (
        config_arg == DEFAULT_ANALYSIS_CONFIG
        and not pathlib.Path(config_arg).is_file()
    ):
        sibling = pathlib.Path(katago_exec).parent / "analysis_example.cfg"
        if sibling.is_file():
            return str(sibling)
    return config_arg


def _validate_positive_optional(name: str, value: int | None) -> None:
    if value is not None and value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")


def _validate_cli_args(args: argparse.Namespace) -> None:
    """Validates numeric and path CLI options prior to loading SGF/KataGo."""
    _validate_positive_optional("--max-visits", args.max_visits)
    _validate_positive_optional("--pv-len", args.pv_len)
    _validate_positive_optional("--max-variations", args.max_variations)
    _validate_positive_optional("--min-visits", args.min_visits)
    if args.game_index < 0:
        raise ValueError(
            f"--game-index must be non-negative, got {args.game_index}."
        )
    if (
        not math.isfinite(args.startup_timeout)
        or args.startup_timeout <= 0
        or args.startup_timeout > analysis_engine.MAX_STARTUP_TIMEOUT_SECS
    ):
        max_timeout = analysis_engine.MAX_STARTUP_TIMEOUT_SECS
        raise ValueError(
            "--startup-timeout must be a finite number in "
            f"(0, {max_timeout:g}], got {args.startup_timeout!r}."
        )
    if not str(args.out_dir).strip():
        raise ValueError("--out-dir must not be empty.")


def _build_queries(
    game: game_module.Game,
    turns: Sequence[int],
    stem: str,
    *,
    max_visits: int | None,
    pv_len: int | None,
) -> list[analysis_query.AnalysisQuery]:
    """Builds batched standard and flattened queries for the requested turns."""
    standard_turns: list[int] = []
    flattened_turns: list[int] = []
    for turn in turns:
        if game.parsed.requires_flattened_history(turn):
            flattened_turns.append(turn)
        else:
            standard_turns.append(turn)

    queries: list[analysis_query.AnalysisQuery] = []
    if standard_turns:
        queries.append(
            analysis_query.AnalysisQuery(
                query_id=f"{stem}_batch",
                game=game,
                turns=standard_turns,
                max_visits=max_visits,
                analysis_pv_len=pv_len,
            )
        )
    for turn in flattened_turns:
        queries.append(
            analysis_query.AnalysisQuery.from_flattened_turn(
                query_id=f"{stem}_flat_{turn}",
                game=game,
                turn=turn,
                max_visits=max_visits,
                analysis_pv_len=pv_len,
            )
        )
    return queries


def _export_completed_turn(
    completed_turn: int,
    *,
    active_query: analysis_query.AnalysisQuery,
    args: argparse.Namespace,
    out_dir: pathlib.Path,
    output_stem: str,
    written_files: list[pathlib.Path],
    progress: tqdm.tqdm[None],
) -> None:
    """Exports a single completed turn to SGF or Anki and advances progress."""
    if args.anki:
        written = active_query.write_anki(
            completed_turn,
            out_dir,
            output_stem,
            truncate=args.truncate,
            max_variations=args.max_variations,
            min_visits=args.min_visits,
        )
    else:
        written = active_query.write_sgf(
            completed_turn,
            out_dir,
            output_stem,
            truncate=args.truncate,
            max_variations=args.max_variations,
            min_visits=args.min_visits,
        )
    written_files.append(written)
    progress.update(1)


def _execute_analysis(
    game: game_module.Game,
    turns: Sequence[int],
    args: argparse.Namespace,
) -> list[pathlib.Path]:
    """Runs KataGo over ``turns`` and exports all generated files."""
    sgf_stem = pathlib.Path(args.sgf_file).stem or "game"
    output_stem = (
        f"{sgf_stem}_g{args.game_index}" if args.game_index > 0 else sgf_stem
    )
    out_dir = pathlib.Path(args.out_dir)
    queries = _build_queries(
        game,
        turns,
        output_stem,
        max_visits=args.max_visits,
        pv_len=args.pv_len,
    )

    katago_exec = _resolve_default_katago_path(args.katago)
    config_path = _resolve_default_config_path(
        args.analysis_config, katago_exec
    )
    model_path = analysis_engine.find_model_path(args.model, katago_exec)
    written_files: list[pathlib.Path] = []

    if not args.quiet:
        print(_format_game_summary(game, turns, model_path=model_path))

    with (
        analysis_engine.AnalysisEngine(
            katago_exec,
            config_path,
            model_path,
            startup_timeout=args.startup_timeout,
        ) as engine,
        tqdm.tqdm(
            total=len(turns),
            desc="Analyzing turns",
            unit="turn",
            disable=args.quiet,
        ) as progress,
    ):
        for query in queries:
            callback = functools.partial(
                _export_completed_turn,
                active_query=query,
                args=args,
                out_dir=out_dir,
                output_stem=output_stem,
                written_files=written_files,
                progress=progress,
            )
            engine.analyze(query, on_turn_complete=callback)

    return written_files


def _parse_cli_args(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None,
) -> argparse.Namespace:
    """Parses CLI arguments and keeps standalone ``--`` behavior."""
    raw_args = sys.argv[1:] if argv is None else argv
    if "--" in raw_args:
        # parse_intermixed_args alters "--" on some Python 3.10-3.13 releases.
        return parser.parse_args(raw_args)
    return parser.parse_intermixed_args(raw_args)


def run(argv: Sequence[str] | None = None) -> int:
    """Executes the E-Val CLI workflow and returns a POSIX exit code.

    Args:
        argv: Optional sequence of CLI arguments (defaults to ``sys.argv[1:]``).

    Returns:
        POSIX exit code (``0`` on success, ``1`` on operational error,
        ``130`` on keyboard interrupt).
    """
    parser = build_argument_parser()
    args = _parse_cli_args(parser, argv)
    moves: list[str] = list(getattr(args, "moves", []))
    _configure_logging(verbose=args.verbose, quiet=args.quiet)

    try:
        _validate_cli_args(args)
        game = game_module.Game.from_sgf_file(
            args.sgf_file,
            rules=args.rules,
            komi=args.komi,
            game_index=args.game_index,
        )

        rules_raw = game.metadata.rules_raw
        suppressed_rules_warning = (
            sgf_parser.format_unsupported_rules_warning(rules_raw)
            if args.rules is not None and rules_raw is not None
            else None
        )
        for warning in game.parsed.warnings:
            if warning != suppressed_rules_warning:
                _LOGGER.warning("%s", warning)

        if args.dry_run:
            dry_turns = (
                resolve_turns(game, moves, full_game=args.full_game)
                if (args.full_game or moves)
                else None
            )
            print(_format_game_summary(game, dry_turns))
            return 0

        turns = resolve_turns(game, moves, full_game=args.full_game)
        written_files = _execute_analysis(game, turns, args)

        if not args.quiet:
            out_dir = pathlib.Path(args.out_dir)
            print(
                f"Done: wrote {len(written_files)} file(s) to "
                f"{out_dir.resolve()}."
            )
        return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user; shutting down.", file=sys.stderr)
        return 130
    except (
        OSError,
        sgf_parser.SgfParseError,
        analysis_engine.AnalysisEngineError,
        ValueError,
    ) as exc:
        if args.verbose:
            _LOGGER.exception("E-Val failed")
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


def main() -> None:
    """Console script entry point."""
    sys.exit(run())


if __name__ == "__main__":
    main()
