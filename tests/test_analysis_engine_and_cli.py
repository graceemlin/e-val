"""Integration tests for AnalysisEngine and CLI using a mock KataGo binary."""

from __future__ import annotations

import logging
import os
import pathlib
import stat
import subprocess
import sys
import textwrap
import threading
from collections.abc import Iterator
from typing import Any

import pytest
from sgfmill import sgf

from e_val import analysis_engine
from e_val import analysis_query
from e_val import cli
from e_val import game as game_module
from e_val import sgf_parser


def _write_mock_katago(
    tmp_path: pathlib.Path,
    *,
    mode: str = "normal",
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Creates an executable mock KataGo script, config, and model file."""
    bin_dir = tmp_path / "katago_bin"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / f"mock_katago_{mode}.py"
    cfg = bin_dir / "analysis.cfg"
    model = bin_dir / "kata1-b18c384-test.bin.gz"
    cfg.write_text("# dummy config\n", encoding="utf-8")
    model.write_bytes(b"dummy-model")

    if mode == "normal":
        body = textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json
            import sys

            print("KataGo v1.14 mock starting...", file=sys.stderr, flush=True)
            print(
                "Started, ready to begin handling requests",
                file=sys.stderr,
                flush=True,
            )

            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                req = json.loads(line)
                qid = req["id"]
                turns = req.get("analyzeTurns", [0])
                moves = req.get("moves", [])
                init_pla = req.get("initialPlayer", "B")

                # Interleave stderr log and warning to verify stream isolation.
                print(
                    f"Analyzing query {{qid}} ({{len(turns)}} turns)",
                    file=sys.stderr,
                    flush=True,
                )
                print(
                    json.dumps({{
                        "id": qid,
                        "field": "rules",
                        "warning": "mock informational warning",
                    }}),
                    flush=True,
                )

                # Emit results in reverse order + an interim isDuringSearch msg.
                for turn in reversed(turns):
                    if turn < len(moves):
                        to_play = moves[turn][0]
                    elif turn == 0:
                        to_play = init_pla
                    else:
                        to_play = "W" if moves[turn - 1][0] == "B" else "B"

                    interim = {{
                        "id": qid,
                        "turnNumber": turn,
                        "isDuringSearch": True,
                        "rootInfo": {{"winrate": 0.1, "scoreLead": -9.0}},
                        "moveInfos": [],
                    }}
                    print(json.dumps(interim), flush=True)

                    final = {{
                        "id": qid,
                        "turnNumber": turn,
                        "isDuringSearch": False,
                        "rootInfo": {{
                            "currentPlayer": to_play,
                            "winrate": 0.52,
                            "scoreLead": 0.8,
                            "visits": 100,
                        }},
                        "moveInfos": [
                            {{
                                "move": "C3",
                                "order": 0,
                                "visits": 80,
                                "winrate": 0.55,
                                "scoreLead": 1.3,
                                "pv": ["C3", "G7"],
                            }},
                            {{
                                "move": "G3",
                                "order": 1,
                                "visits": 20,
                                "winrate": 0.49,
                                "scoreLead": -0.2,
                                "pv": ["G3"],
                            }},
                        ],
                    }}
                    print(json.dumps(final), flush=True)
            """
        )
    elif mode == "crash_startup":
        body = textwrap.dedent(
            f"""\
            #!{sys.executable}
            import sys
            print("Fatal: bad neural net file", file=sys.stderr, flush=True)
            sys.exit(2)
            """
        )
    elif mode == "error_response":
        body = textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json
            import sys
            print(
                "Started, ready to begin handling requests",
                file=sys.stderr,
                flush=True,
            )
            for line in sys.stdin:
                req = json.loads(line)
                print(
                    json.dumps({{
                        "id": req["id"],
                        "field": "komi",
                        "error": "invalid mock komi",
                    }}),
                    flush=True,
                )
            """
        )
    elif mode == "timeout":
        body = textwrap.dedent(
            f"""\
            #!{sys.executable}
            import sys
            import time
            print("Loading weights slowly...", file=sys.stderr, flush=True)
            time.sleep(30)
            """
        )
    else:
        raise ValueError(f"Unknown mock mode: {mode}")

    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script, cfg, model


def test_find_model_path_auto_detection(tmp_path: pathlib.Path) -> None:
    katago_dir = tmp_path / "engine"
    katago_dir.mkdir()
    fake_bin = katago_dir / "katago"
    fake_bin.write_text("", encoding="utf-8")

    # Supports g170 and kata1 models, preferring kata1.
    g170 = katago_dir / "g170-b30.bin.gz"
    g170.write_bytes(b"g170")
    assert analysis_engine.find_model_path(None, fake_bin) == g170

    kata1 = katago_dir / "kata1-b18.bin.gz"
    kata1.write_bytes(b"kata1")
    assert analysis_engine.find_model_path(None, fake_bin) == kata1


def test_engine_normal_multi_turn_and_stream_isolation(
    tmp_path: pathlib.Path,
) -> None:
    katago, cfg, model = _write_mock_katago(tmp_path, mode="normal")
    parsed = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9];B[ee];W[cc];B[gg])")
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("batch", game, turns=[1, 2, 3])
    completed: list[int] = []

    with analysis_engine.AnalysisEngine(katago, cfg, model) as engine:
        engine.analyze(query, on_turn_complete=completed.append)

    # Mock emitted in reverse order, all 3 turns captured, interim skipped!
    assert completed == [3, 2, 1]
    assert query.has_all_results()
    assert query.result_for_turn(1)["rootInfo"]["winrate"] == 0.52


def test_engine_startup_crash_does_not_hang(tmp_path: pathlib.Path) -> None:
    katago, cfg, model = _write_mock_katago(tmp_path, mode="crash_startup")
    with pytest.raises(
        analysis_engine.AnalysisEngineError, match="bad neural net file"
    ):
        analysis_engine.AnalysisEngine(katago, cfg, model, startup_timeout=5.0)


def test_engine_startup_timeout(tmp_path: pathlib.Path) -> None:
    katago, cfg, model = _write_mock_katago(tmp_path, mode="timeout")
    with pytest.raises(analysis_engine.AnalysisEngineError, match="Timed out"):
        analysis_engine.AnalysisEngine(katago, cfg, model, startup_timeout=0.3)


def test_engine_katago_error_json_raises(tmp_path: pathlib.Path) -> None:
    katago, cfg, model = _write_mock_katago(tmp_path, mode="error_response")
    parsed = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9];B[ee])")
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("err_q", game, turns=[1])

    with (
        analysis_engine.AnalysisEngine(katago, cfg, model) as engine,
        pytest.raises(
            analysis_engine.AnalysisEngineError, match="invalid mock komi"
        ),
    ):
        engine.analyze(query)


def test_parse_move_specs() -> None:
    assert cli.parse_move_specs(["5", "1-3", "2", "6-10:2"], 10) == [
        5,
        1,
        2,
        3,
        6,
        8,
        10,
    ]
    with pytest.raises(ValueError, match="out of range"):
        cli.parse_move_specs(["11"], 10)
    with pytest.raises(ValueError, match="non-negative"):
        cli.parse_move_specs(["-1"], 10)
    with pytest.raises(ValueError, match="exceeds end"):
        cli.parse_move_specs(["5-2"], 10)
    with pytest.raises(ValueError, match="step"):
        cli.parse_move_specs(["1-5:0"], 10)
    with pytest.raises(ValueError, match="Invalid move"):
        cli.parse_move_specs(["abc"], 10)


def test_cli_dry_run_and_validation(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sgf_file = tmp_path / "sub.dir" / "my.game.sgf"
    sgf_file.parent.mkdir()
    sgf_file.write_bytes(
        b"(;GM[1]SZ[9]PB[Alice]PW[Bob]RU[chinese]KM[7.5];B[ee];W[cc];B[gg])"
    )

    rc = cli.run(["--dry-run", str(sgf_file), "1-3:2"])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Alice" in stdout
    assert "9x9" in stdout
    assert "Rules: chinese" in stdout
    assert "Turns selected: 1, 3" in stdout

    # Missing moves without --full-game fails fast without KataGo.
    assert cli.run([str(sgf_file)]) == 1
    # Combining --full-game and explicit moves fails fast.
    assert cli.run(["--full-game", str(sgf_file), "1"]) == 1
    # Out-of-range move fails fast.
    assert cli.run([str(sgf_file), "99"]) == 1


def test_cli_end_to_end_sgf_anki_and_midgame_setup(
    tmp_path: pathlib.Path,
) -> None:
    katago, cfg, model = _write_mock_katago(tmp_path, mode="normal")

    # Dot in directory name AND dot in filename to verify basename fix!
    sgf_dir = tmp_path / "folder.v1"
    sgf_dir.mkdir()
    sgf_file = sgf_dir / "match.final.sgf"
    sgf_file.write_bytes(b"(;GM[1]SZ[9]KM[6.5];B[ee];AB[cc]AE[ee];W[gg];B[cg])")

    out_sgf = tmp_path / "out_sgf"
    rc = cli.run(
        [
            "-k",
            str(katago),
            "-a",
            str(cfg),
            "-m",
            str(model),
            "--outDir",  # Verify legacy alias still works.
            str(out_sgf),
            "-t",
            "--max-variations",
            "1",
            "--min-visits",
            "50",
            "--quiet",
            str(sgf_file),
            "1-3",
        ]
    )
    assert rc == 0
    for turn in (1, 2, 3):
        expected = out_sgf / f"match.final_q{turn}.sgf"
        assert expected.is_file()
        parsed_out = sgf.Sgf_game.from_bytes(expected.read_bytes())
        target = parsed_out.get_main_sequence()[1]
        assert len(target) == 1
        assert target[0].get_move()[1] == (2, 2)  # C3

    # Full-game Anki deck export (auto-detecting model from katago parent dir!).
    out_anki = tmp_path / "out_anki"
    rc_anki = cli.run(
        [
            "-k",
            str(katago),
            "-a",
            str(cfg),
            "-o",
            str(out_anki),
            "-f",
            "-v",
            "--quiet",
            str(sgf_file),
        ]
    )
    assert rc_anki == 0
    assert (out_anki / "match.final_q1_deck.txt").is_file()
    assert (out_anki / "match.final_q2_deck.txt").is_file()
    assert (out_anki / "match.final_q3_deck.txt").is_file()
    # Ensure cwd didn't get polluted.
    assert os.path.exists(model)


def test_cli_edge_errors_and_ascii_move_specs(tmp_path: pathlib.Path) -> None:
    sgf_file = tmp_path / "game.sgf"
    sgf_file.write_bytes(b"(;GM[1]SZ[9];B[ee];W[cc])")
    katago, cfg, model = _write_mock_katago(tmp_path, mode="normal")

    # --out-dir pointing to an existing regular file must fail cleanly (not
    # raise an uncaught FileExistsError).
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("file", encoding="utf-8")
    assert (
        cli.run(
            [
                "-k",
                str(katago),
                "-a",
                str(cfg),
                "-m",
                str(model),
                "-o",
                str(blocking_file),
                "--quiet",
                str(sgf_file),
                "1",
            ]
        )
        == 1
    )

    # Empty --out-dir, non-finite --startup-timeout, negative --game-index.
    assert cli.run(["--dry-run", "-o", "", str(sgf_file)]) == 1
    assert (
        cli.run(["--dry-run", "--startup-timeout", "nan", str(sgf_file)]) == 1
    )
    assert (
        cli.run(["--dry-run", "--startup-timeout", "inf", str(sgf_file)]) == 1
    )
    assert cli.run(["--dry-run", "--game-index", "-1", str(sgf_file)]) == 1

    # Non-ASCII digits and '+' prefix rejected.
    with pytest.raises(ValueError, match="Invalid move"):
        cli.parse_move_specs(["+1"], 5)
    with pytest.raises(ValueError, match="Invalid move"):
        cli.parse_move_specs(["\u0661"], 5)


def test_engine_rejects_invalid_timeout_and_guards_pipelined_queries(
    tmp_path: pathlib.Path,
) -> None:
    katago, cfg, model = _write_mock_katago(tmp_path, mode="normal")
    for bad_timeout in (float("nan"), float("inf"), 0.0, -1.0, 1e9):
        with pytest.raises(ValueError, match="startup_timeout"):
            analysis_engine.AnalysisEngine(
                katago, cfg, model, startup_timeout=bad_timeout
            )

    parsed = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9];B[ee];W[cc])")
    game = game_module.Game.from_parsed(parsed)
    q1 = analysis_query.AnalysisQuery("q1", game, turns=[1])
    q2 = analysis_query.AnalysisQuery("q2", game, turns=[2])
    q2_turns: list[int] = []

    with analysis_engine.AnalysisEngine(katago, cfg, model) as engine:
        engine.submit_query(q1)
        engine.analyze(q2, on_turn_complete=q2_turns.append)

    # Callback for q2 must ONLY fire for q2's turn 2, never q1's turn 1.
    assert q2_turns == [2]
    assert q1.has_all_results()
    assert q2.has_all_results()


def test_entrypoint_script_and_module_execution_from_tmp(
    tmp_path: pathlib.Path,
) -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    sgf_file = tmp_path / "sample.sgf"
    sgf_file.write_bytes(b"(;GM[1]SZ[9]PB[A]PW[B];B[ee];W[cc])")

    res_script = subprocess.run(
        [
            sys.executable,
            str(repo_root / "e-val.py"),
            "--dry-run",
            str(sgf_file),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_script.returncode == 0
    assert "9x9" in res_script.stdout

    env = dict(os.environ, PYTHONPATH=str(repo_root))
    res_mod = subprocess.run(
        [sys.executable, "-m", "e_val", "--dry-run", str(sgf_file)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_mod.returncode == 0
    assert "9x9" in res_mod.stdout


def test_resolve_katago_path_explicit_bare_collision_and_default(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_dir = tmp_path / "cwd"
    path_dir = tmp_path / "path_bin"
    cwd_dir.mkdir()
    path_dir.mkdir()
    cwd_bin = cwd_dir / "katago"
    path_bin = path_dir / "katago"
    cwd_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    path_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    cwd_bin.chmod(cwd_bin.stat().st_mode | stat.S_IEXEC)
    path_bin.chmod(path_bin.stat().st_mode | stat.S_IEXEC)

    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("PATH", str(path_dir))

    # Fails without the fix: "./katago" dropped "./" and "katago" ran cwd.
    assert analysis_engine.resolve_katago_executable("./katago") == str(cwd_bin)
    from_path_obj = analysis_engine.resolve_katago_executable(
        pathlib.Path("./katago")
    )
    assert from_path_obj == str(cwd_bin)
    assert analysis_engine.resolve_katago_executable("katago") == str(path_bin)

    monkeypatch.setenv("PATH", "")
    with pytest.raises(analysis_engine.AnalysisEngineError, match="not found"):
        analysis_engine.resolve_katago_executable("katago")

    # Default path prefers ./katago_bin/katago and falls back to PATH.
    monkeypatch.setenv("PATH", str(path_dir))
    resolved = cli._resolve_default_katago_path(cli.DEFAULT_KATAGO_PATH)
    assert resolved == str(path_bin)
    default_dir = cwd_dir / "katago_bin"
    default_dir.mkdir()
    default_bin = default_dir / "katago"
    default_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    resolved = cli._resolve_default_katago_path(cli.DEFAULT_KATAGO_PATH)
    assert resolved == str(default_bin)

    default_bin.unlink()
    monkeypatch.setenv("PATH", "")
    with pytest.raises(
        analysis_engine.AnalysisEngineError, match="katago_bin/katago"
    ):
        cli._resolve_default_katago_path(cli.DEFAULT_KATAGO_PATH)


def test_cli_shares_resolved_katago_for_config_model_and_symlink(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_script, _, _ = _write_mock_katago(src_dir, mode="normal")
    work_dir = tmp_path / "work"
    path_dir = tmp_path / "path_bin"
    real_dir = tmp_path / "real_bin"
    link_dir = work_dir / "link_bin"
    for directory in (work_dir, path_dir, real_dir, link_dir):
        directory.mkdir(parents=True)

    path_bin = path_dir / "katago"
    path_bin.write_bytes(src_script.read_bytes())
    path_bin.chmod(path_bin.stat().st_mode | stat.S_IEXEC)
    path_cfg = path_dir / "analysis_example.cfg"
    path_cfg.write_text("# cfg\n", encoding="utf-8")
    (path_dir / "kata1-b18-path.bin.gz").write_bytes(b"m")

    real_bin = real_dir / "katago"
    real_bin.write_bytes(src_script.read_bytes())
    real_bin.chmod(real_bin.stat().st_mode | stat.S_IEXEC)
    link_bin = link_dir / "katago"
    link_bin.symlink_to(real_bin)
    link_cfg = link_dir / "analysis_example.cfg"
    link_cfg.write_text("# link cfg\n", encoding="utf-8")
    link_model = link_dir / "kata1-b18-link.bin.gz"
    link_model.write_bytes(b"m")

    sgf_file = work_dir / "game.sgf"
    sgf_file.write_bytes(b"(;GM[1]SZ[9];B[ee])")
    monkeypatch.chdir(work_dir)
    monkeypatch.setenv("PATH", str(path_dir))

    # Fails without the fix: bare "katago" missed sibling config on PATH.
    resolved_exec = cli._resolve_default_katago_path("katago")
    resolved_cfg = cli._resolve_default_config_path(
        cli.DEFAULT_ANALYSIS_CONFIG, resolved_exec
    )
    assert resolved_cfg == str(path_cfg)
    rc_path = cli.run(
        ["-k", "katago", "-o", "out1", "--quiet", "game.sgf", "1"]
    )
    assert rc_path == 0

    launched: list[list[str]] = []
    real_popen = subprocess.Popen

    def _record_popen(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        launched.append(cmd)
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _record_popen)
    rc_link = cli.run(
        [
            "-k",
            "./link_bin/katago",
            "-o",
            "out2",
            "--quiet",
            "game.sgf",
            "1",
        ]
    )
    assert rc_link == 0
    assert launched == [
        [
            str(link_bin),
            "analysis",
            "-config",
            str(link_cfg),
            "-model",
            str(link_model),
        ]
    ]


def test_parse_cli_args_intermixed_and_delimiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = cli.build_argument_parser()

    # Fails without the fix: intermixed moves raised parse errors.
    after_opt = cli._parse_cli_args(parser, ["g.sgf", "-o", "out", "10", "20"])
    assert after_opt.sgf_file == "g.sgf"
    assert after_opt.out_dir == "out"
    assert list(getattr(after_opt, "moves", [])) == ["10", "20"]

    split_opt = cli._parse_cli_args(parser, ["g.sgf", "10", "-o", "out", "20"])
    assert split_opt.sgf_file == "g.sgf"
    assert split_opt.out_dir == "out"
    assert list(getattr(split_opt, "moves", [])) == ["10", "20"]

    dash_help = cli._parse_cli_args(parser, ["--", "-h", "10"])
    assert dash_help.sgf_file == "-h"
    assert list(getattr(dash_help, "moves", [])) == ["10"]

    opt_delim = cli._parse_cli_args(parser, ["-o", "out", "--", "-g.sgf", "10"])
    assert opt_delim.out_dir == "out"
    assert opt_delim.sgf_file == "-g.sgf"
    assert list(getattr(opt_delim, "moves", [])) == ["10"]

    with pytest.raises(SystemExit) as help_exc:
        cli._parse_cli_args(parser, ["-h"])
    assert help_exc.value.code == 0

    neg_komi = cli._parse_cli_args(parser, ["--komi", "-0.5", "g.sgf"])
    assert neg_komi.komi == -0.5
    assert list(getattr(neg_komi, "moves", [])) == []

    with pytest.raises(SystemExit) as mutex_exc:
        cli._parse_cli_args(parser, ["--quiet", "--verbose", "g.sgf"])
    assert mutex_exc.value.code != 0

    monkeypatch.setattr(sys, "argv", ["e-val", "g.sgf", "-o", "out", "10"])
    from_sys = cli._parse_cli_args(parser, None)
    assert list(getattr(from_sys, "moves", [])) == ["10"]


def test_model_selection_summary_and_ambiguous_warning(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    katago, cfg, model_one = _write_mock_katago(tmp_path, mode="normal")
    sgf_file = tmp_path / "game.sgf"
    sgf_file.write_bytes(b"(;GM[1]SZ[9];B[ee])")
    out_dir = tmp_path / "out"

    # Explicit -m emits no ambiguity warning even when multiple models exist.
    model_two = model_one.parent / "kata1-b6c96-test.bin.gz"
    model_two.write_bytes(b"dummy-model-2")
    with caplog.at_level(logging.WARNING):
        chosen = analysis_engine.find_model_path(model_one, katago)
    assert chosen == model_one
    assert caplog.records == []

    # Fails without the fix: single auto-selected model was not printed.
    model_two.unlink()
    rc = cli.run(
        [
            "-k",
            str(katago),
            "-a",
            str(cfg),
            "-o",
            str(out_dir),
            str(sgf_file),
            "1",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert f"Model: {model_one}" in captured.out
    assert "Multiple KataGo models" not in captured.err

    # Quiet mode hides both the model summary line and warning logs.
    model_two.write_bytes(b"dummy-model-2")
    rc_quiet = cli.run(
        [
            "-k",
            str(katago),
            "-a",
            str(cfg),
            "-o",
            str(out_dir),
            "--quiet",
            str(sgf_file),
            "1",
        ]
    )
    assert rc_quiet == 0
    quiet_out = capsys.readouterr()
    assert quiet_out.out == ""
    assert quiet_out.err == ""

    # Multiple matches warn one time, name the chosen file, and suggest -m.
    rc_multi = cli.run(
        [
            "-k",
            str(katago),
            "-a",
            str(cfg),
            "-o",
            str(out_dir),
            str(sgf_file),
            "1",
        ]
    )
    assert rc_multi == 0
    multi_out = capsys.readouterr()
    assert f"Model: {model_two}" in multi_out.out
    assert multi_out.err.count("Multiple KataGo models") == 1
    assert str(model_two) in multi_out.err
    assert "-m/--model" in multi_out.err
    assert "weakest" not in multi_out.err.lower()


def test_cli_warns_on_unsupported_ru_unless_overridden(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unknown_sgf = tmp_path / "unknown.sgf"
    unknown_sgf.write_bytes(b"(;GM[1]SZ[9]RU[Ing];B[ee])")
    known_sgf = tmp_path / "known.sgf"
    known_sgf.write_bytes(b"(;GM[1]SZ[9]RU[chinese];B[ee])")
    absent_sgf = tmp_path / "absent.sgf"
    absent_sgf.write_bytes(b"(;GM[1]SZ[9];B[ee])")

    assert cli.run(["--dry-run", str(unknown_sgf)]) == 0
    err = capsys.readouterr().err
    assert "RU[Ing]" in err
    assert "--rules" in err

    assert cli.run(["--dry-run", "--rules", "chinese", str(unknown_sgf)]) == 0
    assert "RU[Ing]" not in capsys.readouterr().err

    assert cli.run(["--dry-run", str(known_sgf)]) == 0
    assert "ruleset" not in capsys.readouterr().err

    assert cli.run(["--dry-run", str(absent_sgf)]) == 0
    assert "ruleset" not in capsys.readouterr().err


class _BlockingStream:
    """Fake text stream that blocks after initial lines until closed."""

    def __init__(self, initial_lines: list[str] | None = None) -> None:
        self._lines = list(initial_lines or [])
        self._closed_event = threading.Event()
        self.closed = False

    def __iter__(self) -> Iterator[str]:
        yield from self._lines
        self._closed_event.wait(timeout=5.0)

    def close(self) -> None:
        """Marks the stream closed and wakes any blocked reader."""
        self.closed = True
        self._closed_event.set()


class _HangingProc:
    """Fake subprocess whose wait calls always raise TimeoutExpired."""

    def __init__(self, *, ready: bool) -> None:
        lines = ["ready to begin handling requests\n"] if ready else []
        self.stdin = _BlockingStream()
        self.stdout = _BlockingStream()
        self.stderr = _BlockingStream(lines)
        self.terminated = False
        self.killed = False

    def poll(self) -> None:
        """Reports that the fake process is still alive."""
        return

    def wait(self, timeout: float | None = None) -> int:
        """Raises TimeoutExpired on every wait call."""
        raise subprocess.TimeoutExpired("katago", timeout or 0.0)

    def terminate(self) -> None:
        """Records a terminate call."""
        self.terminated = True

    def kill(self) -> None:
        """Records a kill call."""
        self.killed = True


def test_close_timeout_runs_cleanup_and_keeps_original_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    katago, cfg, model = _write_mock_katago(tmp_path, mode="normal")

    # Fails without the fix: TimeoutExpired masked startup AnalysisEngineError.
    startup_proc = _HangingProc(ready=False)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: startup_proc)
    with pytest.raises(analysis_engine.AnalysisEngineError, match="Timed out"):
        analysis_engine.AnalysisEngine(katago, cfg, model, startup_timeout=0.05)
    assert startup_proc.terminated
    assert startup_proc.killed
    assert startup_proc.stdin.closed
    assert startup_proc.stdout.closed
    assert startup_proc.stderr.closed

    # Fails without the fix: TimeoutExpired masked the body error on __exit__.
    run_proc = _HangingProc(ready=True)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: run_proc)
    with (
        pytest.raises(
            analysis_engine.AnalysisEngineError, match="analysis failed"
        ),
        analysis_engine.AnalysisEngine(katago, cfg, model) as engine,
    ):
        raise analysis_engine.AnalysisEngineError("analysis failed")
    assert run_proc.terminated
    assert run_proc.killed
    assert run_proc.stdin.closed
    assert run_proc.stdout.closed
    assert run_proc.stderr.closed
    assert not engine._stderr_thread.is_alive()


def test_poll_result_timeout_and_deadline(tmp_path: pathlib.Path) -> None:
    cfg = tmp_path / "analysis.cfg"
    model = tmp_path / "kata1-test.bin.gz"
    cfg.write_text("# cfg\n", encoding="utf-8")
    model.write_bytes(b"m")

    ready_line = (
        'print("ready to begin handling requests", file=sys.stderr, flush=True)'
    )

    def _make_script(name: str, body: str) -> pathlib.Path:
        script = tmp_path / name
        script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        return script

    stall_script = _make_script(
        "stall.py",
        textwrap.dedent(
            f"""\
            import sys
            {ready_line}
            sys.stdin.read()
            """
        ),
    )
    with analysis_engine.AnalysisEngine(stall_script, cfg, model) as engine:
        for bad in (float("nan"), float("inf"), float("-inf"), -0.1):
            with pytest.raises(ValueError, match="timeout"):
                engine.poll_result(timeout=bad)
        # Fails without the fix: poll_result blocked with no timeout option.
        for limit in (0.0, 0.05):
            with pytest.raises(
                analysis_engine.AnalysisEngineError, match="Timed out"
            ):
                engine.poll_result(timeout=limit)
    assert not engine._stdout_thread.is_alive()

    interim_script = _make_script(
        "interim.py",
        textwrap.dedent(
            f"""\
            import json
            import select
            import sys
            {ready_line}
            while not select.select([sys.stdin], [], [], 0.02)[0]:
                print(json.dumps({{"isDuringSearch": True}}), flush=True)
            """
        ),
    )
    with (
        analysis_engine.AnalysisEngine(interim_script, cfg, model) as engine,
        pytest.raises(analysis_engine.AnalysisEngineError, match="Timed out"),
    ):
        engine.poll_result(timeout=0.1)

    buffered_script = _make_script(
        "buffered.py",
        textwrap.dedent(
            f"""\
            import json
            import sys
            {ready_line}
            lines = (
                json.dumps({{"isDuringSearch": True}})
                + "\\n"
                + json.dumps({{"id": "q", "turnNumber": 0, "moveInfos": []}})
                + "\\n"
            )
            sys.stdout.write(lines)
            sys.stdout.flush()
            sys.stdin.read()
            """
        ),
    )
    with analysis_engine.AnalysisEngine(buffered_script, cfg, model) as engine:
        payload, _ = engine.poll_result(timeout=2.0)
        assert payload["id"] == "q"
