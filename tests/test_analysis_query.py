"""Unit tests for e_val.analysis_query and SGF/Anki export."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest
from sgfmill import sgf

from e_val import analysis_query
from e_val import game as game_module
from e_val import sgf_parser


def _sample_result(
    *,
    current_player: str = "W",
    turn_number: int = 1,
    move_infos: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if move_infos is None:
        move_infos = [
            {
                "move": "C3",
                "order": 1,
                "visits": 80,
                "winrate": 0.48,
                "scoreLead": -0.6,
                "pv": ["C3", "G7"],
            },
            {
                "move": "G3",
                "order": 0,
                "visits": 420,
                "winrate": 0.543,
                "scoreLead": 1.4,
                "pv": ["G3", "C7", "pass"],
            },
        ]
    return {
        "id": "q1",
        "isDuringSearch": False,
        "turnNumber": turn_number,
        "rootInfo": {
            "currentPlayer": current_player,
            "winrate": 0.54,
            "scoreLead": 1.2,
            "visits": 500,
        },
        "moveInfos": move_infos,
    }


def test_query_serialization_uses_real_board_size_and_pass() -> None:
    parsed = sgf_parser.parse_sgf_bytes(
        b"(;GM[1]SZ[9]KM[6.5]RU[chinese]AB[cc];W[ee];B[];W[gg])"
    )
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery(
        "q_9x9",
        game,
        turns=[1, 2, 2, 3],
        max_visits=200,
        analysis_pv_len=12,
    )
    payload = json.loads(query.to_json())
    assert payload["boardXSize"] == 9
    assert payload["boardYSize"] == 9
    assert payload["rules"] == "chinese"
    assert payload["komi"] == 6.5
    assert payload["initialPlayer"] == "W"
    assert payload["initialStones"] == [["B", "C7"]]
    assert payload["moves"] == [["W", "E5"], ["B", "pass"], ["W", "G3"]]
    # Deduplicated turns preserve order.
    assert payload["analyzeTurns"] == [1, 2, 3]
    assert payload["maxVisits"] == 200
    assert payload["analysisPVLen"] == 12


def test_query_omits_komi_when_unspecified() -> None:
    parsed = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[13];B[dd])")
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("q_no_komi", game, turns=[1])
    payload = query.to_dict()
    assert "komi" not in payload
    assert payload["boardXSize"] == 13
    assert payload["boardYSize"] == 13


def test_flattened_query_for_midgame_setup() -> None:
    parsed = sgf_parser.parse_sgf_bytes(
        b"(;GM[1]SZ[9];B[ee];AB[cc]AE[ee];W[gg])"
    )
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery.from_flattened_turn(
        "q_flat", game, turn=2
    )
    payload = query.to_dict()
    assert payload["moves"] == []
    assert payload["analyzeTurns"] == [0]
    assert payload["initialPlayer"] == "B"
    assert payload["initialStones"] == [["B", "C7"], ["W", "G3"]]

    mapped = query.set_result(
        0, _sample_result(current_player="B", turn_number=0)
    )
    assert mapped == 2
    assert query.has_all_results()


def test_export_sorts_variations_without_trailing_empty_nodes() -> None:
    # Input has 3 existing sibling variations after move 1 to test deletion.
    raw = b"(;GM[1]SZ[9];B[ee](;W[cc])(;W[gg])(;W[cg]))"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("q1", game, turns=[1])
    query.set_result(1, _sample_result(current_player="W", turn_number=1))

    out_bytes = query.generate_sgfs_for_turn(1)[0]
    out_game = sgf.Sgf_game.from_bytes(out_bytes)
    move1_node = out_game.get_main_sequence()[1]

    # Circle marker on move 1 (ee = (4, 4)).
    assert move1_node.get("CR") == {(4, 4)}
    assert "Winrate: 54.0%" in move1_node.get("C")
    assert "Visits: 500" in move1_node.get("C")

    # All 3 existing sibling variations deleted and replaced by 2 KataGo PVs.
    assert len(move1_node) == 2

    # Order 0 (G3 -> (2, 6)) must be first variation.
    var0 = move1_node[0]
    assert var0.get_move() == ("w", (2, 6))
    assert "Winrate: 54.3% (+0.3%)" in var0.get("C")
    # Walk var0 to leaf: G3 -> C7 -> pass (3 nodes, no empty trailing node).
    nodes_var0 = [var0, var0[0], var0[0][0]]
    assert [n.get_move() for n in nodes_var0] == [
        ("w", (2, 6)),
        ("b", (6, 2)),
        ("w", None),
    ]
    assert len(nodes_var0[-1]) == 0

    # Order 1 (C3 -> (2, 2)) is second variation with 2 nodes.
    var1 = move1_node[1]
    assert [var1.get_move(), var1[0].get_move()] == [
        ("w", (2, 2)),
        ("b", (6, 6)),
    ]
    assert len(var1[0]) == 0


def test_export_turn_zero_and_pass_move_do_not_crash() -> None:
    raw = b"(;GM[1]SZ[9]AB[cc][gg];W[];B[ee])"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("q", game, turns=[0, 1])
    query.set_result(0, _sample_result(current_player="W", turn_number=0))
    query.set_result(1, _sample_result(current_player="B", turn_number=1))

    # Turn 0 on root node (truncate True and False).
    for trunc in (False, True):
        out0 = sgf.Sgf_game.from_bytes(
            query.generate_sgfs_for_turn(0, truncate=trunc)[0]
        )
        root0 = out0.get_root()
        assert not root0.has_property("CR")
        assert root0.get("PL") == "w"
        assert len(root0) == 2

    # Turn 1 is a PASS move: no CR property, no crash.
    out1 = sgf.Sgf_game.from_bytes(
        query.generate_sgfs_for_turn(1, truncate=True)[0]
    )
    move1 = out1.get_main_sequence()[1]
    assert move1.get_move() == ("w", None)
    assert not move1.has_property("CR")
    assert len(move1) == 2


def test_export_turn_zero_when_root_has_move() -> None:
    raw = b"(;GM[1]SZ[9]B[ee];W[cc])"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("q", game, turns=[0, 2])
    query.set_result(0, _sample_result(current_player="B", turn_number=0))
    query.set_result(2, _sample_result(current_player="B", turn_number=2))

    out0 = sgf.Sgf_game.from_bytes(query.generate_sgfs_for_turn(0)[0])
    assert out0.get_root().get_move() == (None, None)
    assert out0.get_root().get("PL") == "b"
    assert len(out0.get_root()) == 2

    # Truncating at turn 2 must fold root move B[ee] into AB and remove root B.
    out2 = sgf.Sgf_game.from_bytes(
        query.generate_sgfs_for_turn(2, truncate=True)[0]
    )
    root2 = out2.get_root()
    assert not root2.has_property("B")
    ab, aw, _ = root2.get_setup_stones()
    assert ab == {(4, 4)}
    assert aw == set()
    assert root2[0].get_move() == ("w", (6, 2))


def test_truncate_removes_captured_stones_on_9x9() -> None:
    # Black surrounds White at (8, 0) = aa on 9x9 and captures on move 3.
    # Moves: 1:W[aa] (8,0), 2:B[ba] (8,1), 3:B[ab] (7,0) captures, 4:W[ee].
    raw = b"(;GM[1]SZ[9];W[aa];B[ba];B[ab];W[ee])"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("q", game, turns=[4])
    query.set_result(4, _sample_result(current_player="B", turn_number=4))

    out = sgf.Sgf_game.from_bytes(
        query.generate_sgfs_for_turn(4, truncate=True)[0]
    )
    ab, aw, _ = out.get_root().get_setup_stones()
    assert ab == {(8, 1), (7, 0)}
    # Captured white stone at (8, 0) MUST NOT be present in setup stones!
    assert aw == set()
    assert out.get_main_sequence()[1].get_move() == ("w", (4, 4))


def test_filtering_empty_pv_and_no_results() -> None:
    raw = b"(;GM[1]SZ[9];B[ee])"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("q", game, turns=[1])

    # Empty pv falls back to 'move'; filtering by min_visits & max_variations.
    query.set_result(
        1,
        _sample_result(
            current_player="W",
            turn_number=1,
            move_infos=[
                {
                    "move": "C3",
                    "order": 0,
                    "visits": 200,
                    "winrate": 0.55,
                    "scoreLead": 1.0,
                    "pv": [],
                },
                {
                    "move": "G3",
                    "order": 1,
                    "visits": 10,
                    "winrate": 0.45,
                    "scoreLead": -1.0,
                    "pv": ["G3"],
                },
            ],
        ),
    )
    out = sgf.Sgf_game.from_bytes(
        query.generate_sgfs_for_turn(1, min_visits=50, max_variations=1)[0]
    )
    move1 = out.get_main_sequence()[1]
    assert len(move1) == 1
    assert move1[0].get_move() == ("w", (2, 2))

    # noResults response does not crash.
    query.set_result(
        1,
        {
            "id": "q",
            "turnNumber": 1,
            "isDuringSearch": False,
            "noResults": True,
        },
    )
    out_empty = sgf.Sgf_game.from_bytes(query.generate_sgfs_for_turn(1)[0])
    assert "No KataGo analysis" in out_empty.get_main_sequence()[1].get("C")


def test_gb18030_export_and_anki_tsv_sanitization(
    tmp_path: pathlib.Path,
) -> None:
    raw = "(;GM[1]CA[gb2312]SZ[9]PB[镕]C[line1\nline2\ttab];B[ee])".encode(
        "gb18030"
    )
    parsed = sgf_parser.parse_sgf_bytes(raw)
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("q", game, turns=[1])
    query.set_result(1, _sample_result(current_player="W", turn_number=1))

    out_dir = tmp_path / "nested" / "out"
    sgf_file = query.write_sgf(1, out_dir, "my.game")
    assert sgf_file == out_dir / "my.game_q1.sgf"
    exported = sgf.Sgf_game.from_bytes(sgf_file.read_bytes())
    assert exported.get_charset() == "UTF-8"
    assert exported.get_root().get("PB") == "镕"

    anki_file = query.write_anki(1, out_dir, "my.game")
    assert anki_file == out_dir / "my.game_q1_deck.txt"
    lines = anki_file.read_bytes().splitlines()
    # 2 header lines (#separator:tab, #html:false) + 2 variation lines.
    assert len(lines) == 4
    assert lines[0] == b"#separator:tab"
    assert lines[1] == b"#html:false"
    for entry in lines[2:]:
        assert b"\t" not in entry
        assert entry.startswith(b"(;")
        assert "镕".encode() in entry


def test_query_truncates_moves_before_midgame_setup() -> None:
    # Turn 1 must NOT send later move W[ee] which depends on AE[ee].
    parsed = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9];B[ee];AE[ee];W[ee])")
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("q1", game, turns=[1])
    payload = query.to_dict()
    assert payload["moves"] == [["B", "E5"]]
    assert payload["analyzeTurns"] == [1]


def test_truncate_clears_setup_on_target_node_and_separates_root_move() -> None:
    # Target node carries AB[cc]AE[ee] along with W[gg].
    raw = b"(;GM[1]SZ[9];B[ee];AB[cc]AE[ee]W[gg])"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery.from_flattened_turn(
        "q_flat", game, turn=2
    )
    query.set_result(0, _sample_result(current_player="B", turn_number=0))

    out = sgf.Sgf_game.from_bytes(
        query.generate_sgfs_for_turn(2, truncate=True)[0]
    )
    ab, aw, _ = out.get_root().get_setup_stones()
    assert ab == {(6, 2)}
    assert aw == set()
    target = out.get_main_sequence()[1]
    assert not target.has_setup_stones()
    assert target.get_move() == ("w", (2, 6))

    # Root node with AB[dd] and move 1 B[ee]: truncate separates move 1 cleanly.
    raw_root = b"(;GM[1]SZ[9]AB[dd]B[ee];W[gg])"
    parsed_root = sgf_parser.parse_sgf_bytes(raw_root)
    game_root = game_module.Game.from_parsed(parsed_root)
    q_root = analysis_query.AnalysisQuery("q_root", game_root, turns=[1])
    q_root.set_result(1, _sample_result(current_player="W", turn_number=1))
    out_root = sgf.Sgf_game.from_bytes(
        q_root.generate_sgfs_for_turn(1, truncate=True)[0]
    )
    root = out_root.get_root()
    assert root.get_move() == (None, None)
    assert root.get("PL") == "b"
    assert root[0].get_move() == ("b", (4, 4))
    assert len(root[0]) == 2


def test_turn_zero_pl_on_premove_comment_and_bool_rejected_in_comments() -> (
    None
):
    raw = b"(;GM[1]SZ[9];C[intro];W[ee])"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("q", game, turns=[0])
    query.set_result(
        0,
        {
            "id": "q",
            "turnNumber": 0,
            "isDuringSearch": False,
            "rootInfo": {
                "winrate": 0.5,
                "scoreLead": 0.0,
                "visits": True,
            },
            "moveInfos": [],
        },
    )
    out = sgf.Sgf_game.from_bytes(
        query.generate_sgfs_for_turn(0, truncate=False)[0]
    )
    target = out.get_main_sequence()[1]
    assert target.get("PL") == "w"
    assert "Visits: True" not in target.get("C")


def test_query_validation_errors() -> None:
    parsed = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9];B[ee])")
    game = game_module.Game.from_parsed(parsed)
    with pytest.raises(ValueError, match="out of range"):
        analysis_query.AnalysisQuery("q", game, turns=[5])
    with pytest.raises(ValueError, match="no turns"):
        analysis_query.AnalysisQuery("q", game).to_dict()


@pytest.mark.parametrize(
    "bad_stem",
    ["", ".", "..", "a/b", "a\\b", "../x", "..\\x", "/x", "C:x", "x\x00y"],
)
def test_write_rejects_invalid_filename_stem(
    tmp_path: pathlib.Path, bad_stem: str
) -> None:
    parsed = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9];B[ee])")
    game = game_module.Game.from_parsed(parsed)
    query = analysis_query.AnalysisQuery("q", game, turns=[1])
    query.set_result(1, _sample_result(current_player="W", turn_number=1))
    out_dir = tmp_path / "out"

    # Fails without the fix: raw stems could escape output_dir or be invalid.
    with pytest.raises(ValueError, match="filename_stem"):
        query.write_sgf(1, out_dir, bad_stem)
    with pytest.raises(ValueError, match="filename_stem"):
        query.write_anki(1, out_dir, bad_stem)
    assert not out_dir.exists()
    assert list(tmp_path.iterdir()) == []
