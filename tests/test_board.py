"""Unit tests for e_val.board."""

from __future__ import annotations

import pytest

from e_val import board


def test_board_supports_multiple_sizes() -> None:
    for size in (5, 9, 13, 19, 25, 26):
        state = board.Board(size)
        assert state.size == size
        assert state.in_bounds(0, 0)
        assert state.in_bounds(size - 1, size - 1)
        assert not state.in_bounds(size, 0)
        assert not state.in_bounds(0, size)
        assert not state.in_bounds(-1, 0)


def test_board_rejects_invalid_size() -> None:
    with pytest.raises(ValueError, match="Board size"):
        board.Board(0)
    with pytest.raises(ValueError, match="Board size"):
        board.Board(-5)


def test_apply_setup_and_empty_points() -> None:
    state = board.Board(9)
    # Place a surrounded stone directly via setup without triggering capture.
    state.apply_setup(
        black_points=[(0, 1), (1, 0)],
        white_points=[(0, 0)],
    )
    assert state.get(0, 0) == board.WHITE
    state.apply_setup(black_points=[], white_points=[], empty_points=[(0, 0)])
    assert state.is_empty(0, 0)
    black_pts, white_pts = state.occupied_points()
    assert black_pts == [(0, 1), (1, 0)]
    assert white_pts == []


def test_apply_setup_rejects_out_of_bounds() -> None:
    state = board.Board(9)
    with pytest.raises(ValueError, match="out of bounds"):
        state.apply_setup(black_points=[(9, 0)], white_points=[])


def test_corner_and_multi_stone_capture() -> None:
    state = board.Board(9)
    assert state.play(board.WHITE, (0, 0))
    assert state.play(board.WHITE, (0, 1))
    assert state.play(board.BLACK, (1, 0))
    assert state.play(board.BLACK, (1, 1))
    assert state.play(board.BLACK, (0, 2))
    assert state.is_empty(0, 0)
    assert state.is_empty(0, 1)
    assert state.is_color(0, 2, board.BLACK)


def test_suicide_handling_modes() -> None:
    state = board.Board(9)
    state.apply_setup(black_points=[(0, 1), (1, 0)], white_points=[])

    # Disallowed suicide leaves board unchanged.
    assert not state.play(board.WHITE, (0, 0), allow_suicide=False)
    assert state.is_empty(0, 0)

    # Allowed suicide (e.g. Tromp-Taylor / New Zealand) removes played group.
    assert state.play(board.WHITE, (0, 0), allow_suicide=True)
    assert state.is_empty(0, 0)
    assert state.move_count == 1


def test_occupied_intersection_rejected_without_overwrite() -> None:
    state = board.Board(9)
    assert state.play(board.BLACK, (4, 4))
    assert not state.play(board.WHITE, (4, 4))
    assert state.is_color(4, 4, board.BLACK)
    assert state.move_count == 1


def test_pass_move_increments_count() -> None:
    state = board.Board(9)
    assert state.play(board.BLACK, None)
    assert state.move_count == 1
    assert state.occupied_points() == ([], [])


def test_large_connected_group_iterative_bfs() -> None:
    state = board.Board(19)
    # Fill 360 stones of a 19x19 board leaving only (18, 18) as a liberty.
    pts = [(r, c) for r in range(19) for c in range(19) if (r, c) != (18, 18)]
    state.apply_setup(black_points=pts, white_points=[])
    # White plays (18, 18), capturing all 360 black stones at once.
    assert state.play(board.WHITE, (18, 18))
    black_pts, white_pts = state.occupied_points()
    assert black_pts == []
    assert white_pts == [(18, 18)]


def test_vertex_formatting_and_parsing_round_trip() -> None:
    assert board.format_vertex(None, 19) == "pass"
    assert board.parse_vertex("pass", 19) is None
    assert board.parse_vertex("PASS", 19) is None

    # Standard corners and star points on 19x19.
    assert board.format_vertex((3, 15), 19) == "Q4"
    assert board.parse_vertex("Q4", 19) == (3, 15)
    assert board.parse_vertex("q4", 19) == (3, 15)
    assert board.format_vertex((18, 0), 19) == "A19"
    assert board.format_vertex((0, 18), 19) == "T1"
    # Column 8 skips 'I' -> 'J'.
    assert board.format_vertex((0, 8), 19) == "J1"
    assert board.parse_vertex("J1", 19) == (0, 8)

    # KataGo explicit (x, y) where x=left, y=top.
    assert board.parse_vertex("(0,0)", 19) == (18, 0)
    assert board.parse_vertex("(15,15)", 19) == (3, 15)

    # Extended GTP column for 26x26 board (col 25 -> "AA").
    assert board.format_vertex((0, 25), 26) == "AA1"
    assert board.parse_vertex("AA1", 26) == (0, 25)


@pytest.mark.parametrize("bad", ["I4", "Q20", "A0", "(-1,0)", "Z1", "??"])
def test_parse_vertex_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        board.parse_vertex(bad, 19)
