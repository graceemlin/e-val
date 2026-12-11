"""Go board representation, capture logic, and coordinate conversions."""

from __future__ import annotations

import collections
import re
from collections.abc import Iterable
from typing import Literal

Color = Literal["b", "w"]
Point = tuple[int, int]

EMPTY = "."
BLACK: Color = "b"
WHITE: Color = "w"

_GTP_COLUMNS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
_GTP_VERTEX_RE = re.compile(r"^([A-Za-z]+)(\d+)$")
_XY_VERTEX_RE = re.compile(r"^\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)$")
_ORTHOGONAL_DELTAS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
)


def opponent_of(color: Color) -> Color:
    """Returns the opposing Go stone color.

    Args:
        color: Stone color, either ``"b"`` or ``"w"``.

    Returns:
        The opposite stone color.

    Raises:
        ValueError: If ``color`` is neither ``"b"`` nor ``"w"``.
    """
    if color == BLACK:
        return WHITE
    if color == WHITE:
        return BLACK
    raise ValueError(f"Invalid Go color: {color!r}")


def format_gtp_column(col: int) -> str:
    """Formats a 0-based column index as a GTP column label (skipping 'I').

    Supports standard single-letter columns (A-Z excluding I) and KataGo's
    extended two-letter columns (AA, AB, ...) for boards wider than 25.

    Args:
        col: Zero-based column index from the left edge of the board.

    Returns:
        Uppercase GTP column label.

    Raises:
        ValueError: If ``col`` is negative.
    """
    if col < 0:
        raise ValueError(f"Column index must be non-negative, got {col}.")
    base = len(_GTP_COLUMNS)
    if col < base:
        return _GTP_COLUMNS[col]
    # Extended KataGo coordinates: 25 -> "AA", 26 -> "AB", etc.
    col_extended = col - base
    high, low = divmod(col_extended, base)
    if high >= base:
        raise ValueError(f"Column index {col} exceeds supported GTP range.")
    return f"{_GTP_COLUMNS[high]}{_GTP_COLUMNS[low]}"


def parse_gtp_column(label: str) -> int:
    """Parses a GTP column label (skipping 'I') into a 0-based column index.

    Args:
        label: One- or two-letter GTP column string (case-insensitive).

    Returns:
        Zero-based column index.

    Raises:
        ValueError: If ``label`` is empty, contains 'I', or is unsupported.
    """
    upper = label.upper()
    base = len(_GTP_COLUMNS)
    if len(upper) == 1:
        idx = _GTP_COLUMNS.find(upper)
        if idx < 0:
            raise ValueError(f"Invalid GTP column label: {label!r}")
        return idx
    if len(upper) == 2:
        high = _GTP_COLUMNS.find(upper[0])
        low = _GTP_COLUMNS.find(upper[1])
        if high < 0 or low < 0:
            raise ValueError(f"Invalid extended GTP column label: {label!r}")
        return base + high * base + low
    raise ValueError(f"Unsupported GTP column label: {label!r}")


def format_vertex(point: Point | None, board_size: int) -> str:
    """Formats a ``(row, col)`` point or pass as a KataGo/GTP vertex string.

    Coordinates follow the ``sgfmill`` convention: ``row=0`` is the bottom
    edge (GTP rank 1) and ``col=0`` is the left edge (GTP column A).

    Args:
        point: Board coordinate ``(row, col)``, or ``None`` for a pass.
        board_size: Side length of the square board.

    Returns:
        GTP vertex string such as ``"Q4"``, or ``"pass"`` when ``point`` is
        ``None``.

    Raises:
        ValueError: If ``board_size`` is invalid or ``point`` is out of bounds.
    """
    if board_size < 1:
        raise ValueError(f"Invalid board size: {board_size}")
    if point is None:
        return "pass"
    row, col = point
    if not (0 <= row < board_size and 0 <= col < board_size):
        raise ValueError(
            f"Point ({row}, {col}) is out of bounds for board size "
            f"{board_size}."
        )
    return f"{format_gtp_column(col)}{row + 1}"


def parse_vertex(vertex: str, board_size: int) -> Point | None:
    """Parses a KataGo/GTP vertex string or ``(x,y)`` pair into ``(row, col)``.

    Args:
        vertex: GTP vertex (e.g., ``"Q4"``), ``"pass"``, or KataGo explicit
            ``"(x,y)"`` coordinate where ``x=0`` is left and ``y=0`` is top.
        board_size: Side length of the square board.

    Returns:
        ``(row, col)`` in ``sgfmill`` coordinates, or ``None`` for a pass.

    Raises:
        ValueError: If ``vertex`` cannot be parsed or is out of bounds.
    """
    if board_size < 1:
        raise ValueError(f"Invalid board size: {board_size}")
    cleaned = vertex.strip()
    if cleaned.lower() == "pass":
        return None

    xy_match = _XY_VERTEX_RE.match(cleaned)
    if xy_match:
        x_coord = int(xy_match.group(1))
        y_coord = int(xy_match.group(2))
        if not (0 <= x_coord < board_size and 0 <= y_coord < board_size):
            raise ValueError(
                f"Coordinate {vertex!r} is out of bounds for board size "
                f"{board_size}."
            )
        return (board_size - 1 - y_coord, x_coord)

    gtp_match = _GTP_VERTEX_RE.match(cleaned)
    if gtp_match:
        col = parse_gtp_column(gtp_match.group(1))
        row = int(gtp_match.group(2)) - 1
        if not (0 <= row < board_size and 0 <= col < board_size):
            raise ValueError(
                f"Vertex {vertex!r} is out of bounds for board size "
                f"{board_size}."
            )
        return (row, col)

    raise ValueError(f"Could not parse Go vertex: {vertex!r}")


class Board:
    """Mutable square Go board supporting setup stones and capture replay.

    Coordinates are 0-indexed ``(row, col)`` pairs matching ``sgfmill`` where
    ``row=0`` is the bottom row and ``col=0`` is the leftmost column.

    Args:
        size: Side length of the square board (default: 19).

    Raises:
        ValueError: If ``size`` is less than 1.
    """

    def __init__(self, size: int = 19) -> None:
        if size < 1:
            raise ValueError(f"Board size must be at least 1, got {size}.")
        self._size = size
        self._grid: list[list[str]] = [[EMPTY] * size for _ in range(size)]
        self._move_count = 0

    @property
    def size(self) -> int:
        """Returns the side length of the board."""
        return self._size

    @property
    def move_count(self) -> int:
        """Returns the number of moves played on the board."""
        return self._move_count

    def copy(self) -> Board:
        """Returns an independent copy of this board."""
        clone = Board(self._size)
        clone._grid = [row.copy() for row in self._grid]
        clone._move_count = self._move_count
        return clone

    def in_bounds(self, row: int, col: int) -> bool:
        """Returns True if ``(row, col)`` lies within the board."""
        return 0 <= row < self._size and 0 <= col < self._size

    def get(self, row: int, col: int) -> str:
        """Returns the cell state (``'.'``, ``'b'``, or ``'w'``) at a point.

        Args:
            row: Zero-based row index.
            col: Zero-based column index.

        Returns:
            Cell contents string.

        Raises:
            IndexError: If ``(row, col)`` is out of bounds.
        """
        if not self.in_bounds(row, col):
            raise IndexError(
                f"Point ({row}, {col}) is out of bounds for size {self._size}."
            )
        return self._grid[row][col]

    def is_empty(self, row: int, col: int) -> bool:
        """Returns True if ``(row, col)`` is in bounds and unoccupied."""
        return self.in_bounds(row, col) and self._grid[row][col] == EMPTY

    def is_color(self, row: int, col: int, color: Color) -> bool:
        """Returns True if ``(row, col)`` contains a stone of ``color``."""
        return self.in_bounds(row, col) and self._grid[row][col] == color

    def _neighbors(self, row: int, col: int) -> Iterable[Point]:
        """Yields valid orthogonally adjacent coordinates."""
        for d_row, d_col in _ORTHOGONAL_DELTAS:
            next_row = row + d_row
            next_col = col + d_col
            if self.in_bounds(next_row, next_col):
                yield (next_row, next_col)

    def _get_group_and_liberties(
        self, start_row: int, start_col: int
    ) -> tuple[set[Point], bool]:
        """Finds all stones in a connected group and whether it has a liberty.

        Uses iterative BFS to avoid recursion depth issues on large boards.

        Args:
            start_row: Starting stone row.
            start_col: Starting stone column.

        Returns:
            A pair ``(group, has_liberty)`` where ``group`` is the set of
            connected points of the same color and ``has_liberty`` is True if
            at least one adjacent empty intersection exists.
        """
        color = self._grid[start_row][start_col]
        group: set[Point] = {(start_row, start_col)}
        queue: collections.deque[Point] = collections.deque(
            [(start_row, start_col)]
        )
        has_liberty = False

        while queue:
            row, col = queue.popleft()
            for next_row, next_col in self._neighbors(row, col):
                cell = self._grid[next_row][next_col]
                if cell == EMPTY:
                    has_liberty = True
                elif cell == color and (next_row, next_col) not in group:
                    group.add((next_row, next_col))
                    queue.append((next_row, next_col))

        return group, has_liberty

    def apply_setup(
        self,
        black_points: Iterable[Point],
        white_points: Iterable[Point],
        empty_points: Iterable[Point] = (),
    ) -> None:
        """Applies SGF setup stone placements (``AB``, ``AW``, ``AE``).

        Setup stones are placed directly without triggering premature capture
        or suicide checks on intermediate stones.

        Args:
            black_points: Coordinates for black setup stones.
            white_points: Coordinates for white setup stones.
            empty_points: Coordinates to clear to empty.

        Raises:
            ValueError: If any point is out of bounds.
        """
        for color, points in (
            (BLACK, black_points),
            (WHITE, white_points),
            (EMPTY, empty_points),
        ):
            for row, col in points:
                if not self.in_bounds(row, col):
                    raise ValueError(
                        f"Setup point ({row}, {col}) is out of bounds for "
                        f"board size {self._size}."
                    )
                self._grid[row][col] = color

    def play(
        self,
        color: Color,
        point: Point | None,
        *,
        allow_suicide: bool = True,
    ) -> bool:
        """Plays a move (or pass) and removes any captured stones.

        Args:
            color: Stone color (``"b"`` or ``"w"``).
            point: Board coordinate ``(row, col)``, or ``None`` for a pass.
            allow_suicide: If True, removes the played group when it ends with
                zero liberties after opponent captures (needed to replay SGFs
                under Tromp-Taylor or New Zealand rules). If False, rejects
                suicidal moves and leaves the board unchanged.

        Returns:
            True if the move was applied, False if out of bounds, already
            occupied, or rejected as illegal suicide.

        Raises:
            ValueError: If ``color`` is invalid.
        """
        other_color = opponent_of(color)
        if point is None:
            self._move_count += 1
            return True

        row, col = point
        if not self.in_bounds(row, col) or self._grid[row][col] != EMPTY:
            return False

        self._grid[row][col] = color

        # Remove any adjacent opponent groups left with zero liberties.
        checked_opponent: set[Point] = set()
        for next_row, next_col in self._neighbors(row, col):
            if (
                self._grid[next_row][next_col] == other_color
                and (next_row, next_col) not in checked_opponent
            ):
                group, has_liberty = self._get_group_and_liberties(
                    next_row, next_col
                )
                checked_opponent.update(group)
                if not has_liberty:
                    for cap_row, cap_col in group:
                        self._grid[cap_row][cap_col] = EMPTY

        own_group, has_liberty = self._get_group_and_liberties(row, col)
        if not has_liberty:
            if not allow_suicide:
                # No opponent group could have been captured if our stone has
                # zero liberties, so simply clear the newly placed stone.
                self._grid[row][col] = EMPTY
                return False
            for sui_row, sui_col in own_group:
                self._grid[sui_row][sui_col] = EMPTY

        self._move_count += 1
        return True

    def add_move(self, color: Color, row: int, col: int) -> bool:
        """Plays a stone at ``(row, col)`` (legacy compatibility wrapper)."""
        return self.play(color, (row, col), allow_suicide=False)

    def occupied_points(self) -> tuple[list[Point], list[Point]]:
        """Returns sorted ``(black_points, white_points)`` on the board."""
        black_points: list[Point] = []
        white_points: list[Point] = []
        for row in range(self._size):
            for col in range(self._size):
                cell = self._grid[row][col]
                if cell == BLACK:
                    black_points.append((row, col))
                elif cell == WHITE:
                    white_points.append((row, col))
        return black_points, white_points

    def output_points(self) -> tuple[list[Point], list[Point]]:
        """Legacy alias for :meth:`occupied_points`."""
        return self.occupied_points()
