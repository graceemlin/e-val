"""KataGo analysis query construction and SGF/Anki variation export."""

from __future__ import annotations

import json
import logging
import pathlib
from collections.abc import Iterable
from typing import Any
from typing import TypeGuard

from e_val import board
from e_val import game as game_module

_LOGGER = logging.getLogger(__name__)

# Use #html:false so raw SGF text containing '<', '>', or '&' is imported
# verbatim without HTML parsing corruption, and omit '#tags column:2' since
# each exported variation occupies a single column.
ANKI_HEADER = b"#separator:tab\n#html:false\n"


def _is_strict_int(value: Any) -> TypeGuard[int]:
    """Returns True if ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> TypeGuard[int | float]:
    """Returns True if ``value`` is ``int`` or ``float`` (not ``bool``)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _format_winrate(winrate: float) -> str:
    """Formats a [0, 1] winrate as a human-readable percentage."""
    return f"{winrate * 100.0:.1f}%"


def _format_signed_percent(delta: float) -> str:
    """Formats a winrate difference with an explicit sign."""
    return f"{delta * 100.0:+.1f}%"


def _format_signed_score(score: float) -> str:
    """Formats a point lead or score diff with an explicit sign."""
    return f"{score:+.1f}"


def _format_root_comment(root_info: dict[str, Any]) -> str:
    """Builds a clean SGF comment summarizing root evaluation statistics."""
    parts: list[str] = []
    winrate = root_info.get("winrate")
    if _is_strict_number(winrate):
        parts.append(f"Winrate: {_format_winrate(float(winrate))}")
    score_lead = root_info.get("scoreLead")
    if _is_strict_number(score_lead):
        parts.append(f"Score lead: {_format_signed_score(float(score_lead))}")
    visits = root_info.get("visits")
    if _is_strict_int(visits):
        parts.append(f"Visits: {visits}")
    return " | ".join(parts) if parts else "KataGo analysis"


def _format_variation_comment(
    move_info: dict[str, Any], root_info: dict[str, Any]
) -> str:
    """Builds a clean SGF comment summarizing a candidate variation."""
    parts: list[str] = []
    winrate = move_info.get("winrate")
    root_winrate = root_info.get("winrate")
    if _is_strict_number(winrate):
        wr_text = f"Winrate: {_format_winrate(float(winrate))}"
        if _is_strict_number(root_winrate):
            diff = float(winrate) - float(root_winrate)
            wr_text += f" ({_format_signed_percent(diff)})"
        parts.append(wr_text)

    score_lead = move_info.get("scoreLead")
    root_score = root_info.get("scoreLead")
    if _is_strict_number(score_lead):
        score_text = f"Score lead: {_format_signed_score(float(score_lead))}"
        if _is_strict_number(root_score):
            diff = float(score_lead) - float(root_score)
            score_text += f" ({_format_signed_score(diff)})"
        parts.append(score_text)

    visits = move_info.get("visits")
    if _is_strict_int(visits):
        parts.append(f"Visits: {visits}")

    return " | ".join(parts) if parts else "KataGo variation"


def _sanitize_anki_line(sgf_bytes: bytes) -> bytes:
    """Flattens an SGF payload into a single TSV-safe Anki deck line."""
    sanitized = (
        sgf_bytes.replace(b"\r\n", b" ")
        .replace(b"\r", b" ")
        .replace(b"\n", b" ")
        .replace(b"\t", b" ")
        .strip()
    )
    return sanitized + b"\n"


def _resolve_current_player(
    root_info: dict[str, Any],
    fallback_color: board.Color,
) -> board.Color:
    """Determines the stone color to play at the start of a variation."""
    current = root_info.get("currentPlayer")
    if isinstance(current, str):
        lower = current.strip().lower()
        if lower == board.BLACK:
            return board.BLACK
        if lower == board.WHITE:
            return board.WHITE
    return fallback_color


def _unset_properties(node: Any, prop_ids: Iterable[str]) -> None:
    """Deletes any listed properties present on an ``sgfmill`` node."""
    for prop_id in prop_ids:
        if node.has_property(prop_id):
            node.unset(prop_id)


def _validate_filename_stem(filename_stem: str) -> None:
    """Checks that ``filename_stem`` is a single filename without separators."""
    if (
        not filename_stem
        or filename_stem in (".", "..")
        or "\x00" in filename_stem
        or "/" in filename_stem
        or "\\" in filename_stem
        or pathlib.PureWindowsPath(filename_stem).drive
    ):
        raise ValueError(
            "filename_stem must be a non-empty single filename without path "
            f"separators, drive prefixes, or NUL bytes, got {filename_stem!r}."
        )


class AnalysisQuery:
    """Represents a KataGo analysis request and its exported SGF/Anki results.

    A single query may request one or more turns from the same game so KataGo
    can batch them in parallel. When a requested turn lies at or after a
    mid-game setup node (``AB``/``AW``/``AE``), construct a flattened single-
    turn query via :meth:`from_flattened_turn`.

    Attributes:
        query_id: Unique KataGo query identifier.
        game: Configured :class:`e_val.game.Game` being analyzed.
        max_visits: Optional per-turn ``maxVisits`` override for KataGo.
        analysis_pv_len: Optional ``analysisPVLen`` override for KataGo.

    Args:
        query_id: Non-empty KataGo query identifier.
        game: Parsed and configured game.
        turns: Turn numbers (``0..game.num_turns``) to analyze in this batch.
        max_visits: Optional KataGo ``maxVisits`` override (>= 1).
        analysis_pv_len: Optional KataGo ``analysisPVLen`` override (>= 1).
        flattened_turn: Optional single game turn whose board state should be
            flattened into ``initialStones`` with ``moves=[]``.

    Raises:
        ValueError: If ``query_id`` is empty, numeric overrides are < 1, or any
            requested turn is out of range.
    """

    def __init__(
        self,
        query_id: str,
        game: game_module.Game,
        turns: Iterable[int] = (),
        *,
        max_visits: int | None = None,
        analysis_pv_len: int | None = None,
        flattened_turn: int | None = None,
    ) -> None:
        if not query_id:
            raise ValueError("query_id must be non-empty.")
        if max_visits is not None and max_visits < 1:
            raise ValueError(f"max_visits must be >= 1, got {max_visits}.")
        if analysis_pv_len is not None and analysis_pv_len < 1:
            raise ValueError(
                f"analysis_pv_len must be >= 1, got {analysis_pv_len}."
            )

        self.query_id = query_id
        self.game = game
        self.max_visits = max_visits
        self.analysis_pv_len = analysis_pv_len
        self._flattened_turn = flattened_turn
        self._game_turns: list[int] = []
        self._katago_to_game_turn: dict[int, int] = {}
        self._results: dict[int, dict[str, Any]] = {}

        if flattened_turn is not None:
            self._validate_turn(flattened_turn)
            self._game_turns = [flattened_turn]
            self._katago_to_game_turn = {0: flattened_turn}
        else:
            for turn in turns:
                self.add_turn(turn)

    @classmethod
    def from_flattened_turn(
        cls,
        query_id: str,
        game: game_module.Game,
        turn: int,
        *,
        max_visits: int | None = None,
        analysis_pv_len: int | None = None,
    ) -> AnalysisQuery:
        """Creates a single-turn query with board state flattened into setup.

        Used when a turn is affected by mid-game ``AB``/``AW``/``AE`` setup
        stones that KataGo's ``moves`` array cannot represent directly.

        Args:
            query_id: Unique KataGo query identifier.
            game: Parsed and configured game.
            turn: Game turn number to analyze.
            max_visits: Optional KataGo ``maxVisits`` override.
            analysis_pv_len: Optional KataGo ``analysisPVLen`` override.

        Returns:
            An :class:`AnalysisQuery` sending the board at ``turn`` as
            ``initialStones`` with ``moves=[]`` and ``analyzeTurns=[0]``.
        """
        return cls(
            query_id=query_id,
            game=game,
            max_visits=max_visits,
            analysis_pv_len=analysis_pv_len,
            flattened_turn=turn,
        )

    @property
    def turns(self) -> tuple[int, ...]:
        """Returns the deduplicated game turn numbers scheduled for analysis."""
        return tuple(self._game_turns)

    @property
    def is_flattened(self) -> bool:
        """Returns True if this query flattens board state at a single turn."""
        return self._flattened_turn is not None

    def _validate_turn(self, turn: int) -> None:
        if not 0 <= turn <= self.game.num_turns:
            raise ValueError(
                f"Turn {turn} is out of range [0, {self.game.num_turns}]."
            )

    def add_turn(self, turn: int) -> None:
        """Adds a game turn number to analyze (ignoring duplicates).

        Args:
            turn: Turn number in ``0..game.num_turns``.

        Raises:
            ValueError: If the query is flattened or ``turn`` is out of range.
        """
        if self._flattened_turn is not None:
            raise ValueError("Cannot add turns to a flattened query.")
        self._validate_turn(turn)
        if turn not in self._katago_to_game_turn:
            self._game_turns.append(turn)
            self._katago_to_game_turn[turn] = turn

    def set_result(self, katago_turn: int, data: dict[str, Any]) -> int | None:
        """Records a final KataGo analysis response for ``katago_turn``.

        Args:
            katago_turn: ``turnNumber`` reported by KataGo.
            data: Parsed JSON response dictionary.

        Returns:
            The corresponding game turn number if expected by this query, else
            ``None``.
        """
        game_turn = self._katago_to_game_turn.get(katago_turn)
        if game_turn is None:
            _LOGGER.warning(
                "Received unexpected turn %s for query %s.",
                katago_turn,
                self.query_id,
            )
            return None
        self._results[game_turn] = data
        return game_turn

    def has_all_results(self) -> bool:
        """Returns True once every requested turn has received a result."""
        return bool(self._game_turns) and all(
            turn in self._results for turn in self._game_turns
        )

    def result_for_turn(self, turn: int) -> dict[str, Any]:
        """Returns the stored KataGo result dictionary for ``turn``.

        Args:
            turn: Game turn number.

        Returns:
            KataGo response payload.

        Raises:
            KeyError: If no result has been recorded for ``turn``.
        """
        if turn not in self._results:
            raise KeyError(f"No analysis result available for turn {turn}.")
        return self._results[turn]

    def to_dict(self) -> dict[str, Any]:
        """Serializes this query to a KataGo Analysis Engine JSON dictionary.

        Returns:
            Dictionary ready to serialize as single-line JSON for KataGo.

        Raises:
            ValueError: If no turns have been scheduled for analysis.
        """
        if not self._game_turns:
            raise ValueError("Cannot serialize query with no turns scheduled.")

        size = self.game.board_size
        if self._flattened_turn is not None:
            state = self.game.parsed.board_at_turn(
                self._flattened_turn, include_last_move=True
            )
            black_pts, white_pts = state.occupied_points()
            initial_stones = [
                ["B", board.format_vertex(pt, size)] for pt in black_pts
            ] + [["W", board.format_vertex(pt, size)] for pt in white_pts]
            moves_payload: list[list[str]] = []
            initial_player = self.game.parsed.next_player_at_turn(
                self._flattened_turn
            ).upper()
            analyze_turns = [0]
        else:
            # Truncate moves at the highest requested turn so later moves
            # (e.g., moves after mid-game AB/AW/AE setup edits) cannot cause
            # KataGo to reject earlier turns.
            max_turn = max(self._game_turns)
            initial_stones = [
                [color.upper(), board.format_vertex(pt, size)]
                for color, pt in self.game.parsed.initial_stones
            ]
            moves_payload = [
                [move.color.upper(), board.format_vertex(move.point, size)]
                for move in self.game.moves[:max_turn]
            ]
            initial_player = self.game.parsed.initial_player.upper()
            analyze_turns = list(self._game_turns)

        payload: dict[str, Any] = {
            "id": self.query_id,
            "initialStones": initial_stones,
            "initialPlayer": initial_player,
            "moves": moves_payload,
            "rules": self.game.rules,
            "boardXSize": size,
            "boardYSize": size,
            "analyzeTurns": analyze_turns,
        }
        if self.game.komi is not None:
            payload["komi"] = self.game.komi
        if self.max_visits is not None:
            payload["maxVisits"] = self.max_visits
        if self.analysis_pv_len is not None:
            payload["analysisPVLen"] = self.analysis_pv_len
        return payload

    def to_json(self) -> str:
        """Serializes this query as a single-line JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":"))

    def _select_move_infos(
        self,
        result: dict[str, Any],
        *,
        max_variations: int | None,
        min_visits: int | None,
    ) -> list[dict[str, Any]]:
        """Sorts and filters candidate variations from a KataGo response."""
        raw_infos = result.get("moveInfos")
        if not isinstance(raw_infos, list):
            return []

        indexed: list[tuple[int, int, dict[str, Any]]] = []
        for idx, info in enumerate(raw_infos):
            if not isinstance(info, dict):
                continue
            order = info.get("order")
            sort_key = order if _is_strict_int(order) else idx
            indexed.append((sort_key, idx, info))
        indexed.sort(key=lambda item: (item[0], item[1]))

        selected: list[dict[str, Any]] = []
        for _, _, info in indexed:
            if min_visits is not None:
                visits = info.get("visits", 0)
                if not _is_strict_int(visits) or visits < min_visits:
                    continue
            selected.append(info)
            if max_variations is not None and len(selected) >= max_variations:
                break
        return selected

    def _extract_pv_points(
        self, move_info: dict[str, Any]
    ) -> list[board.Point | None]:
        """Parses a variation's principal variation vertices into points."""
        raw_pv = move_info.get("pv")
        vertices: list[str] = []
        if isinstance(raw_pv, list) and raw_pv:
            vertices = [str(v) for v in raw_pv]
        else:
            single_move = move_info.get("move")
            if isinstance(single_move, str) and single_move:
                vertices = [single_move]

        points: list[board.Point | None] = []
        for vertex in vertices:
            try:
                points.append(board.parse_vertex(vertex, self.game.board_size))
            except ValueError as exc:
                _LOGGER.warning(
                    "Stopping PV parsing at invalid vertex %r: %s",
                    vertex,
                    exc,
                )
                break
        return points

    def _prepare_target_node(
        self, export_game: Any, turn: int, *, truncate: bool
    ) -> Any:
        """Locates and truncates the SGF tree up to ``turn``."""
        root = export_game.get_root()
        main_sequence = export_game.get_main_sequence()
        node_index = self.game.parsed.turn_node_indices[turn]

        if node_index < 0:
            # Turn 0 precedes a move stored directly on the root node.
            _unset_properties(root, ("B", "W"))
            if truncate:
                state = self.game.parsed.board_at_turn(
                    0, include_last_move=True
                )
                black_setup, white_setup = state.occupied_points()
                root.set_setup_stones(black_setup, white_setup)
            for child in list(root):
                child.delete()
            return root

        if turn == 0:
            if truncate:
                state = self.game.parsed.board_at_turn(
                    0, include_last_move=True
                )
                black_setup, white_setup = state.occupied_points()
                root.set_setup_stones(black_setup, white_setup)
                for child in list(root):
                    child.delete()
                return root
            target_node = main_sequence[node_index]
            for child in list(target_node):
                child.delete()
            return target_node

        if node_index == 0:
            # Move 1 was stored directly on the root node.
            for child in list(root):
                child.delete()
            if not truncate:
                return root
            # Separate root setup from move 1 into a child node for clean FF[4].
            move_color, move_point = root.get_move()
            pre_board = self.game.parsed.board_at_turn(
                turn, include_last_move=False
            )
            black_setup, white_setup = pre_board.occupied_points()
            _unset_properties(root, ("B", "W"))
            root.set_setup_stones(black_setup, white_setup)
            if move_color is not None:
                root.set("PL", move_color)
                move_node = root.new_child()
                move_node.set_move(move_color, move_point)
                return move_node
            return root

        target_node = main_sequence[node_index]
        if truncate:
            pre_board = self.game.parsed.board_at_turn(
                turn, include_last_move=False
            )
            black_setup, white_setup = pre_board.occupied_points()
            _unset_properties(root, ("B", "W"))
            _unset_properties(target_node, ("AB", "AW", "AE"))
            root.set_setup_stones(black_setup, white_setup)
            if target_node.parent is not root:
                target_node.reparent(root)
            for child in list(root):
                if child is not target_node:
                    child.delete()
            move_color, _ = target_node.get_move()
            if move_color is not None:
                root.set("PL", move_color)

        for child in list(target_node):
            child.delete()
        return target_node

    def generate_sgfs_for_turn(
        self,
        turn: int,
        *,
        one_per_variation: bool = False,
        truncate: bool = False,
        max_variations: int | None = None,
        min_visits: int | None = None,
    ) -> list[bytes]:
        """Generates annotated SGF byte payloads for a single analyzed turn.

        Args:
            turn: Game turn number to export.
            one_per_variation: If True, emits one single-line SGF per variation
                (formatted for Anki TSV import). If False, emits one SGF with
                all variations attached as branches.
            truncate: If True, flattens all moves prior to ``turn`` into root
                setup stones so only the analyzed move and its variations
                remain.
            max_variations: Optional limit on the number of variations included.
            min_visits: Optional minimum KataGo visit threshold for variations.

        Returns:
            List of UTF-8 encoded SGF byte strings.

        Raises:
            KeyError: If no KataGo result has been stored for ``turn``.
        """
        result = self.result_for_turn(turn)
        export_game = self.game.parsed.build_sgf_game()
        root = export_game.get_root()
        target_node = self._prepare_target_node(
            export_game, turn, truncate=truncate
        )

        _, last_point = target_node.get_move()
        if last_point is not None:
            target_node.set("CR", [last_point])

        if result.get("noResults") or not isinstance(
            result.get("rootInfo"), dict
        ):
            target_node.add_comment_text(
                "No KataGo analysis results returned for this turn."
            )
            root.set("CA", "UTF-8")
            if one_per_variation:
                return []
            return [export_game.serialise()]

        root_info: dict[str, Any] = result["rootInfo"]
        target_node.add_comment_text(_format_root_comment(root_info))

        to_play = _resolve_current_player(
            root_info,
            self.game.parsed.next_player_at_turn(turn),
        )
        if turn == 0:
            target_node.set("PL", to_play)

        move_infos = self._select_move_infos(
            result,
            max_variations=max_variations,
            min_visits=min_visits,
        )

        # Ensure serialized output is UTF-8 regardless of source charset.
        root.set("CA", "UTF-8")

        if not one_per_variation:
            for move_info in move_infos:
                pv_points = self._extract_pv_points(move_info)
                if not pv_points:
                    continue
                self._append_variation(
                    target_node,
                    pv_points,
                    to_play,
                    _format_variation_comment(move_info, root_info),
                )
            return [export_game.serialise()]

        anki_entries: list[bytes] = []
        for move_info in move_infos:
            pv_points = self._extract_pv_points(move_info)
            if not pv_points:
                continue
            variation_base = self._append_variation(
                target_node,
                pv_points,
                to_play,
                _format_variation_comment(move_info, root_info),
            )
            raw_sgf = export_game.serialise(wrap=None)
            anki_entries.append(_sanitize_anki_line(raw_sgf))
            variation_base.delete()
        return anki_entries

    @staticmethod
    def _append_variation(
        parent_node: Any,
        pv_points: list[board.Point | None],
        starting_color: board.Color,
        comment: str,
    ) -> Any:
        """Appends a variation branch without creating a trailing empty node."""
        variation_base = parent_node.new_child()
        variation_base.add_comment_text(comment)
        current_node = variation_base
        play_color = starting_color

        for idx, point in enumerate(pv_points):
            if idx > 0:
                current_node = current_node.new_child()
                play_color = board.opponent_of(play_color)
            current_node.set_move(play_color, point)

        return variation_base

    def write_sgf(
        self,
        turn: int,
        output_dir: str | pathlib.Path,
        filename_stem: str,
        *,
        truncate: bool = False,
        max_variations: int | None = None,
        min_visits: int | None = None,
    ) -> pathlib.Path:
        """Writes an annotated SGF file for ``turn`` into ``output_dir``.

        Args:
            turn: Analyzed game turn number.
            output_dir: Destination directory (created if missing).
            filename_stem: Base filename stem without extension.
            truncate: Whether to flatten prior moves into setup stones.
            max_variations: Optional maximum number of variations.
            min_visits: Optional minimum visits threshold.

        Returns:
            Path to the written SGF file.

        Raises:
            ValueError: If ``filename_stem`` is not a single filename.
            KeyError: If no KataGo result has been stored for ``turn``.
            OSError: If the directory cannot be created or file cannot be
                written.
        """
        _validate_filename_stem(filename_stem)
        out_path = pathlib.Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        target_file = out_path / f"{filename_stem}_q{turn}.sgf"
        sgf_bytes = self.generate_sgfs_for_turn(
            turn,
            one_per_variation=False,
            truncate=truncate,
            max_variations=max_variations,
            min_visits=min_visits,
        )[0]
        target_file.write_bytes(sgf_bytes)
        return target_file

    def write_anki(
        self,
        turn: int,
        output_dir: str | pathlib.Path,
        filename_stem: str,
        *,
        truncate: bool = False,
        max_variations: int | None = None,
        min_visits: int | None = None,
    ) -> pathlib.Path:
        """Writes an Anki deck file (one SGF per line) for ``turn``.

        Args:
            turn: Analyzed game turn number.
            output_dir: Destination directory (created if missing).
            filename_stem: Base filename stem without extension.
            truncate: Whether to flatten prior moves into setup stones.
            max_variations: Optional maximum number of variations.
            min_visits: Optional minimum visits threshold.

        Returns:
            Path to the written Anki deck text file.

        Raises:
            ValueError: If ``filename_stem`` is not a single filename.
            KeyError: If no KataGo result has been stored for ``turn``.
            OSError: If the directory cannot be created or file cannot be
                written.
        """
        _validate_filename_stem(filename_stem)
        out_path = pathlib.Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        target_file = out_path / f"{filename_stem}_q{turn}_deck.txt"
        entries = self.generate_sgfs_for_turn(
            turn,
            one_per_variation=True,
            truncate=truncate,
            max_variations=max_variations,
            min_visits=min_visits,
        )
        if not entries:
            _LOGGER.warning(
                "No variations matched for turn %d; writing header-only Anki "
                "file %s.",
                turn,
                target_file,
            )
        with target_file.open("wb") as handle:
            handle.write(ANKI_HEADER)
            for entry in entries:
                handle.write(entry)
        return target_file
