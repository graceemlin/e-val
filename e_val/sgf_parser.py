"""Resilient SGF FF[4] parser and normalization helpers for Go games."""

from __future__ import annotations

import codecs
import copy
import dataclasses
import logging
import math
import pathlib
import re
from typing import Any

from sgfmill import sgf
from sgfmill import sgf_grammar

from e_val import board

_LOGGER = logging.getLogger(__name__)

MIN_BOARD_SIZE = 2
# sgfmill.sgf_properties.serialise_go_point supports boards up to 25x25.
MAX_BOARD_SIZE = 25
DEFAULT_BOARD_SIZE = 19
KATAGO_MIN_KOMI = -150.0
KATAGO_MAX_KOMI = 150.0

SUPPORTED_RULES: tuple[str, ...] = (
    "japanese",
    "chinese",
    "chinese-ogs",
    "chinese-kgs",
    "tromp-taylor",
    "korean",
    "stone-scoring",
    "aga",
    "bga",
    "new-zealand",
    "ancient-area",
    "ancient-territory",
)

_ENCODING_ALIASES: dict[str, str] = {
    "ascii": "ascii",
    "us-ascii": "ascii",
    "utf8": "utf-8",
    "utf-8": "utf-8",
    "utf_8": "utf-8",
    "latin1": "iso-8859-1",
    "latin-1": "iso-8859-1",
    "iso8859-1": "iso-8859-1",
    "iso-8859-1": "iso-8859-1",
    "iso_8859-1": "iso-8859-1",
    "cp1252": "cp1252",
    "windows-1252": "cp1252",
    "gb2312": "gb18030",
    "gb_2312-80": "gb18030",
    "gbk": "gb18030",
    "x-gbk": "gb18030",
    "gb18030": "gb18030",
    "big5": "big5hkscs",
    "big5-hkscs": "big5hkscs",
    "cp950": "big5hkscs",
    "shift_jis": "cp932",
    "shift-jis": "cp932",
    "sjis": "cp932",
    "ms932": "cp932",
    "cp932": "cp932",
    "euc-kr": "cp949",
    "euckr": "cp949",
    "ks_c_5601-1987": "cp949",
    "ksc5601": "cp949",
    "cp949": "cp949",
}

_RULES_ALIASES: dict[str, str] = {
    "japanese": "japanese",
    "jp": "japanese",
    "japan": "japanese",
    "nihon kiin": "japanese",
    "nihon-kiin": "japanese",
    "chinese": "chinese",
    "cn": "chinese",
    "china": "chinese",
    "chinese-ogs": "chinese-ogs",
    "chinese_ogs": "chinese-ogs",
    "chinese-kgs": "chinese-kgs",
    "chinese_kgs": "chinese-kgs",
    "korean": "korean",
    "kr": "korean",
    "korea": "korean",
    "hanguk": "korean",
    "aga": "aga",
    "bga": "bga",
    "tromp-taylor": "tromp-taylor",
    "tromp_taylor": "tromp-taylor",
    "tromp taylor": "tromp-taylor",
    "tt": "tromp-taylor",
    "new-zealand": "new-zealand",
    "new_zealand": "new-zealand",
    "new zealand": "new-zealand",
    "nz": "new-zealand",
    "stone-scoring": "stone-scoring",
    "stone_scoring": "stone-scoring",
    "stone scoring": "stone-scoring",
    "ancient-area": "ancient-area",
    "ancient_area": "ancient-area",
    "ancient area": "ancient-area",
    "ancient-territory": "ancient-territory",
    "ancient_territory": "ancient-territory",
    "ancient territory": "ancient-territory",
}

_CA_SCAN_RE = re.compile(rb"CA\[([^\]]+)\]")
_COMMA_FLOAT_RE = re.compile(r"^[+-]?\d+,\d+$")
_TRAIL_BYTE_COLLISION_CODECS: frozenset[str] = frozenset(
    {"cp932", "gb18030", "big5hkscs", "cp949"}
)
_WESTERN_CODECS: frozenset[str] = frozenset({"ascii", "iso8859-1", "cp1252"})
_FALLBACK_ENCODINGS: tuple[str, ...] = (
    "utf-8",
    "gb18030",
    "cp949",
    "cp932",
    "big5hkscs",
    "iso-8859-1",
)
_WESTERN_FALLBACK_ENCODINGS: tuple[str, ...] = (
    "utf-8",
    "iso-8859-1",
    "cp1252",
)


class SgfParseError(ValueError):
    """Raised when an SGF file or byte stream cannot be parsed as a Go game."""


@dataclasses.dataclass(frozen=True)
class Move:
    """A single Go move or pass along the main line.

    Attributes:
        color: Stone color (``"b"`` or ``"w"``).
        point: Board coordinate ``(row, col)``, or ``None`` for a pass.
    """

    color: board.Color
    point: board.Point | None

    @property
    def is_pass(self) -> bool:
        """Returns True if this move is a pass."""
        return self.point is None


@dataclasses.dataclass(frozen=True)
class NodeEvent:
    """Setup stone edits and/or move present on a single main-sequence node.

    Attributes:
        node_index: Zero-based index along the game's main sequence.
        black_setup: Sorted coordinates from ``AB`` on this node.
        white_setup: Sorted coordinates from ``AW`` on this node.
        empty_setup: Sorted coordinates from ``AE`` on this node.
        move: Move played on this node, if any.
    """

    node_index: int
    black_setup: tuple[board.Point, ...]
    white_setup: tuple[board.Point, ...]
    empty_setup: tuple[board.Point, ...]
    move: Move | None

    @property
    def has_setup(self) -> bool:
        """Returns True if the node contains ``AB``, ``AW``, or ``AE``."""
        return bool(self.black_setup or self.white_setup or self.empty_setup)


@dataclasses.dataclass(frozen=True)
class GameMetadata:
    """Normalized metadata extracted from an SGF root node.

    Attributes:
        board_size: Square board side length (2..25).
        black_player: Black player name (``PB``), if present.
        white_player: White player name (``PW``), if present.
        black_rank: Black player rank (``BR``), if present.
        white_rank: White player rank (``WR``), if present.
        komi: Validated KataGo-compatible komi (``KM``), or ``None``.
        handicap: Non-negative handicap stone count (``HA``), or ``None``.
        rules_raw: Raw ``RU`` string from the SGF, if present.
        inferred_rules: Mapped KataGo shorthand rules name, or ``None``.
        charset: Resolved Python codec name in uppercase.
        game_name: Game name (``GN``), if present.
        result: Game result string (``RE``), if present.
    """

    board_size: int
    black_player: str | None = None
    white_player: str | None = None
    black_rank: str | None = None
    white_rank: str | None = None
    komi: float | None = None
    handicap: int | None = None
    rules_raw: str | None = None
    inferred_rules: str | None = None
    charset: str = "UTF-8"
    game_name: str | None = None
    result: str | None = None


@dataclasses.dataclass(frozen=True)
class ParsedGame:
    """Complete parsed representation of an SGF main line.

    Attributes:
        metadata: Normalized SGF root metadata.
        initial_stones: Sorted ``(color, point)`` setup stones before move 1.
        initial_player: Player to move at turn 0 (``"b"`` or ``"w"``).
        moves: Ordered tuple of main-line moves.
        turn_node_indices: Maps turn ``0..num_turns`` to main-sequence node
            index (or ``-1`` when turn 0 precedes a move stored on the root).
        node_events: Per-node setup and move records along the main sequence.
        first_midgame_setup_node: First node index introducing setup edits
            after turn 0, or ``None``.
        encoding: Resolved Python codec used to decode property bytes.
        game_index: Zero-based index of this game in the input SGF collection.
        warnings: Non-fatal parse warnings collected while loading the SGF.
    """

    metadata: GameMetadata
    initial_stones: tuple[tuple[board.Color, board.Point], ...]
    initial_player: board.Color
    moves: tuple[Move, ...]
    turn_node_indices: tuple[int, ...]
    node_events: tuple[NodeEvent, ...]
    first_midgame_setup_node: int | None
    encoding: str
    game_index: int
    warnings: tuple[str, ...]
    _coarse_game: Any = dataclasses.field(repr=False, compare=False)

    @property
    def num_turns(self) -> int:
        """Returns the number of moves (valid turns are ``0..num_turns``)."""
        return len(self.moves)

    def requires_flattened_history(self, turn: int) -> bool:
        """Returns True if mid-game setup stones precede or lie on ``turn``.

        KataGo's ``moves`` list cannot represent mid-game ``AB``/``AW``/``AE``
        edits directly. For turns affected by mid-game setup nodes, callers
        should materialize the board state at ``turn`` into ``initialStones``.

        Args:
            turn: Turn number in ``0..num_turns``.

        Returns:
            True when ``turn`` is affected by a mid-game setup node.

        Raises:
            ValueError: If ``turn`` is out of range ``0..num_turns``.
        """
        if not 0 <= turn <= self.num_turns:
            raise ValueError(
                f"Turn {turn} is out of range [0, {self.num_turns}]."
            )
        if self.first_midgame_setup_node is None:
            return False
        node_index = self.turn_node_indices[turn]
        return node_index >= self.first_midgame_setup_node

    def board_at_turn(
        self, turn: int, *, include_last_move: bool = True
    ) -> board.Board:
        """Reconstructs the Go board position at ``turn``.

        Args:
            turn: Turn number in ``0..num_turns``.
            include_last_move: If True, includes the move played at ``turn``.
                If False, stops immediately before the move played at ``turn``
                (useful when truncating an SGF while keeping the final move
                node intact).

        Returns:
            Reconstructed :class:`e_val.board.Board` instance.

        Raises:
            ValueError: If ``turn`` is out of range ``0..num_turns``.
        """
        if not 0 <= turn <= self.num_turns:
            raise ValueError(
                f"Turn {turn} is out of range [0, {self.num_turns}]."
            )

        state = board.Board(self.metadata.board_size)
        target_node_index = self.turn_node_indices[turn]
        if target_node_index < 0:
            root_event = self.node_events[0]
            if root_event.has_setup:
                state.apply_setup(
                    root_event.black_setup,
                    root_event.white_setup,
                    root_event.empty_setup,
                )
            return state

        for event in self.node_events:
            if event.node_index > target_node_index:
                break
            if event.has_setup:
                state.apply_setup(
                    event.black_setup,
                    event.white_setup,
                    event.empty_setup,
                )
            is_target = event.node_index == target_node_index
            if event.move is not None and (include_last_move or not is_target):
                state.play(event.move.color, event.move.point)
        return state

    def next_player_at_turn(self, turn: int) -> board.Color:
        """Determines the expected player to move at ``turn``.

        Args:
            turn: Turn number in ``0..num_turns``.

        Returns:
            ``"b"`` or ``"w"``.

        Raises:
            ValueError: If ``turn`` is out of range.
        """
        if not 0 <= turn <= self.num_turns:
            raise ValueError(
                f"Turn {turn} is out of range [0, {self.num_turns}]."
            )
        if turn == 0:
            return self.initial_player
        if turn < self.num_turns:
            return self.moves[turn].color
        return board.opponent_of(self.moves[turn - 1].color)

    def build_sgf_game(self) -> sgf.Sgf_game:
        """Reconstructs a fresh, mutable ``sgfmill`` ``Sgf_game`` instance.

        Deep-copies the cached normalized coarse game tree so callers can
        mutate and serialize per-turn exports without re-parsing raw bytes.
        The returned game preserves :attr:`encoding`; exporters may set
        ``CA[UTF-8]`` on the root node before calling ``serialise()``.

        Returns:
            A fresh ``sgfmill.sgf.Sgf_game`` instance.
        """
        coarse_copy = copy.deepcopy(self._coarse_game)
        return sgf.Sgf_game.from_coarse_game_tree(
            coarse_copy, override_encoding=self.encoding
        )


def is_valid_katago_komi(komi: float) -> bool:
    """Returns True if ``komi`` is an integer or half-integer in [-150, 150]."""
    if not math.isfinite(komi):
        return False
    if not KATAGO_MIN_KOMI <= komi <= KATAGO_MAX_KOMI:
        return False
    return math.isclose(komi * 2.0, round(komi * 2.0), abs_tol=1e-9)


def infer_katago_rules(rules_str: str | None) -> str | None:
    """Maps an SGF ``RU`` property string to a KataGo shorthand rules name.

    Args:
        rules_str: Raw ``RU`` string from an SGF file, or ``None``.

    Returns:
        Matching KataGo rules identifier (e.g., ``"japanese"``), or ``None`` if
        unrecognized.
    """
    if not rules_str:
        return None
    normalized = " ".join(rules_str.strip().lower().split())
    if normalized in _RULES_ALIASES:
        return _RULES_ALIASES[normalized]
    if normalized.endswith(" rules"):
        trimmed = normalized[: -len(" rules")].strip()
        if trimmed in _RULES_ALIASES:
            return _RULES_ALIASES[trimmed]
    return None


def _normalize_encoding_name(raw_name: str) -> str | None:
    """Normalizes an SGF ``CA`` charset name to a valid Python codec name."""
    cleaned = raw_name.strip().lower()
    if not cleaned:
        return None
    candidate = _ENCODING_ALIASES.get(cleaned, cleaned)
    try:
        return codecs.lookup(candidate).name
    except LookupError:
        return None


def _has_3plus_byte_utf8(data: bytes) -> bool:
    """Returns True if ``data`` is valid UTF-8 with at least one 3+ byte char.

    Used to distinguish genuinely re-saved UTF-8 CJK files carrying a stale
    legacy ``CA[...]`` header from authentic GB2312/Shift-JIS/Latin-1 bytes
    that happen to form valid 2-byte UTF-8 sequences (e.g., GB2312 ``谢`` =
    ``0xd0 0xbb`` or Shift-JIS ``ﾃ`` + lead byte).
    """
    if data.isascii():
        return False
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return any(ord(ch) >= 0x800 for ch in decoded)


def _has_adjacent_high_bytes(data: bytes) -> bool:
    """Returns True if ``data`` contains two consecutive bytes >= 0x80."""
    prev_high = False
    for byte in data:
        is_high = byte >= 0x80
        if is_high and prev_high:
            return True
        prev_high = is_high
    return False


def _preprocess_bom(
    raw_bytes: bytes, warnings: list[str]
) -> tuple[bytes, bool]:
    """Strips UTF-8 BOM or transcodes UTF-16 BOM input to UTF-8 bytes."""
    if raw_bytes.startswith(codecs.BOM_UTF8):
        return raw_bytes[len(codecs.BOM_UTF8) :], False
    if raw_bytes.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            decoded = raw_bytes.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise SgfParseError(
                f"Failed to decode UTF-16 SGF file: {exc}"
            ) from exc
        warnings.append("Transcoded UTF-16 SGF input to UTF-8.")
        return decoded.encode("utf-8"), True
    return raw_bytes, False


def _find_next_game_start(data: bytes, pos: int) -> int:
    """Returns the byte offset of the next ``(`` followed by ``;``, or -1."""
    n = len(data)
    while pos < n:
        start = data.find(b"(", pos)
        if start < 0:
            return -1
        look = start + 1
        while look < n and data[look] in b" \t\r\n":
            look += 1
        if look < n and data[look] == ord(";"):
            return start
        pos = start + 1
    return -1


def _scan_game_standard(data: bytes, start: int) -> tuple[int, str | None]:
    """Scans one top-level SGF game using standard FF[4] byte escaping.

    Returns:
        A pair ``(end_offset, root_ca_value)`` where ``root_ca_value`` is the
        raw ASCII value of the root node's ``CA`` property (if encountered
        before any child node).
    """
    n = len(data)
    idx = data.find(b";", start + 1) + 1
    depth = 1
    in_value = False
    in_root_node = True
    root_ca: str | None = None
    current_prop = ""
    value_start = -1

    while idx < n and depth > 0:
        byte = data[idx]
        if in_value:
            if byte == ord("\\"):
                idx += 2
                continue
            if byte == ord("]"):
                if in_root_node and current_prop == "CA" and root_ca is None:
                    root_ca = data[value_start:idx].decode(
                        "ascii", errors="ignore"
                    )
                in_value = False
            idx += 1
            continue

        if byte == ord("["):
            in_value = True
            value_start = idx + 1
            idx += 1
            continue
        if byte == ord("("):
            in_root_node = False
            depth += 1
            idx += 1
            continue
        if byte == ord(")"):
            in_root_node = False
            depth -= 1
            idx += 1
            continue
        if byte == ord(";"):
            in_root_node = False
            current_prop = ""
            idx += 1
            continue
        if in_root_node and (
            ord("A") <= byte <= ord("Z") or ord("a") <= byte <= ord("z")
        ):
            ident_start = idx
            while idx < n and (
                ord("A") <= data[idx] <= ord("Z")
                or ord("a") <= data[idx] <= ord("z")
            ):
                idx += 1
            current_prop = data[ident_start:idx].decode("ascii")
            continue
        idx += 1

    return idx, root_ca


def _scan_game_with_codec(
    data: bytes, start: int, codec: str
) -> tuple[int, bytes] | None:
    r"""Scans and transcodes one SGF game using an incremental CJK decoder.

    Tracks multibyte character boundaries with ``codecs.getincrementaldecoder``
    so CJK trail bytes ``0x5c`` (``\``) and ``0x5d`` (``]``) are decoded as
    characters rather than mistaken for SGF escape or closing delimiters, while
    genuine ASCII ``\]`` and ``\\`` escapes are preserved intact.

    Returns:
        ``(end_offset, utf8_game_bytes)`` on clean balanced decode, or ``None``
        if decoding fails or does not balance parentheses.
    """
    n = len(data)
    decoder = codecs.getincrementaldecoder(codec)(errors="strict")
    out_chars: list[str] = ["("]
    idx = start + 1
    depth = 1
    in_value = False
    escaped = False

    while idx < n and depth > 0:
        try:
            text = decoder.decode(data[idx : idx + 1], final=False)
        except UnicodeDecodeError as exc:
            _LOGGER.debug(
                "Incremental %s decode failed at offset %d: %s",
                codec,
                idx,
                exc,
            )
            return None
        idx += 1
        if not text:
            continue

        for ch in text:
            out_chars.append(ch)
            if in_value:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == "]":
                    in_value = False
            elif ch == "[":
                in_value = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1

    try:
        tail = decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return None
    if tail:
        out_chars.append(tail)

    if depth != 0 or in_value:
        return None
    return idx, "".join(out_chars).encode("utf-8")


def _extract_game_slices(
    data: bytes, *, transcoded_utf16: bool
) -> list[tuple[bytes, bool]]:
    """Splits raw SGF bytes into ``(game_bytes, transcoded_to_utf8)`` items.

    Each top-level game tree is scanned independently so heterogeneous
    multi-game collections (e.g., UTF-8 + Shift-JIS or GB2312 + Shift-JIS) are
    decoded cleanly without cross-game corruption.
    """
    slices: list[tuple[bytes, bool]] = []
    pos = 0

    while True:
        start = _find_next_game_start(data, pos)
        if start < 0:
            break

        end_std, root_ca = _scan_game_standard(data, start)
        std_slice = data[start:end_std]

        if transcoded_utf16:
            slices.append((std_slice, True))
            pos = end_std
            continue

        codec: str | None = None
        if root_ca is not None:
            normalized = _normalize_encoding_name(root_ca)
            if normalized in _TRAIL_BYTE_COLLISION_CODECS:
                codec = normalized

        # Handle CJK games declaring CA[Shift_JIS/GBK/GB2312/Big5/EUC-KR],
        # unless the slice is actually UTF-8 text with 3+ byte CJK characters
        # carrying a stale legacy CA header.
        if codec is not None and not _has_3plus_byte_utf8(std_slice):
            scanned = _scan_game_with_codec(data, start, codec)
            if scanned is not None:
                end_cjk, utf8_bytes = scanned
                slices.append((utf8_bytes, True))
                pos = end_cjk
                continue

        # Handle rare case where a CJK 0x5c/0x5d trail byte appeared *before*
        # CA[...] inside the root node, hiding root CA from standard scanning.
        if codec is None and not _has_3plus_byte_utf8(std_slice):
            recovered = _try_recover_hidden_cjk_game(data, start, std_slice)
            if recovered is not None:
                end_cjk, utf8_bytes = recovered
                slices.append((utf8_bytes, True))
                pos = end_cjk
                continue

        slices.append((std_slice, False))
        pos = end_std

    return slices


def _try_recover_hidden_cjk_game(
    data: bytes, start: int, std_slice: bytes
) -> tuple[int, bytes] | None:
    """Attempts CJK codec scanning if a trail byte hid ``CA[...]`` in root."""
    if std_slice.isascii():
        return None
    seen_codecs: set[str] = set()
    for match in _CA_SCAN_RE.finditer(std_slice):
        declared = match.group(1).decode("ascii", errors="ignore")
        codec = _normalize_encoding_name(declared)
        if codec not in _TRAIL_BYTE_COLLISION_CODECS or codec in seen_codecs:
            continue
        seen_codecs.add(codec)
        scanned = _scan_game_with_codec(data, start, codec)
        if scanned is None:
            continue
        end_cjk, utf8_bytes = scanned
        try:
            col = sgf_grammar.parse_sgf_collection(utf8_bytes)
        except ValueError:
            continue
        if col and col[0].sequence:
            root_ca_vals = col[0].sequence[0].get("CA")
            if root_ca_vals:
                parsed_codec = _normalize_encoding_name(
                    root_ca_vals[0].decode("ascii", errors="ignore")
                )
                if parsed_codec == codec:
                    return end_cjk, utf8_bytes
    return None


def _detect_non_uppercase_property_ids(game_bytes: bytes) -> list[str]:
    """Finds SGF property IDs with lowercase letters outside bracket values."""
    found: list[str] = []
    seen: set[str] = set()
    n = len(game_bytes)
    idx = 0
    in_value = False

    while idx < n:
        byte = game_bytes[idx]
        if in_value:
            if byte == ord("\\"):
                idx += 2
                continue
            if byte == ord("]"):
                in_value = False
            idx += 1
            continue

        if byte == ord("["):
            in_value = True
            idx += 1
            continue

        if ord("a") <= byte <= ord("z") or ord("A") <= byte <= ord("Z"):
            ident_start = idx
            while idx < n and (
                ord("a") <= game_bytes[idx] <= ord("z")
                or ord("A") <= game_bytes[idx] <= ord("Z")
            ):
                idx += 1
            look = idx
            while look < n and game_bytes[look] in b" \t\r\n":
                look += 1
            if look < n and game_bytes[look] == ord("["):
                ident = game_bytes[ident_start:idx].decode("ascii")
                if any(ch.islower() for ch in ident) and ident not in seen:
                    seen.add(ident)
                    found.append(ident)
            continue

        idx += 1

    return found


def _iter_coarse_property_values(
    coarse_tree: Any,
) -> list[tuple[str, bytes]]:
    """Collects ``(prop_id, raw_bytes)`` across all nodes in a coarse tree."""
    collected: list[tuple[str, bytes]] = []
    stack = [coarse_tree]
    while stack:
        tree = stack.pop()
        for prop_map in tree.sequence:
            for prop_id, values in prop_map.items():
                for raw_val in values:
                    collected.append((prop_id, raw_val))
        stack.extend(tree.children)
    return collected


def _can_decode_all_properties(
    prop_values: list[tuple[str, bytes]], encoding: str
) -> bool:
    """Returns True if every property value in the tree decodes cleanly."""
    for _, raw_val in prop_values:
        try:
            raw_val.decode(encoding)
        except UnicodeDecodeError:
            return False
    return True


def _has_3plus_byte_utf8_properties(
    prop_values: list[tuple[str, bytes]],
) -> bool:
    """Returns True if all values are UTF-8 and at least one has >= 3 bytes."""
    found_3plus = False
    for _, raw_val in prop_values:
        try:
            decoded = raw_val.decode("utf-8")
        except UnicodeDecodeError:
            return False
        if any(ord(ch) >= 0x800 for ch in decoded):
            found_3plus = True
    return found_3plus


def _resolve_encoding(
    coarse_game: Any,
    transcoded_to_utf8: bool,
    warnings: list[str],
) -> str:
    """Selects a valid codec for decoding the selected SGF game tree."""
    if transcoded_to_utf8:
        return "utf-8"

    prop_values = _iter_coarse_property_values(coarse_game)
    root_props = coarse_game.sequence[0]
    all_valid_utf8 = _can_decode_all_properties(prop_values, "utf-8")
    has_3plus_utf8 = _has_3plus_byte_utf8_properties(prop_values)

    if root_props.get("CA"):
        raw_ca = root_props["CA"][0].decode("ascii", errors="replace").strip()
        normalized = _normalize_encoding_name(raw_ca)
        if normalized is not None:
            # Handle files re-saved as UTF-8 (with 3+ byte Unicode/CJK chars)
            # while retaining a stale legacy CA[...] header.
            if normalized != "utf-8" and has_3plus_utf8:
                warnings.append(
                    f"Declared SGF charset CA[{raw_ca}] conflicts with valid "
                    "UTF-8 content; decoding as UTF-8."
                )
                return "utf-8"
            if _can_decode_all_properties(prop_values, normalized):
                return normalized
            warnings.append(
                f"Declared SGF charset CA[{raw_ca}] failed to decode text "
                "properties; falling back to auto-detected encoding."
            )
            has_cjk_pairs = any(
                _has_adjacent_high_bytes(raw_val) for _, raw_val in prop_values
            )
            if normalized in _WESTERN_CODECS or not has_cjk_pairs:
                fallbacks = _WESTERN_FALLBACK_ENCODINGS
            else:
                fallbacks = _FALLBACK_ENCODINGS
        else:
            warnings.append(
                f"Unknown SGF charset CA[{raw_ca}]; falling back to "
                "auto-detected encoding."
            )
            has_cjk_pairs = any(
                _has_adjacent_high_bytes(raw_val) for _, raw_val in prop_values
            )
            fallbacks = (
                _FALLBACK_ENCODINGS
                if has_cjk_pairs
                else _WESTERN_FALLBACK_ENCODINGS
            )

        for candidate in fallbacks:
            if _can_decode_all_properties(prop_values, candidate):
                return candidate
        return "iso-8859-1"

    # No CA property declared: prefer UTF-8 when this game's properties are
    # valid UTF-8, otherwise fall back to the SGF FF[4] default ISO-8859-1.
    if all_valid_utf8:
        return "utf-8"
    return "iso-8859-1"


def _normalize_sz_property(
    root_props: dict[str, list[bytes]], warnings: list[str] | None
) -> int:
    """Validates and normalizes ``SZ`` on a coarse root property map."""
    if not root_props.get("SZ"):
        return DEFAULT_BOARD_SIZE

    raw_sz = root_props["SZ"][0].decode("ascii", errors="replace").strip()
    if not raw_sz:
        del root_props["SZ"]
        if warnings is not None:
            warnings.append(
                "Empty SZ property in SGF root; defaulting to 19x19."
            )
        return DEFAULT_BOARD_SIZE

    if ":" in raw_sz:
        parts = raw_sz.split(":")
        if len(parts) != 2:
            raise SgfParseError(f"Malformed SZ property: {raw_sz!r}")
        try:
            width = int(parts[0].strip())
            height = int(parts[1].strip())
        except ValueError as exc:
            raise SgfParseError(f"Malformed SZ property: {raw_sz!r}") from exc
        if width != height:
            raise SgfParseError(
                f"Rectangular board size {width}x{height} (SZ[{raw_sz}]) is "
                "not supported; only square boards are supported."
            )
        size = width
        root_props["SZ"] = [str(size).encode("ascii")]
    else:
        try:
            size = int(raw_sz)
        except ValueError as exc:
            raise SgfParseError(f"Invalid SZ property: {raw_sz!r}") from exc

    if not MIN_BOARD_SIZE <= size <= MAX_BOARD_SIZE:
        raise SgfParseError(
            f"Unsupported board size {size}; expected between "
            f"{MIN_BOARD_SIZE} and {MAX_BOARD_SIZE}."
        )
    return size


def _validate_gm_property(root_props: dict[str, list[bytes]]) -> None:
    """Ensures ``GM`` (if present and non-empty) specifies Go (``1``)."""
    if not root_props.get("GM"):
        return
    raw_gm = root_props["GM"][0].decode("ascii", errors="replace").strip()
    if not raw_gm:
        return
    try:
        gm_val = int(raw_gm)
    except ValueError as exc:
        raise SgfParseError(f"Invalid GM property: {raw_gm!r}") from exc
    if gm_val != 1:
        raise SgfParseError(
            f"Unsupported SGF game type GM[{gm_val}]; only Go (GM[1]) is "
            "supported."
        )


def _get_optional_text(root: Any, prop_id: str) -> str | None:
    """Safely fetches a decoded text property from an SGF node."""
    if not root.has_property(prop_id):
        return None
    try:
        value = root.get(prop_id)
    except (KeyError, ValueError, UnicodeDecodeError) as exc:
        _LOGGER.debug("Ignoring unreadable SGF property %s: %s", prop_id, exc)
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return str(value)


def _parse_komi(root: Any, warnings: list[str]) -> float | None:
    """Safely parses ``KM`` with handling for empty, comma, or invalid data."""
    if not root.has_property("KM"):
        return None
    raw_bytes = root.get_raw("KM")
    raw_str = raw_bytes.decode("ascii", errors="replace").strip()
    if not raw_str:
        return None

    normalized = raw_str
    if _COMMA_FLOAT_RE.match(raw_str):
        normalized = raw_str.replace(",", ".")
        warnings.append(
            f"Normalized comma decimal komi KM[{raw_str}] to {normalized}."
        )

    try:
        komi = float(normalized)
    except ValueError:
        warnings.append(
            f"Ignoring non-numeric komi KM[{raw_str}]; omitting komi from "
            "query (use --komi to override)."
        )
        return None

    if not math.isfinite(komi):
        warnings.append(
            f"Ignoring non-finite komi KM[{raw_str}]; omitting komi from query."
        )
        return None

    if not is_valid_katago_komi(komi):
        warnings.append(
            f"Komi {komi} from SGF is not a KataGo-supported integer or "
            "half-integer in [-150, 150]; omitting from query "
            "(use --komi to set explicitly)."
        )
        return None

    return komi


def _parse_handicap(root: Any, warnings: list[str]) -> int | None:
    """Safely parses ``HA`` from an SGF root node."""
    if not root.has_property("HA"):
        return None
    raw_str = root.get_raw("HA").decode("ascii", errors="replace").strip()
    if not raw_str:
        return None
    try:
        handicap = int(raw_str)
    except ValueError:
        warnings.append(f"Ignoring invalid handicap property HA[{raw_str}].")
        return None
    if handicap < 0:
        warnings.append(f"Ignoring negative handicap HA[{handicap}].")
        return None
    return handicap


def _parse_pl_property(node: Any, warnings: list[str]) -> board.Color | None:
    """Safely parses a ``PL`` (player to play) property."""
    if not node.has_property("PL"):
        return None
    raw_str = node.get_raw("PL").decode("ascii", errors="replace").strip()
    lower = raw_str.lower()
    if lower == board.BLACK:
        return board.BLACK
    if lower == board.WHITE:
        return board.WHITE
    warnings.append(f"Ignoring invalid PL property PL[{raw_str}].")
    return None


def format_unsupported_rules_warning(rules_raw: str) -> str:
    """Formats the warning for an unsupported SGF ``RU`` value."""
    return (
        f"Unsupported SGF ruleset RU[{rules_raw}]; defaulting to "
        "japanese (use --rules to override)."
    )


def _extract_metadata(
    root: Any,
    board_size: int,
    encoding: str,
    warnings: list[str],
) -> GameMetadata:
    """Extracts normalized :class:`GameMetadata` from an SGF root node."""
    rules_raw = _get_optional_text(root, "RU")
    inferred_rules = infer_katago_rules(rules_raw)
    if rules_raw is not None and inferred_rules is None:
        warnings.append(format_unsupported_rules_warning(rules_raw))
    return GameMetadata(
        board_size=board_size,
        black_player=_get_optional_text(root, "PB"),
        white_player=_get_optional_text(root, "PW"),
        black_rank=_get_optional_text(root, "BR"),
        white_rank=_get_optional_text(root, "WR"),
        komi=_parse_komi(root, warnings),
        handicap=_parse_handicap(root, warnings),
        rules_raw=rules_raw,
        inferred_rules=inferred_rules,
        charset=encoding.upper(),
        game_name=_get_optional_text(root, "GN"),
        result=_get_optional_text(root, "RE"),
    )


def _extract_main_line(
    sgf_game: sgf.Sgf_game,
    metadata: GameMetadata,
    warnings: list[str],
) -> tuple[
    tuple[tuple[board.Color, board.Point], ...],
    board.Color,
    tuple[Move, ...],
    tuple[int, ...],
    tuple[NodeEvent, ...],
    int | None,
]:
    """Walks the main sequence, building setup stones, moves, and turn maps."""
    main_sequence = sgf_game.get_main_sequence()
    initial_board = board.Board(metadata.board_size)
    moves: list[Move] = []
    turn_node_indices: list[int] = [0]
    node_events: list[NodeEvent] = []
    explicit_player: board.Color | None = None
    first_midgame_setup_node: int | None = None

    for idx, node in enumerate(main_sequence):
        if node.has_property("B") and node.has_property("W"):
            raise SgfParseError(
                f"Node {idx} contains both B and W move properties."
            )

        try:
            ab_set, aw_set, ae_set = node.get_setup_stones()
        except ValueError as exc:
            raise SgfParseError(
                f"Invalid setup stone coordinate at node {idx}: {exc}"
            ) from exc

        try:
            move_color, move_point = node.get_move()
        except ValueError as exc:
            raise SgfParseError(
                f"Invalid move coordinate at node {idx}: {exc}"
            ) from exc

        node_move: Move | None = None
        if move_color is not None:
            if move_color not in (board.BLACK, board.WHITE):
                raise SgfParseError(
                    f"Invalid move color {move_color!r} at node {idx}."
                )
            node_move = Move(color=move_color, point=move_point)

        black_setup = tuple(sorted(ab_set))
        white_setup = tuple(sorted(aw_set))
        empty_setup = tuple(sorted(ae_set))
        has_setup = bool(black_setup or white_setup or empty_setup)

        node_events.append(
            NodeEvent(
                node_index=idx,
                black_setup=black_setup,
                white_setup=white_setup,
                empty_setup=empty_setup,
                move=node_move,
            )
        )

        if not moves:
            if node_move is None:
                if has_setup:
                    initial_board.apply_setup(
                        black_setup, white_setup, empty_setup
                    )
                pl_value = _parse_pl_property(node, warnings)
                if pl_value is not None:
                    explicit_player = pl_value
                turn_node_indices[0] = idx
            elif idx == 0:
                # Root node contains both optional setup/PL and the first move;
                # turn 0 represents the board before the root move.
                if has_setup:
                    initial_board.apply_setup(
                        black_setup, white_setup, empty_setup
                    )
                pl_value = _parse_pl_property(node, warnings)
                if pl_value is not None:
                    explicit_player = pl_value
                turn_node_indices[0] = -1
                warnings.append(
                    "Root node contains a move property directly; turn 0 "
                    "represents the position before the root move."
                )
                moves.append(node_move)
                turn_node_indices.append(idx)
            else:
                # Non-root node with the first move: do not bleed its setup/PL
                # back into turn 0. Treat setup on this node as mid-game setup.
                if has_setup and first_midgame_setup_node is None:
                    first_midgame_setup_node = idx
                    warnings.append(
                        f"Node {idx} mixes setup stones (AB/AW/AE) with a "
                        "move; turns at or after this node will flatten board "
                        "state into initialStones for KataGo."
                    )
                moves.append(node_move)
                turn_node_indices.append(idx)
        else:
            if has_setup and first_midgame_setup_node is None:
                first_midgame_setup_node = idx
                warnings.append(
                    f"Node {idx} contains mid-game setup stones (AB/AW/AE); "
                    "turns at or after this node will flatten board state "
                    "into initialStones for KataGo."
                )
            if node_move is not None:
                moves.append(node_move)
                turn_node_indices.append(idx)

    black_init, white_init = initial_board.occupied_points()
    initial_stones = tuple(
        [(board.BLACK, pt) for pt in black_init]
        + [(board.WHITE, pt) for pt in white_init]
    )

    if explicit_player is not None:
        initial_player = explicit_player
    elif moves:
        initial_player = moves[0].color
    elif (metadata.handicap is not None and metadata.handicap >= 2) or (
        len(black_init) >= 2 and not white_init
    ):
        initial_player = board.WHITE
    else:
        initial_player = board.BLACK

    return (
        initial_stones,
        initial_player,
        tuple(moves),
        tuple(turn_node_indices),
        tuple(node_events),
        first_midgame_setup_node,
    )


def parse_sgf_bytes(raw_bytes: bytes, *, game_index: int = 0) -> ParsedGame:
    """Parses raw SGF bytes into a normalized :class:`ParsedGame`.

    Args:
        raw_bytes: Raw bytes of an SGF file.
        game_index: Zero-based index of the game to select in an SGF
            collection.

    Returns:
        A fully validated :class:`ParsedGame`.

    Raises:
        SgfParseError: If the bytes do not contain a valid Go SGF game or
            ``game_index`` is out of range.
    """
    if not raw_bytes or not raw_bytes.strip():
        raise SgfParseError("SGF input is empty.")

    warnings: list[str] = []
    cleaned_bytes, transcoded_utf16 = _preprocess_bom(raw_bytes, warnings)
    game_slices = _extract_game_slices(
        cleaned_bytes, transcoded_utf16=transcoded_utf16
    )
    if not game_slices:
        # Delegate to sgfmill for consistent syntax error reporting.
        try:
            sgf_grammar.parse_sgf_collection(cleaned_bytes)
        except ValueError as exc:
            raise SgfParseError(f"Invalid SGF syntax: {exc}") from exc
        raise SgfParseError("No SGF game trees found.")

    if not 0 <= game_index < len(game_slices):
        max_idx = len(game_slices) - 1
        raise SgfParseError(
            f"Game index {game_index} is out of range; SGF collection "
            f"contains {len(game_slices)} game(s) (valid: 0..{max_idx})."
        )
    if len(game_slices) > 1 and game_index == 0:
        warnings.append(
            f"SGF collection contains {len(game_slices)} games; analyzing "
            "game 0 (pass --game-index to select another)."
        )

    selected_slice, transcoded_to_utf8 = game_slices[game_index]
    non_upper_props = _detect_non_uppercase_property_ids(selected_slice)
    if non_upper_props:
        joined = ", ".join(non_upper_props[:5])
        warnings.append(
            f"SGF contains lowercase property identifier(s) ({joined}); "
            "SGF FF[4] requires uppercase identifiers, so lowercase letters "
            "are ignored."
        )

    try:
        collection = sgf_grammar.parse_sgf_collection(selected_slice)
    except ValueError as exc:
        raise SgfParseError(f"Invalid SGF syntax: {exc}") from exc
    if not collection:
        raise SgfParseError("No SGF game trees found.")
    coarse_game = collection[0]

    if not coarse_game.sequence:
        raise SgfParseError("SGF game tree has an empty root sequence.")

    root_props = coarse_game.sequence[0]
    _validate_gm_property(root_props)
    board_size = _normalize_sz_property(root_props, warnings)
    encoding = _resolve_encoding(coarse_game, transcoded_to_utf8, warnings)

    cached_coarse = copy.deepcopy(coarse_game)
    try:
        sgf_game = sgf.Sgf_game.from_coarse_game_tree(
            coarse_game, override_encoding=encoding
        )
    except ValueError as exc:
        raise SgfParseError(f"Failed to construct SGF game: {exc}") from exc

    metadata = _extract_metadata(
        sgf_game.get_root(), board_size, encoding, warnings
    )
    (
        initial_stones,
        initial_player,
        moves,
        turn_node_indices,
        node_events,
        first_midgame_setup_node,
    ) = _extract_main_line(sgf_game, metadata, warnings)

    return ParsedGame(
        metadata=metadata,
        initial_stones=initial_stones,
        initial_player=initial_player,
        moves=moves,
        turn_node_indices=turn_node_indices,
        node_events=node_events,
        first_midgame_setup_node=first_midgame_setup_node,
        encoding=encoding,
        game_index=game_index,
        warnings=tuple(warnings),
        _coarse_game=cached_coarse,
    )


def load_sgf(path: str | pathlib.Path, *, game_index: int = 0) -> ParsedGame:
    """Loads and parses an SGF file from disk.

    Args:
        path: Path to the SGF file.
        game_index: Zero-based index of the game in an SGF collection.

    Returns:
        Parsed :class:`ParsedGame`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        SgfParseError: If the file cannot be read or parsed as a Go SGF.
    """
    file_path = pathlib.Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"SGF file not found: {file_path}")
    if not file_path.is_file():
        raise SgfParseError(f"SGF path is not a file: {file_path}")
    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        raise SgfParseError(f"Failed to read {file_path}: {exc}") from exc
    return parse_sgf_bytes(raw_bytes, game_index=game_index)
