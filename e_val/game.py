"""High-level Go game container pairing parsed SGF data with analysis rules."""

from __future__ import annotations

import dataclasses
import pathlib

from e_val import sgf_parser

DEFAULT_RULES = "japanese"


@dataclasses.dataclass(frozen=True)
class Game:
    """Game ready for KataGo analysis.

    Attributes:
        parsed: The underlying parsed SGF game.
        rules: KataGo rules identifier (e.g., ``"japanese"``).
        komi: Effective komi to send to KataGo, or ``None`` to let KataGo
            choose the default komi for ``rules``.
        source_path: Optional path to the originating SGF file.
    """

    parsed: sgf_parser.ParsedGame
    rules: str
    komi: float | None
    source_path: pathlib.Path | None = None

    @classmethod
    def from_sgf_file(
        cls,
        path: str | pathlib.Path,
        *,
        rules: str | None = None,
        komi: float | None = None,
        game_index: int = 0,
    ) -> Game:
        """Loads an SGF file and resolves effective rules and komi.

        Args:
            path: Path to the SGF file.
            rules: Optional explicit KataGo rules override. When ``None``,
                uses the rules inferred from the SGF ``RU`` property or falls
                back to ``"japanese"``.
            komi: Optional explicit komi override. When ``None``, uses the
                validated komi from the SGF ``KM`` property (if any).
            game_index: Zero-based index for multi-game SGF collections.

        Returns:
            Configured :class:`Game` instance.

        Raises:
            FileNotFoundError: If the SGF file does not exist.
            SgfParseError: If the SGF cannot be parsed.
            ValueError: If an explicit ``komi`` is invalid for KataGo.
        """
        file_path = pathlib.Path(path)
        parsed = sgf_parser.load_sgf(file_path, game_index=game_index)
        return cls.from_parsed(
            parsed,
            rules=rules,
            komi=komi,
            source_path=file_path,
        )

    @classmethod
    def from_parsed(
        cls,
        parsed: sgf_parser.ParsedGame,
        *,
        rules: str | None = None,
        komi: float | None = None,
        source_path: pathlib.Path | None = None,
    ) -> Game:
        """Creates a :class:`Game` from an already-parsed SGF.

        Args:
            parsed: Parsed SGF game.
            rules: Optional explicit KataGo rules override.
            komi: Optional explicit komi override.
            source_path: Optional path to the originating SGF file.

        Returns:
            Configured :class:`Game` instance.

        Raises:
            ValueError: If an explicit ``komi`` is outside KataGo's supported
                range or is not an integer/half-integer.
        """
        if komi is not None and not sgf_parser.is_valid_katago_komi(komi):
            raise ValueError(
                f"Invalid komi {komi}: KataGo requires an integer or "
                "half-integer in [-150.0, 150.0]."
            )

        effective_rules = (
            rules
            if rules is not None
            else (parsed.metadata.inferred_rules or DEFAULT_RULES)
        )
        effective_komi = komi if komi is not None else parsed.metadata.komi
        return cls(
            parsed=parsed,
            rules=effective_rules,
            komi=effective_komi,
            source_path=source_path,
        )

    @property
    def metadata(self) -> sgf_parser.GameMetadata:
        """Returns the SGF metadata."""
        return self.parsed.metadata

    @property
    def board_size(self) -> int:
        """Returns the square board side length."""
        return self.parsed.metadata.board_size

    @property
    def moves(self) -> tuple[sgf_parser.Move, ...]:
        """Returns the sequence of main-line moves."""
        return self.parsed.moves

    @property
    def num_turns(self) -> int:
        """Returns the number of moves (valid turns are ``0..num_turns``)."""
        return self.parsed.num_turns
