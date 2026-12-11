"""E-Val: Generate SGF files and Anki decks from KataGo analysis variations."""

from e_val import analysis_engine
from e_val import analysis_query
from e_val import board
from e_val import game
from e_val import sgf_parser

AnalysisEngine = analysis_engine.AnalysisEngine
AnalysisEngineError = analysis_engine.AnalysisEngineError
AnalysisQuery = analysis_query.AnalysisQuery
Board = board.Board
Game = game.Game
GameMetadata = sgf_parser.GameMetadata
Move = sgf_parser.Move
ParsedGame = sgf_parser.ParsedGame
SgfParseError = sgf_parser.SgfParseError

__all__ = [
    "AnalysisEngine",
    "AnalysisEngineError",
    "AnalysisQuery",
    "Board",
    "Game",
    "GameMetadata",
    "Move",
    "ParsedGame",
    "SgfParseError",
    "analysis_engine",
    "analysis_query",
    "board",
    "game",
    "sgf_parser",
]
