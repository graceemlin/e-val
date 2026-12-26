"""Comprehensive SGF parsing and edge-case corpus tests."""

from __future__ import annotations

import codecs
import pathlib

import pytest

from e_val import board
from e_val import sgf_parser


def test_minimal_sgf_without_player_metadata_or_sz() -> None:
    parsed = sgf_parser.parse_sgf_bytes(b"(;B[pd];W[dd])")
    assert parsed.metadata.board_size == 19
    assert parsed.metadata.black_player is None
    assert parsed.metadata.white_player is None
    assert parsed.metadata.komi is None
    assert len(parsed.moves) == 2
    assert parsed.moves[0] == sgf_parser.Move(board.BLACK, (15, 15))
    assert parsed.moves[1] == sgf_parser.Move(board.WHITE, (15, 3))
    # Root itself had move 1, so turn 0 has sentinel -1.
    assert parsed.turn_node_indices == (-1, 0, 1)


def test_utf8_bom_and_utf16_bom() -> None:
    utf8_bom = codecs.BOM_UTF8 + "(;GM[1]SZ[9]PB[黒]PW[白];B[ee])".encode()
    parsed_utf8 = sgf_parser.parse_sgf_bytes(utf8_bom)
    assert parsed_utf8.metadata.black_player == "黒"
    assert parsed_utf8.metadata.white_player == "白"

    utf16_bom = "(;GM[1]SZ[9]PB[黒]PW[白];B[ee])".encode("utf-16")
    parsed_utf16 = sgf_parser.parse_sgf_bytes(utf16_bom)
    assert parsed_utf16.metadata.black_player == "黒"
    assert parsed_utf16.metadata.white_player == "白"
    assert any("UTF-16" in w for w in parsed_utf16.warnings)


def test_utf8_without_ca_avoids_mojibake() -> None:
    raw = "(;GM[1]FF[4]SZ[9]PB[黑方]PW[白方];B[ee])".encode()
    parsed = sgf_parser.parse_sgf_bytes(raw)
    assert parsed.metadata.black_player == "黑方"
    assert parsed.metadata.white_player == "白方"


def test_latin1_without_ca_falls_back_cleanly() -> None:
    raw = "(;GM[1]FF[4]SZ[9]PB[Müller]PW[Søren];B[ee])".encode("iso-8859-1")
    parsed = sgf_parser.parse_sgf_bytes(raw)
    assert parsed.metadata.black_player == "Müller"
    assert parsed.metadata.white_player == "Søren"


def test_gb2312_with_gb18030_extension_char() -> None:
    # '镕' is in GBK/GB18030 but invalid in strict GB2312.
    raw = "(;GM[1]CA[gb2312]SZ[9]PB[镕];B[ee])".encode("gb18030")
    parsed = sgf_parser.parse_sgf_bytes(raw)
    assert parsed.metadata.black_player == "镕"


def test_shift_jis_backslash_trail_byte_recovery() -> None:
    # '表' encodes to 0x95 0x5c in Shift-JIS where 0x5c is ASCII '\', which
    # collides with SGF's '\]' escape right before the closing bracket!
    raw = "(;GM[1]CA[Shift_JIS]SZ[9]PB[表];B[ee])".encode("cp932")
    parsed = sgf_parser.parse_sgf_bytes(raw)
    assert parsed.metadata.black_player == "表"
    assert parsed.moves == (sgf_parser.Move(board.BLACK, (4, 4)),)


def test_unknown_and_mismatched_ca_fallbacks() -> None:
    unknown_ca = b"(;GM[1]CA[BOGUS_CHARSET]SZ[9]PB[Alice];B[ee])"
    parsed_unknown = sgf_parser.parse_sgf_bytes(unknown_ca)
    assert parsed_unknown.metadata.black_player == "Alice"
    assert any("Unknown SGF charset" in w for w in parsed_unknown.warnings)

    mismatched_ca = "(;GM[1]CA[ASCII]SZ[9]PB[黑方];B[ee])".encode()
    parsed_mismatch = sgf_parser.parse_sgf_bytes(mismatched_ca)
    assert parsed_mismatch.metadata.black_player == "黑方"
    assert any(
        "conflicts with valid UTF-8" in w for w in parsed_mismatch.warnings
    )


def test_sz_variants_and_validation() -> None:
    parsed_sq = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[13:13];B[dd])")
    assert parsed_sq.metadata.board_size == 13

    parsed_empty_sz = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[];B[pd])")
    assert parsed_empty_sz.metadata.board_size == 19
    assert any("Empty SZ" in w for w in parsed_empty_sz.warnings)

    with pytest.raises(sgf_parser.SgfParseError, match="Rectangular"):
        sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[19:9];B[pd])")

    with pytest.raises(sgf_parser.SgfParseError, match="Unsupported board"):
        sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[1];B[aa])")

    with pytest.raises(sgf_parser.SgfParseError, match="Unsupported board"):
        sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[26];B[aa])")


def test_non_go_gm_rejected() -> None:
    with pytest.raises(sgf_parser.SgfParseError, match="only Go"):
        sgf_parser.parse_sgf_bytes(b"(;GM[2]SZ[8];B[aa])")


def test_komi_edge_cases() -> None:
    assert sgf_parser.parse_sgf_bytes(b"(;KM[6.5];B[pd])").metadata.komi == 6.5
    assert sgf_parser.parse_sgf_bytes(b"(;KM[0];B[pd])").metadata.komi == 0.0
    assert (
        sgf_parser.parse_sgf_bytes(b"(;KM[-5.5];B[pd])").metadata.komi == -5.5
    )
    assert sgf_parser.parse_sgf_bytes(b"(;KM[];B[pd])").metadata.komi is None

    comma = sgf_parser.parse_sgf_bytes(b"(;KM[6,5];B[pd])")
    assert comma.metadata.komi == 6.5
    assert any("comma decimal" in w for w in comma.warnings)

    bad = sgf_parser.parse_sgf_bytes(b"(;KM[6.5?];B[pd])")
    assert bad.metadata.komi is None
    assert any("non-numeric" in w for w in bad.warnings)

    fox_huge = sgf_parser.parse_sgf_bytes(b"(;KM[375];B[pd])")
    assert fox_huge.metadata.komi is None
    assert any("KataGo-supported" in w for w in fox_huge.warnings)

    quarter_zi = sgf_parser.parse_sgf_bytes(b"(;KM[3.75];B[pd])")
    assert quarter_zi.metadata.komi is None
    assert any("KataGo-supported" in w for w in quarter_zi.warnings)


def test_rules_inference() -> None:
    assert sgf_parser.infer_katago_rules("Japanese") == "japanese"
    assert sgf_parser.infer_katago_rules("JP") == "japanese"
    assert sgf_parser.infer_katago_rules("korean") == "korean"
    assert sgf_parser.infer_katago_rules("Chinese rules") == "chinese"
    assert sgf_parser.infer_katago_rules("New Zealand") == "new-zealand"
    assert sgf_parser.infer_katago_rules("Tromp-Taylor") == "tromp-taylor"
    assert sgf_parser.infer_katago_rules("Unknown Custom Rules") is None
    # Regression test: KataGo/python/data.py crashed on lowercase RU[korean].
    parsed = sgf_parser.parse_sgf_bytes(b"(;GM[1]RU[korean]SZ[19];B[pd])")
    assert parsed.metadata.inferred_rules == "korean"


def test_pass_moves_and_tt_on_large_boards() -> None:
    sgf_19 = b"(;GM[1]SZ[19];B[pd];W[];B[tt];W[dd])"
    parsed_19 = sgf_parser.parse_sgf_bytes(sgf_19)
    assert [m.is_pass for m in parsed_19.moves] == [False, True, True, False]

    sgf_9 = b"(;GM[1]SZ[9];B[ee];W[tt];B[cc])"
    parsed_9 = sgf_parser.parse_sgf_bytes(sgf_9)
    assert parsed_9.moves[1].is_pass

    # On 21x21, [tt] is an intersection (row 1, col 19), NOT a pass.
    sgf_21 = b"(;GM[1]SZ[21];B[tt])"
    parsed_21 = sgf_parser.parse_sgf_bytes(sgf_21)
    assert not parsed_21.moves[0].is_pass
    assert parsed_21.moves[0].point == (1, 19)


def test_comment_and_empty_nodes_preserve_exact_turn_indices() -> None:
    raw = b"(;GM[1]SZ[9];C[intro];B[ee];C[mid];W[cc];C[end];)"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    assert len(parsed.moves) == 2
    # Nodes: 0=root, 1=C[intro], 2=B[ee], 3=C[mid], 4=W[cc], 5=C[end], 6=empty
    assert parsed.turn_node_indices == (1, 2, 4)


def test_consecutive_same_color_moves_and_handicap() -> None:
    raw = b"(;GM[1]SZ[19];B[dd];B[pp];W[pd];W[dp])"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    assert len(parsed.moves) == 4
    assert [m.color for m in parsed.moves] == ["b", "b", "w", "w"]
    assert parsed.turn_node_indices == (0, 1, 2, 3, 4)


def test_pre_move_setup_ae_and_pl_inference() -> None:
    raw = b"(;GM[1]SZ[9]AB[aa:bb];AE[aa]PL[W])"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    assert parsed.num_turns == 0
    assert parsed.initial_player == board.WHITE
    # aa:bb on 9x9 is 4 stones minus aa => 3 stones.
    assert len(parsed.initial_stones) == 3

    handicap_no_moves = b"(;GM[1]SZ[19]HA[4]AB[dd][pp][dp][pd])"
    parsed_h = sgf_parser.parse_sgf_bytes(handicap_no_moves)
    assert parsed_h.initial_player == board.WHITE

    # PL[W] on root must determine next_player_at_turn(0) even if move 1 is B.
    pl_override = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9]PL[W];B[ee];W[cc])")
    assert pl_override.initial_player == board.WHITE
    assert pl_override.next_player_at_turn(0) == board.WHITE


def test_midgame_setup_tracking_and_board_reconstruction() -> None:
    raw = b"(;GM[1]SZ[9];B[ee];AB[cc]AE[ee];W[gg])"
    parsed = sgf_parser.parse_sgf_bytes(raw)
    assert not parsed.requires_flattened_history(0)
    assert not parsed.requires_flattened_history(1)
    assert parsed.requires_flattened_history(2)
    with pytest.raises(ValueError, match="out of range"):
        parsed.requires_flattened_history(-1)

    state_turn_2 = parsed.board_at_turn(2, include_last_move=True)
    black_pts, white_pts = state_turn_2.occupied_points()
    # ee was cleared by AE[ee], cc added by AB[cc], gg played by W.
    assert black_pts == [(6, 2)]
    assert white_pts == [(2, 6)]


def test_non_root_first_move_with_setup_or_pl_does_not_leak_to_turn_zero() -> (
    None
):
    parsed_add = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9];AB[cc]B[ee];W[gg])")
    assert parsed_add.initial_stones == ()
    assert parsed_add.board_at_turn(0).occupied_points() == ([], [])
    assert not parsed_add.requires_flattened_history(0)
    assert parsed_add.requires_flattened_history(1)

    parsed_del = sgf_parser.parse_sgf_bytes(
        b"(;GM[1]SZ[9]AB[ee];AE[ee]B[ff];W[gg])"
    )
    assert parsed_del.initial_stones == ((board.BLACK, (4, 4)),)
    assert parsed_del.board_at_turn(0).occupied_points() == ([(4, 4)], [])
    assert parsed_del.requires_flattened_history(1)

    parsed_pl = sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9];B[ee]PL[W];W[cc])")
    assert parsed_pl.initial_player == board.BLACK


def test_utf8_and_utf16_with_stale_cjk_ca_or_ca_in_comments() -> None:
    # CA[GB2312] inside a comment must never corrupt UTF-8 text.
    in_comment = "(;GM[1]SZ[9]C[中文测试 CA[GB2312];B[ee])".encode()
    parsed_c = sgf_parser.parse_sgf_bytes(in_comment)
    assert parsed_c.build_sgf_game().get_root().get("C") == (
        "中文测试 CA[GB2312"
    )
    assert len(parsed_c.moves) == 1

    # UTF-8 with CA[Shift_JIS] inside comment before CA[UTF-8].
    comment_before_ca = (
        "(;GM[1]SZ[9]C[café CA[Shift_JIS]CA[UTF-8]PB[東京];B[ee])".encode()
    )
    parsed_cb = sgf_parser.parse_sgf_bytes(comment_before_ca)
    assert parsed_cb.metadata.black_player == "東京"

    # UTF-8 file with stale CA[GB2312] and 3-byte char '棋' right before ']'.
    stale_gb = "(;GM[1]CA[GB2312]SZ[9]PB[张三]C[棋];B[ee])".encode()
    parsed_gb = sgf_parser.parse_sgf_bytes(stale_gb)
    assert parsed_gb.metadata.black_player == "张三"
    assert parsed_gb.build_sgf_game().get_root().get("C") == "棋"
    assert len(parsed_gb.moves) == 1

    # Same stale CA[GB2312] saved as UTF-16 with BOM.
    stale_utf16 = "(;GM[1]CA[GB2312]SZ[9]PB[张三]C[棋];B[ee])".encode("utf-16")
    parsed_u16 = sgf_parser.parse_sgf_bytes(stale_utf16)
    assert parsed_u16.metadata.black_player == "张三"
    assert len(parsed_u16.moves) == 1

    # UTF-8 file with stale CA[Shift_JIS].
    stale_sjis = "(;GM[1]CA[Shift_JIS]SZ[9]PB[黒方];B[ee])".encode()
    parsed_sjis = sgf_parser.parse_sgf_bytes(stale_sjis)
    assert parsed_sjis.metadata.black_player == "黒方"
    assert len(parsed_sjis.moves) == 1


def test_heterogeneous_charset_collections() -> None:
    # Game 0 UTF-8 + Game 1 Shift-JIS with '表' (0x95 0x5c).
    c1 = (
        "(;GM[1]CA[UTF-8]SZ[9]PB[黒];B[ee])".encode()
        + b"\n"
        + "(;GM[1]CA[Shift_JIS]SZ[13]PB[表];B[dd];W[jj])".encode("cp932")
    )
    g1 = sgf_parser.parse_sgf_bytes(c1, game_index=1)
    assert g1.metadata.black_player == "表"
    assert g1.metadata.board_size == 13
    assert len(g1.moves) == 2

    # Game 0 Shift-JIS ('表') + Game 1 UTF-8 ('黒方').
    c2 = (
        "(;GM[1]CA[Shift_JIS]SZ[9]PB[表];B[ee])".encode("cp932")
        + b"\n"
        + "(;GM[1]CA[UTF-8]SZ[13]PB[黒方];B[dd])".encode()
    )
    assert (
        sgf_parser.parse_sgf_bytes(c2, game_index=0).metadata.black_player
        == "表"
    )
    assert (
        sgf_parser.parse_sgf_bytes(c2, game_index=1).metadata.black_player
        == "黒方"
    )

    # Game 0 GB2312 ('镕') + Game 1 Shift-JIS ('表').
    c3 = (
        "(;GM[1]CA[GB2312]SZ[9]PB[镕];B[ee])".encode("gb18030")
        + b"\n"
        + "(;GM[1]CA[Shift_JIS]SZ[13]PB[表];B[dd];W[jj])".encode("cp932")
    )
    assert (
        sgf_parser.parse_sgf_bytes(c3, game_index=0).metadata.black_player
        == "镕"
    )
    g3 = sgf_parser.parse_sgf_bytes(c3, game_index=1)
    assert g3.metadata.black_player == "表"
    assert len(g3.moves) == 2

    # Game 0 UTF-8 (no CA) + Game 1 Latin-1 (no CA).
    c4 = (
        "(;GM[1]SZ[9]PB[黒];B[ee])".encode()
        + "(;GM[1]SZ[13]PB[Müller];B[dd])".encode("iso-8859-1")
    )
    assert (
        sgf_parser.parse_sgf_bytes(c4, game_index=0).metadata.black_player
        == "黒"
    )
    assert (
        sgf_parser.parse_sgf_bytes(c4, game_index=1).metadata.black_player
        == "Müller"
    )


def test_ca_ascii_fallback_on_non_text_props_and_latin1() -> None:
    # Non-PB/C properties like N and LB must also trigger encoding fallback.
    raw_n_lb = "(;GM[1]CA[ASCII]SZ[9]N[開始];B[ee]LB[ee:①])".encode()
    parsed_n = sgf_parser.parse_sgf_bytes(raw_n_lb)
    assert parsed_n.encoding == "utf-8"
    assert parsed_n.build_sgf_game().get_root().get("N") == "開始"

    # Latin-1 with CA[ASCII] or CA[UTF-8] must fall back to ISO-8859-1, NOT GBK.
    for declared in ("ASCII", "UTF-8"):
        raw_latin = f"(;GM[1]CA[{declared}]SZ[9]PB[Müller];B[ee])".encode(
            "iso-8859-1"
        )
        parsed_l = sgf_parser.parse_sgf_bytes(raw_latin)
        assert parsed_l.metadata.black_player == "Müller"


def test_cjk_escapes_0x5d_trail_bytes_and_2byte_utf8_collisions() -> None:
    # Escaped '\]' followed by ')' in ISO-8859-1, Shift-JIS, and GB2312.
    for ca, enc, txt in (
        ("ISO-8859-1", "iso-8859-1", "café\\] )"),
        ("Shift_JIS", "cp932", "あ\\] )"),
        ("GB2312", "gb18030", "中\\] )"),
        ("Shift_JIS", "cp932", "表\\] )"),
    ):
        raw = f"(;GM[1]CA[{ca}]SZ[9]C[{txt}];B[ee])".encode(enc)
        parsed = sgf_parser.parse_sgf_bytes(raw)
        assert len(parsed.moves) == 1
        assert parsed.build_sgf_game().get_root().get("C") == txt.replace(
            "\\]", "]"
        )

    # CJK characters with 0x5d (']') trail byte followed by ')'.
    sjis_5d = "(;GM[1]CA[Shift_JIS]SZ[9]C[\u2010 ) test];B[ee])".encode("cp932")
    p_sjis_5d = sgf_parser.parse_sgf_bytes(sjis_5d)
    assert len(p_sjis_5d.moves) == 1
    assert p_sjis_5d.build_sgf_game().get_root().get("C") == "\u2010 ) test"

    gb_5d = "(;GM[1]CA[GB2312]SZ[9]C[乚 ) test];B[ee])".encode("gb18030")
    p_gb_5d = sgf_parser.parse_sgf_bytes(gb_5d)
    assert len(p_gb_5d.moves) == 1
    assert p_gb_5d.build_sgf_game().get_root().get("C") == "乚 ) test"

    # Shift-JIS 0x5c ('表') followed by escaped backslash '\\]' in a collection.
    coll_bs = "(;GM[1]CA[Shift_JIS]SZ[9]C[表\\\\])(;GM[1]SZ[9];B[dd])".encode(
        "cp932"
    )
    g0 = sgf_parser.parse_sgf_bytes(coll_bs, game_index=0)
    assert g0.build_sgf_game().get_root().get("C") == "表\\"
    g1 = sgf_parser.parse_sgf_bytes(coll_bs, game_index=1)
    assert len(g1.moves) == 1

    # Shift-JIS halfwidth katakana 'ﾃ' + '表' (0xc3 0x95 0x5c) 2-byte UTF-8
    # coincidence must NOT skip CJK decoding.
    sjis_coincidence = "(;GM[1]CA[Shift_JIS]SZ[9]C[ﾃ表];B[ee])".encode("cp932")
    p_coinc = sgf_parser.parse_sgf_bytes(sjis_coincidence)
    assert len(p_coinc.moves) == 1
    assert p_coinc.build_sgf_game().get_root().get("C") == "ﾃ表"

    # Authentic GB2312 Chinese surnames that happen to form valid 2-byte UTF-8.
    for name in ("谢", "叶", "魏", "陆", "石", "姚", "小"):
        raw = f"(;GM[1]CA[GB2312]SZ[9]PB[{name}];B[ee])".encode("gb18030")
        assert sgf_parser.parse_sgf_bytes(raw).metadata.black_player == name

    # Authentic ISO-8859-1 bytes that happen to form valid 2-byte UTF-8.
    raw_iso = "(;GM[1]CA[ISO-8859-1]SZ[9]PB[Ð¡];B[ee])".encode("iso-8859-1")
    assert sgf_parser.parse_sgf_bytes(raw_iso).metadata.black_player == "Ð¡"


def test_lowercase_and_mixed_case_property_identifiers_emit_warning() -> None:
    parsed_lower = sgf_parser.parse_sgf_bytes(b"(;gm[1]sz[9];b[ee];w[cc])")
    assert any("lowercase property" in w for w in parsed_lower.warnings)

    parsed_mixed = sgf_parser.parse_sgf_bytes(b"(;Gm[1]Sz[9];B[ee];W[cc])")
    assert any("lowercase property" in w for w in parsed_mixed.warnings)

    # Lowercase prop ID after Shift-JIS '表' must still be detected.
    sjis_lower = "(;GM[1]CA[Shift_JIS]SZ[9]PB[表];b[ee];W[cc])".encode("cp932")
    parsed_sjis = sgf_parser.parse_sgf_bytes(sjis_lower)
    assert any("lowercase property" in w for w in parsed_sjis.warnings)


def test_sgf_collection_selection() -> None:
    raw = b"(;GM[1]SZ[9]PB[Game0];B[ee])(;GM[1]SZ[13]PB[Game1];B[dd];W[jj])"
    g0 = sgf_parser.parse_sgf_bytes(raw, game_index=0)
    assert g0.metadata.black_player == "Game0"
    assert g0.metadata.board_size == 9
    assert any("collection contains 2 games" in w for w in g0.warnings)

    g1 = sgf_parser.parse_sgf_bytes(raw, game_index=1)
    assert g1.metadata.black_player == "Game1"
    assert g1.metadata.board_size == 13
    assert g1.num_turns == 2

    with pytest.raises(sgf_parser.SgfParseError, match="out of range"):
        sgf_parser.parse_sgf_bytes(raw, game_index=2)


def test_corrupted_sgf_error_cases(tmp_path: pathlib.Path) -> None:
    with pytest.raises(sgf_parser.SgfParseError, match="empty"):
        sgf_parser.parse_sgf_bytes(b"   \n\t ")

    with pytest.raises(sgf_parser.SgfParseError, match="both B and W"):
        sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9];B[ee]W[cc])")

    with pytest.raises(sgf_parser.SgfParseError, match="Invalid move"):
        sgf_parser.parse_sgf_bytes(b"(;GM[1]SZ[9];B[zz])")

    with pytest.raises(FileNotFoundError):
        sgf_parser.load_sgf(tmp_path / "missing.sgf")

    with pytest.raises(sgf_parser.SgfParseError, match="not a file"):
        sgf_parser.load_sgf(tmp_path)


def test_rules_warnings_for_known_unknown_and_absent_ru() -> None:
    # Fails without the fix: unknown RU values emitted no parse warning.
    for unknown in ("Ing", "GOE", "Chinese (KGS)"):
        parsed = sgf_parser.parse_sgf_bytes(
            f"(;GM[1]RU[{unknown}]SZ[9];B[ee])".encode()
        )
        assert parsed.metadata.inferred_rules is None
        assert any(f"RU[{unknown}]" in w for w in parsed.warnings)

    for no_warn in (
        b"(;GM[1]RU[chinese]SZ[9];B[ee])",
        b"(;GM[1]RU[]SZ[9];B[ee])",
        b"(;GM[1]RU[   ]SZ[9];B[ee])",
        b"(;GM[1]SZ[9];B[ee])",
    ):
        parsed_ok = sgf_parser.parse_sgf_bytes(no_warn)
        assert not any("ruleset" in w for w in parsed_ok.warnings)
