import json
import os
import threading
import time
from datetime import date

import polars as pl
import pytest

import ffbridge_report_service as reports
from ffbridge_quality_pipeline import SCHEMA_VERSION


def _players() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_id": ["1", "2", "3", "4"],
            "player_name": ["One", "Two", "Three", "Four"],
            "scratch_elo": [1400.0, 1300.0, 1200.0, 1100.0],
            "handicap_elo": [1400.0, 1300.0, 1200.0, 1100.0],
            "elo_rating": [1400.0, 1300.0, 1200.0, 1100.0],
            "games_played": [20, 20, 20, 20],
            "provisional_games": [0, 0, 0, 0],
            "avg_scratch_pct": [60.0, 58.0, 56.0, 54.0],
            "avg_handicap_pct": [60.0, 58.0, 56.0, 54.0],
            "avg_iv_bonus": [0.0, 0.0, 0.0, 0.0],
            "avg_percentage": [60.0, 58.0, 56.0, 54.0],
            "stdev_percentage": [1.0, 1.0, 1.0, 1.0],
        }
    )


def _quality(id_column: str, ids: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            id_column: ids,
            "par_suit_rate": [0.9, 0.1, 0.8][: len(ids)],
            "par_contract_rate": [0.9, 0.1, 0.8][: len(ids)],
            "sacrifice_rate": [0.2, 0.8, 0.5][: len(ids)],
            "dd_tricks_diff_avg": [0.9, 0.1, 0.8][: len(ids)],
            "dd_tricks_declared": [40, 30, 35][: len(ids)],
            "par_suit_boards": [80, 60, 70][: len(ids)],
            "par_contract_boards": [160, 120, 140][: len(ids)],
            "sacrifice_boards": [40, 30, 35][: len(ids)],
            "lead_cost_avg": [0.25, 1.0, None][: len(ids)],
            "lead_best_rate": [0.75, 0.0, None][: len(ids)],
            "leads_scored": [4, 2, 0][: len(ids)],
            "sd_lead_cost_avg": [None, None, None][: len(ids)],
        },
        schema_overrides={"sd_lead_cost_avg": pl.Float64},
    )


def _board_quality() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "session_id": ["10", "20"],
            "board_id": ["100", "200"],
            "Board": [1, 1],
            "group_id": ["1", "2"],
            "team_id": ["10", "20"],
            "Date": [date(2026, 1, 1), date(2026, 2, 1)],
            "Pair_Declarer_Direction": ["NS", "EW"],
            "Declarer_Direction": ["N", "E"],
            "Player_ID_N": ["1", "1"],
            "Player_ID_E": ["2", "2"],
            "Player_ID_S": ["3", "3"],
            "Player_ID_W": ["4", "4"],
            "Pair_ID_NS": ["1_3", "1_3"],
            "Pair_ID_EW": ["2_4", "2_4"],
            "Is_Par_Suit": [True, False],
            "Is_Sacrifice": [False, True],
            "Sacrifice_Opportunity": [False, True],
            "Par_Contract_Score_NS": [1, -1],
            "Par_Contract_Score_EW": [-1, 1],
            "DD_Tricks_Diff": [2, -2],
            "DD_Lead_Cost": [1, 0],
            "Lead_Is_DD_Best": [False, True],
            "SD_Lead_Cost": [None, None],
            "Deal_Mismatch": [False, False],
        },
        schema_overrides={
            "DD_Lead_Cost": pl.UInt8,
            "SD_Lead_Cost": pl.Float32,
        },
    ).with_columns(pl.col("Date").cast(pl.Date))


def _write_quality_cache(path) -> None:
    _board_quality().write_parquet(path / reports.QUALITY_BOARDS_PATH.name)
    _quality("player_id", ["1"]).write_parquet(
        path / reports.QUALITY_PLAYERS_PATH.name
    )
    _quality("pair_id", ["1_3"]).write_parquet(
        path / reports.QUALITY_PAIRS_PATH.name
    )
    (path / reports.QUALITY_METADATA_PATH.name).write_text(
        json.dumps({"cutoff": "2026-08-01", "schema_version": SCHEMA_VERSION}),
        encoding="utf-8",
    )


def _player_results() -> pl.DataFrame:
    rows = []
    for i in range(20):
        rows.append(
            {
                "player1_id": "1",
                "player2_id": "2",
                "player1_name": "One",
                "player2_name": "Two",
                "player1_scratch_elo_after": 1400.0,
                "player2_scratch_elo_after": 1300.0,
                "player1_handicap_elo_after": 1400.0,
                "player2_handicap_elo_after": 1300.0,
                "Club_Scratch_Pct": None,
                "Club_Handicap_Pct": None,
                "National_Scratch_Pct": 60.0,
                "National_Handicap_Pct": 60.0,
                "iv_bonus": 0.0,
                "score_status": "official",
                "date": f"2026-01-{i + 1:02d}",
            }
        )
        rows.append(
            {
                "player1_id": "3",
                "player2_id": "4",
                "player1_name": "Three",
                "player2_name": "Four",
                "player1_scratch_elo_after": 1200.0,
                "player2_scratch_elo_after": 1100.0,
                "player1_handicap_elo_after": 1200.0,
                "player2_handicap_elo_after": 1100.0,
                "Club_Scratch_Pct": None,
                "Club_Handicap_Pct": None,
                "National_Scratch_Pct": 56.0,
                "National_Handicap_Pct": 56.0,
                "iv_bonus": 0.0,
                "score_status": "official",
                "date": f"2026-01-{i + 1:02d}",
            }
        )
    return pl.DataFrame(rows)


def test_player_quality_uses_full_qualifying_population_and_preserves_elo() -> None:
    quality = _quality("player_id", ["1", "2", "3"])
    table, _sql, _anchor = reports.run_top_players_favorite(
        _player_results(),
        top_n=2,
        min_games=10,
        quality_df=quality,
    )

    assert table.get_column("Player_ID").to_list() == ["1", "2"]
    assert table.get_column("Rank").to_list() == [1, 2]
    assert table.get_column("Player_Elo").to_list() == [1400, 1300]
    assert table.get_column("Quality_Rank").to_list() == [1, 3]
    assert table.row(0, named=True)["Par_Suit_Rate_Pct"] == 90.0
    assert table.row(0, named=True)["Par_Contract_Rate_Pct"] == 95.0
    assert table.row(0, named=True)["Sacrifice_Rank"] == 3


def test_public_metric_definitions_describe_role_and_filter_scope() -> None:
    definitions = reports.QUALITY_METRIC_DEFINITIONS

    assert "declarer only" in definitions["DD_Tricks_Diff_Avg"]["attribution"]
    assert "directional DD score" in definitions["Par_Contract_Rate_Pct"]["formula"]
    assert "all declarations" in definitions["Par_Suit_Rate_Pct"]["formula"]
    assert "negative-par declarations" in definitions["Sacrifice_Rate_Pct"]["formula"]
    assert "leaderboard filters" in definitions["filter_scope"]


def test_unmatched_player_quality_values_and_ranks_stay_null() -> None:
    table, _sql, _anchor = reports.run_top_players_favorite(
        _player_results(),
        top_n=4,
        min_games=10,
        quality_df=_quality("player_id", ["1", "2", "3"]),
    )

    unmatched = table.filter(pl.col("Player_ID") == "4").row(0, named=True)
    for column in reports._QUALITY_OUTPUT_COLUMNS:
        assert unmatched[column] is None
    assert table.get_column("Rank").to_list() == [1, 2, 3, 4]


def test_pair_quality_rank_can_differ_from_elo_rank() -> None:
    results = pl.DataFrame(
        {
            "pair_id": ["B", "C", "A"],
            "pair_name": ["Bee", "See", "Aye"],
            "player1_id": ["1", "3", "5"],
            "player2_id": ["2", "4", "6"],
            "scratch_pair_elo": [1400.0, 1300.0, 1200.0],
            "handicap_pair_elo": [1400.0, 1300.0, 1200.0],
            "Club_Scratch_Pct": [None, None, None],
            "Club_Handicap_Pct": [None, None, None],
            "National_Scratch_Pct": [60.0, 58.0, 56.0],
            "National_Handicap_Pct": [60.0, 58.0, 56.0],
            "iv_bonus": [0.0, 0.0, 0.0],
            "score_status": ["official", "official", "official"],
            "date": ["2026-01-03", "2026-01-03", "2026-01-03"],
        }
    )
    quality = pl.DataFrame(
        {
            "pair_id": ["A", "B", "C"],
            "par_suit_rate": [0.9, 0.8, 0.7],
            "par_contract_rate": [0.9, 0.8, 0.7],
            "sacrifice_rate": [0.1, 0.9, 0.5],
            "dd_tricks_diff_avg": [0.9, 0.8, 0.7],
            "dd_tricks_declared": [30, 31, 32],
            "par_suit_boards": [30, 31, 32],
            "par_contract_boards": [60, 62, 64],
            "sacrifice_boards": [30, 31, 32],
            "lead_cost_avg": [0.5, 0.4, 0.3],
            "lead_best_rate": [0.5, 0.6, 0.7],
            "leads_scored": [2, 5, 10],
            "sd_lead_cost_avg": [0.6, 0.5, 0.4],
        }
    )

    table, _sql, _anchor = reports.run_top_pairs_favorite(
        results,
        top_n=3,
        min_games=1,
        quality_df=quality,
    )

    assert table.get_column("Pair_ID").to_list() == ["B", "C", "A"]
    assert table.get_column("Rank").to_list() == [1, 2, 3]
    assert table.get_column("Quality_Rank").to_list() == [2, 3, 1]
    assert table.filter(pl.col("Pair_ID") == "A").item(0, "Sacrifice_Rank") == 3


def test_a_rank_needs_thirty_boards() -> None:
    few = _quality("player_id", ["1", "2", "3"]).with_columns(
        pl.when(pl.col("player_id") == "1").then(29).otherwise(pl.col(column)).alias(column)
        for column in ("dd_tricks_declared", "par_suit_boards", "sacrifice_boards")
    )
    table, _sql, _anchor = reports.run_top_players_favorite(_player_results(), top_n=4, min_games=10, quality_df=few)
    rows = {row["Player_ID"]: row for row in table.to_dicts()}

    # The figures stay, the ranks go to the others.
    assert (rows["1"]["DD_Tricks_Diff_Avg"], rows["1"]["Par_Suit_Rate_Pct"]) == (0.9, 90.0)
    for rank in ("DD_Tricks_Diff_Rank", "Par_Suit_Rank", "Sacrifice_Rank", "Quality_Rank"):
        assert rows["1"][rank] is None, rank
    assert rows["1"]["Par_Contract_Rank"] == 1
    assert (rows["3"]["DD_Tricks_Diff_Rank"], rows["2"]["DD_Tricks_Diff_Rank"]) == (1, 2)
    assert (rows["3"]["Quality_Rank"], rows["2"]["Quality_Rank"]) == (1, 2)


def test_the_best_lists_begin_with_thirty_boards() -> None:
    table = pl.DataFrame(
        {
            "Player_ID": ["few", "good", "fair", "none"],
            "Rank": [1, 2, 3, 4],
            "DD_Tricks_Diff_Avg": [2.0, 0.3, 0.1, None],
            "DD_Tricks_Diff_Rank": [None, 1, 2, None],
            "Par_Contract_Rate_Pct": [100.0, 60.0, 55.0, None],
            "Par_Contract_Rank": [None, 1, 2, None],
            "Lead_Cost_Avg": [0.0, 0.2, 0.3, None],
            "Leads_Scored": [29, 30, 200, None],
        }
    )
    for column in ("DD_Tricks_Diff_Avg", "Par_Contract_Rate_Pct", "Lead_Cost_Avg"):
        ordered = reports.order_leaderboard(table, column, None)
        assert ordered.get_column("Player_ID").to_list() == ["good", "fair", "few", "none"], column
    worst_first = reports.order_leaderboard(table, "DD_Tricks_Diff_Avg", False)
    assert worst_first.get_column("Player_ID").to_list() == ["fair", "good", "few", "none"]


def test_the_boards_behind_the_rates_are_counted(tmp_path) -> None:
    _write_quality_cache(tmp_path)
    stored, _pairs, _status = reports.load_quality_sidecars(tmp_path)
    players, pairs, _status = reports.load_filtered_quality_sidecars(
        pl.DataFrame({"tournament_id": ["10", "20"]}), tmp_path
    )
    counts = ["par_suit_boards", "par_contract_boards", "sacrifice_boards"]

    assert stored is not None and players is not None and pairs is not None
    # Board 100: North declares. Board 200: East declares with a chance to sacrifice.
    assert stored.select(counts).rows() == [(1, 2, 0)]
    assert dict(zip(players["player_id"], players.select(counts).rows())) == {
        "1": (1, 2, 0), "3": (1, 2, 0), "2": (1, 2, 1), "4": (1, 2, 1),
    }
    assert dict(zip(pairs["pair_id"], pairs.select(counts).rows())) == {"1_3": (1, 2, 0), "2_4": (1, 2, 1)}


def test_missing_quality_cache_is_explicitly_unavailable(tmp_path) -> None:
    players, pairs, status = reports.load_quality_sidecars(tmp_path)

    assert players is None
    assert pairs is None
    assert status == {
        "status": "unavailable",
        "reason": "quality_cache_missing",
        "cutoff": None,
    }


def test_quality_cache_reuses_frames_then_reloads_on_mtime_change(tmp_path) -> None:
    players_path = tmp_path / reports.QUALITY_PLAYERS_PATH.name
    _write_quality_cache(tmp_path)

    players_before, pairs_before, status = reports.load_quality_sidecars(tmp_path)
    players_cached, pairs_cached, _cached_status = reports.load_quality_sidecars(tmp_path)
    assert players_cached is players_before
    assert pairs_cached is pairs_before
    assert status["cutoff"] == "2026-08-01"

    updated = _quality("player_id", ["1"]).with_columns(
        pl.lit(0.42).alias("par_suit_rate")
    )
    previous_mtime = players_path.stat().st_mtime_ns
    updated.write_parquet(players_path)
    os.utime(players_path, ns=(previous_mtime + 1_000_000, previous_mtime + 1_000_000))

    players_after, _pairs_after, _status_after = reports.load_quality_sidecars(tmp_path)
    assert players_after is not players_before
    assert players_after.item(0, "par_suit_rate") == 0.42


def test_incompatible_quality_cache_raises(tmp_path) -> None:
    _board_quality().write_parquet(tmp_path / reports.QUALITY_BOARDS_PATH.name)
    _quality("player_id", ["1"]).with_columns(
        pl.lit("not numeric").alias("par_suit_rate")
    ).write_parquet(tmp_path / reports.QUALITY_PLAYERS_PATH.name)
    _quality("pair_id", ["1"]).write_parquet(
        tmp_path / reports.QUALITY_PAIRS_PATH.name
    )
    (tmp_path / reports.QUALITY_METADATA_PATH.name).write_text(
        json.dumps({"cutoff": "2026-08-01", "schema_version": SCHEMA_VERSION}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="par_suit_rate must be numeric"):
        reports.load_quality_sidecars(tmp_path)


def test_filtered_quality_uses_only_selected_sessions(tmp_path) -> None:
    _write_quality_cache(tmp_path)
    selected = pl.DataFrame({"tournament_id": ["10"]})

    players, pairs, status = reports.load_filtered_quality_sidecars(
        selected, tmp_path
    )

    assert status["filtered_session_count"] == 1
    assert status["filtered_board_rows"] == 1
    assert players is not None
    assert pairs is not None
    declarer = players.filter(pl.col("player_id") == "1").row(0, named=True)
    defender = players.filter(pl.col("player_id") == "2").row(0, named=True)
    assert declarer["dd_tricks_diff_avg"] == 2.0
    assert defender["dd_tricks_diff_avg"] is None
    assert declarer["par_suit_rate"] == 1.0
    assert pairs.filter(pl.col("pair_id") == "1_3").item(
        0, "dd_tricks_diff_avg"
    ) == 2.0


def test_filtered_quality_uses_only_selected_teams_within_session(tmp_path) -> None:
    _write_quality_cache(tmp_path)
    _board_quality().with_columns(
        pl.lit("10").alias("session_id")
    ).write_parquet(tmp_path / reports.QUALITY_BOARDS_PATH.name)
    selected = pl.DataFrame(
        {"tournament_id": ["10"], "team_id": ["10"]}
    )

    players, _pairs, status = reports.load_filtered_quality_sidecars(
        selected, tmp_path
    )

    assert status["filtered_board_rows"] == 1
    assert players is not None
    assert players.filter(pl.col("player_id") == "1").item(
        0, "dd_tricks_diff_avg"
    ) == 2.0


def test_filtered_quality_reuses_identical_selection(tmp_path, monkeypatch) -> None:
    _write_quality_cache(tmp_path)
    selected = pl.DataFrame(
        {"tournament_id": ["20", "10"], "team_id": ["20", "10"]}
    )
    original = reports._build_filtered_quality_sidecars
    calls = 0

    def counting_build(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        reports, "_build_filtered_quality_sidecars", counting_build
    )
    players_first, pairs_first, _status_first = (
        reports.load_filtered_quality_sidecars(selected, tmp_path)
    )
    players_cached, pairs_cached, _status_cached = (
        reports.load_filtered_quality_sidecars(
            selected.reverse(), tmp_path
        )
    )

    assert calls == 1
    assert players_cached is players_first
    assert pairs_cached is pairs_first


def test_api_metadata_compacts_bulk_diagnostic_lists() -> None:
    quality = reports.compact_quality_status(
        {
            "status": "available",
            "unsupported_sessions": [{"session_id": "1"}, {"session_id": "2"}],
        }
    )
    processing = reports.compact_processing_stats(
        {
            "cached": 10,
            "missing_ids": ["1", "2"],
            "processed_tournament_ids": ["3", "4", "5"],
        }
    )

    assert "unsupported_sessions" not in quality
    assert quality["unsupported_session_count"] == 2
    assert processing == {
        "cached": 10,
        "missing_id_count": 2,
        "processed_tournament_count": 3,
    }


def test_unfiltered_report_uses_persisted_quality_sidecars(monkeypatch) -> None:
    players = pl.DataFrame({"player_id": ["1"]})
    pairs = pl.DataFrame({"pair_id": ["1_2"]})
    monkeypatch.setattr(
        reports,
        "load_quality_sidecars",
        lambda: (players, pairs, {"status": "available"}),
    )

    def unexpected_filtered_load(_results_df):
        raise AssertionError("unfiltered report rebuilt quality aggregates")

    monkeypatch.setattr(
        reports, "load_filtered_quality_sidecars", unexpected_filtered_load
    )
    actual_players, actual_pairs, status = (
        reports.load_report_quality_sidecars(
            pl.DataFrame({"tournament_id": ["10"]}),
            has_population_filter=False,
        )
    )

    assert actual_players is players
    assert actual_pairs is pairs
    assert status["filter_scope"] == "all_quality_sessions"


def test_identical_reports_are_singleflight_cached(monkeypatch) -> None:
    monkeypatch.setattr(reports, "resolve_elo_cache_key", lambda *_args: None)
    calls = 0

    @reports._serialized_latest_report
    def report(*, top_n=10, api_key=None, fetch_iv=True):
        nonlocal calls
        calls += 1
        time.sleep(0.1)
        return {"top_n": top_n}

    results = []

    def worker() -> None:
        results.append(report(top_n=10))

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert calls == 1
    assert results == [{"top_n": 10}] * 6


def test_leaderboard_is_singleflight_and_follows_replay_ratings(monkeypatch, tmp_path) -> None:
    """The leaderboard keeps its single-flight cache, and a new replay ratings.json invalidates it."""
    assert hasattr(reports.run_leaderboard_report, "__wrapped__")
    assert not hasattr(reports._shadow_ratings, "__wrapped__")
    monkeypatch.setattr(reports, "resolve_elo_cache_key", lambda *_args: None)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("SHADOW_ROBOTS_DIR", raising=False)
    ratings = tmp_path / "shadow_robots" / "ratings.json"
    ratings.parent.mkdir()
    ratings.write_text(json.dumps({"ffbridge": {"rating": 1}}), encoding="utf-8")
    calls = 0

    @reports._serialized_latest_report
    def report(*, top_n=10, api_key=None, fetch_iv=True):
        nonlocal calls
        calls += 1
        return reports._shadow_ratings()["ffbridge"]["rating"]

    assert report(top_n=10) == 1
    assert report(top_n=10) == 1
    assert calls == 1
    ratings.write_text(json.dumps({"ffbridge": {"rating": 2}}), encoding="utf-8")
    stamp = ratings.stat().st_mtime + 5
    os.utime(ratings, (stamp, stamp))
    assert report(top_n=10) == 2
    assert calls == 2


def test_tricks_dd_sort_outranks_elo_and_keeps_nulls_last() -> None:
    table = pl.DataFrame(
        {
            "Player_ID": ["1", "2", "3"],
            "Rank": [1, 2, 3],
            "Player_Elo": [2000, 1500, 1400],
            "DD_Tricks_Diff_Avg": [0.1, 1.5, None],
            "DD_Tricks_Diff_Rank": [2, 1, None],
            "Pct_Stdev": [8.0, 2.0, 1.0],
        }
    )
    declarers = reports.order_leaderboard(table, "DD_Tricks_Diff_Avg", None)
    assert declarers.get_column("Player_ID").to_list() == ["2", "1", "3"]
    consistent = reports.order_leaderboard(table, "Pct_Stdev", False)
    assert consistent.get_column("Player_ID").to_list() == ["3", "2", "1"]
    assert reports.leaderboard_sort_spec("Player_Elo", None) is None
    assert reports.report_rank_window(250, 900, full_population=True) == 900


def test_declared_board_count_ignores_boards_without_tricks_dd() -> None:
    from ffbridge_quality_pipeline import _quality_aggregates

    frame = pl.DataFrame(
        {
            "player_id": ["1", "1", "1"],
            "session_id": ["a", "a", "b"],
            "_par_suit_hit": [1.0, 0.0, None],
            "_par_contract_score": [1.0, -1.0, 1.0],
            "_sacrifice_hit": [None, 1.0, None],
            "_dd_tricks_diff": [2.0, None, -1.0],
            "_lead_cost": [None, 1, 0],
            "_lead_best": [None, False, True],
            "_sd_lead_cost": [None, None, None],
        },
        schema_overrides={"_sd_lead_cost": pl.Float32},
    )
    aggregated = _quality_aggregates(frame, "player_id")
    assert aggregated.get_column("dd_tricks_declared").to_list() == [2]
    assert aggregated.get_column("leads_scored").to_list() == [2]
    assert aggregated.get_column("lead_cost_avg").to_list() == [0.5]
    assert aggregated.get_column("lead_best_rate").to_list() == [0.5]
    assert aggregated.get_column("sd_lead_cost_avg").to_list() == [None]


def test_schema_v1_quality_cache_is_rejected(tmp_path) -> None:
    _write_quality_cache(tmp_path)
    (tmp_path / reports.QUALITY_METADATA_PATH.name).write_text(
        json.dumps({"cutoff": "2026-08-01", "schema_version": 1}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=f"schema_version must be {SCHEMA_VERSION}"):
        reports.load_quality_sidecars(tmp_path)


def test_lead_metrics_reach_the_player_leaderboard() -> None:
    table, _sql, _anchor = reports.run_top_players_favorite(
        _player_results(),
        top_n=4,
        min_games=10,
        quality_df=_quality("player_id", ["1", "2", "3"]),
    )
    rows = {row["Player_ID"]: row for row in table.to_dicts()}
    assert rows["1"]["Lead_Cost_Avg"] == 0.25
    assert rows["1"]["Lead_Best_Pct"] == 75.0
    assert rows["1"]["Leads_Scored"] == 4
    assert rows["1"]["SD_Lead_Cost_Avg"] is None
    assert rows["3"]["Lead_Cost_Avg"] is None
    assert rows["3"]["Leads_Scored"] == 0
    assert rows["4"]["Leads_Scored"] is None


def test_lead_cost_sorts_lowest_first_and_keeps_nulls_last() -> None:
    table = pl.DataFrame(
        {
            "Player_ID": ["1", "2", "3"],
            "Rank": [1, 2, 3],
            "Lead_Cost_Avg": [0.8, None, 0.2],
            "Lead_Best_Pct": [40.0, None, 70.0],
            "Leads_Scored": [50, 50, 50],
            "SD_Lead_Cost_Avg": [0.3, 0.1, None],
        }
    )
    by_cost = reports.order_leaderboard(table, "Lead_Cost_Avg", None)
    assert by_cost.get_column("Player_ID").to_list() == ["3", "1", "2"]
    by_best = reports.order_leaderboard(table, "Lead_Best_Pct", None)
    assert by_best.get_column("Player_ID").to_list() == ["3", "1", "2"]
    by_sd = reports.order_leaderboard(table, "SD_Lead_Cost_Avg", None)
    assert by_sd.get_column("Player_ID").to_list() == ["2", "1", "3"]
    for column in ("Lead_Cost_Avg", "Lead_Best_Pct", "Leads_Scored", "SD_Lead_Cost_Avg"):
        assert column in reports.LEADERBOARD_SORT_COLUMNS
        assert column in reports.QUALITY_METRIC_DEFINITIONS


def test_filtered_quality_credits_leads_to_the_leader_and_defending_pair(tmp_path) -> None:
    _write_quality_cache(tmp_path)
    selected = pl.DataFrame({"tournament_id": ["10", "20"]})

    players, pairs, _status = reports.load_filtered_quality_sidecars(
        selected, tmp_path
    )

    assert players is not None and pairs is not None
    by_player = {row["player_id"]: row for row in players.to_dicts()}
    # Session 10: N declares, E (player 2) leads, cost 1.
    # Session 20: E declares, S (player 3) leads, best lead.
    assert by_player["2"]["leads_scored"] == 1
    assert by_player["2"]["lead_cost_avg"] == 1.0
    assert by_player["2"]["lead_best_rate"] == 0.0
    assert by_player["3"]["leads_scored"] == 1
    assert by_player["3"]["lead_cost_avg"] == 0.0
    assert by_player["3"]["lead_best_rate"] == 1.0
    for player_id in ("1", "4"):
        assert by_player[player_id]["leads_scored"] == 0
        assert by_player[player_id]["lead_cost_avg"] is None
    by_pair = {row["pair_id"]: row for row in pairs.to_dicts()}
    assert by_pair["2_4"]["lead_cost_avg"] == 1.0
    assert by_pair["1_3"]["lead_cost_avg"] == 0.0
    assert by_pair["1_3"]["leads_scored"] == 1
    assert by_pair["1_3"]["sd_lead_cost_avg"] is None


def test_quality_sidecar_without_lead_columns_is_rejected(tmp_path) -> None:
    _write_quality_cache(tmp_path)
    _quality("player_id", ["1"]).drop(
        "lead_cost_avg", "lead_best_rate", "leads_scored", "sd_lead_cost_avg"
    ).write_parquet(tmp_path / reports.QUALITY_PLAYERS_PATH.name)

    with pytest.raises(ValueError, match="missing columns .*lead_cost_avg"):
        reports.load_quality_sidecars(tmp_path)
