"""Shared Elo leaderboard filters used by Streamlit, REST, and MCP."""

from __future__ import annotations

from datetime import datetime, timedelta
from difflib import SequenceMatcher
from typing import Optional, Sequence
import pathlib
import re
import sys
import unicodedata

import polars as pl


ACBL_DATE_RANGE_OPTIONS = (
    "All time",
    "Last 3 months",
    "Last 6 months",
    "Last 1 year",
    "Last 2 years",
    "Last 3 years",
    "Last 4 years",
    "Last 5 years",
)
ACBL_DATE_RANGE_ALIASES = {
    "all time": "All time",
    "all-time": "All time",
    "lifetime": "All time",
    "current year": "Last 1 year",
    "current ffbridge year": "Last 1 year",
    "this year": "Last 1 year",
    "this season": "Last 1 year",
    "cette année": "Last 1 year",
    "cette annee": "Last 1 year",
    "previous year": "Last 1 year",
    "previous ffbridge year": "Last 1 year",
    "last season": "Last 1 year",
    "last year": "Last 1 year",
    "last 1 year": "Last 1 year",
    "last one year": "Last 1 year",
    "past year": "Last 1 year",
    "past 1 year": "Last 1 year",
    "last 3 months": "Last 3 months",
    "past 3 months": "Last 3 months",
    "last 6 months": "Last 6 months",
    "past 6 months": "Last 6 months",
    "last 2 years": "Last 2 years",
    "past 2 years": "Last 2 years",
    "last 3 years": "Last 3 years",
    "past 3 years": "Last 3 years",
    "last 4 years": "Last 4 years",
    "past 4 years": "Last 4 years",
    "last 5 years": "Last 5 years",
    "past 5 years": "Last 5 years",
}

ACBL_MASTERPOINT_RANGES = (
    (0, 5),
    (5, 20),
    (20, 50),
    (50, 100),
    (100, 200),
    (200, 300),
    (300, 500),
    (500, 750),
    (750, 1000),
    (1000, 1500),
    (1500, 2500),
    (2500, 3500),
    (3500, 5000),
    (5000, 7500),
    (7500, 10000),
    (10000, None),
)


def normalize_acbl_date_range(date_range: Optional[str]) -> str:
    """Map natural-language windows onto the ACBL sidebar options."""
    choice = (date_range or "All time").strip()
    if not choice:
        return "All time"
    if choice in ACBL_DATE_RANGE_OPTIONS:
        return choice
    mapped = ACBL_DATE_RANGE_ALIASES.get(choice.casefold())
    if mapped:
        return mapped
    raise ValueError(
        f"Unknown ACBL date_range {choice!r}; valid: {list(ACBL_DATE_RANGE_OPTIONS)}"
    )


def acbl_date_from_for_range(date_range: Optional[str]) -> Optional[str]:
    """Return the sidebar-equivalent inclusive lower date bound."""
    choice = normalize_acbl_date_range(date_range)
    days = {
        "All time": None,
        "Last 3 months": 90,
        "Last 6 months": 182,
        "Last 1 year": 365,
        "Last 2 years": 365 * 2,
        "Last 3 years": 365 * 3,
        "Last 4 years": 365 * 4,
        "Last 5 years": 365 * 5,
    }
    if days[choice] is None:
        return None
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    return (today - timedelta(days=days[choice])).strftime("%Y-%m-%d")


def format_masterpoints_label(
    lower: float | int,
    upper: float | int | None,
) -> str:
    if upper is None:
        return f"{int(lower)}+"
    return f"{int(lower)}-{int(upper)}"


def masterpoints_bounds(range_label: Optional[str]) -> tuple[float | None, float | None]:
    label = (range_label or "All").strip()
    if label == "All":
        return None, None
    for lower, upper in ACBL_MASTERPOINT_RANGES:
        if format_masterpoints_label(lower, upper) == label:
            return lower, upper
    valid = ["All"] + [
        format_masterpoints_label(lower, upper)
        for lower, upper in ACBL_MASTERPOINT_RANGES
    ]
    raise ValueError(f"Unknown masterpoints_range {label!r}; valid: {valid}")


def _ffbridge_index_helpers():
    try:
        from mlBridge.mlBridgeFFIndexLib import expand_player_aliases, load_persons

        return expand_player_aliases, load_persons
    except ImportError:
        pass
    root = pathlib.Path(__file__).resolve().parent
    mlbridge = next(
        (path for path in (root / "mlBridge", root.parent / "mlBridge") if path.is_dir()),
        None,
    )
    if mlbridge is None:
        return None
    parent = str(mlbridge.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    try:
        from mlBridge.mlBridgeFFIndexLib import expand_player_aliases, load_persons

        return expand_player_aliases, load_persons
    except ImportError:
        return None


def expand_ffbridge_player_numbers(tokens: Sequence[str]) -> list[str]:
    """Map a license, Lancelot, or Classic id to all known aliases."""
    cleaned = [str(token).strip() for token in tokens if str(token).strip()]
    if not cleaned:
        return []
    helpers = _ffbridge_index_helpers()
    if helpers is None:
        return list(dict.fromkeys(cleaned))
    expand_player_aliases, load_persons = helpers
    try:
        persons = load_persons()
    except (FileNotFoundError, OSError, ValueError):
        return list(dict.fromkeys(cleaned))
    return expand_player_aliases(persons, cleaned)


def _clean_person_id(value: object) -> str:
    text = str(value or "").strip()
    if text.casefold() in {"none", "null", "nan"}:
        return ""
    return text


def stored_id_from_person(person: Optional[dict], token: str) -> str:
    """Id written to player1_id and player2_id for this person.

    The Elo builder stores classic migrationId when Lancelot sends one, and
    the Lancelot id otherwise. License numbers stay out of that column.
    """
    if not person:
        return token
    classic = _clean_person_id(person.get("classic_person_id"))
    lancelot = _clean_person_id(person.get("lancelot_person_id"))
    return classic or lancelot or token


def stored_ffbridge_player_ids(tokens: Sequence[str]) -> list[str]:
    """Resolve each token to the single id stored on Elo result rows.

    A number that is two people's ids raises ValueError from the persons
    index. When the index is unavailable, the tokens are returned unchanged.
    """
    cleaned = [str(token).strip() for token in tokens if str(token).strip()]
    if not cleaned:
        return []
    helpers = _ffbridge_index_helpers()
    if helpers is None:
        return list(dict.fromkeys(cleaned))
    _, load_persons = helpers
    try:
        persons = load_persons()
    except (FileNotFoundError, OSError, ValueError):
        return list(dict.fromkeys(cleaned))
    from mlBridge.mlBridgeFFIndexLib import lookup_person

    stored: list[str] = []
    seen: set[str] = set()
    for token in cleaned:
        chosen = stored_id_from_person(lookup_person(persons, token), token)
        if chosen and chosen not in seen:
            seen.add(chosen)
            stored.append(chosen)
    return stored


def _pair_contains_number_expr(column: str, numbers: Sequence[str]) -> pl.Expr:
    parts = (
        pl.col(column)
        .cast(pl.Utf8)
        .str.replace_all("_", "-")
        .str.split("-")
    )
    left = parts.list.get(0, null_on_oob=True)
    right = parts.list.get(1, null_on_oob=True)
    predicate = None
    for number in numbers:
        part = (left == number) | (right == number)
        predicate = part if predicate is None else predicate | part
    if predicate is None:
        return pl.lit(False)
    return predicate


def normalize_fuzzy_text(value: object) -> str:
    """Normalize accents, punctuation, whitespace, and case for fuzzy search."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(character for character in text if not unicodedata.combining(character))
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def _fuzzy_parts(haystack: str, needle: str) -> list[str]:
    """What a query is compared with: the whole text, and as many words of it as the query has."""
    words = haystack.split()
    word_count = max(1, len(needle.split()))
    return [haystack, *(" ".join(words[start : start + word_count]) for start in range(len(words)))]


def fuzzy_text_score(candidate: object, query: object) -> float:
    """Score a free-text candidate, preserving substring matches as exact."""
    haystack = normalize_fuzzy_text(candidate)
    needle = normalize_fuzzy_text(query)
    if not haystack or not needle:
        return 0.0
    if needle in haystack:
        return 1.0
    return max(SequenceMatcher(None, needle, part).ratio() for part in _fuzzy_parts(haystack, needle))


def _reaches_fuzzy_score(candidate: object, needle: str, threshold: float) -> bool:
    """Whether ``fuzzy_text_score`` is at least ``threshold``, for a query that is normalized already.

    Three times as quick: the lengths alone, and then the letters without their order, rule out most names.
    """
    haystack = normalize_fuzzy_text(candidate)
    if not haystack or not needle:
        return False
    if needle in haystack:
        return True
    for part in _fuzzy_parts(haystack, needle):
        if 2.0 * min(len(needle), len(part)) / (len(needle) + len(part)) < threshold:
            continue
        matcher = SequenceMatcher(None, needle, part)
        if matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold:
            return True
    return False


def filter_fuzzy_text(
    df: pl.DataFrame,
    *,
    column: str,
    query: Optional[str],
    threshold: float = 0.72,
) -> pl.DataFrame:
    """Filter against fuzzy-matched unique values without row-wise Python work."""
    token = (query or "").strip()
    if not token or df.is_empty():
        return df
    if column not in df.columns:
        raise ValueError(f"Missing text filter column {column!r}")
    values = (
        df.select(pl.col(column).cast(pl.Utf8).drop_nulls().unique())
        .to_series()
        .to_list()
    )
    needle = normalize_fuzzy_text(token)
    matches = [value for value in values if _reaches_fuzzy_score(value, needle, threshold)]
    return df.filter(pl.col(column).cast(pl.Utf8).is_in(matches))


# Words that say nothing about which club is meant: 570 of 600 French club names have "bridge" in them.
_COMMON_CLUB_WORDS = frozenset("bridge club cercle de du des d la le les l a et en sur".split())


def _own_club_words(name: str) -> str:
    return " ".join(word for word in normalize_fuzzy_text(name).split() if word not in _COMMON_CLUB_WORDS)


def match_club_names(names: Sequence[str], query: str) -> tuple[str, list[str]]:
    """Which clubs a query means, and how it was found: "exact", "part", "similar" or "none".

    The same name comes first (accents, case and punctuation aside), then names that contain the query.
    Only if there is neither, a typing mistake is assumed and the most similar name is taken. The words
    that most clubs share don't count for that: "Bridge Club De Gap" is not "Bridge Club De La Seudre".
    """
    token = normalize_fuzzy_text(query)
    if not token:
        return "none", []
    cleaned = {name: normalize_fuzzy_text(name) for name in names}
    exact = [name for name, text in cleaned.items() if text == token]
    if exact:
        return "exact", sorted(exact)
    part = [name for name, text in cleaned.items() if token in text]
    if part:
        return "part", sorted(part)
    scores = {name: fuzzy_text_score(_own_club_words(name), _own_club_words(query)) for name in cleaned}
    best = max(scores.values(), default=0.0)
    if best < 0.72:
        return "none", []
    return "similar", sorted(name for name, score in scores.items() if score == best)


def filter_normalized_substring(
    df: pl.DataFrame,
    *,
    column: str,
    query: Optional[str],
) -> pl.DataFrame:
    """Case- and accent-insensitive literal substring filter."""
    token = normalize_fuzzy_text(query)
    if not token or df.is_empty():
        return df
    if column not in df.columns:
        raise ValueError(f"Missing text filter column {column!r}")
    values = (
        df.select(pl.col(column).cast(pl.Utf8).drop_nulls().unique())
        .to_series()
        .to_list()
    )
    matches = [value for value in values if token in normalize_fuzzy_text(value)]
    return df.filter(pl.col(column).cast(pl.Utf8).is_in(matches))


def filter_identity_table(
    df: pl.DataFrame,
    *,
    rating_type: str,
    player_name: Optional[str] = None,
    player_number: Optional[str] = None,
    player_name_column: str,
    player_id_column: str,
    pair_name_column: str,
    pair_id_column: str,
) -> pl.DataFrame:
    """Apply the shared name-contains and exact-player-number predicates."""
    if df.is_empty():
        return df
    if rating_type not in ("Players", "Pairs"):
        raise ValueError("rating_type must be 'Players' or 'Pairs'")

    name_token = (player_name or "").strip()
    number_token = (player_number or "").strip()
    if number_token and not number_token.isdigit():
        raise ValueError("player_number must contain digits only")

    result = df
    if name_token:
        name_column = (
            player_name_column if rating_type == "Players" else pair_name_column
        )
        if name_column not in result.columns:
            raise ValueError(f"Missing identity column {name_column!r}")
        result = filter_fuzzy_text(
            result,
            column=name_column,
            query=name_token,
        )
    if number_token and not result.is_empty():
        id_column = player_id_column if rating_type == "Players" else pair_id_column
        if id_column not in result.columns:
            raise ValueError(f"Missing identity column {id_column!r}")
        number_tokens = [number_token]
        if rating_type == "Players":
            result = result.filter(
                pl.col(id_column).cast(pl.Utf8).is_in(number_tokens)
            )
        else:
            result = result.filter(_pair_contains_number_expr(id_column, number_tokens))
    return result


def filter_acbl_leaderboard(
    df: pl.DataFrame,
    *,
    rating_type: str,
    player_name: Optional[str] = None,
    player_number: Optional[str] = None,
    masterpoints_range: Optional[str] = None,
) -> pl.DataFrame:
    """ACBL sidebar filters applied after the Top-N report query."""
    result = filter_identity_table(
        df,
        rating_type=rating_type,
        player_name=player_name,
        player_number=player_number,
        player_name_column="Player_Name",
        player_id_column="Player_ID",
        pair_name_column="Pair_Names",
        pair_id_column="Pair_IDs",
    )
    lower, upper = masterpoints_bounds(masterpoints_range)
    if rating_type == "Players" and lower is not None and "MasterPoints" in result.columns:
        points = pl.col("MasterPoints").cast(pl.Float64, strict=False)
        result = (
            result.filter(points >= lower)
            if upper is None
            else result.filter((points >= lower) & (points < upper))
        )
    return result


def filter_ffbridge_leaderboard(
    df: pl.DataFrame,
    *,
    rating_type: str,
    player_name: Optional[str] = None,
    player_number: Optional[str] = None,
) -> pl.DataFrame:
    """FFBridge sidebar identity filters applied after ranks are assigned."""
    number_token = (player_number or "").strip()
    if number_token and not number_token.isdigit():
        raise ValueError("player_number must contain digits only")
    stored_ids = (
        stored_ffbridge_player_ids([number_token]) if number_token else None
    )
    result = filter_identity_table(
        df,
        rating_type=rating_type,
        player_name=player_name,
        player_number=None,
        player_name_column="Player_Name",
        player_id_column="Player_ID",
        pair_name_column="Pair_Name",
        pair_id_column="Pair_ID",
    )
    if not stored_ids or result.is_empty():
        return result
    if rating_type == "Players":
        if "Player_ID" not in result.columns:
            raise ValueError("Missing identity column 'Player_ID'")
        return result.filter(pl.col("Player_ID").cast(pl.Utf8).is_in(stored_ids))
    if "Pair_ID" not in result.columns:
        raise ValueError("Missing identity column 'Pair_ID'")
    return result.filter(_pair_contains_number_expr("Pair_ID", stored_ids))
