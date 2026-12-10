"""Situational terms against hand-worked schedules."""

import math

import pytest

from sports.nhl.features import (
    GOALIE_TERM,
    NO_TERMS,
    SITUATION_TERMS,
    TERMS,
    TeamSituation,
    coefficient_priors,
    situation_terms,
    team_situation,
)

REST_CAP, TRAVEL_CAP = 3, 3.0


def test_terms_are_the_situational_ones_then_the_goalie() -> None:
    assert TERMS == (*SITUATION_TERMS, GOALIE_TERM)
    assert len(NO_TERMS) == len(TERMS) and all(math.isnan(term) for term in NO_TERMS)


def test_priors_centre_the_goalie_term_at_face_value_and_the_rest_at_zero() -> None:
    means, sds = coefficient_priors(situational_sd=0.05, goalie_sd=0.5)
    assert dict(zip(TERMS, means)) == {**dict.fromkeys(SITUATION_TERMS, 0.0), GOALIE_TERM: -1.0}
    assert dict(zip(TERMS, sds)) == {**dict.fromkeys(SITUATION_TERMS, 0.05), GOALIE_TERM: 0.5}


def test_a_teams_first_game_has_no_rest_count_and_no_travel() -> None:
    assert team_situation("2024-10-08", -180.0, None, True) == TeamSituation(None, 0.0, True)


def test_rest_is_full_days_off_and_travel_is_hours_of_clock_shift() -> None:
    # Played in the Pacific zone yesterday, plays on Eastern time today.
    assert team_situation("2024-10-09", 0.0, ("2024-10-08", -180.0), None) == TeamSituation(0, 3.0, None)
    assert team_situation("2024-10-12", -60.0, ("2024-10-08", -60.0), False) == TeamSituation(3, 0.0, False)


@pytest.mark.parametrize(("venue", "last"), [(None, -180.0), (-180.0, None), (math.nan, 0.0)])
def test_an_unknown_venue_zone_counts_as_no_travel(venue: float | None, last: float | None) -> None:
    assert team_situation("2024-10-09", venue, ("2024-10-08", last), None).travel_hours == 0.0


def test_situation_terms_by_hand() -> None:
    attacker = TeamSituation(rest_days=0, travel_hours=6.0, goalie_played_yesterday=True)  # from Europe, no day off
    defender = TeamSituation(rest_days=5, travel_hours=1.0, goalie_played_yesterday=False)
    assert dict(zip(SITUATION_TERMS, situation_terms(attacker, defender, REST_CAP, TRAVEL_CAP))) == {
        "att_back_to_back": 1.0,
        "att_rest": 0.0,
        "att_travel": 3.0,  # capped
        "def_back_to_back": 0.0,
        "def_rest": 2.0,  # five days off count as three: two beyond the usual one
        "def_travel": 1.0,
        "def_goalie_back_to_back": 0.0,  # the defender's goalie; the attacker's is the other team's concern
    }


@pytest.mark.parametrize(("rest_days", "term"), [(0, 0.0), (1, 0.0), (2, 1.0), (3, 2.0), (9, 2.0), (None, 2.0)])
def test_rest_term_counts_days_beyond_one_up_to_the_cap(rest_days: int | None, term: float) -> None:
    team = TeamSituation(rest_days, 0.0, None)
    terms = dict(zip(SITUATION_TERMS, situation_terms(team, team, REST_CAP, TRAVEL_CAP)))
    assert terms["att_rest"] == terms["def_rest"] == term


def test_the_goalie_term_is_unknown_without_a_starter() -> None:
    team = TeamSituation(1, 0.0, None)
    assert math.isnan(situation_terms(team, team, REST_CAP, TRAVEL_CAP)[-1])
    rested_goalie = TeamSituation(0, 0.0, False)  # the team played yesterday, its starter did not
    terms = dict(zip(SITUATION_TERMS, situation_terms(team, rested_goalie, REST_CAP, TRAVEL_CAP)))
    assert (terms["def_back_to_back"], terms["def_goalie_back_to_back"]) == (1.0, 0.0)
