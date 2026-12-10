import inspect

import pytest

from sports.base import SportAdapter

# CLAUDE.md "Adapter contract".
SPEC_SIGNATURES = {
    "load_games": ["self", "season"],
    "build_features": ["self", "game_id", "as_of"],
    "team_ratings": ["self", "as_of"],
    "score_distribution": ["self", "game_id", "as_of"],
    "standings_rules": ["self"],
    "playoff_format": ["self"],
}


def test_contract_matches_spec() -> None:
    assert SportAdapter.__abstractmethods__ == set(SPEC_SIGNATURES)
    for name, parameters in SPEC_SIGNATURES.items():
        assert list(inspect.signature(getattr(SportAdapter, name)).parameters) == parameters


def test_adapter_must_implement_every_method() -> None:
    class Partial(SportAdapter):
        def load_games(self, season):  # type: ignore[no-untyped-def]
            raise NotImplementedError

    with pytest.raises(TypeError, match="abstract"):
        Partial()  # type: ignore[abstract]
