"""The registered model's last stage gives exactly what the model's own code gives."""

import json

import pandas as pd
import pytest

from sports_pipeline.nhl import GameModel

GAME = {"correlation": 0.02, "tie_inflation": 0.4, "empty_net": [0.04, 0.47, 0.67, 0.32, 0.05],
        "ot_intercept": 0.05, "ot_slope": 0.41, "ot_decided": 0.67, "shootout_home": 0.5,
        "empty_net_twice": [0.01, 0.08, 0.02, 0.002, 0.002]}
BUNDLE = {"score_model": {"max_goals": 10, "empty_net_leads": [0, 1, 2, 3, 4]},
          "fitted": {"game_params": GAME, "calibration": [0.014, 0.91]}}


class Context:
    def __init__(self, folder):
        self.artifacts = {"bundle": str(folder)}


@pytest.fixture
def model(tmp_path):
    (tmp_path / "bundle.json").write_text(json.dumps(BUNDLE), encoding="utf-8")
    loaded = GameModel()
    loaded.load_context(Context(tmp_path))
    return loaded


def test_predictions_match_the_models_own_score_distribution(model):
    from core.eval.calibration import PlattScaling
    from core.game_model import derived
    from sports.nhl.game_model import GameParams, score_distribution

    out = model.predict(None, pd.DataFrame({"lam_home": [3.1, 2.4], "lam_away": [2.8, 3.3]}))
    params = GameParams(**{**GAME, "empty_net": tuple(GAME["empty_net"]), "empty_net_twice": tuple(GAME["empty_net_twice"])})
    dist = score_distribution(3.1, 2.8, params, playoff=False, max_goals=10, empty_net_leads=[0, 1, 2, 3, 4],
                              calibration=PlattScaling(0.014, 0.91))
    assert out["p_home_win"].iloc[0] == pytest.approx(derived.p_home_win(dist), abs=1e-12)
    assert out["expected_total"].iloc[0] == pytest.approx(derived.expected_total(dist), abs=1e-12)


def test_the_better_team_is_favoured_and_probabilities_are_sane(model):
    out = model.predict(None, pd.DataFrame({"lam_home": [3.6, 2.4], "lam_away": [2.4, 3.6]}))
    assert out["p_home_win"].iloc[0] > 0.5 > out["p_home_win"].iloc[1]
    assert ((out[["p_home_win", "p_overtime"]] > 0) & (out[["p_home_win", "p_overtime"]] < 1)).all().all()
    assert (out["expected_total"] > 5).all()
