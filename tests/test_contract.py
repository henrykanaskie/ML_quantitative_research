"""Contract conformance. If these fail, nothing downstream can be trusted."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.contract import HistoricalPanel, to_log, to_simple

DATES = np.array([date(2020, 1, d) for d in (2, 3, 6)], dtype=object)


def panel(log_returns, alive=None, as_of=date(2020, 1, 6)):
    lr = np.asarray(log_returns, dtype=np.float64)
    alive = np.ones_like(lr, dtype=bool) if alive is None else np.asarray(alive, dtype=bool)
    return HistoricalPanel(["A", "B"], DATES[: lr.shape[0]], lr, alive, as_of)


def test_valid_panel_constructs():
    p = panel([[0.01, 0.02], [0.0, -0.01], [0.005, 0.0]])
    assert p.shape == (3, 2)
    assert p.n_assets == 2 and p.t_hist == 3


def test_panel_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        panel([[0.01, np.nan], [0.0, 0.0], [0.0, 0.0]])


def test_panel_rejects_inf():
    with pytest.raises(ValueError, match="NaN|inf"):
        panel([[0.01, np.inf], [0.0, 0.0], [0.0, 0.0]])


def test_panel_rejects_lookahead():
    with pytest.raises(ValueError, match="LOOKAHEAD"):
        panel([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], as_of=date(2020, 1, 5))


def test_dead_cells_must_be_exactly_zero_padding():
    """A cell marked not-alive carrying a nonzero return is a silent data bug."""
    with pytest.raises(ValueError, match="padding"):
        panel([[0.01, 0.02], [0.0, 0.03], [0.0, 0.0]],
              alive=[[True, True], [True, False], [True, False]])


def test_death_row_locates_the_delisting():
    p = panel([[0.01, 0.02], [0.0, 0.0], [0.005, 0.0]],
              alive=[[True, True], [True, False], [True, False]])
    assert p.death_row("B") == 1
    assert p.death_row("A") is None


def test_log_simple_roundtrip():
    simple = np.array([-0.5, -0.01, 0.0, 0.01, 0.5, 3.0])
    np.testing.assert_allclose(to_simple(to_log(simple)), simple, atol=1e-15)


def test_total_wipeout_has_no_log_return():
    with pytest.raises(ValueError, match="-100%"):
        to_log(np.array([-1.0]))


def test_log_returns_add_across_time():
    """The reason we store log returns at all."""
    daily = np.array([0.01, -0.02, 0.03])
    compounded = np.prod(1 + to_simple(daily)) - 1
    assert to_simple(daily.sum()) == pytest.approx(compounded)
