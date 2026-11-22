"""Tests for single-turn kicker tracking via xtrack.Exciter."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import xtrack as xt

import xtrack_tools.kicker as kicker_module
from xtrack_tools.kicker import plot_kicker_tracking, run_free_track_from_kick, run_kicker_track

# SEQ_FILE = Path(__file__).parent / "data" / "sequences" / "sps.seq"
# TKICKER = "adkcv.32171"  # first SPS ADK tkicker

IN_GITHUB_ACTIONS = os.getenv("GITHUB_ACTIONS") == "true"
SEQ_FILE = Path(__file__).parent / "data" / "sequences" / "lhcb1.seq"
TKICKER = "mkqa.6l4.b1"
BPM_AFTER_KICKER = "bpmya.5l4.b1"
NTURNS = 15
KICK_TURN = 5  # particle rides CO for 5 turns, then gets kicked
K = 1e-6  # kick strength [rad]
K_SMALL = 1e-8  # kick where nonlinear multipole error is negligible [rad]


def _run(kick):
    return run_kicker_track(
        sequence_file=SEQ_FILE,
        nturns=NTURNS,
        tkicker_name=TKICKER,
        kick_strength=kick,
        plane="diagonal",
        kick_turn=KICK_TURN,
    )


@pytest.fixture(scope="module")
def kicker_result():
    return _run(K)


def test_kicker_x_displaced(kicker_result):
    """After a horizontal/diagonal kick, x should grow from the reference orbit."""
    df, _, _, _, _ = kicker_result
    assert df["x"].abs().max() > 0, "x coordinate unchanged — exciter may not have fired"


def test_kicker_y_displaced(kicker_result):
    """After a vertical/diagonal kick, y should grow from the reference orbit."""
    df, _, _, _, _ = kicker_result
    assert df["y"].abs().max() > 0, "y coordinate unchanged — exciter may not have fired"


def _kick_residual(result, kick, plane):
    """Max |tracked - linear theory| of the first pass after the kick, over the largest amplitude."""
    df, tws, _, s_kicker, kick_turn = result
    index = {str(n).upper(): i for i, n in enumerate(tws.name)}
    k_row = index[TKICKER.upper()]
    rows = np.array([index[str(n).upper()] for n in df["name"]])
    pre_kick = (df["turn"] <= kick_turn).to_numpy()
    first_pass = ((df["turn"] == kick_turn + 1) & (tws.s[rows] > s_kicker)).to_numpy()
    assert first_pass.any()
    beta, orbit, mu, sign = {
        "x": (tws.betx, tws.x, tws.mux, -1.0),  # exciter: px -= K
        "y": (tws.bety, tws.y, tws.muy, 1.0),  # exciter: py += K
    }[plane]
    delta = df[plane].to_numpy() - orbit[rows]
    amplitude = kick * np.sqrt(beta[k_row] * beta[rows])
    assert np.abs(delta[pre_kick]).max() < 1e-6 * amplitude.max(), f"{plane} moves pre-kick"
    expected = sign * amplitude * np.sin(2 * np.pi * (mu[rows] - mu[k_row]))
    return np.abs(delta[first_pass] - expected[first_pass]).max() / amplitude.max()


@pytest.fixture(scope="module")
def kicker_result_linear():
    """Same kick on the lattice with all multipole orders >= 2 removed."""
    with pytest.MonkeyPatch.context() as mp:
        original = kicker_module.create_xsuite_environment

        def linear_env(**kwargs):
            env = original(**kwargs)
            for element in env[SEQ_FILE.stem].element_dict.values():
                if isinstance(element, xt.Multipole):
                    element.knl[2:] = 0
                    element.ksl[2:] = 0
                for attr in ("k2", "k3"):
                    if hasattr(element, attr):
                        setattr(element, attr, 0)
            return env

        mp.setattr(kicker_module, "create_xsuite_environment", linear_env)
        return _run(K)


@pytest.fixture(scope="module")
def kicker_result_small():
    return _run(K_SMALL)


@pytest.mark.parametrize("plane", ["x", "y"])
def test_kicker_diagonal_linear_lattice(kicker_result_linear, plane):
    """Without sextupoles/octupoles the kick turn follows linear theory about the closed orbit."""
    assert _kick_residual(kicker_result_linear, K, plane) < 1e-5


@pytest.mark.parametrize("plane", ["x", "y"])
def test_kicker_diagonal_small_kick(kicker_result_small, plane):
    """On the full lattice the nonlinear multipole error is ~K^2: 3e-3 at K=1e-6, 3e-5 at 1e-8."""
    assert _kick_residual(kicker_result_small, K_SMALL, plane) < 1e-4


def test_single_kick(kicker_result):
    """Free-tracking from the post-kick state must match the kicker track exactly.

    If the exciter fired only once, the particle's trajectory from that point is
    purely ballistic and must be identical to re-tracking from the same initial
    conditions without any kicker element.  Any discrepancy means the exciter
    fired again on a later turn.

    Only BPMs downstream of ref_bpm (s >= s_ref_bpm in the original ring) are
    compared.  Upstream BPMs appear near the end of the cycled free-track
    revolution, so free turn 1 at an upstream BPM corresponds to kick_df turn
    kick_turn+3, not kick_turn+2 — a one-turn offset that is not a physics error.
    """
    df, tws, baseline_line, s_kicker, kick_turn = kicker_result

    free_df = run_free_track_from_kick(
        baseline_line=baseline_line,
        tws=tws,
        kick_df=df,
        ref_bpm=BPM_AFTER_KICKER,
        s_kicker=s_kicker,
        kick_turn=kick_turn,
    )

    # Build a map from BPM name (upper) to s-position for downstream filtering.
    tws_s = {str(n).upper(): float(s) for n, s in zip(tws.name, tws.s, strict=False)}
    s_ref = tws_s.get(BPM_AFTER_KICKER.upper(), 0.0)

    # Only compare BPMs downstream of ref_bpm in the original ring order.
    # For these BPMs, free turn 1 aligns exactly with kick_df DF turn kick_turn+2.
    common_bpms = set(free_df["name"].unique()) & set(df["name"].unique())
    downstream_bpms = {b for b in common_bpms if tws_s.get(b.upper(), 0.0) >= s_ref}
    assert downstream_bpms, "No downstream BPMs to compare."

    for bpm in sorted(downstream_bpms):
        kicked_bpm = (
            df[(df["name"] == bpm) & (df["turn"] >= kick_turn + 2)]
            .sort_values("turn")
            .reset_index(drop=True)
        )
        free_bpm = free_df[free_df["name"] == bpm].sort_values("turn").reset_index(drop=True)
        n = min(len(kicked_bpm), len(free_bpm))
        assert n > 0, f"No overlapping turns for BPM '{bpm}'."

        np.testing.assert_allclose(
            kicked_bpm["x"].values[:n],
            free_bpm["x"].values[:n],
            rtol=1e-9,
            err_msg=f"x mismatch at BPM '{bpm}' — exciter may have fired more than once",
        )
        np.testing.assert_allclose(
            kicked_bpm["y"].values[:n],
            free_bpm["y"].values[:n],
            rtol=1e-9,
            err_msg=f"y mismatch at BPM '{bpm}' — exciter may have fired more than once",
        )


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="No need to run plot tests in Github Actions.")
def test_kicker_plot(kicker_result, tmp_path):
    """Visual check: particle on closed orbit for KICK_TURN turns, then oscillating."""
    df, tws, _, s_kicker, kick_turn = kicker_result
    output = tmp_path / "kicker_test.png"
    plot_kicker_tracking(df, tws, s_kicker, kick_turn, save_path=str(output))
    assert output.stat().st_size > 0
