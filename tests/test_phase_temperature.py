"""CPU tests for EXL3_THINK_TEMPERATURE's request bookkeeping (the kernel itself is checked on the GPU by
experiments/0030-vllm-main/test_phase_temp.py)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vllm_plugin"))

from exl3rocm import phase_temperature as pt  # noqa: E402


def _sp(temperature=0.6, **xargs):
    return NS(temperature=temperature, extra_args=xargs or None)


def _state(n=4):
    return NS(use_thinking_budget=np.zeros(n, dtype=bool), thinking_token_budget=NS(np=np.full(n, -1)),
              _budget_dirty=False, _reset_reqs=[])


def test_think_temperature_from_server_default_and_request(monkeypatch):
    monkeypatch.delenv(pt.ENV, raising=False)
    assert pt.think_temperature(_sp()) == 0.0                                  # off by default
    monkeypatch.setenv(pt.ENV, "0.93")
    assert pt.think_temperature(_sp()) == pytest.approx(0.93)
    assert pt.think_temperature(_sp(think_temperature=1.0)) == 1.0             # request overrides
    assert pt.think_temperature(_sp(think_temperature=0)) == 0.0               # request turns it off
    assert pt.think_temperature(_sp(temperature=0.0)) == 0.0                   # greedy stays greedy
    assert pt.logit_scale(_sp(0.6)) == pytest.approx(0.6 / 0.93)
    assert pt.logit_scale(_sp(1.0)) == pytest.approx(1.0 / 0.93)


def test_track_request_keeps_the_marker_cache_with_an_unreachable_budget(monkeypatch):
    monkeypatch.setenv(pt.ENV, "0.93")
    st, scale, phase = _state(), np.ones(4, dtype=np.float32), np.zeros(4, dtype=bool)
    assert pt.track_request(st, 2, _sp(0.6), scale, phase)
    assert phase[2] and scale[2] == pytest.approx(0.6 / 0.93)
    assert st.use_thinking_budget[2] and st.thinking_token_budget.np[2] == np.iinfo(np.int32).max
    assert st._budget_dirty and st._reset_reqs == [2]


def test_track_request_leaves_a_real_budget_and_disabled_requests_alone(monkeypatch):
    monkeypatch.setenv(pt.ENV, "0.93")
    st, scale, phase = _state(), np.ones(4, dtype=np.float32), np.zeros(4, dtype=bool)
    st.use_thinking_budget[1] = True                    # the request set thinking_token_budget itself
    st.thinking_token_budget.np[1] = 512
    assert pt.track_request(st, 1, _sp(0.6), scale, phase)
    assert st.thinking_token_budget.np[1] == 512 and st._reset_reqs == []
    for i, sp in ((0, _sp(0.0)), (3, _sp(0.6, think_temperature=0)), (2, _sp(0.93))):
        assert not pt.track_request(st, i, sp, scale, phase)             # greedy, off, or same temperature
        assert not phase[i] and scale[i] == 1.0 and not st.use_thinking_budget[i]
