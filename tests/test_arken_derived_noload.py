"""
Arken våg 2, PR 8 — att öppna Wolf Asymmetry eller Durrett laddar aldrig Poängmodellens lager.

Durretts förslag ur granskningsarken läser Poängmodellens produktion (crosssheet.scoring_data). Lagret har en gammal
Gist-fil (scoring_data.json); laddades det härifrån och fanns den filen, räknades Poängmodellen som osparad bara av
att Wolf Asymmetry öppnades. Nu läses lagret bara när det redan ligger i sessionen.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import durrett_cases as dcs  # noqa: E402
import storage  # noqa: E402
import test_watch_ui as twu  # noqa: E402
from confidence import store as cs  # noqa: E402

UNSAVED = "Du har osparade ändringar"
FOOTER = "Osparade ändringar i"
OLD_SCORING = {"sprott": [], "durrett": [{"id": "q1", "ticker": "EXA.ST", "commodity": "Guld", "prod": 240.0,
                                          "factors": {}}]}


def _text(at) -> str:
    return " ".join(str(m.value) for m in at.markdown)


def _asym_page():
    from asymmetry.ui import render_asymmetry_page
    import storage_ui
    render_asymmetry_page()
    storage_ui.footer()


def _asym_app(monkeypatch, mode):
    from streamlit.testing.v1 import AppTest
    import commodity_prices
    import positions
    import refresh_ui
    conf = cs.default()
    cs.put(conf, dcs.gold_producer())
    stored = {"companies": conf["companies"]}
    repo = twu.fake_repo(monkeypatch, {"confidence": stored})
    asked: list = []

    def _legacy(filename):                       # den gamla Gisten har Poängmodellens fil (som i CI)
        asked.append(filename)
        return json.loads(json.dumps(OLD_SCORING)) if filename == "scoring_data.json" else None

    monkeypatch.setattr(storage, "legacy_gist", _legacy)
    monkeypatch.setattr(positions, "open_positions", lambda strategy=None, bucket=None: [])
    monkeypatch.setattr(refresh_ui, "load_refresh", lambda: {})
    monkeypatch.setattr(commodity_prices, "spot", lambda name: None)
    at = AppTest.from_function(_asym_page, default_timeout=60)
    if mode:
        at.session_state["asym_mode"] = mode
    return at.run(), repo, stored, asked


@pytest.mark.parametrize("mode", [None, "Analys", "Ark"])
def test_opening_wolf_asymmetry_with_an_old_scoring_gist_file_is_not_an_unsaved_change(monkeypatch, mode):
    at, repo, stored, asked = _asym_app(monkeypatch, mode)
    assert not at.exception, at.exception
    assert "scoring_data.json" not in asked                     # Poängmodellens gamla fil lästes aldrig
    assert "scoring" not in at.session_state
    assert UNSAVED not in _text(at) and FOOTER not in _text(at) and "Inga osparade ändringar" in _text(at)
    assert repo["confidence"] == json.loads(json.dumps(stored))
