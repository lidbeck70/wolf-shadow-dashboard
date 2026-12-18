"""
Positioner: Risk, Rapporter och Fysiska metaller har EN rubrik var — sektionsetiketten (ui.components.section).

  · risk_dashboard och earnings_calendar ritar ingen egen h3 ("RISK DASHBOARD", "EARNINGS CALENDAR") längre;
    underraden står kvar ordagrant som en dämpad rad (13 px, MUTED) direkt under etiketten
  · wolf_panel ritar section("Fysiska metaller") och anropar render_metals_section(title=False), så "#### 🥇
    Fysiska metaller" faller bort där — ett direktanrop utan argument visar rubriken som förut
  · att öppna sidan skriver ingenting
Inget nätverk: kurser, ATR, rapportdatum och spotpris stubbade, lagringen i minnet.
"""
import copy
import html
import os
import sys
from datetime import datetime, timedelta

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import earnings_calendar  # noqa: E402
import risk_dashboard  # noqa: E402
from ui.tokens import MUTED  # noqa: E402

RISK_SUB = "Totalexponering, sektor\u00adkoncentration & worst-case"
EARN_SUB = "Kommande rapporter f\u00f6r dina inneh\u00e5ll (30 dagar)"
SEED = {"holdings": {"long": [
    {"id": "q1", "ticker": "EQX", "strategy": "Quality", "entry_price": 8.0, "shares": 1000, "sector": "Materials"},
    {"id": "q2", "ticker": "VOLV-B.ST", "strategy": "Quality", "entry_price": 280.0, "shares": 100}],
    "swing": [{"id": "w1", "ticker": "ABB.ST", "strategy": "Wolf", "entry_price": 500.0, "shares": 20}],
    "cash": 10000},
    "metals": {"rows": [{"id": "a1", "metal": "guld", "desc": "tacka", "count": 1, "weight": 100.0, "unit": "g",
                         "purity": 0.9999, "cost_sek": 100000.0, "date": "2024-01-02"}]}}
PRICES = {"EQX": 10.0, "VOLV-B.ST": 300.0, "ABB.ST": 540.0}
_IDX = pd.date_range("2026-10-20", periods=3)
SPOT = {"USDSEK=X": 10.0, "GC=F": 4000.0, "SI=F": 50.0}


@pytest.fixture
def stubs(monkeypatch):
    """Lagringen i minnet (sparningar spelas in), kurser/ATR/rapportdatum/spot stubbade — inget nätverk."""
    import gist_storage
    import holdings
    import market_prices
    import refresh_ui
    import storage
    writes = []
    monkeypatch.setattr(storage, "load_json", lambda n, default=None: copy.deepcopy(SEED.get(n, default)))
    monkeypatch.setattr(storage, "legacy_gist", lambda *a, **k: None)
    monkeypatch.setattr(storage, "save_json", lambda *a, **k: writes.append(a))
    monkeypatch.setattr(storage, "save_session", lambda *a, **k: writes.append(a))
    monkeypatch.setattr(refresh_ui, "load_refresh", lambda: {})
    monkeypatch.setattr(gist_storage, "load_blob", lambda n, default=None: default)
    monkeypatch.setattr(market_prices, "close",
                        lambda s, p="1y": pd.Series([SPOT.get(s, 1.0)] * 3, index=_IDX))
    monkeypatch.setattr(holdings, "_fetch_live_price",
                        lambda t, period="6mo": {"price": PRICES.get(t, 0.0), "change_1d": 0.5, "df": None})
    monkeypatch.setattr(holdings, "_signal_for_holding",
                        lambda h, df: {"signal": "HOLD ✓", "color": holdings.GREEN, "detail": "exempel"})
    monkeypatch.setattr(holdings, "_get_regime_signal", lambda t, s: None)
    monkeypatch.setattr(holdings, "_fetch_returns_for_correlation", lambda t, period="6mo": pd.DataFrame())
    monkeypatch.setattr(risk_dashboard, "_fetch_price", lambda t: PRICES.get(t, 0.0))
    monkeypatch.setattr(risk_dashboard, "_fetch_atr", lambda t, period="3mo": PRICES.get(t, 0.0) * 0.03)
    soon = datetime.now() + timedelta(days=5, hours=2)
    monkeypatch.setattr(earnings_calendar, "_fetch_earnings_date",
                        lambda t: {"ticker": t, "date": soon if t == "ABB.ST" else None, "source": "stub"})
    return writes


def _positioner():
    import os as _o
    import sys as _s
    _s.path.insert(0, _o.environ["TITLES_TEST_ROOT"])
    import wolf_panel
    wolf_panel._tab_portfolio()


@pytest.fixture
def positioner(stubs, monkeypatch):
    """💼 PORTFÖLJ → Positioner, upplåst, genom wolf_panels egen gren (holdings + metallerna)."""
    from streamlit.testing.v1 import AppTest

    from portfolio import private_lock
    monkeypatch.setenv("TITLES_TEST_ROOT", ROOT)
    at = AppTest.from_function(_positioner, default_timeout=120)
    at.session_state["sub_portfolio"] = "Positioner"
    at.session_state[private_lock.STATE] = True
    at.run()
    assert not at.exception, at.exception
    return at


def _md(at) -> list:
    return [m.value for m in at.markdown]


def _label(md: list, text: str) -> list:
    """Index för sektionsetiketter med exakt den texten."""
    return [i for i, v in enumerate(md) if 'class="wolf-sec"' in v and f">{text}</span>" in v]


# ── Positioner: en rubrik per sektion ────────────────────────────────────────
def test_positioner_shows_risk_rapporter_and_metaller_once_each(positioner):
    md = _md(positioner)
    assert len(_label(md, "Risk")) == 1 and len(_label(md, "Rapporter")) == 1
    assert len(_label(md, "Fysiska metaller")) == 1
    joined = "\n".join(md)
    assert "RISK DASHBOARD" not in joined and "EARNINGS CALENDAR" not in joined
    assert joined.count("Fysiska metaller") == 1                     # bara etiketten — ingen "#### 🥇"-rubrik
    assert "#### 🥇" not in joined and "<h3" not in joined


def test_the_subtitles_stand_verbatim_directly_under_their_labels(positioner):
    md = _md(positioner)
    for label, sub in (("Risk", RISK_SUB), ("Rapporter", EARN_SUB)):
        i = _label(md, label)[0]
        line = md[i + 1]                                              # nästa element efter etiketten
        assert sub in html.unescape(line), (label, line)
        assert "font-size:13px" in line and f"color:{MUTED}" in line and "<h3" not in line


def test_the_subtitle_constants_are_verbatim():
    assert risk_dashboard.SUBTITLE == RISK_SUB and earnings_calendar.SUBTITLE == EARN_SUB


def test_opening_positioner_writes_nothing(stubs, positioner):
    assert stubs == []


# ── Metallerna: rubriken bara när anroparen inte ritat den ───────────────────
def _metals(title=None):
    from portfolio import metals
    if title is None:
        metals.render_metals_section()
    else:
        metals.render_metals_section(title=title)


@pytest.mark.parametrize("title, shown", [(None, True), (True, True), (False, False)])
def test_render_metals_section_shows_its_heading_by_default(stubs, title, shown):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_metals, kwargs={"title": title}, default_timeout=60).run()
    assert not at.exception, at.exception
    heads = [m.value for m in at.markdown if m.value == "#### 🥇 Fysiska metaller"]
    assert len(heads) == (1 if shown else 0)
    assert len(at.dataframe) == 1                                     # sektionen i övrigt som förut


def test_wolf_panel_draws_the_label_then_the_section_without_its_heading():
    src = open(os.path.join(ROOT, "wolf_panel.py"), encoding="utf-8").read()
    branch = src.split("if gate():", 1)[1].split("elif sub ==", 1)[0]
    assert branch.index('section("Fysiska metaller")') < branch.index("render_metals_section(title=False)")
    assert branch.count("render_metals_section(") == 1
