"""
LIDSKJALV §8.5 — Marknadsrisken (i Lägets st.status) under 12 px-golvet: inga inline-storlekar under 12 px i
market_risk_ui.py, varken i källan eller i det ritade. Bara storleken: färger, ordning, texter och siffror är
orörda. Syntetiska serier (test_market_risk) — inget nätverk, inget sparas.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import market_risk as mr  # noqa: E402
from test_market_risk import _data  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(ROOT, "market_risk_ui.py"), encoding="utf-8").read()
FLOOR_PX, ROOT_PX = 12.0, 16.0
_SIZE = re.compile(r"font-size:\s*([0-9]*\.?[0-9]+)(rem|px)", re.I)
# varje font-size i källan: värdet ska stå i rem eller px (em, pt, smaller, x-small … slinker annars förbi)
_ANY_SIZE = re.compile(r"font-size:\s*([^;'\"}]+)", re.I)
_STYLE = re.compile(r"""style=(['"])(.*?)\1""", re.S)


def _px(value: str, unit: str) -> float:
    return float(value) * (ROOT_PX if unit.lower() == "rem" else 1.0)


def _sizes(text: str) -> list:
    """Alla inline-storlekar (font-size i style-attribut) i px, med originalstavningen."""
    out = []
    for _q, style in _STYLE.findall(text):
        out += [(_px(v, u), f"{v}{u}") for v, u in _SIZE.findall(style)]
    return out


def _results(drop=()):
    _idx, d = _data(crash=True)
    d = {k: v for k, v in d.items() if k not in drop}
    omx = dict(d, **{"^OMX": d["SPY"]})
    spy = mr.evaluate("SPY", getter=lambda t, p: d.get(t), fred_getter=lambda s: d.get(s))
    om = mr.evaluate("OMXS30", getter=lambda t, p: omx.get(t), fred_getter=lambda s: omx.get(s))
    return {"SPY": spy, "OMXS30": om}


def _app():
    import os as _o
    import sys as _s
    _s.path.insert(0, _o.environ["MR_TEST_ROOT"])
    from market_risk_ui import render_market_risk_page
    render_market_risk_page()


def _refuse(*a, **k):
    raise AssertionError("att öppna Marknadsrisken skriver ingenting")


def _run(monkeypatch, res):
    from streamlit.testing.v1 import AppTest

    import storage
    monkeypatch.setattr(mr, "_bd_default", lambda: None)            # inget Börsdata-anrop, även med nyckel
    monkeypatch.setattr(mr, "evaluate", lambda market, **kw: res[market])
    monkeypatch.setenv("MR_TEST_ROOT", ROOT)
    monkeypatch.setattr(storage, "save_json", _refuse)
    monkeypatch.setattr(storage, "save_session", _refuse)
    at = AppTest.from_function(_app, default_timeout=90)
    at.run()
    assert not at.exception, at.exception
    return at


def _markdown(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_source_has_no_inline_size_under_12px():
    odd = [v.strip() for v in _ANY_SIZE.findall(SRC) if not _SIZE.match(f"font-size:{v.strip()}")]
    assert not odd, f"font-size i market_risk_ui.py som inte står i rem eller px: {odd}"
    found = [(_px(v, u), f"{v}{u}") for v, u in _SIZE.findall(SRC)]
    assert found, "källan ska läsas — inga storlekar hittades"
    under = sorted({raw for px, raw in found if px < FLOOR_PX})
    assert not under, f"inline-storlekar under 12 px i market_risk_ui.py: {under}"
    for old in ("0.7rem", "0.72rem"):
        assert f"font-size:{old}" not in SRC


def test_rendered_page_has_no_inline_size_under_12px(monkeypatch):
    at = _run(monkeypatch, _results())
    for market in ("SPY", "OMXS30"):
        if market != "SPY":
            at.radio(key="mr_market").set_value(market).run()
            assert not at.exception, at.exception
        html = _markdown(at)
        assert "VARNINGAR NU" in html and "HISTORISK TRÄFFBILD" in html
        sizes = _sizes(html)
        assert sizes
        under = sorted({raw for px, raw in sizes if px < FLOOR_PX})
        assert not under, f"{market}: inline-storlekar under 12 px i det ritade: {under}"


def test_signal_rows_keep_colour_text_and_order(monkeypatch):
    res = _results()
    at = _run(monkeypatch, res)
    html = _markdown(at)
    r = res["SPY"]
    pos = -1
    for s in r.signals:                                             # samma ordning, samma etikett och förklaring
        i = html.find(f"<b>{s['label']}</b>", pos + 1)
        assert i > pos, s["label"]
        pos = i
        assert s["why"] in html
    states = re.findall(r"<span style='color:(#[0-9a-fA-F]{6});font-size:12px;'>([^<]*)</span>", html)
    assert len(states) == len(r.signals)
    from ui.tokens import DIM, GREEN, RED
    want = {"LYSER": RED, "av": GREEN, "DATA UNAVAILABLE": DIM}
    assert all(want[word] == col for col, word in states)
    assert f"<div style='color:{DIM};font-size:12px;margin-top:4px;'>Index: {r.source}<br>Bredd: " in html
    assert "LÅG 0–1 · FÖRHÖJD 2–3 · HÖG 4+ varningar" in html


def test_missing_data_keeps_the_floor(monkeypatch):
    gone = mr.MarketRisk("SPY", "S&P 500 (SPY)", error="DATA UNAVAILABLE — ingen kurshistorik för SPY")
    at = _run(monkeypatch, {"SPY": gone, "OMXS30": gone})
    html = _markdown(at)
    assert "DATA UNAVAILABLE" in html
    assert not [raw for px, raw in _sizes(html) if px < FLOOR_PX]


def test_a_signal_without_data_shows_data_unavailable_at_the_floor(monkeypatch):
    """En signal utan serie (VIX3M saknas) ritar sitt DATA UNAVAILABLE-läge i DIM och 12 px — inte under."""
    monkeypatch.setattr(mr, "_bd_default", lambda: None)
    res = _results(drop=("^VIX3M",))
    assert any(not s["available"] for s in res["SPY"].signals)
    at = _run(monkeypatch, res)
    html = _markdown(at)
    from ui.tokens import DIM
    assert f"<span style='color:{DIM};font-size:12px;'>DATA UNAVAILABLE</span>" in html
    assert not [raw for px, raw in _sizes(html) if px < FLOOR_PX]


def test_the_episode_table_scrolls_in_its_own_box():
    """'Varje nedgång' är bredare än 320 px — tabellen rullar i en egen ruta, sidan går inte att dra i sidled."""
    i = SRC.index("Varje nedgång")
    block = SRC[i:SRC.index("unsafe_allow_html=True)", i)]
    assert "<div style='overflow-x:auto;'><table" in block and "</table></div>" in block
