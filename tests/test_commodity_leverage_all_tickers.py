"""
ARKEN → 🚀 Råvaruhävstång: alla tickers ska gå att kolla. En strypt Yahoo-fråga (YFRateLimitError) får inte göra
råvaran okänd för resten av processen: misslyckade svar cachas inte, råvaran läses då ur det fetch redan har
(Yahoos bransch, bolagets namn, Börsdatas bransch) och fliken säger varför när den ändå saknas. Fler råvaror har
prisserie (aluminium, stål, järnmalm, majs, soja, socker, skog) och uran går att välja. Påhittade exempelbolag,
inget nätverk.
"""
import math
import os
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import ember.regime as rg  # noqa: E402
from asymmetry import quick_config as qc  # noqa: E402
from asymmetry import quick_data  # noqa: E402
from commodity_leverage import config as cc  # noqa: E402
from commodity_leverage import engine as ce  # noqa: E402

NEW_SERIES = {"aluminium": ("ALI=F", "USD/t"), "stal": ("HRC=F", "USD/short ton"), "jarnmalm": ("TIO=F", "USD/t"),
              "majs": ("ZC=F", "USc/bu"), "soja": ("ZS=F", "USc/bu"), "socker": ("SB=F", "USc/lb"),
              "skog": ("LBR=F", "USD/1000 bf")}


@pytest.fixture
def clean_theme_cache(monkeypatch):
    """Tom Yahoo-cache och ingen väntan kvar från andra tester; temauppslaget ser inga ark eller innehav."""
    monkeypatch.setattr(rg, "_THEME_CACHE", {})
    monkeypatch.setattr(rg, "_THEME_FAILED", {})
    monkeypatch.setattr(rg, "sheet_commodity", lambda ticker: None)
    monkeypatch.setattr(rg, "register_sector", lambda ticker: None)
    monkeypatch.setattr(rg, "complex_overrides", lambda: {})


@pytest.fixture
def yahoo_down(clean_theme_cache, monkeypatch):
    """Yahoos .info stryps för temauppslaget (som i molnet): yahoo_theme misslyckas, utan nätverk."""
    real = rg.yahoo_theme

    def strypt(sym):
        raise RuntimeError("Too Many Requests. Rate limited.")

    monkeypatch.setattr(rg, "yahoo_theme", lambda ticker, info_getter=None: real(ticker, strypt))


def _weekly(beta=2.0, weeks=200):
    """(aktie, råvara) veckovis där aktien rör sig beta × råvaran."""
    idx = pd.date_range(end="2026-12-11", periods=weeks + 1, freq="W-FRI")
    c, s = [20.0], [8.0]
    for i in range(weeks):
        r = 0.03 * math.sin(i * 1.7 + 3) + 0.01 * math.cos(i * 0.37)
        c.append(c[-1] * (1 + r))
        s.append(s[-1] * (1 + beta * r))
    return pd.Series(s, index=idx), pd.Series(c, index=idx)


def _closes(name=""):
    s, _ = _weekly()
    s = s.copy()
    if name:
        s.attrs[quick_data.YAHOO_NAME_ATTR] = name
    return s


def _raise(sym):
    raise RuntimeError("Too Many Requests. Rate limited.")


def _fetch(ticker, info_getter, chart_name="", series_getter=None, theme_getter=None):
    """quick_data.fetch utan Börsdata och nätverk — samma nyckelord som commodity_leverage.engine skickar."""
    return quick_data.fetch(ticker, api=None, use_api_default=False, price_getter=lambda s: _closes(chart_name),
                            info_getter=info_getter, theme_getter=theme_getter,
                            series_getter=series_getter or (lambda s, p="10y": _weekly()[1]))


# ── ember.regime.yahoo_theme: ett misslyckande cachas inte ────────────────────
def test_failed_yahoo_lookup_is_not_cached_and_retried_after_the_wait(clean_theme_cache, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(rg, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    calls = []

    def yahoo(sym):                                     # Yahoo-frågan (info_getter=None): strypt första gången
        calls.append(sym)
        if len(calls) == 1:
            raise RuntimeError("Too Many Requests. Rate limited.")
        return {"sector": "Basic Materials", "industry": "Silver", "longName": "Exempel Silver Corp"}

    monkeypatch.setattr(rg, "_yahoo_info", yahoo)
    assert rg.yahoo_theme("exa.to") is None and "EXA.TO" not in rg._THEME_CACHE
    assert rg.yahoo_theme_failed("EXA.TO")
    assert rg.detect_theme("EXA.TO") is None and len(calls) == 1               # inom väntan: Yahoo hamras inte
    clock["now"] += rg.THEME_RETRY_S + 1
    assert rg.detect_theme("EXA.TO") == "silver" and len(calls) == 2            # andra försöket svarar
    assert rg._THEME_CACHE == {"EXA.TO": "silver"} and not rg.yahoo_theme_failed("EXA.TO")
    assert rg.yahoo_theme("EXA.TO") == "silver" and len(calls) == 2            # nu cachat
    # tomt svar är också ett misslyckande; ett riktigt svar utan råvara (bank) är ett besked och cachas
    assert rg.yahoo_theme("EXB.TO", lambda s: {}) is None and "EXB.TO" not in rg._THEME_CACHE
    assert rg.yahoo_theme_failed("EXB.TO")
    bank = {"sector": "Financial Services", "industry": "Banks - Regional", "longName": "Exempelbanken AB"}
    assert rg.yahoo_theme("EXBANK.ST", lambda s: bank) is None and rg._THEME_CACHE["EXBANK.ST"] is None
    # en egen info_getter frågas även inom väntan — väntan skyddar Yahoo, inte andra källor
    assert rg.yahoo_theme("EXB.TO", lambda s: {"industry": "Copper"}) == "koppar"


# yfinance döljer HTTP-fel som inte är 429 (401 Invalid Crumb, 403, 5xx): quoteSummary och v7 ger None, men
# tidsserien (ingen crumb) svarar — .info blir då den här dicten i stället för ett fel eller {}.
HIDDEN_HTTP_ERROR = {"trailingPegRatio": None}


def test_a_hidden_http_error_is_neither_cached_nor_an_answer(clean_theme_cache, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(rg, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    calls = []

    def yahoo(sym):                                     # första frågan: dolt HTTP-fel, andra: riktigt svar
        calls.append(sym)
        return dict(HIDDEN_HTTP_ERROR) if len(calls) == 1 else {"sector": "Basic Materials", "industry": "Silver"}

    monkeypatch.setattr(rg, "_yahoo_info", yahoo)
    assert not rg.yahoo_answered(HIDDEN_HTTP_ERROR)
    assert rg.yahoo_theme("exq.to") is None and "EXQ.TO" not in rg._THEME_CACHE
    assert rg.yahoo_theme_failed("EXQ.TO")
    assert rg.detect_theme("EXQ.TO") is None and len(calls) == 1               # inom väntan: Yahoo hamras inte
    clock["now"] += rg.THEME_RETRY_S + 1
    assert rg.detect_theme("EXQ.TO") == "silver" and len(calls) == 2
    assert rg._THEME_CACHE == {"EXQ.TO": "silver"} and not rg.yahoo_theme_failed("EXQ.TO")
    # en egen info_getter med samma dolda fel cachas inte heller
    assert rg.yahoo_theme("EXR.TO", lambda s: dict(HIDDEN_HTTP_ERROR)) is None and "EXR.TO" not in rg._THEME_CACHE
    # ett råvaruord i namnet är ett besked även utan bransch; ett namn utan råvaruord är det inte
    assert rg.yahoo_theme("EXS.TO", lambda s: {"longName": "Exempel Silver Corp"}) == "silver"
    assert rg._THEME_CACHE["EXS.TO"] == "silver"
    assert rg.yahoo_theme("EXH.TO", lambda s: {"longName": "Exempel Holding AB", "quoteType": "EQUITY"}) is None
    assert "EXH.TO" not in rg._THEME_CACHE and rg.yahoo_theme_failed("EXH.TO")


def test_what_counts_as_a_yahoo_answer():
    assert rg.yahoo_answered({"sector": "Financial Services"}) and rg.yahoo_answered({"industry": "Silver"})
    # bara namn och aktietyp (v7 svarade, quoteSummary inte) är inget besked om branschen
    assert not rg.yahoo_answered({"longName": "Exempel Resurser Inc", "quoteType": "EQUITY", "trailingPegRatio": None})
    assert not rg.yahoo_answered({"quoteType": "NONE"}) and not rg.yahoo_answered({"sector": "", "industry": None})
    # fonder och terminskontrakt har aldrig bransch — typen räcker som svar
    assert rg.yahoo_answered({"quoteType": "ETF", "longName": "Exempel Silver Trust"})
    assert rg.yahoo_answered({"quoteType": "FUTURE", "shortName": "Exempel Mar 27"})
    assert not rg.yahoo_answered({}) and not rg.yahoo_answered(None) and not rg.yahoo_answered(["EXA.TO"])


def test_fetch_reports_a_hidden_http_error_as_yahoo_not_answering(clean_theme_cache, monkeypatch):
    from commodity_leverage import ui as clu
    monkeypatch.setattr(rg, "_yahoo_info", lambda sym: dict(HIDDEN_HTTP_ERROR))   # temauppslaget får samma fel
    d = _fetch("EXQ.TO", lambda s: dict(HIDDEN_HTTP_ERROR))
    assert d["yahoo_error"] is True and d["sector_text"] == ""
    assert d["commodity_source"] is None and d["commodity_px"]["commodity"] == ""
    assert "EXQ.TO" not in rg._THEME_CACHE and rg.yahoo_theme_failed("EXQ.TO")
    r = ce.analyze("EXQ.TO", fetcher=lambda t, **kw: _fetch(t, lambda s: dict(HIDDEN_HTTP_ERROR), **kw),
                   series_getter=lambda s, p: _weekly()[0])
    assert r.commodity == "" and r.beta_error == "råvaran okänd (Yahoo svarade inte)"
    assert "Yahoo svarade inte" in ce.commodity_hint(r) and "ingen råvara i namn" not in ce.commodity_hint(r)
    assert clu._ttl(r) == cc.FAILED_TTL_S                                       # kort tid i fliken, inte en timme
    # namnet i kurssvaret räcker ändå
    d2 = _fetch("EXQ.TO", lambda s: dict(HIDDEN_HTTP_ERROR), chart_name="Exempel Silver Corp")
    assert d2["yahoo_error"] is True and d2["name"] == "Exempel Silver Corp"
    assert d2["commodity_source"] == "namn" and d2["commodity_px"]["commodity"] == "silver"


def test_theme_from_text_is_the_same_word_match_as_before():
    assert rg.theme_from_text("Exempel Majestic Silver Corp.") == "silver"
    assert rg.theme_from_text("Basic Materials Copper") == "koppar"
    assert rg.theme_from_text("Gold Exempel Pan Silver Corp.") == "silver"       # ordlistans ordning, inte textens
    assert rg.theme_from_text("Golden Exempel Shipping Ltd") is None               # hela ord: golden är inte guld
    assert rg.theme_from_text("Energy Oil & Gas Midstream") == "olja"
    assert rg.theme_from_text("Financial Services Banks - Regional") is None
    assert rg.theme_from_text("") is None and rg.theme_from_text(None) is None


# ── asymmetry.quick_data.fetch: reserven ur bransch och namn ─────────────────
def test_fetch_reads_the_commodity_from_the_name_when_yahoo_fails(yahoo_down):
    d = _fetch("EXA.TO", _raise, chart_name="Exempel Silver Corp")
    assert d["yahoo_error"] is True and d["name"] == "Exempel Silver Corp"       # namnet ur kurssvaret
    assert d["commodity_source"] == "namn" and d["commodity_px"]["commodity"] == "silver"
    assert d["commodity_px"]["ticker"] == "SI=F" and d["commodity_px"]["p0"]
    assert "EXA.TO" not in rg._THEME_CACHE and rg.yahoo_theme_failed("EXA.TO")


def test_fetch_reads_the_commodity_from_yahoos_industry_when_the_theme_lookup_fails(yahoo_down):
    info = {"sector": "Basic Materials", "industry": "Copper", "longName": "Exempel Resurser Inc"}
    d = _fetch("EXC.TO", lambda s: info)
    assert d["yahoo_error"] is False and d["sector_text"] == "Basic Materials Copper"
    assert d["commodity_source"] == "bransch" and d["commodity_px"]["commodity"] == "koppar"


def test_fallback_uses_borsdatas_branch_last_and_never_the_ticker_itself():
    assert quick_data.theme_fallback({"ticker": "EXK.ST", "name": "Exempel Kraft AB", "bd_branch_id": 7}) == \
        ("uran", "Börsdatas bransch")
    # tickern är aldrig ett namn — även när den är ett helt råvaruord ("EX-GOLD" ger guld som text)
    assert rg.theme_from_text("EX-GOLD") == "guld"
    assert quick_data.theme_fallback({"ticker": "EX-GOLD", "name": "EX-GOLD"}) == (None, None)
    assert quick_data.theme_fallback({"ticker": "EXDRILL.TO", "name": "EXDRILL.TO"}, "Exempel Drilling Ltd") == \
        ("olja", "namn")
    assert quick_data.theme_fallback({"ticker": "EXNONE.TO", "bd_branch_id": "x"}) == (None, None)


def test_a_bank_stays_unknown_and_the_tab_says_how_to_pick(yahoo_down):
    bank = {"sector": "Financial Services", "industry": "Banks - Regional", "longName": "Exempelbanken AB"}
    d = _fetch("EXBANK.ST", lambda s: bank)
    assert d["commodity_source"] is None and d["commodity_px"]["commodity"] == "" and d["yahoo_error"] is False
    r = ce.analyze("EXBANK.ST", fetcher=lambda t, **kw: _fetch(t, lambda s: bank, **kw),
                   series_getter=lambda s, p: _weekly()[0])
    assert r.commodity == "" and r.beta is None and r.beta_error == "råvaran okänd (ingen råvara i namn eller bransch)"
    hint = ce.commodity_hint(r)
    assert "bolaget har ingen råvara i namn eller bransch" in hint
    assert "välj den i listan Råvara och tryck Mät" in hint and ce.commodity_text(r) == ""
    # Yahoo nere och inget i namnet: fliken säger att det var Yahoo, inte bolaget
    r2 = ce.analyze("EXH.ST", fetcher=lambda t, **kw: _fetch(t, _raise, chart_name="Exempel Holding AB", **kw),
                    series_getter=lambda s, p: _weekly()[0])
    assert r2.commodity == "" and "Yahoo svarade inte" in ce.commodity_hint(r2)
    assert r2.beta_error == "råvaran okänd (Yahoo svarade inte)"


def test_a_locked_commodity_skips_the_fallback(yahoo_down, monkeypatch):
    def boom(d, chart_name=""):
        raise AssertionError("reserven ska inte köras när råvaran är vald")
    monkeypatch.setattr(quick_data, "theme_fallback", boom)
    d = _fetch("EXA.TO", _raise, chart_name="Exempel Silver Corp", theme_getter=lambda s: "guld")
    assert d["commodity_px"]["commodity"] == "guld" and d["commodity_source"] == "vald"


def test_a_theme_without_a_series_says_what_to_pick():
    r = ce.CompanyLeverage("EXL.OL", commodity="lax", data={"commodity_px": {"commodity": "lax", "ticker": ""}})
    assert ce.commodity_hint(r) == ("Ingen prisserie för lax på Yahoo — välj närmaste råvara i listan Råvara "
                                    "(kurshävstången mäts då mot den).")
    r = ce.CompanyLeverage("EXZ.ST", commodity="zink_nickel", data={})
    assert "Ingen prisserie för zink & nickel på Yahoo" in ce.commodity_hint(r)
    assert ce.commodity_hint(ce.CompanyLeverage("EXS.ST", commodity="stal", data={})) == ""


# ── commodity_leverage.engine.analyze, hela vägen utan nätverk ────────────────
def test_analyze_gives_a_beta_for_a_silver_company_named_after_its_metal(yahoo_down):
    stock, silver = _weekly(beta=2.0)

    def getter(sym, period="10y"):
        return {"SI=F": silver, "EXA.TO": stock}[sym]

    r = ce.analyze("exa.to", fetcher=lambda t, **kw: _fetch(t, _raise, chart_name="Exempel Silver Corp", **kw),
                   series_getter=getter)
    assert r.commodity == "silver" and r.source == "namn" and not r.locked
    assert r.beta_error is None and r.beta is not None and abs(r.beta.beta - 2.0) < 1e-6
    assert ce.commodity_text(r) == "Silver (ur namnet)" and ce.commodity_hint(r) == ""
    locked = ce.analyze("exa.to", "silver", fetcher=lambda t, **kw: _fetch(t, _raise, **kw), series_getter=getter)
    assert locked.locked and locked.source == "vald" and ce.commodity_text(locked) == "Silver"


# ── prisserierna och listan ──────────────────────────────────────────────────
def test_new_price_series_units_labels_and_uranium_is_selectable():
    from ember.config import THEME_TO_COMPLEX
    for theme, (ticker, unit) in NEW_SERIES.items():
        assert theme in THEME_TO_COMPLEX, theme                                   # ember/config.py:s temanyckel
        assert qc.LEV_PRICE_TICKERS[theme] == ticker and qc.LEV_PRICE_UNITS[ticker] == unit, theme
        assert ticker not in qc.LEV_PRICE_CCY                                     # USD (USc för jordbruket)
        assert theme in cc.COMMODITY_LABELS and theme in cc.PICKER_LABELS, theme
    assert {"stal", "jarnmalm", "skog"} <= set(qc.LEV_PRICE_NOTE) and "aug 2022" in qc.LEV_PRICE_NOTE["skog"]
    assert cc.COMMODITY_LABELS["stal"] == "Stål" and cc.COMMODITY_LABELS["jarnmalm"] == "Järnmalm"
    assert cc.COMMODITY_LABELS["skog"] == "Skog (trävaror)"
    # varje råvara med prisserie går att välja — uran också
    assert set(cc.PICKER_LABELS) == set(qc.LEV_PRICE_TICKERS) and cc.PICKER_LABELS["uran"] == "Uran"
    keys = list(cc.PICKER_LABELS)
    assert keys.index("jarnmalm") < keys.index("olja") < keys.index("uran") < keys.index("vete") < keys.index("skog")
    # de gamla posterna orörda
    old = {"guld": "Guld", "silver": "Silver", "koppar": "Koppar", "olja": "Olja", "naturgas": "Naturgas",
           "platina": "Platina", "palladium": "Palladium", "vete": "Vete", "kaffe": "Kaffe", "kakao": "Kakao"}
    assert {k: cc.COMMODITY_LABELS[k] for k in old} == old
    old_series = {"guld": "GC=F", "silver": "SI=F", "platina": "PL=F", "palladium": "PA=F", "koppar": "HG=F",
                  "olja": "CL=F", "naturgas": "NG=F", "vete": "ZW=F", "kaffe": "KC=F", "kakao": "CC=F",
                  "uran": "U-UN.TO"}
    assert {k: qc.LEV_PRICE_TICKERS[k] for k in old_series} == old_series and qc.LEV_PRICE_CCY == {"U-UN.TO": "CAD"}
    assert "kol" not in qc.LEV_PRICE_TICKERS                                      # MTF=F har slutat uppdateras


def test_consumers_of_the_series_and_labels():
    from gold_ratios import config as rc
    from gold_ratios import miners as grm
    from thor import ravara as rv
    for theme in NEW_SERIES:
        assert rv.leverage_key(theme) == theme, theme
    assert rv.leverage_key("uran") is None                    # Thors Råvara-flik läser COMMODITY_LABELS (oförändrat)
    minable = [p["key"] for p in rc.PAIRS if grm.minable(p)]                    # Guldkvoternas gruvbolagsdel orörd
    assert minable == ["platina", "palladium", "koppar", "olja", "naturgas", "vete", "kaffe", "kakao"]


def test_new_series_in_cents_follow_the_wheat_path():
    """Majs/soja/socker kommer i US-cent precis som vete — ingen omräkning, enheten säger USc."""
    idx = pd.bdate_range("2024-01-01", "2025-12-31")
    px = pd.Series([450.0] * len(idx), index=idx)
    out = quick_data.commodity_prices("majs", "USD", lambda s, p="10y": px)
    assert out["ticker"] == "ZC=F" and out["p0"] == 450.0 and out["prices"] == {2024: 450.0, 2025: 450.0}


def test_thresholds_are_unchanged():
    from commodity_leverage import config as c
    assert (qc.LEV_MIN_YEARS, qc.LEV_MIN_R2, qc.LEV_DOWNSIDE_PCT, qc.LEV_HIGH_SCORE) == (5, 0.30, (-20.0, -30.0), 6)
    assert qc.BREAK_EVEN_BANDS == ((40.0, "UTMÄRKT"), (25.0, "STARK"), (10.0, "MÅTTLIG"), (0.0, "SVAG"))
    assert (qc.BREAK_EVEN_FAILED, qc.BREAK_EVEN_NOT_MEASURABLE) == ("UNDER BREAK-EVEN", "EJ MÄTBAR")
    assert (c.BETA_YEARS, c.BETA_MIN_WEEKS, c.BETA_MIN_SIDE_WEEKS, c.BETA_PERIOD) == (3, 52, 15, "5y")
    assert (c.BETA_WEAK_R2, c.ASYMMETRY_MIN_GAP, c.STOCK_SHOCK_PCT) == (0.15, 0.2, -30.0)
    assert (c.MAX_TICKERS, c.CUSTOM_PCT_RANGE) == (8, (-50, 150))


# ── fliken ───────────────────────────────────────────────────────────────────
def test_failed_result_is_kept_only_a_short_while(monkeypatch):
    from commodity_leverage import ui as clu
    clock = {"now": 1000.0}
    calls = []

    def fake(t, commodity=None):
        calls.append(t)
        return ce.CompanyLeverage(t, data={"yahoo_error": True})

    monkeypatch.setattr(ce, "analyze", fake)
    monkeypatch.setattr(clu, "st", SimpleNamespace(session_state={}))
    monkeypatch.setattr(clu, "time", SimpleNamespace(time=lambda: clock["now"]))
    clu._get("EXA.TO", None, False)
    clock["now"] += 60
    clu._get("EXA.TO", None, False)
    assert calls == ["EXA.TO"]                                                  # inom väntan: samma svar
    clock["now"] += cc.FAILED_TTL_S
    clu._get("EXA.TO", None, False)
    assert len(calls) == 2                                                      # inte en hel timme
    clu._get("EXA.TO", None, True)
    assert len(calls) == 3                                                      # 🚀 Mät hämtar alltid igen
    assert clu._ttl(ce.CompanyLeverage("X", commodity="silver", data={"yahoo_error": True})) == clu._TTL_S
    assert clu._ttl(ce.CompanyLeverage("X", data={"yahoo_error": False})) == clu._TTL_S


def test_tab_shows_where_the_commodity_came_from_and_how_to_pick(monkeypatch, yahoo_down):
    from streamlit.testing.v1 import AppTest
    stock, silver = _weekly(beta=2.0)
    bank = {"sector": "Financial Services", "industry": "Banks - Regional", "longName": "Exempelbanken AB"}
    real = ce.analyze

    def fake_analyze(t, commodity=None, fetcher=None, series_getter=None):
        info = (lambda s: bank) if t.startswith("EXBANK") else _raise
        name = "" if t.startswith("EXBANK") else "Exempel Silver Corp"
        return real(t, commodity, fetcher=lambda tt, **kw: _fetch(tt, info, chart_name=name, **kw),
                    series_getter=lambda sym, p="10y": {"SI=F": silver}.get(sym, stock))

    monkeypatch.setattr(ce, "analyze", fake_analyze)
    monkeypatch.setattr(ce, "_series_default", lambda sym, p: {"SI=F": silver}.get(sym, stock))
    monkeypatch.setenv("CL_TEST_ROOT", ROOT)

    def app():
        import os as _o
        import sys as _s
        _s.path.insert(0, _o.environ["CL_TEST_ROOT"])
        from commodity_leverage.ui import render_commodity_leverage_page
        render_commodity_leverage_page()

    at = AppTest.from_function(app, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    opts = at.selectbox(key="cl_commodity").options
    assert opts[0] == cc.AUTO and {"Uran", "Stål", "Järnmalm", "Skog (trävaror)", "Majs"} <= set(opts)
    at.text_input(key="cl_tickers").set_value("exa.to, exbank.st")
    at.button(key="FormSubmitter:cl_form-🚀 Mät").click().run()
    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Silver (ur namnet)" in html and "Exempel Silver Corp" in html
    assert "<b>EXBANK.ST</b>: Råvaran kunde inte avgöras (bolaget har ingen råvara i namn eller bransch)" in html
    assert "välj den i listan Råvara och tryck Mät" in html
    assert "AKTIEN MOT SILVER" in " ".join(ch.proto.spec for ch in at.get("plotly_chart"))


# ── granskningens följdrättelser ─────────────────────────────────────────────
class _FakeBorsdata:
    """Börsdata utan nätverk: alla anrop ger tomt (inga rapporter, inget nyckeltal)."""

    def __getattr__(self, name):
        return lambda *a, **k: []


def _borsdata_path(monkeypatch, inst):
    """fetch med Börsdata som ger en annan Yahoo-form (EXA → EXA.TO), som för en kanadensisk notering."""
    import markets
    import sheets_refresh as sr
    monkeypatch.setattr(sr, "resolve", lambda api, t, ins_id=None: 101)
    monkeypatch.setattr(quick_data, "_meta", lambda api, iid: (dict(inst), "global"))
    monkeypatch.setattr(markets, "current", lambda: {})
    monkeypatch.setattr(markets, "to_yf", lambda tk, mid=None, table=None: f"{tk}.TO")
    return quick_data.fetch("exa", api=_FakeBorsdata(), price_getter=lambda s: _closes(""), info_getter=_raise,
                            series_getter=lambda s, p="10y": _weekly()[1])


def test_the_typed_ticker_is_looked_up_when_borsdata_gives_another_yahoo_form(yahoo_down, monkeypatch):
    import ember.config as ec
    monkeypatch.setitem(ec.TICKER_THEME_MAP, "EXA", "koppar")       # temakartan känner tickern du skrev
    inst = {"name": "Exempel Resurser Inc", "ticker": "EXA", "marketId": 35, "reportCurrency": "USD"}
    d = _borsdata_path(monkeypatch, inst)
    assert d["yf_ticker"] == "EXA.TO" and d["name"] == "Exempel Resurser Inc"   # namnet säger ingen råvara
    assert d["commodity_px"]["commodity"] == "koppar" and d["commodity_source"] == "tema"
    assert d["commodity_px"]["ticker"] == "HG=F"


def test_borsdatas_gold_and_silver_branch_is_measured_against_gold_with_a_hint(yahoo_down, monkeypatch):
    inst = {"name": "Exempel Mining Corp", "ticker": "EXA", "marketId": 35, "reportCurrency": "USD",
            "branchId": 18}
    d = _borsdata_path(monkeypatch, inst)
    assert d["commodity_px"]["commodity"] == "guld" and d["commodity_source"] == "Börsdatas bransch"
    r = ce.CompanyLeverage("EXA", "Exempel Mining Corp", "guld", False, d, source="Börsdatas bransch")
    hint = ce.commodity_hint(r)
    assert "både guld och silver" in hint and "välj Silver i listan Råvara" in hint
    # vald råvara, eller en annan bransch: ingen varning
    assert ce.commodity_hint(ce.CompanyLeverage("EXA", "", "guld", True, d, source="vald")) == ""
    other = dict(d, bd_branch_id=7)
    assert ce.commodity_hint(ce.CompanyLeverage("EXA", "", "uran", False, other, source="Börsdatas bransch")) == ""


def test_yahoo_error_clears_once_the_theme_lookup_has_an_answer(clean_theme_cache, monkeypatch):
    from commodity_leverage import ui as clu

    def must_not_ask(sym):
        raise AssertionError("svaret ligger redan i cachen")

    monkeypatch.setattr(rg, "_yahoo_info", must_not_ask)
    rg._THEME_CACHE["EXSW.TO"] = None              # Yahoo svarade tidigare: ingen råvara (programvara)
    d = _fetch("EXSW.TO", lambda s: {})            # Contrarians .info-cache minns ett gammalt strypt svar som {}
    assert d["yahoo_error"] is False and d["commodity_source"] is None
    r = ce.analyze("EXSW.TO", fetcher=lambda t, **kw: _fetch(t, lambda s: {}, **kw),
                   series_getter=lambda s, p: _weekly()[0])
    assert "ingen råvara i namn eller bransch" in ce.commodity_hint(r) and clu._ttl(r) == clu._TTL_S
    # utan svar i cachen gäller fortfarande "Yahoo svarade inte"
    monkeypatch.setattr(rg, "_yahoo_info", _raise)
    assert _fetch("EXSX.TO", lambda s: {})["yahoo_error"] is True


def test_engine_texts_show_the_commodity_name_not_the_key():
    assert ce.named("för få år med både resultat och stal-pris (0 < 5)", "stal") == \
        "för få år med både resultat och stål-pris (0 < 5)"
    assert ce.named("ingen prisserie för jarnmalm på Yahoo", "jarnmalm") == "ingen prisserie för järnmalm på Yahoo"
    assert ce.named("för få år med både resultat och skog-pris (4 < 5)", "skog") == \
        "för få år med både resultat och skog-pris (4 < 5)"
    assert ce.named("saknas", None) == "saknas" and ce.named("", "stal") == ""
    assert ce.short_label("skog") == "skog" and ce.short_label("stal") == "stål"


def test_the_table_puts_the_source_on_its_own_dim_line():
    from commodity_leverage import ui as clu
    cell = clu._commodity_cell(ce.CompanyLeverage("EXA.TO", commodity="silver", source="namn"))
    assert cell.startswith("Silver<br><span") and "ur namnet</span>" in cell and "font-size:0.75rem" in cell
    assert clu._commodity_cell(ce.CompanyLeverage("EXA.TO", commodity="silver", locked=True, source="vald")) == \
        "Silver 🔒"
    assert clu._commodity_cell(ce.CompanyLeverage("EXA.TO")) == "—"


def test_the_detail_explains_proxy_series_when_shown_alone(monkeypatch):
    """Thors Råvara-flik visar bara detaljen — där måste ersättarseriens förklaring stå; sidan själv har den
    redan under jämförelsen och visar den inte två gånger."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("CL_TEST_ROOT", ROOT)

    def app():
        import os as _o
        import sys as _s
        _s.path.insert(0, _o.environ["CL_TEST_ROOT"])
        from commodity_leverage import engine as _ce
        from commodity_leverage import ui as _clu
        _clu._detail(_ce.CompanyLeverage("EXST.ST", "Exempel Stål AB", "stal", False,
                                         {"commodity_px": {"ticker": "HRC=F"}}, source="tema"))
        _clu._detail(_ce.CompanyLeverage("EXSK.ST", "Exempel Skog AB", "skog", False,
                                         {"commodity_px": {"ticker": "LBR=F"}}, source="tema"), proxy_note=False)

    at = AppTest.from_function(app, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    assert qc.LEV_PRICE_NOTE["stal"] in html and qc.LEV_PRICE_NOTE["skog"] not in html


def test_the_name_from_the_price_answer_still_has_its_yfinance_field():
    """Namnet i kurssvaret läses ur yfinance:s privata fält (quick_data._chart_name). Ändras det vid en
    uppgradering tappar reserven sin källa i tysthet — det här testet säger till i stället."""
    import inspect

    import yfinance
    from yfinance.scrapers import history
    assert "_history_metadata" in inspect.getsource(history.PriceHistory)
    assert "_price_history" in inspect.getsource(yfinance.base.TickerBase)
    tk = SimpleNamespace(_price_history=SimpleNamespace(_history_metadata={"longName": "Exempel Silver Corp"}))
    assert quick_data._chart_name(tk) == "Exempel Silver Corp"
    assert quick_data._chart_name(SimpleNamespace()) == ""
