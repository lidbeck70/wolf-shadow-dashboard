"""
Arken våg 1, PR 3 — 'Hämta nu' på varje kort, och en hämtning ger förslag i alla ark bolaget finns i.

refresh_ui.fetch_company: EN Börsdata-hämtning (här en stubbad klient som räknar anropen) läggs i sessionens
överlagring under bolagets rader i Rick Rule, Royalty C, Poängmodellen, Tiggre och Durrett/Wolf Asymmetry — bara rader
med samma ins_id, eller utan ins_id och på samma notering. En rad som pekar på ett annat ins_id hoppas över och står i
raden under knappen. Royalty C får EV/EBITDA-medianen, och nattens median döljs aldrig av en hämtning. Royalty C och
Poängmodellen har fått knappen. Inget skrivs i arken och inget hämtas när en sida öppnas.

Påhittade bolag (EXA.ST 'Exempel Guld AB', EXB.TO 'Exempel Silver Inc'), inget nätverk.
"""
import collections
import copy
import os
import re
import sys

import pytest
import streamlit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import commodity_prices  # noqa: E402
import refresh_ui as rui  # noqa: E402
import sheets_refresh as sr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TODAY = "2026-12-18"
SPOT = {"Guld": {"price": 4100.0, "unit": "USD/oz", "asof": "2026-12-17", "ticker": "GC=F"},
        "Silver": {"price": 52.0, "unit": "USD/oz", "asof": "2026-12-17", "ticker": "SI=F"}}


class _Bd:
    """Börsdata utan nät: Exempel Guld AB (EXA.ST, insId 101) i den nordiska listan. Räknar varje anrop."""

    def __init__(self, kpi=(8.0, 10.0, 12.0)):
        self.calls = collections.Counter()
        self.kpi = list(kpi)

    def get_instruments(self, force_refresh=False):
        self.calls["instruments"] += 1
        return [{"insId": 101, "ticker": "EXA", "name": "Exempel Guld AB", "stockPriceCurrency": "SEK",
                 "reportCurrency": "SEK"}]

    def get_global_instruments_list(self):
        self.calls["global"] += 1
        return []

    def resolve_instrument_id(self, form):
        self.calls["resolve"] += 1
        return {"EXA.ST": 101, "EXA": 101}.get(form)

    def get_fundamentals_snapshot_fast(self, ids, scope="nordic"):
        self.calls["snapshot"] += 1
        return {i: {"ev_ebitda": 7.5, "net_debt_ebitda": 0.4, "market_cap": 5000.0, "ev": 5200.0,
                    "net_debt_m": 200.0, "fcf_m": 300.0} for i in ids}

    def get_stockprices(self, ins_id, max_count=5):
        self.calls["prices"] += 1
        return [{"d": TODAY, "c": 42.0}]

    def get_reports(self, ins_id, kind, max_count=1):
        self.calls["reports"] += 1
        if kind == "r12":
            return [{"cashAndEquivalents": 400.0, "netDebt": 100.0, "freeCashFlow": 250.0}]
        return [{"year": 2022, "numberOfShares": 95.0}, {"year": 2025, "numberOfShares": 100.0}]

    def get_kpi_history(self, ins_id, kpi, group, calc):
        self.calls["kpi"] += 1
        return [{"v": v} for v in self.kpi]

    def _get(self, path):
        self.calls["_get"] += 1
        return []


class _BdTwo(_Bd):
    """Som _Bd, plus ett annat bolag i listan: Exempel Zink AB (EXZ, insId 999)."""

    def get_instruments(self, force_refresh=False):
        return super().get_instruments() + [{"insId": 999, "ticker": "EXZ", "name": "Exempel Zink AB",
                                             "stockPriceCurrency": "SEK", "reportCurrency": "SEK"}]

    def resolve_instrument_id(self, form):
        self.calls["resolve"] += 1
        return {"EXA.ST": 101, "EXA": 101, "EXZ": 999}.get(form)


def _stores() -> dict:
    """Exempel Guld AB i tre ark (Rick Rule, Royalty C, Poängmodellen Sprott) och ett annat bolag i Tiggre."""
    return {
        "producers": {"producers": [{"id": "r1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Guld",
                                     "date": "2026-12-01"}],
                      "royalty": [{"id": "y1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "level": 2,
                                   "date": "2026-12-01"}]},
        "scoring": {"sprott": [{"id": "s1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Silver",
                                "date": "2026-12-01", "factors": {}}],
                    "durrett": []},
        "tiggre": {"candidates": [{"id": "c1", "ticker": "EXB.TO", "name": "Exempel Silver Inc", "screen": {},
                                   "downside": -40.0, "factors": {}, "catalysts": []}],
                   "positions": [], "closed": [], "parked": []},
        "insider": {"signals": []},
        "holdings": {"swing": [], "ovtlyr": [], "long": [], "momentum": [], "tiggre": [], "closed": [], "cash": 0},
        "scorecard": {"cards": {}},
        "confidence": {"companies": {}, "commodity_overrides": {}},
    }


@pytest.fixture
def session(monkeypatch):
    """En egen session (en dict) och ingen natt — Gisten läses aldrig."""
    state: dict = {}
    monkeypatch.setattr(streamlit, "session_state", state)
    monkeypatch.setattr(rui, "load_refresh", lambda: {})
    return state


# ═════════════════════════════════════════════════════════════════════════════
#  fetch_company — rena funktioner
# ═════════════════════════════════════════════════════════════════════════════
def test_one_fetch_fills_every_sheet_the_company_is_in(session, monkeypatch):
    """Bolaget i tre ark: ett tickeruppslag, en kurs, en snapshot — och en rad i överlagringen per ark, i arkets egen
    form. Varje rad med råvara får terminspriset för SIN råvara; Royalty C medianen. Arken själva rörs inte."""
    asked = []
    monkeypatch.setattr(commodity_prices, "spot", lambda name: asked.append(name) or SPOT.get(name))
    stores = _stores()
    before = copy.deepcopy(stores)
    api = _Bd()
    own = stores["producers"]["royalty"][0]
    refs = rui.company_refs("royalty", own, stores)
    assert [r["key"] for r in refs] == ["producers:y1", "producers:r1", "scoring:s1"]      # inte EXB.TO
    f = rui.fetch_company("EXA.ST", None, refs, api=api)
    assert f.why == "" and f.skipped == []
    assert api.calls["resolve"] == 1 and api.calls["prices"] == 1 and api.calls["snapshot"] == 1
    assert api.calls["kpi"] == 1                                                           # medianen en gång
    live = rui.live_rows()
    assert set(live) == {"producers:y1", "producers:r1", "scoring:s1"}
    assert live["producers:y1"]["ev_ebitda"] == 7.5 and live["producers:y1"]["ev_ebitda_median"] == 10.0
    assert "commodity_price" not in live["producers:y1"]                                  # Royalty C: ingen råvara
    assert live["producers:r1"]["commodity_price"] == 4100.0 and live["producers:r1"]["commodity_ticker"] == "GC=F"
    assert live["scoring:s1"]["commodity_price"] == 52.0 and live["scoring:s1"]["commodity_ticker"] == "SI=F"
    assert "ev_ebitda_median" not in live["producers:r1"] and "ev_ebitda_median" not in live["scoring:s1"]
    assert live["producers:r1"]["ev_musd"] == round(5200.0 * sr.FX_TO_USD["SEK"], 1)    # Rick Rule: EV till EV/NAV
    assert "ev_musd" not in live["scoring:s1"] and live["scoring:s1"]["cash_musd"] == 38.0
    assert sorted(asked) == ["Guld", "Silver"]
    assert stores == before                                                                # inget skrivs i arken
    assert set(session) == {rui.LIVE_KEY}                                                  # bara överlagringen
    assert rui.reach_text(f, "producers:y1") == "Hämtat för 3 ark: Royalty C, Rick Rule, Poängmodellen (Sprott)."


def test_a_row_pinned_to_another_ins_id_is_skipped_and_named(session):
    """En rad med ett annat ins_id (en medveten rättelse) får aldrig ett annat bolags tal — den står i raden under
    knappen. Samma ins_id på en bar form får raden; en bar form utan ins_id bara med registrets karta."""
    stores = _stores()
    stores["tiggre"]["candidates"].append({"id": "c2", "ticker": "EXA.ST", "name": "Exempel Guld AB", "ins_id": 999})
    stores["scoring"]["durrett"].append({"id": "d1", "ticker": "EXA", "name": "Exempel Guld AB", "ins_id": 101,
                                         "commodity": "Guld", "factors": {}})
    stores["confidence"]["companies"]["EXA"] = {"ticker": "EXA", "name": "Exempel Guld AB"}
    own = stores["producers"]["producers"][0]
    refs = rui.company_refs("rule", own, stores)
    assert {"tiggre:c2", "scoring:d1", "confidence:EXA"} <= {r["key"] for r in refs}
    f = rui.fetch_company("EXA.ST", None, refs, api=_Bd())
    live = rui.live_rows()
    assert "tiggre:c2" not in live and "confidence:EXA" not in live
    assert live["scoring:d1"]["ins_id"] == 101 and live["scoring:d1"]["ticker"] == "EXA"   # samma id, radens form
    text = rui.reach_text(f, "producers:r1")
    assert "Hoppade över Tiggre-arket: raden pekar på ins_id 999, hämtningen på 101 — ett annat bolag." in text
    assert ("Hoppade över Durrett 10-steg och Wolf Asymmetry: raden står på 'EXA', som kan vara ett annat bolag."
            in text)
    # registrets karta säger att 'EXA' är EXA.ST — då får Durrett-raden den också (kartan läses bara när den behövs)
    session.clear()
    read = []
    f = rui.fetch_company("EXA.ST", None, refs, api=_Bd(), sheet_map=lambda: read.append(1) or {"EXA": "EXA.ST"})
    assert "confidence:EXA" in rui.live_rows() and "tiggre:c2" not in rui.live_rows() and read == [1]
    session.clear()
    read.clear()
    rui.fetch_company("EXA.ST", None, rui.company_refs("royalty", stores["producers"]["royalty"][0], _stores()),
                      api=_Bd(), sheet_map=lambda: read.append(1) or {})
    assert read == []                                                    # alla rader på samma ticker: ingen karta


def test_yahoo_and_borsdata_errors_follow_fetch_lives_rule(session, monkeypatch):
    """Börsdata svarar inte: ingen Yahoo, inget lagras, inga lager läses. Börsdata känner inte tickern: Yahoo — och en
    rad med eget Börsdata-id får inte Yahoos tal."""
    from asymmetry import fetch as af
    asked = []
    monkeypatch.setattr(af, "yahoo_row", lambda t, getter=None: asked.append(t) or {
        "ticker": t, "source": "yfinance", "yahoo": "EXB.TO", "yahoo_name": "Exempel Silver Inc", "ins_id": None,
        "price": 3.1, "currency": "CAD", "asof": TODAY, "mcap_musd": 70.0})

    def boom(api, t, ins_id=None):
        raise RuntimeError("429 kvoten slut")
    read = []
    monkeypatch.setattr(sr, "fetch_row", boom)
    f = rui.fetch_company("EXB.TO", None, lambda: read.append(1) or [], api=_Bd())
    assert (f.row, f.why) == (None, "Börsdata svarade inte: 429 kvoten slut")
    assert not asked and not read and rui.live_rows() == {}

    monkeypatch.setattr(sr, "fetch_row", lambda api, t, ins_id=None: None)
    stores = _stores()
    stores["scoring"]["sprott"].append({"id": "s2", "ticker": "EXB.TO", "name": "Exempel Silver Inc", "ins_id": 202})
    refs = rui.company_refs("tiggre", stores["tiggre"]["candidates"][0], stores)
    f = rui.fetch_company("EXB.TO", None, refs, api=_Bd())
    assert f.why == "Börsdata känner inte EXB.TO." and asked == ["EXB.TO"]
    assert set(rui.live_rows()) == {"tiggre:c1"} and rui.live_rows()["tiggre:c1"]["yahoo"] == "EXB.TO"
    assert ("Hoppade över Poängmodellen (Sprott): raden har Börsdata-id 202, men talen kom inte ur Börsdata."
            in rui.reach_text(f, "tiggre:c1"))


def test_the_royalty_median_survives_fetch_now(session, monkeypatch):
    """Nattens 'EV/EBITDA median (10 år)' försvinner inte när du hämtar: Royalty-hämtningen räknar medianen själv, och
    en hämtad rad utan median (ingen historik, eller 'Hämta EV nu') låter nattens stå kvar."""
    night = {"rows": {"producers:y1": {"ticker": "EXA.ST", "asof": "2026-12-17", "ev_ebitda": 9.0,
                                       "ev_ebitda_median": 11.0}}}
    monkeypatch.setattr(rui, "load_refresh", lambda: night)
    stores = _stores()
    own = stores["producers"]["royalty"][0]
    rui.fetch_company("EXA.ST", None, rui.company_refs("royalty", own, stores), api=_Bd(kpi=()))
    row = rui.current_blob()["rows"]["producers:y1"]
    assert row["ev_ebitda"] == 7.5 and row["ev_ebitda_median"] == 11.0 and rui.is_live("producers:y1")
    assert rui.suggestion(rui.current_blob(), "producers", own, "ev_ebitda_median")[:2] == (11.0, "2026-12-17")
    assert rui.suggestion(rui.current_blob(), "producers", own, "ev_ebitda")[:2] == (7.5, TODAY)
    rui.fetch_company("EXA.ST", None, rui.company_refs("royalty", own, stores), api=_Bd())
    assert rui.current_blob()["rows"]["producers:y1"]["ev_ebitda_median"] == 10.0          # färsk median går före
    assert rui.suggestion(rui.current_blob(), "producers", own, "ev_ebitda_median")[:2] == (10.0, TODAY)
    merged = rui.with_live(night, {"producers:y1": {"ev_ebitda": 6.0, "asof": TODAY}})
    assert merged["rows"]["producers:y1"]["ev_ebitda_median"] == 11.0
    assert merged["rows"]["producers:y1"]["ev_ebitda"] == 6.0
    assert night["rows"]["producers:y1"] == {"ticker": "EXA.ST", "asof": "2026-12-17", "ev_ebitda": 9.0,
                                             "ev_ebitda_median": 11.0}                     # natten orörd


def test_fetch_to_session_reaches_the_other_sheets(session, monkeypatch):
    """Durrett/Wolf Asymmetry (asymmetry/fetch.fetch_to_session) går genom fetch_company: bolagets Rick Rule-rad får
    samma hämtning, och meddelandet säger vilka ark. Lagren läses först efter en lyckad hämtning."""
    import storage
    from asymmetry import fetch as af
    from confidence.data.models import CompanyInput
    stores = _stores()
    loaded = []

    def session_load(name, default=None, legacy_file=None):
        loaded.append(name)
        return streamlit.session_state.setdefault(name, copy.deepcopy(stores.get(name, default)))
    monkeypatch.setattr(storage, "session_load", session_load)
    ok, msg = af.fetch_to_session(CompanyInput(ticker="EXA.ST", name="Exempel Guld AB"), api=_Bd())
    assert ok and "tal ur Börsdata" in msg
    assert "Hämtat för 4 ark: Durrett 10-steg och Wolf Asymmetry, Rick Rule, Royalty C, Poängmodellen (Sprott)." in msg
    assert {"confidence:EXA.ST", "producers:r1", "producers:y1", "scoring:s1"} == set(rui.live_rows())
    assert rui.reach_note("confidence:EXA.ST").startswith("Hämtat för 4 ark:")
    assert set(loaded) == {"producers", "scoring", "tiggre", "confidence"}                 # aldrig registret/innehaven
    assert {k: streamlit.session_state[k] for k in loaded} == {k: _stores()[k] for k in loaded}


def test_a_pinned_fetch_reaches_a_row_without_ins_id_only_if_its_ticker_is_the_same_company(session):
    """Kortet är fäst vid ins_id 999 (en medveten rättelse) men står på EXA.ST, som Börsdata löser till 101: raderna
    utan ins_id på EXA.ST får inte 999:s tal (natten ger dem 101:s) och står i raden under knappen. Fäst vid 101 får
    de talen. En uppslagning per tickerform."""
    stores = _stores()
    rule = stores["producers"]["producers"][0]
    rule["ins_id"] = 999
    api = _BdTwo()
    f = rui.fetch_company("EXA.ST", 999, rui.company_refs("rule", rule, stores), api=api)
    live = rui.live_rows()
    assert set(live) == {"producers:r1"} and live["producers:r1"]["bd_name"] == "Exempel Zink AB"
    text = rui.reach_text(f, "producers:r1")
    assert ("Hoppade över Royalty C: raden saknar ins_id, och 'EXA.ST' är ins_id 101 i Börsdata — hämtningen följde "
            "kortets ins_id 999.") in text
    assert "Hoppade över Poängmodellen (Sprott): raden saknar ins_id" in text
    assert api.calls["resolve"] == 1 and api.calls["kpi"] == 0
    session.clear()
    rule["ins_id"] = 101
    api = _BdTwo()
    f = rui.fetch_company("EXA.ST", 101, rui.company_refs("rule", rule, stores), api=api)
    assert set(rui.live_rows()) == {"producers:r1", "producers:y1", "scoring:s1"} and f.skipped == []
    assert api.calls["resolve"] == 1


def test_the_night_median_of_another_company_is_never_kept(session, monkeypatch):
    """Nattens median bärs bara över en hämtad rad för samma bolag: annat ins_id, eller (utan ins_id) en annan ticker
    än den hämtade raden — kortets ticker har bytts sedan natten — och nattens median visas inte."""
    night = {"rows": {"producers:y1": {"ticker": "EXZ", "ins_id": 999, "asof": "2026-12-17",
                                       "ev_ebitda_median": 25.0}}}
    monkeypatch.setattr(rui, "load_refresh", lambda: night)
    stores = _stores()
    own = stores["producers"]["royalty"][0]
    rui.fetch_company("EXA.ST", None, rui.company_refs("royalty", own, stores), api=_Bd(kpi=()))
    row = rui.current_blob()["rows"]["producers:y1"]
    assert row["ev_ebitda"] == 7.5 and row["ev_ebitda_median"] is None and "ev_ebitda_median_asof" not in row
    assert rui.suggestion(rui.current_blob(), "producers", own, "ev_ebitda_median") is None
    night["rows"]["producers:y1"].pop("ins_id")
    assert rui.current_blob()["rows"]["producers:y1"]["ev_ebitda_median"] is None
    night["rows"]["producers:y1"]["ticker"] = "EXA.ST"
    assert rui.current_blob()["rows"]["producers:y1"]["ev_ebitda_median"] == 25.0


def test_the_cards_own_row_gets_the_numbers_even_when_the_other_sheets_cannot_be_read(session, monkeypatch):
    """company_refs ger inget (katalogen gick inte att läsa): kortets egen rad får ändå talen, som med fetch_live —
    med terminspriset för kortets råvara. Durrett/Wolf Asymmetry likaså."""
    import borsdata_api
    from asymmetry import fetch as af
    from confidence.data.models import CompanyInput
    monkeypatch.setattr(commodity_prices, "spot", lambda name: SPOT.get(name))
    api = _Bd()
    monkeypatch.setattr(borsdata_api, "BorsdataAPI", lambda *a, **k: api)

    def broken(key, row):
        raise ImportError("review.catalog")
    monkeypatch.setattr(rui, "_ref", broken)
    row = _stores()["producers"]["producers"][0]
    assert rui.company_refs("rule", row) == []
    rui._company_click("producers", row, None, lambda: rui.company_refs("rule", row), "Guld")
    live = rui.live_rows()
    assert set(live) == {"producers:r1"} and live["producers:r1"]["ev_ebitda"] == 7.5
    assert live["producers:r1"]["commodity_price"] == 4100.0 and api.calls["resolve"] == 1
    assert rui.MSG_KEY not in session and rui.reach_note("producers:r1") == ""
    ok, msg = af.fetch_to_session(CompanyInput(ticker="EXA.ST", name="Exempel Guld AB"), api=_Bd(), refs=[])
    assert ok and "tal ur Börsdata" in msg and rui.live_rows()["confidence:EXA.ST"]["ev_ebitda"] == 7.5


def test_a_sheet_whose_store_could_not_be_read_is_named(session, monkeypatch):
    """Ett lager som inte gick att läsa i sessionen (storage.load_failed): raden under knappen säger att det arket
    inte kontrollerades — i stället för att tiga."""
    import storage
    monkeypatch.setattr(storage, "load_failed", lambda name: "HTTP 503" if name == "tiggre" else None)
    stores = _stores()
    own = stores["producers"]["royalty"][0]
    f = rui.fetch_company("EXA.ST", None, lambda: rui.company_refs("royalty", own, stores), api=_Bd())
    assert f.unread == ("Tiggre-arket",)
    assert rui.reach_text(f, "producers:y1") == ("Hämtat för 3 ark: Royalty C, Rick Rule, Poängmodellen (Sprott). "
                                                 "Kunde inte läsa Tiggre-arket — inte kontrollerat.")


def test_one_futures_price_per_future_even_when_sheets_spell_the_commodity_differently(session, monkeypatch):
    """'Guld' (Rick Rule) och Durrett-arkets 'gold' (rotation_key 'guld') delar terminen GC=F: ett prisanrop."""
    asked = []
    monkeypatch.setattr(commodity_prices, "spot", lambda name: asked.append(name) or SPOT.get(name))
    stores = _stores()
    stores["confidence"]["companies"]["EXA.ST"] = {"ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "gold"}
    own = stores["producers"]["producers"][0]
    rui.fetch_company("EXA.ST", None, rui.company_refs("rule", own, stores), api=_Bd())
    live = rui.live_rows()
    assert sorted(asked) == ["Guld", "Silver"]
    assert live["producers:r1"]["commodity_ticker"] == live["confidence:EXA.ST"]["commodity_ticker"] == "GC=F"
    assert live["confidence:EXA.ST"]["commodity_price"] == 4100.0


def test_a_later_single_row_fetch_clears_the_cards_reach_note(session):
    """'Hämta EV nu' (fetch_live) efter en hämtning som nådde flera ark: raden om de andra arken gäller inte längre."""
    stores = _stores()
    own = stores["producers"]["producers"][0]
    f = rui.fetch_company("EXA.ST", None, rui.company_refs("rule", own, stores), api=_Bd())
    rui.set_reach("producers:r1", f)
    assert rui.reach_note("producers:r1").startswith("Hämtat för 3 ark:")
    rui.fetch_live("producers", own, api=_Bd(), yahoo=False)
    assert rui.reach_note("producers:r1") == ""


# ═════════════════════════════════════════════════════════════════════════════
#  Arksidorna (AppTest): knapparna, inget på sidöppning, inget i arken
# ═════════════════════════════════════════════════════════════════════════════
@pytest.fixture
def page(monkeypatch):
    """Arksidan med fejkad lagring, sifferuppdatering och Börsdata (en delad klient som räknar anropen)."""
    import borsdata_api
    import gist_storage
    import judgment_hints as jh
    import lukacs_ui
    import screens_ui
    import storage

    stores = _stores()
    api = _Bd()
    blob: dict = {}
    monkeypatch.setattr(storage, "session_load", lambda name, default=None, legacy_file=None:
                        streamlit.session_state.setdefault(name, copy.deepcopy(stores.get(name, default))))
    monkeypatch.setattr(storage, "load_error", lambda name: None)
    monkeypatch.setattr(storage, "is_dirty", lambda name: False)
    monkeypatch.setattr(storage, "last_saved", lambda name: None)
    monkeypatch.setattr(rui, "load_refresh", lambda: blob)
    monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
    monkeypatch.setattr(gist_storage, "load_blob", lambda *a, **k: None)
    monkeypatch.setattr(jh, "gather_for", lambda t: {})
    monkeypatch.setattr(lukacs_ui, "_live_fx", lambda ccy: None)
    monkeypatch.setattr(borsdata_api, "BorsdataAPI", lambda *a, **k: api)
    monkeypatch.setattr(commodity_prices, "spot", lambda name: SPOT.get(name))
    monkeypatch.setenv("PR3_ROOT", ROOT)

    def run(which: str, state: dict = None):
        from streamlit.testing.v1 import AppTest
        monkeypatch.setenv("PR3_PAGE", which)

        def app():
            import os as _o
            import sys as _s
            _s.path.insert(0, _o.environ["PR3_ROOT"])
            if _o.environ["PR3_PAGE"] == "scoring":
                import scoring
                scoring.render_scoring_page()
            else:
                import producers
                producers.render_producers_page(sheet=_o.environ["PR3_PAGE"])

        at = AppTest.from_function(app, default_timeout=90)
        for k, v in (state or {}).items():
            at.session_state[k] = v
        at.run()
        assert not at.exception, (which, at.exception)
        return at
    run.api = api
    run.stores = stores
    run.blob = blob
    return run


def _card(at, ticker: str = "EXA.ST"):
    cards = [e for e in at.expander if e.label.startswith(ticker)]
    assert cards, [e.label for e in at.expander]
    return cards[0]


def _count_line(card) -> str:
    first = card.markdown[0].value
    assert re.search(r"\d+/\d+ fält ifyllda", first), first
    return first


def _buttons(at) -> set:
    return {b.key for b in at.button}


def test_royalty_card_has_fetch_now_and_nothing_is_fetched_on_open(page):
    at = page("Royalty C")
    assert "ro_live_y1" in _buttons(at)
    _count_line(_card(at))                                               # raden först i kortet står kvar
    assert not page.api.calls and rui.LIVE_KEY not in at.session_state and rui.REACH_KEY not in at.session_state
    assert at.session_state["producers"] == _stores()["producers"]


def test_scoring_cards_have_fetch_now_and_nothing_is_fetched_on_open(page):
    import scoring
    at = page("scoring")
    assert "sc_live_s1" in _buttons(at)
    _count_line(_card(at))
    page.stores["scoring"]["durrett"].append({"id": "d1", "ticker": "EXB.TO", "name": "Exempel Silver Inc",
                                              "commodity": "Silver", "date": "2026-12-01", "factors": {}})
    at = page("scoring", {scoring.WHICH_KEY: scoring.WHICH[1]})
    assert "sc_live_d1" in _buttons(at)
    _count_line(_card(at, "EXB.TO"))
    assert not page.api.calls and rui.LIVE_KEY not in at.session_state


def test_royalty_fetch_now_gives_suggestions_in_every_sheet_and_keeps_the_night_median(page):
    """Hämta nu på Royalty C: EV/EBITDA nu ur hämtningen, nattens median kvar när historiken saknas, och Rick Rule-
    och Poängmodellkorten får samma hämtning. Raden under knappen säger vilka ark. Inget skrivs i arken."""
    page.api.kpi = []
    page.blob.update({"rows": {"producers:y1": {"ticker": "EXA.ST", "asof": "2026-12-17", "ev_ebitda": 9.0,
                                                "ev_ebitda_median": 11.0, "bd_name": "Exempel Guld AB"}}})
    at = page("Royalty C")
    assert "🤖 Börsdata 2026-12-17: EV/EBITDA median (10 år) 11.0" in " ".join(m.value for m in at.markdown)
    at.button(key="ro_live_y1").click().run()
    assert not at.exception, at.exception
    assert page.api.calls["resolve"] == 1 and page.api.calls["prices"] == 1
    md = " ".join(m.value for m in at.markdown)
    assert f"🤖 Börsdata {TODAY} (hämtat nu): EV/EBITDA nu 7.5" in md
    assert "🤖 Börsdata 2026-12-17: EV/EBITDA median (10 år) 11.0" in md      # nattens median kvar, nattens datum
    assert "(hämtat nu): EV/EBITDA median" not in md
    cap = " ".join(c.value for c in at.caption)
    assert f"🤖 Hämtat nu ur Börsdata {TODAY}: Exempel Guld AB (EXA), kurs 42 SEK." in cap
    assert "Hämtat för 3 ark: Royalty C, Rick Rule, Poängmodellen (Sprott)." in cap
    _count_line(_card(at))
    assert set(at.session_state[rui.LIVE_KEY]) == {"producers:y1", "producers:r1", "scoring:s1"}
    assert at.session_state["producers"] == _stores()["producers"]                         # hämta skriver inget
    assert at.session_state["scoring"] == _stores()["scoring"]


def test_rick_rule_fetch_now_reaches_royalty_and_scoring(page):
    """Rick Rule skickar bolagets rader: samma klick ger Royalty C:s och Poängmodellens kort förslagen."""
    at = page("Rick Rule")
    at.button(key="pr_live_r1").click().run()
    assert not at.exception, at.exception
    assert page.api.calls["resolve"] == 1
    live = at.session_state[rui.LIVE_KEY]
    assert set(live) == {"producers:r1", "producers:y1", "scoring:s1"}
    assert live["producers:y1"]["ev_ebitda_median"] == 10.0 and live["producers:r1"]["commodity_price"] == 4100.0
    assert "Hämtat för 3 ark: Rick Rule, Royalty C, Poängmodellen (Sprott)." in " ".join(c.value for c in at.caption)
    assert at.session_state["producers"] == _stores()["producers"]                         # hämta skriver inget
