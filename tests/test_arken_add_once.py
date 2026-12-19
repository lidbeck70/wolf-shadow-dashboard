"""
Arken våg 1, PR 5b — lägg in bolaget en gång, där du står.

Låser: att öppna ett ark, Thor eller Håven skriver ingenting; '➕ Lägg in <TICKER> här' (qf_add_<ark>) syns när
bolaget i fokus saknas — även i tomma ark och ark med ett bolag — och aldrig när det står där på en bar eller
suffixad form; Royalty C får nivå 2 (standard) från knappen, Thor och Håven, sagt rakt ut; 🧭 Durrett lägger in först
när du valt Typ; Insider tar skanningens kluster; Poängmodellen lägger i den valda modellens lista; Thor säger
fortfarande "finns inte i något ark än" och lägger in utan dubblett; "🔄 Hämta nya (N)" syns bara när N > 0, tar
högst 25 per tryck och skriver bara sessionens överlagring — ingen arkrad, ingen sparning. Påhittade bolag, inget
nätverk (Börsdata är en attrapp).
"""
import copy
import os
import sys

import pytest
import streamlit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import insider    # noqa: E402
import producers  # noqa: E402
import scoring    # noqa: E402
import storage    # noqa: E402
from review import focus  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEVEL_NOTE = "Nivå 2 (standard) — ändra på kortet."
CLUSTER = {"ticker": "EXA.ST", "name": "Exempel Guld AB", "found": "2026-12-05", "insiders": 3,
           "role": insider.ROLE_TOP, "amount": 820.0, "aterkommande": True, "cluster_avg": 41.5, "price_now": 43.0,
           "gate": "", "trigger": "", "ins_id": 5151,
           "auto": {"first_buy": "2026-12-01", "last_buy": "2026-12-04", "gate_checks": []}}


def _stores() -> dict:
    return {"producers": {"producers": [], "royalty": []}, "scoring": {"sprott": [], "durrett": []},
            "insider": {"signals": []}, "tiggre": {"candidates": [], "positions": [], "closed": [], "parked": []},
            "holdings": {"swing": [], "ovtlyr": [], "long": [], "momentum": [], "tiggre": [], "closed": [], "cash": 0},
            "confidence": {"companies": {}, "commodity_overrides": {}}}


class _Api:
    """Börsdata-attrappen: ingen klient, inget nät."""

    def get_instruments(self):
        return []


@pytest.fixture
def env(monkeypatch):
    """Arken ur en fejkad lagring. env.writes = varje försök att spara, env.fetched = varje Börsdata-uppslag (attrapp),
    env.yahoo = varje Yahoo-försök. env.key(True) ger en Börsdata-nyckel, env.unknown = tickrar Börsdata inte känner."""
    import types

    import borsdata_api
    import gist_storage
    import positions
    import refresh_ui
    import screens_ui
    import sheets_refresh
    from asymmetry import fetch as af

    e = types.SimpleNamespace(stores=_stores(), writes=[], fetched=[], yahoo=[], unknown=set(), screens={},
                              night={}, failed={})
    monkeypatch.setattr(storage, "session_load", lambda name, default=None, legacy_file=None:
                        streamlit.session_state.setdefault(name, copy.deepcopy(e.stores.get(name, default))))
    monkeypatch.setattr(storage, "load_error", lambda name: None)
    monkeypatch.setattr(storage, "load_failed", lambda name: e.failed.get(name))
    monkeypatch.setattr(storage, "is_dirty", lambda name: False)
    monkeypatch.setattr(storage, "last_saved", lambda name: None)
    monkeypatch.setattr(storage, "save_session", lambda name: e.writes.append(("save_session", name)))
    monkeypatch.setattr(storage, "save_json", lambda name, *a, **k: e.writes.append(("save_json", name)))
    monkeypatch.setattr(gist_storage, "save_blob", lambda name, data: e.writes.append(("save_blob", name)))
    monkeypatch.setattr(gist_storage, "load_blob", lambda *a, **k: None)
    monkeypatch.setattr(refresh_ui, "load_refresh", lambda: {"generated": "2026-12-18T05:00:00Z", "rows": e.night})
    monkeypatch.setattr(screens_ui, "load_screens", lambda: e.screens)
    monkeypatch.setattr(positions, "open_positions", lambda strategy=None, bucket=None: [])
    monkeypatch.setattr(insider, "_load_auto_scan", lambda: {})
    monkeypatch.setattr(borsdata_api, "_resolve_api_key", lambda: "")
    monkeypatch.setattr(borsdata_api, "BorsdataAPI", lambda *a, **k: _Api())

    def bd_row(ticker, ins_id=None, api=None):
        e.fetched.append(ticker)
        if ticker in e.unknown:
            return None, ""
        return {"ticker": ticker, "ins_id": None, "name": "", "price": 43.0, "currency": "SEK"}, ""
    monkeypatch.setattr(refresh_ui, "borsdata_row", bd_row)
    monkeypatch.setattr(af, "yahoo_row", lambda t, *a, **k: e.yahoo.append(t))
    monkeypatch.setattr(af, "fetch_to_session", lambda c: (e.fetched.append(c.ticker) or True, "Talen hämtade."))
    monkeypatch.setattr(sheets_refresh, "ev_ebitda_median", lambda api, iid: None)
    monkeypatch.setattr(sheets_refresh, "resolve", lambda api, form: None)
    monkeypatch.setenv("ADD_TEST_ROOT", ROOT)
    e.key = lambda on: monkeypatch.setattr(borsdata_api, "_resolve_api_key", lambda: "attrapp" if on else "")

    def page(module: str, fn: str, *args, state: dict = None):
        from streamlit.testing.v1 import AppTest
        monkeypatch.setenv("ADD_MOD", module)
        monkeypatch.setenv("ADD_FN", fn)

        def app(*a):
            import importlib
            import os as _o
            import sys as _s
            _s.path.insert(0, _o.environ["ADD_TEST_ROOT"])
            getattr(importlib.import_module(_o.environ["ADD_MOD"]), _o.environ["ADD_FN"])(*a)

        at = AppTest.from_function(app, args=args, default_timeout=120)
        for k, v in (state or {}).items():
            at.session_state[k] = v
        at.run()
        assert not at.exception, (module, at.exception)
        return at

    def thor(ticker: str, strategy: str):
        from streamlit.testing.v1 import AppTest

        def app(t, s):
            import copy as _c
            import os as _o
            import sys as _s
            _s.path.insert(0, _o.environ["ADD_TEST_ROOT"])
            import review_link
            import storage as _st
            import streamlit as _sl
            from thor import arken
            from thor import dossier
            from thor import ui as tui
            stores = {n: _st.session_load(n, _c.deepcopy(review_link.STORE_DEFAULTS[n]))
                      for n in ("producers", "scoring", "tiggre", "insider")}
            ident = dossier.identify(t)
            arken.render(_sl, {}, ident, dossier.sheets_for(ident.yf, stores), [], tui.SHEET_LINK, tui._jump,
                         strategy=s)

        at = AppTest.from_function(app, args=(ticker, strategy), default_timeout=120)
        at.run()
        assert not at.exception, at.exception
        return at

    e.page, e.thor = page, thor
    return e


def _keys(at) -> set:
    return {b.key for b in at.button}


def _text(at) -> str:
    return " ".join([c.value for c in at.caption] + [m.value for m in at.markdown] + [s.value for s in at.success])


def _click(at, key: str):
    at.button(key=key).click().run()
    assert not at.exception, at.exception


FOCUS = {focus.FOCUS: "EXA.ST"}


# ── Att öppna skriver ingenting ──────────────────────────────────────────────
PAGES = [("producers", "render_producers_page", (producers.SHEET_RULE,), "rule"),
         ("producers", "render_producers_page", (producers.SHEET_ROYALTY,), "royalty"),
         ("scoring", "render_scoring_page", (), scoring.SPROTT),
         ("tiggre", "render_tiggre_page", (), "tiggre"),
         ("insider", "render_insider_page", (), "insider"),
         ("engines.durrett.ui", "render_durrett_page", (), "durrett10")]


@pytest.mark.parametrize("module,fn,args,sheet", PAGES)
def test_opening_an_empty_sheet_with_a_focus_offers_the_add_and_writes_nothing(env, module, fn, args, sheet):
    env.key(True)
    at = env.page(module, fn, *args, state=FOCUS)
    assert f"qf_add_{sheet}" in _keys(at)                                       # även i ett tomt ark
    assert at.button(key=f"qf_add_{sheet}").label == "➕ Lägg in EXA.ST här"
    assert at.session_state[storage_name(sheet)] == _stores()[storage_name(sheet)]
    assert not env.writes and not env.fetched                                   # ingen rad, ingen sparning, inget nät


def storage_name(sheet: str) -> str:
    from review import catalog as cat
    from review import quickadd as qa
    return cat.SHEETS[qa.CATALOG.get(sheet, sheet)].store


def test_no_focus_no_add_button(env):
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE)
    assert not any(k.startswith("qf_add_") for k in _keys(at))


# ── Ingen dubblett ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("row,foc", [("EXA.ST", "EXA.ST"), ("EXA", "EXA.ST"), ("EXA.ST", "EXA"),
                                     ("exa.st", "EXA.ST")])
def test_the_add_button_is_hidden_when_the_row_exists_in_any_form(env, row, foc):
    env.stores["producers"]["producers"] = [{"id": "r1", "ticker": row, "name": "Exempel Guld AB",
                                             "commodity": "Guld", "date": "2026-12-01"}]
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE, state={focus.FOCUS: foc})
    assert "qf_add_rule" not in _keys(at)
    assert at.session_state["producers"]["producers"] == env.stores["producers"]["producers"]


def test_a_bare_row_for_a_foreign_listing_says_why_and_adds_nothing(env):
    env.stores["producers"]["producers"] = [{"id": "r1", "ticker": "EXB", "name": "Exempel Silver Corp",
                                             "commodity": "", "date": "2026-12-01"}]
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE, state={focus.FOCUS: "EXB.TO"})
    assert "qf_add_rule" not in _keys(at)
    assert "raden 'EXB' i arket kan vara samma bolag" in _text(at)
    from review import quickadd as qa
    stores = {"producers": env.stores["producers"]}
    assert qa.place("rule", "EXB.TO", stores)[0] == qa.MAYBE                     # åt båda hållen
    assert qa.place("rule", "EXB", {"producers": {"producers": [{"ticker": "EXB.TO"}]}})[0] == qa.MAYBE
    assert qa.place("rule", "EXA.ST", {"producers": {"producers": [{"ticker": "EXA"}]}})[0] == qa.MAYBE
    assert qa.place("rule", "EXA.ST", {"producers": {"producers": [{"ticker": "EXA"}]}},
                    sheet_map={"EXA": "EXA.ST"})[0] == qa.HERE                  # registrets karta avgör
    assert qa.place("rule", "EXD.ST", stores) == (qa.MISSING, "")


def test_a_sheet_that_could_not_be_read_gets_no_add(env):
    env.failed["producers"] = "Gisten svarade inte"
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE, state=FOCUS)
    assert "qf_add_rule" not in _keys(at) and "kunde inte läsas i den här sessionen" in _text(at)


# ── Klicket ──────────────────────────────────────────────────────────────────
def test_royalty_one_tap_gets_level_2_keeps_the_focus_and_saves_nothing(env):
    env.stores["producers"]["royalty"] = [{"id": "o1", "ticker": "EXR.TO", "name": "Exempel Royalty Corp",
                                           "level": 1, "date": "2026-12-01"}]                     # ett bolag i arket
    at = env.page("producers", "render_producers_page", producers.SHEET_ROYALTY, state=FOCUS)
    assert LEVEL_NOTE in _text(at)                                              # före klicket
    _click(at, "qf_add_royalty")
    new = at.session_state["producers"]["royalty"][-1]
    assert new["ticker"] == "EXA.ST" and new["level"] == producers.HAVEN_LEVEL == 2
    assert len(at.session_state["producers"]["royalty"]) == 2
    msg = " ".join(s.value for s in at.success)
    assert "EXA.ST ligger i Royalty C (i sessionen — 💾 sparar)." in msg and LEVEL_NOTE in msg
    assert "Inga tal hämtade: ingen Börsdata-nyckel." in msg and not env.fetched           # utan nyckel: inget anrop
    assert at.session_state[focus.FOCUS] == "EXA.ST" and "qf_add_royalty" not in _keys(at)
    assert not env.writes
    at.run()                                                                    # kvittot visas en gång
    assert "ligger i Royalty C" not in " ".join(s.value for s in at.success)


def test_one_tap_fetches_the_numbers_as_a_suggestion_with_a_key(env):
    import refresh_ui
    env.key(True)
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE, state=FOCUS)
    _click(at, "qf_add_rule")
    new = at.session_state["producers"]["producers"][-1]
    assert new["commodity"] == "" and "price" not in new                        # råvaran gissas inte, raden orörd
    assert env.fetched == ["EXA.ST"]
    assert f"producers:{new['id']}" in at.session_state[refresh_ui.LIVE_KEY]    # bara sessionens överlagring
    assert "Råvaran väljer du på kortet" in " ".join(s.value for s in at.success)
    assert not env.writes


def test_poangmodellen_adds_to_the_active_models_list(env):
    at = env.page("scoring", "render_scoring_page", state={**FOCUS, scoring.WHICH_KEY: scoring.WHICH[1]})
    _click(at, f"qf_add_{scoring.DURRETT}")
    data = at.session_state["scoring"]
    assert data[scoring.SPROTT] == [] and [r["ticker"] for r in data[scoring.DURRETT]] == ["EXA.ST"]
    assert data[scoring.DURRETT][0]["factors"] == {} and not env.writes


def test_insider_one_tap_takes_the_scan_cluster(env, monkeypatch):
    monkeypatch.setattr(insider, "_load_auto_scan", lambda: {"generated": "2026-12-05T08:00:00Z",
                                                             "clusters": [CLUSTER]})
    at = env.page("insider", "render_insider_page", state=FOCUS)
    _click(at, "qf_add_insider")
    new = at.session_state["insider"]["signals"][-1]
    assert new["ticker"] == "EXA.ST" and (new["insiders"], new["role"], new["amount"]) == (3, insider.ROLE_TOP, 820.0)
    assert new["comment"].startswith("Auto-skanning") and new["gate"] == insider.GATE_BLANK
    assert "skanningens tal, grind och trigger" in " ".join(s.value for s in at.success)
    assert not env.writes


def test_durrett_focus_add_needs_your_typ(env):
    from engines.durrett import ui as dui
    at = env.page("engines.durrett.ui", "render_durrett_page", state=FOCUS)
    _click(at, "qf_add_durrett10")
    assert at.session_state["confidence"]["companies"] == {}                    # trycket öppnar bara Typ-raden
    assert at.selectbox(key="qf_type_durrett10").value is None
    assert at.button(key="qf_go_durrett10").disabled
    _click(at, "qf_cancel_durrett10")
    assert "qf_go_durrett10" not in _keys(at) and at.session_state["confidence"]["companies"] == {}
    _click(at, "qf_add_durrett10")
    at.selectbox(key="qf_type_durrett10").select("Explorer").run()
    _click(at, "qf_go_durrett10")
    c = at.session_state["confidence"]["companies"]["EXA.ST"]
    assert (c["stage"], c["maturity"]) == dui._TYPE_PRESET["Explorer"] and c["commodity"] == ""
    assert "Typ: Explorer (ditt val)." in " ".join(s.value for s in at.success)
    assert "qf_add_durrett10" not in _keys(at) and not env.writes


# ── Thor ─────────────────────────────────────────────────────────────────────
def test_thor_still_says_not_in_any_sheet_and_adds_royalty_with_level_2(env):
    at = env.thor("EXA.ST", "rule")
    assert "finns inte i något ark än" in _text(at)
    assert {"thor_add_rule", "thor_add_royalty"} <= _keys(at)
    assert at.button(key="thor_add_royalty").label == "➕ Lägg in i Royalty C"
    assert f"Royalty C: {LEVEL_NOTE}" in _text(at)
    assert at.session_state["producers"] == _stores()["producers"] and not env.writes      # att öppna skriver inget
    _click(at, "thor_add_royalty")
    new = at.session_state["producers"]["royalty"][-1]
    assert new["ticker"] == "EXA.ST" and new["level"] == 2 and at.session_state["producers"]["producers"] == []
    assert at.session_state["nav_goto"] == "review/royalty-c" and at.session_state[focus.FOCUS] == "EXA.ST"
    from review import quickadd as qa
    assert LEVEL_NOTE in at.session_state[qa.RECEIPT]["royalty"]                # kvittot väntar i arket
    assert "thor_add_royalty" not in _keys(at) and "thor_add_rule" in _keys(at)             # ingen dubblett
    assert not env.writes


def test_thor_add_opens_poangmodellen_on_the_model(env):
    at = env.thor("EXA.ST", "durrett")
    assert {"thor_add_durrett", "thor_add_sprott"} <= _keys(at)
    _click(at, "thor_add_durrett")
    assert at.session_state["scoring"][scoring.DURRETT][-1]["ticker"] == "EXA.ST"
    assert at.session_state[scoring.WHICH_KEY] == scoring.WHICH_FOR[scoring.DURRETT]
    assert at.session_state["nav_goto"] == "review/poangmodell"


def test_thor_offers_no_add_where_a_bare_or_suffixed_form_stands(env):
    env.stores["producers"]["producers"] = [{"id": "r1", "ticker": "EXB", "name": "Exempel Silver Corp",
                                             "commodity": "", "date": "2026-12-01"}]
    env.stores["producers"]["royalty"] = [{"id": "o1", "ticker": "EXA", "name": "Exempel Guld AB", "level": 2,
                                           "date": "2026-12-01"}]
    at = env.thor("EXB.TO", "rule")
    assert "thor_add_rule" not in _keys(at) and "thor_add_royalty" in _keys(at)
    assert "raden 'EXB' i Rick Rule kan vara samma bolag" in _text(at)
    at = env.thor("EXA.ST", "rule")
    assert "thor_add_royalty" not in _keys(at) and "thor_add_rule" in _keys(at)
    assert not env.writes


def test_thor_says_why_when_the_sheet_has_the_listing_on_another_exchange(env):
    env.stores["producers"]["producers"] = [{"id": "r1", "ticker": "EXA.ST", "name": "Exempel Guld AB",
                                             "commodity": "", "date": "2026-12-01"}]
    at = env.thor("EXA.OL", "rule")
    assert "thor_add_rule" not in _keys(at) and "thor_add_royalty" in _keys(at)
    assert "Rick Rule har raden 'EXA.ST', som räknas som samma notering som EXA.OL" in _text(at)
    assert at.session_state["producers"]["producers"] == env.stores["producers"]["producers"] and not env.writes


def test_thor_without_a_strategy_sheet_has_no_add(env):
    at = env.thor("EXA.ST", "")
    assert "finns inte i något ark än" in _text(at)
    assert not any(k.startswith("thor_add_") for k in _keys(at))


# ── Håven: Lägg in markerade ─────────────────────────────────────────────────
def _hits(*tickers) -> list:
    return [{"ticker": t, "name": f"Exempel {i}", "mcap_musd": 100.0 + i, "universe": "nordic", "m": {}}
            for i, t in enumerate(tickers)]


def test_haven_marked_adds_royalty_with_level_2_skips_what_stands_and_fetches(env):
    env.key(True)
    env.screens = {"generated": "2026-12-18T05:00:00Z",
                   "screens": {"royalty": {"label": "Royalty", "rows": _hits("EXA.ST", "EXB.TO", "EXC.ST")}}}
    env.stores["producers"]["royalty"] = [{"id": "o1", "ticker": "EXB", "name": "Exempel Silver Corp", "level": 3,
                                           "date": "2026-12-01"}]
    at = env.page("producers", "render_producers_page", producers.SHEET_ROYALTY)
    assert at.button(key="scr_addsel_pr_royalty").disabled and not env.fetched and not env.writes
    assert "Royalty C: nivå 2 (standard) — ändra på kortet." in _text(at)
    for t in ("EXA.ST", "EXB.TO", "EXC.ST"):
        at.checkbox(key=f"scr_pick_pr_royalty_{t}").check().run()
    assert at.button(key="scr_addsel_pr_royalty").label == "➕ Lägg in markerade (3)"
    _click(at, "scr_addsel_pr_royalty")
    rows = at.session_state["producers"]["royalty"]
    assert sorted(r["ticker"] for r in rows) == ["EXA.ST", "EXB", "EXC.ST"]     # EXB.TO: 'EXB' kan vara bolaget
    assert rows[0]["level"] == 3 and all(r["level"] == 2 for r in rows[1:])     # din nivå står kvar
    msg = " ".join(s.value for s in at.success)
    assert "2 bolag inlagda i Royalty C" in msg and "nivå 2 (standard)" in msg and "EXB.TO (står som 'EXB')" in msg
    assert sorted(env.fetched) == ["EXA.ST", "EXC.ST"] and "Börsdatas tal hämtade för 2 bolag" in msg
    assert not env.yahoo and not env.writes                                     # bara Börsdata, inget sparat


def test_haven_marked_keeps_the_sheets_default_and_without_a_key_fetches_nothing(env):
    env.screens = {"generated": "2026-12-18T05:00:00Z",
                   "screens": {"rule": {"label": "Rick Rule", "rows": _hits("EXA.ST", "EXD.ST")}}}
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE)
    at.checkbox(key="scr_pick_pr_producers_EXD.ST").check().run()
    _click(at, "scr_addsel_pr_producers")
    rows = at.session_state["producers"]["producers"]
    assert [r["ticker"] for r in rows] == ["EXD.ST"] and rows[0]["commodity"] == ""          # Håvens standard
    assert "scr_add_pr_producers_EXA.ST" in _keys(at)                           # en i taget finns kvar
    msg = " ".join(s.value for s in at.success)
    assert "ingen Börsdata-nyckel" in msg and "tryck Hämta nya igen" not in msg     # ett nytt tryck hjälper inte
    assert not env.fetched and not env.writes


# ── Hämta nya (N) ────────────────────────────────────────────────────────────
def _rule_rows(n: int) -> list:
    return [{"id": f"r{i:02d}", "ticker": f"EX{i:02d}.ST", "name": f"Exempel {i}", "commodity": "",
             "date": "2026-12-01"} for i in range(1, n + 1)]


def test_hamta_nya_is_hidden_when_every_row_has_the_nightly_numbers(env):
    env.key(True)
    env.stores["producers"]["producers"] = _rule_rows(2)
    env.night = {f"producers:r{i:02d}": {"price": 1.0} for i in (1, 2)}
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE)
    assert "rf_new_rule" not in _keys(at)
    env.night = {"producers:r01": {"price": 1.0}}
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE)
    assert at.button(key="rf_new_rule").label == "🔄 Hämta nya (1)" and not env.fetched


def test_hamta_nya_is_hidden_without_a_nightly_run_to_compare_with(env, monkeypatch):
    import refresh_ui
    env.key(True)
    env.stores["producers"]["producers"] = _rule_rows(2)
    monkeypatch.setattr(refresh_ui, "load_refresh", lambda: {})                # filen saknas eller gick inte att läsa
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE)
    assert "rf_new_rule" not in _keys(at) and not env.fetched
    assert "saknar nattens tal" not in _text(at)


def test_hamta_nya_stops_at_25_writes_no_row_and_saves_nothing(env):
    import refresh_ui
    env.key(True)
    env.stores["producers"]["producers"] = _rule_rows(30)
    env.unknown = {"EX03.ST"}
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE)
    assert at.button(key="rf_new_rule").label == "🔄 Hämta nya (30)" and not env.fetched
    before = copy.deepcopy(at.session_state["producers"])
    _click(at, "rf_new_rule")
    assert len(env.fetched) == 25 and not env.yahoo                             # högst 25, bara Börsdata
    assert at.session_state["producers"] == before and not env.writes           # ingen arkrad, ingen sparning
    assert len(at.session_state[refresh_ui.LIVE_KEY]) == 24
    text = _text(at)
    assert "Börsdatas tal hämtade för 24 bolag" in text and "Börsdata känner inte: EX03.ST" in text
    assert "5 väntar" in text
    assert at.button(key="rf_new_rule").label == "🔄 Hämta nya (5)"            # det okända räknas inte igen
    _click(at, "rf_new_rule")
    assert len(env.fetched) == 30 and "rf_new_rule" not in _keys(at)


def test_hamta_nya_without_a_key_says_why_instead_of_a_button(env):
    env.stores["producers"]["producers"] = _rule_rows(2)
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE)
    assert "rf_new_rule" not in _keys(at)                                       # ett tryck kunde inte hämta något
    assert "2 bolag saknar nattens tal. Hämta nya behöver en Börsdata-nyckel" in _text(at)
    assert not env.fetched and not env.writes


def test_hamta_nya_stops_when_borsdata_stops_answering(env, monkeypatch):
    import refresh_ui
    env.key(True)
    env.stores["producers"]["producers"] = _rule_rows(5)
    calls = []

    def bd(ticker, ins_id=None, api=None):
        calls.append(ticker)
        if len(calls) >= 3:
            return None, "Börsdata svarade inte: HTTP 429"
        return {"ticker": ticker, "ins_id": None, "name": "", "price": 43.0, "currency": "SEK"}, ""
    monkeypatch.setattr(refresh_ui, "borsdata_row", bd)
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE)
    _click(at, "rf_new_rule")
    text = _text(at)
    assert len(calls) == 3 and "Stannade: Börsdata svarade inte: HTTP 429" in text and "3 väntar" in text
    assert at.button(key="rf_new_rule").label == "🔄 Hämta nya (3)"            # resten väntar, inget räknas bort
    assert not at.session_state[refresh_ui.UNKNOWN_KEY] if refresh_ui.UNKNOWN_KEY in at.session_state else True
    assert not env.writes


def test_a_row_that_throws_does_not_stop_the_others(env, monkeypatch):
    import refresh_ui
    env.key(True)
    env.stores["producers"]["producers"] = _rule_rows(3)
    real = refresh_ui.fetch_one

    def one(sheet, row, *a, **k):
        if row.get("ticker") == "EX02.ST":
            raise ValueError("trasig rad")
        return real(sheet, row, *a, **k)
    monkeypatch.setattr(refresh_ui, "fetch_one", one)
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE)
    _click(at, "rf_new_rule")
    text = _text(at)
    assert env.fetched == ["EX01.ST", "EX03.ST"] and "Börsdatas tal hämtade för 2 bolag" in text
    assert "Gick inte att hämta: EX02.ST (trasig rad) — väntar kvar." in text
    assert at.button(key="rf_new_rule").label == "🔄 Hämta nya (1)" and not env.writes


def test_many_text_without_a_key_does_not_ask_for_another_tap():
    import refresh_ui
    text = refresh_ui.many_text(refresh_ui.Many([], [], refresh_ui.NO_KEY, 4))
    assert "ingen Börsdata-nyckel" in text and "tryck Hämta nya igen" not in text


# ── Registrets karta på sidan ────────────────────────────────────────────────
@pytest.mark.parametrize("smap,button,why", [({"EXA": "EXA.ST"}, False, False),
                                             ({"EXA": "EXA.OL"}, True, False),
                                             (None, False, True)])
def test_the_registry_map_decides_a_bare_row_on_the_page(env, monkeypatch, smap, button, why):
    from review import chatgpt_ui
    monkeypatch.setattr(chatgpt_ui, "registry_sheet_map", lambda: smap)
    env.stores["producers"]["producers"] = [{"id": "r1", "ticker": "EXA", "name": "Exempel Guld AB",
                                             "commodity": "", "date": "2026-12-01"}]
    at = env.page("producers", "render_producers_page", producers.SHEET_RULE,     # fokus med Thors arkformer
                  state={**FOCUS, focus.FORMS: {"ticker": "EXA.ST", "forms": ["EXA.ST"]}})
    assert ("qf_add_rule" in _keys(at)) is button
    assert ("registrets tickerkarta kunde inte läsas" in _text(at)) is why
    assert at.session_state["producers"]["producers"] == env.stores["producers"]["producers"] and not env.writes
