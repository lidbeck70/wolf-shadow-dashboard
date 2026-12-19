"""
Arken våg 1, PR 5a — lägg in bolaget en gång: review/newrow.new_row bygger arkens nya rad på ett ställe.

Låser att raden är exakt den formulären byggde förut när inget register finns (samma nycklar, samma ordning, samma
standardvärden), att registrets identitet (ins_id, bd_name, namnet när det lämnats tomt) följer med på klicket i
Rick Rule, Royalty C, Poängmodellen, Insider, Tiggre och 🧭 Durrett, att Durrett aldrig får en stage/maturity du inte
valt, att Insider tar skanningens kluster när skanningen har bolaget, och att Snabbkollens tillägg öppnar Ark på det
nya bolaget utan att spara något. Påhittade bolag, inget nätverk.
"""
import copy
import os
import re
import sys
from datetime import date

import pytest
import streamlit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import insider    # noqa: E402
import producers  # noqa: E402
import scoring    # noqa: E402
import storage    # noqa: E402
from confidence.data.models import CompanyInput   # noqa: E402
from engines.durrett import ui as dui              # noqa: E402
from review.newrow import new_row                  # noqa: E402
from universe import registry as ur                # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UID, DAY = "abc12345", "2026-12-01"
EXA = ur.Member("EXA.ST", "Exempel Guld AB", ur.NORDEN, ins_id=5151, currency="SEK")
EXB = ur.Member("EXB.TO", "Exempel Silver Corp", ur.KANADA, ins_id=6262, currency="CAD")


# ── rena byggare: exakt formulärens rader ────────────────────────────────────
# Raderna som formulären byggde före PR 5a (d6f044a), nyckel för nyckel och i samma ordning.
TODAY_FORMS = {
    "rule": ({"commodity": "Guld"},
             {"id": UID, "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Guld", "date": DAY}),
    "royalty": ({"level": 2},
                {"id": UID, "ticker": "EXA.ST", "name": "Exempel Guld AB", "level": 2, "date": DAY}),
    "sprott": ({"commodity": "Guld"},
               {"id": UID, "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Guld", "date": DAY,
                "factors": {}}),
    "durrett": ({"commodity": "Silver"},
                {"id": UID, "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Silver", "date": DAY,
                 "factors": {}}),
    "tiggre": ({},
               {"id": UID, "ticker": "EXA.ST", "name": "Exempel Guld AB", "added": DAY, "screen": {},
                "downside": -40.0, "factors": {}, "catalysts": []}),
    "insider": ({"found": "2026-11-30"},
                {"id": UID, "ticker": "EXA.ST", "name": "Exempel Guld AB", "found": "2026-11-30",
                 "role": insider.ROLE_OTHER, "gate": insider.GATE_BLANK, "trigger": ""}),
}


@pytest.mark.parametrize("sheet", sorted(TODAY_FORMS))
def test_builder_rows_equal_todays_form_rows_without_a_registry(sheet):
    fields, want = TODAY_FORMS[sheet]
    for identity in (None, {}):
        row = new_row(sheet, " exa.st ", " Exempel Guld AB ", uid=UID, today=DAY, identity=identity, **fields)
        assert row == want and list(row) == list(want)


def test_builder_defaults_are_the_sheets_own():
    row = new_row("rule", "EXA.ST", "")
    assert re.fullmatch(r"[0-9a-f]{8}", row["id"]) and row["date"] == date.today().isoformat()
    assert row["commodity"] == "" and row["name"] == ""                         # ingen gissad råvara
    assert new_row("insider", "EXA.ST", "", found="  ")["found"] == date.today().isoformat()
    assert new_row("tiggre", "EXA.ST")["added"] == date.today().isoformat()
    with pytest.raises(ValueError):
        new_row("rule", "  ")
    with pytest.raises(KeyError):
        new_row("scorecard", "EXA.ST")


def test_durrett_builder_equals_todays_company_input():
    got = new_row("confidence", "exb.to", " Exempel Silver Corp ", commodity="silver", stage="producer",
                  maturity="production")
    want = CompanyInput(ticker="EXB.TO", name="Exempel Silver Corp", commodity="silver", stage="producer",
                        maturity="production")
    assert got.as_dict() == want.as_dict()


def test_identity_fills_ins_id_bd_name_and_only_a_blank_name():
    ident = {"ins_id": 5151, "bd_name": "Exempel Guld AB", "name": "Exempel Guld AB"}
    row = new_row("rule", "EXA.ST", "", commodity="", uid=UID, today=DAY, identity=ident)
    assert row == {"id": UID, "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "", "date": DAY,
                   "ins_id": 5151, "bd_name": "Exempel Guld AB"}
    assert list(row)[:3] == ["id", "ticker", "name"]                            # namnet står kvar på sin plats
    own = new_row("tiggre", "EXA.ST", "Exempel", identity=ident)
    assert own["name"] == "Exempel" and own["ins_id"] == 5151                   # det du skrev vinner
    c = new_row("confidence", "EXA.ST", "", commodity="gold", stage="explorer", maturity="exploration",
                identity=ident)
    assert c.ins_id == 5151 and c.name == "Exempel Guld AB" and "bd_name" not in c.as_dict()


def test_durrett_never_gets_a_stage_or_maturity_you_did_not_pick():
    for kw in ({}, {"stage": "producer"}, {"maturity": "pea"}, {"stage": "junior", "maturity": "pea"},
               {"stage": "producer", "maturity": ""}):
        with pytest.raises(ValueError):
            new_row("confidence", "EXB.TO", "Exempel Silver Corp", commodity="silver", **kw)
    for stage, maturity in dui._TYPE_PRESET.values():                          # arkets Typ, aldrig standarden
        c = new_row("confidence", "EXB.TO", "", stage=stage, maturity=maturity)
        assert (c.stage, c.maturity) == (stage, maturity)
    with pytest.raises(ValueError):                                             # Royalty-nivån väljer du också
        new_row("royalty", "EXA.ST", "Exempel Guld AB")


CLUSTER = {"ticker": "EXA.ST", "name": "Exempel Guld AB", "found": "2026-12-05", "insiders": 3,
           "role": insider.ROLE_TOP, "amount": 820.0, "aterkommande": True, "cluster_avg": 41.5, "price_now": 43.0,
           "gate": "", "trigger": "", "ins_id": 5151,
           "auto": {"first_buy": "2026-12-01", "last_buy": "2026-12-04",
                    "gate_checks": [{"label": "Väg till FCF", "status": "unknown", "detail": "bedömning"}]}}


def test_insider_builder_takes_the_scan_cluster_with_what_you_typed():
    row = new_row("insider", "exa.st", "", found="2026-12-10", cluster=CLUSTER, uid=UID, today=DAY)
    assert row["id"] == UID and row["ticker"] == "EXA.ST" and row["found"] == "2026-12-10"
    assert row["name"] == "Exempel Guld AB" and row["ins_id"] == 5151
    assert (row["insiders"], row["role"], row["amount"], row["cluster_avg"]) == (3, insider.ROLE_TOP, 820.0, 41.5)
    assert row["gate"] == insider.GATE_BLANK and row["trigger"] == ""
    assert row["comment"].startswith("Auto-skanning 2026-12-05") and "Väg till FCF" in row["comment"]
    assert "okar_25" not in row                                                 # ökar > 25 % sätts aldrig
    assert new_row("insider", "EXA.ST", "Exempel", cluster=CLUSTER)["name"] == "Exempel"


def test_cluster_for_new_matches_ins_id_first_then_the_ticker_in_any_form():
    scan = {"clusters": [CLUSTER, "skräp"]}
    assert insider.cluster_for_new("EXA.ST", None, scan) is CLUSTER
    assert insider.cluster_for_new("EXA", None, scan) is CLUSTER                 # bar form
    assert insider.cluster_for_new("ANNAT.ST", 5151, scan) is CLUSTER            # samma Börsdata-id
    assert insider.cluster_for_new("EXA.ST", 9999, scan) is None                 # annat id = annat bolag
    assert insider.cluster_for_new("EXA.ST", None, None) is None
    assert insider.cluster_for_new("EXA.ST", None, {}) is None


US_IDENT = {"ins_id": 7777, "bd_name": "Exempel US Corp", "name": "Exempel US Corp"}


def test_scan_for_new_a_bare_ticker_the_scan_has_as_nordic_takes_the_scans_company():
    scan = {"clusters": [CLUSTER]}
    # Bar 'EXA': registret läser den som USA-bolaget, skanningen (nordiskt insynsregister) har EXA.ST
    cluster, ident = insider.scan_for_new("EXA", US_IDENT, scan)
    assert cluster is CLUSTER and ident == {"ins_id": 5151, "bd_name": "Exempel Guld AB"}
    row = new_row("insider", "EXA", "", cluster=cluster, uid=UID, today=DAY, identity=ident)
    assert row["ticker"] == "EXA" and row["ins_id"] == 5151 and row["name"] == "Exempel Guld AB"
    assert row["insiders"] == 3 and row["bd_name"] == "Exempel Guld AB"
    # Utan kluster för tickern, eller med börssuffix, gäller registret som förut
    assert insider.scan_for_new("EXA", US_IDENT, {}) == (None, US_IDENT)
    assert insider.scan_for_new("EXA.ST", {"ins_id": 9999}, scan) == (None, {"ins_id": 9999})
    nordic = {"ins_id": 5151, "bd_name": "Exempel Guld AB"}
    assert insider.scan_for_new("EXA.ST", nordic, scan) == (CLUSTER, nordic)
    assert insider.scan_for_new("exa", {}, scan) == (CLUSTER, {})               # inget register: klustret
    no_id = dict(CLUSTER, ins_id=None)
    assert insider.scan_for_new("EXA", US_IDENT, {"clusters": [no_id]}) == (no_id, {})


def test_scan_hint_says_the_row_takes_the_scans_numbers_gate_and_trigger():
    hint = insider.scan_hint(CLUSTER)
    assert hint.startswith("Skanningen har EXA.ST (Exempel Guld AB)")
    assert "grind och trigger" in hint and "Auto-skanning 2026-12-05" in hint
    assert insider.scan_hint(None) == "" and insider.scan_hint({}) == ""
    assert "\\$" in insider.scan_hint(dict(CLUSTER, name="A $1 $2 AB"))         # ingen matematik i st.caption


# ── formulären (AppTest) ─────────────────────────────────────────────────────
def _registry(monkeypatch, *members) -> list:
    """Universum-registret ur en fejkad Gist. Returnerar listan med filerna som lästes."""
    u = ur.Universe(members={m.ticker: m for m in members})
    saved: dict = {}
    ur.save(u, lambda name, data: saved.setdefault(name, data) is not None)
    calls: list = []

    def loader(name, fb):
        calls.append(name)
        return saved.get(name, fb)
    monkeypatch.setattr(ur, "default_loader", lambda: loader)
    return calls


def _stores() -> dict:
    return {"producers": {"producers": [], "royalty": []}, "scoring": {"sprott": [], "durrett": []},
            "insider": {"signals": []}, "tiggre": {"candidates": [], "positions": [], "closed": [], "parked": []},
            "holdings": {"swing": [], "ovtlyr": [], "long": [], "momentum": [], "tiggre": [], "closed": [], "cash": 0},
            "confidence": {"companies": {}, "commodity_overrides": {}}}


@pytest.fixture
def page(monkeypatch):
    """Arksidorna ur en fejkad lagring — ingen GitHub, ingen Gist, ingen sifferuppdatering. Varje försök att
    spara spelas in (page.writes)."""
    from streamlit.testing.v1 import AppTest
    import gist_storage
    import positions
    import refresh_ui
    import screens_ui

    stores = _stores()
    writes: list = []
    monkeypatch.setattr(storage, "session_load", lambda name, default=None, legacy_file=None:
                        streamlit.session_state.setdefault(name, copy.deepcopy(stores.get(name, default))))
    monkeypatch.setattr(storage, "load_error", lambda name: None)
    monkeypatch.setattr(storage, "is_dirty", lambda name: False)
    monkeypatch.setattr(storage, "last_saved", lambda name: None)
    monkeypatch.setattr(storage, "save_session", lambda name: writes.append(("save_session", name)))
    monkeypatch.setattr(storage, "save_json", lambda name, *a, **k: writes.append(("save_json", name)))
    monkeypatch.setattr(gist_storage, "save_blob", lambda name, data: writes.append(("save_blob", name)))
    monkeypatch.setattr(gist_storage, "load_blob", lambda *a, **k: None)
    monkeypatch.setattr(refresh_ui, "load_refresh", lambda: {})
    monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
    monkeypatch.setattr(positions, "open_positions", lambda strategy=None, bucket=None: [])
    monkeypatch.setattr(insider, "_load_auto_scan", lambda: {})
    monkeypatch.setenv("NEWROW_TEST_ROOT", ROOT)

    def make(module: str, fn: str, *args):
        monkeypatch.setenv("NEWROW_MOD", module)
        monkeypatch.setenv("NEWROW_FN", fn)

        def app(*a):
            import importlib
            import os as _o
            import sys as _s
            _s.path.insert(0, _o.environ["NEWROW_TEST_ROOT"])
            getattr(importlib.import_module(_o.environ["NEWROW_MOD"]), _o.environ["NEWROW_FN"])(*a)

        at = AppTest.from_function(app, args=args, default_timeout=90)
        at.run()
        assert not at.exception, (module, at.exception)
        return at

    make.writes = writes
    return make


def _captions(at) -> str:
    return " ".join(c.value for c in at.caption)


def _click(at, key: str):
    at.button(key=key).click().run()
    assert not at.exception, at.exception


def test_rick_rule_add_takes_ins_id_bd_name_and_name_from_the_registry(page, monkeypatch):
    calls = _registry(monkeypatch, EXA)
    at = page("producers", "render_producers_page", producers.SHEET_RULE)
    assert not calls                                                            # att öppna läser inget register
    at.text_input(key="pr_new_t").input("exa.st")
    _click(at, "pr_new_add")
    new = at.session_state["producers"]["producers"][-1]
    assert new["ticker"] == "EXA.ST" and new["ins_id"] == 5151
    assert new["name"] == "Exempel Guld AB" and new["bd_name"] == "Exempel Guld AB"
    assert new["commodity"] == list(producers.COMMODITIES)[0] and new["date"] == date.today().isoformat()
    assert "Börsdata: Exempel Guld AB" in _captions(at)                        # källan syns på kortet
    assert not page.writes                                                      # 💾 sparar, som förut


def test_rick_rule_add_without_a_registry_is_todays_row(page):
    at = page("producers", "render_producers_page", producers.SHEET_RULE)
    at.text_input(key="pr_new_t").input("EXA.ST")
    at.text_input(key="pr_new_n").input("Exempel Guld AB")
    _click(at, "pr_new_add")
    new = at.session_state["producers"]["producers"][-1]
    assert list(new) == ["id", "ticker", "name", "commodity", "date"]
    assert "Börsdata:" not in _captions(at) and not page.writes


def test_royalty_add_keeps_your_level_and_takes_the_registry(page, monkeypatch):
    _registry(monkeypatch, EXB)
    at = page("producers", "render_producers_page", producers.SHEET_ROYALTY)
    at.text_input(key="ro_new_t").input("exb.to")
    at.selectbox(key="ro_new_l").select(3)
    _click(at, "ro_new_add")
    new = at.session_state["producers"]["royalty"][-1]
    assert new["level"] == 3 and new["ins_id"] == 6262 and new["name"] == "Exempel Silver Corp"
    assert not page.writes


def test_scoring_add_goes_to_the_active_models_list_with_the_registry(page, monkeypatch):
    calls = _registry(monkeypatch, EXA)
    at = page("scoring", "render_scoring_page")
    assert not calls
    at.radio(key=scoring.WHICH_KEY).set_value(scoring.WHICH[1]).run()
    at.text_input(key=f"sc_new_t_{scoring.DURRETT}").input("exa.st")
    _click(at, f"sc_new_add_{scoring.DURRETT}")
    data = at.session_state["scoring"]
    assert data[scoring.SPROTT] == [] and len(data[scoring.DURRETT]) == 1
    new = data[scoring.DURRETT][0]
    assert new["ticker"] == "EXA.ST" and new["ins_id"] == 5151 and new["bd_name"] == "Exempel Guld AB"
    assert new["name"] == "Exempel Guld AB" and new["factors"] == {}
    assert "Börsdata: Exempel Guld AB" in _captions(at)
    assert not page.writes


def test_scoring_add_without_a_registry_is_todays_row(page):
    at = page("scoring", "render_scoring_page")
    at.text_input(key=f"sc_new_t_{scoring.SPROTT}").input("EXA.ST")
    _click(at, f"sc_new_add_{scoring.SPROTT}")
    new = at.session_state["scoring"][scoring.SPROTT][-1]
    assert list(new) == ["id", "ticker", "name", "commodity", "date", "factors"]


def test_insider_add_takes_the_registry_and_without_a_scan_is_todays_row(page, monkeypatch):
    at = page("insider", "render_insider_page")
    at.text_input(key="ins_new_ticker").input("EXA.ST")
    _click(at, "ins_new_add")
    new = at.session_state["insider"]["signals"][-1]
    assert list(new) == ["id", "ticker", "name", "found", "role", "gate", "trigger"]
    _registry(monkeypatch, EXA)
    at.text_input(key="ins_new_ticker").input("exa.st")
    _click(at, "ins_new_add")
    new = at.session_state["insider"]["signals"][-1]
    assert new["ins_id"] == 5151 and new["bd_name"] == "Exempel Guld AB" and new["name"] == "Exempel Guld AB"
    assert new["role"] == insider.ROLE_OTHER and "insiders" not in new
    assert "Börsdata: Exempel Guld AB" in _captions(at)
    assert not page.writes


def test_insider_add_uses_the_scan_cluster_when_the_scan_has_the_ticker(page, monkeypatch):
    monkeypatch.setattr(insider, "_load_auto_scan", lambda: {"generated": "2026-12-05T08:00:00Z",
                                                             "clusters": [CLUSTER]})
    at = page("insider", "render_insider_page")
    at.text_input(key="ins_new_ticker").input("exa")
    at.text_input(key="ins_new_found").input("2026-12-06")
    _click(at, "ins_new_add")
    new = at.session_state["insider"]["signals"][-1]
    assert new["ticker"] == "EXA" and new["found"] == "2026-12-06" and new["ins_id"] == 5151
    assert (new["insiders"], new["role"], new["amount"]) == (3, insider.ROLE_TOP, 820.0)
    assert new["comment"].startswith("Auto-skanning")
    assert not page.writes


def test_insider_form_shows_the_scan_before_the_click_and_a_bare_ticker_keeps_the_nordic_company(page, monkeypatch):
    us = ur.Member("EXA", "Exempel US Corp", ur.USA, ins_id=7777, currency="USD")
    calls = _registry(monkeypatch, us, EXA)
    monkeypatch.setattr(insider, "_load_auto_scan", lambda: {"generated": "2026-12-05T08:00:00Z",
                                                             "clusters": [CLUSTER]})
    at = page("insider", "render_insider_page")
    assert "Skanningen har" not in _captions(at)                                # ingen ticker skriven: ingen text
    at.text_input(key="ins_new_ticker").input("exa").run()
    assert not at.exception, at.exception
    assert "Skanningen har EXA.ST (Exempel Guld AB)" in _captions(at)           # före klicket
    assert "grind och trigger" in _captions(at)
    assert not calls                                                            # texten läser inget register
    _click(at, "ins_new_add")
    new = at.session_state["insider"]["signals"][-1]
    assert new["ticker"] == "EXA" and new["ins_id"] == 5151                     # skanningens bolag, inte USA:s
    assert new["name"] == "Exempel Guld AB" and new["bd_name"] == "Exempel Guld AB" and new["insiders"] == 3
    assert "Börsdata: Exempel Guld AB" in _captions(at)
    assert not page.writes


def test_tiggre_add_without_a_registry_is_todays_row(page):
    at = page("tiggre", "render_tiggre_page")
    at.text_input(key="tg_add_ticker").input("exa.st")
    _click(at, "tg_add_btn")
    new = at.session_state["tiggre"]["candidates"][-1]
    assert list(new) == ["id", "ticker", "name", "added", "screen", "downside", "factors", "catalysts"]
    assert new["ticker"] == "EXA.ST" and new["downside"] == -40.0


@pytest.mark.parametrize("typ", ["Explorer", "Producent"])
def test_durrett_add_stores_your_typ_and_the_registry_never_the_default(page, monkeypatch, typ):
    calls = _registry(monkeypatch, EXB)
    at = page("engines.durrett.ui", "render_durrett_page")
    assert not calls
    at.text_input(key="durrett_new_t").input("exb.to")
    at.selectbox(key="durrett_new_type").select(typ)
    _click(at, "durrett_new_add")
    c = at.session_state["confidence"]["companies"]["EXB.TO"]
    assert (c["stage"], c["maturity"]) == dui._TYPE_PRESET[typ]
    assert (c["stage"], c["maturity"]) != ("developer", "pea")                 # CompanyInputs standard
    assert c["ins_id"] == 6262 and c["name"] == "Exempel Silver Corp" and c["commodity"] == "gold"
    assert not page.writes


def _successes(at) -> str:
    return " ".join(s.value for s in at.success)


def test_durrett_add_shows_the_registry_source_once(page, monkeypatch):
    _registry(monkeypatch, EXB)
    at = page("engines.durrett.ui", "render_durrett_page")
    at.text_input(key="durrett_new_t").input("exb.to")
    at.text_input(key="durrett_new_n").input("Annat Namn")
    at.selectbox(key="durrett_new_type").select("Explorer")
    _click(at, "durrett_new_add")
    msg = _successes(at)
    assert "EXB.TO ligger i arket" in msg and "💾" in msg and "Börsdata-id 6262" in msg
    assert "Börsdata: Exempel Silver Corp" in msg and "liknar inte 'Annat Namn'" in msg
    assert at.session_state["confidence"]["companies"]["EXB.TO"]["name"] == "Annat Namn"   # det du skrev vinner
    at.run()                                                                    # texten visas bara en gång
    assert not at.exception, at.exception
    assert "ligger i arket" not in _successes(at)
    assert not page.writes


def test_durrett_add_without_a_registry_shows_no_note(page):
    at = page("engines.durrett.ui", "render_durrett_page")
    at.text_input(key="durrett_new_t").input("exb.to")
    at.selectbox(key="durrett_new_type").select("Producent")
    _click(at, "durrett_new_add")
    c = at.session_state["confidence"]["companies"]["EXB.TO"]
    assert c["ins_id"] is None and (c["stage"], c["maturity"]) == ("producer", "production")
    assert "ligger i arket" not in _successes(at) and not page.writes


# ── Snabbkollen: ➕ Lägg till i arket → Ark på det nya bolaget ───────────────
QUICK = {"name": "Exempel Guld AB", "source": "Börsdata", "ins_id": 5151, "yf_ticker": "EXA.ST",
         "prices": [("2026-12-10", 40.0), ("2026-12-11", 41.0)], "fetched": "2026-12-12 06:00 UTC",
         "commodity_px": {"commodity": "", "ticker": "", "prices": {}, "p0": None}}


def _quick_add(page, monkeypatch, key: str = ""):
    import borsdata_api
    from asymmetry import fetch, quick_data
    fetched: list = []
    monkeypatch.setattr(quick_data, "fetch", lambda t, **kw: dict(QUICK, ticker=t))
    monkeypatch.setattr(borsdata_api, "_resolve_api_key", lambda: key)
    monkeypatch.setattr(fetch, "fetch_to_session",
                        lambda company, **kw: fetched.append(company.ticker) or (True, "3 tal ur Börsdata"))
    at = page("asymmetry.ui", "render_asymmetry_page")
    assert at.radio(key="asym_mode").value == "⚡ Snabbkoll"
    at.text_input(key="asym_quick_ticker").set_value("exa.st")
    at.button(key="FormSubmitter:asym_quick_form-🔍 Analysera").click().run()
    assert not at.exception, at.exception
    assert not fetched                                                          # Analysera hämtar inget till arket
    _click(at, "asym_quick_add_EXA.ST")
    return at, fetched


def test_snabbkoll_add_lands_on_ark_for_the_new_company_and_saves_nothing(page, monkeypatch):
    at, fetched = _quick_add(page, monkeypatch, key="")
    assert at.radio(key="asym_mode").value == "Ark"
    assert at.session_state["asym_pick"] == "EXA.ST"
    assert "asym_goto" not in at.session_state and "asym_goto_mode" not in at.session_state
    c = at.session_state["confidence"]["companies"]["EXA.ST"]
    assert c["ins_id"] == 5151 and c["commodity"] == "" and c["name"] == "Exempel Guld AB"
    assert not fetched                                                          # ingen nyckel: ingen hämtning
    msg = " ".join(s.value for s in at.success)
    assert "EXA.ST ligger i arket" in msg and "💾" in msg
    assert "#### EXA.ST" in " ".join(m.value for m in at.markdown)              # Ark ritar bolaget
    assert not page.writes
    at.run()                                                                    # texten visas bara en gång
    assert not at.exception, at.exception
    assert "EXA.ST ligger i arket" not in " ".join(s.value for s in at.success)
    assert at.radio(key="asym_mode").value == "Ark"


def test_snabbkoll_add_fetches_the_numbers_when_a_borsdata_key_exists(page, monkeypatch):
    at, fetched = _quick_add(page, monkeypatch, key="nyckel")
    assert fetched == ["EXA.ST"]                                                # en hämtning, på klicket
    assert at.radio(key="asym_mode").value == "Ark" and at.session_state["asym_pick"] == "EXA.ST"
    assert "3 tal ur Börsdata" in " ".join(s.value for s in at.success)
    assert not page.writes


def test_snabbkoll_add_of_a_company_already_in_the_sheet_stays_on_snabbkoll(page, monkeypatch):
    from confidence import store as cs
    at0, _f = _quick_add(page, monkeypatch, key="")
    data = at0.session_state["confidence"]
    assert "EXA.ST" in cs.companies(data)
    at0.radio(key="asym_mode").set_value("⚡ Snabbkoll").run()
    assert not at0.exception, at0.exception
    at0.text_input(key="asym_quick_ticker").set_value("exa.st")
    at0.button(key="FormSubmitter:asym_quick_form-🔍 Analysera").click().run()
    _click(at0, "asym_quick_add_EXA.ST")
    assert at0.radio(key="asym_mode").value == "⚡ Snabbkoll"
    assert "EXA.ST finns redan i arket." in " ".join(i.value for i in at0.info)
