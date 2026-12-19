"""
Arken våg 2, PR 9 — kopiera DS/AQS/CSM från bolagets kort i ett annat ark.

När samma bolag (samma notering: exakt ticker, annars review.routing.same_listing — aldrig namnet) har DS, AQS eller
CSM besvarat på ett annat platt arks kort visar blocket EN rad: "Kopiera DS från Rick Rule-kortet (DS 6/10,
2026-11-02): … · Använd", med källkortets datum (eller att det saknas). Använd skriver bara delfrågor som är tomma på
kortet (0 är ett svar), bara i sessionen — 💾 sparar. CSM: bara pris/FCF/NAV/Fin.behov, bara samma Typ och priserna
bara med samma råvara; Kärninnehav, säkrad kassa och Överlever Bear? kopieras aldrig. Aldrig i 'Använd alla'. Raden
syns inte när inget skulle skrivas. Inga regler, trösklar, poäng eller grindar ändrade.

Påhittade bolag (EXA.ST 'Exempel Guld AB', EXB.TO 'Exempel Silver Corp'), inget nätverk.
"""
import copy
import html
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import controls as ctl                                    # noqa: E402
import controls_ui                                        # noqa: E402
from review import controlcopy as cc                      # noqa: E402
from review import routing                                # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _rule(**extra) -> dict:
    base = {"id": "p1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Guld", "date": "2026-10-01"}
    base.update(extra)
    return base


def _durrett(**extra) -> dict:
    base = {"id": "d1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Guld", "date": "2026-11-02",
            "factors": {}}
    base.update(extra)
    return base


def _cand(**extra) -> dict:
    base = {"id": "c1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "added": "2026-12-01", "screen": {},
            "factors": {}, "downside": -40.0, "catalysts": []}
    base.update(extra)
    return base


def _stores(rule=(), royalty=(), sprott=(), durrett=(), cands=(), signals=()) -> dict:
    return {"producers": {"producers": list(rule), "royalty": list(royalty)},
            "scoring": {"sprott": list(sprott), "durrett": list(durrett)},
            "tiggre": {"candidates": list(cands), "positions": [], "closed": [], "parked": []},
            "insider": {"signals": list(signals)}}


DS_DONE = {"ds_runway": 2, "ds_capex": 1, "ds_warrants": 0, "ds_aktier_3ar": 1, "ds_historik": 2}
AQS_DONE = {"aqs_kostnad": 2, "aqs_livslangd": 1, "aqs_metallurgi": 2, "aqs_capex": 1, "aqs_jurisdiktion": 1,
            "aqs_infrastruktur": 2, "aqs_management": 0, "aqs_expansion": 1}


# ═════════════════════════════════════════════════════════════════════════════
#  1. DS och AQS (rena)
# ═════════════════════════════════════════════════════════════════════════════
def test_ds_copy_writes_only_the_unanswered_subquestions_and_zero_is_an_answer():
    row = _rule(ds_runway=0, ds_warrants="")                    # 0 är ett svar; tom sträng är obesvarad
    st = _stores([row], durrett=[_durrett(**DS_DONE)])
    hit = cc.score_copy(row, st, cc.DS)
    assert hit.values == {"ds_capex": 1, "ds_warrants": 0, "ds_aktier_3ar": 1, "ds_historik": 2}
    assert hit.sheet == "durrett" and hit.block == "DS"
    assert hit.text == ("Kopiera DS från Durrett-kortet i Poängmodellen (DS 6/10, 2026-11-02): Capex-gap 1 · "
                        "Teckningsoptioner 0 · Aktier 3 år 1 · Historik 2 — bara delfrågor som är tomma här")
    assert row == _rule(ds_runway=0, ds_warrants="")             # att räkna förslaget skriver ingenting


def test_the_line_says_when_the_source_card_has_no_date():
    src = _durrett(**DS_DONE)
    src.pop("date")
    row = _rule()
    hit = cc.score_copy(row, _stores([row], durrett=[src]), cc.DS)
    assert hit.text.startswith("Kopiera DS från Durrett-kortet i Poängmodellen (DS 6/10, datum saknas på kortet): ")


def test_tiggre_and_insider_cards_carry_their_own_date_field():
    assert cc.card_date("tiggre", _cand()) == "2026-12-01"
    assert cc.card_date("insider", {"found": "2026-09-01T10:00"}) == "2026-09-01"
    assert cc.card_date("rule", _rule()) == "2026-10-01"
    assert cc.card_date("sprott", {}) == ""


def test_aqs_copy_from_tiggre_into_the_rick_rule_card():
    row = _rule(aqs_jurisdiktion=2)
    hit = cc.score_copy(row, _stores([row], cands=[_cand(**AQS_DONE)]), cc.AQS)
    assert "aqs_jurisdiktion" not in hit.values and len(hit.values) == 7
    assert hit.text.startswith("Kopiera AQS från Tiggre-kortet (AQS 10/16, 2026-12-01): Kostnadsposition 2 · ")


def test_the_line_is_hidden_when_nothing_would_be_written():
    row = _rule(**{k: 0 for k in DS_DONE})                       # alla besvarade (med 0)
    assert cc.score_copy(row, _stores([row], durrett=[_durrett(**DS_DONE)]), cc.DS) is None
    row = _rule()
    assert cc.score_copy(row, _stores([row], durrett=[_durrett()]), cc.DS) is None        # inget att kopiera
    junk = _durrett(ds_runway=3, ds_capex="mycket", ds_historik=None)                     # inga giltiga svar
    assert cc.score_copy(row, _stores([row], durrett=[junk]), cc.DS) is None
    assert cc.score_copy(row, _stores([row]), cc.DS) is None                              # inget annat kort


def test_only_the_same_listing_counts_never_the_name_and_never_a_card_in_the_same_sheet():
    row = _rule()
    for other in ("EXA", "EXA.TO", "EXAB.ST", ""):               # bar nordisk form utan karta, annan notering
        st = _stores([row], durrett=[_durrett(ticker=other, **DS_DONE)])
        assert cc.score_copy(row, st, cc.DS) is None, other
    row = _rule(ticker="EXB.TO", name="Exempel Silver Corp")
    st = _stores([row], durrett=[_durrett(ticker="EXB", name="Exempel Silver Corp", **DS_DONE)])
    assert cc.score_copy(row, st, cc.DS) is None                 # 'EXB' är en amerikansk ticker, inte EXB.TO
    twin = _rule(id="p2", **DS_DONE)                             # samma ark: inte "ett annat kort"
    assert cc.score_copy(row := _rule(), _stores([row, twin]), cc.DS) is None
    assert cc.score_copy(copy.deepcopy(row), _stores([row], durrett=[_durrett(**DS_DONE)]), cc.DS) is None


def test_matching_agrees_with_routing_find_company():
    rows = [_durrett(id=f"d{i}", ticker=t) for i, t in enumerate(("EXA", "EXB.TO", "EXC.ST", "EXD B", "EXE"))]
    st = _stores(durrett=rows)
    for t in ("EXA.ST", "EXA", "EXB.TO", "EXB", "EXC.ST", "EXC.OL", "EXC", "EXD-B.ST", "EXD B", "EXE", "EXF.ST"):
        row = _rule(ticker=t)
        st["producers"]["producers"] = [row]
        mine = [r["ticker"].upper() for s, r in cc.company_cards(row, st) if s == "durrett"]
        found = routing.find_company(t, ["durrett"], st)
        assert mine == ([found[1]] if found else []), t


def test_the_card_that_fills_most_wins_then_the_newest():
    row = _rule(ds_runway=1)
    few = _durrett(ds_capex=2)                                    # 1 delfråga
    many = {"id": "c1", "ticker": "EXA.ST", "added": "2026-01-01", **DS_DONE}   # 4 delfrågor, äldre
    hit = cc.score_copy(row, _stores([row], durrett=[few], cands=[many]), cc.DS)
    assert hit.sheet == "tiggre" and len(hit.values) == 4
    old = {"id": "s1", "ticker": "EXA.ST", "date": "2025-05-05", "ds_capex": 0}
    hit = cc.score_copy(row, _stores([row], sprott=[old], durrett=[few]), cc.DS)
    assert hit.sheet == "durrett" and hit.values == {"ds_capex": 2}                   # samma antal: senaste datumet


def test_a_card_drawn_from_a_copy_of_the_row_gets_no_offer():
    row = _rule()
    assert cc.own_sheet(row, _stores([row])) == "rule"
    assert cc.own_sheet(dict(row), _stores([row])) is None
    assert cc.company_cards(dict(row), _stores([row], durrett=[_durrett(**DS_DONE)])) == []


# ═════════════════════════════════════════════════════════════════════════════
#  2. CSM (rena)
# ═════════════════════════════════════════════════════════════════════════════
MATRIX = {"Djup bear": {"price": 1500.0, "fcf_musd": -80.0}, "Bear": {"price": 1800.0, "fcf_musd": -20.0},
          "Base": {"price": 2400.0, "fcf_musd": 120.0}, "Bull": {"price": 3000.0, "fcf_musd": 300.0},
          "Super bull": {"price": 4000.0, "fcf_musd": 500.0}, "bear_survival": True}


def test_csm_copies_price_and_fcf_into_empty_boxes_of_the_cards_own_scenarios():
    row = _rule(csm={"Bear": {"fcf_musd": 0.0}})                 # 0 är ett svar
    src = _durrett(csm=copy.deepcopy(MATRIX), is_core=True, secured_cash=True)
    hit = cc.csm_copy(row, _stores([row], durrett=[src]), ctl.PRODUCER, is_core=False)
    assert hit.values == {("Bear", "price"): 1800.0, ("Base", "price"): 2400.0, ("Base", "fcf_musd"): 120.0,
                          ("Bull", "price"): 3000.0, ("Bull", "fcf_musd"): 300.0}       # tre scenarier, inte fem
    assert hit.text == ("Kopiera CSM från Durrett-kortet i Poängmodellen (producent, 2026-11-02): Bear: pris 1 800 "
                        "USD/oz · Base: pris 2 400 USD/oz, FCF 120 MUSD · Bull: pris 3 000 USD/oz, FCF 300 MUSD — "
                        "bara tomma rutor. Kärninnehav, säkrad kassa och Överlever Bear? kopieras aldrig.")
    core = cc.csm_copy(row, _stores([row], durrett=[src]), ctl.PRODUCER, is_core=True)
    assert ("Djup bear", "price") in core.values and ("Super bull", "fcf_musd") in core.values
    assert not any(k in cc.NEVER for _s, k in core.values)       # aldrig Bara du-fälten


def test_csm_needs_the_same_kind():
    row = _rule()
    src = _durrett(csm=copy.deepcopy(MATRIX))                    # producent (arkets standard)
    assert cc.csm_copy(row, _stores([row], durrett=[src]), ctl.DEVELOPER) is None
    dev = _durrett(csm_kind=ctl.DEVELOPER, csm={"Base": {"price": 25.0, "nav_musd": 400.0, "financing_need": 120.0,
                                                         "fcf_musd": 9.0}})
    assert cc.csm_copy(row, _stores([row], durrett=[dev]), ctl.PRODUCER) is None
    hit = cc.csm_copy(row, _stores([row], durrett=[dev]), ctl.DEVELOPER)
    assert hit.values == {("Base", "price"): 25.0, ("Base", "nav_musd"): 400.0, ("Base", "financing_need"): 120.0}


def test_csm_prices_only_with_the_same_commodity():
    row = _rule(commodity="Koppar")
    hit = cc.csm_copy(row, _stores([row], durrett=[_durrett(csm=copy.deepcopy(MATRIX))]), ctl.PRODUCER)
    assert set(k for _s, k in hit.values) == {"fcf_musd"}
    assert hit.text.endswith("Råvarupriserna följer inte med: råvaran saknas eller skiljer sig på korten.")
    row = _rule()
    cand = _cand(csm_kind=ctl.PRODUCER, csm=copy.deepcopy(MATRIX))  # Tiggre-kortet har ingen råvara
    hit = cc.csm_copy(row, _stores([row], cands=[cand]), ctl.PRODUCER)
    assert set(k for _s, k in hit.values) == {"fcf_musd"} and hit.sheet == "tiggre"
    only_prices = _durrett(csm={"Bear": {"price": 1800.0}})
    assert cc.csm_copy(_rule(commodity="Koppar"), _stores([_rule(commodity="Koppar")], durrett=[only_prices]),
                       ctl.PRODUCER) is None


def test_csm_never_offers_a_number_below_the_boxs_floor():
    row = _rule(csm_kind=ctl.DEVELOPER)
    src = _durrett(csm_kind=ctl.DEVELOPER, csm={"Bear": {"price": -5.0, "nav_musd": -30.0, "financing_need": -1.0}})
    hit = cc.csm_copy(row, _stores([row], durrett=[src]), ctl.DEVELOPER)
    assert hit.values == {("Bear", "nav_musd"): -30.0}           # NAV får vara negativ; pris och behov inte


# ═════════════════════════════════════════════════════════════════════════════
#  3. Sidorna (AppTest) — raden syns, inget skrivs vid öppning, Använd skriver bara i sessionen
# ═════════════════════════════════════════════════════════════════════════════
def _md(at) -> str:
    return html.unescape(" ".join(m.value for m in at.markdown))


def _buttons(at) -> set:
    return {b.key for b in at.button}


@pytest.fixture
def page(monkeypatch):
    """Arksidan med fejkad lagring — inget nätverk; 💾 räknas i saves, inget sparas på riktigt."""
    from streamlit.testing.v1 import AppTest
    import gist_storage
    import lukacs_ui
    import refresh_ui
    import screens_ui
    import storage

    saves: list = []

    def make(name: str, stores: dict, state=None, blob=None, opened=True, legacy=None):
        """opened: de andra arkens lager ligger redan i sessionen (ägaren har öppnat dem) — copy_stores läser bara
        sessionen. False: bara sidans eget lager laddas, som när ingen annan flik öppnats ännu."""
        monkeypatch.setattr(lukacs_ui, "_live_fx", lambda ccy: None)
        monkeypatch.setattr(gist_storage, "load_blob", lambda n, default=None: default)
        monkeypatch.setattr(refresh_ui, "load_refresh", lambda: blob or {})
        monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
        monkeypatch.setattr(storage, "load_json", lambda n, default=None: copy.deepcopy(stores.get(n, default)))
        monkeypatch.setattr(storage, "legacy_gist", legacy or (lambda f: None))
        own = {"Rick Rule": "producers", "Poängmodell": "scoring"}.get(name, "tiggre")
        if opened:
            pre = {}
            for n, data in stores.items():
                if n != own:
                    pre[n] = copy.deepcopy(data)
                    pre[f"_storage_clean_{n}"] = storage._fingerprint(data)
            state = {**pre, **(state or {})}

        def _save(n):
            saves.append(n)
            return storage.SaveResult(n, "abc1234def", "https://x", "2026-12-19T10:00:00Z")
        monkeypatch.setattr(storage, "save_session", _save)

        def app(name, root):
            import sys as _s
            _s.path.insert(0, root)
            if name == "Rick Rule":
                import producers
                producers.render_producers_page(producers.SHEET_RULE)
            elif name == "Poängmodell":
                import scoring
                scoring.render_scoring_page()
            else:
                import tiggre as _t
                _t.render_tiggre_page()
        at = AppTest.from_function(app, args=(name, ROOT), default_timeout=120)
        for k, v in (state or {}).items():
            at.session_state[k] = v
        at.run()
        assert not at.exception, at.exception
        return at

    make.saves = saves
    return make


def _click(at, key: str):
    at.button(key=key).click().run()
    assert not at.exception, at.exception


def _dirty(at, name: str) -> bool:
    import storage
    clean = at.session_state[f"_storage_clean_{name}"]
    return storage._fingerprint(at.session_state[name]) != clean


def _rick_rule_page(page):
    """Rick Rule-kortet (position 3 % → DS, AQS och CSM) med DS 0 på Runway och Bear-FCF 0; Poängmodellens
    Durrett-kort har DS och CSM, Tiggre-kortet AQS."""
    rule = _rule(position_pct=3.0, ds_runway=0, csm={"Bear": {"fcf_musd": 0.0}})
    dur = _durrett(csm=copy.deepcopy(MATRIX), is_core=True, secured_cash=True, **DS_DONE)
    stores = _stores([rule], durrett=[dur], cands=[_cand(**AQS_DONE)])
    return page("Rick Rule", stores), rule


def test_rick_rule_card_shows_one_line_per_block_and_writes_nothing_on_open(page):
    at, rule = _rick_rule_page(page)
    keys = _buttons(at)
    assert {"rf_offer_cc_ds_p1", "rf_offer_cc_aqs_p1", "rf_offer_cc_csm_p1"} <= keys
    md = _md(at)
    assert ("Kopiera DS från Durrett-kortet i Poängmodellen (DS 6/10, 2026-11-02): Capex-gap 1 · Teckningsoptioner 0 "
            "· Aktier 3 år 1 · Historik 2 — bara delfrågor som är tomma här") in md
    assert "Kopiera AQS från Tiggre-kortet (AQS 10/16, 2026-12-01): " in md
    assert "Kopiera CSM från Durrett-kortet i Poängmodellen (producent, 2026-11-02): Bear: pris 1 800 USD/oz" in md
    # att öppna skriver ingenting här ('fv' är Lukacs FV-modulens tomma dict, som render_fv lägger i raden sedan förut)
    assert {k: v for k, v in at.session_state["producers"]["producers"][0].items() if k != "fv"} == rule
    assert not page.saves
    assert not [k for k in keys if str(k).startswith("rf_all_")]                  # aldrig i 'Använd alla'


def test_rick_rule_ds_only_card_is_clean_on_open_and_dirty_after_use(page):
    rule = _rule(ds_runway=0)                                    # ingen position: bara DS, ingen FV-modul
    at = page("Rick Rule", _stores([rule], durrett=[_durrett(**DS_DONE)]))
    assert "rf_offer_cc_ds_p1" in _buttons(at)
    assert {"rf_offer_cc_aqs_p1", "rf_offer_cc_csm_p1"}.isdisjoint(_buttons(at))  # blocken ritas inte
    assert at.session_state["producers"]["producers"][0] == rule and not _dirty(at, "producers")
    _click(at, "rf_offer_cc_ds_p1")
    row = at.session_state["producers"]["producers"][0]
    assert row == {**rule, **DS_DONE, "ds_runway": 0}
    assert _dirty(at, "producers") and not page.saves


def test_rick_rule_use_writes_only_empty_subquestions_in_the_session(page):
    at, _rule_row = _rick_rule_page(page)
    _click(at, "rf_offer_cc_ds_p1")
    row = at.session_state["producers"]["producers"][0]
    assert {k: row.get(k) for k in DS_DONE} == {**DS_DONE, "ds_runway": 0}         # Runway 0 står kvar
    assert at.selectbox(key="ds_p1_ds_capex").value == 1 and at.selectbox(key="ds_p1_ds_runway").value == 0
    assert not page.saves                                                         # sessionen, inte GitHub
    assert "rf_offer_cc_ds_p1" not in _buttons(at)                                # inget kvar att skriva

    _click(at, "rf_offer_cc_aqs_p1")
    row = at.session_state["producers"]["producers"][0]
    assert {k: row.get(k) for k in AQS_DONE} == AQS_DONE
    assert at.selectbox(key="aqs_p1_aqs_kostnad").value == 2

    _click(at, "rf_offer_cc_csm_p1")
    row = at.session_state["producers"]["producers"][0]
    assert row["csm"]["Bear"] == {"fcf_musd": 0.0, "price": 1800.0}               # FCF 0 är ett svar
    assert row["csm"]["Base"] == {"price": 2400.0, "fcf_musd": 120.0}
    assert "Djup bear" not in row["csm"] and "bear_survival" not in row["csm"]
    assert not row.get("is_core") and not row.get("secured_cash")                 # Bara du: aldrig kopierat
    assert at.number_input(key="csm_p1_Base_fcf").value == 120.0
    assert "rf_offer_cc_csm_p1" not in _buttons(at) and not page.saves

    _click(at, "save_producers")                                                  # 💾 sparar
    assert page.saves == ["producers"]


def test_csm_use_never_overwrites_a_number_you_just_typed(page):
    at, _rule_row = _rick_rule_page(page)
    at.number_input(key="csm_p1_Base_fcf").set_value(95.0)
    _click(at, "rf_offer_cc_csm_p1")                                             # samma omritning som skrivningen
    row = at.session_state["producers"]["producers"][0]
    assert row["csm"]["Base"]["fcf_musd"] == 95.0 and row["csm"]["Base"]["price"] == 2400.0
    assert at.number_input(key="csm_p1_Base_fcf").value == 95.0


def test_scoring_card_copies_ds_from_the_rick_rule_card(page):
    import scoring
    rule = _rule(**DS_DONE)
    stores = _stores([rule], durrett=[_durrett(ds_historik=1)])
    at = page("Poängmodell", stores, state={scoring.WHICH_KEY: scoring.WHICH_FOR["durrett"]})
    assert ("Kopiera DS från Rick Rule-kortet (DS 6/10, 2026-10-01): Runway 2 · Capex-gap 1 · Teckningsoptioner 0 · "
            "Aktier 3 år 1 — bara delfrågor som är tomma här") in _md(at)
    assert at.session_state["scoring"]["durrett"][0] == _durrett(ds_historik=1) and not _dirty(at, "scoring")
    _click(at, "rf_offer_cc_ds_d1")
    row = at.session_state["scoring"]["durrett"][0]
    assert {k: row.get(k) for k in DS_DONE} == {**DS_DONE, "ds_historik": 1}
    assert _dirty(at, "scoring") and not _dirty(at, "producers") and not page.saves
    assert at.session_state["producers"]["producers"][0] == rule                  # källkortet orört


def test_tiggre_card_copies_aqs_and_developer_csm_without_prices(page):
    rule = _rule(csm_kind=ctl.DEVELOPER, secured_cash=True, aqs_kostnad=1,
                 csm={"Base": {"price": 2400.0, "nav_musd": 400.0, "financing_need": 120.0}, "bear_survival": False})
    cand = _cand(ticker="EXA.ST")
    at = page("Tiggre", _stores([rule], cands=[cand]))
    keys = _buttons(at)
    assert {"rf_offer_cc_aqs_c1", "rf_offer_cc_csm_c1"} <= keys and "rf_offer_cc_ds_c1" not in keys
    md = _md(at)
    assert ("Kopiera CSM från Rick Rule-kortet (utvecklare, 2026-10-01): Base: NAV 400 MUSD, Fin.behov 120 MUSD — "
            "bara tomma rutor. Kärninnehav, säkrad kassa och Överlever Bear? kopieras aldrig. Råvarupriserna följer "
            "inte med: råvaran saknas eller skiljer sig på korten.") in md
    assert at.session_state["tiggre"]["candidates"][0] == cand and not _dirty(at, "tiggre")
    _click(at, "rf_offer_cc_csm_c1")
    _click(at, "rf_offer_cc_aqs_c1")
    c = at.session_state["tiggre"]["candidates"][0]
    assert c["csm"] == {"Base": {"nav_musd": 400.0, "financing_need": 120.0}}
    assert c["aqs_kostnad"] == 1 and "secured_cash" not in c and "is_core" not in c
    assert _dirty(at, "tiggre") and not page.saves


def test_the_copy_line_is_drawn_by_the_block_renderers_only():
    """Ingen ändring i hur kontrollerna räknas: kopian är bara en rad med Använd i render_ds/render_aqs/render_csm."""
    import inspect
    for fn in (controls_ui.render_ds, controls_ui.render_aqs):
        assert "_copy_offer(" in inspect.getsource(fn)
    assert "_csm_copy_offer(" in inspect.getsource(controls_ui.render_csm)
    assert "bulk" not in inspect.getsource(controls_ui._copy_offer).split('"""')[-1]
    assert "bulk" not in inspect.getsource(controls_ui._csm_copy_offer).split('"""')[-1]


# ── 'Använd alla' ────────────────────────────────────────────────────────────
def _popovers(at) -> dict:
    """{etikett: texten i popovern} på EXA.ST-kortet — AppTest ritar innehållet även när popovern är stängd."""
    node = next(e for e in at.expander if e.label.startswith("EXA.ST"))
    out: dict = {}

    def walk(n):
        for ch in (getattr(n, "children", None) or {}).values():
            if getattr(ch, "type", None) == "popover":
                out[ch.proto.popover.label] = " ".join(m.value for m in ch.markdown)
            walk(ch)
    walk(node)
    return out


def _listed(text: str) -> list:
    """Raderna ovanför 'Tas inte med' — det knappen skriver in."""
    return [html.unescape(t) for t in re.findall(r"• ([^<]+)</div>", text.split("Tas inte med")[0])]


BLOB = {"generated": "2026-12-17T05:00:00+00:00",
        "rows": {"producers:p1": {"ticker": "EXA.ST", "name": "Exempel Guld AB", "asof": "2026-12-17",
                                  "cash_musd": 10.0, "burn_musd": 20.0, "shares_growth_3y_pct": 30.0,
                                  "shares_growth_5y_pct": 80.0}}}


def test_the_copy_is_never_in_use_all_and_never_registered_in_card_scope(page):
    """Börsdatas tre DS-förslag står i 'Använd alla poängförslag'. Kopian registreras aldrig i kortets lista
    (card_scope): knappen tar med samma tre förslag med eller utan kopian, och kopian står inte under 'Tas inte med'
    — inte heller när det andra kortet säger något annat om en delfråga (Aktier 3 år 1 mot Börsdatas 2)."""
    alone = page("Rick Rule", _stores([_rule()]), blob=BLOB)
    before = _popovers(alone)["Använd alla poängförslag (3)"]
    src = _durrett(ds_runway=2, ds_aktier_3ar=1, ds_capex=0)
    at = page("Rick Rule", _stores([_rule()], durrett=[src]), blob=BLOB)
    assert "rf_offer_cc_ds_p1" in _buttons(at)
    text = _popovers(at)["Använd alla poängförslag (3)"]
    assert _listed(text) == _listed(before) and len(_listed(text)) == 3
    assert "Kopiera" not in html.unescape(text)
    assert at.session_state["producers"]["producers"][0] == _rule() and not page.saves
    import inspect
    for fn in (controls_ui._copy_offer, controls_ui._csm_copy_offer):
        body = inspect.getsource(fn).split('"""')[-1]
        assert "offer_fields(" not in body and "_register(" not in body and "refresh_ui.offer(" not in body


# ═════════════════════════════════════════════════════════════════════════════
#  4. Ditt eget val vinner — även i samma omritning som Använd
# ═════════════════════════════════════════════════════════════════════════════
def test_ds_line_drops_a_subquestion_you_just_answered_and_use_keeps_your_answer(page):
    at = page("Rick Rule", _stores([_rule()], durrett=[_durrett(**DS_DONE)]))
    at.selectbox(key="ds_p1_ds_capex").set_value(2).run()          # du svarar själv (kopian skulle ge 1)
    at.selectbox(key="ds_p1_ds_runway").set_value(0).run()         # 0 är ett svar
    md = _md(at)
    assert ("Kopiera DS från Durrett-kortet i Poängmodellen (DS 6/10, 2026-11-02): Teckningsoptioner 0 · "
            "Aktier 3 år 1 · Historik 2 — bara delfrågor som är tomma här") in md
    _click(at, "rf_offer_cc_ds_p1")
    row = at.session_state["producers"]["producers"][0]
    assert {k: row.get(k) for k in DS_DONE} == {**DS_DONE, "ds_capex": 2, "ds_runway": 0}
    assert at.selectbox(key="ds_p1_ds_capex").value == 2 and at.selectbox(key="ds_p1_ds_runway").value == 0
    assert "rf_offer_cc_ds_p1" not in _buttons(at) and not page.saves


def test_ds_and_aqs_use_never_overwrite_a_pick_made_in_the_same_rerun(page):
    """Valet och Använd i samma omritning: raden har inte fått valet än när klicket körs — rullgardinens state har."""
    at, _rule_row = _rick_rule_page(page)
    at.selectbox(key="ds_p1_ds_capex").set_value(2)
    at.selectbox(key="ds_p1_ds_warrants").set_value(1)
    _click(at, "rf_offer_cc_ds_p1")
    row = at.session_state["producers"]["producers"][0]
    assert {k: row.get(k) for k in DS_DONE} == {**DS_DONE, "ds_runway": 0, "ds_capex": 2, "ds_warrants": 1}
    at.selectbox(key="aqs_p1_aqs_management").set_value(2)
    at.selectbox(key="aqs_p1_aqs_kostnad").set_value(0)
    _click(at, "rf_offer_cc_aqs_p1")
    row = at.session_state["producers"]["producers"][0]
    assert {k: row.get(k) for k in AQS_DONE} == {**AQS_DONE, "aqs_management": 2, "aqs_kostnad": 0}
    assert at.selectbox(key="aqs_p1_aqs_management").value == 2 and at.selectbox(key="aqs_p1_aqs_kostnad").value == 0
    assert not page.saves


def test_ds_line_hides_when_your_own_picks_answer_everything(page):
    rule = _rule(ds_runway=0, ds_capex=1, ds_warrants=0)
    at = page("Rick Rule", _stores([rule], durrett=[_durrett(**DS_DONE)]))
    assert "rf_offer_cc_ds_p1" in _buttons(at)
    at.selectbox(key="ds_p1_ds_aktier_3ar").set_value(0).run()
    at.selectbox(key="ds_p1_ds_historik").set_value(0).run()
    assert "rf_offer_cc_ds_p1" not in _buttons(at) and "Kopiera DS" not in _md(at)


def test_csm_line_drops_a_box_you_just_typed(page):
    at, _rule_row = _rick_rule_page(page)
    at.number_input(key="csm_p1_Base_fcf").set_value(95.0).run()
    md = _md(at)
    assert "Base: pris 2 400 USD/oz · Bull" in md and "FCF 120 MUSD" not in md
    for s in ("Bear", "Base", "Bull"):
        at.number_input(key=f"csm_p1_{s}_price").set_value(1.0)
    at.number_input(key="csm_p1_Bull_fcf").set_value(1.0).run()
    assert "rf_offer_cc_csm_p1" not in _buttons(at) and "Kopiera CSM" not in _md(at)
    assert not page.saves


# ═════════════════════════════════════════════════════════════════════════════
#  5. Rena: 'answered' och tal som inte är svar
# ═════════════════════════════════════════════════════════════════════════════
def test_answered_counts_as_answered_in_the_pure_functions():
    row = _rule()
    st = _stores([row], durrett=[_durrett(csm=copy.deepcopy(MATRIX), **DS_DONE)])
    hit = cc.score_copy(row, st, cc.DS, answered={"ds_capex", "ds_runway"})
    assert hit.values == {"ds_warrants": 0, "ds_aktier_3ar": 1, "ds_historik": 2}
    assert cc.score_copy(row, st, cc.DS, answered=set(DS_DONE)) is None
    hit = cc.csm_copy(row, st, ctl.PRODUCER, answered={("Base", "fcf_musd"), ("Bear", "price")})
    assert ("Base", "fcf_musd") not in hit.values and ("Bear", "price") not in hit.values
    assert ("Base", "price") in hit.values and ("Bear", "fcf_musd") in hit.values
    assert row == _rule()


def test_bools_and_non_finite_numbers_are_never_copied():
    row = _rule()
    src = _durrett(ds_runway=True, ds_capex=False, ds_warrants=1.5, ds_historik=1,
                   csm={"Bear": {"price": True, "fcf_musd": float("inf")},
                        "Base": {"price": "1e400", "fcf_musd": False},
                        "Bull": {"price": float("nan"), "fcf_musd": 7.0}})
    hit = cc.score_copy(row, _stores([row], durrett=[src]), cc.DS)
    assert hit.values == {"ds_historik": 1}
    hit = cc.csm_copy(row, _stores([row], durrett=[src]), ctl.PRODUCER)
    assert hit.values == {("Bull", "fcf_musd"): 7.0}


# ═════════════════════════════════════════════════════════════════════════════
#  6. Att öppna ett ark laddar aldrig ett annat arks lager
# ═════════════════════════════════════════════════════════════════════════════
OTHER_FILES = ("scoring_data.json", "tiggre_data.json", "insider_data.json")


def test_opening_rick_rule_never_loads_another_sheets_store_and_leaves_nothing_unsaved(page):
    """copy_stores läser bara sessionen. Den gamla Gisten har de andra arkens filer (som i CI, där den går att nå):
    att öppna Rick Rule frågar aldrig efter dem, lägger inga andra lager i sessionen och visar ingen kopierad rad."""
    rule = _rule(position_pct=3.0)
    old = _stores(durrett=[_durrett(csm=copy.deepcopy(MATRIX), **DS_DONE)], cands=[_cand(**AQS_DONE)])
    by_file = dict(zip(OTHER_FILES, (old["scoring"], old["tiggre"], old["insider"])))
    asked: list = []

    def legacy(filename):
        asked.append(filename)
        return copy.deepcopy(by_file.get(filename))

    at = page("Rick Rule", {"producers": _stores([rule])["producers"]}, opened=False, legacy=legacy)
    assert not [f for f in asked if f in OTHER_FILES]
    for name in ("scoring", "tiggre", "insider"):
        assert name not in at.session_state and f"_storage_clean_{name}" not in at.session_state
    assert not [k for k in _buttons(at) if str(k).startswith("rf_offer_cc_")] and "Kopiera " not in _md(at)
    assert {k: v for k, v in at.session_state["producers"]["producers"][0].items() if k != "fv"} == rule
    assert not page.saves


def test_the_line_appears_once_the_other_sheet_is_in_the_session(page):
    """Samma kort: när ägaren har öppnat Poängmodellen (lagret ligger i sessionen) syns raden — inget laddas här."""
    rule = _rule(ds_runway=0)
    other = _stores(durrett=[_durrett(**DS_DONE)])["scoring"]
    at = page("Rick Rule", {"producers": _stores([rule])["producers"]}, opened=False)
    assert "rf_offer_cc_ds_p1" not in _buttons(at)
    import storage
    at.session_state["scoring"] = copy.deepcopy(other)
    at.session_state["_storage_clean_scoring"] = storage._fingerprint(other)
    at.run()
    assert not at.exception, at.exception
    assert "rf_offer_cc_ds_p1" in _buttons(at)
    assert "Kopiera DS från Durrett-kortet i Poängmodellen (DS 6/10, 2026-11-02): " in _md(at)
    assert at.session_state["producers"]["producers"][0] == rule and not _dirty(at, "producers")
    assert not _dirty(at, "scoring") and not page.saves
