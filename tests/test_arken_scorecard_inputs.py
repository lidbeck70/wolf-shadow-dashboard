"""
Arken våg 2, PR 10 — allt Scorecarden kräver går att fylla i på kortet.

Över 2 % av totalen kräver Scorecarden AQS och CSM (och DS för Royalty C oavsett storlek), men Royalty C-kortet ritade
ingen av dem och Poängmodellens kort bara DS. Nu ritar Royalty C DS, AQS och CSM och Poängmodellen AQS och CSM, med
samma controls_ui-renderare och samma expanders som Rick Rule och Tiggre — i raden och fälten Scorecarden läser
(scorecard.source_row → control_state). PR 9:s kopieringsrad följer med av sig själv.

Först bevisas att arkens egna domar inte påverkas: Royalty-signalen, Poängmodellens poäng, bedömning och hårda grind,
granskningens PASS/MANUAL/FAIL och kortets räknare är desamma med och utan kontrollerna ifyllda (de kan redan komma
in via ChatGPT-importen). Att öppna sidorna skriver ingenting och lämnar varje lager rent.

Scorecarden (flow-6(d)): 'Förslag: kryssa' under 'Trigger definierad …' (triggertexten är ifylld) och 'Position och
säljregel satta' (position > 0, säljregel satt, position_gaps tom), med underlaget och ett Använd — som _review_hint
och _screener_hint. Aldrig förkryssat, aldrig i 'Använd alla förslag'.

Granskningens följdfynd: ett sparat negativt tal i blockens rutor med golvet 0 fäller inte längre sidan (visas tomt
med 'Sparat men negativt', raden orörd), och förslaget under positionen säger när positionen är över strategins tak.

Påhittade bolag (EXA.ST 'Exempel Guld AB', EXB.TO 'Exempel Silver Corp', EXR.ST 'Exempel Royalty AB'), inget nätverk.
"""
import copy
import html
import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import controls as ctl                                    # noqa: E402
import producers as prod                                  # noqa: E402
import review_link                                        # noqa: E402
import scorecard as sc                                    # noqa: E402
import scoring as sco                                     # noqa: E402
from review import catalog                                # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# P/NAV 12,5 % över egen botten, EV/EBITDA under egen median och växande GEO per aktie → KÖPLÄGE
ROY = {"id": "y1", "ticker": "EXR.ST", "name": "Exempel Royalty AB", "level": 2, "date": "2026-11-20",
       "pnav_now": 0.9, "pnav_bottom": 0.8, "ev_now": 12.0, "ev_median": 14.0, "geo_now": 0.0021, "geo_3y": 0.0018}
SPR = {"id": "s1", "ticker": "EXB.TO", "name": "Exempel Silver Corp", "commodity": "Silver", "date": "2026-11-02",
       "cash": 30.0, "burn": 10.0, "factors": {"balans": 2, "vardering": 2, "tillvaxt": 1, "agare": 2, "havstang": 1}}
DUR = {"id": "d1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Guld", "date": "2026-11-02",
       "mcap": 100.0, "profit": 20.0, "moz": 1.5,
       "factors": {"balans": 2, "vardering": 2, "tillvaxt": 2, "agare": 1, "havstang": 1}}
RULE = {"id": "p1", "ticker": "EXR.ST", "name": "Exempel Royalty AB", "commodity": "Guld", "date": "2026-10-01"}

DS_DONE = {"ds_runway": 0, "ds_capex": 1, "ds_warrants": 0, "ds_aktier_3ar": 1, "ds_historik": 0}     # DS 2/10
AQS_DONE = {"aqs_kostnad": 2, "aqs_livslangd": 1, "aqs_metallurgi": 2, "aqs_capex": 1, "aqs_jurisdiktion": 1,
            "aqs_infrastruktur": 2, "aqs_management": 0, "aqs_expansion": 1}                      # AQS 10/16
CSM_DONE = {"csm": {"Bear": {"price": 1800.0, "fcf_musd": 40.0}, "Base": {"price": 2400.0, "fcf_musd": 120.0},
                    "Bull": {"price": 3000.0, "fcf_musd": 220.0}, "bear_survival": True},
            "secured_cash": True, "is_core": False, "csm_kind": ctl.PRODUCER}
CONTROLS = {**DS_DONE, **AQS_DONE, **copy.deepcopy(CSM_DONE), "fully_diluted_shares": 210.0,
            "fin_catalyst_text": "Riktad emission", "fin_catalyst_date": "2099-03"}


def _filled(row: dict, **extra) -> dict:
    return {**copy.deepcopy(row), **copy.deepcopy(CONTROLS), **extra}


def _stores(rule=(), royalty=(), sprott=(), durrett=(), cands=(), signals=()) -> dict:
    return {"producers": {"producers": list(rule), "royalty": list(royalty)},
            "scoring": {"sprott": list(sprott), "durrett": list(durrett)},
            "tiggre": {"candidates": list(cands), "positions": [], "closed": [], "parked": []},
            "insider": {"signals": list(signals)}}


# ═════════════════════════════════════════════════════════════════════════════
#  1. Arkens egna domar påverkas inte av DS, AQS eller CSM (rena)
# ═════════════════════════════════════════════════════════════════════════════
def _royalty_view(row: dict) -> tuple:
    r = prod.ranked_royalty([row])[0]
    return (prod.royalty_signal(row), r["verdict"], r["discount"], r["median"], r["geo"], prod.royalty_head(r),
            prod.royalty_verdict_html(None, r["verdict"]), prod.strip_words([r], prod.SHEET_ROYALTY),
            review_link._royalty_review(row), catalog.progress("royalty", row)[:2],
            [f.path for f in catalog.fields_for("royalty", row)])


def test_the_royalty_signal_head_review_and_counter_ignore_ds_aqs_and_csm():
    before = _royalty_view(copy.deepcopy(ROY))
    assert before[0].label == prod.R_BUY and before[8][0] == "PASS"
    assert _royalty_view(_filled(ROY)) == before
    # även med DS 6+ utan katalysator och en Bear som inte överlevs: signalen är arkets egen
    worst = _filled(ROY, ds_runway=2, ds_capex=2, ds_historik=2, fin_catalyst_text="", fin_catalyst_date="",
                    csm={"Bear": {"price": 1000.0, "fcf_musd": -50.0}}, secured_cash=False, aqs_kostnad=0)
    assert _royalty_view(worst) == before


def _scoring_view(row: dict, key: str) -> tuple:
    r = sco.ranked([row], key)[0]
    return (sco.total_score(row.get("factors", {})), sco.gated_verdict(key, row), r["score"], r["verdict"],
            r["gate"], ctl.ds_blocks_buy(row), ctl.ds_note(row), review_link._REVIEWERS[key](row),
            catalog.progress(key, row)[:2], [f.path for f in catalog.fields_for(key, row)])


@pytest.mark.parametrize("key,row", [(sco.SPROTT, SPR), (sco.DURRETT, DUR)])
def test_the_scoring_score_verdict_gate_and_review_ignore_aqs_and_csm(key, row):
    before = _scoring_view(copy.deepcopy(row), key)
    assert before[3] == sco.CORE
    filled = {**copy.deepcopy(row), **copy.deepcopy(AQS_DONE), **copy.deepcopy(CSM_DONE)}
    assert _scoring_view(filled, key) == before
    worst = {**filled, "csm": {"Bear": {"price": 10.0, "fcf_musd": -80.0}}, "secured_cash": False,
             **{k: 0 for k in AQS_DONE}}                                        # AQS 0/16 = PASS-bandet
    assert _scoring_view(worst, key) == before


def test_the_scorecard_reads_the_controls_from_the_royalty_and_scoring_rows():
    """Fälten kortet skriver är de Scorecarden läser: source_row(entry, strategi) → control_state/control_gaps."""
    stores = _stores(royalty=[copy.deepcopy(ROY)], sprott=[copy.deepcopy(SPR)])
    entries = {e["ticker"]: e for e in sc.collect(sc.sources_from_stores(stores))}
    assert sc.control_gaps(entries["EXR.ST"], 3.0, "royalty") == [
        "DS är inte bedömd", "AQS är inte bedömd", "CSM är inte ifylld för alla scenarier"]
    assert sc.control_gaps(entries["EXR.ST"], None, "royalty") == ["DS är inte bedömd"]   # DS alltid för Royalty
    assert sc.control_gaps(entries["EXB.TO"], 3.0, "sprott") == [
        "DS är inte bedömd", "AQS är inte bedömd", "CSM är inte ifylld för alla scenarier"]

    stores["producers"]["royalty"][0].update(copy.deepcopy(CONTROLS))
    stores["scoring"]["sprott"][0].update(copy.deepcopy(CONTROLS))
    entries = {e["ticker"]: e for e in sc.collect(sc.sources_from_stores(stores))}
    for ticker, strategy in (("EXR.ST", "royalty"), ("EXB.TO", "sprott")):
        state = sc.control_state(entries[ticker], 3.0, strategy)
        assert (state["ds"], state["aqs"], state["csm_complete"], state["csm_flag"]) == (2, 10, True, False)
        assert sc.control_gaps(entries[ticker], 3.0, strategy) == []


# ═════════════════════════════════════════════════════════════════════════════
#  2. Sidorna (AppTest) — blocken ritas, inget skrivs vid öppning, fälten landar där Scorecarden läser
# ═════════════════════════════════════════════════════════════════════════════
def _md(node) -> str:
    return html.unescape(" ".join(m.value for m in node.markdown))


def _captions(node) -> str:
    return html.unescape(" ".join(c.value for c in node.caption))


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

    def make(name: str, stores: dict, state=None, blob=None):
        monkeypatch.setattr(lukacs_ui, "_live_fx", lambda ccy: None)
        monkeypatch.setattr(gist_storage, "load_blob", lambda n, default=None: default)
        monkeypatch.setattr(refresh_ui, "load_refresh", lambda: blob or {})
        monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
        monkeypatch.setattr(storage, "load_json", lambda n, default=None: copy.deepcopy(stores.get(n, default)))
        monkeypatch.setattr(storage, "legacy_gist", lambda f: None)

        def _save(n):
            saves.append(n)
            return storage.SaveResult(n, "abc1234def", "https://x", "2026-12-19T10:00:00Z")
        monkeypatch.setattr(storage, "save_session", _save)

        def app(name, root):
            import sys as _s
            _s.path.insert(0, root)
            if name == "Royalty C":
                import producers
                producers.render_producers_page(producers.SHEET_ROYALTY)
            else:
                import scoring
                scoring.render_scoring_page()
        at = AppTest.from_function(app, args=(name, ROOT), default_timeout=120)
        for k, v in (state or {}).items():
            at.session_state[k] = v
        at.run()
        assert not at.exception, at.exception
        return at

    make.saves = saves
    return make


def _dirty(at) -> list:
    """Lagren i sessionen som avviker från det lästa (storage.dirty_stores, utan Streamlit-kontext)."""
    import storage
    prefix = "_storage_clean_"
    names = [k[len(prefix):] for k in at.session_state.filtered_state if k.startswith(prefix)]
    assert names, "inga lager lästa"
    return sorted(n for n in names if storage._fingerprint(at.session_state[n]) != at.session_state[prefix + n])


def _click(at, key: str):
    at.button(key=key).click().run()
    assert not at.exception, at.exception


def _scoring_state(key: str) -> dict:
    return {sco.WHICH_KEY: sco.WHICH_FOR[key]}


def _card(at, ticker: str):
    cards = [e for e in at.expander if e.label.startswith(f"{ticker} ")]
    assert len(cards) == 1, [e.label for e in at.expander]
    return cards[0]


def _blocks(card) -> list:
    """Kontrollblocken i kortet, i ritordning (card.expander tar med kortet självt och dess andra expanders)."""
    return [e.label for e in card.expander if e.label in BLOCKS]


BLOCKS = ["🧪 DS — utspädningsrisk", "⛏ AQS — tillgångskvalitet", "📉 CSM — råvarukänslighet"]


def test_the_royalty_card_draws_ds_aqs_and_csm_and_writes_nothing_on_open(page):
    at = page("Royalty C", _stores(royalty=[copy.deepcopy(ROY)]))
    card = _card(at, "EXR.ST")
    assert _blocks(card) == BLOCKS
    keys = {w.key for w in at.selectbox} | {w.key for w in at.number_input} | {w.key for w in at.checkbox}
    assert {f"ds_y1_{f.key}" for f in ctl.DS_FIELDS} <= keys              # samma nycklar som render_ds ger
    assert {f"aqs_y1_{f.key}" for f in ctl.AQS_FIELDS} <= keys
    assert {"csm_y1_kind", "csm_y1_core", "csm_y1_Bear_price", "csm_y1_Bear_fcf", "csm_y1_secured",
            "csm_y1_bearsurv", "ds_y1_fully_diluted_shares"} <= keys
    assert at.selectbox(key="csm_y1_kind").value == ctl.PRODUCER          # som Scorecarden läser en rad utan Typ
    assert "Scorecarden läser DS, AQS och CSM härifrån: DS krävs alltid, AQS och CSM när positionen där är över " \
           "2 % av totalen. Royaltysignalen räknar inte med dem, men Thor och Copiloten gör det." in _captions(card)
    for _ in range(2):                                                    # öppna och rita om: ingenting skrivs
        assert at.session_state["producers"]["royalty"] == [ROY]
        assert _dirty(at) == [] and not page.saves
        at.run()


def test_the_scoring_cards_draw_aqs_and_csm_after_ds_and_write_nothing_on_open(page):
    for key, row in ((sco.SPROTT, SPR), (sco.DURRETT, DUR)):
        at = page("Poängmodell", _stores(sprott=[copy.deepcopy(SPR)], durrett=[copy.deepcopy(DUR)]),
                  state=_scoring_state(key))
        card = _card(at, row["ticker"])
        assert _blocks(card) == BLOCKS                                     # DS som förut, sedan AQS och CSM
        rid = row["id"]
        assert at.selectbox(key=f"aqs_{rid}_aqs_kostnad").value == "–"
        assert at.selectbox(key=f"csm_{rid}_kind").value == ctl.PRODUCER
        assert at.number_input(key=f"csm_{rid}_Base_fcf").value is None
        assert "Scorecarden läser AQS och CSM härifrån: AQS och CSM krävs när positionen där är över 2 % av " \
               "totalen. Poängen och bedömningen räknar inte med dem, men Thor och Copiloten gör det." \
               in _captions(card)
        for _ in range(2):
            assert at.session_state["scoring"] == {"sprott": [SPR], "durrett": [DUR]}
            assert _dirty(at) == [] and not page.saves
            at.run()


def _top(card) -> str:
    """Kortets topp: räknaren, 'Saknas' och domen (rc.fill), som en sträng."""
    return html.unescape(card.markdown[0].value)


def test_the_royalty_head_counter_and_verdict_are_the_same_with_the_controls_filled(page):
    empty = page("Royalty C", _stores(royalty=[copy.deepcopy(ROY)]))
    full = page("Royalty C", _stores(royalty=[_filled(ROY)]))
    a, b = _card(empty, "EXR.ST"), _card(full, "EXR.ST")
    assert a.label == b.label == f"EXR.ST · nivå 2 · {prod.R_BUY}"
    assert _top(a) == _top(b) and prod.R_BUY in _top(a)
    assert full.selectbox(key="aqs_y1_aqs_kostnad").value == 2             # det ifyllda visas i blocken
    assert full.number_input(key="csm_y1_Base_fcf").value == 120.0
    assert full.session_state["producers"]["royalty"] == [_filled(ROY)] and _dirty(full) == []


@pytest.mark.parametrize("key,row", [(sco.SPROTT, SPR), (sco.DURRETT, DUR)])
def test_the_scoring_head_counter_and_verdict_are_the_same_with_aqs_and_csm_filled(page, key, row):
    filled = {**copy.deepcopy(row), **copy.deepcopy(AQS_DONE), **copy.deepcopy(CSM_DONE)}
    stores = {sco.SPROTT: lambda r: _stores(sprott=[r]), sco.DURRETT: lambda r: _stores(durrett=[r])}[key]
    empty = page("Poängmodell", stores(copy.deepcopy(row)), state=_scoring_state(key))
    full = page("Poängmodell", stores(filled), state=_scoring_state(key))
    a, b = _card(empty, row["ticker"]), _card(full, row["ticker"])
    assert a.label == b.label and sco.CORE in a.label
    assert _top(a) == _top(b)
    verdict = [m.value for m in a.markdown if f"/ {sco.MAX_SCORE}" in m.value]
    assert verdict and verdict == [m.value for m in b.markdown if f"/ {sco.MAX_SCORE}" in m.value]
    assert _dirty(full) == []


def test_a_typed_royalty_answer_lands_where_the_scorecard_reads_it_in_the_session_only(page):
    import storage
    at = page("Royalty C", _stores(royalty=[copy.deepcopy(ROY)]))
    at.selectbox(key="ds_y1_ds_runway").set_value(0).run()
    at.selectbox(key="aqs_y1_aqs_kostnad").set_value(2).run()
    for s, v in (("Bear", 40.0), ("Base", 120.0), ("Bull", 220.0)):
        at.number_input(key=f"csm_y1_{s}_fcf").set_value(v).run()
    assert not at.exception, at.exception
    row = at.session_state["producers"]["royalty"][0]
    assert row["ds_runway"] == 0 and row["aqs_kostnad"] == 2
    assert row["csm"] == {"Bear": {"price": None, "fcf_musd": 40.0}, "Base": {"price": None, "fcf_musd": 120.0},
                          "Bull": {"price": None, "fcf_musd": 220.0}}
    assert "csm_kind" not in row and "is_core" not in row                 # Typ och Kärninnehav: bara dina val
    assert _dirty(at) == ["producers"] and not page.saves                 # sessionen; 💾 sparar
    stores = {"producers": at.session_state["producers"]}
    entry = sc.collect(sc.sources_from_stores(stores))[0]
    state = sc.control_state(entry, 3.0, "royalty")
    assert (state["ds"], state["aqs"], state["csm_complete"], state["csm_flag"]) == (0, 2, True, False)
    assert sc.control_gaps(entry, 3.0, "royalty") == ["AQS 2/16 — PASS"]   # bara AQS-bandet kvar
    _click(at, "save_producers")
    assert page.saves == ["producers"] and storage is not None


def test_a_typed_scoring_aqs_and_csm_land_where_the_scorecard_reads_them(page):
    at = page("Poängmodell", _stores(durrett=[copy.deepcopy(DUR)]), state=_scoring_state(sco.DURRETT))
    at.selectbox(key="aqs_d1_aqs_metallurgi").set_value(1).run()
    at.selectbox(key="csm_d1_kind").set_value(ctl.DEVELOPER).run()
    at.number_input(key="csm_d1_Bear_need").set_value(30.0).run()
    assert not at.exception, at.exception
    row = at.session_state["scoring"]["durrett"][0]
    assert row["aqs_metallurgi"] == 1 and row["csm_kind"] == ctl.DEVELOPER
    assert row["csm"]["Bear"]["financing_need"] == 30.0
    assert _dirty(at) == ["scoring"] and not page.saves
    entry = sc.collect(sc.sources_from_stores({"scoring": at.session_state["scoring"]}))[0]
    state = sc.control_state(entry, 3.0, "durrett")
    assert state["aqs"] == 1 and state["csm_flag"] is True                # behov i Bear utan säkrad kassa: flaggan
    assert ctl.CSM_BEAR_FAIL in sc.control_gaps(entry, 3.0, "durrett")


def test_a_developer_type_already_on_the_row_opens_as_developer_and_is_never_rewritten(page):
    roy = {**copy.deepcopy(ROY), "csm_kind": ctl.DEVELOPER, "csm": {"Base": {"nav_musd": 400.0}}}
    at = page("Royalty C", _stores(royalty=[roy]))
    assert at.selectbox(key="csm_y1_kind").value == ctl.DEVELOPER
    assert at.number_input(key="csm_y1_Base_nav").value == 400.0
    assert at.session_state["producers"]["royalty"] == [roy] and _dirty(at) == []


def test_the_pr9_copy_line_follows_the_new_blocks(page):
    """Samma controls_ui-renderare: 'Kopiera DS/AQS/CSM från …' står i Royalty C-kortets nya block när bolagets Rick
    Rule-kort har dem — ett Använd per block, bara tomma delfrågor, bara i sessionen."""
    rule = {**copy.deepcopy(RULE), **DS_DONE, **AQS_DONE, "csm": {"Base": {"price": 2400.0, "fcf_musd": 120.0}}}
    at = page("Royalty C", _stores(rule=[rule], royalty=[copy.deepcopy(ROY)]))
    keys = _buttons(at)
    assert {"rf_offer_cc_ds_y1", "rf_offer_cc_aqs_y1", "rf_offer_cc_csm_y1"} <= keys
    md = _md(at)
    assert "Kopiera DS från Rick Rule-kortet (DS 2/10, 2026-10-01): " in md
    assert "Kopiera AQS från Rick Rule-kortet (AQS 10/16, 2026-10-01): " in md
    assert "Kopiera CSM från Rick Rule-kortet (producent, 2026-10-01): Base: FCF 120 MUSD" in md
    assert at.session_state["producers"]["royalty"] == [ROY] and _dirty(at) == []
    _click(at, "rf_offer_cc_aqs_y1")
    row = at.session_state["producers"]["royalty"][0]
    assert {k: row.get(k) for k in AQS_DONE} == AQS_DONE
    assert at.session_state["producers"]["producers"] == [rule]           # källkortet orört
    assert _dirty(at) == ["producers"] and not page.saves

    # Poängmodellens Durrett-kort får AQS-raden ur samma Rick Rule-kort (samma notering) — när Rick Rule-lagret
    # redan ligger i sessionen (ägaren har öppnat arket): kopieringsraden laddar aldrig ett annat arks lager
    import storage
    stores = _stores(rule=[{**rule, "ticker": "EXA.ST"}], durrett=[copy.deepcopy(DUR)])
    opened = {"producers": copy.deepcopy(stores["producers"]),
              "_storage_clean_producers": storage._fingerprint(stores["producers"])}
    at = page("Poängmodell", stores, state=_scoring_state(sco.DURRETT))
    assert "rf_offer_cc_aqs_d1" not in _buttons(at)                     # Rick Rule inte öppnat: ingen rad än
    at = page("Poängmodell", stores, state={**_scoring_state(sco.DURRETT), **opened})
    assert {"rf_offer_cc_aqs_d1", "rf_offer_cc_csm_d1"} <= _buttons(at)


# ═════════════════════════════════════════════════════════════════════════════
#  3. Scorecarden: 'Förslag: kryssa' under trigger- och position/säljregel-grinden (flow-6(d))
# ═════════════════════════════════════════════════════════════════════════════
SC_RULE = {"id": "a1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Koppar", "nd_ebitda": 0.5,
           "date": "2026-10-01"}
SC_DEBT = {"id": "a2", "ticker": "EXD.ST", "name": "Exempel Skuld AB", "commodity": "Koppar", "nd_ebitda": 2.0,
           "date": "2026-10-01"}
EXA = sc.collect({"producenter": [SC_RULE]})[0]
EXD = sc.collect({"producenter": [SC_DEBT]})[0]
SELL = "Sälj när tesen är klar"
CARD = {"strategy": "producenter", "position_pct_total": 1.5, "trigger": "Borrsvar (2099-02)", "sell_rule": SELL}


def test_the_trigger_evidence_is_the_trigger_text_and_nothing_else():
    assert sc.trigger_gate_evidence({}) is None
    assert sc.trigger_gate_evidence({"trigger": "   "}) is None
    assert sc.trigger_gate_evidence(None) is None
    assert sc.trigger_gate_evidence(CARD) == "Trigger / katalysator ovan är ifylld"   # texten står i rutan ovan


def test_the_sell_evidence_needs_a_position_a_sell_rule_and_no_position_gap():
    assert sc.sell_gate_evidence(EXA, CARD) == "Position 1,5 % av totalen och Vald säljregel ovan är satta"
    for bad in ({"position_pct_total": 0.0}, {"position_pct_total": None}, {"sell_rule": " "}, {"sell_rule": None}):
        assert sc.sell_gate_evidence(EXA, {**CARD, **bad}) is None, bad
    # skulden halverar taket (4 % → 2 %): inom taket står det med, över taket (position_gaps) inget förslag
    assert sc.deleveraging_cap(EXD, CARD) == 2.0
    assert sc.sell_gate_evidence(EXD, CARD) == ("Position 1,5 % av totalen (inom skuldregelns halverade tak 2 %) och "
                                                "Vald säljregel ovan är satta")
    over = {**CARD, "position_pct_total": 3.0}
    assert sc.position_gaps(EXD, over) and sc.sell_gate_evidence(EXD, over) is None


def test_the_gate_hints_never_join_the_bulk_and_the_gate_computation_is_unchanged():
    assert sc.ALL_HINT_FIELDS == ("valuation", "trigger")
    assert set(sc.GATE_HINT) == {"trigger_definierad", "position_saljregel"}
    data, cards = {"cards": {}}, {}
    import streamlit
    from unittest import mock
    with mock.patch.object(streamlit, "session_state", {}):
        sc._use_card_all(data, cards, EXA, "producenter",
                         (("trigger_definierad", True, "k1"), ("position_saljregel", True, "k2"),
                          ("trigger", "Borrsvar (2099-02)", "k3")))
    assert cards[EXA["key"]] == {"strategy": "producenter", "trigger": "Borrsvar (2099-02)"}   # inga kryss
    # gate_state räknar grindarna som förut: ett förslag är inget kryss
    state = sc.gate_state(CARD, EXA)
    assert state["checks"]["trigger_definierad"] is False and state["checks"]["position_saljregel"] is False


SC_STORES = {
    "producers": {"producers": [SC_RULE, SC_DEBT], "royalty": []},
    "scoring": {"sprott": [], "durrett": []},
    "insider": {"signals": []},
    "tiggre": {"candidates": [], "positions": [], "closed": [], "parked": []},
    "scorecard": {"cards": {EXA["key"]: dict(CARD), EXD["key"]: {**CARD, "position_pct_total": 3.0}}},
}


@pytest.fixture
def scpage(monkeypatch):
    """Scorecarden ur en fejkad lagring (storage.load_json) — inget GitHub, ingen Gist, ingen sifferuppdatering."""
    from streamlit.testing.v1 import AppTest
    import gist_storage
    import refresh_ui
    import screens_ui
    import storage

    saves: list = []

    def make(stores: dict):
        monkeypatch.setattr(gist_storage, "load_blob", lambda *a, **k: None)
        monkeypatch.setattr(refresh_ui, "load_refresh", lambda: {})
        monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
        monkeypatch.setattr(storage, "load_json", lambda n, default=None: copy.deepcopy(stores.get(n, default)))
        monkeypatch.setattr(storage, "legacy_gist", lambda f: None)
        monkeypatch.setattr(storage, "save_session", lambda n: saves.append(n))

        def app(root):
            import sys as _s
            _s.path.insert(0, root)
            import scorecard as s
            s.render_scorecard_page()
        at = AppTest.from_function(app, args=(ROOT,), default_timeout=120)
        at.run()
        assert not at.exception, at.exception
        return at

    make.saves = saves
    return make


def _sc_card(at, ticker: str):
    cards = [e for e in at.expander if re.match(rf"^\W*\s*{re.escape(ticker)} ", e.label)]
    assert len(cards) == 1, [e.label for e in at.expander]
    return cards[0]


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def test_the_scorecard_shows_one_use_per_gate_with_its_evidence_and_ticks_nothing_on_open(scpage):
    at = scpage(copy.deepcopy(SC_STORES))
    k = EXA["key"]
    card = _sc_card(at, "EXA.ST")
    labels = {b.key: b.label for b in card.button}
    assert labels[f"sc_usegtrig_{k}"] == "Använd" and labels[f"sc_usegpos_{k}"] == "Använd"
    text = _captions(card)
    assert "🤖 Förslag: kryssa — Trigger / katalysator ovan är ifylld — inte kryssat." in text
    assert "🤖 Förslag: kryssa — Position 1,5 % av totalen och Vald säljregel ovan är satta — inte kryssat." in text
    for _ in range(2):                                                    # öppna och rita om: inget kryssas
        assert at.checkbox(key=f"sc_g_{k}_trigger_definierad").value is False
        assert at.checkbox(key=f"sc_g_{k}_position_saljregel").value is False
        assert _same(at.session_state["scorecard"], SC_STORES["scorecard"]) and _dirty(at) == []
        at.run()
    assert not scpage.saves
    # aldrig i 'Använd alla förslag': popovern (om den ritas) listar inte grindarna
    for node in card.children.values():
        if getattr(node, "type", None) == "popover":
            assert "kryssa" not in " ".join(m.value for m in node.markdown)


def test_use_ticks_exactly_that_gate_in_the_session_and_the_line_goes_away(scpage):
    at = scpage(copy.deepcopy(SC_STORES))
    k = EXA["key"]
    _click(at, f"sc_usegtrig_{k}")
    c = at.session_state["scorecard"]["cards"][k]
    assert c["trigger_definierad"] is True and not c.get("position_saljregel")
    assert at.checkbox(key=f"sc_g_{k}_trigger_definierad").value is True
    assert f"sc_usegtrig_{k}" not in _buttons(at) and f"sc_usegpos_{k}" in _buttons(at)
    _click(at, f"sc_usegpos_{k}")
    c = at.session_state["scorecard"]["cards"][k]
    assert c["position_saljregel"] is True and at.checkbox(key=f"sc_g_{k}_position_saljregel").value is True
    assert f"sc_usegpos_{k}" not in _buttons(at)
    assert {kk: v for kk, v in c.items() if kk not in ("trigger_definierad", "position_saljregel")} == CARD
    assert _dirty(at) == ["scorecard"] and not scpage.saves                # sessionen; 💾 sparar
    assert at.session_state["scorecard"]["cards"][EXD["key"]] == {**CARD, "position_pct_total": 3.0}


def test_no_sell_hint_over_the_halved_cap_and_no_hint_without_the_evidence(scpage):
    stores = copy.deepcopy(SC_STORES)
    stores["scorecard"]["cards"][EXA["key"]] = {"strategy": "producenter", "position_pct_total": 0.0,
                                                "trigger": "", "sell_rule": SELL}
    at = scpage(stores)
    keys = _buttons(at)
    d = EXD["key"]
    assert f"sc_usegtrig_{d}" in keys and f"sc_usegpos_{d}" not in keys    # 3 % över skuldens tak 2 %
    assert "Position 3 % av totalen överstiger taket 2 %" in _md(_sc_card(at, "EXD.ST"))
    a = EXA["key"]
    assert f"sc_usegtrig_{a}" not in keys and f"sc_usegpos_{a}" not in keys   # tom trigger, position 0
    # ett kryssat steg får inget förslag
    stores = copy.deepcopy(SC_STORES)
    stores["scorecard"]["cards"][a].update(trigger_definierad=True, position_saljregel=True)
    at = scpage(stores)
    assert not {f"sc_usegtrig_{a}", f"sc_usegpos_{a}"} & _buttons(at)


def test_a_trigger_typed_in_this_run_gets_its_line_in_the_same_run(scpage):
    stores = copy.deepcopy(SC_STORES)
    stores["scorecard"]["cards"][EXA["key"]] = {"strategy": "producenter"}
    at = scpage(stores)
    a = EXA["key"]
    assert f"sc_usegtrig_{a}" not in _buttons(at)
    at.text_input(key=f"sc_trig_{a}").set_value("Tillståndet (2099-05)").run()
    assert not at.exception, at.exception
    assert f"sc_usegtrig_{a}" in _buttons(at)
    assert "Förslag: kryssa — Trigger / katalysator ovan är ifylld" in _captions(_sc_card(at, "EXA.ST"))
    assert at.checkbox(key=f"sc_g_{a}_trigger_definierad").value is False


# ═════════════════════════════════════════════════════════════════════════════
#  4. Granskningens följdfynd: sparade negativa tal i rutor med golvet 0, positionen över strategins tak
# ═════════════════════════════════════════════════════════════════════════════
NEG = {"fully_diluted_shares": -1.0, "csm": {"Bear": {"price": -5.0, "fcf_musd": 10.0}}}
NEG_DEV = {"csm_kind": ctl.DEVELOPER, "csm": {"Base": {"financing_need": -3.0, "nav_musd": 50.0}}}


@pytest.mark.parametrize("name,stores,store,state,notes", [
    ("Royalty C", _stores(royalty=[{**ROY, **NEG}]), "producers", None,
     ("Fullt utspätt antal aktier -1", "Råvarupris (Bear) -5")),
    ("Royalty C", _stores(royalty=[{**ROY, **NEG_DEV}]), "producers", None, ("Fin.behov MUSD (Base) -3",)),
    ("Poängmodell", _stores(sprott=[{**SPR, **NEG}]), "scoring", _scoring_state(sco.SPROTT),
     ("Fullt utspätt antal aktier -1", "Råvarupris (Bear) -5")),
    ("Poängmodell", _stores(durrett=[{**DUR, **NEG_DEV}]), "scoring", _scoring_state(sco.DURRETT),
     ("Fin.behov MUSD (Base) -3",)),
])
def test_a_stored_negative_in_a_floor_box_neither_crashes_nor_is_written_on_open(
        page, name, stores, store, state, notes):
    """Ett sparat negativt tal i en ruta med golvet 0 (DS:s aktieantal, CSM:s råvarupris och finansieringsbehov)
    fällde hela arksidan när blocken ritades. Nu visas rutan tom med 'Sparat men negativt', som arkens egna rutor
    (tests/test_crash_guards.py), och raden är orörd — talet står kvar tills du skriver in ett annat."""
    at = page(name, copy.deepcopy(stores), state=state)                   # page: inget undantag
    for _ in range(2):                                                    # öppna och rita om
        assert at.session_state[store] == stores[store]
        assert _dirty(at) == [] and not page.saves
        at.run()
        assert not at.exception, at.exception
    text = _captions(at)
    assert "Sparat men negativt — visas inte i rutan (golvet 0): " in text
    assert all(n in text for n in notes), text
    rid = (stores[store].get("royalty") or stores[store].get("sprott") or stores[store].get("durrett"))[0]["id"]
    shown = [f"ds_{rid}_fully_diluted_shares", f"csm_{rid}_Bear_price"] if "Bear" in str(notes) else \
        [f"csm_{rid}_Base_need"]
    assert all(at.number_input(key=k).value is None for k in shown)


def test_typing_beside_a_stored_negative_keeps_it_and_typing_in_its_box_replaces_it(page):
    at = page("Royalty C", _stores(royalty=[{**copy.deepcopy(ROY), **copy.deepcopy(NEG)}]))
    at.number_input(key="csm_y1_Bear_fcf").set_value(20.0).run()          # en annan ruta i samma scenario
    assert not at.exception, at.exception
    row = at.session_state["producers"]["royalty"][0]
    assert row["csm"] == {"Bear": {"price": -5.0, "fcf_musd": 20.0}}      # det dolda talet skrivs inte över med tomt
    assert row["fully_diluted_shares"] == -1.0
    at.number_input(key="csm_y1_Bear_price").set_value(1800.0).run()
    at.number_input(key="ds_y1_fully_diluted_shares").set_value(210.0).run()
    assert not at.exception, at.exception
    row = at.session_state["producers"]["royalty"][0]
    assert row["csm"] == {"Bear": {"price": 1800.0, "fcf_musd": 20.0}} and row["fully_diluted_shares"] == 210.0
    assert "Sparat men negativt" not in _captions(at)
    assert _dirty(at) == ["producers"] and not page.saves                 # sessionen; 💾 sparar


def test_the_sell_evidence_says_when_the_position_is_over_the_strategys_cap():
    """Grinden prövar bara skuldregelns tak (position_gaps) — strategins tak (producenter 4 %) står i 📏-raden under
    positionen och nu också i förslaget, så att det inte läses som ett ja till storleken. Grinden är orörd."""
    assert sc._strategy_cap("producenter") == 4.0 and sc.deleveraging_cap(EXA, CARD) is None
    over = {**CARD, "position_pct_total": 10.0}
    assert sc.position_gaps(EXA, over) == []
    assert sc.gate_state({**over, "position_saljregel": True}, EXA)["checks"]["position_saljregel"] is True
    assert sc.sell_gate_evidence(EXA, over) == ("Position 10 % av totalen (över strategins tak 4 % — se 📏-raden "
                                                "ovan) och Vald säljregel ovan är satta")
    assert sc.sell_gate_evidence(EXA, {**CARD, "position_pct_total": 4.0}) == (
        "Position 4 % av totalen och Vald säljregel ovan är satta")              # på taket: ingen notis
    assert sc.sell_gate_evidence(EXA, {**CARD, "strategy": "confidence", "position_pct_total": 50.0}) == (
        "Position 50 % av totalen och Vald säljregel ovan är satta")             # inget tak i allokeraren
    assert sc.sell_gate_evidence(EXD, {**CARD, "position_pct_total": 2.0}) == (
        "Position 2 % av totalen (inom skuldregelns halverade tak 2 %) och Vald säljregel ovan är satta")


def test_the_scorecard_line_says_over_the_cap_and_ticks_nothing(scpage):
    stores = copy.deepcopy(SC_STORES)
    a = EXA["key"]
    stores["scorecard"]["cards"][a]["position_pct_total"] = 10.0
    at = scpage(stores)
    card = _sc_card(at, "EXA.ST")
    assert "🤖 Förslag: kryssa — Position 10 % av totalen (över strategins tak 4 % — se 📏-raden ovan) och Vald " \
           "säljregel ovan är satta — inte kryssat." in _captions(card)
    assert "📏 Tak 4 % av totalen" in _captions(card)                       # ramen ovan säger samma tak
    assert at.checkbox(key=f"sc_g_{a}_position_saljregel").value is False
    assert _same(at.session_state["scorecard"], stores["scorecard"]) and _dirty(at) == [] and not scpage.saves
