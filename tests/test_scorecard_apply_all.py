"""
Arken våg 1, PR 4 — Scorecardets 'Använd alla förslag (n)': värderingen och triggern med ett tryck.

Överst i kortet (direkt under domen och "Registrera beslut") listar en popover förslagen under Värdering och Trigger /
katalysator med sin källa; knappen i den (sc_all_<kort>) skriver in exakt dem via _use_card (strategin som står vald
följer med, som i ett enskilt Använd). Positionen (sc_userule_) och köpgrindens kryss (sc_usegr_, sc_usescr_ och alla
sc_g_) tas aldrig med — dem väljer du själv med deras egna knappar. Att öppna eller titta skriver ingenting, och
befintliga nycklar och etiketter står kvar.

Påhittat bolag: EXA.ST 'Exempel Guld AB' (Rick Rule) och EXB.TO 'Exempel Silver Inc' (Tiggre). Inget nätverk.
"""
import copy
import json
import os
import re
import sys

import pytest
import streamlit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scorecard as sc  # noqa: E402
import storage  # noqa: E402
import tiggre as tg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RULE = {"id": "a1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Koppar", "price": 9000.0,
        "unit_cost": 6000.0, "ev_ebitda": 5.0, "nd_ebitda": 0.5, "mine_life": 12.0, "rp_ratio": 15.0,
        "jurisdiktion": True, "kapitaldisciplin": True, "insyn": True, "position_pct": 3.0,
        "fin_catalyst_text": "Finansieringsbesked", "fin_catalyst_date": "2099-06"}
CAND = {"id": "c1", "ticker": "EXB.TO", "name": "Exempel Silver Inc", "added": "2026-09-01", "screen": {},
        "factors": {}, "downside": -40.0, "mcap": 60.0, "nav": 200.0, "catalysts": [
            {"id": "k1", "name": "Borrsvar", "date": "2099-02", "status": tg.CAT_WAITING}]}
STORES = {
    "producers": {"producers": [RULE], "royalty": []},
    "scoring": {"sprott": [], "durrett": []},
    "insider": {"signals": []},
    "tiggre": {"candidates": [CAND], "positions": [], "closed": [], "parked": []},
    "holdings": {"swing": [], "ovtlyr": [], "long": [], "momentum": [], "tiggre": [], "closed": [], "cash": 0},
    "allocator": {"values": {}, "positions": [], "peak": None, "current": None, "quarters_cash_high": 0,
                  "updated": ""},
    "scorecard": {"cards": {}},
    "confidence": {"companies": {}, "commodity_overrides": {}},
}
EXA = sc.collect({"producenter": [RULE]})[0]
EXB = sc.collect({"tiggre": [CAND]})[0]
GATE_KEYS = {g.key for g in sc.GATES}


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


@pytest.fixture
def page(monkeypatch):
    """Scorecardet ur en fejkad lagring — inget GitHub, ingen Gist, ingen sifferuppdatering."""
    import gist_storage
    import refresh_ui
    import screens_ui
    stores = copy.deepcopy(STORES)
    monkeypatch.setattr(storage, "session_load", lambda name, default=None, legacy_file=None:
                        streamlit.session_state.setdefault(name, copy.deepcopy(stores.get(name, default))))
    monkeypatch.setattr(storage, "load_error", lambda name: None)
    monkeypatch.setattr(storage, "is_dirty", lambda name: False)
    monkeypatch.setattr(storage, "last_saved", lambda name: None)
    monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
    monkeypatch.setattr(gist_storage, "load_blob", lambda *a, **k: None)
    monkeypatch.setattr(refresh_ui, "load_refresh", lambda: {})

    def run():
        from streamlit.testing.v1 import AppTest

        def app(root):
            import sys as _s
            _s.path.insert(0, root)
            import scorecard as s
            s.render_scorecard_page()
        at = AppTest.from_function(app, args=(ROOT,), default_timeout=90)
        at.run()
        assert not at.exception, at.exception
        return at
    return run


def _card(at, ticker: str):
    cards = [e for e in at.expander if re.match(rf"^\W*\s*{re.escape(ticker)} ", e.label)]
    assert cards, [e.label for e in at.expander]
    return cards[0]


def _popover(card, prefix: str):
    """(etikett, text, knappar) för kortets popover vars etikett börjar med prefix — eller None."""
    out = []

    def walk(n):
        for ch in (getattr(n, "children", None) or {}).values():
            if getattr(ch, "type", None) == "popover" and ch.proto.popover.label.startswith(prefix):
                out.append((ch.proto.popover.label, " ".join(m.value for m in ch.markdown),
                            [(b.key, b.label) for b in ch.button]))
            walk(ch)
    walk(card)
    assert len(out) <= 1, out
    return out[0] if out else None


def _listed(text: str) -> list:
    return re.findall(r"• ([^<]+)</div>", text)


def test_the_bulk_lists_valuation_and_trigger_and_never_the_position_or_a_gate(page):
    at = page()
    card = _card(at, "EXA.ST")
    k = EXA["key"]
    keys = {b.key for b in card.button}
    for own in (f"sc_userule_{k}", f"sc_usegr_{k}", f"sc_useval_{k}", f"sc_usetrig_{k}"):
        assert own in keys, own                                           # varje förslag har kvar sitt Använd
    label, text, buttons = _popover(card, "Använd alla förslag")
    assert label == "Använd alla förslag (2)" and buttons == [(f"sc_all_{k}", "Skriv in 2 förslag")]
    val = sc.valuation_suggestion(EXA, "producenter")
    assert _listed(text) == [f"Värdering — 🤖 Ur Rick Rule: {val}".replace("&", "&amp;"),
                             "Trigger — 🤖 Ur Rick Rule · DS-finansiering: Finansieringsbesked (2099-06)"]
    listed = " ".join(_listed(text))
    assert "position" not in listed.lower() and "Granskning" not in listed and "PASS" not in listed
    assert "Tas aldrig med: positionen och köpgrindens kryss" in text
    assert "Strategin som står vald följer med, som i Använd." in text  # _use_card skriver strategin, som förut
    tiggre = _popover(_card(at, "EXB.TO"), "Använd alla förslag")
    assert tiggre[2] == [(f"sc_all_{EXB['key']}", "Skriv in 2 förslag")]
    assert "Borrsvar (2099-02)" in tiggre[1] and "P/NAV" in tiggre[1]


def test_opening_writes_nothing_and_ticks_no_gate(page):
    at = page()
    for _ in range(2):
        assert _same(at.session_state["scorecard"], STORES["scorecard"])
        for g in GATE_KEYS - {"inga_roda_flaggor"}:
            box = [c for c in at.checkbox if c.key == f"sc_g_{EXA['key']}_{g}"]
            assert not box or box[0].value is False, g
        at.run()


def test_the_click_writes_the_listed_valuation_and_trigger_only(page):
    at = page()
    k = EXA["key"]
    val = sc.valuation_suggestion(EXA, "producenter")
    at.button(key=f"sc_all_{k}").click().run()
    assert not at.exception, at.exception
    cards = at.session_state["scorecard"]["cards"]
    assert set(cards) == {k}                                             # det andra kortet orört
    card = cards[k]
    assert card["valuation"] == val and card["trigger"] == "Finansieringsbesked (2099-06)"
    assert card["strategy"] == "producenter"
    assert not GATE_KEYS & {f for f, v in card.items() if v}            # inget kryss
    assert not card.get("position_pct_total") and not card.get("position_pct_strategy")
    assert at.text_input(key=f"sc_val_{k}").value == val
    assert at.text_input(key=f"sc_trig_{k}").value == "Finansieringsbesked (2099-06)"
    assert not at.number_input(key=f"sc_post_{k}").value                 # positionen: din, med sitt eget Använd
    assert f"sc_userule_{k}" in {b.key for b in at.button} and f"sc_usegr_{k}" in {b.key for b in at.button}
    assert _popover(_card(at, "EXA.ST"), "Använd alla förslag") is None  # båda inskrivna: knappen borta


def test_existing_keys_labels_and_the_top_of_the_card_are_unchanged(page):
    at = page()
    card = _card(at, "EXA.ST")
    k = EXA["key"]
    labels = {b.key: b.label for b in card.button}
    for key in (f"sc_userule_{k}", f"sc_usegr_{k}", f"sc_useval_{k}", f"sc_usetrig_{k}"):
        assert labels[key] == "Använd", key
    top = list(card.children.values())[0]                                 # toppen först: domen med räknaren
    assert top.type != "popover"
    kids = list(top.children.values())
    assert kids[0].type == "markdown" and "fält ifyllda" in kids[0].value
    assert re.search(r"\d+/\d+ fält ifyllda", card.markdown[0].value)
    for key in (f"sc_strat_{k}",):
        assert at.selectbox(key=key).label == "Strategi"
    assert at.number_input(key=f"sc_post_{k}").label == "Position (% av total)"
    assert at.text_input(key=f"sc_val_{k}").label == "Värdering"
    assert at.text_input(key=f"sc_trig_{k}").label == "Trigger / katalysator"


def test_use_card_all_never_writes_a_field_outside_valuation_and_trigger(monkeypatch):
    """Även om någon skulle skicka in fler fält: on_click skriver bara värdering och trigger."""
    state: dict = {}
    monkeypatch.setattr(streamlit, "session_state", state)
    data = {"cards": {}}
    sc._use_card_all(data, data["cards"], dict(EXA), "producenter",
                     (("valuation", "P/NAV 0,3", "w1"), ("granskning_klar", True, "w2"),
                      ("position_pct_total", 4.0, "w3"), ("trigger", "Borrsvar (2099-02)", "w4")))
    card = data["cards"][EXA["key"]]
    assert card == {"strategy": "producenter", "valuation": "P/NAV 0,3", "trigger": "Borrsvar (2099-02)"}
    assert {k for k in state if k.startswith("w")} == {"w1", "w4"}
