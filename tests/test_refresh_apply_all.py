"""
Arken våg 1, PR 4 — 'Använd alla tal (n)' och 'Använd alla poängförslag (m)' överst på varje kort.

refresh_ui.card_scope samlar förslagen ett kort RITAR under en körning (suggest, offer, offer_fields; utdragets rader
bara för att se när två källor säger olika). Överst i kortet listar en popover varje värde med sin källrad, och knappen
i den skriver in exakt det listade — args frysta när listan ritades — med samma _apply som ett enskilt Använd, och
kortets _save en gång. Tas aldrig med: råvara och Börsdata-id, Bara du-fälten (Insiders kvalitetsgrind och trigger,
positioner), fält där två förslag säger olika, förslag som räknats på ett fält som ändras i samma klick, och tal ur ett
bolag som heter något annat än raden ('matchat: …') — även det som räknas ur samma Börsdata-rad utan suggest (DS-poäng,
nattens insiderkluster, P/NAV-räknaren). Ett poängförslag räknat på ett tal som tal-knappen skriver in (runwayens
DS-poäng och faktor 1 på kassa/burn, AQS på gruvlivslängden) väntar tills talet är inskrivet. En knapp först från två
värden. Att öppna sidan skriver ingenting;
de enskilda Använd-knapparna och kortets första rad (räknaren) står kvar. Durrett/Wolf Asymmetrys förslag ur
granskningsarken får en enkel 'Använd alla' utan Mognad och utan förslag som ersätter ett värde du redan har.

Påhittade bolag (EXA.ST 'Exempel Guld AB', EXC.ST 'Exempel Koppar AB', EXD.ST 'Exempel Data AB'), inget nätverk.
"""
import copy
import os
import re
import sys

import pytest
import streamlit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import insider as ins  # noqa: E402
import refresh_ui as rui  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASOF = "2026-12-17"


def _company() -> dict:
    """Durrett-lagret med Exempel Guld AB: AISC och gruvlivslängd ur en påhittad studie."""
    from confidence import store as cs
    from confidence.data.models import CompanyInput
    from confidence.data.provenance import dp
    c = CompanyInput(ticker="EXA.ST", name="Exempel Guld AB", commodity="gold", stage="producer",
                     maturity="production")
    c.set("aisc", dp(1450.0, kind="ACTUAL", source="FS 2025", pub_date="2025-03-01", unit="USD/oz"))
    c.set("mine_life_years", dp(14.0, kind="ACTUAL", source="FS 2025", pub_date="2025-03-01", unit="år"))
    d = cs.default()
    cs.put(d, c)
    return d


def _stores() -> dict:
    return {
        "producers": {"producers": [
            {"id": "r1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Guld", "date": "2026-12-01"},
            {"id": "r2", "ticker": "EXC.ST", "name": "Exempel Koppar AB", "commodity": "Koppar",
             "date": "2026-12-01"}],
            "royalty": []},
        "scoring": {"sprott": [{"id": "s1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Silver",
                                "date": "2026-12-01", "cash": 30.0, "burn": 20.0, "factors": {}}],
                    "durrett": []},
        "insider": {"signals": [{"id": "m1", "ticker": "EXD.ST", "name": "Exempel Data AB", "found": "2026-12-10",
                                 "role": ins.ROLE_OTHER, "gate": ins.GATE_BLANK, "trigger": ""}]},
        "tiggre": {"candidates": [], "positions": [], "closed": [], "parked": []},
        "holdings": {"swing": [], "ovtlyr": [], "long": [], "momentum": [], "tiggre": [], "closed": [], "cash": 0},
        "scorecard": {"cards": {}},
        "confidence": {"companies": {}, "commodity_overrides": {}},
    }


def _night_insider() -> dict:
    """Nattjobbets rad för Exempel Data AB: 3 köpare, VD/CFO, 1 235 tkr, grind Nej och trigger A (Bara du)."""
    return {"price": 50.0, "asof": ASOF, "currency": "SEK", "cluster_since": "2026-11-10", "cluster_until": ASOF,
            "cluster_insiders": 3, "cluster_role": ins.ROLE_TOP, "cluster_amount_tkr": 1235.0,
            "cluster_currency": "SEK", "cluster_avg": 48.2, "cluster_aterkommande": True,
            "first_buy": "2026-11-20", "last_buy": "2026-12-05", "cluster_buys": [],
            "gate_auto": ins.GATE_NO, "gate_checks": [], "trigger_auto": "A", "trigger_note": "stängning över MA20",
            "efter_fall_auto": False}


def _blob() -> dict:
    return {"generated": f"{ASOF}T05:00:00+00:00", "rows": {
        "producers:r1": {"ticker": "EXA.ST", "asof": ASOF, "ev_ebitda": 9.0, "nd_ebitda": 0.5, "ev_musd": 800.0},
        "producers:r2": {"ticker": "EXC.ST", "asof": ASOF, "ev_ebitda": 6.0, "nd_ebitda": 1.2},
        "scoring:s1": {"ticker": "EXA.ST", "asof": ASOF, "cash_musd": 40.0, "burn_musd": 10.0},
        "insider:m1": _night_insider()}}


@pytest.fixture
def page(monkeypatch):
    """Arksidorna med fejkad lagring, nattblob och råvaruförslag — inget GitHub, ingen Gist, inget Börsdata."""
    import gist_storage
    import judgment_hints as jh
    import lukacs_ui
    import screens_ui
    import storage
    from thor import ticker as tk

    state = {"stores": _stores(), "blob": _blob()}
    monkeypatch.setattr(storage, "session_load", lambda name, default=None, legacy_file=None:
                        streamlit.session_state.setdefault(name, copy.deepcopy(state["stores"].get(name, default))))
    monkeypatch.setattr(storage, "load_error", lambda name: None)
    monkeypatch.setattr(storage, "is_dirty", lambda name: False)
    monkeypatch.setattr(storage, "last_saved", lambda name: None)
    monkeypatch.setattr(rui, "load_refresh", lambda: state["blob"])
    monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
    monkeypatch.setattr(gist_storage, "load_blob", lambda *a, **k: None)
    monkeypatch.setattr(jh, "gather_for", lambda t: {})
    monkeypatch.setattr(lukacs_ui, "_live_fx", lambda ccy: None)
    monkeypatch.setattr(ins, "_load_auto_scan", lambda: {})
    # råvaruförslaget för Exempel Koppar AB säger Guld — ett identitetsförslag som aldrig följer med i bulk
    monkeypatch.setattr(tk, "commodity_hint", lambda ticker, branch=None, names=None:
                        ("Guld", "exempellistan") if str(ticker).startswith("EXC") else (None, ""))
    monkeypatch.setenv("PR4_ROOT", ROOT)

    def run(which: str):
        from streamlit.testing.v1 import AppTest
        monkeypatch.setenv("PR4_PAGE", which)

        def app():
            import os as _o
            import sys as _s
            _s.path.insert(0, _o.environ["PR4_ROOT"])
            which_ = _o.environ["PR4_PAGE"]
            if which_ == "scoring":
                import scoring
                scoring.render_scoring_page()
            elif which_ == "insider":
                import insider
                insider.render_insider_page()
            elif which_ == "Tiggre":
                import tiggre
                tiggre.render_tiggre_page()
            else:
                import producers
                producers.render_producers_page(sheet=which_)

        at = AppTest.from_function(app, default_timeout=90)
        at.run()
        assert not at.exception, (which, at.exception)
        return at
    run.state = state
    return run


def _card(at, ticker: str):
    cards = [e for e in at.expander if e.label.startswith(ticker)]
    assert cards, [e.label for e in at.expander]
    return cards[0]


def _popovers(node) -> dict:
    """{etikett: (texten i popovern, [knappnycklar])} — AppTest ritar innehållet även när popovern är stängd."""
    out: dict = {}

    def walk(n):
        for ch in (getattr(n, "children", None) or {}).values():
            if getattr(ch, "type", None) == "popover":
                out[ch.proto.popover.label] = (" ".join(m.value for m in ch.markdown), [b.key for b in ch.button])
            walk(ch)
    walk(node)
    return out


def _bulk(node, prefix: str):
    """(etikett, text, knappar) för kortets popover vars etikett börjar med prefix — eller None."""
    hit = [(k, v) for k, v in _popovers(node).items() if k.startswith(prefix)]
    assert len(hit) <= 1, hit
    return (hit[0][0],) + hit[0][1] if hit else None


def _listed(text: str) -> list:
    """Raderna ovanför 'Tas inte med' — det knappen skriver in."""
    return re.findall(r"• ([^<]+)</div>", text.split("Tas inte med")[0])


def _count_line(card) -> str:
    first = card.markdown[0].value
    assert re.search(r"\d+/\d+ fält ifyllda", first), first
    return first


# ═════════════════════════════════════════════════════════════════════════════
#  Rick Rule: listan, klicket och att två kort inte blandas ihop
# ═════════════════════════════════════════════════════════════════════════════
def test_opening_shows_the_list_writes_nothing_and_keeps_the_card_as_it_was(page):
    at = page("Rick Rule")
    card = _card(at, "EXA.ST")
    _count_line(card)                                                     # räknaren står först, som förut
    label, text, keys = _bulk(card, "Använd alla tal")
    assert label == "Använd alla tal (3)" and keys == ["rf_all_pr_r1_tal"]
    listed = _listed(text)
    assert listed == ["🤖 Börsdata 2026-12-17: EV/EBITDA 9.0", "🤖 Börsdata 2026-12-17: nettoskuld/EBITDA 0.50",
                      "🤖 Börsdata 2026-12-17: EV (MUSD) 800"]
    assert "inget sparas förrän du trycker 💾" in text
    btn = next(b for b in card.button if b.key == "rf_all_pr_r1_tal")
    assert btn.label == "Skriv in 3 tal"
    for k in ("rf_producers_r1_ev_ebitda", "rf_producers_r1_nd_ebitda", "rf_producers_r1_ev_musd", "pr_live_r1"):
        assert k in [b.key for b in card.button], k                        # de enskilda knapparna står kvar
    assert _bulk(card, "Använd alla poängförslag") is None                # inga poängförslag på kortet
    assert at.session_state["producers"] == _stores()["producers"]       # att öppna skriver ingenting
    at.run()
    assert at.session_state["producers"] == _stores()["producers"]


def test_two_cards_on_one_page_keep_their_own_lists(page):
    at = page("Rick Rule")
    one, two = _card(at, "EXA.ST"), _card(at, "EXC.ST")
    _l1, t1, k1 = _bulk(one, "Använd alla tal")
    _l2, t2, k2 = _bulk(two, "Använd alla tal")
    assert k1 == ["rf_all_pr_r1_tal"] and k2 == ["rf_all_pr_r2_tal"]
    assert "9.0" in t1 and "6.0" not in t1 and "1.20" not in t1
    assert _listed(t2) == ["🤖 Börsdata 2026-12-17: EV/EBITDA 6.0", "🤖 Börsdata 2026-12-17: nettoskuld/EBITDA 1.20"]
    at.button(key="rf_all_pr_r2_tal").click().run()
    assert not at.exception, at.exception
    r1, r2 = at.session_state["producers"]["producers"]
    assert r1 == _stores()["producers"]["producers"][0]                  # det andra kortet orört
    assert r2["ev_ebitda"] == 6.0 and r2["nd_ebitda"] == 1.2
    assert at.number_input(key="pr_ev_r2").value == 6.0 and at.number_input(key="pr_nd_r2").value == 1.2


def test_one_value_gets_no_bulk_button_and_a_name_mismatch_is_held_back(page):
    """Ett enda värde har redan sitt Använd bredvid sig — ingen knapp. Ett förslag där Börsdatas bolag heter något
    annat än raden ('matchat: …') tas inte med: det står under 'Tas inte med' med skälet."""
    page.state["blob"]["rows"]["producers:r2"] = {"ticker": "EXC.ST", "asof": ASOF, "ev_ebitda": 6.0}
    page.state["blob"]["rows"]["producers:r1"]["bd_name"] = "Helt Annat Bolag Ltd"
    at = page("Rick Rule")
    two = _card(at, "EXC.ST")
    assert "rf_producers_r2_ev_ebitda" in [b.key for b in two.button]
    assert _bulk(two, "Använd alla") is None and "rf_all_pr_r2_tal" not in [b.key for b in at.button]
    one = _card(at, "EXA.ST")
    assert _bulk(one, "Använd alla") is None                             # alla tre har 'matchat:' — inget att samla
    assert "(matchat: Helt Annat Bolag Ltd)" in " ".join(m.value for m in one.markdown)


def test_the_commodity_suggestion_is_never_in_the_list(page):
    at = page("Rick Rule")
    card = _card(at, "EXC.ST")
    assert "rf_offer_pr_com_r2" in [b.key for b in card.button]          # förslaget står kvar med sitt Använd
    _label, text, _keys = _bulk(card, "Använd alla tal")
    assert "Guld" not in " ".join(_listed(text)) and "Förslag: Guld" not in text
    at.button(key="rf_all_pr_r2_tal").click().run()
    assert at.session_state["producers"]["producers"][1]["commodity"] == "Koppar"


def test_the_click_writes_exactly_the_listed_values_even_if_the_night_changed(page):
    """args frysta när listan ritades: en ny natt mellan att listan visades och klicket ändrar inte vad som skrivs."""
    at = page("Rick Rule")
    page.state["blob"]["rows"]["producers:r1"].update({"ev_ebitda": 11.0, "nd_ebitda": 2.0, "ev_musd": 900.0})
    before = copy.deepcopy(at.session_state["producers"]["producers"][0])
    at.button(key="rf_all_pr_r1_tal").click().run()
    assert not at.exception, at.exception
    row = at.session_state["producers"]["producers"][0]
    assert {k: row[k] for k in ("ev_ebitda", "nd_ebitda", "ev_musd")} == {"ev_ebitda": 9.0, "nd_ebitda": 0.5,
                                                                          "ev_musd": 800.0}
    assert {k: v for k, v in row.items() if k not in ("ev_ebitda", "nd_ebitda", "ev_musd")} == before
    assert at.number_input(key="pr_ev_r1").value == 9.0 and at.number_input(key="pr_evm_r1").value == 800.0


def test_an_offer_checked_against_a_field_the_click_changes_is_held_back(page):
    """Durrett-arkets AISC prövas mot kortets råvarupris (crosssheet.cost_offer) — när nattens råvarupris skrivs in
    i samma klick tas AISC inte med, och raden säger varför. Gruvlivslängden följer med."""
    page.state["stores"]["confidence"] = _company()
    page.state["blob"]["rows"]["producers:r1"].update({"commodity_price": 4100.0, "commodity_unit": "USD/oz"})
    at = page("Rick Rule")
    card = _card(at, "EXA.ST")
    keys = [b.key for b in card.button]
    assert "rf_offer_xs_pr_cost_r1" in keys and "rf_offer_xs_pr_life_r1" in keys
    _label, text, _k = _bulk(card, "Använd alla tal")
    listed = " | ".join(_listed(text))
    assert "råvarupris 4,100.00" in listed and "gruvlivslängd 14 år" in listed
    assert "AISC 1 450" not in listed
    held = text.split("Tas inte med")[1]
    assert "AISC 1 450" in held and "som skrivs in i samma klick" in held
    at.button(key="rf_all_pr_r1_tal").click().run()
    assert not at.exception, at.exception
    row = at.session_state["producers"]["producers"][0]
    assert row["price"] == 4100.0 and row["mine_life"] == 14.0 and "unit_cost" not in row
    assert "rf_offer_xs_pr_cost_r1" in [b.key for b in at.button]        # AISC står kvar med sitt eget Använd


def test_tiggre_csm_nav_from_the_cards_nav_is_held_when_the_click_changes_the_nav(page, monkeypatch):
    """Tiggre: CSM:s Base-NAV föreslås ur kortets NAV (controls_ui._card_nav_offer). När samma klick skriver in
    Durrett-arkets NAV i kortet räknades CSM-förslaget på det gamla — det tas inte med. Grovsållningens ja-kryss
    (en köpgrind) följer aldrig med."""
    from confidence import store as cs
    from confidence.data.models import CompanyInput
    from confidence.data.provenance import dp
    c = CompanyInput(ticker="EXB.TO", name="Exempel Silver Inc", commodity="silver", stage="developer",
                     maturity="dfs")
    c.set("nav_musd", dp(250.0, kind="ESTIMATE", source="PEA 2025", pub_date="2025-05-01", unit="MUSD"))
    conf = cs.default()
    cs.put(conf, c)
    page.state["stores"]["confidence"] = conf
    page.state["stores"]["tiggre"]["candidates"] = [
        {"id": "c1", "ticker": "EXB.TO", "name": "Exempel Silver Inc", "screen": {}, "factors": {}, "downside": -40.0,
         "nav": 200.0, "catalysts": []}]
    page.state["blob"]["rows"]["tiggre:c1"] = {"ticker": "EXB.TO", "asof": ASOF, "mcap_musd": 60.0}
    at = page("Tiggre")
    card = _card(at, "🔍  EXB.TO")
    keys = [b.key for b in card.button]
    assert "rf_offer_xs_tg_nav_c1" in keys and "rf_offer_xs_tg_fs_c1" in keys
    assert [k for k in keys if k.startswith("rf_offer_xs_csm_")]          # CSM:s Base-NAV ur kortets NAV
    _label, text, bkeys = _bulk(card, "Använd alla tal")
    assert bkeys == ["rf_all_tg_c1_tal"]
    listed = " | ".join(_listed(text))
    assert "börsvärde MUSD 60" in listed and "NAV 250 MUSD" in listed
    assert "NAV (Base) 200" not in listed and "FS klar" not in listed
    assert "NAV (Base) 200" in text.split("Tas inte med")[1]
    at.button(key="rf_all_tg_c1_tal").click().run()
    assert not at.exception, at.exception
    cand = at.session_state["tiggre"]["candidates"][0]
    assert cand["nav"] == 250.0 and cand["mcap"] == 60.0 and cand["screen"] == {} and "csm" not in cand


# ═════════════════════════════════════════════════════════════════════════════
#  Poängmodellen: två knappar — tal och poängförslag
# ═════════════════════════════════════════════════════════════════════════════
def _shares_growth(page, **extra) -> None:
    """Börsdatas aktiehistorik för Exempel Guld AB: +30 % på tre år och +80 % på fem — DS-poäng 2 och 2."""
    page.state["blob"]["rows"]["scoring:s1"].update({"shares_growth_3y_pct": 30.0, "shares_growth_5y_pct": 80.0,
                                                     **extra})


def test_scoring_card_has_a_numbers_button_and_a_points_button(page):
    """Tal-knappen: kassa och burn. Poängknappen: DS ur aktiehistoriken. Runwayens DS-poäng och faktor 1 räknas på
    kortets kassa och burn, som tal-knappen byter — de hålls utanför poängklicket tills talen är inskrivna."""
    _shares_growth(page)
    at = page("scoring")
    card = _card(at, "EXA.ST")
    _count_line(card)
    l_tal, t_tal, k_tal = _bulk(card, "Använd alla tal")
    l_pts, t_pts, k_pts = _bulk(card, "Använd alla poängförslag")
    assert (l_tal, k_tal) == ("Använd alla tal (2)", ["rf_all_sc_s1_tal"])
    assert (l_pts, k_pts) == ("Använd alla poängförslag (2)", ["rf_all_sc_s1_poang"])
    assert "kassa (MUSD) 40.0" in t_tal and "burn/år (MUSD) 10.0" in t_tal and "riskpoäng" not in t_tal
    pts = _listed(t_pts)
    assert any(p.startswith("🤖 DS: Aktier 3 år") and "2 riskpoäng" in p for p in pts)
    assert any(p.startswith("🤖 DS: Historik") and "2 riskpoäng" in p for p in pts)
    assert not any("Runway" in p or "Balansräkning" in p for p in pts)
    held = t_pts.split("Tas inte med")[1]
    assert "🤖 DS: Runway" in held and "🤖 Kortet: Balansräkning" in held
    assert held.count("som också föreslås. Skriv in talet först (dess Använd eller Använd alla tal)") == 2
    assert "kassa (MUSD) 40.0" in held and "kassa 30,0 MUSD ÷ burn 20,0 MUSD/år" in held
    assert at.session_state["scoring"] == _stores()["scoring"]          # inget skrivet
    for k in ("rf_offer_ds_ds_s1_ds_runway", "rf_offer_sc_f_s1_balans"):
        assert k in [b.key for b in card.button], k                        # de hållna har kvar sitt eget Använd


def test_the_points_click_writes_only_the_points_and_the_runway_points_follow_the_new_numbers(page):
    import controls as ctl
    import scoring
    _shares_growth(page)
    at = page("scoring")
    at.button(key="rf_all_sc_s1_poang").click().run()
    assert not at.exception, at.exception
    row = at.session_state["scoring"]["sprott"][0]
    assert row["ds_aktier_3ar"] == 2 and row["ds_historik"] == 2
    assert row.get("ds_runway") is None and row["factors"] == {}           # räknade på talen före tal-knappen
    assert row["cash"] == 30.0 and row["burn"] == 20.0                   # talen orörda — de har sin egen knapp
    at.button(key="rf_all_sc_s1_tal").click().run()
    row = at.session_state["scoring"]["sprott"][0]
    assert row["cash"] == 40.0 and row["burn"] == 10.0
    label, text, _k = _bulk(_card(at, "EXA.ST"), "Använd alla poängförslag")
    assert label == "Använd alla poängförslag (2)"                        # nu på de nya talen: 40 ÷ 10 = 48 mån
    assert all("kassa 40,0 MUSD ÷ burn 10,0 MUSD/år = runway 48 mån" in t for t in _listed(text))
    at.button(key="rf_all_sc_s1_poang").click().run()
    assert not at.exception, at.exception
    row = at.session_state["scoring"]["sprott"][0]
    years = scoring.runway_years(40.0, 10.0)
    assert row["ds_runway"] == ctl.ds_runway_suggestion(years)
    assert row["factors"] == {"balans": scoring.runway_points(years)}
    assert at.selectbox(key="sc_f_s1_balans").value == scoring.runway_points(years)


def test_points_from_a_borsdata_row_with_another_company_name_are_held_back(page):
    """DS-poäng ur aktiehistoriken i en Börsdata-rad vars bolag heter något annat än raden ('matchat: …') följer inte
    med i poängklicket — samma regel som Börsdatas tal. Runwayens poäng på kortets egna tal följer med."""
    _shares_growth(page, bd_name="Helt Annat Bolag Ltd")
    at = page("scoring")
    card = _card(at, "EXA.ST")
    assert _bulk(card, "Använd alla tal") is None                        # kassa och burn: 'matchat:' — inget att samla
    label, text, keys = _bulk(card, "Använd alla poängförslag")
    assert label == "Använd alla poängförslag (2)" and keys == ["rf_all_sc_s1_poang"]
    listed = " | ".join(_listed(text))
    assert "DS: Runway" in listed and "Balansräkning" in listed and "kassa 30,0 MUSD" in listed
    assert "Aktier 3 år" not in listed and "Historik" not in listed
    held = text.split("Tas inte med")[1]
    assert held.count(rui.MATCHED_DOUBT) == 2 and "(matchat: Helt Annat Bolag Ltd)" in held
    assert "tal ur ett bolag som heter något annat än raden" in text     # löftet i popovern håller
    at.button(key="rf_all_sc_s1_poang").click().run()
    assert not at.exception, at.exception
    row = at.session_state["scoring"]["sprott"][0]
    assert row["ds_runway"] == 1 and row["factors"] == {"balans": 1}
    assert "ds_aktier_3ar" not in row and "ds_historik" not in row
    for k in ("rf_offer_ds_ds_s1_ds_aktier_3ar", "rf_offer_ds_ds_s1_ds_historik"):
        assert k in [b.key for b in at.button], k                          # kvar med sina egna Använd


# ═════════════════════════════════════════════════════════════════════════════
#  Insider: grind och trigger (Bara du) aldrig i listan
# ═════════════════════════════════════════════════════════════════════════════
def test_insider_gate_and_trigger_are_never_in_the_list(page):
    at = page("insider")
    card = _card(at, "EXD.ST")
    keys = [b.key for b in card.button]
    assert "rf_offer_ins_night_m1_gate" in keys and "rf_offer_ins_night_m1_trigger" in keys
    label, text, bkeys = _bulk(card, "Använd alla tal")
    assert bkeys == ["rf_all_ins_m1_tal"]
    listed = " | ".join(_listed(text))
    assert "Antal insiders 3" in listed and "Belopp" in listed and "kurs 50" in listed
    assert "Kvalitetsgrind" not in listed and "Teknisk trigger" not in listed
    assert _bulk(card, "Använd alla poängförslag") is None
    at.button(key="rf_all_ins_m1_tal").click().run()
    assert not at.exception, at.exception
    sig = at.session_state["insider"]["signals"][0]
    assert sig["insiders"] == 3 and isinstance(sig["insiders"], int) and sig["price_now"] == 50.0
    assert sig["gate"] == ins.GATE_BLANK and sig["trigger"] == ""        # dina beslut: orörda
    assert at.selectbox(key="ins_g_m1").value == ins.GATE_BLANK


@pytest.fixture
def plans(monkeypatch):
    """{kortets nyckel: BulkPlan} för varje card_scope som ritades (refresh_ui.render_bulk) — så syns även det som hölls
    när ingen knapp ritas."""
    got: dict = {}
    orig = rui.render_bulk

    def spy(scope):
        got[scope.key] = rui.plan_bulk(scope.items)
        return orig(scope)
    monkeypatch.setattr(rui, "render_bulk", spy)
    return got


def test_insider_night_cluster_from_a_row_with_another_company_name_is_held_back(page, plans):
    """Nattjobbets klusterförslag ur en rad vars bolag heter något annat än raden följer inte med i tal-knappen — som
    kursen ur samma rad. Inget skrivs; varje förslag har kvar sitt eget Använd."""
    page.state["blob"]["rows"]["insider:m1"]["bd_name"] = "Helt Annat Bolag Ltd"
    at = page("insider")
    card = _card(at, "EXD.ST")
    assert _bulk(card, "Använd alla") is None
    plan = plans["ins_m1"]
    assert plan.tal == [] and plan.poang == []
    doubtful = {t.text.split(":", 1)[1].strip().split(" ")[0]: t.doubt for t in plan.doubtful}
    assert {"Antal", "Högsta", "Belopp", "Återkommande", "Klustrets", "kurs"} <= set(doubtful)
    assert set(doubtful.values()) == {rui.MATCHED_DOUBT}
    keys = [b.key for b in card.button]
    for f in ("insiders", "role", "amount", "aterkommande", "cluster_avg"):
        assert f"rf_offer_ins_night_m1_{f}" in keys, f
    assert at.session_state["insider"] == _stores()["insider"]
    page.state["blob"]["rows"]["insider:m1"]["bd_name"] = "Exempel Data AB"   # samma bolag: med igen
    at = page("insider")
    assert _bulk(_card(at, "EXD.ST"), "Använd alla tal")[0] == "Använd alla tal (6)"


def test_rick_rule_ds_points_from_a_row_with_another_company_name_are_held_back(page, plans):
    """Rick Rule: DS-runwayen (sheet_runway) och aktiehistorikens DS-poäng räknas ur Börsdatas rad. Heter bolaget
    där något annat följer ingen av dem med i poängklicket; med samma namn följer alla tre med."""
    page.state["stores"]["producers"]["producers"][0].update({"position_pct": 3.0, "jurisdiktion": True})
    page.state["blob"]["rows"]["producers:r1"].update({"cash_musd": 40.0, "burn_musd": 10.0,
                                                       "shares_growth_3y_pct": 30.0, "shares_growth_5y_pct": 80.0,
                                                       "bd_name": "Helt Annat Bolag Ltd"})
    at = page("Rick Rule")
    ds = {"ds_runway", "ds_aktier_3ar", "ds_historik"}
    plan = plans["pr_r1"]
    assert not [t for t in plan.poang if set(t.values) & ds]
    assert {f for t in plan.doubtful for f in t.values} >= ds
    assert {t.doubt for t in plan.doubtful if set(t.values) & ds} == {rui.MATCHED_DOUBT}
    assert "rf_offer_ds_ds_r1_ds_runway" in [b.key for b in _card(at, "EXA.ST").button]
    page.state["blob"]["rows"]["producers:r1"]["bd_name"] = "Exempel Guld AB"
    at = page("Rick Rule")
    assert {f for t in plans["pr_r1"].poang for f in t.values} >= ds
    label, text, _k = _bulk(_card(at, "EXA.ST"), "Använd alla poängförslag")
    assert "DS: Runway" in text and "Aktier 3 år" in text and "Historik" in text


def test_aqs_life_points_wait_for_the_new_mine_life(page, plans):
    """AQS 'Livslängd / resurs' räknas på kortets gruvlivslängd. När tal-knappen skriver in Durrett-arkets
    gruvlivslängd hålls poängen utanför poängklicket — annars blir de kvar på det gamla talet."""
    page.state["stores"]["confidence"] = _company()
    page.state["stores"]["producers"]["producers"][0].update({"position_pct": 3.0, "mine_life": 4.0})
    at = page("Rick Rule")
    plan = plans["pr_r1"]
    assert [t for t in plan.tal if t.values == {"mine_life": 14.0}]
    held = [(it, w) for it, w in plan.held if "aqs_livslangd" in it.values]
    assert held and held[0][1].values == {"mine_life": 14.0} and "Gruvlivslängd 4 år" in held[0][0].text
    at.button(key="rf_all_pr_r1_tal").click().run()
    assert not at.exception, at.exception
    assert at.session_state["producers"]["producers"][0]["mine_life"] == 14.0
    life = [t for t in plans["pr_r1"].poang if "aqs_livslangd" in t.values]
    assert life and "Gruvlivslängd 14 år" in life[0].text                 # nu på det nya talet, och med i klicket
    assert not [i for i, _w in plans["pr_r1"].held if "aqs_livslangd" in i.values]


def test_royalty_pnav_from_a_row_with_another_company_name_is_held_back(page, plans):
    """P/NAV-räknaren räknar ur Börsdatas kurs (producers:<id>): en rad vars bolag heter något annat ger förslaget
    med sitt eget Använd, men det följer inte med i tal-knappen."""
    page.state["stores"]["producers"]["royalty"] = [
        {"id": "y1", "ticker": "EXR.ST", "name": "Exempel Royalty AB", "date": "2026-12-01"}]
    page.state["blob"]["rows"]["producers:y1"] = {"ticker": "EXR.ST", "asof": ASOF, "price": 30.0, "currency": "SEK",
                                                  "ev_ebitda": 14.0, "bd_name": "Helt Annat Bolag Ltd"}
    at = page("Royalty C")
    at.number_input(key="ro_navps_y1").set_value(60.0).run()
    at.selectbox(key="ro_navccy_y1").set_value("SEK").run()
    assert not at.exception, at.exception
    assert "rf_offer_ro_pnav_calc_y1" in [b.key for b in at.button]
    plan = plans["ro_y1"]
    assert not [t for t in plan.tal if "pnav_now" in t.values]
    assert [t.doubt for t in plan.doubtful if "pnav_now" in t.values] == [rui.MATCHED_DOUBT]
    assert at.session_state["producers"]["royalty"] == page.state["stores"]["producers"]["royalty"]


def test_doubt_texts_for_another_company_and_a_row_without_a_name(monkeypatch):
    """matched_doubt: tom utan '(matchat: …)'; annat bolag → MATCHED_DOUBT; en rad utan namn → be om namnet.
    blob_doubt läser sifferuppdateringens rad (P/NAV- och GEO-räknarna)."""
    monkeypatch.setattr(streamlit, "session_state", {})
    assert rui.matched_doubt({"name": "Exempel Guld AB"}, "") == ""
    assert rui.matched_doubt({"name": "Exempel Guld AB"}, " (matchat: X)") == rui.MATCHED_DOUBT
    assert rui.matched_doubt({"ticker": "EXA.ST"}, " (matchat: X)") == rui.NONAME_DOUBT
    assert "fyll i namnet" in rui.NONAME_DOUBT
    blob = {"rows": {"producers:y1": {"ticker": "EXR.ST", "bd_name": "Helt Annat Bolag Ltd"},
                     "producers:y2": {"ticker": "EXS.ST", "bd_name": "Exempel Silver Royalty AB"}}}
    monkeypatch.setattr(rui, "load_refresh", lambda: blob)
    import producers
    assert producers._fresh_doubt({"id": "y1", "name": "Exempel Royalty AB"}) == rui.MATCHED_DOUBT
    assert producers._fresh_doubt({"id": "y1"}) == rui.NONAME_DOUBT
    assert producers._fresh_doubt({"id": "y2", "name": "Exempel Silver Royalty"}) == ""
    assert producers._fresh_doubt({"id": "y3", "name": "Exempel Royalty AB"}) == ""     # ingen rad: inget skäl
    assert ins._night_doubt({"name": "Exempel Data AB"}, "") == ""
    assert ins._night_doubt({"name": "Exempel Data AB"}, " (matchat: X)") == rui.MATCHED_DOUBT


# ═════════════════════════════════════════════════════════════════════════════
#  Mekaniken (en egen liten sida): två förslag som säger olika, identitet och Bara du
# ═════════════════════════════════════════════════════════════════════════════
def _scope_app():
    import os as _o
    import sys as _s
    _s.path.insert(0, _o.environ["PR4_ROOT"])
    import streamlit as st
    import refresh_ui as r
    row = st.session_state.setdefault("ex_row", {"id": "x1", "ticker": "EXA.ST"})
    st.number_input("Kostnad", value=row.get("unit_cost"), key="ex_c")
    st.number_input("Gruvlivslängd", value=row.get("mine_life"), key="ex_l")
    with st.expander("EXA.ST · exempel", expanded=True), r.card_scope("ex"):
        r.offer(row, "unit_cost", 1450.0, "AISC", key="ex_a", source="Durrett-arket", widget_key="ex_c", bulk=r.TAL)
        r.note_offer(row, "unit_cost", 1500.0, "🤖 Utdraget: AISC 1500 USD/oz · sida 12")
        r.offer(row, "mine_life", 14.0, "gruvlivslängd", key="ex_b", widget_key="ex_l", bulk=r.TAL,
                on_apply=lambda: st.session_state.__setitem__("ex_saves", st.session_state.get("ex_saves", 0) + 1))
        r.offer(row, "rp_ratio", 15.0, "R/P", key="ex_rp", widget_key="ex_rp_box", bulk=r.TAL,
                on_apply=lambda: st.session_state.__setitem__("ex_saves", st.session_state.get("ex_saves", 0) + 1))
        r.offer(row, "commodity", "Guld", "råvara", key="ex_com", bulk=r.TAL)
        r.offer(row, "gate", "Nej", "Kvalitetsgrind", key="ex_g", bulk=r.POANG)
        r.offer(row, "position_pct", 3.0, "Tänkt position", key="ex_p", bulk=r.TAL)


def test_two_offers_that_disagree_are_skipped_and_identity_and_decisions_never_follow(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("PR4_ROOT", ROOT)
    at = AppTest.from_function(_scope_app, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    label, text, keys = _bulk(at.main, "Använd alla tal")
    assert label == "Använd alla tal (2)" and keys == ["rf_all_ex_tal"]
    assert _listed(text) == ["🤖 Börsdata: gruvlivslängd 14", "🤖 Börsdata: R/P 15"]
    skipped = text.split("Tas inte med")[1]
    assert "Två förslag säger olika — välj själv" in skipped and "AISC 1450" in skipped and "AISC 1500" in skipped
    assert _bulk(at.main, "Använd alla poängförslag") is None             # kvalitetsgrinden: aldrig
    assert at.session_state["ex_row"] == {"id": "x1", "ticker": "EXA.ST"}
    at.button(key="rf_all_ex_tal").click().run()
    assert not at.exception, at.exception
    assert at.session_state["ex_row"] == {"id": "x1", "ticker": "EXA.ST", "mine_life": 14.0, "rp_ratio": 15.0}
    assert at.session_state["ex_l"] == 14.0 and at.session_state["ex_rp_box"] == 15.0
    assert at.session_state["ex_saves"] == 1                              # kortets _save en gång, inte en per värde
    for k in ("rf_offer_ex_a", "rf_offer_ex_com", "rf_offer_ex_g", "rf_offer_ex_p"):
        assert k in [b.key for b in at.button], k                          # de enskilda Använd står kvar


# ═════════════════════════════════════════════════════════════════════════════
#  Rena funktioner
# ═════════════════════════════════════════════════════════════════════════════
def _p(row, values, kind=rui.TAL, needs=(), text="", on_apply=None):
    need = tuple(n if isinstance(n, tuple) else (row, n) for n in needs)
    return rui.Pending(row, dict(values), {}, on_apply, text or str(values), kind, need)


def test_plan_bulk_splits_skips_conflicts_and_holds_dependents():
    row, other = {"id": "a"}, {"id": "b"}
    price = _p(row, {"price": 4100.0}, text="pris")
    cost = _p(row, {"unit_cost": 1450.0}, needs=("price",), text="aisc")
    same1, same2 = _p(row, {"ev_ebitda": 9.0}), _p(row, {"ev_ebitda": 9.00000001})
    bad1, bad2 = _p(row, {"mine_life": 14.0}, text="a"), _p(row, {"mine_life": 12.0}, kind=None, text="b")
    pts = _p(row, {"ds_runway": 1}, kind=rui.POANG)
    elsewhere = _p(other, {"mine_life": 9.0})                             # samma fält, annan rad: inget gräl
    unsure = rui.Pending(row, {"nd_ebitda": 0.5}, {}, None, "nd", rui.TAL, (), rui.MATCHED_DOUBT)
    plan = rui.plan_bulk([price, cost, same1, same2, bad1, bad2, pts, elsewhere, unsure])
    assert plan.tal == [price, same1, elsewhere] and plan.poang == [pts]
    assert plan.conflicts == [(frozenset({rui.TAL}), ["a", "b"])]
    assert plan.held == [(cost, price)] and plan.doubtful == [unsure]
    assert f"nd — {rui.MATCHED_DOUBT}" in rui._skipped(plan, rui.TAL) and not rui._skipped(plan, rui.POANG)
    assert rui.plan_bulk([cost]).tal == [cost]                            # utan pris i klicket följer AISC med
    assert rui.plan_bulk([_p(row, {"x": 1}, kind=rui.POANG), _p(row, {"x": 2}, kind=None)]).poang == []


def test_points_computed_on_a_number_the_numbers_button_writes_are_held():
    """Ett poängförslag räknat på ett tal som tal-knappen skriver in (needs) hålls utanför poängklicket — med skälet
    'tryck talet först'. Talen hålls aldrig för poängens skull, och utan det talet i tal-knappen följer poängen med."""
    row = {"id": "a"}
    factors = {}
    cash = _p(row, {"cash": 40.0}, text="kassa 40")
    burn = _p(row, {"burn": 10.0}, text="burn 10")
    ds = _p(row, {"ds_runway": 1}, kind=rui.POANG, needs=("cash", "burn"), text="DS runway 1")
    bal = _p(factors, {"balans": 1}, kind=rui.POANG, needs=((row, "cash"), (row, "burn")), text="balans 1")
    hist = _p(row, {"ds_historik": 2}, kind=rui.POANG, text="historik 2")
    plan = rui.plan_bulk([cash, burn, ds, bal, hist])
    assert plan.tal == [cash, burn] and plan.poang == [hist]
    assert plan.held == [(ds, cash), (bal, cash)]
    skipped = rui._skipped(plan, rui.POANG)
    assert skipped == ["DS runway 1 — räknat på värdet före ”kassa 40”, som också föreslås. Skriv in talet först "
                       "(dess Använd eller Använd alla tal), så räknas förslaget om.",
                       "balans 1 — räknat på värdet före ”kassa 40”, som också föreslås. Skriv in talet först "
                       "(dess Använd eller Använd alla tal), så räknas förslaget om."]
    assert not rui._skipped(plan, rui.TAL)
    unsure = rui.Pending(row, {"cash": 40.0}, {}, None, "kassa?", rui.TAL, (), rui.MATCHED_DOUBT)
    assert rui.plan_bulk([unsure, ds, bal]).poang == [ds, bal]          # kassan är inte med i tal-klicket
    assert rui.plan_bulk([ds, bal]).poang == [ds, bal]


def test_never_bulk_covers_every_bara_du_field_in_the_catalog():
    from review import catalog
    leaves = set()
    for sheet in ("rule", "royalty", "sprott", "durrett", "tiggre", "insider"):
        for core in (False, True):
            fs = catalog.fields_for(sheet, {"position_pct": 6.0, "is_core": core}, position_pct=6.0)
            leaves |= {f.path.split(".")[-1] for f in fs if f.who == catalog.BARA_DU}
    fs = catalog.fields_for("scorecard", {}, strategies=("producenter", "tiggre", "insider"))
    leaves |= {f.path.split(".")[-1] for f in fs if f.who == catalog.BARA_DU}
    assert {"gate", "trigger", "position_pct", "position_pct_total", "is_core"} <= leaves
    assert leaves <= rui.NEVER_BULK, sorted(leaves - rui.NEVER_BULK)
    assert {"commodity", "ins_id"} <= rui.NEVER_BULK


def test_register_forces_identity_and_decisions_out_of_the_bulk(monkeypatch):
    monkeypatch.setattr(streamlit, "session_state", {})
    row = {"id": "r"}
    scope = rui.Scope("t")
    rui._stack().append(scope)
    try:
        rui._register(row, {"commodity": "Guld"}, {}, None, "råvara", rui.TAL)
        rui._register(row, {"gate": "Nej"}, {}, None, "grind", rui.POANG)
        rui._register(row, {"geo_now": 1.0, "position_pct": 2.0}, {}, None, "blandat", rui.TAL)
        rui._register(row, {"ev_ebitda": 9.0}, {}, None, "ev", rui.TAL)
        rui._register(row, {"ev_now": 9.0}, {}, None, "okänt slag", "annat")
    finally:
        rui._stack().remove(scope)
    assert [p.kind for p in scope.items] == [None, None, None, rui.TAL, None]
    rui._register(row, {"ev_ebitda": 9.0}, {}, None, "utanför", rui.TAL)  # utanför ett kort: ingenting
    assert not rui._stack()


def test_the_save_callback_runs_once_per_object():
    """Kortets 'lambda: _save(data)' från varje förslag är samma sak och körs en gång; en annan rad eller en annan
    funktion (NAV-parets on_apply) körs för sig."""
    saves = []
    a, b = {"n": "a"}, {"n": "b"}

    def save(d):
        return lambda: saves.append(d)

    def pair(d):
        return lambda: saves.append(("par", d["n"]))
    fns = [save(a), save(a), save(a), save(b), pair(a), pair(a)]
    out = rui.unique_callbacks(fns + [None])
    assert len(out) == 3
    rui.apply_all(((a, {"x": 1}, {}),), tuple(out))
    assert a["x"] == 1 and saves == [a, b, ("par", "a")]


# ═════════════════════════════════════════════════════════════════════════════
#  Durrett/Wolf Asymmetry: 'Använd alla' i förslagen ur granskningsarken
# ═════════════════════════════════════════════════════════════════════════════
def _prefill_app():
    import os as _o
    import sys as _s
    _s.path.insert(0, _o.environ["PR4_ROOT"])
    import storage
    from confidence import store as cs
    from confidence import ui as cui
    data = storage.session_load("confidence", cs.default())
    cui._render_prefill(data, cs.get(data, "EXA"))


def test_prefill_use_all_skips_maturity_and_overwrites_and_writes_once(monkeypatch):
    """Mognad (identitet) och ett förslag som ersätter ett värde du har tas inte med; resten skrivs in med ett klick."""
    import positions
    import storage
    from streamlit.testing.v1 import AppTest
    from confidence import store as cs
    from confidence.data.models import CompanyInput
    from confidence.data.provenance import dp

    c = CompanyInput(ticker="EXA", name="Exempel Guld AB", commodity="gold", stage="developer", maturity="pea")
    c.set("aisc", dp(1450.0, kind="ACTUAL", source="FS 2025", pub_date="2025-03-01", unit="USD/oz"))
    conf = cs.default()
    cs.put(conf, c)
    stores = {"confidence": conf,
              "producers": {"producers": [{"id": "r1", "ticker": "EXA", "unit_cost": 1300.0, "mine_life": 9.0,
                                           "date": "2026-12-01"}], "royalty": []},
              "tiggre": {"candidates": [{"id": "c1", "ticker": "EXA", "mcap": 60.0, "screen": {"fs": True}}]}}
    monkeypatch.setattr(storage, "session_load", lambda name, default=None, legacy_file=None:
                        streamlit.session_state.setdefault(name, copy.deepcopy(stores.get(name, default))))
    monkeypatch.setattr(positions, "view_rows", lambda strategy: [])
    monkeypatch.setenv("PR4_ROOT", ROOT)
    at = AppTest.from_function(_prefill_app, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    for key in ("cf_pf_EXA_aisc", "cf_pf_EXA_mine_life_years", "cf_pf_EXA_market_cap_musd", "cf_pf_EXA_maturity"):
        assert key in [b.key for b in at.button], key                     # varje förslag har kvar sitt Använd
    label, text, keys = _bulk(at.main, "Använd alla")
    assert label == "Använd alla (2)" and keys == ["cf_pfall_EXA"]
    listed = " | ".join(_listed(text))
    assert listed == ("Gruvlivslängd: 9 år (ESTIMATE, Granskningsarket Rick Rule, 2026-12-01) | "
                      "Börsvärde: 60 MUSD (ESTIMATE, Granskningsarket Tiggre)")
    assert "1,300" not in listed and "1300" not in listed and "Mognad" not in listed
    skipped = text.split("Tas inte med")[1]
    assert "Mognad: DFS/BFS (Tiggre: FS klar) — identitet, välj själv" in skipped
    assert "1,300 USD/enhet (ESTIMATE, Granskningsarket Rick Rule, 2026-12-01) — ersätter 1450, välj själv" in skipped
    before = copy.deepcopy(at.session_state["confidence"])
    assert before == conf                                                 # att öppna skriver ingenting
    at.button(key="cf_pfall_EXA").click().run()
    assert not at.exception, at.exception
    after = cs.get(at.session_state["confidence"], "EXA")
    assert after.get("mine_life_years").value == 9.0 and after.get("market_cap_musd").value == 60.0
    assert after.get("aisc").value == 1450.0 and after.maturity == "pea"  # dina värden och identiteten orörda
