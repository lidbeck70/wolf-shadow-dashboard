"""
Arken våg 2, PR 8 — härledda förslag och samma fakta mellan arken.

1. Härledda förslag ur Durrett-arkets egna tal och fältens tryckta regler (engines/durrett/refresh.py): första
   kassaflödesår = innevarande år för en producent, metallurgisk säkerhet 2 för en producent i produktion (ett
   poängförslag), fullt utspätt antal aktier = basic + optioner + warranter (+ konvertibler och övrigt; tomma räknas
   som 0 och texten säger det) och börsen ur tickerns suffix — bara när land eller region redan står och
   jurisdiktionspoängen inte ändras av börsen.
2. Samma fakta åt båda hållen: Rick Rule-kortets NAV och metallpris → Durrett (inte när NAV:n kom ur Durrett-arket),
   Tiggres närmaste katalysator → Durretts nästa milstolpe och år, Poängmodellens produktion ⇄ Durretts Produktion nu
   (bara koz guld), Durretts antal aktier → DS 'Fullt utspätt antal aktier' (miljoner), Durretts milstolpe och
   katalysatorer → Tiggres kalender, CSM:s Fin.behov (Base) = max(0, CapEx − kassa − åtagen finansiering), Lukacs FV:s
   Forward FCF ur samma korts CSM-scenario, kortets finansieringskatalysator in i DS ≥ 6-blocket, och Poängmodellens
   Durrett-del får DS-runwayen ur sifferuppdateringen.

Allt är förslag med källa och formel, aldrig förkryssat; inget skrivs när en sida öppnas och inget sparas utan 💾.
Ett tal som Använd skrev ur Durrett-arket föreslås aldrig tillbaka dit. Inga grindar, trösklar eller poängformler
ändrade. Påhittade bolag (EXA.ST 'Exempel Guld AB', EXB.TO 'Exempel Silver Corp'), inget nätverk.
"""
import copy
import html
import os
import sys
from datetime import date

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import controls_ui                                        # noqa: E402
import crosssheet as xs                                   # noqa: E402
import lukacs_ui                                          # noqa: E402
import tiggre                                             # noqa: E402
from confidence import prefill                            # noqa: E402
from confidence import store as cs                        # noqa: E402
from confidence.data.models import CompanyInput           # noqa: E402
from confidence.data.provenance import dp                 # noqa: E402
from engines.durrett import refresh as dr                 # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TODAY = date(2026, 12, 19)


def _pt(value, source="FS 2025", pub_date="2025-03-01", unit="", kind="ESTIMATE"):
    return dp(value, kind=kind, source=source, pub_date=pub_date, unit=unit)


def _company(ticker="EXA.ST", commodity="gold", stage="producer", maturity="production", **points) -> CompanyInput:
    c = CompanyInput(ticker=ticker, name="Exempel Guld AB", commodity=commodity, stage=stage, maturity=maturity)
    for key, point in points.items():
        c.set(key, point)
    return c


def _gold(**extra) -> CompanyInput:
    """Exempel Guld AB: producent i koz guld med aktiestruktur och antal aktier."""
    pts = dict(resource_unit=_pt("koz"), production_current=_pt(250.0, unit="koz/år"),
               shares_outstanding_m=_pt(128.5, unit="M"))
    pts.update(extra)
    return _company(**pts)


def _silver_dev(**extra) -> CompanyInput:
    """Exempel Silver Corp: utvecklare med CapEx och kassa, milstolpe och en katalysator."""
    pts = dict(capex_musd=_pt(450.0, unit="MUSD"), cash_musd=_pt(120.0, "Kvartalsrapport", "2026-11-01", "MUSD"),
               next_milestone=_pt("Byggbeslut", "Bolagets presentation", "2026-10-01"),
               next_milestone_year=_pt(2031, "Bolagets presentation", "2026-10-01", "år"))
    pts.update(extra)
    c = _company("EXB.TO", "silver", "developer", "dfs", **pts)
    c.name = "Exempel Silver Corp"
    c.catalysts = [{"name": "Bygglov", "type": "permit", "expected": "2031-Q2", "source": "Bolagets presentation"}]
    return c


def _store(*companies) -> dict:
    data = cs.default()
    for c in companies:
        cs.put(data, copy.deepcopy(c))
    return data


# ═════════════════════════════════════════════════════════════════════════════
#  1. Härledda förslag i Durrett-arket (rena)
# ═════════════════════════════════════════════════════════════════════════════
def test_first_cashflow_year_is_this_year_for_a_producer_with_an_empty_field():
    key, point, cur = dr.first_cashflow_year_offer(_company(), today=TODAY)
    assert (key, point.value, cur) == ("first_cashflow_year", 2026, None)
    assert point.note == "Härlett: producent → innevarande år (stage producer, 2026)"
    assert point.kind == "ESTIMATE" and point.source.startswith("Härlett ur arket") and point.unit == "år"
    assert not point.source_type and not point.pub_date                 # blåser inte upp Data Quality
    assert dr.first_cashflow_year_offer(_company(stage="developer"), today=TODAY) is None
    assert dr.first_cashflow_year_offer(_company(first_cashflow_year=_pt(2024, unit="år")), today=TODAY) is None


def test_metallurgy_is_a_score_offer_of_two_for_a_producer_in_production_only():
    key, point, cur = dr.metallurgy_offer(_company())
    assert (key, point.value, cur) == ("metallurgy_confidence", 2, None)
    assert point.note == "Härlett: kommersiell drift → 2 (stage producer, mognad Produktion)"
    assert "metallurgy_confidence" in dr.SCORE_KEYS
    assert dr.metallurgy_offer(_company(maturity="construction")) is None
    assert dr.metallurgy_offer(_company(stage="developer", maturity="production")) is None
    assert dr.metallurgy_offer(_company(metallurgy_confidence=_pt(1, unit="p"))) is None   # ditt omdöme står


def _shares(**pts) -> CompanyInput:
    base = dict(basic_shares_m=_pt(120.0, unit="M"), options_m=_pt(5.0, unit="M"), warrants_m=_pt(3.5, unit="M"))
    base.update(pts)
    return _company(**{k: v for k, v in base.items() if v is not None})


def test_fully_diluted_shares_sum_the_structure_and_say_blank_parts_count_as_zero():
    key, point, cur = dr.shares_outstanding_offer(_shares())
    assert (key, point.value, cur) == ("shares_outstanding_m", 128.5, None)
    assert point.note == ("Härlett: basic + optioner + warranter + konvertibler + övrigt (basic 120 + optioner 5 + "
                          "warranter 3,5 M; konvertibler och övrigt tomma räknas som 0)")
    _k, point, _c = dr.shares_outstanding_offer(_shares(convertible_shares_m=_pt(2.0, unit="M"),
                                                        other_dilutive_m=_pt(0.5, unit="M")))
    assert point.value == 131.0 and "tomma" not in point.note and "konvertibler 2 + övrigt 0,5 M" in point.note


def test_fully_diluted_shares_need_basic_options_and_warrants_and_replace_only_a_different_sum():
    assert dr.shares_outstanding_offer(_shares(warrants_m=None)) is None
    assert dr.shares_outstanding_offer(_shares(options_m=_pt(-1.0, unit="M"))) is None
    assert dr.shares_outstanding_offer(_shares(convertible_shares_m=_pt("ett par", unit="M"))) is None
    assert dr.shares_outstanding_offer(_shares(shares_outstanding_m=_pt(128.5, unit="M"))) is None
    _k, point, cur = dr.shares_outstanding_offer(_shares(shares_outstanding_m=_pt(110.0, unit="M")))
    assert point.value == 128.5 and cur == 110.0


def test_fully_diluted_shares_need_every_part_and_the_saved_count_in_millions():
    """Ett antal i tusental eller styck räknas aldrig om — och märktes annars M och passerade DS-kortets miljoner."""
    assert dr.shares_outstanding_offer(_shares(options_m=_pt(5000.0, unit="000"))) is None
    assert dr.shares_outstanding_offer(_shares(basic_shares_m=_pt(120000000.0, unit="st"))) is None
    assert dr.shares_outstanding_offer(_shares(convertible_shares_m=_pt(2000.0, unit="'000"))) is None
    assert dr.shares_outstanding_offer(_shares(shares_outstanding_m=_pt(110000.0, unit="000"))) is None
    zero = _pt(0.0, unit="M")
    assert dr.shares_outstanding_offer(_shares(basic_shares_m=zero, options_m=zero, warrants_m=zero)) is None
    assert dr.shares_outstanding_offer(_shares(basic_shares_m=_pt(True, unit="M"))) is None
    _k, point, _c = dr.shares_outstanding_offer(_shares(basic_shares_m=_pt(1250.25, unit="miljoner"),
                                                        options_m=_pt(5.0, unit="")))
    assert point.value == 1258.75 and "(basic 1 250,25 + optioner 5 + warranter 3,5 M" in point.note
    assert "e+" not in point.note


def test_derived_offers_include_the_new_offers_for_their_keys_only():
    c = _shares()
    keys = [k for k, _p, _c in dr.derived_offers(c)]
    assert {"first_cashflow_year", "metallurgy_confidence", "shares_outstanding_m"} <= set(keys)
    assert [k for k, _p, _c in dr.derived_offers(c, ("shares_outstanding_m",))] == ["shares_outstanding_m"]


def test_exchange_from_the_suffix_only_when_country_or_region_already_gives_the_score():
    c = _company("EXB.TO")
    assert dr.exchange_offer(c) is None                                 # varken land eller region
    c.country = "CA"
    assert dr.exchange_offer(c) == ("TSX", "Förslag: börs TSX (Härlett: tickerns suffix .TO → TSX). "
                                           "Jurisdiktionen räknas som förut på land CA.")
    c.country, c.jurisdiction = "", "Ontario"
    assert dr.exchange_offer(c)[0] == "TSX"
    c.exchange = "TSXV"
    assert dr.exchange_offer(c) is None                                 # din börs står
    s = _company("EXA.ST")
    s.country = "SE"
    assert dr.exchange_offer(s)[0] == "Nasdaq Stockholm"
    u = _company("EXA")
    u.country = "SE"
    assert dr.exchange_offer(u) is None                                 # inget suffix


def test_no_exchange_when_it_would_change_the_jurisdiction_score():
    """En TSX-noterad gruva med land 'Mali' (inte i landtabellen) fick annars Kanadas poäng ur börsen."""
    c = _company("EXB.TO")
    c.country = "Mali"
    assert dr.exchange_offer(c) is None
    c.country, c.jurisdiction = "", "Mali"                              # regionen ger poängen: börsen ändrar inget
    assert dr.exchange_offer(c)[0] == "TSX"


# ═════════════════════════════════════════════════════════════════════════════
#  2. Granskningsarken → Durrett (prefill, rena)
# ═════════════════════════════════════════════════════════════════════════════
def _rule(**row) -> dict:
    base = {"id": "r1", "ticker": "EXB.TO", "commodity": "Silver", "date": "2026-12-01", "nav_musd": 300.0,
            "nav_price": 28.0, "nav_source": "PEA 2025"}
    base.update(row)
    return {"producers": [base], "royalty": []}


def test_rule_nav_and_its_metal_price_are_offered_with_the_nav_source():
    out = prefill.from_producers(_company("EXB.TO", "silver", "developer", "pea"), _rule())
    nav, price = out["nav_musd"], out["npv_price_assumption"]
    assert (nav.value, nav.unit, price.value, price.unit) == (300.0, "MUSD", 28.0, "USD/oz")
    assert nav.source == price.source == "Granskningsarket Rick Rule — NAV-källa: PEA 2025"
    assert nav.kind == "ESTIMATE" and nav.pub_date == "2026-12-01"
    out = prefill.from_producers(_company("EXB.TO", "silver", "developer", "pea"), _rule(nav_source=""))
    assert out["nav_musd"].source == "Granskningsarket Rick Rule — NAV-källa: saknas på kortet"


def test_rule_nav_is_never_offered_back_when_it_came_from_durrett():
    out = prefill.from_producers(_company("EXB.TO", "silver", "developer", "pea"),
                                 _rule(nav_source="Durrett-arket: PEA 2025, 2025-05-01"))
    assert "nav_musd" not in out and "npv_price_assumption" not in out


def test_rule_metal_price_follows_only_the_same_commodity_and_the_fields_stages():
    other = prefill.from_producers(_company("EXB.TO", "gold", "developer", "pea"), _rule())
    assert "nav_musd" in other and "npv_price_assumption" not in other   # silverpris på ett guldbolag: aldrig
    prod = prefill.from_producers(_company("EXB.TO", "silver", "producer", "production"), _rule())
    assert "nav_musd" in prod and "npv_price_assumption" not in prod     # fältet gäller inte producenter


def _props(company, rule=None, tig=None) -> dict:
    return {k: (getattr(p, "value", p), a) for k, p, a in prefill.proposals(company, rule, tig)}


def test_rule_metal_price_never_goes_alone_next_to_another_nav_or_npv():
    """Priset hör till kortets NAV: inte bredvid Durretts annan NAV, inte bredvid en NPV ur en annan studie."""
    dev = _company("EXB.TO", "silver", "developer", "pea", nav_musd=_pt(250.0, "Analytiker 2026", unit="MUSD"),
                   npv_musd=_pt(180.0, "PEA 2024", unit="MUSD"))
    props = _props(dev, _rule(nav_source="Konsensus"))
    assert props["nav_musd"] == (300.0, True) and "npv_price_assumption" not in props
    npv_only = _company("EXB.TO", "silver", "developer", "pea", npv_musd=_pt(180.0, "PEA 2024", unit="MUSD"))
    props = _props(npv_only, _rule())
    assert props["nav_musd"] == (300.0, False) and "npv_price_assumption" not in props
    same = _company("EXB.TO", "silver", "developer", "pea", nav_musd=_pt(300.0, "Konsensus", unit="MUSD"))
    props = _props(same, _rule())
    assert "nav_musd" not in props and props["npv_price_assumption"] == (28.0, False)   # priset till samma NAV
    empty = _props(_company("EXB.TO", "silver", "developer", "pea"), _rule())
    assert empty["nav_musd"] == (300.0, False) and empty["npv_price_assumption"] == (28.0, False)


def test_rule_metal_price_is_dropped_when_tiggres_nav_takes_its_place():
    tig = {"candidates": [{"id": "c1", "ticker": "EXB.TO", "nav": 320.0, "screen": {}, "catalysts": []}]}
    props = _props(_company("EXB.TO", "silver", "developer", "pea"), _rule(), tig)
    assert props["nav_musd"] == (320.0, False) and "npv_price_assumption" not in props


def _tiggre(*cats) -> dict:
    return {"candidates": [{"id": "c1", "ticker": "EXB.TO", "screen": {}, "catalysts": list(cats)}]}


def test_tiggre_next_catalyst_becomes_the_next_milestone_and_its_year():
    cats = ({"id": "k1", "name": "Tidigare besked", "date": "2026-03-01", "status": tiggre.CAT_WAITING},
            {"id": "k2", "name": "Levererad studie", "date": "2027-01-15", "status": tiggre.CAT_DELIVERED},
            {"id": "k3", "name": "Bygglov", "date": "2027-Q4", "status": ""},
            {"id": "k4", "name": "Finansieringsbesked", "date": "2027-06", "status": tiggre.CAT_LATE_1},
            {"id": "k5", "name": "Utan datum", "date": "snart", "status": tiggre.CAT_WAITING})
    out = prefill.from_tiggre(_company("EXB.TO", "silver", "developer", "dfs"), _tiggre(*cats), today=TODAY)
    ms, year = out["next_milestone"], out["next_milestone_year"]
    assert (ms.value, year.value, year.unit) == ("Finansieringsbesked", 2027, "år")
    assert ms.source == "Granskningsarket Tiggre — katalysator Finansieringsbesked (2027-06)"
    assert ms.kind == "ESTIMATE"
    prod = prefill.from_tiggre(_company("EXB.TO", "silver", "producer", "production"), _tiggre(*cats), today=TODAY)
    assert "next_milestone" not in prod                                 # fältet gäller inte producenter


def test_a_catalyst_that_came_from_durrett_is_never_offered_back_as_the_milestone():
    data = _tiggre({"id": "k1", "name": "Byggbeslut", "date": "2031", "status": tiggre.CAT_WAITING})
    cand = data["candidates"][0]
    xs.mark_from_durrett(cand, "catalysts.0.name", "Byggbeslut", "nästa stora milstolpe Byggbeslut (2031)")
    assert xs.from_durrett(cand, "catalysts.0.name")
    assert prefill.from_tiggre(_company("EXB.TO", "silver", "developer", "dfs"), data, today=TODAY) == {}
    cand["catalysts"][0]["name"] = "Byggbeslut (nytt)"                  # du skrev om den: källan gäller inte längre
    assert not xs.from_durrett(cand, "catalysts.0.name")
    out = prefill.from_tiggre(_company("EXB.TO", "silver", "developer", "dfs"), data, today=TODAY)
    assert out["next_milestone"].value == "Byggbeslut (nytt)"


def test_milestone_year_only_goes_with_a_milestone_of_the_same_name():
    """Ett år ur en annan katalysator hamnar aldrig bredvid din milstolpe — inte heller via 'Använd alla'."""
    tig = _tiggre({"id": "k1", "name": "PFS klar", "date": "2027-Q3", "status": tiggre.CAT_WAITING})

    def props(**pts):
        c = _company("EXB.TO", "silver", "developer", "dfs", **pts)
        return {k: (p.value, a) for k, p, a in prefill.proposals(c, None, tig)
                if k in ("next_milestone", "next_milestone_year")}

    # ditt namn står, inget år: bara namnet, som ersättning (eget Använd, aldrig i 'Använd alla')
    assert props(next_milestone=_pt("Byggbeslut")) == {"next_milestone": ("PFS klar", True)}
    # ditt år står, inget namn: bara året, som ersättning
    assert props(next_milestone_year=_pt(2031, unit="år")) == {"next_milestone_year": (2027, True)}
    # samma milstolpe utan år: året (nytt); tomt: båda (nya, paret följs åt)
    assert props(next_milestone=_pt("pfs klar")) == {"next_milestone": ("PFS klar", True),
                                                     "next_milestone_year": (2027, False)}
    assert props() == {"next_milestone": ("PFS klar", False), "next_milestone_year": (2027, False)}
    assert props(next_milestone_year=_pt(2027, unit="år")) == {"next_milestone": ("PFS klar", False)}
    # annat namn och annat år: namnet som ersättning; året följer först när namnet är bytt
    assert props(next_milestone=_pt("Byggbeslut"), next_milestone_year=_pt(2031, unit="år")) == {
        "next_milestone": ("PFS klar", True)}


def test_a_report_is_never_the_next_milestone():
    cats = ({"id": "k1", "name": "Q3-rapport", "date": "2027-01", "status": tiggre.CAT_WAITING},
            {"id": "k2", "name": "Financial results Q4", "date": "2027-02", "status": ""},
            {"id": "k3", "name": "Bygglov", "date": "2027-Q4", "status": tiggre.CAT_WAITING})
    out = prefill.from_tiggre(_company("EXB.TO", "silver", "developer", "dfs"), _tiggre(*cats), today=TODAY)
    assert (out["next_milestone"].value, out["next_milestone_year"].value) == ("Bygglov", 2027)
    assert tiggre.is_report("Finansiell rapport Q4") and tiggre.is_report("Bokslutskommuniké")
    assert not tiggre.is_report("Finansieringsbesked") and not tiggre.is_report("Bygglov")


def test_milestone_year_is_written_as_a_year_in_the_offer_lists():
    from confidence import ui as cui
    point = prefill.from_tiggre(_company("EXB.TO", "silver", "developer", "dfs"),
                                _tiggre({"id": "k1", "name": "PFS klar", "date": "2027-Q3",
                                         "status": tiggre.CAT_WAITING}), today=TODAY)["next_milestone_year"]
    text = cui._describe(point, "År för nästa milstolpe")
    assert text.startswith("År för nästa milstolpe: 2027 år (ESTIMATE, Granskningsarket Tiggre") and "2,027" not in text
    assert cui._describe(_pt(17, unit="år"), "Gruvlivslängd") == "Gruvlivslängd: 17 år (ESTIMATE, FS 2025, 2025-03-01)"
    assert cui._describe(_pt(1250.5, unit="MUSD"), "NAV").startswith("NAV: 1,250.5 MUSD")   # andra tal som förut
    assert cui._offer_num(2026, "år") == "2026" and cui._offer_num(128.5, "M") == "128,5"


def _scoring(**row) -> dict:
    base = {"id": "q1", "ticker": "EXA.ST", "commodity": "Guld", "prod": 240.0, "factors": {}}
    base.update(row)
    return {"sprott": [], "durrett": [base]}


def test_scoring_production_goes_to_durrett_only_for_gold_in_koz():
    out = prefill.from_scoring(_gold(), _scoring())
    p = out["production_current"]
    assert (p.value, p.unit, p.kind) == (240.0, "koz/år", "ESTIMATE")
    assert p.source == "Granskningsarket Poängmodellen — Produktion (koz/år)"
    assert p.pub_date is None                                           # kortet har inget datum
    assert prefill.from_scoring(_gold(), _scoring(date="2026-11-30"))["production_current"].pub_date == "2026-11-30"
    assert prefill.from_scoring(_gold(resource_unit=_pt("oz")), _scoring()) == {}
    assert prefill.from_scoring(_gold(), _scoring(commodity="Silver")) == {}
    with_by = _gold()
    with_by.secondary_commodity = "copper"                              # AuEq är inte guldets uns
    assert prefill.from_scoring(with_by, _scoring()) == {}
    assert prefill.from_scoring(_gold(), _scoring(prod=None)) == {}


def test_scoring_production_written_from_durrett_is_never_offered_back():
    data = _scoring(prod=250.0)
    xs.mark_from_durrett(data["durrett"][0], "prod", 250.0, "Produktion nu 250 koz/år guld")
    assert prefill.from_scoring(_gold(production_current=_pt(200.0, unit="koz/år")), data) == {}


def test_proposals_take_the_scoring_store_and_skip_what_durrett_already_has():
    props = prefill.proposals(_gold(), None, None, _scoring())
    assert [(k, p.value) for k, p, _a in props] == [("production_current", 240.0)]
    assert prefill.proposals(_gold(production_current=_pt(240.0, unit="koz/år")), None, None, _scoring()) == []
    assert prefill.proposals(_gold(), None, None) == []                 # som förut utan Poängmodellen


# ═════════════════════════════════════════════════════════════════════════════
#  3. Durrett → granskningsarken (crosssheet, rena)
# ═════════════════════════════════════════════════════════════════════════════
def test_scoring_production_offer_is_gold_in_koz_with_source_and_date():
    assert xs.scoring_prod_offer(_gold(), "Guld", "EXA.ST") == (
        250.0, "🤖 Durrett-arket: Produktion nu 250 koz/år guld (Enhet för resurser/produktion koz) — FS 2025, "
               "2025-03-01")
    assert xs.scoring_prod_offer(_gold(), "Silver") is None
    assert xs.scoring_prod_offer(_gold(resource_unit=_pt("Moz")), "Guld") is None
    assert xs.scoring_prod_offer(_gold(production_current=_pt(250.0, unit="t/år")), "Guld") is None
    looped = _gold(production_current=_pt(240.0, "Granskningsarket Poängmodellen — Produktion (koz/år)",
                                          unit="koz/år"))
    assert xs.scoring_prod_offer(looped, "Guld") is None                # kom ur Poängmodellen: aldrig tillbaka


def test_ds_shares_offer_is_the_count_in_millions_written_exactly():
    assert xs.ds_shares_offer(_gold(), "EXA.ST") == (
        128.5, "🤖 Durrett-arket: fullt utspätt antal aktier 128,5 miljoner — FS 2025, 2025-03-01")
    assert xs.ds_shares_offer(_gold(shares_outstanding_m=_pt(1250.25, unit="million")))[0] == 1250.25
    assert "1 250,25 miljoner" in xs.ds_shares_offer(_gold(shares_outstanding_m=_pt(1250.25, unit="M")))[1]
    assert xs.ds_shares_offer(_gold(shares_outstanding_m=_pt(128500.0, unit="000"))) is None
    assert xs.millions("") and xs.millions("M") and xs.millions("miljoner")
    assert not xs.millions("USD") and not xs.millions("'000")


def test_financing_need_is_capex_minus_cash_minus_committed_and_says_blank_counts_as_zero():
    need, text = xs.financing_need_offer(_silver_dev(), "EXB.TO")
    assert need == 330.0
    assert text == ("🤖 Durrett-arket: Härlett: Fin.behov = max(0, CapEx − kassa − åtagen finansiering) "
                    "(450 − 120 − 0 = 330 MUSD; åtagen finansiering saknas — räknas som 0) — CapEx: FS 2025, "
                    "2025-03-01; kassa: Kvartalsrapport, 2026-11-01")
    need, text = xs.financing_need_offer(_silver_dev(committed_financing_musd=_pt(400.0, unit="MUSD")))
    assert need == 0.0 and "saknas" not in text                         # aldrig negativt
    assert text.endswith("— CapEx: FS 2025, 2025-03-01; kassa: Kvartalsrapport, 2026-11-01; "
                         "åtagen finansiering: FS 2025, 2025-03-01")


def test_financing_need_needs_capex_and_amounts_in_musd():
    c = _silver_dev()
    c.fields.pop("capex_musd")
    assert xs.financing_need_offer(c) is None
    assert xs.financing_need_offer(_silver_dev(cash_musd=_pt(2000.0, unit="R million"))) is None
    assert xs.financing_need_offer(_silver_dev(capex_musd=_pt(450.0, unit="US$ 000"))) is None


def test_durrett_catalysts_are_the_milestone_with_a_whole_year_and_the_catalyst_list():
    found = xs.durrett_catalysts(_silver_dev(), "EXB.TO")
    assert [(c.name, c.when) for c in found] == [("Byggbeslut", "2031"), ("Bygglov", "2031-Q2")]
    assert found[0].text == ("🤖 Durrett-arket: nästa stora milstolpe Byggbeslut (2031) — Bolagets presentation, "
                             "2026-10-01")
    assert found[1].text == ("🤖 Durrett-arket: katalysator Bygglov (2031-Q2) — katalysatorlistan, källa: "
                             "Bolagets presentation")
    half = xs.durrett_catalysts(_silver_dev(next_milestone_year=_pt(2031.5, unit="år")))
    assert [c.name for c in half] == ["Bygglov"]                        # 2031,5 skrivs aldrig om till en månad
    looped = _silver_dev(next_milestone=_pt("Byggbeslut", "Granskningsarket Tiggre — katalysator Byggbeslut (2031)"))
    looped.catalysts.append({"name": "Studie", "expected": "2032", "source": "Granskningsarket Tiggre"})
    assert [c.name for c in xs.durrett_catalysts(looped)] == ["Bygglov"]


def test_tiggre_catalyst_offers_skip_names_on_the_card_and_past_or_unreadable_dates():
    found = [xs.Catalyst("Byggbeslut", "2031", "t1"), xs.Catalyst("Bygglov", "2031-Q2", "t2"),
             xs.Catalyst("Gammal", "2025", "t3"), xs.Catalyst("Oläslig", "snart", "t4")]
    cand = {"catalysts": [{"id": "k1", "name": "bygglov", "date": "2031", "status": tiggre.CAT_WAITING}]}
    assert [c.name for c in tiggre.catalyst_offers(cand, found, today=TODAY)] == ["Byggbeslut"]


def test_fin_catalysts_are_the_cards_waiting_financing_catalysts():
    row = {"catalysts": [
        {"id": "a", "name": "Finansieringsbesked", "date": "2027-Q1", "status": tiggre.CAT_WAITING},
        {"id": "b", "name": "Riktad emission", "date": "2027-03", "status": ""},
        {"id": "c", "name": "Bygglov", "date": "2027-Q2", "status": tiggre.CAT_WAITING},
        {"id": "d", "name": "Project financing", "date": "2026-06", "status": tiggre.CAT_DELIVERED},
        {"id": "e", "name": "Finansiering", "date": "", "status": tiggre.CAT_WAITING}]}
    assert controls_ui.fin_catalysts(row, today=TODAY) == [("Finansieringsbesked", "2027-Q1"),
                                                           ("Riktad emission", "2027-03")]
    assert controls_ui.fin_catalysts({}) == []


def test_fin_catalysts_never_offer_an_overdue_unreadable_or_report_catalyst():
    """Förslaget låser upp köpet: 'snart', ett förfallet datum och en rapport föreslås aldrig."""
    row = {"catalysts": [
        {"id": "a", "name": "Finansieringsbesked", "date": "snart", "status": tiggre.CAT_WAITING},
        {"id": "b", "name": "Finansieringsbesked", "date": "2025-03", "status": tiggre.CAT_WAITING},
        {"id": "c", "name": "Q4 financial report", "date": "2027-02", "status": tiggre.CAT_WAITING},
        {"id": "d", "name": "Financial results Q3", "date": "2027-03", "status": ""},
        {"id": "e", "name": "Finansiell rapport Q4", "date": "2027-02", "status": tiggre.CAT_LATE_1}]}
    assert controls_ui.fin_catalysts(row, today=TODAY) == []
    row["catalysts"].append({"id": "f", "name": "Project financing", "date": "2026-12", "status": ""})
    assert controls_ui.fin_catalysts(row, today=TODAY) == [("Project financing", "2026-12")]   # månadens sista dag


def test_fv_forward_fcf_offer_is_the_cards_csm_scenario_labelled_as_such():
    row = {"csm_kind": "producent", "csm": {"Base": {"price": 2400.0, "fcf_musd": 120.0}, "Bear": {"price": 1800.0}}}
    assert lukacs_ui.csm_fcf_offer(row, "Base") == (
        120.0, "Härlett: Forward FCF Base = CSM Base på kortet (FCF 120 MUSD vid råvarupris 2 400) — "
               "CSM-scenariots pris, inte ett normaliserat pris")
    assert lukacs_ui.csm_fcf_offer(row, "Bear") is None
    assert lukacs_ui.csm_fcf_offer({**row, "csm_kind": "utvecklare"}, "Base") is None
    assert lukacs_ui.csm_fcf_offer({}, "Base") is None


# ═════════════════════════════════════════════════════════════════════════════
#  4. Sidorna (AppTest) — förslagen syns, inget skrivs vid öppning, Använd skriver i sessionen
# ═════════════════════════════════════════════════════════════════════════════
def _md(at) -> str:
    return html.unescape(" ".join(m.value for m in at.markdown))


def _captions(at) -> list:
    return [c.value for c in at.caption]


def _buttons(at) -> set:
    return {b.key for b in at.button}


@pytest.fixture
def page(monkeypatch):
    """Arksidan med fejkad lagring (Durrett-arket i 'confidence') — inget nätverk, inget sparas (💾 räknas)."""
    from streamlit.testing.v1 import AppTest
    import gist_storage
    import refresh_ui
    import screens_ui
    import storage

    saves: list = []

    def make(name: str, stores: dict, blob=None, state=None):
        monkeypatch.setattr(lukacs_ui, "_live_fx", lambda ccy: None)
        monkeypatch.setattr(gist_storage, "load_blob", lambda n, default=None: default)
        monkeypatch.setattr(refresh_ui, "load_refresh", lambda: blob or {})
        monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
        monkeypatch.setattr(storage, "load_json", lambda n, default=None: copy.deepcopy(stores.get(n, default)))
        monkeypatch.setattr(storage, "legacy_gist", lambda f: None)

        def _save(n):
            saves.append(n)
            return storage.SaveResult(n, "abc1234def", "https://x", "2026-11-09T10:00:00Z")
        monkeypatch.setattr(storage, "save_session", _save)

        def app(name, root):
            import sys as _s
            _s.path.insert(0, root)
            if name == "Poängmodell":
                import scoring
                scoring.render_scoring_page()
            elif name == "Tiggre":
                import tiggre as _t
                _t.render_tiggre_page()
            else:
                from engines.durrett.ui import render_durrett_page
                render_durrett_page()
        at = AppTest.from_function(app, args=(name, ROOT), default_timeout=120)
        for k, v in (state or {}).items():
            at.session_state[k] = v
        at.run()
        assert not at.exception, at.exception
        return at

    make.saves = saves
    return make


# ── Poängmodellen (Durrett-delen) ────────────────────────────────────────────
def _scoring_page(page, row=None, company=None, blob=None):
    import scoring
    row = row or {"id": "q1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Guld", "factors": {}}
    stores = {"scoring": {"sprott": [], "durrett": [row]}, "confidence": _store(company or _gold())}
    return page("Poängmodell", stores, blob=blob, state={scoring.WHICH_KEY: scoring.WHICH_FOR["durrett"]})


def test_scoring_durrett_card_offers_koz_production_and_writes_nothing_on_open(page):
    at = _scoring_page(page)
    assert ("🤖 Durrett-arket: Produktion nu 250 koz/år guld (Enhet för resurser/produktion koz) — FS 2025, "
            "2025-03-01") in _md(at)
    row = at.session_state["scoring"]["durrett"][0]
    assert "prod" not in row and "sources" not in row and not page.saves
    at.button(key="rf_offer_xs_sc_prod_q1").click().run()
    assert not at.exception, at.exception
    row = at.session_state["scoring"]["durrett"][0]
    assert row["prod"] == 250.0 and at.number_input(key="sc_prod_q1").value == 250.0
    assert xs.from_durrett(row, "prod") and not page.saves               # sessionen, inte Gist
    assert "rf_offer_xs_sc_prod_q1" not in _buttons(at)
    assert prefill.from_scoring(_gold(production_current=_pt(200.0, unit="koz/år")),
                                at.session_state["scoring"]) == {}      # aldrig tillbaka till Durrett-arket


def test_scoring_durrett_card_on_a_moz_sheet_gets_no_production(page):
    at = _scoring_page(page, company=_gold(resource_unit=_pt("Moz")))
    assert "rf_offer_xs_sc_prod_q1" not in _buttons(at) and "Produktion nu" not in _md(at)


def test_scoring_durrett_ds_gets_the_runway_from_the_nightly_cash_and_burn(page):
    blob = {"generated": "2026-12-17T05:00:00+00:00",
            "rows": {"scoring:q1": {"ticker": "EXA.ST", "name": "Exempel Guld AB", "asof": "2026-12-17",
                                    "cash_musd": 10.0, "burn_musd": 20.0}}}
    at = _scoring_page(page, blob=blob)
    assert "rf_offer_ds_ds_q1_ds_runway" in _buttons(at)
    assert "ds_runway" not in at.session_state["scoring"]["durrett"][0]
    at.button(key="rf_offer_ds_ds_q1_ds_runway").click().run()
    assert not at.exception, at.exception
    assert at.session_state["scoring"]["durrett"][0]["ds_runway"] == 2   # 6 mån → < 12 mån = 2


# ── Tiggre ───────────────────────────────────────────────────────────────────
def _tiggre_page(page, cand: dict, company=None):
    stores = {"tiggre": {"candidates": [cand], "positions": [], "closed": [], "parked": []},
              "confidence": _store(company or _silver_dev(shares_outstanding_m=_pt(96.0, unit="M")))}
    return page("Tiggre", stores)


def _cand(**extra) -> dict:
    base = {"id": "c1", "ticker": "EXB.TO", "name": "Exempel Silver Corp", "screen": {}, "factors": {},
            "downside": -40.0, "catalysts": []}
    base.update(extra)
    return base


def test_tiggre_offers_shares_financing_need_and_durrett_catalysts_and_writes_nothing_on_open(page):
    at = _tiggre_page(page, _cand())
    keys = _buttons(at)
    for k in ("rf_offer_xs_ds_ds_c1_fds", "rf_offer_xs_csm_need_csm_c1", "rf_offer_xs_tg_cat_c1_0",
              "rf_offer_xs_tg_cat_c1_1"):
        assert k in keys, k
    md = _md(at)
    assert "🤖 Durrett-arket: fullt utspätt antal aktier 96 miljoner — FS 2025, 2025-03-01" in md
    assert "Härlett: Fin.behov = max(0, CapEx − kassa − åtagen finansiering) (450 − 120 − 0 = 330 MUSD" in md
    assert "🤖 Durrett-arket: nästa stora milstolpe Byggbeslut (2031)" in md
    cand = at.session_state["tiggre"]["candidates"][0]
    assert cand == _cand() and not page.saves                             # att öppna skriver ingenting


def test_tiggre_use_writes_each_offer_in_the_session_only(page):
    at = _tiggre_page(page, _cand())
    at.button(key="rf_offer_xs_ds_ds_c1_fds").click().run()
    assert not at.exception, at.exception
    at.button(key="rf_offer_xs_csm_need_csm_c1").click().run()
    assert not at.exception, at.exception
    at.button(key="rf_offer_xs_tg_cat_c1_0").click().run()
    assert not at.exception, at.exception
    cand = at.session_state["tiggre"]["candidates"][0]
    assert cand["fully_diluted_shares"] == 96.0
    assert cand["csm"]["Base"]["financing_need"] == 330.0
    cat = cand["catalysts"][0]
    assert (cat["name"], cat["date"], cat["status"]) == ("Byggbeslut", "2031", tiggre.CAT_WAITING)
    assert xs.from_durrett(cand, "catalysts.0.name") and xs.from_durrett(cand, "catalysts.0.date")
    assert not page.saves
    keys = _buttons(at)
    assert "rf_offer_xs_ds_ds_c1_fds" not in keys and "rf_offer_xs_csm_need_csm_c1" not in keys
    assert [k for k in keys if k.startswith("rf_offer_xs_tg_cat_c1_")] == ["rf_offer_xs_tg_cat_c1_0"]   # Bygglov kvar
    assert prefill.from_tiggre(_silver_dev(), at.session_state["tiggre"]) == {}   # milstolpen går aldrig tillbaka


def test_tiggre_ds_lock_offers_the_cards_financing_catalyst_inside_the_block(page):
    cand = _cand(ds_runway=2, ds_aktier_3ar=2, ds_historik=2,
                 catalysts=[{"id": "k1", "name": "Finansieringsbesked", "date": "2031-Q1",
                             "status": tiggre.CAT_WAITING}])
    at = _tiggre_page(page, cand)
    assert "rf_offer_ds_ds_c1_fincat_0" in _buttons(at)
    assert "🤖 Katalysatorkalendern på kortet: Finansieringsbesked (2031-Q1) — som finansieringskatalysator" in _md(at)
    assert "fin_catalyst_text" not in at.session_state["tiggre"]["candidates"][0]
    at.button(key="rf_offer_ds_ds_c1_fincat_0").click().run()
    assert not at.exception, at.exception
    c = at.session_state["tiggre"]["candidates"][0]
    assert (c["fin_catalyst_text"], c["fin_catalyst_date"]) == ("Finansieringsbesked", "2031-Q1")
    assert "rf_offer_ds_ds_c1_fincat_0" not in _buttons(at) and not page.saves


def test_tiggre_without_a_lock_or_durrett_row_has_no_new_offers(page):
    cand = _cand(ticker="EXC.TO", catalysts=[{"id": "k1", "name": "Finansieringsbesked", "date": "2031-Q1",
                                              "status": tiggre.CAT_WAITING}])
    at = _tiggre_page(page, cand)
    keys = _buttons(at)
    assert not [k for k in keys if k.startswith(("rf_offer_xs_ds_", "rf_offer_xs_csm_need_", "rf_offer_xs_tg_cat_",
                                                 "rf_offer_ds_ds_c1_fincat_"))]


# ── Durrett-arket ────────────────────────────────────────────────────────────
def _durrett_page(page, company, sub, scoring=None, tiggre_store=None):
    stores = {"confidence": _store(company), "producers": {"producers": [], "royalty": []},
              "tiggre": tiggre_store or {"candidates": []}, "scoring": scoring or {"sprott": [], "durrett": []}}
    return page("Durrett", stores, state={f"durrett_row_sub_{company.ticker}": sub})


def _conf_company(at, ticker) -> dict:
    return at.session_state["confidence"]["companies"][ticker]


def test_durrett_identity_offers_the_exchange_from_the_suffix(page):
    c = _silver_dev()
    c.country = "CA"
    at = _durrett_page(page, c, "Mer")
    assert ("Förslag: börs TSX (Härlett: tickerns suffix .TO → TSX). Jurisdiktionen räknas som förut på land CA."
            in _captions(at))
    assert _conf_company(at, "EXB.TO")["exchange"] == "" and not page.saves
    at.button(key="cf_exch_EXB.TO").click().run()
    assert not at.exception, at.exception
    assert _conf_company(at, "EXB.TO")["exchange"] == "TSX" and not page.saves
    assert "cf_exch_EXB.TO" not in _buttons(at)


def test_durrett_without_country_or_region_gets_no_exchange(page):
    at = _durrett_page(page, _silver_dev(), "Mer")
    assert "cf_exch_EXB.TO" not in _buttons(at)


def test_durrett_sheet_offers_the_derived_fields_with_their_formula(page):
    c = _shares(resource_unit=_pt("koz"))
    at = _durrett_page(page, c, "Arket")
    caps = _captions(at)
    year = date.today().year
    assert (f"Förslag: Första kassaflöde (år) {year} (Härlett: producent → innevarande år (stage producer, {year}))"
            in caps)
    assert any(t.startswith("Förslag: Antal aktier (fullt utspätt) 128,5 (Härlett: basic + optioner") for t in caps)
    before = copy.deepcopy(_conf_company(at, "EXA.ST"))
    assert "first_cashflow_year" not in before["fields"] and not page.saves
    at.button(key="cf_dv_EXA.ST_shares_outstanding_m").click().run()
    assert not at.exception, at.exception
    p = _conf_company(at, "EXA.ST")["fields"]["shares_outstanding_m"]
    assert p["value"] == 128.5 and p["kind"] == "ESTIMATE" and p["source"].startswith("Härlett ur arket")
    assert not p.get("source_type") and not page.saves


def test_durrett_all_fields_show_metallurgy_as_a_score_offer(page):
    at = _durrett_page(page, _company(), "Mer")
    hits = [t for t in _captions(at) if t.startswith("Förslag: Metallurgisk säkerhet")]
    assert hits == ["Förslag: Metallurgisk säkerhet 2 p — poängförslag (Härlett: kommersiell drift → 2 "
                    "(stage producer, mognad Produktion))"]
    assert "metallurgy_confidence" not in _conf_company(at, "EXA.ST")["fields"]


def test_durrett_prefill_lists_the_scoring_production(page):
    c = _company(resource_unit=_pt("koz"))
    stores = {"confidence": _store(c), "producers": {"producers": [], "royalty": []}, "tiggre": {"candidates": []}}
    at = page("Durrett", stores, state={f"durrett_row_sub_{c.ticker}": "Mer", "scoring": _scoring()})  # redan laddad
    assert "cf_pf_EXA.ST_production_current" in _buttons(at)
    assert "production_current" not in _conf_company(at, "EXA.ST")["fields"]
    at.button(key="cf_pf_EXA.ST_production_current").click().run()
    assert not at.exception, at.exception
    p = _conf_company(at, "EXA.ST")["fields"]["production_current"]
    assert p["value"] == 240.0 and p["source"] == "Granskningsarket Poängmodellen — Produktion (koz/år)"
    assert not page.saves


def test_durrett_prefill_shows_the_milestone_year_as_a_year_and_never_alone_next_to_your_milestone(page):
    pfs = {"id": "k1", "name": "PFS klar", "date": "2031-Q3", "status": tiggre.CAT_WAITING}
    cand = {"id": "c1", "ticker": "EXB.TO", "screen": {}, "catalysts": [pfs]}
    dev = _company("EXB.TO", "silver", "developer", "dfs")
    at = _durrett_page(page, dev, "Mer", tiggre_store={"candidates": [copy.deepcopy(cand)]})
    md = _md(at)
    assert "År för nästa milstolpe: 2031 år (ESTIMATE, Granskningsarket Tiggre — katalysator PFS klar (2031-Q3))" in md
    assert "2,031" not in md and not page.saves
    assert {"cf_pf_EXB.TO_next_milestone", "cf_pf_EXB.TO_next_milestone_year"} <= _buttons(at)
    mine = _company("EXB.TO", "silver", "developer", "dfs", next_milestone=_pt("Byggbeslut"))
    at = _durrett_page(page, mine, "Mer", tiggre_store={"candidates": [copy.deepcopy(cand)]})
    keys = _buttons(at)
    assert "cf_pf_EXB.TO_next_milestone" in keys and "cf_pf_EXB.TO_next_milestone_year" not in keys
    assert "År för nästa milstolpe" not in _md(at)                     # inte heller i 'Använd alla'
    assert _conf_company(at, "EXB.TO")["fields"]["next_milestone"]["value"] == "Byggbeslut"


# ── Lukacs FV (render_fv direkt) ─────────────────────────────────────────────
def _fv_app():
    import streamlit as _st
    import lukacs_ui as _lu
    _lu.render_fv(_st.session_state["fv_row"], "r1")


def test_fv_offers_forward_fcf_from_the_cards_csm_and_writes_only_on_use(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(lukacs_ui, "_live_fx", lambda ccy: None)
    row = {"id": "r1", "ticker": "EXA.ST", "csm_kind": "producent",
           "csm": {"Base": {"price": 2400.0, "fcf_musd": 120.0}}}
    at = AppTest.from_function(_fv_app, default_timeout=60)
    at.session_state["fv_row"] = copy.deepcopy(row)
    at.run()
    assert not at.exception, at.exception
    assert "rf_offer_fv_csm_fv_r1_Base" in _buttons(at)
    assert "rf_offer_fv_csm_fv_r1_Bear" not in _buttons(at)
    assert at.session_state["fv_row"]["fv"]["Base"].get("forward_fcf_musd") is None
    at.button(key="rf_offer_fv_csm_fv_r1_Base").click().run()
    assert not at.exception, at.exception
    assert at.session_state["fv_row"]["fv"]["Base"]["forward_fcf_musd"] == 120.0
    assert at.number_input(key="fv_r1_Base_fcf").value == 120.0
    assert "rf_offer_fv_csm_fv_r1_Base" not in _buttons(at)


def test_durrett_prefill_never_loads_the_scoring_store_on_open(page):
    """Poängmodellen läses bara när den redan ligger i sessionen: att öppna Durrett laddar aldrig dess lager (den
    gamla Gist-filen räknas som osparad vid migrering). Utan Poängmodellen i sessionen: inget produktionsförslag."""
    at = _durrett_page(page, _company(resource_unit=_pt("koz")), "Mer", scoring=_scoring())
    assert "scoring" not in at.session_state
    assert "cf_pf_EXA.ST_production_current" not in _buttons(at)
    assert "production_current" not in _conf_company(at, "EXA.ST")["fields"] and not page.saves


def test_scoring_data_reads_the_session_only():
    from streamlit.testing.v1 import AppTest

    def app():
        import streamlit as st

        import crosssheet
        st.session_state["before"] = crosssheet.scoring_data()
        st.session_state["scoring"] = {"sprott": [], "durrett": [{"id": "q1"}]}
        st.session_state["after"] = crosssheet.scoring_data()

    at = AppTest.from_function(app, default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.session_state["before"] == {}
    assert at.session_state["after"] == {"sprott": [], "durrett": [{"id": "q1"}]}
