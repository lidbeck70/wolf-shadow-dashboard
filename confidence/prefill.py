"""
confidence/prefill.py — förslag ur det som redan finns i panelen.

Granskningsarken (Rick Rule/Royalty C, Tiggre) och kontrollerna (AQS, DS)
innehåller bedömningar som Confidence score annars skulle fråga om igen.
Här översätts de till Datapoints med källa "Granskningsarket …" och kind
ESTIMATE — som FÖRSLAG. Inget skrivs in utan att användaren trycker Använd.
Rena funktioner på de sparade dict:arna (data/producers.json, data/tiggre.json).

Arken våg 2: Rick Rule-kortets NAV och metallpris i NAV, Tiggres nästa
katalysator som milstolpe och Poängmodellens produktion (bara koz guld).
Ett tal som kom ur Durrett-arket (NAV-källan 'Durrett-arket: …', eller
källan Använd skrev på kortet, crosssheet.from_durrett) föreslås aldrig
tillbaka.
"""

from __future__ import annotations

from typing import Optional

from confidence.config import FIELD_BY_KEY
from confidence.data.models import CompanyInput
from confidence.data.provenance import Datapoint, dp

_SRC_AQS = "Granskningsarket Rick Rule — AQS (controls)"
_SRC_DS = "Granskningsarket Rick Rule — DS (controls)"
_SRC_RULE = "Granskningsarket Rick Rule"
_SRC_TIGGRE = "Granskningsarket Tiggre"
_SRC_SCORING = "Granskningsarket Poängmodellen"
_DURRETT = "Durrett-arket"          # crosssheet.SOURCE — ett tal därifrån föreslås aldrig tillbaka

# AQS 0/1/2 → Resource & Project Quality-delpoäng (config.RESOURCE_SUB max)
_AQS_MAP = {
    "aqs_kostnad": ("res_grade", {0: 0, 1: 1, 2: 2}),
    "aqs_livslangd": ("res_mine_life", {0: 0, 1: 0, 2: 1}),
    "aqs_metallurgi": ("res_metallurgy", {0: 0, 1: 0, 2: 1}),
    "aqs_infrastruktur": ("res_infrastructure", {0: 0, 1: 2, 2: 4}),
    "aqs_expansion": ("res_expansion", {0: 0, 1: 1, 2: 3}),
    "aqs_management": ("mgmt_track_record", {0: 0, 1: 0, 2: 1}),
}


def _num(v) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def _find(rows: list, ticker: str) -> Optional[dict]:
    t = (ticker or "").strip().upper()
    for r in rows or []:
        if str(r.get("ticker") or "").strip().upper() == t:
            return r
    return None


def from_producers(company: CompanyInput, producers_data: Optional[dict]) -> dict:
    """Rick Rule-/Royalty C-raden med samma ticker → {fältnyckel: Datapoint}."""
    out: dict = {}
    if not producers_data:
        return out
    row = _find(producers_data.get("producers") or [], company.ticker) or \
        _find(producers_data.get("royalty") or [], company.ticker)
    if not row:
        return out
    when = str(row.get("date") or "") or None
    for akey, (fkey, table) in _AQS_MAP.items():
        v = _num(row.get(akey))
        if v is not None:
            out[fkey] = dp(table.get(int(v), 0), kind="ESTIMATE", source=_SRC_AQS, source_type="mixed",
                           pub_date=when, note=f"{akey} = {int(v)}")
    try:
        import controls as ctl
        ds = ctl.ds_total(row)
    except Exception:                                   # pragma: no cover
        ds = None
    if ds is not None:
        out["dilution_score"] = dp(ds, kind="ESTIMATE", source=_SRC_DS, source_type="mixed", pub_date=when)
    for rkey, fkey, unit in (("unit_cost", "aisc", "USD/enhet"), ("mine_life", "mine_life_years", "år"),
                             ("price", "commodity_price", "USD/enhet")):
        v = _num(row.get(rkey))
        if v is not None:
            out[fkey] = dp(v, kind="ESTIMATE", source=_SRC_RULE, source_type="mixed", pub_date=when, unit=unit)
    out.update(_rule_nav(company, row, when))
    return out


def _free_or(company: CompanyInput, key: str, value: float) -> bool:
    """Är Durrett-radens fält tomt, eller står samma tal där redan?"""
    p = company.get(key)
    return p is None or p.missing or _num(p.value) == value


def _rule_nav(company: CompanyInput, row: dict, when: Optional[str]) -> dict:
    """Rick Rule-kortets NAV efter skatt → NAV (efter skatt), och metallpriset i NAV → Råvarupris i NPV — samma par som
    ai/extract_prompt.ALIASES. Priset följer bara med NAV:n: bara när Durrett-radens NAV och NPV är tomma eller redan
    är kortets NAV (annars vore det priset till ett tal det aldrig räknades på), bara för stages fältet gäller och bara
    när kortets råvara är Durrett-radens (samma prisenhet; inget räknas om). Ingenting när NAV-källan säger att NAV:n
    kom ur Durrett-arket (crosssheet.nav_offer skriver 'Durrett-arket: …')."""
    nav = _num(row.get("nav_musd"))
    nav_src = str(row.get("nav_source") or "").strip()
    if nav is None or nav <= 0 or nav_src.startswith(_DURRETT):
        return {}
    src = f"{_SRC_RULE} — NAV-källa: {nav_src or 'saknas på kortet'}"
    out = {"nav_musd": dp(nav, kind="ESTIMATE", source=src, source_type="mixed", pub_date=when, unit="MUSD")}
    price = _num(row.get("nav_price"))
    stages = FIELD_BY_KEY["npv_price_assumption"].stages
    if price is None or price <= 0 or (stages and company.stage not in stages):
        return out
    if not (_free_or(company, "nav_musd", nav) and _free_or(company, "npv_musd", nav)):
        return out
    try:
        import crosssheet
        from confidence import commodities as com
        if not crosssheet.same_commodity(row.get("commodity"), company):
            return out
        unit = com.get(company.commodity).unit
    except Exception:
        return out
    out["npv_price_assumption"] = dp(price, kind="ESTIMATE", source=src, source_type="mixed", pub_date=when,
                                     unit=unit, note="metallpriset Rick Rule-kortets NAV är räknad på")
    return out


def from_tiggre(company: CompanyInput, tiggre_data: Optional[dict], today=None) -> dict:
    """Tiggre-kandidaten/positionen med samma ticker → {fältnyckel: Datapoint}
    plus "maturity" som textförslag när FS är klar, och närmaste katalysator
    som nästa milstolpe (today: dagens datum, för tester)."""
    out: dict = {}
    if not tiggre_data:
        return out
    cand = _find(tiggre_data.get("candidates") or [], company.ticker) or \
        _find(tiggre_data.get("positions") or [], company.ticker)
    if not cand:
        return out
    nav = _num(cand.get("nav"))
    if nav is not None:
        out["nav_musd"] = dp(nav, kind="ESTIMATE", source=_SRC_TIGGRE, source_type="mixed", unit="MUSD")
        if company.stage in ("explorer", "developer"):
            out["npv_musd"] = dp(nav, kind="ESTIMATE", source=_SRC_TIGGRE, source_type="mixed", unit="MUSD",
                                 note="NAV = NPV efter skatt i Tiggre-arket")
    mcap = _num(cand.get("mcap"))
    if mcap is not None:
        out["market_cap_musd"] = dp(mcap, kind="ESTIMATE", source=_SRC_TIGGRE, source_type="mixed", unit="MUSD")
    screen = cand.get("screen") or {}
    for skey, fkey in (("permits", "permits_granted"), ("funded", "financing_committed")):
        if skey in screen and screen.get(skey) is not None:
            out[fkey] = dp(bool(screen.get(skey)), kind="ESTIMATE", source=_SRC_TIGGRE, source_type="mixed")
    if screen.get("fs"):
        out["maturity"] = "dfs"
    out.update(_tiggre_milestone(company, cand, today))
    return out


_UPCOMING = ("", None)              # status som inte är satt räknas som Väntar (som rullgardinen visar den)


def _tiggre_milestone(company: CompanyInput, cand: dict, today=None) -> dict:
    """Tiggre-kortets närmaste kommande katalysator (Väntar eller Försenad 1:a ggn, namn och ett datum som går att läsa,
    inte passerat, inte en rapport — tiggre.is_report) → Nästa stora milstolpe och dess år — året ur katalysatorns eget
    datum ('2027-Q2' → 2027), aldrig en decimal. Namn och år är ett par: året föreslås bara när Durretts milstolpe är
    tom eller har samma namn, och namnet bara när Durretts år är tomt, detsamma, eller som ersättning av ett annat namn
    (då med eget Använd, aldrig i 'Använd alla'). Bara för stages fälten gäller. En katalysator som Använd lade in ur
    Durrett-arket (källan på kortet) föreslås aldrig tillbaka."""
    stages = FIELD_BY_KEY["next_milestone"].stages
    if stages and company.stage not in stages:
        return {}
    try:
        import crosssheet
        import tiggre
    except Exception:                                   # pragma: no cover
        return {}
    from datetime import date as _date
    now = today or _date.today()
    best = None
    for i, c in enumerate(cand.get("catalysts") or []):
        if not isinstance(c, dict) or c.get("status") not in _UPCOMING + (tiggre.CAT_WAITING, tiggre.CAT_LATE_1):
            continue
        name, when = str(c.get("name") or "").strip(), str(c.get("date") or "").strip()
        due = tiggre.catalyst_due(when)
        if not name or due is None or due < now or tiggre.is_report(name) \
                or crosssheet.from_durrett(cand, f"catalysts.{i}.name"):
            continue
        if best is None or due < best[0]:
            best = (due, name, when)
    if best is None:
        return {}
    due, name, when = best
    src = f"{_SRC_TIGGRE} — katalysator {name} ({when})"
    cur_name = company.get("next_milestone")
    cur_name = "" if cur_name is None or cur_name.missing else str(cur_name.value).strip()
    cur_year = company.get("next_milestone_year")
    cur_year = None if cur_year is None or cur_year.missing else _num(cur_year.value)
    out = {}
    if cur_name or cur_year is None or cur_year == due.year:     # annars hamnade namnet bredvid ett annat års
        out["next_milestone"] = dp(name, kind="ESTIMATE", source=src, source_type="mixed")
    if not cur_name or cur_name.casefold() == name.casefold():   # året hör bara till samma milstolpe
        out["next_milestone_year"] = dp(due.year, kind="ESTIMATE", source=src, source_type="mixed", unit="år")
    return out


def from_scoring(company: CompanyInput, scoring_data: Optional[dict]) -> dict:
    """Poängmodellens Durrett-rad med samma ticker → Produktion nu ur hjälpräknarens Produktion (koz/år) — bara
    guld i koz på båda sidor (crosssheet.gold_koz; inget räknas om) och aldrig ett tal som Använd skrev där ur
    Durrett-arket."""
    row = _find((scoring_data or {}).get("durrett") or [], company.ticker)
    prod = _num((row or {}).get("prod"))
    if prod is None or prod <= 0:
        return {}
    try:
        import crosssheet
        if not crosssheet.gold_koz(company, row.get("commodity")) or crosssheet.from_durrett(row, "prod"):
            return {}
    except Exception:                                   # pragma: no cover
        return {}
    return {"production_current": dp(prod, kind="ESTIMATE", source=f"{_SRC_SCORING} — Produktion (koz/år)",
                                     source_type="mixed", pub_date=str(row.get("date") or "") or None,
                                     unit="koz/år")}


def proposals(company: CompanyInput, producers_data: Optional[dict] = None,
              tiggre_data: Optional[dict] = None, scoring_data: Optional[dict] = None) -> list:
    """[(fältnyckel, Datapoint|str, redan_satt)] — bara sådant som skiljer sig från bolaget."""
    merged: dict = {}
    merged.update(from_producers(company, producers_data))
    merged.update(from_tiggre(company, tiggre_data))
    merged.update(from_scoring(company, scoring_data))
    price, nav = merged.get("npv_price_assumption"), merged.get("nav_musd")
    if isinstance(price, Datapoint) and price.source.startswith(_SRC_RULE) and \
            not (isinstance(nav, Datapoint) and nav.source == price.source):
        merged.pop("npv_price_assumption")             # Tiggres NAV tog Rick Rule-NAV:ns plats: priset går inte ensamt
    out = []
    for key, point in merged.items():
        if key == "maturity":
            if company.maturity != point:
                out.append((key, point, False))
            continue
        current = company.get(key)
        same = current is not None and not current.missing and _same(current, point)
        if not same:
            out.append((key, point, current is not None and not current.missing))
    return out


def _same(a: Datapoint, b: Datapoint) -> bool:
    try:
        return float(a.value) == float(b.value)
    except (TypeError, ValueError):
        return str(a.value) == str(b.value)
