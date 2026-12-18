"""
commodity_leverage/engine.py — ett bolags hävstång mot sin råvara.

Två mått, sida vid sida:
  Resultathävstång  Snabbkollens motor (asymmetry.quick_leverage): bolagets
                    egen EBITDA-/FCF-linje mot råvarupriset → 0–10, break-even,
                    nedsida. Kräver årsrapporter med resultat.
  Kurshävstång      commodity_leverage.beta: aktiens veckoavkastning mot
                    råvarans → beta, upp/ned. Kräver bara kurser.

Ingen egen räknelogik för resultat eller värdering — allt går genom
asymmetry.quick_data / quick_leverage / quick_scenarios.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from commodity_leverage import beta as cb
from commodity_leverage import config as cc


@dataclass
class CompanyLeverage:
    ticker: str
    name: str = ""
    commodity: str = ""
    locked: bool = False               # råvaran vald manuellt
    data: dict = field(default_factory=dict)
    lev: object = None                 # asymmetry.quick_leverage.LeverageEstimate
    eng: object = None                 # asymmetry.quick_scenarios.EngineResult
    beta: Optional[cb.StockBeta] = None
    beta_error: Optional[str] = None
    source: str = ""                   # var råvaran kom ifrån: vald | tema | bransch | namn | Börsdatas bransch


def _series_default(sym: str, period: str):
    from market_prices import close
    return close(sym, period)


def commodity_label(key: Optional[str]) -> str:
    """'jarnmalm' → 'Järnmalm', 'zink_nickel' → 'Zink & nickel' — fliken visar råvarans namn, inte nyckeln."""
    if not key:
        return ""
    if key in cc.PICKER_LABELS:
        return cc.PICKER_LABELS[key]
    try:
        from berserk import themes as th
        lbl = th.label(key)
        return lbl if lbl and lbl != key else key.capitalize()
    except Exception:
        return key.capitalize()


def commodity_text(r: CompanyLeverage) -> str:
    """Råvaran som den visas i jämförelsen och detaljen: 'Silver', 'Silver (ur namnet)' — tom när den är okänd."""
    if not r.commodity:
        return ""
    how = cc.SOURCE_NOTE.get(r.source)
    return f"{commodity_label(r.commodity)} ({how})" if how else commodity_label(r.commodity)


def has_series(r: CompanyLeverage) -> bool:
    """True när råvaran har en prisserie på Yahoo (asymmetry.quick_config.LEV_PRICE_TICKERS)."""
    from asymmetry import quick_config as qc
    return bool(((r.data or {}).get("commodity_px") or {}).get("ticker") or qc.LEV_PRICE_TICKERS.get(r.commodity))


def commodity_hint(r: CompanyLeverage) -> str:
    """En rad om varför råvaran saknas eller inte kan mätas, och vad du gör — tom när råvaran har en prisserie."""
    if not r.commodity:
        if (r.data or {}).get("yahoo_error"):
            return ("Råvaran kunde inte avgöras (Yahoo svarade inte) — välj den i listan Råvara och tryck Mät, "
                    "eller tryck Mät igen om några minuter.")
        return ("Råvaran kunde inte avgöras (bolaget har ingen råvara i namn eller bransch) — välj den i listan "
                "Råvara och tryck Mät.")
    if not has_series(r):
        return (f"Ingen prisserie för {commodity_label(r.commodity).lower()} på Yahoo — välj närmaste råvara i "
                f"listan Råvara (kurshävstången mäts då mot den).")
    unsure = _branch_unsure(r)
    if unsure:
        return (f"{unsure} — mätt mot {commodity_label(r.commodity).lower()}; välj Silver i listan Råvara om det "
                f"är ett silverbolag.")
    return ""


def _branch_unsure(r: CompanyLeverage) -> str:
    """Thors varning när råvaran bara kom ur en Börsdata-bransch som rymmer flera metaller (18: guld och silver)."""
    if r.locked or r.source != "Börsdatas bransch":
        return ""
    try:
        from thor.ticker import BRANCH_UNSURE
        return BRANCH_UNSURE.get(int((r.data or {}).get("bd_branch_id")), "")
    except Exception:
        return ""


def short_label(key: Optional[str]) -> str:
    """Råvarans namn i löptext, gemener och utan parentes: 'stal' → 'stål', 'skog' → 'skog'."""
    return re.sub(r"\s*\(.*?\)", "", commodity_label(key)).strip().lower()


def named(text: str, key: Optional[str]) -> str:
    """Byter råvarunyckeln mot namnet i en text från motorn: 'stal-pris' → 'stål-pris' (bara visningen)."""
    if not text or not key:
        return text or ""
    return re.sub(rf"(?<![\w-]){re.escape(key)}\b", short_label(key), text)


def analyze(ticker: str, commodity: Optional[str] = None, fetcher: Optional[Callable] = None,
            series_getter: Optional[Callable] = None) -> CompanyLeverage:
    from asymmetry import quick_config as qc
    from asymmetry import quick_leverage as ql
    from asymmetry import quick_scenarios as qs
    if fetcher is None:
        from asymmetry import quick_data
        fetcher = quick_data.fetch
    series_getter = series_getter or _series_default
    t = str(ticker or "").strip().upper()
    kw = {"series_getter": series_getter}
    if commodity:
        kw["theme_getter"] = lambda s: commodity
    d = fetcher(t, **kw)
    lev = ql.from_data(d)
    out = CompanyLeverage(t, d.get("name") or t, lev.commodity or (commodity or ""), bool(commodity), d, lev,
                          qs.run(d, lev))
    out.source = "vald" if commodity else (d.get("commodity_source") or ("tema" if out.commodity else ""))
    ctick = (d.get("commodity_px") or {}).get("ticker") or qc.LEV_PRICE_TICKERS.get(out.commodity, "")
    if not ctick:
        out.beta_error = (f"ingen prisserie för {commodity_label(out.commodity).lower()} på Yahoo" if out.commodity
                          else "råvaran okänd (" + ("Yahoo svarade inte" if d.get("yahoo_error")
                                                    else "ingen råvara i namn eller bransch") + ")")
        return out
    try:
        stock = series_getter(d.get("yf_ticker") or t, cc.BETA_PERIOD)
        com = series_getter(ctick, cc.BETA_PERIOD)
    except Exception as exc:                                       # pragma: no cover
        out.beta_error = f"kurserna kunde inte hämtas ({exc})"
        return out
    out.beta, out.beta_error = cb.stock_beta(stock, com)
    return out


def rank_key(c: CompanyLeverage) -> tuple:
    """Högst resultathävstång först, sedan kursbeta. Saknat sist."""
    score = c.lev.score if c.lev is not None and c.lev.score is not None else -1
    beta = c.beta.beta if c.beta is not None else -99.0
    return (-score, -beta, c.ticker)


def parse_tickers(raw: str) -> list:
    seen, out = set(), []
    for part in str(raw or "").replace(";", ",").replace("\n", ",").split(","):
        t = part.strip().upper()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out[:cc.MAX_TICKERS]
