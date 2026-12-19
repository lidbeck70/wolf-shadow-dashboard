"""
review/controlcopy.py — DS, AQS och CSM från bolagets kort i ett annat platt ark (Arken våg 2, PR 9).

Samma bolag granskas ofta i två platta ark (Rick Rule och Poängmodellen, Rick Rule och Tiggre), och kontrollerna
sparas per kort. Här räknas ETT kopieringsförslag per block och kort: har bolagets kort i ett annat ark blocket
besvarat blir det "Kopiera DS från Rick Rule-kortet (DS 6/10, 2026-11-02): … · Använd" (controls_ui ritar raden,
ett Använd per block). Kontrollerna stannar per kort — det här är ingen delad bolagsmodell.

  Bolaget     samma notering: exakt ticker först, annars review.routing.same_listing — som routing.find_company,
              aldrig namnet och utan registrets karta (en bar nordisk form når aldrig en rad med börssuffix)
  Vad         bara delfrågor som är obesvarade på kortet (saknas/tomt — 0 är ett svar och skrivs aldrig över).
              DS och AQS: poängdelfrågorna. CSM: bara råvarupris, FCF, NAV och finansieringsbehov per scenario, bara
              med samma Typ (producent/utvecklare), i scenarierna kortet visar, och priserna bara med samma råvara
  Aldrig      Kärninnehav, säkrad kassa och Överlever Bear? (Bara du) — och aldrig i 'Använd alla'
  Källan      det andra kortets namn och datum ('date', Tiggre 'added', Insider 'found'); saknas datumet står det
  Flera kort  kortet som fyller flest tomma delfrågor; lika: senaste datumet; lika: arkens ordning (FLAT_SHEETS)

Rena funktioner på sessionens lager ({lagernamn: data}, som review.routing). Att räkna förslaget skriver ingenting.
answered = delfrågor (CSM: (scenario, fält)) som räknas som besvarade fast raden ännu inte har dem — ett val du just
gjort i en ruta som skrivs in i raden först längre ner på kortet (controls_ui skickar rutornas state).
"""

from __future__ import annotations

import math
from functools import lru_cache
from types import SimpleNamespace
from typing import NamedTuple, Optional

import controls as ctl

DS, AQS, CSM = ctl.SEC_DS, ctl.SEC_AQS, ctl.SEC_CSM

# Källkortets namn i raden
CARD = {"rule": "Rick Rule-kortet", "royalty": "Royalty C-kortet", "sprott": "Sprott-kortet i Poängmodellen",
        "durrett": "Durrett-kortet i Poängmodellen", "tiggre": "Tiggre-kortet", "insider": "Insiderkortet"}
DATE_FIELD = {"tiggre": "added", "insider": "found"}    # kortets datum; övriga ark: 'date'
NO_DATE = "datum saknas på kortet"
# CSM-rutorna som kopieras, per Typ — samma kolumner som controls_ui.render_csm ritar
CSM_FIELDS = {ctl.PRODUCER: ("price", "fcf_musd"), ctl.DEVELOPER: ("price", "nav_musd", "financing_need")}
CSM_FLOOR = {"price": 0.0, "financing_need": 0.0}       # rutornas golv (min_value) — ett tal under det erbjuds inte
CSM_LABEL = {"price": "pris", "fcf_musd": "FCF", "nav_musd": "NAV", "financing_need": "Fin.behov"}
NEVER = ("is_core", "secured_cash", "bear_survival")    # Bara du — kopieras aldrig
NEVER_NOTE = "Kärninnehav, säkrad kassa och Överlever Bear? kopieras aldrig."
PRICE_NOTE = "Råvarupriserna följer inte med: råvaran saknas eller skiljer sig på korten."


class Copy(NamedTuple):
    """Ett blocks kopieringsförslag: källans ark och kort, vad Använd skriver och raden som visas."""
    block: str                   # DS, AQS eller CSM
    sheet: str                   # källkortets ark (review.catalog-nyckel)
    source: dict                 # källkortet (läses bara)
    values: dict                 # DS/AQS: {fält: poäng}; CSM: {(scenario, fält): tal}
    text: str


def _key(ticker) -> str:
    return str(ticker or "").strip().upper()


def _rows(stores: Optional[dict], sheet: str) -> list:
    """Arkets kort i lagret (samma objekt som arket ritar). Tom lista vid fel."""
    from review import catalog as cat
    s = cat.SHEETS[sheet]
    data = (stores or {}).get(s.store)
    rows = data.get(s.bucket) if isinstance(data, dict) else None
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def own_sheet(row, stores: Optional[dict]) -> Optional[str]:
    """Det platta ark kortet står i — själva objektet i lagret, aldrig en kopia. None annars (då föreslås inget:
    utan kortets eget ark går det inte att säga vad som är ett annat kort)."""
    from review import catalog as cat
    if not isinstance(row, dict):
        return None
    return next((s for s in cat.FLAT_SHEETS if any(r is row for r in _rows(stores, s))), None)


@lru_cache(maxsize=4096)
def _forms(ticker: str) -> frozenset:
    """Arkformerna utan karta (review.importer._forms) — samma som same_company prövar, en gång per ticker."""
    from review import importer as im
    return frozenset(im._forms(ticker, None))


def company_cards(row, stores: Optional[dict]) -> list:
    """[(ark, kortet)] — bolagets kort i de ANDRA platta arken, högst ett per ark. Som routing.find_company per ark:
    en rad med exakt samma ticker först, annars samma notering (routing.same_listing utan karta; formerna prövas
    först, samma villkor som importer.same_company). Tom lista utan ticker eller när kortet inte står i lagren."""
    from review import catalog as cat
    from review import routing
    own, t = own_sheet(row, stores), _key((row or {}).get("ticker"))
    if own is None or not t:
        return []
    mine = _forms(t)
    out = []
    for sheet in cat.FLAT_SHEETS:
        if sheet == own:
            continue
        rows = [r for r in _rows(stores, sheet) if r is not row and _key(r.get("ticker"))]
        hit = (next((r for r in rows if _key(r.get("ticker")) == t), None)
               or next((r for r in rows if _forms(_key(r.get("ticker"))) & mine
                        and routing.same_listing(r.get("ticker"), t)), None))
        if hit is not None:
            out.append((sheet, hit))
    return out


def card_date(sheet: str, row) -> str:
    """Kortets datum (ÅÅÅÅ-MM-DD), tom sträng utan."""
    return str((row or {}).get(DATE_FIELD.get(sheet, "date")) or "").strip()[:10]


def _head(block: str, sheet: str, src: dict, what: str) -> str:
    return f"Kopiera {block} från {CARD.get(sheet, sheet)} ({what}, {card_date(sheet, src) or NO_DATE})"


def _best(hits: list) -> Optional[Copy]:
    """Kortet som fyller flest tomma delfrågor; lika: senaste datumet; lika: arkens ordning."""
    from review import catalog as cat
    if not hits:
        return None
    return max(hits, key=lambda c: (len(c.values), card_date(c.sheet, c.source),
                                    -cat.FLAT_SHEETS.index(c.sheet)))


# ── DS och AQS ───────────────────────────────────────────────────────────────
def _score(v) -> Optional[int]:
    """0, 1 eller 2 — annat (tomt, text, 3, ett kryss True/False) är inget svar att kopiera."""
    if isinstance(v, bool):
        return None
    f = ctl._num(v)
    return int(f) if f in (0.0, 1.0, 2.0) else None


def score_fills(row, src, fields, answered=()) -> dict:
    """{fält: poäng} ur källkortet för delfrågorna som är obesvarade på kortet (saknas eller tom — 0 är ett svar,
    som rullgardinen läser det i controls_ui._score_row; answered räknas också som besvarade)."""
    out = {}
    for f in fields:
        if (row or {}).get(f.key) not in (None, "") or f.key in answered:
            continue
        s = _score((src or {}).get(f.key))
        if s is not None:
            out[f.key] = s
    return out


def score_copy(row, stores: Optional[dict], block: str, answered=()) -> Optional[Copy]:
    """Kopieringsförslaget för DS eller AQS på kortet, eller None (inget annat kort för bolaget, eller inget att
    skriva). Raden: 'Kopiera DS från Rick Rule-kortet (DS 6/10, 2026-11-02): Capex-gap 1 · Historik 2 — bara
    delfrågor som är tomma här'."""
    if block == DS:
        fields, top, total = ctl.DS_FIELDS, ctl.DS_MAX, ctl.ds_total
    elif block == AQS:
        fields, top, total = ctl.AQS_FIELDS, ctl.AQS_MAX, ctl.aqs_total
    else:
        return None
    labels = {f.key: f.label for f in fields}
    hits = []
    for sheet, src in company_cards(row, stores):
        values = score_fills(row, src, fields, answered)
        if not values:
            continue
        text = (f"{_head(block, sheet, src, f'{block} {total(src)}/{top}')}: "
                + " · ".join(f"{labels[k]} {v}" for k, v in values.items())
                + " — bara delfrågor som är tomma här")
        hits.append(Copy(block, sheet, src, values, text))
    return _best(hits)


# ── CSM ──────────────────────────────────────────────────────────────────────
def _matrix(row) -> dict:
    m = (row or {}).get("csm")
    return m if isinstance(m, dict) else {}


def _scenario(matrix: dict, s: str) -> dict:
    sc = matrix.get(s)
    return sc if isinstance(sc, dict) else {}


def same_commodity(row, src) -> bool:
    """Samma råvara på korten (crosssheet.same_commodity: okänd eller tom råvara på någon sida är aldrig samma)."""
    import crosssheet
    return crosssheet.same_commodity((row or {}).get("commodity"),
                                     SimpleNamespace(commodity=(src or {}).get("commodity")))


def _num_txt(v: float) -> str:
    import crosssheet
    return crosssheet._g(v)


def _box_num(v) -> Optional[float]:
    """Ett ändligt tal att lägga i en ruta — aldrig ett kryss (True/False) eller oändligt."""
    f = None if isinstance(v, bool) else ctl._num(v)
    return f if f is not None and math.isfinite(f) else None


def csm_fills(row, src, kind: str, is_core: bool, priced: bool, answered=()) -> tuple:
    """({(scenario, fält): tal}, priser som hölls utanför) — källkortets tal för de tomma rutorna i kortets scenarier
    (kortets eget Kärninnehav avgör hur många) och kortets Typ. priced = samma råvara; utan den följer inga priser
    med. Ett tal under rutans golv (negativt pris eller finansieringsbehov) erbjuds inte; answered = (scenario, fält)
    som räknas som ifyllda."""
    mine, theirs = _matrix(row), _matrix(src)
    out, held = {}, False
    for s in ctl.scenarios(is_core):
        m_sc, t_sc = _scenario(mine, s), _scenario(theirs, s)
        for k in CSM_FIELDS.get(kind, ()):
            v = _box_num(t_sc.get(k))
            if v is None or ctl._num(m_sc.get(k)) is not None or (s, k) in answered:
                continue
            if k in CSM_FLOOR and v < CSM_FLOOR[k]:
                continue
            if k == "price" and not priced:
                held = True
                continue
            out[(s, k)] = v
    return out, held


def _csm_text(sheet: str, src: dict, kind: str, values: dict, held: bool) -> str:
    import crosssheet
    unit = crosssheet.price_unit((src or {}).get("commodity"))
    parts = []
    for s in dict.fromkeys(s for s, _k in values):
        bits = []
        for (sc, k), v in values.items():
            if sc != s:
                continue
            bits.append(f"{CSM_LABEL[k]} {_num_txt(v)}" + ((f" {unit}" if unit else "") if k == "price" else " MUSD"))
        parts.append(f"{s}: {', '.join(bits)}")
    return (f"{_head(CSM, sheet, src, kind)}: " + " · ".join(parts) + " — bara tomma rutor. " + NEVER_NOTE
            + (f" {PRICE_NOTE}" if held else ""))


def csm_copy(row, stores: Optional[dict], kind: str, is_core: bool = False, answered=()) -> Optional[Copy]:
    """Kopieringsförslaget för CSM på kortet med Typ kind och kortets Kärninnehav is_core, eller None. Bara kort med
    samma Typ (review.catalog.csm_kind: kortets val, annars arkets — Tiggre är utvecklare), bara råvarupris, FCF, NAV
    och finansieringsbehov; aldrig is_core, secured_cash eller bear_survival."""
    from review import catalog as cat
    if kind not in CSM_FIELDS:
        return None
    hits = []
    for sheet, src in company_cards(row, stores):
        if cat.csm_kind(sheet, src) != kind:
            continue
        values, held = csm_fills(row, src, kind, is_core, same_commodity(row, src), answered)
        if values:
            hits.append(Copy(CSM, sheet, src, values, _csm_text(sheet, src, kind, values, held)))
    return _best(hits)
