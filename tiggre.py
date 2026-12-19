"""
tiggre.py — Lobo-arket som Streamlit-flik (Masterguiden Del 4, Strategi 4).

Tiggre är en spekulation, inte en investering: ett tidsbestämt köp av en SPECIFIK
omvärdering, med händelsen definierad före köpet. Den här fliken gör arket:

  1. Håven        — screener-kriterierna att köra i Börsdata
  2. Grovsållning — 2 av 3 nyckelfraser i presentationen, annars tillbaka i havet
  3. Lobo-arket   — NAV (after tax) -> P/NAV -> uppsida till 0,8× NAV,
                    din nedsidebedömning -> U/N-kvot (krav >= 3),
                    fem faktorer 0-2 (krav >= 8)
  4. Katalysatorer— minst 2 namngivna, tidsatta händelser inom 12 månader
  5. Positioner   — free ride-larm vid +100 %, eget kapital i risk,
                    de fyra sälj-allt-triggarna, P/NAV mot 0,8-1,0

  6. Kontrollerna — DS (utspädning) och CSM (Bear-överlevnad) ur Masterguiden
                    4.0, plus AQS på tillgången

Grindarna är hårda: KÖP är låst tills 2-av-3, U/N >= 3, poäng >= 8, två
katalysatorer, DS under 6 och CSM utan röd flagga alla passerar. Panelen ska
göra det svårt att bryta reglerna, inte bara påminna om dem.

Lagring: samma modell som holdings/swing — Gist ("tiggre_data.json") med lokal
fallback, cachad per session.
"""

from __future__ import annotations

import re
import streamlit as st
from datetime import date
from typing import Optional

import csv_export
import positions
import storage
import storage_ui
from ui.tokens import GOLD as GOLD_H
from review.newrow import new_row
import controls as ctl
import controls_ui

_CACHE_KEY = "tiggre_data"
STORE = "tiggre"   # data/tiggre.json

# ── Krav ur Masterguiden (ändras här, syns överallt) ─────────────────────────
UN_MIN = 3.0              # U/N-kvot: krav >= 3
SCORE_MIN = 8             # fem faktorer 0-2, krav >= 8
CATALYSTS_MIN = 2         # minst två namngivna, tidsatta inom 12 månader
SCREEN_HITS_MIN = 2       # 2 av 3 nyckelfraser
NAV_TARGET = 0.8          # uppsidan räknas till 0,8× NAV
MAX_POSITIONS = 6         # 4–6 bolag
POS_MIN_PCT, POS_MAX_PCT = 2.0, 4.0
FREE_RIDE_PCT = 100.0     # +100 % -> sälj halva
NAV_EXIT_LO, NAV_EXIT_HI = 0.8, 1.0   # slutsälj i etapper vid 0,8–1,0× NAV
REVIEW_DRAWDOWN_PCT = 40.0            # −40 % från entry = omvärdera från noll

TEXT, DIM = "#e8e4dc", "#8a8578"
EMBER, GREEN, AMBER, RED = "#FF6B3D", "#2d8a4e", "#d4943a", "#c44545"
BG_CARD, BG_ALT, BORDER = "#14141e", "#1a1f25", "#2a2a38"

FACTORS = [
    ("stadium", "Stadium", "Hur långt är projektet? FS klar, tillstånd, byggklart."),
    ("finansiering", "Finansiering", "Löst = 2. Delvis = 1. Ofinansierat = 0."),
    ("manniskor", "Människor", "Byggmeriter i teamet, insyn > 5–10 %, långsam "
                               "utspädning. Tiggres hårdaste faktor."),
    ("jurisdiktion", "Jurisdiktion", "Fraser-rankingen. Toppjurisdiktion = 2."),
    ("un", "U/N", "Räknas automatiskt ur kvoten: ≥ 3 = 2 poäng, 2–3 = 1, < 2 = 0."),
]

# The U/N factor is not entered — the sheet computes it from the ratio
# (Lobo-arket, kolumn N: >=3 -> 2p, >=2 -> 1p, annars 0).
UN_POINTS = ((3.0, 2), (2.0, 1))

# Katalysatorkalenderns lägen. "Försenad 2:a ggn" är inte en status bland
# andra — det ÄR säljregeln, och utan den går den inte att registrera.
CAT_WAITING = "Väntar"
CAT_DELIVERED = "Levererad"
CAT_LATE_1 = "Försenad 1:a ggn"
CAT_LATE_2 = "Försenad 2:a ggn — SÄLJREGEL"
CAT_MISSED = "Utebliven"
CAT_STATUSES = (CAT_WAITING, CAT_DELIVERED, CAT_LATE_1, CAT_LATE_2, CAT_MISSED)
CAT_STATUS_COLOR = {CAT_WAITING: "#8a8578", CAT_DELIVERED: "#2d8a4e",
                    CAT_LATE_1: "#d4943a", CAT_LATE_2: "#c44545",
                    CAT_MISSED: "#c44545"}

SCREEN_PHRASES = [
    ("fs", "Feasibility Study complete (DFS/BFS)"),
    ("permits", "Permits received / granted"),
    ("funded", "Fully funded / financing package"),
]

CATALYST_CHAIN = ("miljötillstånd", "finansieringsbesked", "FID", "byggstart",
                  "50 % färdigt", "first pour", "kommersiell drift")

SELL_ALL_TRIGGERS = [
    ("permit_denied", "Tillstånd nekas"),
    ("fs_worse", "FS-ekonomin försämras väsentligt"),
    ("key_person", "Nyckelperson lämnar"),
    ("delayed_twice", "Katalysator försenad ANDRA gången utan god förklaring"),
]


# ── Hjälpare ─────────────────────────────────────────────────────────────────
def _today() -> str:
    return date.today().isoformat()


def _uid() -> str:
    import time
    return f"{int(time.time() * 1000):x}"


def _nonneg(value) -> Optional[float]:
    """Värdet för en ruta med golvet 0: ett negativt tal (t.ex. ett negativt NPV ur dokumentläsaren) visas som
    tomt — en lucka — i stället för att fälla fliken."""
    v = _num(value)
    return None if v is not None and v < 0 else v


def _num(value, default: Optional[float] = None) -> Optional[float]:
    if value is None or value == "":
        return default
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float("inf"), float("-inf")):
        return default
    return f


def _fmt(n, dec: int = 2) -> str:
    v = _num(n)
    return "–" if v is None else f"{v:,.{dec}f}".replace(",", " ")


def _pct(n, dec: int = 0) -> str:
    v = _num(n)
    return "–" if v is None else f"{v:+.{dec}f} %"


# ── Kärnberäkningar (rena — enhetstestade) ───────────────────────────────────
def upside_pct(mcap: float, nav: float, target: float = NAV_TARGET) -> Optional[float]:
    """Uppsida i procent om kursen når target × NAV. Masterguidens exempel:
    MCap 200, NAV 650 -> 0,31× NAV -> +160 %."""
    m, n = _num(mcap), _num(nav)
    if not m or not n or m <= 0 or n <= 0:
        return None
    return (target * n / m - 1) * 100


def p_nav(mcap: float, nav: float) -> Optional[float]:
    m, n = _num(mcap), _num(nav)
    if not m or not n or n <= 0:
        return None
    return m / n


def un_ratio(up: Optional[float], down: Optional[float]) -> Optional[float]:
    """U/N-kvoten. Nedsidan anges som positivt eller negativt tal — beloppet gäller."""
    u, d = _num(up), _num(down)
    if u is None or d is None or abs(d) < 1e-9:
        return None
    return u / abs(d)


def un_points(un: Optional[float]) -> int:
    """U/N-faktorns poäng, räknad ur kvoten precis som Lobo-arket gör."""
    v = _num(un)
    if v is None:
        return 0
    for threshold, points in UN_POINTS:
        if v >= threshold:
            return points
    return 0


def factor_score(factors: dict, un: Optional[float] = None) -> int:
    """Summa av de fem faktorerna, var och en klämd till 0–2.

    U/N-faktorn matas inte in: skickas `un` med räknas den ur kvoten, så att
    poängen inte kan bli en annan än den arket ger.
    """
    total = 0
    for key, _label, _help in FACTORS:
        if key == "un" and un is not None:
            total += un_points(un)
            continue
        v = _num(factors.get(key), 0) or 0
        total += max(0, min(2, int(v)))
    return total


def catalyst_sell_signal(catalysts: list) -> Optional[dict]:
    """Den första katalysatorn som utlöst säljregeln, om någon.

    "Katalysator försenad andra gången utan god förklaring = sälj allt."
    """
    for c in catalysts or []:
        if (c or {}).get("status") == CAT_LATE_2:
            return c
    return None


def screen_hits(flags: dict) -> int:
    return sum(1 for k, _label in SCREEN_PHRASES if flags.get(k))


def buy_gates(cand: dict) -> list[tuple[str, bool, str]]:
    """The hard gates, in order. Returns (label, passed, detail)."""
    hits = screen_hits(cand.get("screen", {}))
    up = upside_pct(cand.get("mcap"), cand.get("nav"))
    un = un_ratio(up, cand.get("downside"))
    score = factor_score(cand.get("factors", {}), un)
    cats = [c for c in cand.get("catalysts", []) if c.get("name") and c.get("date")]
    ds = ctl.ds_total(cand)
    csm_flag = ctl.csm_red_flag(cand.get("csm_kind", ctl.DEVELOPER),
                                cand.get("csm", {}),
                                bool(cand.get("secured_cash")))
    return [
        (f"Grovsållning {SCREEN_HITS_MIN} av 3", hits >= SCREEN_HITS_MIN,
         f"{hits}/3 nyckelfraser"),
        (f"U/N ≥ {UN_MIN:g}", un is not None and un >= UN_MIN,
         f"{un:.1f}:1" if un is not None else "saknar NAV/nedsida"),
        (f"Poäng ≥ {SCORE_MIN}", score >= SCORE_MIN, f"{score}/10"),
        (f"≥ {CATALYSTS_MIN} katalysatorer", len(cats) >= CATALYSTS_MIN,
         f"{len(cats)} namngivna och tidsatta"),
        # DS och CSM är 4.0-grindar: utspädning och Bear-överlevnad.
        (f"DS < {ctl.DS_BLOCK_MIN}", not ctl.ds_blocks_buy(cand),
         f"{ds}/{ctl.DS_MAX}" if ds is not None else "ej bedömd"),
        ("CSM: Bear överlevs", not csm_flag,
         "röd flagga" if csm_flag else "ingen röd flagga"),
    ]


def free_ride_reached(entry: float, current: float) -> bool:
    e, c = _num(entry), _num(current)
    return bool(e and c and e > 0 and (c / e - 1) * 100 >= FREE_RIDE_PCT)


def nav_exit_stage(pn: Optional[float]) -> Optional[str]:
    """Slutsäljregeln ur P/NAV: None under 0,8×, 'etapp' i 0,8–1,0×, 'klar'
    över 1,0× (omvärderingen är gjord — inget kvar att vänta på)."""
    v = _num(pn)
    if v is None:
        return None
    if v >= NAV_EXIT_HI:
        return "klar"
    return "etapp" if v >= NAV_EXIT_LO else None


def drawdown_review(entry: float, current: float) -> bool:
    """−40 % från entry = omvärdera positionen från noll (masterguidens
    säljregel). Inte en automatisk stop — tesen kan vara intakt — men ett
    beslut som måste tas aktivt, inte skjutas upp."""
    e, c = _num(entry), _num(current)
    return bool(e and c is not None and e > 0 and (c / e - 1) * 100 <= -REVIEW_DRAWDOWN_PCT)


def position_signals(p: dict, mcap_now=None, price_now=None) -> list:
    """Säljreglerna för en öppen position, i prioritetsordning: [(kind, label)].

    kind: sell_all · free_ride · nav_exit · drawdown. Färskt börsvärde och
    kurs (sifferuppdateringen) går före arkets sparade tal när de finns, så
    P/NAV och −40 % räknas på dagens läge, inte köpdagens.
    """
    r = p or {}
    entry = _num(r.get("entry"), 0.0) or 0.0
    cur = _num(price_now) if _num(price_now) else (_num(r.get("current"), 0.0) or 0.0)
    out = []
    cat_sell = catalyst_sell_signal(r.get("catalysts", []))
    trig = dict(r.get("triggers") or {})
    if cat_sell:
        trig["delayed_twice"] = True
    fired = [lbl for k, lbl in SELL_ALL_TRIGGERS if trig.get(k)]
    if fired:
        out.append(("sell_all", f"SÄLJ ALLT — {fired[0]}"))
    if free_ride_reached(entry, cur) and not r.get("half_sold"):
        out.append(("free_ride", "+100 % — FREE RIDE: sälj halva"))
    mc = _num(mcap_now) if _num(mcap_now) else r.get("mcap")
    stage = nav_exit_stage(p_nav(mc, r.get("nav")))
    if stage == "klar":
        out.append(("nav_exit", f"≥ {NAV_EXIT_HI:g}× NAV — omvärderingen gjord, sälj resten"))
    elif stage == "etapp":
        out.append(("nav_exit", f"{NAV_EXIT_LO:g}–{NAV_EXIT_HI:g}× NAV — slutsälj i etapper"))
    if drawdown_review(entry, cur):
        out.append(("drawdown", f"−{REVIEW_DRAWDOWN_PCT:g} % från entry — omvärdera från noll"))
    return out


def equity_at_risk(entry: float, current: float, shares: float,
                   half_sold: bool) -> Optional[float]:
    """Eget kapital i risk. Efter free ride (halva sålt vid +100 %) är insatsen
    uttagen — kvarvarande position åker på husets pengar, alltså 0 kr i risk."""
    e, c, s = _num(entry), _num(current), _num(shares)
    if e is None or s is None:
        return None
    if half_sold and free_ride_reached(e, c or 0):
        return 0.0
    return e * s


# ── Färska tal för positionerna (bara visning) ───────────────────────────────
def price_currency(ticker, ccy=None) -> str:
    """Kursens valuta för en position: nattradens valuta, annars tickerns suffix (positions.currency_for). London
    noteras i pence (GBX), som positions.sek_factor räknar."""
    c = str(ccy or positions.currency_for(ticker)).upper()
    if c in ("GBP", "GBX") and str(ticker or "").upper().endswith(".L"):
        return "GBX"
    return c


def position_quote(p: dict, fresh: Optional[dict] = None) -> tuple:
    """(kurs, datum, valuta) som positionens avkastning och kapital i risk räknas på: nattens kurs ur tiggre:<id> —
    samma rad som P/NAV nu läser — före arkets sparade 'Kurs nu' (då är datumet tomt). Inget skrivs."""
    r = p or {}
    f = (fresh or {}).get(f"tiggre:{r.get('id')}") or {}
    ccy = price_currency(r.get("ticker"), f.get("currency"))
    px = _num(f.get("price"))
    if px is not None and px > 0:
        return px, str(f.get("asof") or "")[:10], ccy
    cur = _num(r.get("current"))
    return (cur if cur is not None and cur > 0 else None), "", ccy


def risk_text(entry, current, shares, half_sold, ccy: str) -> str:
    """'Kapital i risk' som text i aktiens valuta. Efter free ride (halva såld vid +100 %) 0 — insatsen är uttagen,
    oavsett antal. Annars står 'Antal saknas' utan antal (förut 0 kr, som såg ut som free ride) och 'Entry saknas'
    utan entry."""
    s, e = _num(shares), _num(entry)
    if e is not None and e > 0 and half_sold and free_ride_reached(e, current):
        return f"0 {ccy}".strip()
    if s is None or s <= 0:
        return "Antal saknas"
    if e is None or e <= 0:
        return "Entry saknas"
    eq = equity_at_risk(e, current, s, half_sold)
    return f"{_fmt(eq, 0)} {ccy}".strip() if eq is not None else "–"


def export_rows(rows: list, fresh: Optional[dict] = None) -> list:
    """Positionsbladet i CSV:n. Utveckling, kapital i risk, P/NAV och signalerna räknas på nattens kurs och
    börsvärde (tiggre:<id>, samma som sidan), och kursen står med datum och valuta. Utan nattrad: arkets sparade tal.
    Kapital i risk är 0 efter free ride (oavsett antal) och annars tomt när antal eller entry saknas — inte 0."""
    out = []
    for p in rows or []:
        entry = _num(p.get("entry"), 0.0) or 0.0
        px, asof, ccy = position_quote(p, fresh)
        cur = px or 0.0
        f = (fresh or {}).get(f"tiggre:{p.get('id')}") or {}
        mc_now = _num(f.get("mcap_musd"))
        ret = (cur / entry - 1) * 100 if entry > 0 and cur > 0 else None
        pn = p_nav(mc_now if mc_now else p.get("mcap"), p.get("nav"))
        sell = catalyst_sell_signal(p.get("catalysts", []))
        shares = _num(p.get("shares"))
        if entry > 0 and p.get("half_sold") and free_ride_reached(entry, cur):
            risk = 0.0                                          # free ride: insatsen är uttagen, oavsett antal
        else:
            risk = (equity_at_risk(entry, cur, shares, p.get("half_sold"))
                    if shares is not None and shares > 0 and entry > 0 else None)
        out.append({
            **p, "_ret": None if ret is None else round(ret, 1),
            "_px": px, "_px_asof": asof or None, "_ccy": ccy,
            "_free_ride": round(entry * 2, 2) if entry else None,
            "_risk": risk,
            "_pnav": None if pn is None else round(pn, 2),
            "_sell": sell.get("name") if sell else None,
            "_signals": " · ".join(lbl for _k, lbl in position_signals(
                p, mcap_now=mc_now, price_now=_num(f.get("price")))) or None,
        })
    return out


# ── Katalysatorernas datum (förlåtande tolkning) ─────────────────────────────
_DATE_SEP = r"[-/. ]"


def _month_end(year: int, month: int) -> Optional[date]:
    import calendar
    if not 1 <= month <= 12:
        return None
    try:                                                      # år 0000 finns inte — inget datum, ingen bricka
        return date(year, month, calendar.monthrange(year, month)[1])
    except ValueError:
        return None


def catalyst_due(text) -> Optional[date]:
    """Sista dagen katalysatorn kan infalla enligt arkets datum: 'ÅÅÅÅ-MM-DD' den dagen, 'ÅÅÅÅ-MM' månadens sista,
    'ÅÅÅÅ-Qn' eller 'Qn ÅÅÅÅ' kvartalets, 'ÅÅÅÅ-Hn' halvårets och 'ÅÅÅÅ' årets. None när datumet inte går att läsa."""
    s = re.sub(r"\s+", " ", str(text or "").strip().upper())
    if not s:
        return None
    m = re.fullmatch(rf"(\d{{4}}){_DATE_SEP}(\d{{1,2}}){_DATE_SEP}(\d{{1,2}})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.fullmatch(rf"(\d{{4}}){_DATE_SEP}(\d{{1,2}})", s)
    if m:
        return _month_end(int(m.group(1)), int(m.group(2)))
    for tag, months in (("Q|KV", 3), ("H", 6)):               # kvartal och halvår, året före eller efter
        n = 12 // months
        m = re.fullmatch(rf"(\d{{4}}){_DATE_SEP}?(?:{tag})([1-{n}])", s)
        if m:
            return _month_end(int(m.group(1)), int(m.group(2)) * months)
        m = re.fullmatch(rf"(?:{tag})([1-{n}]){_DATE_SEP}?(\d{{4}})", s)
        if m:
            return _month_end(int(m.group(2)), int(m.group(1)) * months)
    m = re.fullmatch(r"(\d{4})", s)
    return _month_end(int(m.group(1)), 12) if m else None


# En rapport är ingen milstolpe och inget finansieringsbesked ('Q3-rapport', 'Financial results Q3', 'Bokslut')
REPORT_WORDS = ("rapport", "report", "result", "bokslut", "statement", "earnings", "finansiell")


def is_report(name) -> bool:
    """Är katalysatorn en rapport (REPORT_WORDS i namnet)? Då föreslås den aldrig som Durretts milstolpe eller som
    DS-blockets finansieringskatalysator. Ren funktion."""
    s = str(name or "").casefold()
    return any(w in s for w in REPORT_WORDS)


def catalyst_overdue(cat: dict, today: Optional[date] = None) -> Optional[str]:
    """'ÅÅÅÅ-MM' när katalysatorns datum har passerat och statusen fortfarande är Väntar eller Försenad 1:a ggn —
    då ska du ta ställning: Levererad eller Försenad? None annars, och när datumet inte går att läsa. Statusen
    skrivs aldrig här."""
    c = cat or {}
    status = c.get("status") if c.get("status") in CAT_STATUSES else CAT_WAITING     # som rullgardinen visar den
    if status not in (CAT_WAITING, CAT_LATE_1):
        return None
    due = catalyst_due(c.get("date"))
    if due is None or (today or date.today()) <= due:
        return None
    return f"{due.year:04d}-{due.month:02d}"


# ── Lagring ──────────────────────────────────────────────────────────────────
def _default() -> dict:
    return {"candidates": [], "positions": [], "closed": [], "parked": []}


def _normalize(data: dict) -> dict:
    for k, v in _default().items():
        if not isinstance(data.get(k), list):
            data[k] = v
    return data


STRATEGY = "Tiggre"      # positionernas strategitagg i registret (positions.py)


def _load() -> dict:
    """Laddas EN gång per session; därefter äger sessionen sanningen.

    Positionerna bor sedan steg 2 i registret (positions.py, Holdings).
    En sparad "positions"-lista i data/tiggre.json flyttas dit första
    gången och töms här — kandidater, parkerade och historiken stannar."""
    data = storage.session_load(STORE, _default(),
                                legacy_file="tiggre_data.json")
    # saknade nycklar fylls i utan att det räknas som en osparad ändring
    data = storage.session_normalize(STORE, data, lambda d: storage.fill_defaults(d, _default()))
    _migrate_positions(data)
    return data


def _migrate_positions(data: dict) -> None:
    rows = data.get("positions") or []
    if not rows:
        return
    positions.migrate_rows(STRATEGY, rows, source="tiggre")
    if storage.load_error(positions.STORE):  # registret är inte sparat — arket behåller listan
        return
    data["positions"] = []
    try:                                   # engångsskrivning av tömningen
        storage.save_session(STORE)
    except Exception:
        pass


def open_positions() -> list:
    """Tiggre-positionerna ur registret, i arkets form (entry, current,
    shares, mcap, nav, half_sold, triggers, catalysts). Läs den här i
    stället för _load()["positions"]."""
    return positions.view_rows(STRATEGY)


def _save(data: dict) -> None:
    """Skriver till sessionen. Persistensen sker via 💾 Spara.

    Medvetet ingen nätverkstrafik här: en commit per
    tangenttryckning skulle slå i GitHubs rate limits, och en
    tyst misslyckad sådan var precis den bugg det här ersätter.
    """
    st.session_state[STORE] = data


# ── Entry point ──────────────────────────────────────────────────────────────
def render_tiggre_page() -> None:
    """Huvud-entry point för Tiggre-fliken."""
    data = _load()
    storage_ui.save_bar(STORE, "Tiggre")
    try:
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;"
            f"align-items:baseline;flex-wrap:wrap;gap:8px;'>"
            f"<h2 style='color:{GOLD_H};margin:0;letter-spacing:0.12em;'>"
            f"TIGGRE <span style='color:{EMBER};font-size:0.8em;'>· sweet spot</span></h2>"
            f"<span style='color:{DIM};font-size:0.85rem;'>Lobo-arket · {_today()}</span>"
            f"</div>"
            f"<p style='color:{DIM};font-size:0.8rem;margin:6px 0 14px;'>"
            f"En spekulation är ett tidsbestämt köp av en <b>specifik</b> omvärdering, "
            f"med händelsen definierad före köpet. Kan du inte namnge katalysatorerna "
            f"är det en förhoppning — passa.</p>",
            unsafe_allow_html=True)

        _export(data)
        _screener_card()
        _positions(data)
        _candidates(data)
        _parked(data)
    except Exception as e:
        st.error(f"Tiggre-fliken kunde inte renderas: {e}")


# ── 1. Håven ─────────────────────────────────────────────────────────────────
POS_CSV = [("date", "Köpdatum"), ("ticker", "Ticker"), ("name", "Bolag"),
           ("shares", "Antal"), ("entry", "Entry"), ("current", "Kurs nu"),
           ("_px", "Kurs i uträkningen"), ("_px_asof", "Kursdatum"), ("_ccy", "Valuta"),
           ("_ret", "Utveckling %"), ("_free_ride", "+100 %-nivå"),
           ("half_sold", "Halva såld"), ("_risk", "Kapital i risk"),
           ("_pnav", "P/NAV nu"), ("_sell", "Säljregel utlöst"),
           ("_signals", "Signaler")]

CAT_CSV = [("_ticker", "Bolag"), ("name", "Katalysator"), ("date", "Förväntad"),
           ("status", "Status"), ("actual", "Faktiskt datum"),
           ("reaction", "Kursreaktion %"), ("lesson", "Utfall/lärdom")]


def _export(data: dict) -> None:
    """Positionerna och katalysatorkalendern — arkets två viktigaste blad. Positionerna på nattens tal (export_rows)."""
    pos_rows = export_rows(open_positions(), _fresh_rows())

    cat_rows = []
    for p in open_positions() + data.get("candidates", []):
        for c in p.get("catalysts", []) or []:
            cat_rows.append({**c, "_ticker": p.get("ticker", "?")})

    c1, c2 = st.columns(2)
    with c1:
        csv_export.download_button(pos_rows, POS_CSV, "lobo_positioner",
                                   label="⬇ Positioner (CSV)",
                                   key="csv_tiggre_pos")
    with c2:
        csv_export.download_button(cat_rows, CAT_CSV, "lobo_katalysatorer",
                                   label="⬇ Katalysatorer (CSV)",
                                   key="csv_tiggre_cat")


def _screener_card() -> None:
    with st.expander("🕸️ Håven — screener-kriterier att köra i Börsdata", expanded=False):
        st.markdown(
            f"<div style='color:{TEXT};font-size:0.84rem;line-height:1.8;'>"
            f"<b>Kanada / Australien / USA</b> · Metals & Mining<br>"
            f"<b>Börsvärde 50–1 000 MUSD</b> — under 50 = för tidigt, "
            f"över 1 000 = omvärderingen ofta redan gjord<br>"
            f"<b>Nettoskuld &lt; 0</b> ELLER skuld som ÄR byggkrediten<br>"
            f"<b>Omsättning ~0</b><br>"
            f"<span style='color:{DIM};'>Inga andra filter — vinstmått raderar "
            f"universumet. Screenern är bara håven; urvalet sker i "
            f"presentationerna.</span></div>", unsafe_allow_html=True)


def _extract_section(data: dict, cand: dict) -> None:
    """Copilot-extraktion ur presentationen: NAV efter skatt, FS/tillstånd/
    finansiering, katalysatorer — som förslag med sida och citat."""
    try:
        import extract_ui
    except Exception:
        return
    cid = cand["id"]
    extract_ui.render_extractor(
        "tiggre", cand,
        widget_keys={"nav": f"tg_nav_{cid}", "fs": f"tg_sc_{cid}_fs",
                     "permits": f"tg_sc_{cid}_permits", "funded": f"tg_sc_{cid}_funded"},
        nested={"fs": "screen", "permits": "screen", "funded": "screen"},
        on_apply=lambda: _save(data), catalyst_status=CAT_WAITING)


def _suggest(*args, **kw) -> None:
    """Börsdata-förslag bredvid ett fält (sheets_refresh.py). Tyst utan blob."""
    try:
        import refresh_ui
        refresh_ui.suggest(*args, **kw)
    except Exception:
        pass


def _durrett(cand: dict) -> tuple:
    """(crosssheet, Durrett-bolaget för kandidatens ticker) — (None, None) när modulen inte går att läsa."""
    try:
        import crosssheet
    except Exception:
        return None, None
    return crosssheet, crosssheet.durrett_company(cand.get("ticker"))


def _offer(row: dict, field: str, value, text: str, key: str, widget_key: str, on_apply, bulk=None) -> None:
    """Ett förslag med Använd (refresh_ui.offer). Att rita skriver ingenting. Tyst vid fel. bulk='tal': följer med i
    kortets 'Använd alla tal' (grovsållningens ja-kryss gör det inte — de är en köpgrind, inte tal)."""
    try:
        import refresh_ui
        refresh_ui.offer(row, field, value, field, key=key, widget_key=widget_key, on_apply=on_apply, text=text,
                         bulk=bulk)
    except Exception:
        pass


def _fetch_button(cand: dict, container) -> None:
    """'Hämta nu' under Börsvärde (refresh_ui.fetch_button): kandidatens rad ur Börsdata nu (Yahoo som reserv) blir
    kortets förslag — börsvärde, kassa och burn till DS-runwayn, aktieantalen till DS 'Aktier 3 år'; kursen står i
    raden under knappen. Bara i sessionen; Använd skriver, 💾 sparar. Samma hämtning ger bolagets kort i de andra arken
    förslagen (refresh_ui.fetch_company)."""
    try:
        import refresh_ui
    except Exception:                                   # pragma: no cover
        return
    refresh_ui.fetch_button("tiggre", cand, key=f"tg_live_{cand['id']}", container=container,
                            refs=lambda: refresh_ui.company_refs("tiggre", cand))


def _registry_identity(ticker: str, name: str) -> dict:
    """ins_id och namn ur universum-registret för en kandidat du lägger in (refresh_ui.registry_identity). Bara på
    klicket; tom utan register — då blir raden som förut."""
    try:
        import refresh_ui
        return refresh_ui.registry_identity(ticker, name)
    except Exception:
        return {}


def _identity_note(row: dict) -> None:
    """'Börsdata: <namn>' på en rad som fått sitt ins_id ur registret."""
    try:
        import refresh_ui
        note = refresh_ui.identity_note(row)
    except Exception:
        note = ""
    if note:
        st.caption(note)


def _chatgpt(data: dict, cand: dict) -> None:
    """📋 Underlag till ChatGPT för kandidaten — Excel/CSV och prompten, och svaret tillbaka efter granskning: det
    du väljer skrivs i kandidaten i sessionen, 💾 sparar."""
    try:
        from review import chatgpt_ui
    except Exception:
        return
    chatgpt_ui.render_export(cand.get("ticker", ""), {STORE: data}, ["tiggre"], key=f"tiggre_{cand['id']}",
                             name=cand.get("name", ""), rows={"tiggre": cand}, on_apply=lambda: _save(data))


def _rc():
    """Kortstödet (fokus, x/y ifyllda, saknas-raden) — None om review-paketet inte går att läsa."""
    try:
        from review import card
        return card
    except Exception:
        return None


def _card_scope(key: str):
    """Kortets 'Använd alla tal' och 'Använd alla poängförslag' (refresh_ui.card_scope) — knapparna står där kortet
    anropar scope.anchor(). Utan refresh_ui ett tomt block."""
    try:
        import refresh_ui
        return refresh_ui.card_scope(key, anchor=False)
    except Exception:                                   # pragma: no cover
        import contextlib
        import types
        return contextlib.nullcontext(types.SimpleNamespace(anchor=lambda: None))


def factor_levels(text: str) -> dict:
    """Nivåtexten ur faktorns hjälptext ('Löst = 2. Delvis = 1. Ofinansierat = 0.') — {2: 'Löst', …}. Bara de
    nivåer som står där: Stadium och Människor har ingen nivåtext, och då visar rullgardinen bara siffran."""
    out = {}
    for part in re.split(r"[.;]", text or ""):
        m = re.match(r"\s*(.+?)\s*=\s*([0-2])\s*$", part)
        if m:
            out[int(m.group(2))] = m.group(1)
    return out


def _fresh_rows() -> dict:
    """Sifferuppdateringens rader ({'tiggre:<id>': {price, mcap_musd, asof}}).
    Tom utan blob — då räknar arket på sina sparade tal som förut."""
    try:
        import refresh_ui
        return dict((refresh_ui.load_refresh() or {}).get("rows") or {})
    except Exception:
        return {}


def _screen_section(data: dict) -> None:
    """Håvens träffar (screens_scan.py: tiggre) → kandidat med ett klick."""
    try:
        import screens_ui
    except Exception:
        return
    existing = {str(c.get("ticker", "")).upper()
                for c in data.get("candidates", []) + open_positions()}

    def _add(fields: dict) -> dict:
        # Inget mcap/nav 0,0 — tomt är tomt (håven skickar med börsvärdet när det finns)
        row = {"id": _uid(), "added": _today(), "screen": {},
               "downside": -40.0, "factors": {}, "catalysts": [], **fields}
        data["candidates"].append(row)
        _save(data)
        return row

    # En i taget eller de markerade (då hämtas talen ur Börsdata direkt)
    screens_ui.render_screen_section("tiggre", existing, _add, key_prefix="tg", sheet="tiggre", data=data)


# ── 2+3. Kandidater: grovsållning + Lobo-arket ───────────────────────────────
def _candidates(data: dict) -> None:
    st.markdown(f"<div style='font-weight:700;color:{TEXT};margin:18px 0 6px;'>"
                f"Kandidater — grovsållning och granskning</div>",
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.2, 2, 0.8])
    tkr = c1.text_input("Ticker", key="tg_add_ticker")
    nm = c2.text_input("Bolagsnamn", key="tg_add_name")
    if c3.button("Lägg till", key="tg_add_btn"):
        if tkr.strip():
            t = tkr.upper().strip()
            # ins_id och Börsdatas namn ur registret, så att nattjobbet tar rätt bolag (review.newrow)
            data["candidates"].append(new_row("tiggre", t, nm, uid=_uid(), today=_today(),
                                              identity=_registry_identity(t, nm)))
            _save(data)
            st.rerun()

    _screen_section(data)

    rc = _rc()
    if rc:
        # Före den tidiga returen: '➕ Lägg in <TICKER> här' och '🔄 Hämta nya (N)' (review.card)
        rc.add_here("tiggre", data, [c.get("ticker") for c in data["candidates"]], lambda: _save(data))
        rc.fetch_new("tiggre", data["candidates"])
    if not data["candidates"]:
        st.caption("Tom — kör håven i Börsdata och lägg in bolagen du vill grovsålla.")
        return

    foc = rc.focus("tiggre", [c.get("ticker") for c in data["candidates"]]) if rc else None
    for cand in list(data["candidates"]):
        if rc and not rc.same_ticker(cand.get("ticker"), foc):
            continue
        _candidate_card(data, cand, expanded=bool(foc))


def _candidate_card(data: dict, cand: dict, expanded: bool = False) -> None:
    hits = screen_hits(cand.get("screen", {}))
    up = upside_pct(cand.get("mcap"), cand.get("nav"))
    pn = p_nav(cand.get("mcap"), cand.get("nav"))
    un = un_ratio(up, cand.get("downside"))
    score = factor_score(cand.get("factors", {}), un)
    gates = buy_gates(cand)
    all_pass = all(g[1] for g in gates)

    head = (f"{'✅' if all_pass else '🔍'}  {cand.get('ticker','?')}"
            f"  ·  {hits}/3 fraser  ·  U/N {un:.1f}:1" if un is not None
            else f"{'✅' if all_pass else '🔍'}  {cand.get('ticker','?')}  ·  {hits}/3 fraser")
    rc = _rc()
    with st.expander(f"{head}  ·  poäng {score}/10", expanded=expanded), _card_scope(f"tg_{cand['id']}") as scope:
        top = rc.slot() if rc else None
        _identity_note(cand)
        scope.anchor()                                  # 'Använd alla tal / poängförslag' — ritas sist, här
        # Grovsållning
        st.markdown(f"<b style='color:{TEXT};'>Grovsållning</b> "
                    f"<span style='color:{DIM};font-size:0.78rem;'>"
                    f"— {SCREEN_HITS_MIN} av 3 krävs. Noll av tre = tillbaka i havet."
                    f"</span>", unsafe_allow_html=True)
        sc = cand.setdefault("screen", {})
        changed = False
        for key, label in SCREEN_PHRASES:
            v = st.checkbox(label, value=bool(sc.get(key)), key=f"tg_sc_{cand['id']}_{key}")
            if v != bool(sc.get(key)):
                sc[key] = v
                changed = True
        # Ur Durrett-arket (crosssheet): FS, tillstånd och finansiering — bara som ja, med Använd.
        xs, durrett = _durrett(cand)
        try:
            yes_offers = xs.screen_offers(durrett, cand.get("ticker")) if xs else []
        except Exception:
            yes_offers = []
        for key, text in yes_offers:
            _offer(sc, key, True, text, f"xs_tg_{key}_{cand['id']}", f"tg_sc_{cand['id']}_{key}",
                   lambda: _save(data))

        # Lobo-arket
        st.markdown(f"<div style='height:8px;'></div><b style='color:{TEXT};'>"
                    f"Lobo-arket</b>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        shown = {k: _nonneg(cand.get(k)) for k in ("mcap", "nav")}
        mcap = m1.number_input("Börsvärde (MUSD)", min_value=0.0,
                               value=shown["mcap"],
                               step=10.0, key=f"tg_mcap_{cand['id']}")
        _fetch_button(cand, m1)
        # Sifferuppdateringen räknar redan börsvärdet för kandidaterna
        # (tiggre:<id>) — det visades bara för positionerna förut.
        _suggest("tiggre", cand, "mcap", "mcap_musd", "börsvärde MUSD",
                 f"tg_mcap_{cand['id']}", lambda: _save(data), fmt="{:,.0f}")
        nav = m2.number_input("NAV = NPV after tax (MUSD)", min_value=0.0,
                              value=shown["nav"],
                              step=10.0, key=f"tg_nav_{cand['id']}",
                              help="Alltid after-tax — pre-tax är 30–40 % för högt.")
        # NAV ur Durrett-arket (NAV, annars projekt-NPV), annars Rick Rule-kortets — med källa och datum.
        try:
            hit = xs.tiggre_nav_for(cand.get("ticker"), durrett) if xs else None
        except Exception:
            hit = None
        if hit:
            _offer(cand, "nav", hit[0], hit[1], f"xs_tg_nav_{cand['id']}", f"tg_nav_{cand['id']}",
                   lambda: _save(data), bulk="tal")
        down_shown = _num(cand.get("downside"))           # det som står sparat — nya kandidater får −40 när de läggs in
        down = m3.number_input("Nedsida (%)", value=down_shown,
                               step=5.0, key=f"tg_down_{cand['id']}",
                               help="Värsta rimliga scenariot: utspädning, byggförsening.")
        neg = [f"{lbl} {_num(cand.get(k)):g}".replace(".", ",") for k, lbl in (("mcap", "börsvärde"), ("nav", "NAV"))
               if _num(cand.get(k)) is not None and _num(cand.get(k)) < 0]
        if neg:
            st.caption("Sparat men negativt — visas inte i rutan (golvet 0): " + " · ".join(neg) + ". Skriv in rätt tal.")
        for field, new, was in (("mcap", mcap, shown["mcap"]), ("nav", nav, shown["nav"]),
                                ("downside", down, down_shown)):
            if storage.differs(new, was):               # bara fältet du ändrat — att titta skriver inget
                cand[field] = new
                changed = True

        _extract_section(data, cand)

        k1, k2, k3 = st.columns(3)
        k1.metric("P/NAV", f"{pn:.2f}×" if pn is not None else "–",
                  help="Köpzonen är 0,2–0,4× NAV.")
        k2.metric(f"Uppsida till {NAV_TARGET:g}× NAV", _pct(up))
        k3.metric("U/N-kvot", f"{un:.1f}:1" if un is not None else "–",
                  help=f"Krav ≥ {UN_MIN:g}. Under det: vänta — ofta ÄR "
                       f"finansieringsbeskedet katalysatorn.")

        # Fem faktorer
        st.markdown(f"<div style='height:6px;'></div><b style='color:{TEXT};'>"
                    f"Fem faktorer (0–2)</b> <span style='color:{DIM};font-size:0.78rem;'>"
                    f"— krav ≥ {SCORE_MIN}</span>", unsafe_allow_html=True)
        fac = cand.setdefault("factors", {})
        fcols = st.columns(5)
        # "–" = ej bedömd (som Poängmodellen): förr blev varje faktor 0 bara av att arket öppnades,
        # och nollorna fyllde i AQS jurisdiktion/management. Poängen räknar en saknad faktor som 0.
        opts = ["–", 0, 1, 2]
        for (fkey, flabel, fhelp), col in zip(FACTORS, fcols):
            if fkey == "un":
                # Räknas ur kvoten, precis som arket — inte en bedömning.
                col.markdown(
                    f"<div style='font-size:0.8rem;color:{DIM};'>{flabel}</div>"
                    f"<div style='color:{TEXT};font-size:1.1rem;font-weight:700;"
                    f"padding-top:4px;'>{un_points(un)}"
                    f"<span style='color:{DIM};font-size:0.72rem;'> auto</span></div>",
                    unsafe_allow_html=True)
                continue
            cur = _num(fac.get(fkey))
            cur = None if cur is None else int(max(0, min(2, int(cur))))
            lv = factor_levels(fhelp)
            v = col.selectbox(flabel, opts, index=opts.index(cur) if cur is not None else 0,
                              key=f"tg_f_{cand['id']}_{fkey}", help=fhelp,
                              format_func=lambda o, lv=lv: f"{o} — {lv[o]}" if o in lv else str(o))
            new = None if v == "–" else int(v)
            if new != cur:
                if new is None:
                    fac.pop(fkey, None)
                else:
                    fac[fkey] = new
                changed = True
        # Jurisdiktionen ur underlaget (utdraget, Durrett-arket) — förslag, inte poäng.
        try:
            import judgment_hints as jh
            hint = jh.jurisdiction_hint(cand.get("ticker", ""), fac.get("jurisdiktion"), as_points=True)
            if hint:
                st.caption(hint)
        except Exception:
            pass

        # Kontrollsystemen (Masterguiden 4.0). Tiggre är utvecklare per
        # definition, och positionen ligger i intervallet 2–4 % — alltså
        # kräver proportionalitetsregeln hela paketet. Runwayen till DS:s förslag
        # räknas ur sifferuppdateringens kassa och burn (tiggre:<id>).
        rw, rw_note = controls_ui.sheet_runway("tiggre", cand["id"], cand)
        if controls_ui.render_all(
                cand, cand["id"],
                position_pct=_num(cand.get("position_pct"), POS_MAX_PCT),
                strategy="tiggre", runway_years=rw, runway_note=rw_note,
                aqs_prefill=ctl.aqs_prefill_from_tiggre(cand.get("factors", {})),
                kind=ctl.DEVELOPER):
            changed = True

        # Katalysatorer
        _catalysts(data, cand)

        # Grindar
        st.markdown(f"<div style='height:8px;'></div>", unsafe_allow_html=True)
        gate_html = ""
        for label, passed, detail in gates:
            c = GREEN if passed else RED
            gate_html += (f"<div style='color:{TEXT};font-size:0.82rem;padding:2px 0;'>"
                          f"<span style='color:{c};font-weight:700;'>"
                          f"{'✓' if passed else '✕'}</span> {label} "
                          f"<span style='color:{DIM};'>— {detail}</span></div>")
        st.markdown(
            f"<div style='border:1px solid {(GREEN if all_pass else RED)}55;"
            f"background:{(GREEN if all_pass else RED)}0d;border-radius:8px;"
            f"padding:10px 14px;'>{gate_html}</div>", unsafe_allow_html=True)
        _chatgpt(data, cand)

        b1, b2, b3 = st.columns([1.4, 1, 1])
        n_pos = len(open_positions())
        room = n_pos < MAX_POSITIONS
        entry = b1.number_input("Entry-kurs", min_value=0.0, value=0.0, step=0.5,
                                key=f"tg_entry_{cand['id']}")
        if b2.button("KÖP →", key=f"tg_buy_{cand['id']}",
                     disabled=not (all_pass and room)):
            _promote(data, cand, _num(entry))
            st.rerun()
        if b3.button("Parkera (för tidigt)", key=f"tg_park_{cand['id']}"):
            data["parked"].append({**cand, "parked": _today()})
            data["candidates"] = [c for c in data["candidates"] if c["id"] != cand["id"]]
            _save(data)
            st.rerun()

        if not room:
            st.warning(f"Max {MAX_POSITIONS} positioner — stäng en först.")
        elif not all_pass:
            st.caption(f"KÖP är låst tills alla {len(gates)} grindar passerar.")

        if changed:
            _save(data)
        if rc:
            rc.fill(top, "tiggre", cand)


def _drop_catalyst(cand: dict, cat_id) -> None:
    """Tar bort katalysatorn — och ChatGPT-källan som hörde till den (review.catalog.prune_sources), så att en
    katalysator du lägger in senare aldrig visas med en annans källa."""
    cand["catalysts"] = [c for c in cand.get("catalysts", []) if c.get("id") != cat_id]
    try:
        from review import catalog
    except Exception:
        return
    catalog.prune_sources(cand)


def catalyst_offers(cand: dict, found: list, today: Optional[date] = None) -> list:
    """Durrett-arkets katalysatorer (crosssheet.durrett_catalysts) som kortet inte redan har: samma namn räknas som
    samma katalysator, och bara de vars datum går att läsa och inte har passerat (catalyst_due). Ren funktion."""
    have = {str(c.get("name") or "").strip().casefold() for c in cand.get("catalysts") or [] if isinstance(c, dict)}
    now = today or date.today()
    out = []
    for cat in found or []:
        due = catalyst_due(cat.when)
        if cat.name.casefold() in have or due is None or due < now:
            continue
        out.append(cat)
    return out


def _add_catalyst(data: dict, cand: dict, item: dict, what: str) -> None:
    """on_apply för en katalysator ur Durrett-arket: källan på kortet (crosssheet.mark_from_durrett — den föreslås då
    aldrig tillbaka som Durretts milstolpe), sedan sessionen."""
    try:
        import crosssheet
        i = next(n for n, c in enumerate(cand.get("catalysts") or []) if c is item)
        crosssheet.mark_from_durrett(cand, f"catalysts.{i}.name", item["name"], what)
        crosssheet.mark_from_durrett(cand, f"catalysts.{i}.date", item["date"], what)
    except Exception:
        pass
    _save(data)


def _durrett_catalyst_offers(data: dict, cand: dict) -> None:
    """Durrett-arkets milstolpe och katalysatorer som nya rader i kalendern, en Använd per katalysator (status Väntar).
    Katalysatorerna är en köpgrind, så de följer aldrig med i ett samlat klick. Att rita skriver ingenting."""
    xs, durrett = _durrett(cand)
    if xs is None or durrett is None:
        return
    try:
        import refresh_ui
        offers = catalyst_offers(cand, xs.durrett_catalysts(durrett, cand.get("ticker")))
    except Exception:
        return
    cats = cand.get("catalysts") or []
    for n, cat in enumerate(offers):
        item = {"id": _uid(), "name": cat.name, "date": cat.when, "status": CAT_WAITING}
        what = cat.text.split(": ", 1)[-1]
        refresh_ui.offer(cand, "catalysts", cats + [item], "katalysator", key=f"xs_tg_cat_{cand['id']}_{n}",
                         on_apply=lambda item=item, what=what: _add_catalyst(data, cand, item, what), text=cat.text)


def _catalysts(data: dict, cand: dict) -> None:
    st.markdown(
        f"<div style='height:6px;'></div><b style='color:{TEXT};'>Katalysatorkalender</b> "
        f"<span style='color:{DIM};font-size:0.78rem;'>— minst {CATALYSTS_MIN} "
        f"namngivna och tidsatta inom 12 månader. Kedjan: "
        f"{' → '.join(CATALYST_CHAIN)}</span>", unsafe_allow_html=True)

    cats = cand.setdefault("catalysts", [])
    changed = False
    for cat in list(cats):
        cc1, cc2, cc3, cc4 = st.columns([2.0, 1.0, 1.6, 0.4], vertical_alignment="bottom")
        cc1.markdown(f"<span style='color:{TEXT};font-size:0.84rem;'>"
                     f"{cat.get('name','?')}</span>", unsafe_allow_html=True)
        cc2.markdown(f"<span style='color:{DIM};font-size:0.8rem;'>"
                     f"{cat.get('date','?')}</span>", unsafe_allow_html=True)
        cur = cat.get("status") if cat.get("status") in CAT_STATUSES else CAT_WAITING
        new = cc3.selectbox("Status", list(CAT_STATUSES),
                            index=CAT_STATUSES.index(cur),
                            key=f"tg_catst_{cand['id']}_{cat.get('id', '')}")
        # Brickan följer rullgardinen i samma körning — bara en fråga till dig, statusen skrivs inte här.
        due = catalyst_overdue(dict(cat, status=new))
        if due:
            cc1.markdown(f"<span style='background:{AMBER};color:#000;font-size:0.7rem;font-weight:700;"
                         f"padding:1px 7px;border-radius:4px;'>förfallen sedan {due} — Levererad eller "
                         f"Försenad?</span>", unsafe_allow_html=True)
        if new != cat.get("status"):
            cat["status"] = new
            changed = True
        if cc4.button("✕", key=f"tg_delcat_{cand['id']}_{cat.get('id','')}"):
            _drop_catalyst(cand, cat.get("id"))
            _save(data)
            st.rerun()

        # Utfallet är strategins viktigaste lärdata — arket samlar det per
        # händelse, inte per bolag.
        if new in (CAT_DELIVERED, CAT_LATE_1, CAT_LATE_2, CAT_MISSED):
            o1, o2, o3 = st.columns([1.0, 1.0, 3.0])
            act = o1.text_input("Faktiskt datum", value=cat.get("actual", ""),
                                key=f"tg_catact_{cand['id']}_{cat.get('id','')}",
                                placeholder="ÅÅÅÅ-MM-DD")
            rea = o2.number_input("Kursreaktion %",
                                  value=_num(cat.get("reaction")),
                                  step=1.0,
                                  key=f"tg_catrea_{cand['id']}_{cat.get('id', '')}")
            les = o3.text_input("Lärdom", value=cat.get("lesson", ""),
                                key=f"tg_catles_{cand['id']}_{cat.get('id','')}",
                                placeholder="Utfall / lärdom — vad lärde den dig?")
            if (act != cat.get("actual", "") or rea != cat.get("reaction")
                    or les != cat.get("lesson", "")):
                cat["actual"], cat["reaction"], cat["lesson"] = act, rea, les
                changed = True

    sell = catalyst_sell_signal(cats)
    if sell:
        st.markdown(
            f"<div style='border:1px solid {RED};background:{RED}1a;"
            f"border-radius:8px;padding:10px 14px;margin:8px 0;'>"
            f"<b style='color:{RED};'>SÄLJREGEL UTLÖST</b> "
            f"<span style='color:{TEXT};font-size:0.84rem;'>— "
            f"{sell.get('name','katalysatorn')} är försenad andra gången. "
            f"Utan god förklaring säljs hela positionen.</span></div>",
            unsafe_allow_html=True)

    if changed:
        _save(data)

    _durrett_catalyst_offers(data, cand)
    a1, a2, a3 = st.columns([2.4, 1.2, 0.5], vertical_alignment="bottom")
    cname = a1.text_input("Ny katalysator", key=f"tg_cat_name_{cand['id']}",
                          placeholder="t.ex. Finansieringsbesked")
    cdate = a2.text_input("När (ÅÅÅÅ-MM)", key=f"tg_cat_date_{cand['id']}",
                          placeholder="ÅÅÅÅ-MM")
    if a3.button("+", key=f"tg_addcat_{cand['id']}"):
        if cname.strip() and cdate.strip():
            cats.append({"id": _uid(), "name": cname.strip(),
                         "date": cdate.strip(), "status": CAT_WAITING})
            _save(data)
            st.rerun()


def _promote(data: dict, cand: dict, entry: Optional[float]) -> None:
    if entry is None or entry <= 0:
        st.warning("Ange en entry-kurs > 0.")
        return
    row = {
        "id": _uid(), "ticker": cand.get("ticker", "?"), "name": cand.get("name", ""),
        "entry": entry, "current": entry, "shares": 0.0,
        "mcap": cand.get("mcap"), "nav": cand.get("nav"),
        "date": _today(), "half_sold": False,
        "triggers": {}, "catalysts": cand.get("catalysts", []),
    }
    if cand.get("ins_id") is not None:
        # Följer med till registret (extras): nattjobbet hämtar samma bolag som kandidaten, inte ett nytt tickeruppslag
        row["ins_id"] = cand["ins_id"]
    positions.put(STRATEGY, row, "tiggre")
    data["candidates"] = [c for c in data["candidates"] if c["id"] != cand["id"]]
    _save(data)


# ── 5. Positioner ────────────────────────────────────────────────────────────
def _delayed_twice_offer(p: dict, cat: dict) -> None:
    """Kalendern har en katalysator som 'Försenad 2:a ggn' men positionens säljtrigger är inte markerad: följden visas
    som ett förslag med en knapp. Bara klicket markerar triggern och sparar registret (refresh_ui._apply med
    positions.put) — att rita förslaget skriver ingenting."""
    import html
    from functools import partial
    import refresh_ui
    name = html.escape(str(cat.get("name") or "Katalysatorn")).replace("$", "&#36;")
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.markdown(f"<span style='color:{RED};font-size:0.82rem;'>{name} står som Försenad 2:a ggn — säljregeln gäller "
                f"(sälj allt). Försenad två gånger — markera?</span>", unsafe_allow_html=True)
    c2.button("Markera", key=f"tg_dt_{p['id']}", on_click=refresh_ui._apply,
              args=(p.setdefault("triggers", {}), "delayed_twice", True, f"tg_t_{p['id']}_delayed_twice",
                    partial(positions.put, STRATEGY, p, "tiggre")))


def _save_shares(row_id, key: str) -> None:
    """Spara antal (on_click): rutans tal skrivs på positionen i registret (positions.put). Raden läses om ur
    registret vid klicket, så inget annat fält skrivs tillbaka från en äldre vy."""
    v = _num(st.session_state.get(key))
    row = next((r for r in open_positions() if r.get("id") == row_id), None)
    if v is None or v < 0 or row is None:
        return
    row["shares"] = v
    positions.put(STRATEGY, row, "tiggre")


def _shares_box(p: dict) -> None:
    """Antal aktier för positionen — sparas bara när du klickar Spara antal. Kapital i risk räknas på det sparade
    antalet. Rutans nyckel bär det sparade talet: ändras antalet någon annanstans (Holdings) ritas rutan om ur
    registret i stället för att visa det gamla talet."""
    saved = _num(p.get("shares"), 0.0) or 0.0
    key = f"tg_p_shares_{p['id']}_{saved:g}"
    s1, s2 = st.columns([2, 1], vertical_alignment="bottom")
    typed = s1.number_input("Antal aktier", min_value=0.0, value=float(saved), step=1.0, format="%.0f", key=key,
                            help="Antalet aktier du äger. Sparas när du klickar Spara antal.")
    unsaved = storage.differs(typed, saved)
    s2.button("Spara antal", key=f"tg_p_shares_save_{p['id']}", disabled=not unsaved,
              on_click=_save_shares, args=(p["id"], key))
    if unsaved:
        st.caption("Antalet är inte sparat — klicka Spara antal.")


def _positions(data: dict) -> None:
    pos = open_positions()
    st.markdown(
        f"<div style='font-weight:700;color:{TEXT};margin-bottom:4px;'>"
        f"Positioner ({len(pos)}/4–6)</div>"
        f"<div style='color:{DIM};font-size:0.75rem;margin-bottom:8px;'>"
        f"{POS_MIN_PCT:g}–{POS_MAX_PCT:g} % per bolag · räknas mot "
        f"Optionalitets-ramen (0–12 %) tills produktion</div>",
        unsafe_allow_html=True)

    if not pos:
        st.caption("Inga öppna positioner.")
        return

    fresh = _fresh_rows()
    for p in list(pos):
        entry = _num(p.get("entry"), 0.0) or 0.0
        cur = _num(p.get("current"), 0.0) or 0.0
        # En katalysator satt till "Försenad 2:a ggn" ÄR säljregeln — men triggern markeras bara på ditt klick
        # (förslaget under kryssen). Att öppna sidan skriver ingenting i registret.
        cat_sell = catalyst_sell_signal(p.get("catalysts", []))
        fired = [lbl for k, lbl in SELL_ALL_TRIGGERS if p.get("triggers", {}).get(k)]
        # Säljorsaken vid Stäng följer brickan (position_signals): katalysatorn räknas som säljregel även när
        # triggern inte är markerad än. Räknas i minnet — skriver ingenting.
        eff = dict(p.get("triggers") or {})
        if cat_sell:
            eff["delayed_twice"] = True
        close_reason = next((lbl for k, lbl in SELL_ALL_TRIGGERS if eff.get(k)), "manuell")
        # Färskt börsvärde och kurs ur sifferuppdateringen: P/NAV och −40 %
        # räknas på dagens läge, inte på talen från köpdagen.
        f = fresh.get(f"tiggre:{p.get('id')}") or {}
        mc_now, px_now = _num(f.get("mcap_musd")), _num(f.get("price"))
        pn_now = p_nav(mc_now if mc_now else p.get("mcap"), p.get("nav"))
        signals = position_signals(p, mcap_now=mc_now, price_now=px_now)

        _BADGE = {"sell_all": (RED, "#fff"), "free_ride": (AMBER, "#000"),
                  "nav_exit": (GREEN, "#fff"), "drawdown": (EMBER, "#000")}
        if signals:
            kind, label = signals[0]
            bd, fg = _BADGE.get(kind, (BORDER, "#fff"))
            badge = (f"<span style='background:{bd};color:{fg};font-size:0.7rem;"
                     f"font-weight:700;padding:2px 8px;border-radius:4px;'>{label}</span>")
        else:
            bd, badge = BORDER, ""

        st.markdown(
            f"<div style='border:1px solid {bd};background:{BG_ALT};border-radius:10px;"
            f"padding:10px 12px 4px;margin-bottom:4px;'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;"
            f"flex-wrap:wrap;gap:6px;'>"
            f"<span style='font-weight:700;color:{TEXT};'>{p.get('ticker','?')}"
            f"<span style='color:{DIM};font-size:0.72rem;margin-left:8px;'>"
            f"{p.get('name','')} · {p.get('date','')}</span></span>{badge}</div></div>",
            unsafe_allow_html=True)

        c1, c2, c3, c4, c5 = st.columns(5)
        new_entry = c1.number_input("Entry", min_value=0.0, value=float(entry),
                                    step=0.5, key=f"tg_p_entry_{p['id']}")
        new_cur = c2.number_input("Kurs nu", min_value=0.0, value=float(cur),
                                  step=0.5, key=f"tg_p_cur_{p['id']}")
        _suggest("tiggre", p, "current", "price", "kurs", f"tg_p_cur_{p['id']}",
                 lambda: positions.put(STRATEGY, p, "tiggre"), with_currency=True)
        # Avkastning och kapital i risk på nattens kurs — samma rad som P/NAV nu. Bara visning: inget skrivs.
        px, px_asof, ccy = position_quote(dict(p, current=new_cur), fresh)
        px_calc = px or 0.0
        ret = (px_calc / new_entry - 1) * 100 if new_entry > 0 and px_calc > 0 else None
        c3.metric("Avkastning", _pct(ret, 1) if ret is not None else "–",
                  help=None if px_asof else "På Kurs nu i arket — ingen nattkurs ännu.")
        c4.metric("P/NAV nu", f"{pn_now:.2f}×" if pn_now is not None else "–",
                  help=(f"Slutsälj i etapper vid {NAV_EXIT_LO:g}–{NAV_EXIT_HI:g}× NAV eller "
                        f"produktionsstart. "
                        + (f"Räknat på färskt börsvärde {mc_now:,.0f} MUSD "
                           f"({str(f.get('asof') or '')[:10] or 'datum saknas'})." if mc_now else
                           "Räknat på arkets sparade börsvärde — ingen färsk siffra ännu.")))
        c5.metric("Kapital i risk", risk_text(new_entry, px_calc, p.get("shares"), p.get("half_sold"), ccy),
                  help=f"Entry × antal aktier, i {ccy}. Efter free ride är insatsen uttagen — resten åker på "
                       f"husets pengar. Antal saknas = positionen har inget antal aktier: skriv det under Antal "
                       f"aktier och klicka Spara antal.")
        if px_asof:
            st.caption(f"Avkastning och kapital i risk räknas på nattens kurs {px:g} {ccy} ({px_asof}).")
        _shares_box(p)
        if (storage.differs(new_entry, entry)
                or storage.differs(new_cur, cur)):
            p["entry"], p["current"] = new_entry, new_cur
            positions.put(STRATEGY, p, "tiggre")

        t_cols = st.columns(len(SELL_ALL_TRIGGERS) + 2)
        trig = p.setdefault("triggers", {})
        for (tkey, tlabel), col in zip(SELL_ALL_TRIGGERS, t_cols):
            v = col.checkbox(tlabel, value=bool(trig.get(tkey)),
                             key=f"tg_t_{p['id']}_{tkey}")
            if v != bool(trig.get(tkey)):
                trig[tkey] = v
                positions.put(STRATEGY, p, "tiggre")
        hs = t_cols[-2].checkbox("Halva såld (+100 %)", value=bool(p.get("half_sold")),
                                 key=f"tg_half_{p['id']}")
        if hs != bool(p.get("half_sold")):
            p["half_sold"] = hs
            positions.put(STRATEGY, p, "tiggre")
        if t_cols[-1].button("Stäng", key=f"tg_close_{p['id']}"):
            data["closed"].append({
                "id": p["id"], "ticker": p.get("ticker", "?"),
                "entry": new_entry, "exit": new_cur, "date": _today(),
                "ret": (new_cur / new_entry - 1) if new_entry > 0 else 0.0,
                "reason": close_reason,
                "catalysts": p.get("catalysts", []),
            })
            positions.close(row_id=p["id"], exit_price=new_cur, reason=close_reason)
            _save(data)
            st.rerun()

        if cat_sell and not trig.get("delayed_twice"):
            _delayed_twice_offer(p, cat_sell)
        if fired:
            st.error("Sälj allt samma vecka: " + " · ".join(fired))
        for kind, label in signals:
            if kind == "nav_exit":
                st.success(label)
            elif kind == "drawdown":
                st.warning(f"{label}. Tesen kan vara intakt — men beslutet tas nu, "
                           f"aktivt: köp mer, behåll eller sälj. Inte 'vänta och se'.")
        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)


def _parked(data: dict) -> None:
    parked = data.get("parked", [])
    if not parked:
        return
    with st.expander(f"🅿️ För tidigt-listan ({len(parked)}) — PEA-bolag att "
                     f"återbesöka om 1–2 år", expanded=False):
        for p in parked:
            st.markdown(
                f"<div style='color:{TEXT};font-size:0.82rem;'>"
                f"<b>{p.get('ticker','?')}</b> "
                f"<span style='color:{DIM};'>{p.get('name','')} · parkerad "
                f"{p.get('parked','')}</span></div>", unsafe_allow_html=True)
