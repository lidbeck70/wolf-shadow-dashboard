"""
insider.py — Insiderbevakaren (ersätter insiderbevakaren.xlsx).

Poängsätter varje insynskluster 0–10, kör det genom kvalitetsgrinden och den
tekniska triggern, och säger vad det faktiskt betyder: brus, bevaka, kör
grinden, stoppad, vänta på trigger, eller köp.

Formlerna är arkets, cell för cell:

  poäng   = J-kolumnen  (kluster + roll + belopp + tre 0/1-fält)
  status  = N-kolumnen  (nästlade IF, ordningen är regeln)
  vs snitt= P-kolumnen  (kurs_nu / klustersnitt − 1)
  stopp   = Q-kolumnen  (klustersnitt × 0,85)

Endast riktiga marknadsköp räknas — inte optionslösen, tilldelningsprogram,
arv eller interna omflyttningar.
"""

from __future__ import annotations

import streamlit as st
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Optional

import csv_export
import storage
import storage_ui
from ui.components import confirm_delete, page_header
from review.newrow import new_row, registry_identity

_CACHE_KEY = "insider_data"
STORE = "insider"   # data/insider.json

TEXT, DIM = "#e8e4dc", "#8a8578"
GREEN, AMBER, RED, CYAN = "#2d8a4e", "#d4943a", "#c44545", "#00E5FF"
BG_ALT, BORDER = "#1a1f25", "#2a2a38"

# ── Rollerna (arkets dropdown i kolumn E) ────────────────────────────────────
ROLE_TOP = "VD/CFO"
ROLE_BOARD = "Styrelse"
ROLE_OTHER = "Övrig"
ROLES = (ROLE_TOP, ROLE_BOARD, ROLE_OTHER)

# ── Poängsättningen (kolumn J) ───────────────────────────────────────────────
CLUSTER_MIN = 3           # 3+ insiders inom 30 dgr = 3p, exakt 2 = 2p
ROLE_POINTS = {ROLE_TOP: 2, ROLE_BOARD: 1, ROLE_OTHER: 0}
AMOUNT_HIGH, AMOUNT_MID = 1000.0, 500.0     # tkr
MAX_SCORE = 10

BOOL_FIELDS = (
    ("okar_25", "Ökar innehav > 25 %",
     "Köpet ökar köparens eget innehav med mer än en fjärdedel. "
     "Kolla innehavet i insynsfliken."),
    ("efter_fall", "Efter fall > 20 % i friskt bolag",
     "Kursen har fallit mer än 20 % och F-score ≥ 5 — de köper svaghet, "
     "inte styrka."),
    ("aterkommande", "Återkommande köpare",
     "Samma person har köpt flera gånger. Syns i bolagets insynshistorik."),
)

# ── Statusflödet (kolumn N — ordningen ÄR regeln) ────────────────────────────
S_NOISE = "Ignorera — brus"
S_WATCH = "Bevaka — vänta på fler köp"
S_RUN_GATE = "Kör kvalitetsgrinden!"
S_GATE_FAIL = "Stoppad i kvalitetsgrinden"
S_WAIT_TRIGGER = "Väntar på teknisk trigger"
S_BUY = "KÖP — logga i journalen"

STATUS_COLOR = {S_NOISE: DIM, S_WATCH: AMBER, S_RUN_GATE: CYAN,
                S_GATE_FAIL: RED, S_WAIT_TRIGGER: AMBER, S_BUY: GREEN}

SCORE_NOISE_MAX = 5       # under 5 = brus
SCORE_WATCH_MAX = 7       # 5–6 = bevaka, 7+ går vidare till grinden

# ── Grind och trigger ────────────────────────────────────────────────────────
GATE_YES, GATE_NO, GATE_BLANK = "Ja", "Nej", ""
TRIGGERS = ("A", "B", "C", "Nej")

STOP_FRAC = 0.85          # stopp = klustersnitt × 0,85 (−15 %)
CHASE_PCT = 30.0          # över +30 % mot klustersnittet är edgen förbrukad

GATE_CRITERIA = (
    "Börsvärde > 300 MSEK",
    "F-score ≥ 5",
    "Nettoskuld/EBITDA < 2 (eller nettokassa)",
    "Positivt FCF eller tydlig väg dit",
    "Ej strukturellt fallande omsättning",
)

TRIGGER_CRITERIA = (
    ("A. Stabilisering", "Stängning över MA20, MA20 planat eller vänt",
     "Grafen i Börsdata"),
    ("B. Bekräftelse", "Positiv 1-månadsutveckling + kurs över klustersnittet",
     "Kolumnen 'Vs kluster' visar det"),
    ("C. Fundamental", "Första rapporten efter köpen bekräftar",
     "Köp på rapportdagen"),
)

SELL_RULES = (
    ("1. Säljkluster", "2+ insiders säljer (ej småposter)",
     "Bolagets insynsflik, veckokoll"),
    ("2. Stopp", "−15 % under klustrets snittkurs", "Lägg som order direkt"),
    ("3. Grinden bryts", "F-score < 4 eller skulden drar iväg", "Kvartalsvis koll"),
    ("4. Tes utspelad", "+50–100 % och värderingen ikapp",
     "Jämför sektorns multiplar"),
    ("5. Tidsstopp", "18 månader utan materialisering", "Upptäckt + 18 mån"),
)
# Talen i säljreglerna som går att räkna ur raden (bara visning — testet håller dem lika med texterna ovan).
SELL_FSCORE_BELOW = 4     # säljregel 3: "F-score < 4"
TIME_STOP_MONTHS = 18     # säljregel 5: "Upptäckt + 18 mån"


@dataclass(frozen=True)
class Signal:
    """En poängsatt insynshändelse — enbart det som matas in."""
    id: str
    ticker: str = ""
    name: str = ""
    found: str = ""
    insiders: Optional[float] = None
    role: str = ROLE_OTHER
    amount: Optional[float] = None       # tkr
    okar_25: bool = False
    efter_fall: bool = False
    aterkommande: bool = False
    cluster_avg: Optional[float] = None
    gate: str = GATE_BLANK
    trigger: str = ""
    price_now: Optional[float] = None
    comment: str = ""


# ── Rena beräkningar ─────────────────────────────────────────────────────────
def _num(value, default: Optional[float] = None) -> Optional[float]:
    if value is None or value == "":
        return default
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return default if f != f else f


def cluster_points(insiders) -> int:
    """3+ insiders inom 30 dagar = 3p, exakt 2 = 2p, ensam köpare = 0p."""
    n = _num(insiders, 0) or 0
    if n >= CLUSTER_MIN:
        return 3
    return 2 if n == 2 else 0


def role_points(role: str) -> int:
    return ROLE_POINTS.get(role, 0)


def amount_points(amount) -> int:
    """> 1 MSEK = 2p, 500 tkr–1 MSEK = 1p, under = 0p."""
    a = _num(amount)
    if a is None:
        return 0
    if a >= AMOUNT_HIGH:
        return 2
    return 1 if a >= AMOUNT_MID else 0


def score(sig: dict) -> Optional[int]:
    """Insiderpoäng 0–10, eller None när arket skulle visa tom cell.

    Arket: =IF(OR(D="",E="",F=""),"", ...) — antal insiders, roll och belopp
    måste alla vara ifyllda innan poängen betyder något.
    """
    if (_num(sig.get("insiders")) is None or not sig.get("role")
            or _num(sig.get("amount")) is None):
        return None
    return (cluster_points(sig.get("insiders"))
            + role_points(sig.get("role"))
            + amount_points(sig.get("amount"))
            + (1 if sig.get("okar_25") else 0)
            + (1 if sig.get("efter_fall") else 0)
            + (1 if sig.get("aterkommande") else 0))


def status(sig: dict) -> Optional[str]:
    """Statusflödet ur kolumn N. Ordningen är regeln, inte en presentation."""
    pts = score(sig)
    if pts is None:
        return None
    if pts < SCORE_NOISE_MAX:
        return S_NOISE
    if pts < SCORE_WATCH_MAX:
        return S_WATCH
    gate = sig.get("gate", GATE_BLANK)
    if gate == GATE_NO:
        return S_GATE_FAIL
    if gate != GATE_YES:
        return S_RUN_GATE
    if sig.get("trigger", "") in ("", "Nej"):
        return S_WAIT_TRIGGER
    return S_BUY


def vs_cluster(sig: dict) -> Optional[float]:
    """Kurs nu mot klustrets snittkurs, i procent."""
    now, avg = _num(sig.get("price_now")), _num(sig.get("cluster_avg"))
    if now is None or avg is None or avg == 0:
        return None
    # Avrundad: en kurs exakt 30 % över snittet blir 30.000000000000004 i
    # binär flyttalsform, och passa-regeln säger "mer än 30 %".
    return round((now / avg - 1) * 100, 6)


def stop_price(sig: dict) -> Optional[float]:
    """Stoppen: klustersnittet × 0,85."""
    avg = _num(sig.get("cluster_avg"))
    return None if avg is None else avg * STOP_FRAC


def is_chase(sig: dict) -> bool:
    """Passa-regeln: mer än 30 % över klustersnittet = edgen förbrukad."""
    vs = vs_cluster(sig)
    return vs is not None and vs > CHASE_PCT


def _date(value) -> Optional[date]:
    try:
        return date.fromisoformat(str(value or "")[:10])
    except ValueError:
        return None


def _add_months(d: date, months: int) -> date:
    """d + months månader; dagen kläms till månadens sista (31 aug + 18 mån = 28/29 feb)."""
    import calendar
    y, m = divmod(d.month - 1 + months, 12)
    y, m = d.year + y, m + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def time_stop(sig: dict) -> Optional[date]:
    """Säljregel 5: upptäckt + 18 månader. None utan läsbart upptäcktsdatum."""
    d = _date(sig.get("found"))
    return None if d is None else _add_months(d, TIME_STOP_MONTHS)


def sell_watch(sig: dict, f_score=None, asof: str = "", today: Optional[date] = None) -> list:
    """Säljreglerna som går att räkna ur raden, som text: [(text, nivå)] där nivå är "stop" (regeln slår till),
    "warn" (tidsstoppet passerat) eller "". Säljregel 3 ur nattjobbets F-score (inget när talet saknas — 'skulden
    drar iväg' har ingen siffra och räknas inte), säljregel 5 ur upptäcktsdatumet. Ingen regel ändras."""
    out = []
    fs = _num(f_score)
    if fs is not None:
        when = f" (Börsdata {asof})" if asof else ""
        if fs < SELL_FSCORE_BELOW:
            out.append((f"Säljregel 3: F-score nu {fs:g} < {SELL_FSCORE_BELOW} — grinden bryts{when}", "stop"))
        else:
            out.append((f"Säljregel 3: F-score nu {fs:g}{when}", ""))
    ts = time_stop(sig)
    if ts is not None:
        passed = (today or date.today()) >= ts
        out.append((f"Säljregel 5: tidsstopp {ts.isoformat()} (upptäckt + {TIME_STOP_MONTHS} mån)"
                    + (" — passerat" if passed else ""), "warn" if passed else ""))
    return out


def ranked(signals: list) -> list:
    """Signalerna med poäng och status, högst poäng först."""
    out = []
    for s in signals or []:
        out.append({"signal": s, "score": score(s), "status": status(s),
                    "vs_cluster": vs_cluster(s), "stop": stop_price(s),
                    "chase": is_chase(s)})
    out.sort(key=lambda r: (-(r["score"] if r["score"] is not None else -1),
                            (r["signal"].get("ticker") or "")))
    return out


def buy_candidates(signals: list) -> list:
    """De som passerat hela flödet — status KÖP och ingen passa-flagga."""
    return [r for r in ranked(signals)
            if r["status"] == S_BUY and not r["chase"]]


# ── Lagring ──────────────────────────────────────────────────────────────────
def _today() -> str:
    return date.today().isoformat()


def _uid() -> str:
    import uuid
    return uuid.uuid4().hex[:8]


def _default() -> dict:
    return {"signals": []}


def _load() -> dict:
    """Laddas EN gång per session; därefter äger sessionen sanningen."""
    data = storage.session_load(STORE, _default(),
                                legacy_file="insider_data.json")
    # saknade nycklar fylls i utan att det räknas som en osparad ändring
    return storage.session_normalize(STORE, data, lambda d: storage.fill_defaults(d, _default()))


def _save(data: dict) -> None:
    """Skriver till sessionen. Persistensen sker via 💾 Spara.

    Medvetet ingen nätverkstrafik här: en commit per
    tangenttryckning skulle slå i GitHubs rate limits, och en
    tyst misslyckad sådan var precis den bugg det här ersätter.
    """
    st.session_state[STORE] = data


# ── UI ───────────────────────────────────────────────────────────────────────
def render_insider_page() -> None:
    data = _load()
    storage_ui.save_bar(STORE, "Insiderbevakaren")
    page_header("Insider", "Poängsätt varje kluster. Endast riktiga marknadsköp räknas — "
                "inte optionslösen, program, arv eller interna omflyttningar.")

    _summary(data)
    _export(data)
    _new_signal(data)
    _auto_scan(data)
    _signals(data)
    _criteria()


def _suggest(*args, **kw) -> None:
    """Börsdata-förslag bredvid ett fält (sheets_refresh.py). Tyst utan blob."""
    try:
        import refresh_ui
        refresh_ui.suggest(*args, **kw)
    except Exception:
        pass


def _chatgpt(data: dict, sig: dict) -> None:
    """📋 Underlag till ChatGPT för signalen — Excel/CSV och prompten, och svaret tillbaka efter granskning: det du
    väljer skrivs i signalen i sessionen, 💾 sparar."""
    try:
        from review import chatgpt_ui
    except Exception:
        return
    chatgpt_ui.render_export(sig.get("ticker", ""), {STORE: data}, ["insider"], key=f"insider_{sig['id']}",
                             name=sig.get("name", ""), rows={"insider": sig}, on_apply=lambda: _save(data),
                             scan=_load_auto_scan())


def _identity_note(row: dict) -> None:
    """'Börsdata: <namn>' på en rad som fått sitt ins_id ur registret (refresh_ui.identity_note)."""
    try:
        import refresh_ui
        note = refresh_ui.identity_note(row)
    except Exception:
        note = ""
    if note:
        st.caption(note)


def _rc():
    """Kortstödet (fokus, x/y ifyllda, saknas-raden) — None om review-paketet inte går att läsa."""
    try:
        from review import card
        return card
    except Exception:
        return None


def _card_scope(key: str):
    """Kortets 'Använd alla tal' (refresh_ui.card_scope) — knappen står där kortet anropar scope.anchor(). Utan
    refresh_ui ett tomt block."""
    try:
        import refresh_ui
        return refresh_ui.card_scope(key, anchor=False)
    except Exception:                                   # pragma: no cover
        import contextlib
        import types
        return contextlib.nullcontext(types.SimpleNamespace(anchor=lambda: None))


# ── Automatisk skanning (insider_scan.py via GitHub Actions) ─────────────────
# Fälten som kopieras in i arket — exakt arkets inmatningsfält plus ins_id
# (så sifferuppdateringen slipper gissa tickern), inget mer.
AUTO_FIELDS = ("ticker", "name", "found", "insiders", "role", "amount",
               "okar_25", "efter_fall", "aterkommande", "cluster_avg",
               "price_now", "gate", "trigger", "ins_id")
_CHECK_ICON = {"ok": "✅", "fail": "❌", "unknown": "⚪"}


@st.cache_data(ttl=600, show_spinner=False)
def _load_auto_scan() -> dict:
    try:
        from gist_storage import load_blob
        d = load_blob("insider_scan.json", None)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def auto_to_signal(row: dict) -> dict:
    """Skanningens kluster → en arkrad. Rena inmatningsfält + en kommentar
    som säger vad som INTE bedömdes automatiskt."""
    sig = {"id": _uid(), "comment": ""}
    for k in AUTO_FIELDS:
        v = row.get(k)
        if v is not None:
            sig[k] = v
    sig.setdefault("role", ROLE_OTHER)
    sig.setdefault("gate", GATE_BLANK)
    sig.setdefault("trigger", "")
    auto = row.get("auto") or {}
    todo = [c["label"] for c in auto.get("gate_checks", [])
            if c.get("status") == "unknown"]
    note = f"Auto-skanning {row.get('found', _today())}"
    if todo:
        note += " · kolla själv: " + ", ".join(todo)
    note += " · ökar > 25 % ej bedömt"
    sig["comment"] = note
    return sig


# ── Skanningen mot arkets rader ──────────────────────────────────────────────
# Fälten skanningen föreslår för en rad som redan finns. Grind och trigger är inte med: skanningens visas bara som
# text. Nattjobbet (batch 15) föreslår grinden bara som 'Nej' och triggern bara som A/B — se nightly_offers.
# okar_25 sätts aldrig av skanningen.
SCAN_FIELDS = ("insiders", "role", "amount", "aterkommande", "cluster_avg", "efter_fall")


def _ins_id(value) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _yf(ticker) -> str:
    return str(ticker or "").strip().upper().replace(" ", "-")


@lru_cache(maxsize=4096)
def _forms(yf: str) -> frozenset:
    """Arkformerna för tickern (thor.ticker.forms): 'VOLV-B.ST' → VOLV-B.ST, VOLV-B, VOLV B."""
    try:
        from thor.ticker import forms
        return frozenset(str(f).upper() for f in forms(yf))
    except Exception:
        return frozenset({yf})


def same_company(a, b) -> bool:
    """Samma bolag i två tickerformer: 'VOLV B' skrivet för hand = 'VOLV-B.ST' i skanningen (thor.ticker.forms).
    Två former som båda har börssuffix måste vara lika — 'ABB.ST' är inte 'ABB.HE'."""
    ya, yb = _yf(a), _yf(b)
    if not ya or not yb:
        return False
    if ya == yb:
        return True
    if "." in ya and "." in yb:
        return False
    return bool(_forms(ya) & _forms(yb))


def match_signal(cluster: dict, signals: list) -> Optional[dict]:
    """Arkets rad för skanningens kluster, eller None: först samma ins_id, sedan samma ticker i någon form. En rad
    med ett annat ins_id är ett annat bolag och matchas inte på tickern."""
    cid = _ins_id((cluster or {}).get("ins_id"))
    rows = [s for s in signals or [] if isinstance(s, dict)]
    if cid is not None:
        hit = next((s for s in rows if _ins_id(s.get("ins_id")) == cid), None)
        if hit is not None:
            return hit
    for s in rows:
        sid = _ins_id(s.get("ins_id"))
        if cid is not None and sid is not None and sid != cid:
            continue
        if same_company(s.get("ticker"), (cluster or {}).get("ticker")):
            return s
    return None


def cluster_for(sig: dict, clusters: list, signals: list) -> Optional[dict]:
    """Skanningens kluster för arkets rad — det kluster som match_signal ger just den här raden."""
    return next((c for c in clusters or [] if isinstance(c, dict) and match_signal(c, signals) is sig), None)


def cluster_for_new(ticker: str, ins_id, scan: Optional[dict]) -> Optional[dict]:
    """Skanningens kluster för ett bolag du lägger in för hand (samma matchning som cluster_for: ins_id först, sedan
    tickern i någon form). None utan skanning eller träff. Ren funktion."""
    stub = {"ticker": ticker, "ins_id": ins_id}
    return cluster_for(stub, [c for c in (scan or {}).get("clusters") or [] if isinstance(c, dict)], [stub])


def scan_for_new(ticker: str, identity: Optional[dict], scan: Optional[dict]) -> tuple:
    """(skanningens kluster, identiteten) för ett bolag du lägger in för hand — klustret som cluster_for_new med
    registrets ins_id. En bar ticker ('EXA') läser registret som USA-bolaget (universe.registry.market_of); har
    skanningen, Börsdatas nordiska insynsregister, ett bolag under den tickern med ett annat ins_id gäller
    skanningens bolag: dess ins_id och Börsdatas namn ur klustret (inget id i klustret: ingen identitet), så som
    natten löser en bar ticker (den nordiska noteringen först, sheets_refresh.resolve). Med börssuffix gäller
    registret. Ren funktion."""
    ident = dict(identity or {})
    t = str(ticker or "").strip().upper()
    rid = _ins_id(ident.get("ins_id"))
    cluster = cluster_for_new(t, rid, scan)
    if "." in t or rid is None or (cluster is not None and _ins_id(cluster.get("ins_id")) == rid):
        return cluster, ident
    cluster = cluster or cluster_for_new(t, None, scan)
    if cluster is None:
        return None, ident
    out: dict = {}
    cid, nm = _ins_id(cluster.get("ins_id")), str(cluster.get("name") or "").strip()
    if cid is not None and cid > 0:
        out["ins_id"] = cid
        if nm:
            out["bd_name"] = nm
    return cluster, out


def scan_hint(cluster: Optional[dict]) -> str:
    """Texten under '➕ Ny signal' när skanningen har tickern du skrivit: raden blir skanningens kluster — tal, grind
    och trigger — och det ska synas före klicket. Tom sträng utan kluster. Escapad för st.caption."""
    if not cluster:
        return ""
    t = str(cluster.get("ticker") or "").strip().upper()
    nm = str(cluster.get("name") or "").strip()
    found = str(cluster.get("found") or "").strip()
    head = f"Skanningen har {t}" + (f" ({nm})" if nm else "")
    src = "Auto-skanning" + (f" {found}" if found else "")
    return (f"{head}: Lägg till ger raden skanningens tal, grind och trigger ({src}) — kolla dem på kortet."
            .replace("$", "\\$"))


def clusters_by_row(clusters: list, signals: list) -> dict:
    """{id(rad): kluster} för hela arket i ett svep (första klustret per rad) — samma matchning som cluster_for."""
    out: dict = {}
    for c in clusters or []:
        if isinstance(c, dict):
            hit = match_signal(c, signals)
            if hit is not None:
                out.setdefault(id(hit), c)
    return out


def same_cluster(sig: dict, cluster: dict) -> Optional[bool]:
    """Gäller skanningens kluster raden? True när köpen började senast den dag raden lades in (Upptäckt), False när
    alla köpen är senare — ett nytt kluster. None när något av datumen saknas."""
    found = _date(sig.get("found"))
    first = _date(((cluster or {}).get("auto") or {}).get("first_buy"))
    if found is None or first is None:
        return None
    return first <= found


def _empty(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def rolled_out(sig: dict, cluster: dict) -> bool:
    """Har köp fallit ur skanningens 30-dagarsfönster? Ja när skanningen har färre insiders eller lägre belopp än
    raden — ett kluster som bara växer sänker aldrig något av dem. Jämförs bara när båda talen finns."""
    c = cluster or {}
    for k in ("insiders", "amount"):
        new, cur = _num(c.get(k)), _num((sig or {}).get(k))
        if new is not None and cur is not None and new < cur:
            return True
    return False


def held_back_avg(sig: dict, cluster: dict) -> Optional[float]:
    """Skanningens snittkurs när den inte föreslås för att köp fallit ur fönstret (samma kluster, raden har en annan
    snittkurs) — talet bygger då bara på de senaste köpen. Bara för en text utan Använd; None annars."""
    c = cluster or {}
    avg, cur = _num(c.get("cluster_avg")), _num((sig or {}).get("cluster_avg"))
    if not avg or avg <= 0 or cur is None or abs(cur - avg) <= 1e-9:
        return None
    return avg if same_cluster(sig, c) is True and rolled_out(sig, c) else None


def scan_offers(sig: dict, cluster: dict) -> dict:
    """{fält: värde} ur skanningens kluster för en rad som redan finns i arket. Bara förslag — inget skrivs här.

    Aldrig en nedgradering: fönstret rullar från dagens datum, så ett lägre antal eller belopp är köp som fallit ur
    fönstret, och skanningens 'nej' är inget besked ('efter fall' kräver känd F-score). Antal, belopp och roll
    föreslås därför bara när de är högre, kryssen bara som ja. Ett ifyllt fält ändras bara inom samma kluster
    (same_cluster); ett nytt kluster ger inga förslag, och utan datum fylls bara tomma fält. En annan snittkurs
    föreslås bara när fönstret fortfarande har alla radens köp: har köp fallit ur fönstret (rolled_out) bygger
    snittet bara på de senaste köpen och hålls tillbaka — då fylls bara en tom snittkurs. Grind och trigger
    föreslås aldrig."""
    c = cluster or {}
    same = same_cluster(sig, c)
    if same is False:
        return {}
    out = {}

    def put(field, new, higher) -> None:
        if new is None:
            return
        cur = sig.get(field)
        if _empty(cur) or (same and higher(cur)):
            out[field] = new

    n = _num(c.get("insiders"))
    put("insiders", int(n) if n is not None else None,
        lambda cur: _num(cur) is None or int(n) > _num(cur))
    role = c.get("role") if c.get("role") in ROLES else None
    put("role", role, lambda cur: ROLE_POINTS.get(role, 0) > ROLE_POINTS.get(cur, -1))
    amt = _num(c.get("amount"))
    put("amount", amt, lambda cur: _num(cur) is None or amt > _num(cur))
    avg = _num(c.get("cluster_avg"))
    rolled = rolled_out(sig, c)
    put("cluster_avg", avg if avg and avg > 0 else None,
        lambda cur: not rolled and (_num(cur) is None or abs(_num(cur) - avg) > 1e-9))
    for k in ("aterkommande", "efter_fall"):
        if c.get(k) is True and sig.get(k) is not True:
            out[k] = True
    return {k: out[k] for k in SCAN_FIELDS if k in out}


def scan_suggestions(sig: dict, scan: Optional[dict]) -> dict:
    """{fält: (värde, datum, enhet)} — skanningens förslag för raden (scan_offers på klustret som matchar), som
    underlaget till ChatGPT läser dem. Tomt utan skanning eller kluster. Ren funktion."""
    clusters = [c for c in (scan or {}).get("clusters") or [] if isinstance(c, dict)]
    cl = cluster_for(sig, clusters, [sig]) if isinstance(sig, dict) else None
    if cl is None:
        return {}
    asof = str((scan or {}).get("generated") or "")[:10]
    units = {"insiders": "st", "amount": "tkr", "cluster_avg": str(cl.get("currency") or "")}
    return {k: (v, asof, units.get(k, "")) for k, v in scan_offers(sig, cl).items()}


def _sv(x: float, decimals: int = 0) -> str:
    """Tal på svenska: 1 300 · 0,95."""
    return f"{x:,.{decimals}f}".replace(",", " ").replace(".", ",")


def amount_note(cluster: dict) -> str:
    """Underlaget för beloppet: lokal valuta och kursen skanningen räknade om med (grov fast tabell, så nära
    500 och 1 000 tkr kan poängen hänga på kursen). Tom sträng för SEK eller utan lokalt belopp."""
    c = cluster or {}
    ccy = str(c.get("currency") or "").upper()
    local, amt = _num((c.get("auto") or {}).get("amount_local")), _num(c.get("amount"))
    if not ccy or ccy == "SEK" or not local or amt is None:
        return ""
    return f"{_sv(local)} t{ccy} × kurs {_sv(amt / local, 2)} (grov)"


def _auto_scan(data: dict) -> None:
    auto = _load_auto_scan()
    clusters = [c for c in auto.get("clusters", []) if isinstance(c, dict)]
    ts = str(auto.get("generated") or "")[:16].replace("T", " ")
    title = (f"🤖 Automatisk skanning — {len(clusters)} kluster ≥ 5 p"
             + (f" · {ts}" if ts else ""))
    with st.expander(title, expanded=bool(clusters) and not data.get("signals")):
        st.caption(
            "Börsdatas insynsregister, riktiga köp senaste 30 dagarna, samma "
            "poäng/grind/trigger som arket (insider_scan.py, vardagar 08/12/18). "
            "Grind '— ej körd —' betyder att något kräver dig: 'väg till FCF' och "
            "'strukturellt fallande' är bedömningar, och F-score (Börsdata) kan "
            "saknas för enstaka bolag. 'Ökar innehav > 25 %' sätts aldrig "
            "automatiskt, 'efter fall' bara när F-score är känd. Lägg in klustret "
            "i arket och fyll i resten — finns det redan får du förslag per fält.")
        if auto.get("error"):
            st.warning(f"Senaste skanningen felade: {auto['error']}")
        if not clusters:
            if not auto:
                st.caption("Ingen skanning hittades i Gisten ännu — körs av "
                           "scheduled-scan-workflowen.")
            return
        signals = data.get("signals", [])
        asof = str(auto.get("generated") or "")[:10]
        for row in clusters:
            t = str(row.get("ticker", "")).upper()
            hit = match_signal(row, signals)       # ins_id först, sedan tickern i någon form ('VOLV B' = VOLV-B.ST)
            stat = row.get("status") or "–"
            color = STATUS_COLOR.get(stat, DIM)
            amt = _num(row.get("amount"))
            vs = _num(row.get("vs_cluster"))
            head = (f"{t} · {row.get('score', '–')}/{MAX_SCORE} p · {stat} · "
                    f"{row.get('insiders', '–')} insiders · {row.get('role', '–')} · "
                    f"{amt:,.0f} tkr" if amt is not None else
                    f"{t} · {row.get('score', '–')}/{MAX_SCORE} p · {stat}")
            with st.expander(head, expanded=False):
                c1, c2 = st.columns([3, 1])
                with c1:
                    a = row.get("auto") or {}
                    lines = [f"{_CHECK_ICON.get(c.get('status'), '⚪')} {c.get('label')} — "
                             f"{c.get('detail')}" for c in a.get("gate_checks", [])]
                    st.markdown(
                        f"<div style='color:{color};font-weight:700;'>{row.get('name', '')}"
                        f" · grind {row.get('gate') or '— ej körd —'} · trigger "
                        f"{row.get('trigger') or '—'}</div>"
                        f"<div style='color:{DIM};font-size:0.8rem;'>"
                        f"klustersnitt {_num(row.get('cluster_avg')) or '–'} · kurs "
                        f"{_num(row.get('price_now')) or '–'}"
                        + (f" ({vs:+.1f} % vs kluster)" if vs is not None else "")
                        + f" · stopp {_num(row.get('stop')) or '–'}"
                        + (" · <b>över +30 % — passa</b>" if row.get("chase") else "")
                        + "</div>", unsafe_allow_html=True)
                    if lines:
                        st.markdown("<br>".join(lines), unsafe_allow_html=True)
                    st.caption(f"Trigger: {a.get('trigger_note', '–')} · Efter fall: "
                               f"{a.get('efter_fall_note', '–')} · Återkommande: "
                               f"{'ja' if row.get('aterkommande') else 'nej'}")
                    buys = a.get("buys") or []
                    if buys:
                        st.caption(_buys_text(buys))
                with c2:
                    if hit is not None:
                        other = _yf(hit.get("ticker")) != _yf(t)
                        st.caption("Finns i arket" + (f" som {hit.get('ticker')}" if other else "") + ".")
                    elif st.button("➕ Lägg in i arket", key=f"ins_auto_add_{t}"):
                        data["signals"].append(auto_to_signal(row))
                        _save(data)
                        st.rerun()
                if hit is not None:
                    _scan_offer_rows(data, hit, row, asof)


def _offer(*args, **kw) -> None:
    """Ett förslag med Använd (refresh_ui.offer). Tyst om modulen inte går att läsa."""
    try:
        import refresh_ui
        refresh_ui.offer(*args, **kw)
    except Exception:
        pass


def _scan_offer_rows(data: dict, sig: dict, cluster: dict, asof: str) -> None:
    """Skanningens tal för en rad som redan finns i arket: ett förslag per fält (scan_offers), Använd skriver in
    värdet i raden och rutan — att öppna sidan skriver ingenting, 💾 sparar. Grind och trigger bara som text."""
    if _cluster_offer_rows(data, sig, cluster, asof):
        st.caption("Grind och trigger ur skanningen är bara text — dem väljer du själv i raden.")


def _cluster_offer_rows(data: dict, sig: dict, cluster: dict, asof: str, source: str = "Skanningen",
                        prefix: str = "ins_scan", whose: str = "Skanningens", doubt: str = "") -> bool:
    """Ett förslag per klusterfält (scan_offers) ur skanningen eller nattjobbet (nightly_cluster). False när
    klustret är nytt (köpen började efter Upptäckt) och inga förslag ges. doubt = skälet att hålla förslagen utanför
    'Använd alla tal' (nattjobbets bolag heter något annat än raden — refresh_ui.matched_doubt)."""
    a = cluster.get("auto") or {}
    if same_cluster(sig, cluster) is False:
        st.caption(f"{whose} köp började {a.get('first_buy')}, efter att raden lades in "
                   f"({sig.get('found')}) — ett nytt kluster, inga förslag.".replace("$", "\\$"))
        return False
    offers = scan_offers(sig, cluster)
    sid = sig["id"]
    window = f"köp {a.get('first_buy')} – {a.get('last_buy')}" if a.get("first_buy") else ""
    spec = {   # fält → (etikett, rutans nyckel, cast, enhet, underlag)
        "insiders": ("Antal insiders", f"ins_n_{sid}", int, "",
                     "räknar köparnamn: en person och hens bolag blir två"),
        "role": ("Högsta roll", f"ins_r_{sid}", None, "", ""),
        "amount": ("Belopp", f"ins_a_{sid}", float, "tkr", amount_note(cluster)),
        "aterkommande": ("Återkommande köpare", f"ins_b_{sid}_aterkommande", None, "", ""),
        "cluster_avg": ("Klustrets snittkurs", f"ins_ca_{sid}", float, str(cluster.get("currency") or ""), window),
        "efter_fall": ("Efter fall > 20 %", f"ins_b_{sid}_efter_fall", None, "", str(a.get("efter_fall_note") or "")),
    }
    for field, value in offers.items():
        label, wkey, cast, unit, note = spec[field]
        _offer(sig, field, value, label, key=f"{prefix}_{sid}_{field}", source=source, asof=asof,
               widget_key=wkey, on_apply=lambda: _save(data), cast=cast,
               fmt=_sv if field == "amount" else "{:g}", unit=unit, note=note, bulk="tal", doubt=doubt)
    if not offers:
        st.caption("Inga förslag — arket har samma eller högre tal.")
    held = held_back_avg(sig, cluster)
    if held is not None:
        ccy = str(cluster.get("currency") or "")
        st.caption(f"Klustrets snittkurs i fönstret {held:g}{f' {ccy}' if ccy else ''} — köp har fallit ur "
                   f"fönstret, inget förslag.".replace("$", "\\$"))
    return True


def _buys_text(buys: list, n: int = 8) -> str:
    """Köpen som text: '2026-11-05 Anna (cfo) 1 000 st @ 48.2 · …' — de n senaste."""
    return " · ".join(
        f"{b.get('date')} {b.get('owner')} ({b.get('position') or '–'}) "
        f"{_num(b.get('shares')) or 0:,.0f} st"
        + (f" @ {b.get('price'):g}" if _num(b.get('price')) is not None else "")
        for b in (buys or [])[:n] if isinstance(b, dict))


# ── Nattjobbets kluster för rader som skanningen inte har (automatisering batch 15) ──
# sheets_refresh räknar om klustret för varje rad i arket (fönstret: upptäckt − 30 dagar till i dag), grindens
# checklista, triggern och 'efter fall'. Visas för rader som skanningens blob inte täcker (handskrivna rader, rader
# under skanningens gräns) med samma offer()-förslag som skanningen. Grinden föreslås bara som 'Nej', triggern bara
# som A eller B när raden saknar trigger (en engångshändelse — aldrig en nedgradering). Inga regler ändras.
NIGHT_TRIGGERS = ("A", "B")


def nightly_row(blob: Optional[dict], sig: dict) -> dict:
    """Nattjobbets rad insider:<id> ur sheets_refresh.json, eller {}."""
    s = ((blob or {}).get("rows") or {}).get(f"insider:{(sig or {}).get('id')}")
    return s if isinstance(s, dict) else {}


def nightly_cluster(s: dict) -> Optional[dict]:
    """Nattjobbets kluster i skanningens form, så att scan_offers, amount_note och förslagsraderna läser det.
    None när nattjobbet inte hittade något kluster."""
    s = s or {}
    if _num(s.get("cluster_insiders")) is None:
        return None
    return {"insiders": s.get("cluster_insiders"), "role": s.get("cluster_role"),
            "amount": s.get("cluster_amount_tkr"), "cluster_avg": s.get("cluster_avg"),
            "aterkommande": s.get("cluster_aterkommande") is True, "efter_fall": s.get("efter_fall_auto") is True,
            "currency": s.get("cluster_currency") or "",
            "auto": {"first_buy": s.get("first_buy"), "last_buy": s.get("last_buy"),
                     "amount_local": s.get("cluster_amount_local"),
                     "efter_fall_note": s.get("efter_fall_note") or "", "buys": s.get("cluster_buys") or []}}


def gate_offer(sig: dict, s: dict) -> Optional[str]:
    """'Nej' när nattjobbets grind mäter att något faller och raden inte redan står på Nej, annars None. 'Ja'
    föreslås aldrig — den väljer du själv."""
    if (s or {}).get("gate_auto") == GATE_NO and (sig or {}).get("gate") != GATE_NO:
        return GATE_NO
    return None


def trigger_offer(sig: dict, s: dict) -> Optional[str]:
    """A eller B ur nattjobbet när raden saknar trigger (tom eller Nej). Triggern är en engångshändelse: en satt
    trigger skrivs aldrig över, och Nej föreslås aldrig."""
    t = (s or {}).get("trigger_auto")
    if t in NIGHT_TRIGGERS and ((sig or {}).get("trigger") or "") in ("", "Nej"):
        return t
    return None


def nightly_offers(sig: dict, s: dict) -> dict:
    """{fält: värde} ur nattjobbet: klusterfälten med skanningens regler (scan_offers — aldrig en nedgradering, bara
    inom samma kluster) plus grind ('Nej') och trigger (A/B). Ren funktion; inget skrivs."""
    cl = nightly_cluster(s)
    out = dict(scan_offers(sig, cl)) if cl else {}
    gate, trig = gate_offer(sig, s), trigger_offer(sig, s)
    if gate:
        out["gate"] = gate
    if trig:
        out["trigger"] = trig
    return out


def _refresh_blob() -> dict:
    try:
        import refresh_ui
        return refresh_ui.load_refresh() or {}
    except Exception:
        return {}


def _night_note(blob: dict, sig: dict) -> str:
    """' (matchat: …)' när nattjobbets bolag inte liknar radens namn (refresh_ui.matched_note, redan escapad)."""
    try:
        import refresh_ui
        return refresh_ui.matched_note(blob, "insider", sig)
    except Exception:
        return ""


def _night_doubt(sig: dict, note: str) -> str:
    """Skälet att hålla nattjobbets klusterförslag utanför 'Använd alla tal' när note ('(matchat: …)') inte är tom —
    samma regel som Börsdatas kurs på kortet (refresh_ui.matched_doubt). '' annars, och utan refresh_ui."""
    try:
        import refresh_ui
        return refresh_ui.matched_doubt(sig, note)
    except Exception:                                   # pragma: no cover
        return ""


def _nightly_cluster_rows(data: dict, sig: dict, s: dict, asof: str, note: str = "") -> None:
    """Nattjobbets kluster för en rad som skanningen inte har: fönstret, ett förslag per fält (samma offer() och
    regler som skanningens), köpen och förbehållet. Att rita skriver ingenting."""
    from html import escape
    cl = nightly_cluster(s)
    if cl is None and not s.get("cluster_since"):
        return
    anchor = "upptäckt − 30 dagar till i dag" if _date(sig.get("found")) else "30 dagar till i dag"
    span = f"{s.get('cluster_since')} – {s.get('cluster_until')}"
    if cl is None:
        head = f"🌙 Nattjobbet {asof}: inga riktiga köp i Börsdatas insynsregister {span} ({anchor})."
    else:
        head = (f"🌙 Nattjobbet {asof}: {int(_num(cl['insiders']))} köpare, köp {s.get('first_buy')} – "
                f"{s.get('last_buy')} i fönstret {span} ({anchor})")
    st.markdown(f"<div style='color:{DIM};font-size:0.8rem;padding-top:4px;'>"
                f"{escape(head).replace('$', '&#36;')}{note}</div>", unsafe_allow_html=True)
    if cl is None:
        return
    _cluster_offer_rows(data, sig, cl, asof, source="Nattjobbet", prefix="ins_night", whose="Nattjobbets",
                        doubt=_night_doubt(sig, note))
    buys = _buys_text(s.get("cluster_buys") or [])
    st.caption(("Bara tilldelningsprogram räknas bort — gåvor och interna överföringar kan räknas med. "
                + (f"Kolla köpen: {buys}" if buys else "")).replace("$", "\\$"))


def _nightly_gate_trigger(data: dict, sig: dict, s: dict, asof: str) -> None:
    """Under grind och trigger: 'Nej' som förslag när något mätbart faller, checklistan, och triggern A/B när raden
    saknar trigger. Att rita skriver ingenting; Använd skriver fältet och rutan."""
    from html import escape
    sid = sig["id"]
    gate = gate_offer(sig, s)
    if gate:
        _offer(sig, "gate", gate, "Kvalitetsgrind", key=f"ins_night_{sid}_gate", source="Nattjobbet", asof=asof,
               widget_key=f"ins_g_{sid}", on_apply=lambda: _save(data), note="något mätbart faller")
    checks = [c for c in s.get("gate_checks") or [] if isinstance(c, dict)]
    if checks:
        lines = [f"{_CHECK_ICON.get(c.get('status'), '⚪')} {escape(str(c.get('label') or ''))} — "
                 f"{escape(str(c.get('detail') or ''))}" for c in checks]
        st.markdown(f"<div style='color:{DIM};font-size:0.8rem;'>"
                    + "<br>".join(lines).replace("$", "&#36;") + "</div>", unsafe_allow_html=True)
        st.caption("Grinden mäts med närmevärden: omsättning ≥ 0 räknas som ej fallande, FCF ≤ 0 och tal som saknas "
                   "bedömer du. Nattjobbet föreslår bara 'Nej' — 'Ja' väljer du själv.")
    trig = trigger_offer(sig, s)
    if trig:
        _offer(sig, "trigger", trig, "Teknisk trigger", key=f"ins_night_{sid}_trigger", source="Nattjobbet",
               asof=asof, widget_key=f"ins_t_{sid}", on_apply=lambda: _save(data),
               note=str(s.get("trigger_note") or ""))
    elif s.get("trigger_note") and (sig.get("trigger") or "") in ("", "Nej"):
        st.caption(f"🌙 Trigger i natt: {s.get('trigger_auto') or '—'} — {s.get('trigger_note')}. "
                   f"Bara A eller B föreslås.".replace("$", "\\$"))


def _summary(data: dict) -> None:
    rows = ranked(data.get("signals", []))
    buys = buy_candidates(data.get("signals", []))
    watch = [r for r in rows if r["status"] in (S_WATCH, S_RUN_GATE,
                                                S_WAIT_TRIGGER)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Signaler", len(rows))
    c2.metric("I flödet", len(watch),
              help="Bevakas, väntar på grind eller på teknisk trigger.")
    c3.metric("Köpklara", len(buys),
              help="Poäng ≥ 7, grinden OK, teknisk trigger satt — och inte "
                   "mer än 30 % över klustersnittet.")


CSV_COLUMNS = [
    ("found", "Upptäckt"), ("ticker", "Ticker"), ("name", "Bolag"),
    ("insiders", "Antal insiders 30 dgr"), ("role", "Högsta roll"),
    ("amount", "Belopp tot (tkr)"), ("okar_25", "Ökar innehav > 25 %"),
    ("efter_fall", "Efter fall > 20 %"), ("aterkommande", "Återkommande"),
    ("_score", "Insiderpoäng"), ("cluster_avg", "Klustrets snittkurs"),
    ("gate", "Kvalitetsgrind"), ("trigger", "Teknisk trigger"),
    ("_status", "Status"), ("price_now", "Kurs nu"),
    ("_vs", "Vs kluster %"), ("_stop", "Stopp (−15 %)"),
    ("comment", "Kommentar"),
]


def _export(data: dict) -> None:
    """Beräknade kolumner räknas här — lagringen håller bara inmatningar."""
    rows = []
    for r in ranked(data.get("signals", [])):
        s = r["signal"]
        rows.append({**s, "_score": r["score"], "_status": r["status"],
                     "_vs": None if r["vs_cluster"] is None
                            else round(r["vs_cluster"], 1),
                     "_stop": None if r["stop"] is None else round(r["stop"], 2)})
    csv_export.download_button(rows, CSV_COLUMNS, "insiderbevakaren",
                               key="csv_insider")


def _new_signal(data: dict) -> None:
    with st.expander("➕ Ny signal", expanded=not data.get("signals")):
        c1, c2, c3 = st.columns([1, 2, 1])
        ticker = c1.text_input("Ticker", key="ins_new_ticker")
        name = c2.text_input("Bolag", key="ins_new_name")
        found = c3.text_input("Upptäckt", value=_today(), key="ins_new_found")
        typed = ticker.strip().upper()
        scan = _load_auto_scan() if typed else {}       # bara när du skrivit en ticker; registret läses inte här
        hint = scan_hint(cluster_for_new(typed, None, scan)) if typed else ""
        if hint:
            st.caption(hint)                            # skanningens tal, grind och trigger syns före klicket
        if st.button("Lägg till", key="ins_new_add"):
            if ticker.strip():
                t = ticker.strip().upper()
                # ins_id och Börsdatas namn ur registret, så att nattjobbet tar rätt bolag. Har skanningen bolaget
                # blir raden dess kluster (auto_to_signal) i stället för en nästan tom rad — en bar ticker som
                # skanningen har som nordiskt bolag får skanningens ins_id, inte USA-bolagets (scan_for_new)
                cluster, ident = scan_for_new(t, registry_identity(t, name), scan)
                data["signals"].append(new_row("insider", t, name, found=found.strip() or _today(), cluster=cluster,
                                               uid=_uid(), today=_today(), identity=ident))
                _save(data)
                st.rerun()
            else:
                st.warning("Ticker krävs.")


def _signals(data: dict) -> None:
    rows = ranked(data.get("signals", []))
    rc = _rc()
    if rc:
        # Före den tidiga returen: '➕ Lägg in <TICKER> här' (skanningens kluster när skanningen har bolaget) och
        # '🔄 Hämta nya (N)' — kursen ur Börsdata som förslag (review.card)
        rc.add_here("insider", data, [r["signal"].get("ticker") for r in rows], lambda: _save(data))
        rc.fetch_new("insider", data.get("signals", []))
    if not rows:
        st.caption("Inga signaler ännu. Insynsflödet ligger i Börsdata → "
                   "Holdings.")
        return

    foc = rc.focus("insider", [r["signal"].get("ticker") for r in rows]) if rc else None
    by_row = clusters_by_row([c for c in _load_auto_scan().get("clusters", []) if isinstance(c, dict)],
                             data.get("signals", []))
    blob = _refresh_blob()
    night_asof = str(blob.get("generated") or "")[:10]
    for r in rows:
        sig = r["signal"]
        if rc and not rc.same_ticker(sig.get("ticker"), foc):
            continue
        pts, stat = r["score"], r["status"]
        c = STATUS_COLOR.get(stat, DIM)
        head = (f"{sig.get('ticker','?')}"
                f"  ·  {pts if pts is not None else '–'}/{MAX_SCORE} p"
                f"  ·  {stat or 'ofullständig'}")
        cl = by_row.get(id(sig))
        # nattjobbets kluster bara för rader som skanningen inte har — de andra får skanningens förslag ovan
        night = nightly_row(blob, sig) if cl is None else {}
        with st.expander(head, expanded=bool(foc)), _card_scope(f"ins_{sig['id']}") as scope:
            top = rc.slot() if rc else None
            _identity_note(sig)                         # 'Börsdata: <namn>' när raden fick sitt ins_id ur registret
            scope.anchor()                              # 'Använd alla tal' — ritas sist, här (grind och trigger aldrig)
            _signal_body(data, sig, r, c, n_offers=len(scan_offers(sig, cl)) if cl else 0, night=night,
                         night_asof=night_asof or str(night.get("asof") or ""),
                         night_note=_night_note(blob, sig) if night else "")
            if rc:
                rc.fill(top, "insider", sig)


def _refresh_fscore(sig: dict) -> tuple:
    """(F-score, datum, not) ur nattjobbets rad insider:<id> (sheets_refresh), eller (None, "", ""). not =
    refresh_ui.matched_note, redan HTML-escapad: ' (matchat: …)' när nattjobbets bolag inte liknar radens namn."""
    try:
        import refresh_ui
        blob = refresh_ui.load_refresh()
        sug = refresh_ui.suggestion(blob, "insider", sig, "f_score")
        note = refresh_ui.matched_note(blob, "insider", sig) if sug else ""
    except Exception:
        sug, note = None, ""
    return (sug[0], sug[1], note) if sug else (None, "", "")


def _sell_watch(sig: dict) -> None:
    """Säljregel 3 och 5 uträknade för raden — bara text, ingen regel ändras. Säljregel 3 får matchat-noten när
    nattjobbets F-score kommer från ett bolag vars namn inte liknar radens."""
    from html import escape
    color = {"stop": RED, "warn": AMBER}
    fs, asof, note = _refresh_fscore(sig)
    for text, level in sell_watch(sig, fs, asof):
        extra = note if text.startswith("Säljregel 3") else ""     # noten är redan escapad
        st.markdown(f"<div style='color:{color.get(level, DIM)};font-size:0.8rem;'>{escape(text)}{extra}</div>",
                    unsafe_allow_html=True)


def _signal_body(data: dict, sig: dict, r: dict, color: str, n_offers: int = 0, night: Optional[dict] = None,
                 night_asof: str = "", night_note: str = "") -> None:
    changed = False
    night = night or {}
    if n_offers:
        st.caption(f"🤖 Skanningen har {n_offers} förslag för raden — under Automatisk skanning ovan.")

    st.markdown(f"<b style='color:{TEXT};'>Poängsättning</b> "
                f"<span style='color:{DIM};font-size:0.78rem;'>"
                f"— kluster, roll och belopp måste alla vara ifyllda</span>",
                unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    n_ins = _num(sig.get("insiders"))      # tomt när inget är ifyllt — förr skrevs 0 in vid öppning
    ins = p1.number_input("Antal insiders 30 dgr", min_value=0, step=1,
                          value=int(n_ins) if n_ins is not None else None,
                          key=f"ins_n_{sig['id']}",
                          help=f"{CLUSTER_MIN}+ = 3p · 2 = 2p · ensam = 0p")
    role = p2.selectbox("Högsta roll", list(ROLES),
                        index=ROLES.index(sig.get("role")
                                          if sig.get("role") in ROLES
                                          else ROLE_OTHER),
                        key=f"ins_r_{sig['id']}",
                        help="VD/CFO = 2p · Styrelse = 1p · Övrig = 0p")
    amt = p3.number_input("Belopp totalt (tkr)", min_value=0.0, step=100.0,
                          value=_num(sig.get("amount")),
                          key=f"ins_a_{sig['id']}",
                          help=f"≥ {AMOUNT_HIGH:g} tkr = 2p · "
                               f"≥ {AMOUNT_MID:g} tkr = 1p")
    if (storage.differs(ins, sig.get("insiders"))
            or storage.differs(role, sig.get("role"), ROLES[0])
            or storage.differs(amt, sig.get("amount"))):
        sig["insiders"], sig["role"], sig["amount"] = ins, role, amt
        changed = True

    bcols = st.columns(3)
    for (bkey, blabel, bhelp), col in zip(BOOL_FIELDS, bcols):
        v = col.checkbox(blabel, value=bool(sig.get(bkey)),
                         key=f"ins_b_{sig['id']}_{bkey}", help=bhelp)
        if v != bool(sig.get(bkey)):
            sig[bkey] = v
            changed = True
    if night:
        _nightly_cluster_rows(data, sig, night, night_asof, night_note)

    # Poäng + status
    pts, stat = score(sig), status(sig)
    st.markdown(
        f"<div style='border:1px solid {color}55;background:{color}0d;"
        f"border-radius:8px;padding:10px 14px;margin:10px 0;'>"
        f"<span style='color:{color};font-weight:700;font-size:1.05rem;'>"
        f"{pts if pts is not None else '–'} / {MAX_SCORE}</span>"
        f"<span style='color:{color};font-weight:700;margin-left:12px;'>"
        f"{stat or 'Fyll i kluster, roll och belopp'}</span></div>",
        unsafe_allow_html=True)

    # Grind + trigger
    g1, g2 = st.columns(2)
    gate_opts = [GATE_BLANK, GATE_YES, GATE_NO]
    gate = g1.selectbox("Kvalitetsgrind OK?", gate_opts,
                        index=gate_opts.index(sig.get("gate")
                                              if sig.get("gate") in gate_opts
                                              else GATE_BLANK),
                        format_func=lambda x: x or "— ej körd —",
                        key=f"ins_g_{sig['id']}")
    trig_opts = [""] + list(TRIGGERS)
    trig = g2.selectbox("Teknisk trigger", trig_opts,
                        index=trig_opts.index(sig.get("trigger")
                                              if sig.get("trigger") in trig_opts
                                              else ""),
                        format_func=lambda x: x or "— ingen —",
                        key=f"ins_t_{sig['id']}")
    if (storage.differs(gate, sig.get("gate"), GATE_BLANK)
            or storage.differs(trig, sig.get("trigger"), "")):
        sig["gate"], sig["trigger"] = gate, trig
        changed = True
    if night:
        _nightly_gate_trigger(data, sig, night, night_asof)

    # Kurser
    k1, k2, k3, k4 = st.columns(4)
    avg = k1.number_input("Klustrets snittkurs", min_value=0.0, step=0.5,
                          value=_num(sig.get("cluster_avg")),
                          key=f"ins_ca_{sig['id']}")
    now = k2.number_input("Kurs nu", min_value=0.0, step=0.5,
                          value=_num(sig.get("price_now")),
                          key=f"ins_pn_{sig['id']}")
    _suggest("insider", sig, "price_now", "price", "kurs", f"ins_pn_{sig['id']}",
             lambda: _save(data), with_currency=True)
    if (storage.differs(avg, sig.get("cluster_avg"))
            or storage.differs(now, sig.get("price_now"))):
        sig["cluster_avg"], sig["price_now"] = avg, now
        changed = True

    vs, stop = vs_cluster(sig), stop_price(sig)
    k3.metric("Vs kluster", f"{vs:+.1f} %" if vs is not None else "–",
              help=f"Över +{CHASE_PCT:g} % är edgen förbrukad — passa.")
    k4.metric("Stopp (−15 %)", f"{stop:.2f}" if stop is not None else "–",
              help="Klustersnittet × 0,85. Lägg som order direkt vid köp.")

    if is_chase(sig):
        st.warning(f"Kursen är {vs:+.1f} % mot klustersnittet — över "
                   f"+{CHASE_PCT:g} % är edgen förbrukad. Passa.")
    _sell_watch(sig)

    com = st.text_input("Kommentar", value=sig.get("comment", ""),
                        key=f"ins_c_{sig['id']}")
    if com != sig.get("comment", ""):
        sig["comment"] = com
        changed = True

    _chatgpt(data, sig)
    if confirm_delete("Ta bort signalen", key=f"ins_del_{sig['id']}"):
        data["signals"] = [s for s in data["signals"] if s["id"] != sig["id"]]
        _save(data)
        st.rerun()

    if changed:
        _save(data)


def _criteria() -> None:
    with st.expander("📋 Kriterier — grind, triggers och säljregler",
                     expanded=False):
        st.markdown(f"<b style='color:{TEXT};'>Kvalitetsgrinden</b> "
                    f"<span style='color:{DIM};font-size:0.78rem;'>"
                    f"— alla ska vara uppfyllda för 'Ja'</span>",
                    unsafe_allow_html=True)
        st.markdown("".join(
            f"<div style='color:{DIM};font-size:0.82rem;padding:2px 0 2px 16px;'>"
            f"· {c}</div>" for c in GATE_CRITERIA), unsafe_allow_html=True)

        st.markdown(f"<div style='height:10px;'></div>"
                    f"<b style='color:{TEXT};'>Teknisk trigger</b>",
                    unsafe_allow_html=True)
        for label, what, where in TRIGGER_CRITERIA:
            st.markdown(
                f"<div style='color:{TEXT};font-size:0.82rem;padding:3px 0;'>"
                f"<b>{label}</b> — {what} "
                f"<span style='color:{DIM};'>({where})</span></div>",
                unsafe_allow_html=True)
        st.markdown(
            f"<div style='color:{AMBER};font-size:0.8rem;padding:6px 0;'>"
            f"Passa-regel: kurs mer än {CHASE_PCT:g} % över klustrets "
            f"snittkurs = edgen förbrukad.</div>", unsafe_allow_html=True)

        st.markdown(f"<div style='height:10px;'></div>"
                    f"<b style='color:{TEXT};'>Säljregler</b> "
                    f"<span style='color:{DIM};font-size:0.78rem;'>"
                    f"— först inträffad gäller</span>", unsafe_allow_html=True)
        for label, what, where in SELL_RULES:
            st.markdown(
                f"<div style='color:{TEXT};font-size:0.82rem;padding:3px 0;'>"
                f"<b>{label}</b> — {what} "
                f"<span style='color:{DIM};'>({where})</span></div>",
                unsafe_allow_html=True)
