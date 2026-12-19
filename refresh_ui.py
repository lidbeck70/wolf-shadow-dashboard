"""
refresh_ui.py — "🤖 Börsdata: 123,4 · Använd" bredvid ett arkfält.

Läser sheets_refresh.json (sheets_refresh.py i GitHub Actions) och visar
jobbets färska tal som FÖRSLAG. Knappen skriver in värdet i raden och i
widgetens session-state via on_click-callback (det enda tillfället då
Streamlit tillåter att en instansierad widgets state ändras) — inget
skrivs annars, och 💾 Spara sköter persistensen som vanligt.

offer() är samma knapp för förslag av vilken typ som helst (heltal, text, val,
kryss) ur andra källor än bloben — t.ex. Insider-skanningen. offer_fields() är
samma knapp för tal som bara gäller tillsammans (Royalty C:s GEO-par).

'Hämta nu' (fetch_live, fetch_button): en rad hämtad på ditt klick läggs i
sessionen under radens nyckel ('producers:<id>', 'tiggre:<id>',
'confidence:<TICKER>') och current_blob() lägger den över nattens blob — så
läser kortets förslag den först. Bara i sessionen: inget skrivs till Gisten
eller repot, och raden i arket ändras bara med Använd (💾 sparar).

fetch_company: EN hämtning för bolaget läggs i sessionen under alla dess rader
(Rick Rule, Royalty C, Poängmodellen, Tiggre, Durrett/Wolf Asymmetry) — bara
rader med samma ins_id, eller utan ins_id och på samma notering. Raden under
knappen säger vilka ark det gällde och vilka som hoppades över.
"""
from __future__ import annotations

import html
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Callable, NamedTuple, Optional

import streamlit as st

DIM = "#8a8578"

# Bolagsformer och ord som inte skiljer bolag åt: "Boliden AB" liknar "Boliden", men "Gold" gör inte
# "Gold Fields" till "Gold Resource".
_LEGAL = frozenset("ab publ asa as oyj abp a s inc corp corporation co company ltd limited plc sa se nv ag "
                   "the group holding holdings class ser series".split())
_GENERIC = frozenset("gold silver mining mines minerals metals resources royalty royalties energy energi "
                     "international global capital".split())
NAME_RATIO_MIN = 0.8        # teckenlikhet mellan de hopskrivna namnen som räknas som samma namn


_NORDIC = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE"})     # NFKD delar inte ø/æ ('Møller' = 'Moller')


def _name_parts(name) -> list:
    s = unicodedata.normalize("NFKD", str(name or "").translate(_NORDIC))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return [t for t in re.split(r"[^a-z0-9]+", s) if t]


def _name_tokens(name) -> list:
    return [t for t in _name_parts(name) if len(t) > 1 and t not in _LEGAL]


def name_resembles(own, bd_name) -> bool:
    """Liknar radens eget namn Börsdatas? Bolagsformer, accenter och skiljetecken räknas inte ('Var Energi' =
    'Vår Energi ASA'); ett namn som ryms i det andra ('Kinross' i 'Kinross Gold') räcker, liksom ett
    gemensamt ord som inte är branschord ('Gold', 'Mining'). True när något av namnen saknas — inget att jämföra."""
    a, b = _name_tokens(own), _name_tokens(bd_name)
    if not a or not b:
        return True
    ja, jb = "".join(a), "".join(b)
    if ja in jb or jb in ja:
        return True
    if {t for t in a if len(t) >= 3 and t not in _GENERIC} & {t for t in b if len(t) >= 3 and t not in _GENERIC}:
        return True
    return SequenceMatcher(None, ja, jb).ratio() >= NAME_RATIO_MIN


def matched_note(blob: dict, sheet: str, row: dict, row_id=None) -> str:
    """' (matchat: Genovis AB)' när sifferuppdateringens bolag inte liknar radens eget namn, eller raden saknar
    namn — så syns det när en manuell rad fått fel bolag. Tom sträng annars, och utan Börsdatas namn."""
    s = ((blob or {}).get("rows") or {}).get(f"{sheet}:{row_id or (row or {}).get('id')}") or {}
    bd = str(s.get("bd_name") or s.get("yahoo_name") or "").strip()      # Yahoo-reservens namn för 'Hämta nu'
    if not bd:
        return ""
    own = str((row or {}).get("name") or "").strip()
    if _name_tokens(own):
        if name_resembles(own, bd):
            return ""
    elif own:
        # bara enbokstavsdelar ('H&M', 'B&O'): bokstäverna mot Börsdata-namnets initialer ('H&M B' → hmb,
        # 'Bang & Olufsen' → bo) — inte var som helst i namnet, då vore 'B&O' samma bolag som Boliden
        ca = "".join(t for t in _name_parts(own) if t not in _LEGAL)
        ib = "".join(t[0] for t in _name_parts(bd) if t not in _LEGAL)
        if ca and (ib.startswith(ca) or (len(ib) >= 2 and ca.startswith(ib))):
            return ""
    return f" (matchat: {html.escape(bd).replace('$', '&#36;')})"


def _registry_member(ticker):
    """Universum-registrets medlem för tickern (marknadens fil ur Gisten, sedan i sessionen — samma uppslag som
    Thor, thor.ui.universe_member). None utan register (ingen Gist) eller okänd ticker."""
    try:
        from thor.ui import universe_member
        return universe_member(st, ticker)
    except Exception:
        return None


def registry_identity(ticker, name: str = "", member=None) -> dict:
    """Fälten en rad du lägger in för hand får ur universum-registret: ins_id och Börsdatas namn (bd_name) när
    registret har bolaget från Börsdata, och namnet när du lämnat det tomt. Anropas bara på ditt klick. Tom dict
    utan register eller utan träff — då blir raden som förut."""
    if member is None:
        member = _registry_member(ticker)
    if member is None:
        return {}
    out: dict = {}
    nm = str(getattr(member, "name", "") or "").strip()
    raw = getattr(member, "ins_id", None)
    try:
        iid = None if isinstance(raw, bool) else int(raw)
    except (TypeError, ValueError):
        iid = None
    if iid is not None and iid > 0:
        out["ins_id"] = iid                       # så att nattjobbet hämtar just det bolaget
        if nm:
            out["bd_name"] = nm
    if nm and not str(name or "").strip():
        out["name"] = nm
    return out


def identity_note(row: dict) -> str:
    """'Börsdata: <namn>' för en rad som fått sitt ins_id ur registret — så syns en fel matchning. Med en varning
    när namnet du skrev inte liknar Börsdatas. Tom sträng utan bd_name. Escapad för st.caption (två '$' blir
    annars matematik)."""
    bd = str((row or {}).get("bd_name") or "").strip()
    if not bd:
        return ""
    own = str((row or {}).get("name") or "").strip()
    note = f"Börsdata: {bd}"
    if own and not name_resembles(own, bd):
        note += f" — liknar inte '{own}'. Kontrollera tickern."
    return note.replace("$", "\\$")


@st.cache_data(ttl=600, show_spinner=False)
def load_refresh() -> dict:
    try:
        from gist_storage import load_blob
        d = load_blob("sheets_refresh.json", None)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


# ── 'Hämta nu': raden du hämtat, bara i sessionen ───────────────────────────
LIVE_KEY = "rf_live_rows"          # session: {'producers:<id>': rad} — aldrig till Gisten eller repot
MSG_KEY = "rf_live_msg"            # session: {'producers:<id>': varför senaste 'Hämta nu' inte gav någon rad}
REACH_KEY = "rf_live_reach"        # session: {'producers:<id>': vilka ark senaste 'Hämta nu' på kortet nådde}
_COMMODITY_FIELDS = ("commodity_price", "commodity_unit", "commodity_asof", "commodity_ticker")
# Fält som bara nattjobbet bygger (Royalty C:s EV/EBITDA-median ur KPI-historiken): en hämtad rad utan dem döljer
# inte nattens värde
_NIGHT_ONLY = ("ev_ebitda_median",)
FETCH_HELP = ("Hämtar bolagets tal nu, utan att vänta på nattens körning: Börsdata först, Yahoo om Börsdata inte "
              "känner tickern. Varje klick drar Börsdata-kvot. Utan ins_id kan fel bolag matchas — kontrollera "
              "namnet som visas. Bolagets kort i dina andra ark får samma tal som förslag. Talen blir förslag med "
              "Använd; inget sparas förrän du trycker 💾.")


def _session_dict(key: str) -> dict:
    try:
        v = st.session_state.get(key)
    except Exception:
        return {}
    return v if isinstance(v, dict) else {}


def live_rows() -> dict:
    """{radnyckel: rad} som hämtats med 'Hämta nu' i sessionen. Tom utan sådana (eller utan session)."""
    return _session_dict(LIVE_KEY)


def _set_msg(ref: str, text: str) -> None:
    """Varför 'Hämta nu' inte gav någon rad, under radens nyckel (inte knappens) — så att en rad som kommer in på
    annat sätt ('Hämta EV nu') tar bort ett gammalt 'hittade inget'. Tom text tar bort; skriver bara vid ändring."""
    msgs = _session_dict(MSG_KEY)
    if text:
        st.session_state[MSG_KEY] = {**msgs, ref: text}
    elif ref in msgs:
        st.session_state[MSG_KEY] = {k: v for k, v in msgs.items() if k != ref}


def _live_applies(night: Optional[dict], live: Optional[dict]) -> bool:
    """Går den hämtade raden före nattens? Ja, utom när nattens rad är nyare (en körning efter hämtningen, i en session
    som stått öppen) — datumen jämförs som text (ÅÅÅÅ-MM-DD). Saknar någon av dem datum gäller hämtningen."""
    n, f = str((night or {}).get("asof") or "")[:10], str((live or {}).get("asof") or "")[:10]
    return not (n and f and n > f)


def is_live(ref: str) -> bool:
    """Läser kortet raden '<ark>:<id>' ur en hämtning i sessionen (och inte ur nattens blob)?"""
    live = live_rows().get(ref)
    if live is None:
        return False
    try:
        night = ((load_refresh() or {}).get("rows") or {}).get(ref)
    except Exception:
        night = None
    return _live_applies(night, live)


def put_live(ref: str, row: dict) -> None:
    """Lägg en hämtad rad i sessionen under radens nyckel. Ersätter en tidigare hämtning av samma rad och tar bort
    ett gammalt 'hittade inget' för raden — och en gammal rad om vilka ark en tidigare hämtning nådde (en senare
    'Hämta EV nu' på kortet nådde bara kortet)."""
    rows = dict(live_rows())
    rows[ref] = dict(row)
    st.session_state[LIVE_KEY] = rows
    _set_msg(ref, "")
    reach = _session_dict(REACH_KEY)
    if ref in reach:
        st.session_state[REACH_KEY] = {k: v for k, v in reach.items() if k != ref}


def _same_company(night: dict, live: dict) -> bool:
    """Gäller nattens rad och den hämtade samma bolag? Nej när båda har ins_id och de skiljer sig, eller — utan
    ins_id på båda — när båda har en ticker och de skiljer sig (kortets ticker har bytts sedan natten)."""
    a, b = _int_id(night.get("ins_id")), _int_id(live.get("ins_id"))
    if a is not None and b is not None:
        return a == b
    x, y = (str(r.get("ticker") or "").strip().upper() for r in (night, live))
    return not (x and y and x != y)


def _kept_night(s: dict, field: str) -> bool:
    """Är fältet nattens tal under en hämtad rad (with_live bar med det, med nattens datum i <fält>_asof)?"""
    return field in _NIGHT_ONLY and f"{field}_asof" in (s or {})


def with_live(blob, live: Optional[dict]):
    """Nattens blob med de hämtade raderna ovanpå: en hämtad rad ersätter nattens rad för samma nyckel — utom när
    nattens rad är nyare (en körning efter hämtningen, i en session som stått öppen). Nattens råvarupris
    (commodity_*) följer med när hämtningen inte fick något eget — det har sitt eget datum och gäller bara medan
    kortets råvara är densamma (commodity_prices.night_fits). Likaså fälten bara natten bygger (_NIGHT_ONLY: Royalty
    C:s EV/EBITDA-median) när den hämtade raden saknar dem och gäller samma bolag (_same_company) — med nattens
    datum i <fält>_asof, så att förslaget visar nattens datum och inte '(hämtat nu)'. Bloben som den är utan hämtade
    rader."""
    if not live:
        return blob
    night = (blob or {}).get("rows") or {}
    rows = dict(night)
    for ref, r in live.items():
        n = night.get(ref) or {}
        if not _live_applies(n, r):
            continue                                    # natten har kört sedan du hämtade
        merged = dict(r)
        if merged.get("commodity_price") is None and n.get("commodity_price") is not None:
            merged.update({k: n[k] for k in _COMMODITY_FIELDS if k in n})
        for k in _NIGHT_ONLY:
            if merged.get(k) is None and n.get(k) is not None and _same_company(n, r):
                merged[k] = n[k]
                merged[f"{k}_asof"] = str(n.get("asof") or "")[:10]     # nattens tal, nattens datum
        rows[ref] = merged
    return {**(blob or {}), "rows": rows}


def current_blob():
    """Sifferuppdateringens blob som kortens förslag läser: raderna du hämtat nu (live_rows) före nattens (load_refresh)."""
    return with_live(load_refresh(), live_rows())


def source_name(s: Optional[dict]) -> str:
    """Var radens tal kommer ifrån: 'Börsdata', eller 'Yahoo (FNV.TO)' för Yahoo-reservens rad — suffixsökningen kan
    träffa fel bolag, så symbolen den använde står med."""
    s = s or {}
    if str(s.get("source") or "") == "yfinance" and s.get("yahoo"):
        return f"Yahoo ({s['yahoo']})"
    return "Börsdata"


def fetched_line(s: Optional[dict], row: Optional[dict]) -> str:
    """Raden under 'Hämta nu': varifrån talen kom, datum och vilket bolag som matchades — alltid med namnet, eftersom
    en rad utan ins_id kan få fel bolag. Varning när namnet inte liknar radens, när raden saknar ins_id och när
    kursvalutan saknas i växelkurstabellen (då inga omräknade MUSD-tal). Oescapad text; tom sträng utan rad."""
    if not isinstance(s, dict):
        return ""
    row = row or {}
    asof = str(s.get("asof") or "")[:10]
    yahoo = source_name(s) != "Börsdata"
    name = str((s.get("yahoo_name") if yahoo else s.get("bd_name")) or "").strip()
    sym = "" if yahoo else str(s.get("bd_ticker") or "").strip()
    who = (name + (f" ({sym})" if sym else "")) if name else sym
    px = s.get("price")
    seen = (f"kurs {px:,.4g}{' ' + str(s.get('currency')) if s.get('currency') else ''}"
            if isinstance(px, (int, float)) and not isinstance(px, bool) else "")
    txt = (f"🤖 Hämtat nu ur {source_name(s)}{' ' + asof if asof else ''}: "
           + (f"{who}{', ' + seen if seen else ''}." if who else
              f"svaret har inget bolagsnamn{' (' + seen + ')' if seen else ''} — kontrollera att det är rätt bolag."))
    own = str(row.get("name") or "").strip()
    if name and own and not name_resembles(own, name):
        txt += f" Liknar inte '{own}' — kontrollera tickern."
    if yahoo:
        txt += " Yahoo provar tickern med börssuffix och kan träffa fel bolag."
    elif row.get("ins_id") in (None, ""):
        txt += " Raden saknar ins_id — matchat på tickern."
    ccy = str(s.get("currency") or "").strip().upper()
    try:
        from sheets_refresh import FX_TO_USD
        unknown = bool(ccy) and ccy not in FX_TO_USD
    except Exception:                                   # pragma: no cover
        unknown = False
    if unknown:
        txt += f" Kursen står i {ccy}, som saknas i växelkurstabellen — inga omräknade MUSD-tal."
    return txt


_AUTH_KEY = re.compile(r"(authKey=)[^&\s'\")]+", re.IGNORECASE)
_HTTP_HINT = {401: "nyckeln avvisades", 403: "nyckeln avvisades", 429: "för många anrop"}


def bd_error(exc) -> str:
    """Börsdatas fel som kort text utan API-nyckeln — requests-felens text har hela adressen, med authKey i frågan.
    HTTP-fel: 'HTTP 401 (nyckeln avvisades)'; nätet: 'nätverksfel'; 'timeout'. Annat: felets text med authKey=***."""
    try:
        import requests
        if isinstance(exc, requests.exceptions.HTTPError):
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if code is None:                            # felet utan svar: statuskoden står först i texten
                m = re.match(r"\s*(\d{3})\b", str(exc))
                code = int(m.group(1)) if m else None
            hint = _HTTP_HINT.get(code)
            return (f"HTTP {code}" if code else "HTTP-fel") + (f" ({hint})" if hint else "")
        if isinstance(exc, requests.exceptions.Timeout):
            return "timeout"
        if isinstance(exc, requests.exceptions.ConnectionError):
            return "nätverksfel"
    except ImportError:                                 # pragma: no cover
        pass
    return _AUTH_KEY.sub(r"\1***", str(exc))


def _global_list_answered(api) -> None:
    """Kastar när Börsdatas globala lista inte svarade. Tickeruppslaget (sheets_refresh.resolve_global) läser den
    genom get_global_instruments_list, som sväljer felet och ger [] — så en timeout, 5xx, 401, 429 eller nätet blev
    'känner inte' och Yahoo på bara tickern, fast NYSE-, TSX- och ASX-tickrar bara finns i den listan. Anropas bara
    när inget hittades: en nordisk ticker laddar inte ner listan. Efter en lyckad hämtning svarar klientens diskcache
    (ingen extra kvot). 400 (ingen global licens, cachad som {}) och 403 ger 'känner inte' och Yahoo som förut."""
    raw_get = getattr(api, "_get", None)
    if not callable(raw_get) or not callable(getattr(api, "get_global_instruments_list", None)):
        return
    try:
        raw_get("/instruments/global")
    except Exception as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) != 403:
            raise


def borsdata_row(ticker: str, ins_id=None, api=None) -> tuple:
    """Börsdatas rad för tickern (sheets_refresh.fetch_row) och om Börsdata svarade: (rad | None, fel). fel =
    'Börsdata svarade inte: …' (bd_error, utan nyckeln) när klienten, instrumentlistan, raden eller — när inget
    hittades — den globala listan kastade; tom sträng när Börsdata svarade, med eller utan rad. Bara (None, '') betyder
    att Börsdata inte känner tickern — då, och bara då, får en Yahoo-reserv provas."""
    import sheets_refresh as sr
    try:
        if api is None:
            from borsdata_api import BorsdataAPI
            api = BorsdataAPI()
        # Instrumentlistan först: utan ins_id sväljer tickeruppslaget (sheets_refresh.resolve) felet och svarar 'känner
        # inte', så en saknad nyckel, 401, 429 eller nätet gav Yahoo på bara tickern. fetch_row läser listan ändå, och
        # klienten cachar den — ingen extra kvot.
        instruments = getattr(api, "get_instruments", None)
        if callable(instruments):
            instruments()
        got = sr.fetch_row(api, ticker, ins_id)
        if got is None:
            _global_list_answered(api)
    except Exception as exc:
        return None, f"Börsdata svarade inte: {bd_error(exc)}"
    return got, ""


def fetch_live(sheet: str, row: dict, row_id=None, commodity: Optional[str] = None, api=None, info_getter=None,
               yahoo: bool = True) -> tuple:
    """'Hämta nu' för en arkrad: samma rad som nattjobbet bygger (sheets_refresh.fetch_row, Börsdata) — eller Yahoo-
    reservens (asymmetry/fetch.yahoo_row) när Börsdata inte känner tickern och yahoo=True — i nattens form för arket
    (sheets_refresh.as_sheet_row), med dagens terminspris för commodity (kortets råvara; commodity_prices.spot).
    Raden läggs i sessionen (put_live) och ingenting skrivs i arket. Svarar Börsdata inte (kvoten, nätet) provas inte
    Yahoo: den söker på bara tickern och kan träffa ett annat bolag, så nattens rad och en tidigare hämtning står
    kvar. (rad | None, varför Börsdata inte gav någon — tom när den gjorde det)."""
    import sheets_refresh as sr
    t = str((row or {}).get("ticker") or "").strip().upper()
    if not t:
        return None, "Raden saknar ticker."
    got, err = borsdata_row(t, (row or {}).get("ins_id"), api)
    if err:
        return None, err
    why = "" if got is not None else f"Börsdata känner inte {t}."
    if got is None and yahoo:
        try:
            from asymmetry import fetch as af
            got = af.yahoo_row(t, info_getter)
        except Exception:
            got = None
        if got is None:
            return None, why + f" Yahoo har inte heller {t} — vänta på nattens körning eller skriv talen själv."
    if got is None:
        return None, why
    out = sr.as_sheet_row(got, sheet)
    if commodity:
        try:
            import commodity_prices
            sp = commodity_prices.spot(commodity)
        except Exception:
            sp = None
        if sp:
            out.update(commodity_price=sp["price"], commodity_unit=sp["unit"], commodity_asof=sp["asof"],
                       commodity_ticker=sp.get("ticker"))
    put_live(f"{sheet}:{row_id or row.get('id')}", out)
    return out, why


def _fetch_click(sheet: str, row: dict, row_id, commodity: Optional[str]) -> None:
    """on_click för 'Hämta nu': raden in i sessionen (put_live tar då bort ett gammalt meddelande) och, när inget
    hittades, varför (visas under knappen)."""
    got, why = fetch_live(sheet, row, row_id=row_id, commodity=commodity)
    if got is None:
        _set_msg(f"{sheet}:{row_id or row.get('id')}", why)


# ── En hämtning, förslag i alla ark bolaget finns i ─────────────────────────
# Arken (review.catalog) som en hämtning når. Insider är inte med: kortet läser bara kursen ur överlagringen, och
# klustret, grinden och triggern läser nattens blob.
REACH_SHEETS = ("rule", "royalty", "sprott", "durrett", "tiggre", "confidence")
# Lagren de arken bor i, med den gamla Gist-filen som sidorna själva laddar dem med (producers/scoring/tiggre._load)
_REACH_STORES = (("producers", "producers_data.json"), ("scoring", "scoring_data.json"),
                 ("tiggre", "tiggre_data.json"), ("confidence", None))


class Fetched(NamedTuple):
    """Svaret från fetch_company."""
    row: Optional[dict]          # fetch_row:s rad (Börsdata) eller Yahoo-reservens; None när inget hämtades
    why: str                     # varför Börsdata inte gav någon rad (som fetch_live) — tom när den gjorde det
    rows: dict                   # {radnyckel: raden i arkets form} som lades i sessionen
    applied: list                # refs som fick raden
    skipped: list                # [(ref, skäl)] — rader som kanske är bolaget men inte fick raden
    unread: tuple = ()           # arken vars lager inte gick att läsa i sessionen — där letade hämtningen inte


def _int_id(v) -> Optional[int]:
    """ins_id som heltal, eller None (saknas, tomt, kryss eller inte ett tal) — som sheets_refresh.resolve."""
    if v is None or v == "" or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _sheet_label(key: str) -> str:
    """Arkets namn i raden under knappen. Durrett 10-steg och Wolf Asymmetry delar raden (confidence:<TICKER>)."""
    from review import catalog as cat
    if key == "confidence":
        return f"{cat.SHEETS['confidence'].label} och {cat.SHEETS['asymmetry'].label}"
    return cat.SHEETS[key].label


def _ref(key: str, row) -> Optional[dict]:
    """Arkradens ref i sifferuppdateringens form (sheets_refresh.collect_rows) med arkets namn: {sheet, bucket, key,
    ticker, ins_id, row, label}. Durrett/Wolf Asymmetry-raden har tickern som id. None utan ticker eller id."""
    from review import catalog as cat
    s = cat.SHEETS[key]
    r = row if isinstance(row, dict) else {}
    t = str(r.get("ticker") or "").strip().upper()
    rid = (r.get("id") or t) if key in cat.CONFIDENCE_SHEETS else r.get("id")
    if not t or not rid:
        return None
    return {"sheet": s.refresh, "bucket": s.bucket, "key": f"{s.refresh}:{rid}", "ticker": t,
            "ins_id": r.get("ins_id"), "row": r, "label": _sheet_label(key)}


def _reach_stores() -> dict:
    """Lagren arken bor i, ur sessionen — ett lager som inte lästs i sessionen läses nu, som sidan själv läser det
    (storage.session_load). Anropas bara på klicket. None för ett lager som inte gick att läsa."""
    import copy

    import review_link
    import storage
    from confidence import store as cs
    out: dict = {}
    for name, legacy in _REACH_STORES:
        default = cs.default() if name == cs.STORE else copy.deepcopy(review_link.STORE_DEFAULTS[name])
        try:
            out[name] = storage.session_load(name, default, legacy_file=legacy)
        except Exception:
            out[name] = None
    return out


def _sheet_rows(key: str, stores: dict) -> list:
    """Arkets rader i lagret (Durrett/Wolf Asymmetry: bolagen, med tickern som id). Tom lista vid fel."""
    from review import catalog as cat
    s = cat.SHEETS[key]
    data = (stores or {}).get(s.store)
    if not isinstance(data, dict):
        return []
    rows = data.get(s.bucket)
    if isinstance(rows, dict):
        return [dict(v, id=k) for k, v in rows.items() if isinstance(v, dict)]
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def company_refs(sheet: str, row: dict, stores: Optional[dict] = None) -> list:
    """Bolagets rader i arken en hämtning når (REACH_SHEETS): kortets egen rad först (sheet = arkets nyckel i
    review.catalog: 'rule', 'royalty', 'sprott', 'durrett', 'tiggre', 'confidence'), sedan raderna i arken som KAN vara
    samma bolag — samma ins_id, samma ticker eller samma arkformer (importer.same_company). Vilka som får raden avgör
    fetch_company (samma ins_id, eller samma notering). stores = {lagernamn: data}; utan läses lagren ur sessionen
    (bara på klicket). Bara läsning. Tom lista när kortets rad saknar ticker."""
    try:
        own = _ref(sheet, row)
    except Exception:
        return []
    if own is None:
        return []
    out = [own]
    try:
        from review import importer as im
        if stores is None:
            stores = _reach_stores()
        t, oid = own["ticker"], _int_id(own["ins_id"])
        for key in REACH_SHEETS:
            for r in _sheet_rows(key, stores):
                ref = _ref(key, r)
                if ref is None or ref["key"] == own["key"]:
                    continue
                rid = _int_id(ref["ins_id"])
                if (oid is not None and rid == oid) or ref["ticker"] == t or im.same_company(ref["ticker"], t):
                    out.append(ref)
    except Exception:                                   # ett trasigt lager får aldrig fälla kortets egen hämtning
        return [own]
    return out


def registry_map() -> Optional[dict]:
    """Registrets tickerkarta (chatgpt_ui.registry_sheet_map — bara ur ett helt läst register), eller None."""
    try:
        from review import chatgpt_ui
        return chatgpt_ui.registry_sheet_map()
    except Exception:
        return None


def _why_not(ref: dict, t: str, iid: Optional[int], smap: Callable, bd_id: Optional[Callable] = None) -> str:
    """Tom sträng när raden får den hämtade raden, annars varför inte. Med ins_id: bara samma id som hämtningens. Utan:
    samma ticker, eller samma notering (review.routing.same_listing — med registrets karta, smap() läser den först
    när den behövs). bd_id = när hämtningen följde kortets ins_id: tickern → Börsdatas id (sheets_refresh.resolve,
    som natten löser raden) — en rad utan ins_id får då talen bara om dess ticker leder till samma bolag."""
    rid = _int_id(ref.get("ins_id"))
    if rid is not None:
        if iid is not None and rid == iid:
            return ""
        if iid is None:
            return f"raden har Börsdata-id {rid}, men talen kom inte ur Börsdata"
        return f"raden pekar på ins_id {rid}, hämtningen på {iid} — ett annat bolag"
    rt_ = str(ref.get("ticker") or "").strip().upper()
    same = rt_ == t
    if not same:
        try:
            from review import routing
            same = routing.same_listing(rt_, t, smap())
        except Exception:
            same = False
    if not same:
        return f"raden står på '{rt_}', som kan vara ett annat bolag"
    if bd_id is not None:
        other = bd_id(rt_)
        if other != iid:
            return ("raden saknar ins_id, och " + (f"'{rt_}' är ins_id {other} i Börsdata" if other is not None else
                                                   f"Börsdata hittar inte '{rt_}'")
                    + f" — hämtningen följde kortets ins_id {iid}")
    return ""


def _unread_sheets() -> tuple:
    """Arken vars lager inte gick att läsa i sessionen (storage.load_failed): där kunde hämtningen inte leta efter
    bolaget. Läser bara sessionen."""
    try:
        import storage
        from review import catalog as cat
        failed = {name for name, _legacy in _REACH_STORES if storage.load_failed(name)}
        return tuple(dict.fromkeys(_sheet_label(k) for k in REACH_SHEETS if cat.SHEETS[k].store in failed))
    except Exception:
        return ()


def _spot_fields(name: str) -> dict:
    """Dagens terminspris för råvaran som radens commodity_*-fält (commodity_prices.spot), eller tom dict."""
    try:
        import commodity_prices
        sp = commodity_prices.spot(name)
    except Exception:
        sp = None
    if not sp:
        return {}
    return {"commodity_price": sp["price"], "commodity_unit": sp["unit"], "commodity_asof": sp["asof"],
            "commodity_ticker": sp.get("ticker")}


def fetch_company(ticker: str, ins_id, refs, api=None, info_getter=None, yahoo: bool = True,
                  sheet_map=None) -> Fetched:
    """'Hämta nu' för ett bolag i alla ark det finns i: EN Börsdata-hämtning (borsdata_row) — eller Yahoo-reservens rad
    när Börsdata svarade men inte känner tickern, samma regel som fetch_live — och raden i nattens form för varje ark
    (sheets_refresh.as_sheet_row) i sessionen (put_live) under de refs som är samma bolag: samma ins_id som
    hämtningen, eller utan ins_id och samma notering (review.routing.same_listing). En rad som pekar på ett annat
    ins_id hoppas över och står i skipped. Följde hämtningen kortets ins_id får en rad utan ins_id talen bara när
    dess ticker leder till samma bolag i Börsdata (sheets_refresh.resolve, som natten). Royalty C-raderna får nattens
    EV/EBITDA-median (sheets_refresh.ev_ebitda_median, ett anrop); rader med råvara (sheets_refresh.commodity_name)
    dagens terminspris för sin egen råvara (ett anrop per termin). Ingenting skrivs i arken.

    refs = lista (company_refs) eller en funktion som ger den — anropas först efter en lyckad hämtning, så att ett
    Börsdata-fel inte läser några lager; då står arken vars lager inte gick att läsa i unread. sheet_map =
    registrets karta, eller en funktion som ger den (läses bara när en rad utan ins_id står på en annan form än
    tickern)."""
    import sheets_refresh as sr
    t = str(ticker or "").strip().upper()
    if not t:
        return Fetched(None, "Raden saknar ticker.", {}, [], [])
    if api is None:
        try:
            from borsdata_api import BorsdataAPI
            api = BorsdataAPI()
        except Exception as exc:
            return Fetched(None, f"Börsdata svarade inte: {bd_error(exc)}", {}, [], [])
    got, err = borsdata_row(t, ins_id, api)
    if err:
        return Fetched(None, err, {}, [], [])
    why = "" if got is not None else f"Börsdata känner inte {t}."
    if got is None and yahoo:
        try:
            from asymmetry import fetch as af
            got = af.yahoo_row(t, info_getter)
        except Exception:
            got = None
        if got is None:
            return Fetched(None, why + f" Yahoo har inte heller {t} — vänta på nattens körning eller skriv talen "
                                       "själv.", {}, [], [])
    if got is None:
        return Fetched(None, why, {}, [], [])
    try:
        found = list((refs() if callable(refs) else refs) or [])
    except Exception:
        found = []
    unread = _unread_sheets() if callable(refs) else ()
    iid = _int_id(got.get("ins_id"))
    box: list = []

    def smap():
        if not box:
            try:
                box.append(sheet_map() if callable(sheet_map) else sheet_map)
            except Exception:
                box.append(None)
        return box[0]

    resolved: dict = {}

    def bd_id(form: str) -> Optional[int]:
        """Börsdatas id för en ticker utan ins_id, som natten löser den — instrumentlistan är redan laddad."""
        if form not in resolved:
            try:
                resolved[form] = _int_id(sr.resolve(api, form))
            except Exception:
                resolved[form] = None
        return resolved[form]

    pinned = iid is not None and _int_id(ins_id) is not None      # hämtningen följde kortets ins_id
    applied, skipped, rows = [], [], {}
    median: list = []                                   # Royalty-medianen, hämtad en gång
    spots: dict = {}
    for ref in found:
        no = _why_not(ref, t, iid, smap, bd_id if pinned else None)
        if no:
            skipped.append((ref, no))
            continue
        out = sr.as_sheet_row(got, ref["sheet"])
        out["ticker"] = ref["ticker"]                   # som nattens rad: radens egen form
        if (ref["sheet"], ref["bucket"]) == ("producers", "royalty") and iid is not None:
            if not median:
                median.append(sr.ev_ebitda_median(api, iid))
            out["ev_ebitda_median"] = median[0]
        name = sr.commodity_name(ref)
        if name:
            try:                                        # 'Guld' och Durretts 'guld' delar terminen GC=F
                import commodity_prices
                fut = commodity_prices.ticker_for(name) or name
            except Exception:
                fut = name
            if fut not in spots:
                spots[fut] = _spot_fields(name)
            out.update(spots[fut])
        put_live(ref["key"], out)
        rows[ref["key"]] = out
        applied.append(ref)
    return Fetched(got, why, rows, applied, skipped, unread)


def own_row(f: Fetched, own: str, sheet: str, commodity: Optional[str] = None) -> Optional[dict]:
    """Kortets egen rad ur hämtningen. Kom den inte med bland refs (katalogen eller lagren gick inte att läsa) läggs
    den ändå i sessionen, som fetch_live hade lagt den: hämtningen i arkets form med dagens terminspris för
    commodity — så får kortet alltid sina tal. None när inget hämtades eller raden hoppades över."""
    if f.row is None or any(r.get("key") == own for r, _no in f.skipped):
        return None
    if own in f.rows:
        return f.rows[own]
    import sheets_refresh as sr
    out = sr.as_sheet_row(f.row, sheet)
    if commodity:
        out.update(_spot_fields(commodity))
    put_live(own, out)
    return out


def reach_text(f: Fetched, own: str) -> str:
    """'Hämtat för 3 ark: Rick Rule, Royalty C, Tiggre-arket.' när fler ark än kortets eget fick raden, varje ark
    som hoppades över med skälet och arken vars lager inte gick att läsa. Tom sträng när bara kortets rad berördes."""
    labels = list(dict.fromkeys(r["label"] for r in f.applied))
    parts = []
    if any(r["key"] != own for r in f.applied):
        parts.append(f"Hämtat för {len(labels)} ark: {', '.join(labels)}.")
    for ref, no in f.skipped:
        parts.append(f"Hoppade över {ref['label']}: {no}.")
    if f.unread:
        parts.append(f"Kunde inte läsa {', '.join(f.unread)} — inte kontrollerat.")
    return " ".join(parts)


def set_reach(own: str, f: Fetched) -> None:
    """Kortets rad om vilka ark hämtningen nådde (reach_text) under radens nyckel. De andra radernas gamla rader tas
    bort — de har nu en hämtning från ett annat kort."""
    others = {r["key"] for r in f.applied if r["key"] != own}
    reach = {k: v for k, v in _session_dict(REACH_KEY).items() if k not in others and k != own}
    text = reach_text(f, own)
    if text:
        reach[own] = text
    if reach != _session_dict(REACH_KEY):
        st.session_state[REACH_KEY] = reach


def reach_note(ref: str) -> str:
    """Raden om vilka ark senaste 'Hämta nu' på kortet nådde, eller tom sträng."""
    return str(_session_dict(REACH_KEY).get(ref) or "")


def _company_click(sheet: str, row: dict, row_id, refs, commodity: Optional[str] = None) -> None:
    """on_click för 'Hämta nu' med refs: en hämtning för bolaget (fetch_company) till kortets rad och bolagets rader i
    de andra arken. Kortets egen rad får talen även när refs inte gick att läsa (own_row, som fetch_live med
    commodity). Under knappen: vilka ark det gällde, eller varför inget hittades."""
    own = f"{sheet}:{row_id or row.get('id')}"
    f = fetch_company((row or {}).get("ticker"), (row or {}).get("ins_id"), refs, sheet_map=registry_map)
    if f.row is None:
        _set_msg(own, f.why)
        return
    if own_row(f, own, sheet, commodity) is None:       # bara om kortets egen rad hoppades över
        _set_msg(own, ("Talen lades inte på den här raden. " + reach_text(f, own)).strip())
    set_reach(own, f)


def fetch_button(sheet: str, row: dict, key: str, row_id=None, commodity: Optional[str] = None,
                 container=None, refs=None) -> None:
    """'Hämta nu' med raden om vad som hämtades (fetched_line) eller varför inget hittades. Att rita hämtar ingenting —
    bara klicket (on_click), och det skriver bara sessionens överlagring, aldrig raden i arket. container = där
    knappen ritas (Tiggre: under Börsvärde; raden står då under kolumnerna); utan den står knapp och rad bredvid
    varandra. refs = bolagets rader i arken (company_refs, eller en funktion som ger dem — läses på klicket): då går
    hämtningen till alla (fetch_company) och raden säger vilka ark det gällde. Utan refs: bara kortets rad, som
    förut."""
    if container is None:
        container, note = st.columns([1, 3], vertical_alignment="center")
    else:
        note = st
    if refs is None:
        on_click, args = _fetch_click, (sheet, row, row_id, commodity)
    else:
        on_click, args = _company_click, (sheet, row, row_id, refs, commodity)
    container.button("Hämta nu", key=key, on_click=on_click, args=args, help=FETCH_HELP)
    ref = f"{sheet}:{row_id or row.get('id')}"
    msg = _session_dict(MSG_KEY).get(ref)
    text = msg or (fetched_line(live_rows().get(ref), row) if is_live(ref) else "")
    if text and not msg and reach_note(ref):
        text += " " + reach_note(ref)
    if text:
        note.caption(text.replace("$", "\\$"))


def suggestion(blob: dict, sheet: str, row: dict, source_field: str,
               row_id=None, unit_field: Optional[str] = None):
    """(värde, asof, valuta/enhet) ur bloben för raden, eller None.

    row_id när raden som skrivs är en underdict (Lukacs FV ligger i
    row["fv"]) — nyckeln är fortfarande arkets rad. unit_field pekar på ett
    enhetsfält i bloben (commodity_unit) i stället för valutan. Nattens tal
    under en hämtad rad (with_live: Royalty C:s median) har nattens datum."""
    s = ((blob or {}).get("rows") or {}).get(f"{sheet}:{row_id or row.get('id')}")
    if not s or s.get(source_field) is None:
        return None
    try:
        unit = s.get(unit_field) if unit_field else s.get("currency")
        asof = s.get(f"{source_field}_asof") if _kept_night(s, source_field) else s.get("asof")
        return float(s[source_field]), str(asof or "")[:10], unit or ""
    except (TypeError, ValueError):
        return None


def _apply(row: dict, field: str, value, widget_key: Optional[str],
           on_apply: Optional[Callable]) -> None:
    row[field] = value
    if widget_key:
        st.session_state[widget_key] = value
    if on_apply:
        on_apply()


def _shown(value, fmt="{:g}") -> str:
    """Förslagets värde som text: kryss som ja/nej, tal med fmt (formatsträng eller funktion), text som den står."""
    if isinstance(value, bool):
        return "ja" if value else "nej"
    if isinstance(value, (int, float)):
        return fmt(value) if callable(fmt) else fmt.format(value)
    return str(value)


def _same(cur, value) -> bool:
    """Har fältet redan förslagets värde? Kryss som kryss, tal som tal, text utan blanksteg i kanterna."""
    if isinstance(value, bool):
        return bool(cur) == value
    if isinstance(value, (int, float)):
        try:
            return cur is not None and cur != "" and abs(float(cur) - float(value)) < 1e-6
        except (TypeError, ValueError):
            return False
    return str(cur if cur is not None else "").strip() == str(value).strip()


def offer(row: dict, field: str, value, label: str, key: str, source: str = "Börsdata", asof: str = "",
          widget_key: Optional[str] = None, on_apply: Optional[Callable] = None, cast: Optional[Callable] = None,
          fmt="{:g}", unit: str = "", note: str = "", text: str = "") -> bool:
    """Ett förslag av vilken typ som helst (tal, text, val, kryss): '🤖 <källa> <datum>: <etikett> <värde> · Använd'.
    Använd skriver fältet i raden och widgetens state via on_click (_apply, samma mekanik som suggest) — inget annat
    skrivs, och att rita förslaget skriver ingenting. cast=int för heltalsrutor (Streamlit tar inte ett flyttal i en
    heltalsruta). Ritas inte när fältet redan har värdet. note = kort tillägg efter värdet (underlaget). text = färdig
    rad i stället för källa/etikett/värde ('Förslag: Olja (BERSERK-listan)'). key gör knappen unik. True när
    förslaget ritades."""
    if value is None:
        return False
    if cast is not None:
        try:
            value = cast(value)
        except (TypeError, ValueError):
            return False
    if _same(row.get(field), value):
        return False
    when = f" {asof}" if asof else ""
    text = text or (f"🤖 {source}{when}: {label} {_shown(value, fmt)}" + (f" {unit}" if unit else "")
                    + (f" — {note}" if note else ""))
    _offer_line(text, key, _apply, (row, field, value, widget_key, on_apply))
    return True


def _offer_line(text: str, key: str, on_click: Callable, args: tuple) -> None:
    """Förslagsraden: texten (escapad — två '$' blir annars matematik) och Använd med on_click."""
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.markdown(f"<span style='color:{DIM};font-size:0.78rem;'>{html.escape(text).replace('$', '&#36;')}</span>",
                unsafe_allow_html=True)
    c2.button("Använd", key=f"rf_offer_{key}", on_click=on_click, args=args)


def _apply_fields(row: dict, values: dict, widget_keys: dict, on_apply: Optional[Callable]) -> None:
    """on_click för offer_fields: alla fälten och deras rutor (_apply), sedan on_apply en gång."""
    for field, value in values.items():
        _apply(row, field, value, widget_keys.get(field), None)
    if on_apply:
        on_apply()


def _same_rel(cur, value) -> bool:
    """Samma tal, relativt — så att små tal (GEO per aktie 0,00004) inte räknas som lika för att de ligger nära noll."""
    try:
        c, v = float(cur), float(value)
    except (TypeError, ValueError):
        return False
    return abs(c - v) <= 1e-9 * max(abs(c), abs(v))


def offer_fields(row: dict, values: dict, text: str, key: str, widget_keys: Optional[dict] = None,
                 on_apply: Optional[Callable] = None) -> bool:
    """Tal som bara gäller tillsammans (GEO per aktie nu och för tre år sedan) med EN Använd. text = hela raden,
    med talen bakom förslaget. Använd skriver alla fälten i raden och deras rutor (widget_keys: fält → nyckel) via
    on_click, som offer — att rita skriver ingenting. Ritas inte när något värde saknas, eller när alla fälten
    redan har sina värden. True när förslaget ritades."""
    if not values or any(v is None for v in values.values()):
        return False
    if all(_same_rel(row.get(f), v) for f, v in values.items()):
        return False
    _offer_line(text, key, _apply_fields, (row, dict(values), dict(widget_keys or {}), on_apply))
    return True


NO_COMMODITY = "—"


def _pick_commodity(row: dict, widget_key: str, on_apply: Optional[Callable]) -> None:
    """on_change för råvaruväljaren: ditt val in i raden innan sidan ritas om — då får nästa ruta nyckeln för det nya
    värdet direkt, och ett andra byte på samma kort går inte förlorat."""
    row["commodity"] = str(st.session_state.get(widget_key) or "")
    if on_apply:
        on_apply()


def commodity_choice(row: dict, names, key: str, on_apply: Optional[Callable] = None, container=None) -> bool:
    """Råvaran på ett arkkort (Rick Rule, Poängmodellen): väljaren ('—' = ingen) och under den förslaget
    'Förslag: Olja (BERSERK-listan) · Använd' (thor.ticker.commodity_hint — listorna och Börsdata-branschen, aldrig
    arket självt). Att rita skriver ingenting: bara ditt byte i rutan (on_change) eller Använd skriver råvaran.
    Rutans nyckel bär det sparade värdet, så en råvara som byts på annat håll (Använd, import) ger en ny ruta i
    stället för att den gamla skriver tillbaka sitt val. Inget förslag när svaret är osäkert — då en rad om varför,
    när råvaran är tom. True när rutan visar något annat än raden (skrivs då in här)."""
    import zlib
    names = [n for n in (names or ()) if n]
    cur = str(row.get("commodity") or "").strip()
    opts = [""] + names + ([cur] if cur and cur not in names else [])
    wk = f"{key}_{format(zlib.crc32(cur.encode('utf-8')), '08x')}"
    picked = (container or st).selectbox(
        "Råvara", opts, index=opts.index(cur), format_func=lambda v: v or NO_COMMODITY, key=wk,
        on_change=_pick_commodity, args=(row, wk, on_apply),
        help="Styr nattens råvarupris och enhetskontrollen. — = ingen vald.")
    changed = picked != cur
    if changed:
        row["commodity"] = picked
    try:
        from thor import ticker as tk
        name, why = tk.commodity_hint(row.get("ticker"), row.get("branch_id"), names)
    except Exception:
        name, why = None, ""
    if name:
        offer(row, "commodity", name, "råvara", key=key, on_apply=on_apply, text=f"Förslag: {name} ({why})")
    elif why and not row.get("commodity"):
        st.caption(f"Inget förslag på råvara: {why} — välj själv.".replace("$", "\\$"))
    return changed


def suggest(sheet: str, row: dict, field: str, source_field: str, label: str,
            widget_key: Optional[str] = None, on_apply: Optional[Callable] = None,
            fmt: str = "{:g}", with_currency: bool = False, row_id=None,
            unit_field: Optional[str] = None, lo: Optional[float] = None) -> None:
    """Rita förslaget om det finns och skiljer sig från fältets värde. lo = fältets golv: ett förslag under det
    (Börsdatas negativa EV/EBITDA vid negativt EBITDA) erbjuds inte — rutan skulle inte kunna visa det. En rad
    hämtad nu (current_blob) går före nattens och märks '(hämtat nu)'; Yahoo-reservens med symbolen."""
    blob = current_blob()
    sug = suggestion(blob, sheet, row, source_field, row_id=row_id,
                     unit_field=unit_field)
    if sug is None or (lo is not None and sug[0] < lo):
        return
    val, asof, ccy = sug
    with_currency = with_currency or bool(unit_field)
    cur = row.get(field)
    try:
        if cur is not None and abs(float(cur) - val) < 1e-6:
            return
    except (TypeError, ValueError):
        pass
    unit = f" {ccy}" if with_currency and ccy else ""
    ref = f"{sheet}:{row_id or row.get('id')}"
    srow = ((blob or {}).get("rows") or {}).get(ref)
    kept = _kept_night(srow, source_field)          # nattens tal under en hämtad rad: nattens källa, inte 'nu'
    src = "Börsdata" if kept else html.escape(source_name(srow))
    now = " (hämtat nu)" if is_live(ref) and not kept else ""
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"<span style='color:{DIM};font-size:0.78rem;'>🤖 {src} {asof}{now}: "
                f"{label} {fmt.format(val)}{unit}{matched_note(blob, sheet, row, row_id)}</span>",
                unsafe_allow_html=True)
    c2.button("Använd", key=f"rf_{sheet}_{row_id or row.get('id')}_{field}",
              on_click=_apply, args=(row, field, val, widget_key, on_apply))
