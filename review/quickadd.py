"""
review/quickadd.py — bolaget i fokus in i arket där det saknas, på ett tryck (Arken våg 1, PR 5b).

  place(ark, ticker, lager)      finns bolaget i arket? HERE (raden står där), MAYBE (en rad KAN vara bolaget men
                                 registrets tickerkarta kunde inte avgöra — då läggs inget in) eller MISSING. Exakt
                                 ticker först, sedan samma notering (review.routing) — aldrig en andra rad när en bar
                                 eller suffixad form redan står i arket
  add(ark, lager, ticker, …)     raden in i arkets lager i sessionen: samma rad som arkets formulär och Håven bygger
                                 (review.newrow) med registrets identitet (ins_id, bd_name, namnet). Royalty C får
                                 Håvens nivå 2 (ägarens beslut — kvittot säger det, nivån ändras på kortet), Insider
                                 skanningens kluster när skanningen har bolaget, 🧭 Durrett den Typ du valde
  render(ark, lager, tickrar, save, …)   '➕ Lägg in <TICKER> här' (qf_add_<ark>) när ett bolag står i fokus men saknas
                                 i arket — även i tomma ark och ark med ett bolag (anropas före arkets tidiga retur).
                                 Klicket lägger in raden, hämtar talen som förslag (refresh_ui.fetch_one;
                                 asymmetry/fetch.fetch_to_session för 🧭 Durrett) och behåller fokus. På 🧭 Durrett
                                 öppnar klicket en rad med Typ — ingen standard skrivs
  set_receipt / kvittot          vad tillägget gjorde, en gång, i arket raden hamnade i (även när Thor lade in den)

Inget skrivs när arket öppnas: bara ägarens klick lägger in, i sessionen — 💾 sparar. Råvaran gissas inte (tom, kortet
föreslår den med Använd).
"""

from __future__ import annotations

from typing import Callable, Optional

import streamlit as st

HERE, MAYBE, MISSING = "here", "maybe", "missing"
CATALOG = {"durrett10": "confidence"}       # fokusväljarens arknamn → katalogens (review.catalog) — övriga heter lika
RECEIPT = "qf_added"                        # session: {katalogens ark: kvittot} — visas en gång i arket
TYP_OPEN = "qf_typ_open"                    # session: {sheet, ticker} — 🧭 Durretts Typ-rad är öppen
COMMODITY_SHEETS = ("rule", "sprott", "durrett")     # arken med råvaruväljare på kortet (refresh_ui.commodity_choice)


def level_note() -> str:
    """'Nivå 2 (standard) — ändra på kortet.' — Håvens nivå (producers.HAVEN_LEVEL), sagd rakt ut."""
    import producers
    return f"Nivå {producers.HAVEN_LEVEL} (standard) — ändra på kortet."


def _upper(ticker) -> str:
    return str(ticker or "").strip().upper()


def _on(row, fallback: str) -> str:
    """Tickern raden står på (Durretts bolag: nyckeln när raden saknar ticker)."""
    if isinstance(row, dict):
        return _upper(row.get("ticker")) or fallback
    return fallback


def _registry_map():
    try:
        import refresh_ui
        return refresh_ui.registry_map()
    except Exception:
        return None


def _maybe(sheet: str, t: str, stores: dict) -> str:
    """En rad som KAN vara bolaget utan registrets karta: arkformerna ('BOL' för BOL.ST, 'BOL.ST' för 'BOL')."""
    from review import routing as rt
    row = rt.live_row(sheet, t, stores, None)
    if row is not None:
        return _on(row, t)
    hit = rt.unsure_company(t, [sheet], stores, None)
    return hit[1] if hit else ""


def _other_listing(a: str, b: str) -> bool:
    """'EXB' och EXB.TO: samma kortnamn men en annan notering i panelen (en ticker utan börssuffix är amerikansk) —
    thor.dossier räknar raden som 'elsewhere'."""
    from thor import dossier as td
    return any(y in td.forms(x) and y not in td.sheet_forms(x) for x, y in ((a, b), (b, a)))


def _away(sheet: str, t: str, stores: dict) -> str:
    """En rad på bolagets kortnamn som panelen räknar som en annan notering ('EXB' när EXB.TO läggs in, eller
    tvärtom) — kan vara samma bolag, så ingen andra rad läggs in härifrån."""
    from review import routing as rt
    try:
        tickers = rt._tickers_in(sheet, stores)
    except Exception:
        return ""
    return next((_upper(x) for x in tickers if _upper(x) and _other_listing(t, _upper(x))), "")


def place(sheet: str, ticker, stores: dict, sheet_map=None) -> tuple:
    """(HERE | MAYBE | MISSING, tickern raden står på). sheet = katalogens ark, stores = {lagernamn: data}. Exakt
    samma ticker eller samma notering (routing.find_company) → HERE. En rad på en annan arkform ('BOL' / 'BOL.ST',
    'TEL' / 'TEL.OL') avgörs med registrets karta (läses först då — sheet_map ersätter den i test); utan karta MAYBE.
    En rad på kortnamnet som panelen räknar som en annan notering ('EXB' för EXB.TO) → MAYBE. Bara läsning."""
    from review import routing as rt
    t = _upper(ticker)
    if not t:
        return HERE, ""
    sure = rt.find_company(t, [sheet], stores, None)
    if sure:
        return HERE, sure[1]
    maybe = _maybe(sheet, t, stores)
    if not maybe:
        away = _away(sheet, t, stores)
        return (MAYBE, away) if away else (MISSING, "")
    smap = sheet_map if sheet_map is not None else _registry_map()
    if not smap:
        return MAYBE, maybe
    hit = rt.find_company(t, [sheet], stores, smap)
    if hit:
        return HERE, hit[1]
    from universe import registry as ur
    row = rt.live_row(sheet, ur.nordic_form(t, smap), stores, smap)
    return (HERE, _on(row, t)) if row is not None else (MISSING, "")


def maybe_text(ticker, on: str, label: str = "arket") -> str:
    """Varför ingen ny rad erbjuds när en rad kanske är bolaget. Escapad för st.caption."""
    t, o = _upper(ticker), _upper(on)
    if _other_listing(t, o):
        text = (f"{t}: raden '{o}' i {label} kan vara samma bolag — panelen räknar en ticker utan börssuffix som "
                f"amerikansk, så de är olika noteringar tills du säger annat. Därför läggs ingen ny rad in härifrån: "
                f"är det samma bolag, skriv om raden; är det ett annat, lägg in det med ➕-formuläret.")
    else:
        text = (f"{t}: raden '{o}' i {label} kan vara samma bolag, och registrets tickerkarta kunde inte läsas — "
                f"därför läggs ingen ny rad in härifrån. Är det ett annat bolag: lägg in det med ➕-formuläret.")
    return text.replace("$", "\\$")


def build(sheet: str, ticker, name: str = "", typ: Optional[tuple] = None) -> tuple:
    """(raden, registrets identitet) — som arkets formulär och Håven: rule/sprott/durrett med tom råvara, royalty med
    Håvens nivå (producers.HAVEN_LEVEL), tiggre med arkets standard, insider med skanningens kluster när skanningen
    har bolaget (insider.scan_for_new), confidence (🧭 Durrett) med typ = (stage, maturity) ur arkets _TYPE_PRESET —
    saknas typen blir det ValueError (review.newrow), aldrig CompanyInputs standard. Läser registret (och skanningen)
    — anropas bara på klicket."""
    from review.newrow import new_row, registry_identity
    t = _upper(ticker)
    ident = registry_identity(t, name)
    if sheet == "royalty":
        import producers
        return new_row("royalty", t, name, level=producers.HAVEN_LEVEL, identity=ident), ident
    if sheet == "insider":
        import insider
        cluster, ident = insider.scan_for_new(t, ident, insider._load_auto_scan())
        return new_row("insider", t, name, cluster=cluster, identity=ident), ident
    if sheet == "confidence":
        stage, maturity = typ if typ else (None, None)
        return new_row("confidence", t, name, commodity="", stage=stage, maturity=maturity, identity=ident), ident
    return new_row(sheet, t, name, identity=ident), ident


def put(sheet: str, data: dict, row) -> None:
    """Raden in i arkets lager (sessionens objekt): platta ark i sin lista, 🧭 Durrett i companies."""
    from review import catalog as cat
    if sheet in cat.CONFIDENCE_SHEETS:
        from confidence import store as cs
        cs.put(data, row)
        return
    data.setdefault(cat.SHEETS[sheet].bucket, []).append(row)


def added_text(sheet: str, row, ident: Optional[dict], typ_label: str = "") -> str:
    """Kvittot: var raden ligger, nivå/Typ, registrets Börsdata-id och namn (med varningen när namnet inte liknar),
    råvaran som ett val på kortet och skanningens kluster. Escapad för st.success/st.caption."""
    from review import catalog as cat
    d = row.as_dict() if hasattr(row, "as_dict") else dict(row or {})
    parts = [f"{_upper(d.get('ticker'))} ligger i {cat.SHEETS[sheet].label} (i sessionen — 💾 sparar)."]
    if sheet == "royalty":
        parts.append(level_note())
    if typ_label:
        parts.append(f"Typ: {typ_label} (ditt val).")
    iid = (ident or {}).get("ins_id")
    if iid:
        try:
            import refresh_ui
            src = refresh_ui.identity_note({"bd_name": (ident or {}).get("bd_name"), "name": d.get("name")})
        except Exception:
            src = ""
        parts.append(f"Ur registret: Börsdata-id {iid}" + (f" · {src}" if src else "") + ".")
    if sheet in COMMODITY_SHEETS:
        parts.append("Råvaran väljer du på kortet (förslaget har Använd).")
    elif sheet in cat.CONFIDENCE_SHEETS:
        parts.append("Råvaran väljer du under 🐺 Wolf Asymmetry → Ark → Identitet och strategi.")
    if sheet == "insider" and str(d.get("comment") or "").startswith("Auto-skanning"):
        parts.append("Raden har skanningens tal, grind och trigger — kolla dem på kortet.")
    return " ".join(parts)                              # bara identity_note kan bära '$' — den escapar själv


def add(sheet: str, data: dict, ticker, name: str = "", typ: Optional[tuple] = None, typ_label: str = "") -> tuple:
    """Bolaget in i arkets lager (build + put) — (raden, kvittot). Anroparen skriver lagret i sessionen (arkets
    _save); 💾 sparar."""
    row, ident = build(sheet, ticker, name, typ)
    put(sheet, data, row)
    return row, added_text(sheet, row, ident, typ_label)


def set_receipt(sheet: str, text: str) -> None:
    """Kvittot för arket (katalogens namn) — visas en gång när arket ritas (render)."""
    cur = st.session_state.get(RECEIPT)
    st.session_state[RECEIPT] = {**(cur if isinstance(cur, dict) else {}), sheet: str(text or "")}


def _pop_receipt(sheet: str) -> str:
    cur = st.session_state.get(RECEIPT)
    if not isinstance(cur, dict) or sheet not in cur:
        return ""
    st.session_state[RECEIPT] = {k: v for k, v in cur.items() if k != sheet}
    return str(cur[sheet] or "")


def fetch_text(sheet: str, row) -> str:
    """Talen för den nya raden som förslag (refresh_ui.fetch_one — samma som kortets Hämta nu; 🧭 Durrett:
    asymmetry/fetch.fetch_to_session) och vad det blev. Utan Börsdata-nyckel hämtas inget."""
    import refresh_ui
    if not refresh_ui.borsdata_key():
        return "Inga tal hämtade: ingen Börsdata-nyckel."
    t = _upper(row.ticker if hasattr(row, "ticker") else (row or {}).get("ticker"))
    try:
        with st.spinner(f"Hämtar {t} …"):
            if sheet == "confidence":
                from asymmetry import fetch
                ok, msg = fetch.fetch_to_session(row)
                return msg if ok else f"Inga tal hämtade: {msg}"
            f = refresh_ui.fetch_one(sheet, row)
    except Exception as exc:                            # hämtningen är en hjälp — raden ligger kvar ändå
        return f"Inga tal hämtade: {refresh_ui.bd_error(exc)}"
    if f.row is None:
        return f"Inga tal hämtade: {f.why}"
    return ((f"{f.why} " if f.why else "") + f"Talen hämtade ur {refresh_ui.source_name(f.row)} — förslag med "
            f"Använd på kortet.")


def _added(sheet: str, data: dict, ticker: str, save: Callable, typ: Optional[tuple] = None,
           typ_label: str = "") -> None:
    """Klicket: raden in (add), lagret i sessionen (save), talen som förslag, kvittot — och en omkörning med fokus
    kvar, så kortet öppnas."""
    row, text = add(sheet, data, ticker, typ=typ, typ_label=typ_label)
    save()
    set_receipt(sheet, (text + " " + fetch_text(sheet, row).replace("$", "\\$")).strip())
    st.rerun()


def _open_typ(sheet: str, ticker: str) -> None:
    """on_click: Typ-raden öppnas, tom — förra bolagets val följer inte med."""
    st.session_state[TYP_OPEN] = {"sheet": sheet, "ticker": ticker}
    st.session_state.pop(f"qf_type_{sheet}", None)


def _close_typ() -> None:
    st.session_state.pop(TYP_OPEN, None)


def _typ_row(sheet: str, data: dict, ticker: str, save: Callable, presets: dict) -> None:
    """🧭 Durrett: '➕ Lägg in X här' öppnar en rad med Typ (arkets _TYPE_PRESET, ingen förvald) — Lägg in först när
    du valt. Typen styr vilka fält och kriterier arket visar, så den gissas aldrig."""
    if st.session_state.get(TYP_OPEN) != {"sheet": sheet, "ticker": ticker}:
        st.button(f"➕ Lägg in {ticker} här", key=f"qf_add_{sheet}", on_click=_open_typ, args=(sheet, ticker))
        st.caption("Typ (producent, utvecklare …) väljer du efter trycket — ingen standard. Talen hämtas direkt som "
                   "förslag; inget sparas förrän 💾.")
        return
    c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    typ = c1.selectbox(f"Typ för {ticker}", list(presets), index=None, placeholder="Välj typ", key=f"qf_type_{sheet}")
    go = c2.button("Lägg in", key=f"qf_go_{sheet}", disabled=typ is None, width="stretch")
    c3.button("Avbryt", key=f"qf_cancel_{sheet}", on_click=_close_typ, width="stretch")
    st.caption("Typen styr vilka fält och kriterier arket visar — välj den själv. Råvaran är tom tills du väljer.")
    if go and typ in presets:
        _close_typ()
        _added(CATALOG.get(sheet, sheet), data, ticker, save, typ=tuple(presets[typ]), typ_label=str(typ))


def _hint(sheet: str) -> str:
    out = "Namn och Börsdata-id ur registret, talen hämtas direkt som förslag — inget sparas förrän 💾."
    return (level_note() + " " + out) if sheet == "royalty" else out


def render(sheet: str, data: dict, tickers, save: Callable, presets: Optional[dict] = None) -> None:
    """Kvittot efter ett tillägg (en gång) och '➕ Lägg in <TICKER> här' när ett bolag står i fokus och saknas i
    arket. sheet = fokusväljarens arknamn ('rule', 'royalty', 'sprott', 'durrett', 'tiggre', 'insider',
    'durrett10'), data = arkets lager i sessionen, tickers = arkets tickrar, save() = arkets _save (sessionen),
    presets = 🧭 Durretts Typ → (stage, maturity). Att rita skriver ingenting."""
    from review import catalog as cat
    from review import focus as fc
    cat_sheet = CATALOG.get(sheet, sheet)
    done = _pop_receipt(cat_sheet)
    if done:
        st.success(done)
    foc = fc.focus_ticker()
    if not foc or not isinstance(data, dict):
        return
    if fc.pick(list(tickers or ()), foc, fc.focus_forms()) is not None:
        return                                          # bolaget står i arket — fokusväljaren visar det
    store = cat.SHEETS[cat_sheet].store
    try:
        import storage
        err = storage.load_failed(store)
    except Exception:                                   # pragma: no cover
        err = None
    if err:
        st.caption(f"{cat.SHEETS[cat_sheet].label} kunde inte läsas i den här sessionen ({err}) — ladda om sidan "
                   f"innan {foc} läggs in här.".replace("$", "\\$"))
        return
    state, on = place(cat_sheet, foc, {store: data})
    if state == HERE:
        return
    if state == MAYBE:
        st.caption(maybe_text(foc, on))
        return
    with st.container(key=f"qf_row_{sheet}"):
        if cat_sheet in cat.CONFIDENCE_SHEETS:
            _typ_row(sheet, data, foc, save, presets or {})
            return
        if st.button(f"➕ Lägg in {foc} här", key=f"qf_add_{sheet}"):
            _added(cat_sheet, data, foc, save)
        st.caption(_hint(cat_sheet))


__all__ = ["HERE", "MAYBE", "MISSING", "level_note", "place", "build", "put", "add", "added_text", "set_receipt",
           "fetch_text", "maybe_text", "render"]
