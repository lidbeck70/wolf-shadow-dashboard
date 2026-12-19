"""
controls_ui.py — DS, AQS och CSM som återanvändbara sektioner.

Skrivna en gång och anropade från Poängmodellen, Lobo-arket, Rick Rule och
Royalty C, så att en ändrad tröskel inte behöver hittas på flera ställen. All
logik ligger i controls.py; det här är bara ytan.

Varje render-funktion muterar raden den får och returnerar True om något
ändrats, så anropande flik själv avgör när den sparar.
"""

from __future__ import annotations

import math
from typing import Optional

import streamlit as st

import storage

import controls as ctl
import lukacs
import lukacs_ui


def _opt(v) -> Optional[float]:
    """Nummerfältets startvärde: tomt när inget är ifyllt — 0 är ett svar."""
    return ctl._num(v)


def _neg(v) -> bool:
    """Ett sparat negativt tal (från före golvet, eller inklistrat) — en ruta med golvet 0 kan inte visa det."""
    n = _opt(v)
    return n is not None and n < 0


def _floor0(v) -> Optional[float]:
    """Startvärdet för en ruta med golvet 0 (min_value=0): ett sparat negativt tal visas tomt — en lucka — i stället
    för att fälla kortet, som arkens _nonneg. Talet står kvar i raden tills du skriver in ett annat (_neg_note)."""
    return None if _neg(v) else _opt(v)


def _neg_note(pairs) -> None:
    """En rad om sparade negativa tal som rutorna med golvet 0 inte kan visa — samma text som arkens _neg_note.
    pairs = (etikett, sparat värde)."""
    neg = [f"{lbl} " + f"{_opt(v):g}".replace(".", ",") for lbl, v in pairs if _neg(v)]   # decimalkomma i talet
    if neg:
        st.caption("Sparat men negativt — visas inte i rutan (golvet 0): " + " · ".join(neg) + ". Skriv in rätt tal.")


TEXT, DIM = "#e8e4dc", "#8a8578"


def _band_badge(label: str, value, maximum: int, band: Optional[str],
                color: str) -> str:
    return (f"<div style='border:1px solid {color}55;background:{color}0d;"
            f"border-radius:8px;padding:8px 12px;margin:6px 0;'>"
            f"<span style='color:{color};font-weight:700;'>{label} "
            f"{value if value is not None else '–'}/{maximum}</span>"
            f"<span style='color:{color};font-weight:700;margin-left:10px;'>"
            f"{band or 'ej bedömd'}</span></div>")


def score_option(v, f) -> str:
    """Rullgardinens text: '1 — 12–24 mån' — kriteriet syns i valet, inte bara i hjälpen (mobilen har ingen
    hovring)."""
    return v if v == "–" else f"{v} — {(f.zero, f.one, f.two)[int(v)]}"


def _score_row(row: dict, fields, prefix: str, key: str,
               prefilled: tuple = ()) -> bool:
    """Ett fält per kolumn, med kriteriet i varje val och alla tre i hjälptexten."""
    changed = False
    cols = st.columns(len(fields))
    opts = ["–", 0, 1, 2]
    for f, col in zip(fields, cols):
        cur = row.get(f.key)
        cur = None if cur in (None, "") else int(cur)
        idx = opts.index(cur) if cur in (0, 1, 2) else 0
        label = f.label + (" ↩" if f.key in prefilled else "")
        v = col.selectbox(
            label, opts, index=idx, key=f"{prefix}_{key}_{f.key}",
            format_func=lambda o, f=f: score_option(o, f),
            help=f"{f.help}\n\n0: {f.zero}\n\n1: {f.one}\n\n2: {f.two}")
        new = None if v == "–" else int(v)
        if new != cur:
            if new is None:
                row.pop(f.key, None)
            else:
                row[f.key] = new
            changed = True
    return changed


# ── DS ───────────────────────────────────────────────────────────────────────
def _shares_year(sheet: str, row: dict, key: str) -> Optional[int]:
    """Året aktieantalet i sifferuppdateringen kommer ur (senaste årsrapporten) — None i en äldre blob."""
    try:
        import refresh_ui
        sug = refresh_ui.suggestion(refresh_ui.current_blob(), sheet, row, "shares_year", row_id=key)
        return int(sug[0]) if sug is not None else None
    except Exception:
        return None


def _runway_months(years: float) -> str:
    """Runwayen i hela månader för DS-texten — med decimaler bara när avrundningen skulle hamna på andra sidan
    fältets gränser (12 och 24 mån, ctl.ds_runway_suggestion): 11,96 mån står inte som '12 mån' bredvid '< 12 mån'."""
    m = years * 12.0
    for d in range(4):
        r = round(m, d)
        if (r >= 12) == (m >= 12) and (r > 24) == (m > 24):
            return f"{r:.{d}f}".replace(".", ",")
    return f"≈{m:.0f}"


def _musd_txt(v) -> str:
    """MUSD med en decimal och svenska tecken: 1 250,0."""
    return f"{float(v):,.1f}".replace(",", " ").replace(".", ",")


def refresh_runway(r) -> tuple:
    """(runway i år, källtext) ur sifferuppdateringens rad för arkraden: kassa ÷ burn, där burn är negativt FCF
    12 mån — samma scoring.runway_years som Sprott-kortet räknar med. (None, "") utan talen. Burn 0 (positivt
    FCF 12 mån) ger (math.inf, källtext): ingen förbränning, alltså runway över 24 mån (ägarens beslut) — kassan
    behövs inte då."""
    if not isinstance(r, dict):
        return None, ""
    asof = str(r.get("asof") or "")[:10]
    src = f"Börsdata{' ' + asof if asof else ''}"
    burn = ctl._num(r.get("burn_musd"))
    if burn == 0:
        cash = ctl._num(r.get("cash_musd"))
        return math.inf, (f"{src}: positivt FCF 12 mån, burn 0 MUSD/år"
                          + (f", kassa {_musd_txt(cash)} MUSD" if cash is not None and cash >= 0 else ""))
    try:
        import scoring
        years = scoring.runway_years(r.get("cash_musd"), r.get("burn_musd"))
    except Exception:
        return None, ""
    if years is None:
        return None, ""
    return years, (f"{src}: kassa {_musd_txt(r['cash_musd'])} MUSD ÷ burn {_musd_txt(r['burn_musd'])} MUSD/år "
                   f"(negativt FCF 12 mån) = runway {_runway_months(years)} mån")


def card_runway(cash, burn) -> tuple:
    """(runway i år, underlag) ur kortets egen kassa och burn (Poängmodellens Sprott-del) — samma
    scoring.runway_years som rutan 'Runway'. (None, "") utan båda talen och vid burn 0, som rutan."""
    try:
        import scoring
        years = scoring.runway_years(cash, burn)
    except Exception:
        return None, ""
    if years is None:
        return None, ""
    return years, (f"kortets kassa {_musd_txt(cash)} MUSD ÷ burn {_musd_txt(burn)} MUSD/år "
                   f"= runway {_runway_months(years)} mån")


def _match_txt(sheet: str, row: dict, row_id, blob=None) -> str:
    """' (matchat: Genovis AB)' när sifferuppdateringens bolag för arkraden inte liknar radens namn
    (refresh_ui.matched_note, samma som Börsdatas andra förslag på kortet). Oescapad: refresh_ui.offer escapar
    underlaget själv ('AT&T' blir annars 'AT&amp;amp;T'). Tom sträng annars, och utan sifferuppdatering."""
    try:
        import html
        import refresh_ui
        if blob is None:
            blob = refresh_ui.current_blob()
        return html.unescape(refresh_ui.matched_note(blob, sheet, row, row_id))
    except Exception:
        return ""


def sheet_runway(sheet: str, row_id, row: Optional[dict] = None) -> tuple:
    """refresh_runway för arkraden '<sheet>:<id>' (Tiggre, Rick Rule) — (None, "") utan sifferuppdatering. Med row
    slutar källtexten med '(matchat: …)' när nattjobbets bolag inte liknar radens namn — ett klick sätter DS-poäng."""
    try:
        import refresh_ui
        blob = refresh_ui.current_blob() or {}
        r = (blob.get("rows") or {}).get(f"{sheet}:{row_id}")
    except Exception:
        blob, r = {}, None
    years, note = refresh_runway(r)
    if years is not None and row is not None:
        note += _match_txt(sheet, row, row_id, blob)
    return years, note


def _crit(f, points: int) -> str:
    """Fältets tryckta kriterium för poängen, med liten bokstav mitt i en mening: 'serieutspädare', '> 24 mån'."""
    t = (f.zero, f.one, f.two)[points]
    return t[:1].lower() + t[1:]


def _ds_offer(row: dict, key: str, prefix: str, field: str, points, basis: str, matched: str = "",
              needs=()) -> None:
    """Ett DS-förslag med Använd (refresh_ui.offer): '🤖 DS: Runway 12–24 mån → 1 riskpoäng — <underlaget>'.
    Underlaget (tal, källa, datum) står alltid med — ett klick sätter DS-poäng, och DS ≥ 6 låser köp
    (ctl.ds_blocks_buy). Klicket skriver fältet och rullgardinen; att rita förslaget skriver ingenting. matched =
    '(matchat: …)' när talet kommer ur en Börsdata-rad vars bolag heter något annat än raden — då följer förslaget
    inte med i 'Använd alla poängförslag'; needs = kortets fält poängen räknades på (kassa och burn)."""
    f = next((x for x in ctl.DS_FIELDS if x.key == field), None)
    if f is None or points not in (0, 1, 2):
        return
    try:
        import refresh_ui
    except Exception:
        return
    refresh_ui.offer(row, field, points, f.label, key=f"ds_{prefix}_{key}_{field}", source="DS",
                     widget_key=f"{prefix}_{key}_{field}", cast=int, note=basis,
                     fmt=lambda p, f=f: f"{_crit(f, p)} → {p} riskpoäng", bulk=refresh_ui.POANG,
                     doubt=refresh_ui.matched_doubt(row, matched), needs=needs)


def _pct_txt(g: float, limits: tuple = ()) -> str:
    """Förändringen i hela procent med tecken — med decimaler bara när avrundningen skulle hamna på andra sidan en
    av fältets gränser eller på 0 (scorecard._edge_digits, kantregeln): +25,4 står inte som '+25' bredvid
    '> +25 %', och -0,4 inte som '-0'. Varje gräns prövas med både >= och >, eftersom 3-årsbanden bryter vid < 10
    och <= 25 men 5-årsbanden vid >= 20 och > 50."""
    import scorecard
    g = 0.0 if g == 0 else float(g)                                   # -0,0 ur round(-0,04, 1) blir 0
    d = scorecard._edge_digits(g, 0, [(x, op) for x in (0.0, *limits) for op in (">=", ">")])
    return f"≈{g:+.0f}" if d is None else f"{g:+.{d}f}".replace(".", ",")


def _shares_basis(sug: tuple, year: Optional[int], back: int, limits: tuple = (), match: str = "") -> str:
    """Underlaget för 'Aktier 3 år' och 'Historik': Börsdatas datum, årsrapportens år och förändringen (_pct_txt mot
    fältets gränser limits). match = '(matchat: …)' när nattjobbets bolag inte liknar radens namn. Antalet ur
    årsrapporten släpar (senare emissioner syns inte), och en omvänd split ser ut som en minskning."""
    g, asof = sug[0], sug[1]
    pct = _pct_txt(g, limits)
    if year:
        span = f"i årsrapporten {year} är {pct} % mot {year - back}"
    else:
        span = f"är {pct} % " + ("mot för tre år sedan" if back == 3 else "på fem år")
    return (f"Börsdata{' ' + asof if asof else ''}: antalet aktier {span}{match}"
            + (" — en minskning kan vara en omvänd split" if g < 0 else ""))


def _refresh_pct(sheet: str, row: dict, field: str, row_id=None):
    """(värde, asof, valuta) ur sifferuppdateringen för arkraden, eller None (ingen blob, inget tal)."""
    try:
        import refresh_ui
        return refresh_ui.suggestion(refresh_ui.current_blob(), sheet, row, field, row_id=row_id)
    except Exception:
        return None


def _ds_shares_offer(row: dict, key: str, prefix: str) -> None:
    """'Fullt utspätt antal aktier' ur Durrett-arkets antal aktier i miljoner (crosssheet.ds_shares_offer), med Använd
    — bara till en tom ruta: rutan har ingen fast enhet, och ett tal du redan skrivit kan stå i bolagets egen. Följer
    med i 'Använd alla tal'. Att rita skriver ingenting."""
    if ctl._num(row.get("fully_diluted_shares")) is not None:
        return
    try:
        import crosssheet
        import refresh_ui
        hit = crosssheet.ds_shares_offer(crosssheet.durrett_company(row.get("ticker")), row.get("ticker"))
        if hit:
            refresh_ui.offer(row, "fully_diluted_shares", float(hit[0]), "fullt utspätt antal aktier",
                             key=f"xs_ds_{prefix}_{key}_fds", widget_key=f"{prefix}_{key}_fully_diluted_shares",
                             text=hit[1], bulk=refresh_ui.TAL)
    except Exception:
        pass


# Katalysatorer på kortet som är finansieringsbesked (Tiggre-kedjans 'finansieringsbesked', en emission, en placering)
FIN_WORDS = ("finans", "financ", "funding", "emission", "placement")


def fin_catalysts(row: dict, today=None) -> list:
    """[(namn, datum)] ur kortets egen katalysatorkalender (Tiggre) som kan vara DS-blockets finansieringskatalysator:
    namnet säger finansiering (FIN_WORDS) och är ingen rapport (tiggre.is_report: 'Q4 financial report'), datumet går
    att läsa och har inte passerat (tiggre.catalyst_due — 'snart' och ett förfallet datum låser aldrig upp köpet), och
    den väntar fortfarande (Väntar eller Försenad 1:a ggn; ingen status = Väntar). today: dagens datum, för tester.
    Ren funktion."""
    cats = (row or {}).get("catalysts") or []
    if not cats:
        return []
    try:
        from datetime import date as _date
        from tiggre import CAT_LATE_1, CAT_WAITING, catalyst_due, is_report
    except Exception:                                   # pragma: no cover — utan datumläsningen inget förslag
        return []
    waiting = ("", None, CAT_WAITING, CAT_LATE_1)
    now = today or _date.today()
    out = []
    for c in cats:
        if not isinstance(c, dict) or c.get("status") not in waiting:
            continue
        name, when = str(c.get("name") or "").strip(), str(c.get("date") or "").strip()
        if not name or not any(w in name.casefold() for w in FIN_WORDS) or is_report(name):
            continue
        due = catalyst_due(when)
        if due is not None and due >= now:
            out.append((name, when))
    return out


def _fin_catalyst_offers(row: dict, key: str, prefix: str) -> None:
    """Inne i DS ≥ 6-blocket: kortets finansieringskatalysator (fin_catalysts) som förslag på 'Finansieringskatalysator'
    och 'När', med ett Använd för paret. Låser upp köpet, så det följer aldrig med i ett samlat klick. Inget förslag
    över en annan text du redan skrivit. Att rita skriver ingenting."""
    typed = str(row.get("fin_catalyst_text") or "").strip()
    try:
        import refresh_ui
    except Exception:                                   # pragma: no cover
        return
    for i, (name, when) in enumerate(fin_catalysts(row)):
        if typed and typed != name:
            continue
        refresh_ui.offer_fields(row, {"fin_catalyst_text": name, "fin_catalyst_date": when},
                                f"🤖 Katalysatorkalendern på kortet: {name} ({when}) — som finansieringskatalysator",
                                key=f"ds_{prefix}_{key}_fincat_{i}",
                                widget_keys={"fin_catalyst_text": f"{prefix}_{key}_fincat",
                                             "fin_catalyst_date": f"{prefix}_{key}_findate"})


# ── Kopiera blocket från bolagets kort i ett annat ark (Arken våg 2, PR 9) ────
# Lagren de platta arken bor i, med den gamla Gist-filen som sidorna själva laddar dem med (som
# refresh_ui._REACH_STORES; Durrett-lagret behövs inte här). copy_stores läser dem bara ur sessionen.
COPY_STORES = (("producers", "producers_data.json"), ("scoring", "scoring_data.json"),
               ("tiggre", "tiggre_data.json"), ("insider", "insider_data.json"))
# CSM-rutornas nyckelled i render_csm: f"{prefix}_{key}_{scenario}_{led}"
CSM_BOX = {"price": "price", "fcf_musd": "fcf", "nav_musd": "nav", "financing_need": "need"}


def copy_stores() -> dict:
    """De platta arkens lager, bara de som redan ligger i sessionen (samma objekt som arken ritar och 💾 sparar).
    Laddas aldrig härifrån: varje lager har en gammal Gist-fil, och en migrerad sådan räknas som osparad — att öppna
    ett ark fick då ett annat ark att se osparat ut (samma skäl som crosssheet.scoring_data). Ett ark du inte öppnat
    i sessionen ger alltså ingen kopierad rad ännu. None för ett lager som inte ligger i sessionen. Bara läsning."""
    out: dict = {}
    for name, _legacy in COPY_STORES:
        try:
            data = st.session_state.get(name)
        except Exception:
            data = None
        out[name] = data if isinstance(data, dict) else None
    return out


NO_SCORE = (None, "–")                                  # en poängruta utan val (_score_row: '–')


def _apply_score_copy(row: dict, values: dict, widget_keys: dict) -> None:
    """on_click för DS/AQS-kopian: varje delfråga in i raden och rullgardinen — bara där den fortfarande är obesvarad,
    både i raden och i rullgardinens state (ett val du just gjort, 0 också, skrivs aldrig över)."""
    for field, value in values.items():
        wk = widget_keys.get(field)
        if row.get(field) not in (None, "") or (wk and st.session_state.get(wk) not in NO_SCORE):
            continue
        row[field] = value
        if wk:
            st.session_state[wk] = value


def _copy_offer(row: dict, key: str, prefix: str, block: str) -> None:
    """'Kopiera DS från Rick Rule-kortet (DS 6/10, 2026-11-02): … · Använd' (review.controlcopy.score_copy): bolagets
    kort i ett annat platt ark har blocket besvarat. Ett Använd för blocket skriver bara delfrågorna som är tomma
    här, i raden och rullgardinerna (_apply_score_copy) — bara i sessionen, 💾 sparar. Aldrig i 'Använd alla'
    (refresh_ui._offer_line, ingen registrering i card_scope). Ett val du just gjort i en rullgardin räknas som svar
    redan här (raden får det först i _score_row längre ner). Att rita skriver ingenting, och raden syns inte när inget
    skulle skrivas."""
    try:
        import refresh_ui
        from review import controlcopy as cc
        fields = ctl.DS_FIELDS if block == ctl.SEC_DS else ctl.AQS_FIELDS
        keys = {f.key: f"{prefix}_{key}_{f.key}" for f in fields}
        picked = {f for f, wk in keys.items() if st.session_state.get(wk) not in NO_SCORE}
        hit = cc.score_copy(row, copy_stores(), block, answered=picked)
        if hit:
            refresh_ui._offer_line(hit.text, f"cc_{prefix}_{key}", _apply_score_copy,
                                   (row, dict(hit.values), {k: keys[k] for k in hit.values}))
    except Exception:                                   # ett förslag får aldrig fälla kortet
        pass


def _apply_csm_copy(row: dict, fills: tuple) -> None:
    """on_click för CSM-kopian: varje (scenario, fält, tal, rutans nyckel) in i kortets matris och rutan — bara där
    rutan fortfarande är tom, både i raden och i rutans state (ett tal du just skrivit men inte lämnat skrivs aldrig
    över). Matrisen läggs i raden först här, och bara när något skrevs."""
    m = row.get("csm") if isinstance(row.get("csm"), dict) else {}
    wrote = False
    for s, field, value, wk in fills:
        sc = m.get(s) if isinstance(m.get(s), dict) else {}
        if ctl._num(sc.get(field)) is not None or st.session_state.get(wk) is not None:
            continue
        sc[field] = value
        m[s] = sc
        st.session_state[wk] = value
        wrote = True
    if wrote:
        row["csm"] = m


def _csm_copy_offer(row: dict, key: str, prefix: str, kind: str, is_core: bool) -> None:
    """'Kopiera CSM från Rick Rule-kortet (producent, 2026-11-02): Bear: pris …, FCF … MUSD · … · Använd'
    (review.controlcopy.csm_copy): bara samma Typ, bara pris/FCF/NAV/Fin.behov i kortets scenarier och priserna bara
    med samma råvara — aldrig Kärninnehav, säkrad kassa eller Överlever Bear?. Ett Använd för blocket
    (_apply_csm_copy), aldrig i 'Använd alla'. Ett tal du just skrivit i en ruta räknas som ifyllt redan här. Att rita
    skriver ingenting."""
    try:
        import refresh_ui
        from review import controlcopy as cc
        typed = {(s, f) for s in ctl.scenarios(is_core) for f, box in CSM_BOX.items()   # tal du just skrivit
                 if st.session_state.get(f"{prefix}_{key}_{s}_{box}") is not None}
        hit = cc.csm_copy(row, copy_stores(), kind, is_core, answered=typed)
        if hit:
            fills = tuple((s, f, float(v), f"{prefix}_{key}_{s}_{CSM_BOX[f]}") for (s, f), v in hit.values.items())
            refresh_ui._offer_line(hit.text, f"cc_{prefix}_{key}", _apply_csm_copy, (row, fills))
    except Exception:                                   # ett förslag får aldrig fälla kortet
        pass


def render_ds(row: dict, key: str, runway_years=None,
              prefix: str = "ds", sheet: str = "", runway_note: str = "", runway_needs=()) -> bool:
    """Dilution Score. runway_years ger ett förslag på första fältet (runway_note säger varifrån talet kommer;
    math.inf = ingen förbränning); sheet gör att "Aktier 3 år" och "Historik" kan föreslås ur Börsdatas
    aktiehistorik. Förslagen har Använd och visas bara för en obesvarad delfråga — inget fylls i när sidan ritas.
    runway_needs = kortets fält runwayen räknades på (kassa, burn) — för 'Använd alla poängförslag'. Har bolagets
    kort i ett annat ark DS besvarat står 'Kopiera DS från …' överst (_copy_offer)."""
    changed = False
    st.markdown(
        f"<b style='color:{TEXT};'>DS — Dilution Score</b> "
        f"<span style='color:{DIM};font-size:0.78rem;'>— riskpoäng 0–"
        f"{ctl.DS_MAX}, <b>lägre är bättre</b>. Hur mycket av uppsidan späds "
        f"bort innan tesen hinner spela ut?</span>", unsafe_allow_html=True)
    _copy_offer(row, key, prefix, ctl.SEC_DS)

    # '(matchat: …)' på aktieförslagen när nattjobbets bolag inte liknar radens namn (runwayen har den i
    # runway_note ur sheet_runway) — som Börsdatas andra förslag på kortet.
    mm = _match_txt(sheet, row, key) if sheet else ""
    suggestion = ctl.ds_runway_suggestion(runway_years)
    if suggestion is not None and row.get("ds_runway") is None:
        y = ctl._num(runway_years)
        basis = runway_note or ("ingen förbränning" if math.isinf(y) else f"runway {_runway_months(y)} mån")
        # runwayen ur sifferuppdateringen (sheet_runway) slutar med samma '(matchat: …)' — kortets egna tal gör inte det
        _ds_offer(row, key, prefix, "ds_runway", suggestion, basis,
                  matched=mm if mm and basis.endswith(mm) else "", needs=runway_needs)
    if sheet and row.get("ds_aktier_3ar") is None:
        sug = _refresh_pct(sheet, row, "shares_growth_3y_pct", row_id=key)
        if sug is not None:
            # gränserna i ctl.ds_shares_suggestion: < 10 → 0, ≤ 25 → 1, > 25 → 2
            _ds_offer(row, key, prefix, "ds_aktier_3ar", ctl.ds_shares_suggestion(sug[0]),
                      _shares_basis(sug, _shares_year(sheet, row, key), 3, (10.0, 25.0), mm), matched=mm)
    if sheet and row.get("ds_historik") is None:
        sug5 = _refresh_pct(sheet, row, "shares_growth_5y_pct", row_id=key)
        if sug5 is not None:
            import judgment_hints as jh
            _ds_offer(row, key, prefix, "ds_historik", jh.ds_history_points(sug5[0]),
                      _shares_basis(sug5, _shares_year(sheet, row, key), 5,
                                    (jh.DILUTION_5Y_MIXED_PCT, jh.DILUTION_5Y_SERIAL_PCT), mm)
                      + f". Grova gränser på 5 år: +{jh.DILUTION_5Y_MIXED_PCT:g} % blandad, "
                        f"över +{jh.DILUTION_5Y_SERIAL_PCT:g} % serieutspädare", matched=mm)

    changed |= _score_row(row, ctl.DS_FIELDS, prefix, key)

    total = ctl.ds_total(row)
    band = ctl.ds_band(total)
    st.markdown(_band_badge("DS", total, ctl.DS_MAX, band,
                            ctl.DS_BAND_COLOR.get(band, DIM)),
                unsafe_allow_html=True)

    _ds_shares_offer(row, key, prefix)
    i1, i2 = st.columns(2)
    for (ikey, ilabel), col in zip(ctl.DS_INFO_FIELDS, (i1, i2)):
        cur = row.get(ikey)
        v = col.number_input(ilabel, min_value=0.0, step=1.0,
                             value=_floor0(cur),
                             key=f"{prefix}_{key}_{ikey}")
        if storage.differs(v, None if _neg(cur) else cur):     # ett dolt negativt tal skrivs inte över av att titta
            row[ikey] = v
            changed = True
    _neg_note((lbl, row.get(ikey)) for ikey, lbl in ctl.DS_INFO_FIELDS)

    note = ctl.ds_note(row)
    if note:
        if ctl.ds_blocks_buy(row):
            st.error(note)
            _fin_catalyst_offers(row, key, prefix)
            f1, f2 = st.columns([2, 1])
            txt = f1.text_input("Finansieringskatalysator",
                                value=row.get("fin_catalyst_text", ""),
                                key=f"{prefix}_{key}_fincat",
                                placeholder="t.ex. Riktad emission fulltecknad")
            dat = f2.text_input("När", value=row.get("fin_catalyst_date", ""),
                                key=f"{prefix}_{key}_findate",
                                placeholder="ÅÅÅÅ-MM")
            if (txt != row.get("fin_catalyst_text", "")
                    or dat != row.get("fin_catalyst_date", "")):
                row["fin_catalyst_text"], row["fin_catalyst_date"] = txt, dat
                changed = True
        else:
            st.warning(f"{note} — {row.get('fin_catalyst_text', '')} "
                       f"({row.get('fin_catalyst_date', '')})")
    return changed


# ── AQS ──────────────────────────────────────────────────────────────────────
def _aqs_offers(row: dict, key: str, prefill: Optional[dict], prefix: str, strategy: str) -> None:
    """Förslagen på jurisdiktion/management ur frågorna fliken redan ställt, med Använd (refresh_ui.offer) — bara
    för en obedömd delfråga. Klicket skriver fältet och rullgardinen; att rita förslaget skriver ingenting."""
    if not prefill:
        return
    try:
        import refresh_ui
    except Exception:
        return
    fields = {f.key: f for f in ctl.AQS_FIELDS}
    notes = ctl.AQS_PREFILL_NOTE.get((strategy or "").strip().lower(), {})
    for k, v in prefill.items():
        f = fields.get(k)
        if f is None or row.get(k) not in (None, ""):
            continue
        refresh_ui.offer(row, k, v, f.label, key=f"aqs_{prefix}_{key}_{k}", source="Kortet",
                         widget_key=f"{prefix}_{key}_{k}", cast=int, note=notes.get(k, ""),
                         fmt=lambda o, f=f: f"{o} ({(f.zero, f.one, f.two)[o]})" if o in (0, 1, 2) else str(o),
                         bulk=refresh_ui.POANG)


def _aqs_life_offer(row: dict, key: str, prefix: str, life_years) -> None:
    """'Livslängd / resurs' ur kortets gruvlivslängd (ctl.aqs_life_suggestion, fältets tryckta gränser), med
    Använd — bara för en obedömd delfråga. Talet är gruvplanens/reservernas livslängd, inte resursens: en lång
    resurs är inte en lång reserv, och det står i texten."""
    pts = ctl.aqs_life_suggestion(life_years)
    if pts is None or row.get("aqs_livslangd") not in (None, ""):
        return
    try:
        import refresh_ui
    except Exception:
        return
    f = next(x for x in ctl.AQS_FIELDS if x.key == "aqs_livslangd")
    yrs = f"{ctl._num(life_years):g}".replace(".", ",")
    refresh_ui.offer(row, f.key, pts, f.label, key=f"aqs_{prefix}_{key}_{f.key}", source="Kortet",
                     widget_key=f"{prefix}_{key}_{f.key}", cast=int,
                     note=f"ur Gruvlivslängd {yrs} år: reservernas livslängd (LOM), inte hela resursen",
                     fmt=lambda o, f=f: f"{o} ({(f.zero, f.one, f.two)[o]})", bulk=refresh_ui.POANG,
                     needs=("mine_life",))          # kortets gruvlivslängd: hålls när 'Använd alla tal' byter den


def render_aqs(row: dict, key: str, prefill: Optional[dict] = None,
               prefix: str = "aqs", strategy: str = "", life_years=None) -> bool:
    """Asset Quality Score. prefill = förslag på jurisdiktion/management ur den flik som redan frågat (strategy
    säger vilken, för underlaget i texten), life_years = kortets gruvlivslängd för 'Livslängd / resurs' — visas
    med Använd, inget fylls i när sektionen ritas. Har bolagets kort i ett annat ark AQS besvarat står 'Kopiera AQS
    från …' överst (_copy_offer)."""
    changed = False
    st.markdown(
        f"<b style='color:{TEXT};'>AQS — Asset Quality Score</b> "
        f"<span style='color:{DIM};font-size:0.78rem;'>— 0–{ctl.AQS_MAX}. "
        f"Tillgångens kvalitet, oberoende av vad den kostar.</span>",
        unsafe_allow_html=True)

    _copy_offer(row, key, prefix, ctl.SEC_AQS)
    _aqs_offers(row, key, prefill, prefix, strategy)
    _aqs_life_offer(row, key, prefix, life_years)

    half = len(ctl.AQS_FIELDS) // 2
    changed |= _score_row(row, ctl.AQS_FIELDS[:half], prefix, key)
    changed |= _score_row(row, ctl.AQS_FIELDS[half:], prefix, key)

    total = ctl.aqs_total(row)
    band = ctl.aqs_band(total)
    st.markdown(_band_badge("AQS", total, ctl.AQS_MAX, band,
                            ctl.AQS_BAND_COLOR.get(band, DIM)),
                unsafe_allow_html=True)
    return changed


# ── CSM ──────────────────────────────────────────────────────────────────────
NAV_PRICE_SCALE_MAX = 10.0      # NAV-priset mer än så många gånger från spot står nog i en annan enhet


def _price_txt(v: float) -> str:
    """Pris med decimalkomma: hela tal från 100 (4 012), två decimaler under (4,52)."""
    return f"{v:,.{0 if v >= 100 else 2}f}".replace(",", " ").replace(".", ",")


def spot_context(ref, row: dict) -> str:
    """Kontextraden över CSM-scenarierna: 'Spot i dag X USD/oz (datum) · NAV räknad på Y'. Spot är nattens
    råvarupris på producentraden (commodity_price/commodity_unit, Yahoo-termin), Y kortets eget 'Metallpris i NAV'.
    Inget fylls i. Tom sträng utan spot, och när nattens pris inte gäller kortets råvara (råvaran bytt sedan natten,
    eller ingen Yahoo-termin: commodity_prices.night_fits) — USD/lb jämförs aldrig med USD/oz. Ett NAV-pris mer än
    NAV_PRICE_SCALE_MAX× från spot visas inte som jämförelse."""
    r = ref if isinstance(ref, dict) else {}
    spot, unit = ctl._num(r.get("commodity_price")), str(r.get("commodity_unit") or "").strip()
    if spot is None or spot <= 0 or not unit:
        return ""
    try:
        import commodity_prices
        fits = commodity_prices.night_fits(r, (row or {}).get("commodity"))
    except Exception:
        fits = False
    if not fits:
        return ""
    asof = str(r.get("commodity_asof") or "")[:10]
    txt = f"🤖 Spot i dag {_price_txt(spot)} {unit}{f' ({asof})' if asof else ''}"
    nav = ctl._num((row or {}).get("nav_price"))
    if nav is not None and nav > 0:
        if nav / spot > NAV_PRICE_SCALE_MAX or spot / nav > NAV_PRICE_SCALE_MAX:
            txt += f" · NAV-priset {_price_txt(nav)} ser ut att stå i en annan enhet än {unit}"
        else:
            txt += f" · NAV räknad på {_price_txt(nav)}"
    return txt


# Kortets eget NAV med samma definition som CSM:s 'NAV MUSD' (efter skatt): Tiggres 'NAV = NPV after tax'.
CARD_NAV = {"tiggre": "nav"}


def _attach_scenario(row: dict, matrix: dict, s: str, sc: dict) -> None:
    """on_apply för Base-NAV:n: scenariot in i matrisen och matrisen i raden (en tom matris skrivs först nu)."""
    matrix[s] = sc
    row["csm"] = matrix


def _card_nav_offer(row: dict, matrix: dict, sc: dict, s: str, key: str, prefix: str, sheet: str) -> None:
    """Förslag på Base-radens NAV ur kortets eget NAV (CARD_NAV) med Använd. Att rita skriver ingenting."""
    field = CARD_NAV.get(sheet)
    nav = ctl._num((row or {}).get(field)) if field else None
    if nav is None or nav <= 0:
        return
    try:
        import crosssheet
        import refresh_ui
    except Exception:
        return
    refresh_ui.offer(sc, "nav_musd", nav, "NAV", key=f"xs_csm_{prefix}_{key}", widget_key=f"{prefix}_{key}_{s}_nav",
                     on_apply=lambda: _attach_scenario(row, matrix, s, sc), text=crosssheet.csm_base_nav_text(nav),
                     bulk=refresh_ui.TAL, needs=((row, field),))   # räknat på kortets NAV: hålls om klicket byter den


def _financing_need_offer(row: dict, matrix: dict, sc: dict, s: str, key: str, prefix: str) -> None:
    """Förslag på Base-radens Fin.behov ur Durrett-raden: max(0, CapEx − kassa − åtagen finansiering)
    (crosssheet.financing_need_offer — bara när Durrett-raden har CapEx), med Använd. Följer med i 'Använd alla tal'.
    Att rita skriver ingenting; en tom matris läggs i raden först vid klicket."""
    try:
        import crosssheet
        import refresh_ui
        hit = crosssheet.financing_need_offer(crosssheet.durrett_company(row.get("ticker")), row.get("ticker"))
        if hit:
            refresh_ui.offer(sc, "financing_need", hit[0], "Fin.behov", key=f"xs_csm_need_{prefix}_{key}",
                             widget_key=f"{prefix}_{key}_{s}_need",
                             on_apply=lambda: _attach_scenario(row, matrix, s, sc), text=hit[1], bulk=refresh_ui.TAL)
    except Exception:
        pass


def render_csm(row: dict, key: str, kind: str = ctl.PRODUCER,
               prefix: str = "csm", with_fv: bool = False, sheet: str = "") -> bool:
    """Commodity Sensitivity Matrix. Tre scenarier, fem för kärninnehav.

    with_fv lägger Lukacs FV-modulen sist i sektionen: CSM säger om bolaget
    överlever varje scenario, FV vad det är värt där.
    """
    changed = False
    # Läggs i raden först när något fylls i — att öppna arket ska inte skriva en tom matris.
    matrix = row.get("csm") if isinstance(row.get("csm"), dict) else {}

    st.markdown(
        f"<b style='color:{TEXT};'>CSM — råvarukänslighet</b> "
        f"<span style='color:{DIM};font-size:0.78rem;'>— överlever caset "
        f"Bear, och hur mycket hävstång ger Bull?</span>",
        unsafe_allow_html=True)

    k1, k2 = st.columns(2)
    kinds = [ctl.PRODUCER, ctl.DEVELOPER]
    new_kind = k1.selectbox("Typ", kinds,
                            index=kinds.index(kind if kind in kinds
                                              else ctl.PRODUCER),
                            key=f"{prefix}_{key}_kind")
    is_core = k2.checkbox("Kärninnehav (fem scenarier)",
                          value=bool(row.get("is_core")),
                          key=f"{prefix}_{key}_core")
    cur_kind = (row.get("csm_kind") if row.get("csm_kind") in kinds
                else (kind if kind in kinds else ctl.PRODUCER))
    if new_kind != cur_kind or is_core != bool(row.get("is_core")):
        row["csm_kind"], row["is_core"] = new_kind, is_core
        changed = True
    # 'Kopiera CSM från …' när bolagets kort i ett annat ark har samma Typ och tal i matrisen
    _csm_copy_offer(row, key, prefix, new_kind, is_core)

    if sheet == "producers":                            # spot och kortets NAV-pris — bara visning, inga rutor fylls
        ctx = spot_context(lukacs_ui._refresh_row(sheet, key), row)
        if ctx:
            st.markdown(f"<span style='color:{DIM};font-size:0.78rem;'>{ctx}</span>", unsafe_allow_html=True)
    if new_kind == ctl.PRODUCER and sheet:
        lukacs_ui.bd_fcf_line(row, key, sheet)          # referens vid FCF-rutorna, ingen knapp
    for s in ctl.scenarios(is_core):
        sc = matrix.get(s) if isinstance(matrix.get(s), dict) else {}
        # Synliga korta etiketter med scenariot: på mobilen staplas kolumnerna och rutorna måste säga vad de är
        cols = st.columns(4, vertical_alignment="bottom")
        cols[0].markdown(f"<div style='padding-bottom:8px;color:{TEXT};"
                         f"font-weight:600;'>{s}</div>",
                         unsafe_allow_html=True)
        price = cols[1].number_input(f"Råvarupris ({s})", min_value=0.0,
                                     step=1.0,
                                     value=_floor0(sc.get("price")),
                                     key=f"{prefix}_{key}_{s}_price")
        if new_kind == ctl.PRODUCER:
            fcf = cols[2].number_input(f"FCF MUSD ({s})", step=1.0,
                                       value=_opt(sc.get("fcf_musd")),
                                       key=f"{prefix}_{key}_{s}_fcf")
            vals = {"price": price, "fcf_musd": fcf}
        else:
            nav = cols[2].number_input(f"NAV MUSD ({s})", step=1.0,
                                       value=_opt(sc.get("nav_musd")),
                                       key=f"{prefix}_{key}_{s}_nav")
            need = cols[3].number_input(f"Fin.behov MUSD ({s})",
                                        min_value=0.0, step=1.0,
                                        value=_floor0(sc.get("financing_need")),
                                        key=f"{prefix}_{key}_{s}_need")
            vals = {"price": price, "nav_musd": nav, "financing_need": need}
        # Ett sparat negativt tal i en ruta med golvet 0 visas tomt (_floor0): det jämförs som tomt och skrivs inte
        # över med tomt när en annan ruta i scenariot ändras — det står kvar tills du skriver in ett annat tal.
        hidden = {k for k in ("price", "financing_need") if k in vals and _neg(sc.get(k))}
        if any(storage.differs(v, None if k in hidden else sc.get(k))
               for k, v in vals.items()):
            sc.update({k: v for k, v in vals.items() if not (k in hidden and v is None)})
            matrix[s] = sc
            row["csm"] = matrix
            changed = True
        if s == ctl.BASE and new_kind != ctl.PRODUCER:
            _card_nav_offer(row, matrix, sc, s, key, prefix, sheet)
            _financing_need_offer(row, matrix, sc, s, key, prefix)
    floor0 = (("price", "Råvarupris"),) + ((("financing_need", "Fin.behov MUSD"),) if new_kind != ctl.PRODUCER else ())
    _neg_note((f"{lbl} ({s})", (matrix.get(s) if isinstance(matrix.get(s), dict) else {}).get(k))
              for s in ctl.scenarios(is_core) for k, lbl in floor0)

    st.caption("Kolumner: scenario · råvarupris · "
               + ("fritt kassaflöde" if new_kind == ctl.PRODUCER
                  else "NAV · finansieringsbehov"))

    secured = st.checkbox("Kassan räcker genom Bear (säkrad finansiering)",
                          value=bool(row.get("secured_cash")),
                          key=f"{prefix}_{key}_secured")
    if secured != bool(row.get("secured_cash")):
        row["secured_cash"] = secured
        changed = True

    suggestion = ctl.bear_survival_suggestion(new_kind, matrix.get(ctl.BEAR, {}),
                                              secured)
    opts = ["– (följ förslaget)", "Ja", "Nej"]
    cur = matrix.get("bear_survival")
    idx = 1 if cur is True else (2 if cur is False else 0)
    pick = st.selectbox(
        "Överlever Bear?", opts, index=idx,
        key=f"{prefix}_{key}_bearsurv",
        help=f"Förslag ur matrisen: "
             f"{'Ja' if suggestion else 'Nej' if suggestion is False else '–'}")
    new_val = None if pick.startswith("–") else (pick == "Ja")
    if new_val != cur:
        if new_val is None:
            matrix.pop("bear_survival", None)
        else:
            matrix["bear_survival"] = new_val
            row["csm"] = matrix
        changed = True

    if ctl.csm_red_flag(new_kind, matrix, secured):
        st.error(ctl.CSM_BEAR_FAIL)

    lev = ctl.leverage_ratio(matrix)
    if lev is not None:
        st.metric("Hävstångskvot (Bull/Bear FCF)", f"{lev:.2f}×",
                  help="Skiljer billigt från billigt MED hävstång.")
    elif new_kind == ctl.PRODUCER:
        st.caption("Hävstångskvoten kräver ett positivt Bear-kassaflöde — "
                   "en kvot mot noll är inte oändlig hävstång.")

    if with_fv and new_kind == ctl.PRODUCER:
        st.markdown("<hr style='border-color:rgba(138,133,120,0.2);"
                    "margin:14px 0 8px;'>", unsafe_allow_html=True)
        changed |= lukacs_ui.render_fv(row, key, sheet=sheet)
    elif with_fv:
        st.caption("Lukacs FV värderar producenters kassaflöde — en utvecklare "
                   "värderas på NAV och finansieringsbehov i matrisen ovan.")
    return changed


# Vilket ark (sifferuppdateringens nyckel) en strategi granskas i.
SHEET_BY_STRATEGY = {"producenter": "producers", "royalty": "producers",
                     "tiggre": "tiggre", "sprott": "scoring", "durrett": "scoring",
                     "insider": "insider"}


def render_all(row: dict, key: str, position_pct=None, strategy: str = "",
               runway_years=None, aqs_prefill: Optional[dict] = None,
               kind: str = ctl.PRODUCER, runway_note: str = "", life_years=None) -> bool:
    """Alla kontroller som proportionalitetsregeln kräver för positionen. life_years = kortets gruvlivslängd
    (Rick Rule) till AQS-förslaget på 'Livslängd / resurs'."""
    req = ctl.required_sections(position_pct, strategy,
                                bool(row.get("dilution_risk")))
    changed = False
    if ctl.SEC_DS in req:
        with st.expander("🧪 DS — utspädningsrisk", expanded=False):
            changed |= render_ds(row, key, runway_years,
                                 sheet=SHEET_BY_STRATEGY.get(strategy, ""), runway_note=runway_note)
    if ctl.SEC_AQS in req:
        with st.expander("⛏ AQS — tillgångskvalitet", expanded=False):
            changed |= render_aqs(row, key, aqs_prefill, strategy=strategy, life_years=life_years)
    fv_req = lukacs.fv_required(position_pct, strategy)
    if ctl.SEC_CSM in req:
        with st.expander("📉 CSM — råvarukänslighet"
                         + (" · Lukacs FV" if fv_req else ""), expanded=False):
            changed |= render_csm(row, key, kind, with_fv=fv_req,
                                  sheet=SHEET_BY_STRATEGY.get(strategy, ""))
    elif lukacs.fv_applicable(strategy):
        # Under 2 % är FV frivillig — proportionalitetsregeln. Men den ska gå
        # att öppna ändå: en liten position i ett case man vill räkna på är
        # inte ett skäl att stänga verktyget.
        open_fv = st.checkbox(
            "Räkna Lukacs FV ändå", value=bool(row.get("fv_manual")),
            key=f"fvman_{key}",
            help=f"FV krävs först över {ctl.FULL_WORK_MIN_PCT:g} % av totalen. "
                 f"Under det är den frivillig — och räknas inte in i "
                 f"köpgrinden.")
        if open_fv != bool(row.get("fv_manual")):
            row["fv_manual"] = open_fv
            changed = True
        if open_fv:
            with st.expander("💵 Lukacs FV — fair value", expanded=True):
                changed |= lukacs_ui.render_fv(row, key, sheet=SHEET_BY_STRATEGY.get(strategy, ""))
    if req == {ctl.SEC_STRATEGY}:
        st.caption("Proportionalitetsregeln: den här strategin behöver ingen "
                   "AQS eller CSM. Kryssa emissionsrisk om DS ska visas.")
    return changed


# ── Ark utan egen positionsstorlek: det Scorecarden kräver (Arken våg 2, PR 10) ──
def csm_kind_of(row: dict, default: str = ctl.PRODUCER) -> str:
    """Typen CSM-blocket öppnas med: radens val när den finns, annars default — producent, som Scorecarden läser en
    rad utan val (scorecard.control_state). Då skriver render_csm aldrig Typ bara för att kortet öppnas."""
    k = (row or {}).get("csm_kind")
    return k if k in (ctl.PRODUCER, ctl.DEVELOPER) else default


def render_for_scorecard(row: dict, key: str, sections, strategy: str, own: str,
                         runway_years=None, runway_note: str = "") -> bool:
    """DS, AQS och CSM på ett kort utan egen positionsstorlek (Royalty C, Poängmodellen). Scorecarden kräver dem efter
    sin position (ctl.required_sections: DS alltid, AQS och CSM över FULL_WORK_MIN_PCT) och läser dem ur den här raden
    — samma renderare och expanders som render_all, ihopfällda. sections = blocken som ritas här; own = arkets egen dom,
    som inte räknar med dem. Inga förslag eller kryss ändras, och att rita skriver ingenting (CSM öppnas med radens
    egen Typ, csm_kind_of)."""
    sheet = SHEET_BY_STRATEGY.get(strategy, "")
    blocks = [s for s in (ctl.SEC_DS, ctl.SEC_AQS, ctl.SEC_CSM) if s in sections]
    if not blocks:
        return False

    def _names(xs: list) -> str:
        return xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} och {xs[-1]}"

    rest = [b for b in blocks if b != ctl.SEC_DS]
    when = (["DS krävs alltid"] if ctl.SEC_DS in blocks else []) + (
        [f"{_names(rest)} {'när' if ctl.SEC_DS in blocks else 'krävs när'} positionen där är över "
         f"{ctl.FULL_WORK_MIN_PCT:g} % av totalen"] if rest else [])
    # Thor och Copiloten läser dem också (review_link.control_findings: DS-låset, AQS i PASS-bandet och CSM:s
    # Bear-flagga fäller där) — det är bara arkets egen dom som inte räknar med dem.
    st.caption(f"Scorecarden läser {_names(blocks)} härifrån: {', '.join(when)}. {own} räknar inte med dem, "
               f"men Thor och Copiloten gör det.")
    changed = False
    if ctl.SEC_DS in blocks:
        with st.expander("🧪 DS — utspädningsrisk", expanded=False):
            changed |= render_ds(row, key, runway_years, sheet=sheet, runway_note=runway_note)
    if ctl.SEC_AQS in blocks:
        with st.expander("⛏ AQS — tillgångskvalitet", expanded=False):
            changed |= render_aqs(row, key, strategy=strategy)
    if ctl.SEC_CSM in blocks:
        with st.expander("📉 CSM — råvarukänslighet", expanded=False):
            changed |= render_csm(row, key, csm_kind_of(row), sheet=sheet)
    return changed
