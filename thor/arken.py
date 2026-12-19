"""
thor/arken.py — Arken-fliken i Thors analysblock: vad arken säger om bolaget, bara läsning.

  Granskningarna   Rick Rule / Royalty / Poängmodell / Tiggre / Insider → PASS/MANUAL/FAIL och underlaget
  Motorerna        Confidence-raden, Durrett-motorn (kvalitet, risk, uppsida, röda flaggor, katalysatorer) och Wolf
                   Asymmetry (hävstång, säkerhetsmarginal, break-even) — räknade ur Confidence/Durrett-arket
  Scorecardet      köpgrindens sju kryss, luckorna och READY/NO TRADE
  Insiderklustret  dagens rad ur insider_scan (poäng, status, insiders, roll, kurs, stopp)
  Registret        öppna och stängda positioner, journalens affärer och Copilotens loggade anteckningar
  Underlaget       "📋 Underlag till ChatGPT": strategins ark, arken bolaget finns i, Durrett och scorecardet som
                   Excel/CSV med prompten (review.chatgpt_ui) — det som saknas för köpbeslut först — och svaret
                   tillbaka: varje rad skrivs i arket den hör till (review.routing), efter granskning och "Skriv in";
                   kvittot har 💾 för de berörda arken
"Finns inte i arket → lägg in" med knappar till arken. Knapparna öppnar arket med bolaget i fokus (review.focus) —
Durrett och Sprott på rätt modell i Poängmodellen, och 🧭 Durrett (10-stegsarket) som egen knapp. "➕ Lägg in i <ark>"
(Arken våg 1, PR 5b) för strategins ark där bolaget saknas: raden in i sessionen (review.quickadd — ingen andra rad när
en bar eller suffixad form står där; Royalty C får nivå 2, sagt rakt ut), Börsdatas tal som förslag
(refresh_ui.fetch_many) och sedan samma brygga som arkknapparna. Utöver importen och det klicket skrivs ingenting här
— 💾 i arket sparar; samma data som arken själva visar.
"""

from __future__ import annotations

from datetime import date
from html import escape
from typing import Callable, Optional

import pandas as pd

from thor import cards
from thor import dossier as td
from thor import registry as reg
from thor.ticker import Ticker
from ui.tokens import AMBER, CYAN, DIM, GREEN, GREY, RED, TEXT


def _title(st, text: str) -> None:
    st.markdown(f"<div style='color:{CYAN};font-size:0.72rem;letter-spacing:0.1em;margin-top:10px;'>{escape(text)}</div>",
                unsafe_allow_html=True)


def _block(name: str, fn: Callable, note: Callable) -> None:
    try:
        fn()
    except Exception as exc:
        note(f"{name} kunde inte läsas: {exc}")


def insider_cluster(blob: Optional[dict], ticker: str) -> Optional[dict]:
    """Dagens insiderrad för aktien ur insider_scan.json (någon av tickerns former), eller None."""
    forms = set(td.forms(ticker))
    for c in (blob or {}).get("clusters") or []:
        if isinstance(c, dict) and str(c.get("ticker") or "").strip().upper() in forms:
            return c
    return None


def company_for(store: Optional[dict], ticker: str, forms: Optional[list] = None):
    """CompanyInput ur Confidence/Durrett-arket för någon av tickerns arkformer, eller None. forms = formerna
    dossiern matchade arken på (sheets["sheet_forms"]); annars td.sheet_forms — en bar 'EQX' är inte EQX.TO."""
    from confidence import store as cs
    data = cs.normalize(dict(store or {}))
    for f in forms or td.sheet_forms(ticker):
        c = cs.get(data, f)
        if c is not None:
            return c
    return None


def export_sheets(sheets: dict, strategy: str = "") -> list:
    """Arken underlaget till ChatGPT täcker: strategins ark (en tom mall om bolaget inte finns där), de ark bolaget
    finns i, Durrett/Confidence-arket och scorecardet. Tom lista när aktien varken har ark eller arkstrategi."""
    from thor.dom import REVIEW_KEYS
    reviews = (sheets or {}).get("reviews") or {}
    keys = REVIEW_KEYS.get(strategy, ())
    out = [k for k in keys if k in reviews] or list(keys[:1])
    out += [k for k in reviews if k not in out]
    if (sheets or {}).get("confidence"):
        out.append("confidence")
    if (sheets or {}).get("scorecard"):
        out.append("scorecard")
    return out


def _dom_text(st, ident: Ticker, strategy: str, sheets: dict) -> str:
    """Arkens dom i klartext (dom.dom_prompt) med cykeldatan Regim-fliken senast läste för aktien. Tom utan den —
    här läses ingen cykeldata på nytt, och en dom utan den kunde säga något annat än Regim-fliken."""
    try:
        from thor import dom
        saved = st.session_state.get(dom.CTX_STATE) or {}
        if strategy not in dom.REVIEW_KEYS or saved.get("ticker") != ident.yf:
            return ""
        d = dom.judge(strategy, sheets, saved.get("ctx"), ident.yf, held=bool((sheets or {}).get("positions")))
        return dom.dom_prompt(d, ident.yf, ident.name)
    except Exception:
        return ""


def _export(st, ident: Ticker, sheets: dict, stores: Optional[dict], strategy: str,
            sheet_map: Optional[dict] = None) -> None:
    keys = export_sheets(sheets, strategy)
    if not keys:
        return
    from review import chatgpt_ui
    chatgpt_ui.render_export(ident.yf, stores, keys, key=f"thor_{ident.yf}", name=ident.name,
                             strategy=reg.label(strategy) if reg.get(strategy) else "",
                             dom_text=_dom_text(st, ident, strategy, sheets), blob=None,
                             sheet_map=sheet_map)       # samma arkformer som dossiern ovan (T13)


def form_notes(ident: Ticker, sheets: dict) -> list:
    """Noteringarna om arkformerna (HTML): rader på aktiens kortnamn som räknas som en annan notering, och arkens
    bara former en nordisk sida matchade utan registrets karta. Inget försvinner tyst."""
    out = []
    away = (sheets or {}).get("elsewhere") or []
    if away:
        out.append(f"Visas inte på {escape(ident.yf)}: {escape(', '.join(away), quote=False)}. En ticker utan "
                   f"börssuffix räknas som amerikansk i panelen — är det samma bolag, skriv om raden som "
                   f"{escape(ident.yf)}.")
    bare = ", ".join("'" + f + "'" for f in (sheets or {}).get("ambiguous") or [])
    if bare:
        out.append(f"Registrets tickerkarta saknas, så arkraderna {escape(bare, quote=False)} matchas här på "
                   f"kortnamnet — de kan gälla ett annat bolag med samma ticker ('TEL' är TE Connectivity, inte "
                   f"Telenor TEL.OL).")
    return out


DURRETT_10 = "review/durrett"       # 🧭 Durrett — 10-stegsarket (data/confidence.json)


def sheet_buttons(links: dict, sheets: dict) -> list:
    """[(nyckel, etikett, sökväg, extra fält)] för arkknapparna: de tre första arken alltid, övriga när bolaget finns
    där, och 🧭 Durrett när Durrett-granskningen eller Durrett/Confidence-arket har bolaget. extra sätter
    Poängmodellens modellväljare, så "Durrett →" öppnar Durrett-delen där granskningen bor."""
    import scoring
    reviews = (sheets or {}).get("reviews") or {}
    out = []
    for i, (key, path) in enumerate((links or {}).items()):
        if key in reviews or i < 3:
            extra = {scoring.WHICH_KEY: scoring.WHICH_FOR[key]} if key in scoring.WHICH_FOR else None
            out.append((key, f"{reg.label(key) if reg.get(key) else key.title()} →", path, extra))
    if "durrett" in reviews or (sheets or {}).get("confidence"):
        out.append(("durrett10", "🧭 Durrett →", DURRETT_10, None))
    return out


def render(st, data: dict, ident: Ticker, sheets: dict, cands: list, links: dict, jump: Callable,
           stores: Optional[dict] = None, strategy: str = "") -> None:
    from ui.components import note
    if not sheets.get("found"):
        note(f"{ident.yf} finns inte i något ark än. Ordningen är screener → granskning → köp: lägg in bolaget i "
             f"rätt ark först.")
    for line in form_notes(ident, sheets):
        note(line)
    _block("Granskningarna", lambda: _reviews(st, sheets), note)
    if sheets.get("confidence"):
        _title(st, "CONFIDENCE · DURRETT · WOLF ASYMMETRY")
        _block("Motorerna", lambda: _engines(st, ident, sheets, note), note)
    if sheets.get("scorecard"):
        _title(st, "SCORECARDET")
        _block("Scorecardet", lambda: _scorecard(st, ident, sheets), note)
    cluster = insider_cluster((data or {}).get("insider"), ident.yf)
    if cluster:
        _title(st, "INSIDERKLUSTRET")
        _block("Insiderklustret", lambda: _insider(st, cluster), note)
    _block("Registret", lambda: _register(st, sheets, note), note)
    smap = (data or {}).get("sheet_map")
    _block("Underlaget till ChatGPT", lambda: _export(st, ident, sheets, stores, strategy, smap), note)
    from review.focus import FOCUS, FORMS
    # arket öppnar på samma rad som dossiern läste: formerna följer med fokus ('TEL' är inte Telenor TEL.OL)
    forms = {FORMS: {"ticker": ident.yf, "forms": list(sheets.get("sheet_forms") or [])}}
    _block("Lägg in", lambda: _add_buttons(st, ident, sheets, strategy, links, jump, forms, note), note)
    cols = st.columns(3)
    for i, (key, label, path, extra) in enumerate(sheet_buttons(links, sheets)):
        cols[i % 3].button(label, key=f"thor_sheet_{key}", on_click=jump,
                           args=(path, FOCUS, ident.yf, {**(extra or {}), **forms}), width="stretch")


def add_targets(strategy: str, sheets: dict) -> list:
    """Strategins granskningsark (thor.dom.REVIEW_KEYS) där dossiern inte hittade bolaget — de som kan få
    '➕ Lägg in i <ark>'. Ren funktion."""
    from thor.dom import REVIEW_KEYS
    reviews = (sheets or {}).get("reviews") or {}
    return [k for k in REVIEW_KEYS.get(strategy, ()) if k not in reviews]


def here_text(ticker: str, on: str, label: str) -> str:
    """Varför '➕ Lägg in i <ark>' saknas när arket redan har en rad som räknas som samma notering (review.routing:
    'BOL.ST' för BOL.OL) fast dossiern inte visar den. Oescapad text."""
    t, o = str(ticker or "").strip().upper(), str(on or "").strip().upper()
    if o and o != t:
        return (f"{label} har raden '{o}', som räknas som samma notering som {t} — därför läggs ingen ny rad in "
                f"härifrån. Öppna arket och kolla raden.")
    return f"{t} står redan i {label} — öppna arket."


def _add_buttons(st, ident: Ticker, sheets: dict, strategy: str, links: dict, jump: Callable, forms: dict,
                 note: Callable) -> None:
    """'➕ Lägg in i <ark>' (thor_add_<ark>) för strategins ark där bolaget saknas. review.quickadd.place läser
    arket i sessionen: står bolaget där på en bar eller suffixad form ritas ingen knapp, och kan en rad vara bolaget
    utan registrets karta sägs det i stället. Klicket: raden in i sessionen (quickadd.add), Börsdatas tal som förslag
    (refresh_ui.fetch_many), kvittot till arket och bryggan dit med bolaget i fokus. Att rita skriver ingenting."""
    keys = add_targets(strategy, sheets)
    if not keys:
        return
    import copy

    import review_link
    import storage
    from review import catalog as cat
    from review import quickadd as qa
    shown = []
    for k in keys:
        sheet = cat.SHEETS[k]
        err = storage.load_failed(sheet.store)
        if err:
            note(escape(f"{sheet.label} kunde inte läsas i den här sessionen ({err}) — ladda om sidan innan "
                        f"{ident.yf} läggs in där.", quote=False))
            continue
        data = storage.session_load(sheet.store, copy.deepcopy(review_link.STORE_DEFAULTS[sheet.store]))
        state, on = qa.place(k, ident.yf, {sheet.store: data})
        if state == qa.MAYBE:
            note(escape(qa.maybe_text(ident.yf, on, sheet.label).replace("\\$", "$"), quote=False))
        elif state == qa.HERE:                          # dossiern läste inte raden, men arket har bolaget
            note(escape(here_text(ident.yf, on, sheet.label), quote=False))
        elif state == qa.MISSING:
            shown.append((k, sheet, data))
    if not shown:
        return
    _title(st, "LÄGG IN I ARKEN")
    cols = st.columns(3)
    for i, (k, sheet, data) in enumerate(shown):
        if cols[i % 3].button(f"➕ Lägg in i {sheet.label}", key=f"thor_add_{k}", width="stretch"):
            _add_click(st, ident, k, sheet, data, links, jump, forms)
    tail = "Raden läggs in i sessionen med namn och Börsdata-id ur registret, och Börsdatas tal hämtas som förslag — " \
           "inget sparas förrän 💾 i arket."
    if any(k == "royalty" for k, *_ in shown):
        tail = f"Royalty C: {qa.level_note()} " + tail
    note(escape(tail, quote=False))


def _add_click(st, ident: Ticker, key: str, sheet, data: dict, links: dict, jump: Callable, forms: dict) -> None:
    """Klicket på '➕ Lägg in i <ark>': raden in i arkets lager i sessionen, talen ur Börsdata (högst en rad, bara
    sessionen), kvittot till arket (visas där en gång) och samma brygga som arkknapparna."""
    import refresh_ui
    import scoring
    from review import quickadd as qa
    from review.focus import FOCUS
    row, text = qa.add(key, data, ident.yf, name=ident.name or "")
    st.session_state[sheet.store] = data
    try:
        many = refresh_ui.many_text(refresh_ui.fetch_many(key, [row])).replace("$", "\\$")
    except Exception as exc:                            # hämtningen är en hjälp — raden ligger kvar ändå
        many = f"Inga tal hämtade: {exc}".replace("$", "\\$")
    qa.set_receipt(key, f"{text} {many}".strip())
    extra = {scoring.WHICH_KEY: scoring.WHICH_FOR[key]} if key in scoring.WHICH_FOR else {}
    jump(links.get(key) or "", FOCUS, ident.yf, {**extra, **forms})
    st.rerun()


def _reviews(st, sheets: dict) -> None:
    for key, rev in (sheets.get("reviews") or {}).items():
        st.markdown(cards.review_card(key, rev), unsafe_allow_html=True)
        details = []
        try:
            import review_link
            details = review_link.detail_lines(key, rev.get("row") or {})
        except Exception:
            details = []
        if details:
            with st.expander(f"Underlaget i {rev.get('sheet') or key}", expanded=False):
                for line in details:
                    st.caption(line.strip())


def _engines(st, ident: Ticker, sheets: dict, note) -> None:
    conf = sheets.get("confidence") or {}
    st.markdown(cards.chip(f"{conf.get('name') or ident.yf} · {conf.get('commodity') or '—'} · {conf.get('stage') or ''}".strip(" ·"),
                           AMBER, filled=True), unsafe_allow_html=True)
    try:
        import scorecard
        line = scorecard.engine_summary(ident.yf)
    except Exception:
        line = None
    if line:
        st.markdown(f"<div style='color:{TEXT};font-size:0.8rem;margin:4px 0;'>{escape(line)}</div>", unsafe_allow_html=True)
    company = company_for(sheets.get("confidence_store"), ident.yf, sheets.get("sheet_forms"))
    if company is None:
        note("Bolaget finns i arket men raden gick inte att läsa som CompanyInput.")
        return
    items = []
    try:
        from engines.durrett.engine import analyze as durrett_analyze
        d = durrett_analyze(company, today=date.today())
        q = getattr(d.quality_score, "value", None)
        items.append(("Durrett kvalitet", f"{q:.0f}/100" if q is not None else "—",
                      GREY if q is None else GREEN if q >= 70 else AMBER if q >= 50 else RED,
                      f"risk {d.risk_level}" + (f" · data {d.data_confidence:.0f} %" if d.data_confidence is not None else "")))
        up = d.upside_multiple
        items.append(("Uppsida", f"{up:.1f}×" if up is not None else "—", GREEN if up and up >= 3 else AMBER if up else GREY,
                      " · ".join(x for x in (f"FV {d.fair_value_per_share:,.2f}" if d.fair_value_per_share is not None else "",
                                             f"{d.potential_upside_pct:+.0f} %" if d.potential_upside_pct is not None else "") if x)))
        flags = [f"{getattr(f, 'flag', f)} ({getattr(f, 'severity', '')})".replace(" ()", "") for f in d.red_flags or []]
        cats = [f"{getattr(c, 'name', c)}" + (f" · {getattr(c, 'expected', '')}" if getattr(c, "expected", "") else "") for c in d.catalysts or []]
    except Exception as exc:
        flags, cats = [], []
        items.append(("Durrett", "—", GREY, f"motorn: {exc}"))
    try:
        import asymmetry
        a = asymmetry.analyze(company)
        lev, saf, be = a.leverage, a.safety, a.break_even
        items.append(("Hävstång", f"{lev.score}/{lev.max}" if lev.score is not None else "—", AMBER, str(lev.metric or "")))
        items.append(("Säkerhetsmarginal", f"{saf.total:.0f}/{saf.max:.0f}" if saf.total is not None else "—", CYAN,
                      f"mätbart {saf.measurable_max:.0f}" if saf.measurable_max is not None else ""))
        items.append(("Break-even", f"{be.margin_pct:+.0f} %" if be.margin_pct is not None else "—",
                      GREEN if be.margin_pct is not None and be.margin_pct >= 30 else AMBER, str(be.band or "")))
        if a.base_upside_pct is not None:
            items.append(("Basuppsida", f"{a.base_upside_pct:+.0f} %", GREEN if a.base_upside_pct > 0 else RED,
                          f"justerad {a.adjusted_upside_pct:+.0f} %" if a.adjusted_upside_pct is not None else ""))
    except Exception as exc:
        items.append(("Wolf Asymmetry", "—", GREY, f"motorn: {exc}"))
    st.markdown(cards.kpi_row(items), unsafe_allow_html=True)
    if flags:
        st.markdown("".join(f"<div style='font-size:0.78rem;color:{TEXT};'><span style='color:{RED};'>⚑</span> {escape(f)}</div>"
                            for f in flags[:8]), unsafe_allow_html=True)
    if cats:
        st.markdown("".join(f"<div style='font-size:0.78rem;color:{TEXT};'><span style='color:{GREEN};'>▸</span> {escape(c)}</div>"
                            for c in cats[:8]), unsafe_allow_html=True)


def _scorecard(st, ident: Ticker, sheets: dict) -> None:
    from scorecard import GATE_BY_KEY, _shown, gate_state
    entries = sheets.get("scorecard_entries") or {}
    for k, raw in (sheets.get("scorecard") or {}).items():
        card = _shown(raw, entries.get(k))               # kortet som fliken visar det (strategin förvald)
        g = gate_state(card, entries.get(k))             # arkets riktiga rad — samma grind som 🎯 Scorecard-fliken
        word = "READY" if g.get("ready") else "NO TRADE"
        st.markdown(cards.chip(f"Scorecard: {word} · {card.get('strategy') or ''}".strip(" ·"), GREEN if g.get("ready") else AMBER,
                               filled=True), unsafe_allow_html=True)
        checks = {getattr(GATE_BY_KEY.get(key), "label", key): ("PASS" if ok else "FAIL", "") for key, ok in (g.get("checks") or {}).items()}
        if checks:
            st.markdown(cards.check_rows(checks), unsafe_allow_html=True)
        gaps = list(g.get("gaps") or []) + list(g.get("valuation_gaps") or []) + list(g.get("position_gaps") or [])
        if gaps:
            st.markdown("".join(f"<div style='font-size:0.76rem;color:{DIM};'>· {escape(str(x))}</div>" for x in gaps[:8]),
                        unsafe_allow_html=True)


def _insider(st, c: dict) -> None:
    score = c.get("score")
    status = str(c.get("status") or "")
    col = GREEN if status.upper().startswith("KÖP") and not c.get("chase") else AMBER
    items = [("Insider", f"{float(score):g}/10" if score is not None else "—", col, status),
             ("Insiders", f"{c.get('insiders') or '—'}", CYAN, str(c.get("role") or "")),
             ("Kurs nu", f"{c.get('price_now')}" if c.get("price_now") is not None else "—", TEXT,
              f"stopp {c.get('stop')}" if c.get("stop") is not None else ""),
             ("Klustersnitt", f"{c.get('cluster_avg')}" if c.get("cluster_avg") is not None else "—", AMBER,
              "passa — jagar kursen" if c.get("chase") else "")]
    st.markdown(cards.kpi_row(items), unsafe_allow_html=True)


def _register(st, sheets: dict, note) -> None:
    if sheets.get("positions"):
        _title(st, "POSITIONER")
        st.dataframe(pd.DataFrame([{"Hink": p.get("_bucket"), "Strategi": p.get("strategy"), "Antal": p.get("shares"),
                                    "Entry": p.get("entry_price"), "Datum": p.get("entry_date"), "Stopp": p.get("stop"),
                                    "Mål": p.get("target")} for p in sheets["positions"]]),
                     hide_index=True, use_container_width=True)
    if sheets.get("closed"):
        _title(st, "STÄNGDA POSITIONER")
        st.dataframe(pd.DataFrame([{"Strategi": p.get("strategy"), "Antal": p.get("shares"), "Entry": p.get("entry_price"),
                                    "In": p.get("entry_date"), "Exit": p.get("exit_price"), "Ut": p.get("exit_date"),
                                    "Skäl": p.get("exit_reason")} for p in sheets["closed"]]),
                     hide_index=True, use_container_width=True)
    if sheets.get("journal"):
        _title(st, "JOURNALEN")
        st.dataframe(pd.DataFrame([{"Strategi": t.get("strategy"), "In": t.get("entry_date"), "Ut": t.get("exit_date"),
                                    "Resultat %": t.get("pnl_pct"), "R": t.get("r_multiple"), "Skäl": t.get("exit_reason")}
                                   for t in sheets["journal"]]), hide_index=True, use_container_width=True)
    if sheets.get("copilot"):
        _title(st, "COPILOTENS ANTECKNINGAR")
        for e in sheets["copilot"][-5:]:
            parts = (e.get("date"), e.get("strategy"), f"entry {e.get('entry')}" if e.get("entry") else "",
                     f"stopp {e.get('stop')}" if e.get("stop") else "", f"mål {e.get('target')}" if e.get("target") else "")
            head = " · ".join(str(x) for x in parts if x)
            st.markdown(f"<div style='font-size:0.78rem;color:{TEXT};'><span style='color:{DIM};'>{escape(head)}</span>"
                        + (f" — {escape(str(e.get('note')))}" if e.get("note") else "") + "</div>", unsafe_allow_html=True)
