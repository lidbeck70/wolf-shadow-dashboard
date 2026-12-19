"""
screens_ui.py — "Håven — senaste körning" i granskningsarken.

Visar träffarna från screens_scan.py (Gisten: screens.json) för ett ark och
låter användaren lägga in ett bolag som arkrad med ett klick. Arket äger
raden efteråt; inget skrivs över. Rena hjälpare (screen_rows, row_to_fields)
utan Streamlit så de går att testa.

Arken våg 1, PR 5b: kryssa för flera träffar och tryck "➕ Lägg in markerade (N)"
— samma rad som "➕ Lägg in" (arkets egen Håv-standard), ingen andra rad när
bolaget redan står i arket i någon form (review.quickadd.place), och sist på
samma klick Börsdatas tal som förslag (refresh_ui.fetch_many, högst 25). Bara i
sessionen — 💾 sparar.
"""
from __future__ import annotations

from typing import Callable, Optional

import streamlit as st

DIM, TEXT = "#8a8578", "#e8e4dc"


@st.cache_data(ttl=600, show_spinner=False)
def load_screens() -> dict:
    try:
        from gist_storage import load_blob
        d = load_blob("screens.json", None)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def screen_rows(blob: dict, key: str) -> tuple:
    """(rader, label, error, tidsstämpel) för en håv ur bloben."""
    s = ((blob or {}).get("screens") or {}).get(key) or {}
    ts = str((blob or {}).get("generated") or "")[:16].replace("T", " ")
    return (list(s.get("rows") or []), str(s.get("label") or key),
            s.get("error"), ts)


def row_to_fields(row: dict, key: str) -> dict:
    """Vad håven kan förifylla i respektive ark — bara sådant som är
    samma tal i arket (arket räknar allt annat själv). Råvaran gissas inte:
    branch_id följer med så att kortet kan föreslå den."""
    m = row.get("m") or {}
    out = {"ticker": str(row.get("ticker") or "").upper(),
           "name": str(row.get("name") or "")}
    if row.get("ins_id") is not None:
        out["ins_id"] = row["ins_id"]          # så sifferuppdateringen hittar bolaget
    if row.get("branch_id") is not None:
        out["branch_id"] = row["branch_id"]    # Börsdatas bransch: underlag för kortets råvaruförslag (thor.ticker)
    if key == "rule":
        if m.get("ev_ebitda") is not None:
            out["ev_ebitda"] = float(m["ev_ebitda"])
        if m.get("nd_ebitda") is not None:
            out["nd_ebitda"] = float(m["nd_ebitda"])
    elif key in ("durrett", "tiggre") and row.get("mcap_musd") is not None:
        out["mcap"] = float(row["mcap_musd"])
    elif key == "royalty" and m.get("ev_ebitda") is not None:
        out["ev_now"] = float(m["ev_ebitda"])
    return out


def sort_rows(rows: list, today: str) -> list:
    """Nya (first_seen = senaste körningen) först, sedan störst börsvärde."""
    return sorted(rows, key=lambda r: (
        0 if (r.get("first_seen") and r["first_seen"] == today) else 1,
        -(r.get("mcap_musd") or 0), str(r.get("ticker") or "")))


def add_marked(key: str, picks: list, on_add: Callable[[dict], object], sheet: str, data: dict,
               note: str = "") -> str:
    """'➕ Lägg in markerade': varje markerad träff som "➕ Lägg in" gör den (on_add, arkets Håv-standard) — utom när
    bolaget redan står i arket i någon form (review.quickadd.place: 'BOL' för BOL.ST, eller en rad som kan vara
    bolaget). Sist på samma klick Börsdatas tal för de nya raderna (refresh_ui.fetch_many — bara Börsdata, högst 25,
    bara sessionen). on_add returnerar raden (dict eller CompanyInput). Returnerar kvittot (escapat)."""
    import refresh_ui
    from review import catalog as cat
    from review import quickadd as qa
    stores = {cat.SHEETS[sheet].store: data}
    added, new, skipped = [], [], []
    for r in picks:
        fields = row_to_fields(r, key)
        t = fields["ticker"]
        state, on = qa.place(sheet, t, stores)
        if state != qa.MISSING:
            skipped.append(f"{t} (står som '{on}')" if on and on != t else t)
            continue
        row = on_add(fields)
        added.append(t)
        if row is not None:
            new.append(row)
    text = (f"{len(added)} bolag inlagda i {cat.SHEETS[sheet].label} (i sessionen — 💾 sparar): {', '.join(added)}."
            if added else "Inga bolag inlagda.")
    if added and note:
        text += " " + note
    if skipped:
        text += f" Fanns redan i arket, inte inlagda igen: {', '.join(skipped)}."
    if new:
        text += " " + refresh_ui.many_text(refresh_ui.fetch_many(sheet, new))
    return text.replace("$", "\\$")


def render_screen_section(key: str, existing: set, on_add: Callable[[dict], None],
                          key_prefix: Optional[str] = None, sheet: Optional[str] = None,
                          data: Optional[dict] = None, note: str = "") -> None:
    """Expander med håvens träffar och en knapp per rad. Med sheet (katalogens ark: 'rule', 'royalty', 'sprott',
    'durrett', 'tiggre', 'confidence') och data (arkets lager i sessionen) även en kryssruta per träff och
    "➕ Lägg in markerade (N)" (add_marked); note = vad Håvens standard sätter (Royalty C: nivå 2)."""
    blob = load_screens()
    rows, label, error, ts = screen_rows(blob, key)
    kp = key_prefix or key
    title = f"🕸 Håven — {label}: {len(rows)} träffar" + (f" · {ts}" if ts else "")
    done = st.session_state.pop(f"scr_done_{kp}", None)       # kvittot efter "Lägg in markerade", en gång
    if done:
        st.success(done)
    with st.expander(title, expanded=False):
        crit = ((blob.get("screens") or {}).get(key) or {}).get("criteria")
        if crit:
            st.caption(f"Körs schemalagt i Börsdata-API:t (screens_scan.py) med "
                       f"kriterierna: {crit}.")
        if error:
            st.warning(error)
            return
        if not blob:
            st.caption("Ingen körning i Gisten ännu — scheduled-scan-workflowen fyller den.")
            return
        if not rows:
            st.caption("Inga träffar just nu.")
            return
        today = str(blob.get("generated") or "")[:10]
        new = [r for r in rows if r.get("first_seen") and r["first_seen"] == today]
        if new:
            st.markdown(f"<span style='color:#2d8a4e;font-weight:700;'>NYA i senaste körningen "
                        f"({len(new)}):</span> <span style='color:{DIM};'>"
                        f"{' · '.join(str(r.get('ticker') or '').upper() for r in new)}</span>",
                        unsafe_allow_html=True)
        q = st.text_input("Filtrera (ticker eller namn)", key=f"scr_q_{kp}",
                          placeholder="t.ex. KDK eller copper").strip().lower()
        shown = sort_rows(rows, today)
        if q:
            shown = [r for r in shown
                     if q in str(r.get("ticker") or "").lower()
                     or q in str(r.get("name") or "").lower()]
            st.caption(f"{len(shown)} av {len(rows)} matchar.")
        bulk = sheet is not None and isinstance(data, dict)
        if bulk:
            picks = [r for r in shown if str(r.get("ticker") or "").upper() not in existing
                     and st.session_state.get(f"scr_pick_{kp}_{str(r.get('ticker') or '').upper()}")]
            if st.button(f"➕ Lägg in markerade ({len(picks)})", key=f"scr_addsel_{kp}", disabled=not picks):
                st.session_state[f"scr_done_{kp}"] = add_marked(key, picks, on_add, sheet, data, note)
                st.rerun()
            st.caption("Kryssa för bolagen: de läggs in som med ➕ Lägg in, och talen hämtas direkt ur Börsdata "
                       "(högst 25) — förslag på korten, inget sparas förrän 💾." + (f" {note}" if note else ""))
        for r in shown:
            t = str(r.get("ticker") or "").upper()
            is_new = bool(r.get("first_seen")) and r["first_seen"] == today
            m = r.get("m") or {}
            bits = [f"{r.get('mcap_musd'):,.0f} MUSD" if r.get("mcap_musd") else None,
                    f"skuld/EBITDA {m['nd_ebitda']:g}" if m.get("nd_ebitda") is not None else None,
                    f"EV/EBITDA {m['ev_ebitda']:g}" if m.get("ev_ebitda") is not None else None,
                    f"P/B {m['pb']:g}" if m.get("pb") is not None else None,
                    f"P/S {m['ps']:g}" if m.get("ps") is not None else None,
                    f"brutto {m['gross_margin']:g} %" if m.get("gross_margin") is not None else None,
                    f"EBIT {m['ebit_margin']:g} %" if m.get("ebit_margin") is not None else None]
            c1, c2 = st.columns([4, 1])
            badge = ("<span style='background:#2d8a4e;color:#fff;font-size:0.68rem;"
                     "padding:1px 6px;border-radius:3px;margin-right:6px;'>NY</span>"
                     if is_new else "")
            since = (f" · sedan {r['first_seen']}" if r.get("first_seen") and not is_new else "")
            c1.markdown(
                f"{badge}<span style='color:{TEXT};font-weight:700;'>{t}</span> "
                f"<span style='color:{DIM};'>{r.get('name', '')}{since} · "
                f"{'Norden' if r.get('universe') == 'nordic' else 'Globalt'} · "
                f"{' · '.join(b for b in bits if b)}</span>"
                + (f"<br><span style='color:#d4943a;font-size:0.78rem;'>"
                   f"{' · '.join(r.get('notes') or [])}</span>" if r.get("notes") else ""),
                unsafe_allow_html=True)
            if t in existing:
                c2.caption("I arket")
                continue
            # kryssrutan bredvid knappen (inte ovanför — raden blev dubbelt så hög på datorn); "I arket" ersätter båda
            box = c2.container(horizontal=True, vertical_alignment="center", gap="small") if bulk else c2
            if bulk:
                box.checkbox("Markera", key=f"scr_pick_{kp}_{t}")
            if box.button("➕ Lägg in", key=f"scr_add_{kp}_{t}"):
                on_add(row_to_fields(r, key))
                st.rerun()
