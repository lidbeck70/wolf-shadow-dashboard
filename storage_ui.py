"""
storage_ui.py — sparraden som varje flik ritar.

En knapp, en osparat-varning och ett kvitto med committ-id. Skriven en gång
så att alla flikar beter sig likadant och ingen kan råka spara tyst.

På ARKEN-arken (lagren i review/routing.STORE_LABEL) får raden en andra knapp,
"💾 Spara alla (N)", när ett ANNAT ARKEN-lager också har osparade ändringar:
ett klick sparar alla med samma sparning som varje sidas 💾 (storage.save_many),
kvitto eller fel per ark. Aldrig holdings eller andra lager, aldrig utan klick.
Ett lager vars läsning misslyckades räknas inte — raden namnger det i stället.
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

import storage
from ui.tokens import MUTED          # sparradens rad: 8:1 — DIM är bara för text ≥14 px

GREEN, AMBER, RED, DIM = "#2d8a4e", "#d4943a", "#c44545", "#8a8578"


def _store_labels() -> dict:
    """review/routing.STORE_LABEL — eller {} om ARKEN-paketet inte går att läsa.

    Sent importerad: routing → catalog → arksidorna, som importerar oss. Importen får aldrig fälla sparraden:
    wolf_panel tål att en arkmodul inte går att läsa (bara den fliken faller bort), och då ska 💾 Spara ritas
    som vanligt på varje sida — utan "💾 Spara alla", som inte kan veta vilka lager som är ARKEN-lager.
    """
    try:
        from review.routing import STORE_LABEL
    except Exception:                                   # ImportError, eller ett fel i en arkmoduls toppnivå
        return {}
    return STORE_LABEL


def _blocked(name: str) -> Optional[str]:
    """Läsfelet som stänger lagrets 💾 Spara (samma villkor som sparraden) — None om lagret går att spara."""
    return storage.load_failed(name) or storage.load_error(name)


def _arken(name: str) -> tuple:
    """(sparbara, spärrade) — [(lager, namn i klartext)] för "💾 Spara alla", sidans eget lager med.

    Båda tomma om sidans lager inte är ett ARKEN-lager eller inget ANNAT sparbart ARKEN-lager är osparat. Byggt ur
    storage.dirty_stores() ∩ review/routing.STORE_LABEL — bara lager som faktiskt laddats och ändrats i sessionen,
    aldrig holdings eller andra lager. Ett lager vars läsning misslyckades är spärrat: dess 💾 Spara är avstängd och
    save_session vägrar det, så knappen räknar det inte och försöker aldrig — raden namnger det i stället.
    """
    dirty = storage.dirty_stores()
    if not any(s != name for s in dirty):               # vanligast: inget annat osparat — routing laddas inte ens
        return [], []
    labels = _store_labels()
    if name not in labels:
        return [], []
    arken = [(s, labels[s]) for s in dirty if s in labels]
    savable = [(s, lbl) for s, lbl in arken if not _blocked(s)]
    if not any(s != name for s, _lbl in savable):
        return [], []
    return savable, [(s, lbl) for s, lbl in arken if _blocked(s)]


def arken_dirty(name: str) -> list:
    """[(lager, namn i klartext)] som "💾 Spara alla" sparar: de osparade ARKEN-lagren som går att spara, sidans
    eget med. Tom lista när knappen inte ska synas (se _arken)."""
    return _arken(name)[0]


def _save_all(labels: dict) -> tuple:
    """Klicket på "💾 Spara alla": storage.save_many för lagren → (kvitton, fel), en rad per ark."""
    done, failed = storage.save_many(list(labels))
    ok = []
    for s in done:
        info = storage.last_saved(s) or {}
        ok.append(f"Sparat: {labels[s]}" + (f" — commit {info['sha']}" if info.get("sha") else ""))
    fail = [f"SPARNINGEN MISSLYCKADES — {labels.get(s, s)}: {exc}\n\nÄndringarna i {labels.get(s, s)} finns kvar "
            f"i sessionen men är INTE sparade." for s, exc in failed]
    return ok, fail


def _all_key(key: str) -> str:
    """Nyckeln för "💾 Spara alla": arken_saveall_<sida>. Utanför prefixet save_, så skalets osparat-regel och
    snackens scrollmål (ui/shell.SAVE_DIRTY) fortsätter att peka på 💾 Spara."""
    return "arken_saveall_" + (key[len("save_"):] if key.startswith("save_") else key)


def save_bar(name: str, label: str = "", key: Optional[str] = None) -> bool:
    """Ritar sparraden för ett lager. Returnerar True om något sparades.

    Anropas överst i fliken, efter storage.session_load().
    """
    key = key or f"save_{name}"
    err = storage.load_failed(name) or storage.load_error(name)   # läsfelet står kvar till omladdning
    if err:
        st.error(f"Kunde inte läsa sparad data för {label or name}: {err}\n\n"
                 f"Fliken visar tom data. Spara INTE förrän det här är löst — "
                 f"en sparning skulle skriva över det som ligger i GitHub.")

    # "💾 Spara alla" bara på ARKEN-arken, när ett annat sparbart ARKEN-ark också är osparat
    all_key = _all_key(key)
    arken, blocked = _arken(name)
    all_ok, all_fail = [], []
    if arken and st.session_state.get(all_key):
        # Klicket på "💾 Spara alla" (knappens värde från klicket) hanteras INNAN raden ritas: då visar 💾 Spara,
        # räknaren och osparat-raden läget efter sparningen redan i den här omritningen. Samma tidpunkt som förut —
        # överst i fliken, före arkets widgets — och ingen st.rerun(), som skulle släppa widgetarna under raden.
        all_ok, all_fail = _save_all(dict(arken))
        arken, blocked = _arken(name)
    dirty = storage.is_dirty(name)
    saved = False
    ok_msg = fail_msg = ""

    # EN rad (LIDSKJALV §3.5.17): [💾 Spara]  Inga osparade ändringar · senast 16:40 UTC — samma logik som förut,
    # kvittot och felet under raden i stället för i en smal kolumn. På ARKEN-arken kan [💾 Spara alla (N)] stå bredvid.
    with st.container(horizontal=True, vertical_alignment="center", key=f"{key}_row"):
        if st.button("💾 Spara", key=key, type="primary" if dirty else "secondary",
                     disabled=bool(err)):
            try:
                result = storage.save_session(name)
                ok_msg = f"Sparat — commit {result.short_sha}"
                saved = True
            except storage.StorageError as exc:
                fail_msg = (f"SPARNINGEN MISSLYCKADES: {exc}\n\n"
                            f"Ändringarna finns kvar i sessionen men är INTE "
                            f"sparade. Lämna inte fliken förrän det är löst.")

        # Bredvid 💾 Spara: alla osparade ARKEN-ark på ett klick. Alltid sekundär — inom sparraden målar skalet
        # primärknappar bärnsten och snacken scrollar till dem, och det ska fortsatt bara gälla 💾 Spara (snacken
        # scrollar hit bara när sidan saknar ett osparat 💾 Spara, ui/shell.SAVE_ALL). Ingen
        # help=: den syns inte på telefonen och omslaget tar knappen ur panelens knappstil — arken står i raden.
        # Returvärdet läses inte: klicket är redan hanterat ovan (en kvarstående knapp efter ett nätfel sparar inte
        # en gång till i samma omritning).
        if arken:
            st.button(f"💾 Spara alla ({len(arken)})", key=all_key, type="secondary")

        if saved:
            pass
        elif dirty:
            st.markdown(
                f"<div style='color:{AMBER};font-size:13px;line-height:1.3;'>"
                f"⚠️ Du har osparade ändringar.</div>",
                unsafe_allow_html=True)
        else:
            info = storage.last_saved(name)
            when = (f" · senast <span style=\"font-family:'JetBrains Mono',monospace;\">{info['when'][11:16]}</span> UTC"
                    if info else "")
            st.markdown(
                f"<div style='color:{MUTED};font-size:13px;line-height:1.3;'>"
                f"Inga osparade ändringar{when}</div>",
                unsafe_allow_html=True)
        if arken:                                       # vilka ark knappen sparar utöver sidans — syns på telefonen
            others = [lbl for s, lbl in arken if s != name]
            # ett ark som inte gick att läsa räknas inte — det står här, så räknaren och "Spara INTE" inte krockar
            locked = (f"<div style='color:{AMBER};font-size:13px;line-height:1.3;'>"
                      f"Kan inte sparas (läsfel): {', '.join(lbl for _s, lbl in blocked)}</div>" if blocked else "")
            st.markdown(
                f"<div style='color:{MUTED};font-size:13px;line-height:1.3;'>"
                f"Osparat i andra ark: {', '.join(others)}</div>{locked}",
                unsafe_allow_html=True)

    if ok_msg:
        st.success(ok_msg)
        st.toast("Sparat", icon="💾")
    if fail_msg:
        st.error(fail_msg)
    if all_ok:                                          # kvitto per ark, ett fel per ark som inte sparades
        st.success("\n\n".join(all_ok))
        st.toast("Sparat", icon="💾")
    for msg in all_fail:
        st.error(msg)
    return saved or bool(all_ok)


def footer() -> None:
    """Sidfotsraden: senast sparad, och vad som ligger osparat."""
    dirty = storage.dirty_stores()
    saved = storage.saved_stores()
    if not dirty and not saved:
        return

    parts = []
    for store, info in saved:
        parts.append(f"{store} {info['when'][11:16]} UTC ({info['sha']})")
    line = " · ".join(parts) if parts else "inget sparat i den här sessionen"

    st.markdown("<hr style='border-color:rgba(138,133,120,0.2);margin:18px 0 6px;'>",
                unsafe_allow_html=True)
    st.markdown(
        f"<div style='color:{DIM};font-size:0.72rem;'>Senast sparad: {line}</div>",
        unsafe_allow_html=True)
    if dirty:
        st.markdown(
            f"<div style='color:{AMBER};font-size:0.75rem;'>⚠️ Osparade "
            f"ändringar i: {', '.join(dirty)} — spara innan du lämnar "
            f"panelen.</div>", unsafe_allow_html=True)


def diagnostics() -> None:
    """Konfigurationskoll — visas i en expander så den går att felsöka från appen."""
    with st.expander("🔌 Lagring — status och konfiguration", expanded=False):
        for level, text in storage.check_config():
            if level == "error":
                st.error(text)
            elif level == "warning":
                st.warning(text)
            else:
                st.caption(text)
        st.caption("Data ligger i data/<flik>.json i repot. Varje sparning är "
                   "en commit, så historiken visar exakt vad som ändrades och "
                   "när.")
