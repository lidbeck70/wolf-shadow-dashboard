"""
tests/test_save_all_arken.py — "💾 Spara alla (N)" i sparraden (ARKEN våg 1, PR 1).

Knappen står bredvid 💾 Spara på ARKEN-arken (lagren i review/routing.STORE_LABEL) när ett ANNAT ARKEN-lager också
har osparade ändringar. Ett klick sparar varje osparat ARKEN-lager med samma storage.save_session som sidornas 💾 —
aldrig holdings eller andra lager, aldrig utan klick. Ett lager vars läsning misslyckades räknas inte och försöks
aldrig (raden namnger det); storage.save_many vägrar det ändå och rapporterar. Går ARKEN-paketet inte att läsa
ritas 💾 Spara som vanligt, utan Spara alla. Kvittots 💾 i svarsimporten (review/chatgpt_ui._save_stores) går
genom samma storage.save_many, oförändrat.

Inget nätverk: storage.save_json och GitHub-läsningen är fejkade, och sessionen sätts upp med påhittade rader
(EXA.ST, EXB.TO, 'Exempel Guld AB').
"""
import os
import sys

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import storage  # noqa: E402

ROW = {"ticker": "EXA.ST", "name": "Exempel Guld AB"}
OTHER = {"ticker": "EXB.TO", "name": "Exempel Silver Corp"}


@pytest.fixture
def github(monkeypatch):
    """Fejkad GitHub: varje skrivning loggas, och ingen läsning eller skrivning lämnar processen."""
    writes: list = []

    def save_json(name, data, sha=None):
        writes.append(name)
        return storage.SaveResult(name=name, commit_sha=f"{name[:3]}1234567890",
                                  commit_url=f"https://example.invalid/{name}", when="2026-12-19T10:15:00+00:00")

    def no_network(*_a, **_k):
        raise AssertionError("inget nätverk i testerna")

    monkeypatch.setattr(storage, "save_json", save_json)
    monkeypatch.setattr(storage, "_get_file", no_network)
    return writes


def _seed(at, stores: dict) -> None:
    """stores = {lager: (osparad, läsfel)} — lagret ser ut som session_load lämnat det, med eller utan en ändring."""
    for name, (dirty, failed) in stores.items():
        data = {"rows": [dict(ROW)], "note": "ändrad" if dirty else ""}
        at.session_state[name] = data
        at.session_state[f"_storage_clean_{name}"] = storage._fingerprint({"rows": [dict(ROW)], "note": ""})
        at.session_state[f"_storage_meta_{name}"] = {"error": failed, "load_failed": failed, "saved": None,
                                                     "migrated": False}


def _page_app():
    import streamlit as st

    import storage_ui
    storage_ui.save_bar(st.session_state["_page"], st.session_state.get("_label", ""),
                        key=st.session_state.get("_key"))


def _run(stores: dict, page: str, label: str = "", key=None) -> AppTest:
    at = AppTest.from_function(_page_app, default_timeout=30)
    _seed(at, stores)
    at.session_state["_page"] = page
    at.session_state["_label"] = label
    at.session_state["_key"] = key
    at.run()
    assert not at.exception, at.exception
    return at


def _all_buttons(at) -> list:
    return [b for b in at.button if b.label.startswith("💾 Spara alla")]


def _text(at) -> str:
    return " ".join(m.value for m in at.markdown)


# ── När knappen syns ─────────────────────────────────────────────────────────
def test_hidden_when_no_other_arken_store_is_dirty(github):
    """Bara sidans eget ARKEN-lager osparat (plus holdings, som inte är ett ARKEN-lager) → ingen 💾 Spara alla."""
    at = _run({"tiggre": (True, None), "holdings": (True, None), "scorecard": (False, None),
               "producers": (False, None)}, "tiggre", "Tiggre")
    assert _all_buttons(at) == []
    assert [b.key for b in at.button] == ["save_tiggre"]
    assert "Osparat i andra ark" not in _text(at)
    at = _run({"tiggre": (False, None)}, "tiggre", "Tiggre")                     # inget osparat alls
    assert _all_buttons(at) == [] and [b.key for b in at.button] == ["save_tiggre"]
    assert github == []


@pytest.mark.parametrize("page", ["holdings", "swing", "alerts"])
def test_hidden_on_pages_whose_store_is_not_an_arken_store(github, page):
    """Holdings och andra lager får aldrig knappen — även när flera ARKEN-lager är osparade."""
    at = _run({page: (True, None), "tiggre": (True, None), "scorecard": (True, None)}, page, page)
    assert _all_buttons(at) == []
    assert [b.key for b in at.button] == [f"save_{page}"]
    assert "Osparat i andra ark" not in _text(at)
    assert github == []


def test_shown_next_to_save_with_the_arken_stores_by_name(github):
    at = _run({"tiggre": (True, None), "scorecard": (True, None), "confidence": (True, None),
               "holdings": (True, None), "producers": (False, None)}, "tiggre", "Tiggre")
    (btn,) = _all_buttons(at)
    assert btn.key == "arken_saveall_tiggre" and btn.label == "💾 Spara alla (3)"
    assert btn.proto.type == "secondary"                                          # 💾 Spara förblir primär/bärnsten
    assert not btn.help                                                           # arken står synligt i raden
    text = _text(at)
    assert "⚠️ Du har osparade ändringar." in text                               # sidans eget ark
    assert "Osparat i andra ark: Durrett / Confidence, Master Scorecard" in text  # och de andra, med namn
    assert "Holdings" not in text and "holdings" not in text and "Granskningsarken" not in text
    (row,) = list(at.main.children.values())                                      # i samma rad som 💾 Spara
    assert [b.key for b in row.button] == ["save_tiggre", "arken_saveall_tiggre"]
    assert "Osparat i andra ark" in " ".join(m.value for m in row.markdown)
    assert github == []


def test_shown_when_only_another_arken_store_is_dirty(github):
    """Sidans eget lager rent, ett annat ARKEN-lager osparat → knappen syns (räknar bara det osparade)."""
    at = _run({"scoring": (False, None), "insider": (True, None), "holdings": (True, None)}, "scoring",
              "Poängmodellen")
    (btn,) = _all_buttons(at)
    assert btn.key == "arken_saveall_scoring" and btn.label == "💾 Spara alla (1)"
    text = _text(at)
    assert "Inga osparade ändringar" in text and "Osparat i andra ark: Insiderbevakaren" in text
    assert "Holdings" not in text and "Poängmodellen" not in text
    assert at.button(key="save_scoring").proto.type == "secondary"


# ── Klicket ──────────────────────────────────────────────────────────────────
def test_one_click_saves_every_dirty_arken_store_once(github):
    at = _run({"tiggre": (True, None), "scorecard": (True, None), "confidence": (True, None),
               "holdings": (True, None), "producers": (False, None)}, "tiggre", "Tiggre")
    assert github == []
    at.button(key="arken_saveall_tiggre").click().run()
    assert not at.exception, at.exception
    assert sorted(github) == ["confidence", "scorecard", "tiggre"] and len(github) == 3   # en sparning per lager
    ok = " ".join(s.value for s in at.success)
    assert "Sparat: Tiggre — commit tig1234" in ok
    assert "Sparat: Master Scorecard — commit sco1234" in ok
    assert "Sparat: Durrett / Confidence — commit con1234" in ok
    assert "Holdings" not in ok and not at.error
    # redan i samma omritning visar raden läget EFTER sparningen: ingen kvarstående räknare, 💾 Spara inte bärnsten
    assert _all_buttons(at) == []
    assert at.button(key="save_tiggre").proto.type == "secondary"
    text = _text(at)
    assert "Inga osparade ändringar" in text and "10:15" in text
    assert "⚠️ Du har osparade ändringar." not in text and "Osparat i andra ark" not in text
    at.run()                                                                     # nästa omritning: allt sparat
    assert not at.exception, at.exception
    assert _all_buttons(at) == [] and sorted(github) == ["confidence", "scorecard", "tiggre"]
    assert at.session_state["_storage_clean_holdings"] != storage._fingerprint(at.session_state["holdings"])
    assert not at.success                                                        # kvittot visas en gång


def test_a_network_error_is_reported_per_sheet_and_the_others_still_save(github, monkeypatch):
    """GitHub vägrar scorecardet: felet står per ark, de andra sparas, och raden visar direkt att det är kvar."""
    ok_save = storage.save_json

    def save_json(name, data, sha=None):
        if name == "scorecard":
            github.append("scorecard?")
            raise storage.StorageError("GitHub svarade 409.")
        return ok_save(name, data, sha)

    monkeypatch.setattr(storage, "save_json", save_json)
    at = _run({"tiggre": (True, None), "scorecard": (True, None), "confidence": (True, None)}, "tiggre", "Tiggre")
    at.button(key="arken_saveall_tiggre").click().run()
    assert not at.exception, at.exception
    assert sorted(github) == ["confidence", "scorecard?", "tiggre"]                # ett försök per lager
    errors = " ".join(e.value for e in at.error)
    assert "SPARNINGEN MISSLYCKADES — Master Scorecard: GitHub svarade 409." in errors and "INTE sparade" in errors
    ok = " ".join(s.value for s in at.success)
    assert "Sparat: Tiggre" in ok and "Sparat: Durrett / Confidence" in ok and "Master Scorecard" not in ok
    (btn,) = _all_buttons(at)                                                    # samma omritning: bara scorecard kvar
    assert btn.label == "💾 Spara alla (1)" and "Osparat i andra ark: Master Scorecard" in _text(at)
    at.run()                                                                     # klicket sparar inte en gång till
    assert not at.exception, at.exception
    assert sorted(github) == ["confidence", "scorecard?", "tiggre"]
    assert at.session_state["_storage_clean_scorecard"] != storage._fingerprint(at.session_state["scorecard"])


def test_a_store_that_failed_to_load_is_not_counted_never_tried_and_named_in_the_row(github, monkeypatch):
    """Scorecardets läsning misslyckades: dess 💾 Spara är avstängd och save_session vägrar det, så Spara alla räknar
    det inte och försöker aldrig — raden säger att det inte kan sparas. De andra sparas."""
    seen = []
    real = storage.save_many
    monkeypatch.setattr(storage, "save_many", lambda names: seen.append(list(names)) or real(names))
    at = _run({"tiggre": (True, None), "scorecard": (True, "GitHub svarade 502."), "confidence": (True, None)},
              "tiggre", "Tiggre")
    (btn,) = _all_buttons(at)
    assert btn.label == "💾 Spara alla (2)"
    text = _text(at)
    assert "Osparat i andra ark: Durrett / Confidence" in text
    assert "Kan inte sparas (läsfel): Master Scorecard" in text
    btn.click().run()
    assert not at.exception, at.exception
    assert seen == [["confidence", "tiggre"]] and sorted(github) == ["confidence", "tiggre"]
    assert not at.error                                                          # inget upprepat fel per klick
    ok = " ".join(s.value for s in at.success)
    assert "Sparat: Tiggre" in ok and "Sparat: Durrett / Confidence" in ok and "Master Scorecard" not in ok
    assert _all_buttons(at) == []                                                # bara det spärrade arket är kvar
    assert at.session_state["_storage_clean_scorecard"] != storage._fingerprint(at.session_state["scorecard"])


def test_when_the_pages_own_load_failed_only_the_other_sheets_are_counted_and_saved(github, monkeypatch):
    """Sidans eget lager gick inte att läsa: 💾 Spara är spärrad som förut ("Spara INTE"), och Spara alla räknar bara
    de andra ARKEN-arken — sidans ark står som "Kan inte sparas (läsfel)" och försöks aldrig."""
    seen = []
    real = storage.save_many
    monkeypatch.setattr(storage, "save_many", lambda names: seen.append(list(names)) or real(names))
    at = _run({"tiggre": (True, "GitHub svarade 502."), "insider": (True, None)}, "tiggre", "Tiggre")
    assert at.button(key="save_tiggre").disabled
    assert any("Spara INTE" in e.value for e in at.error)
    (btn,) = _all_buttons(at)
    assert btn.label == "💾 Spara alla (1)" and not btn.disabled
    text = _text(at)
    assert "Osparat i andra ark: Insiderbevakaren" in text and "Kan inte sparas (läsfel): Tiggre" in text
    btn.click().run()
    assert not at.exception, at.exception
    assert seen == [["insider"]] and github == ["insider"]
    assert not any("SPARNINGEN MISSLYCKADES" in e.value for e in at.error)
    assert "Sparat: Insiderbevakaren — commit ins1234" in " ".join(s.value for s in at.success)
    assert at.button(key="save_tiggre").disabled and _all_buttons(at) == []


def test_hidden_when_the_only_other_dirty_arken_stores_failed_to_load(github):
    """Inget annat ARKEN-ark går att spara → ingen knapp och ingen extra rad, som utan den här PR:en."""
    at = _run({"tiggre": (True, None), "scorecard": (True, "GitHub svarade 502."), "holdings": (True, None)},
              "tiggre", "Tiggre")
    assert _all_buttons(at) == [] and [b.key for b in at.button] == ["save_tiggre"]
    assert "Osparat i andra ark" not in _text(at) and "Kan inte sparas" not in _text(at)
    assert github == []


# ── ARKEN-paketet går inte att läsa ─────────────────────────────────────────
@pytest.fixture
def broken_arken(monkeypatch):
    """En arkmodul går inte att importera (som wolf_panel tål med *_AVAILABLE): lukacs stoppas, och routing/catalog
    tas ur importcachen och ur paketet (routing gör "from review import catalog") så att importen verkligen görs om.
    monkeypatch lägger tillbaka allt efter testet."""
    import review
    monkeypatch.setitem(sys.modules, "lukacs", None)
    for mod in ("routing", "catalog"):
        monkeypatch.delitem(sys.modules, f"review.{mod}", raising=False)
        monkeypatch.delattr(review, mod, raising=False)
    with pytest.raises(ImportError):
        import review.routing  # noqa: F401
    assert "review.routing" not in sys.modules and "review.catalog" not in sys.modules


@pytest.mark.parametrize("page", ["holdings", "tiggre"])
def test_a_broken_arken_module_never_takes_the_save_button_with_it(github, broken_arken, page):
    """💾 Spara ritas som vanligt på varje sida (holdings med) — "💾 Spara alla" faller bort, inget fel visas."""
    at = _run({page: (True, None), "alerts": (True, None), "scorecard": (True, None), "insider": (True, None)},
              page, page)
    assert [b.key for b in at.button] == [f"save_{page}"]
    assert at.button(key=f"save_{page}").label == "💾 Spara" and "⚠️ Du har osparade ändringar." in _text(at)
    assert "Osparat i andra ark" not in _text(at) and not at.error
    at.button(key=f"save_{page}").click().run()                                 # och den sparar fortfarande sitt lager
    assert not at.exception, at.exception
    assert github == [page]
    import storage_ui
    assert storage_ui.arken_dirty("tiggre") == []


def test_nothing_is_saved_on_page_open(github):
    stores = {"tiggre": (True, None), "scorecard": (True, None), "producers": (True, None), "holdings": (True, None)}
    at = _run(stores, "tiggre", "Tiggre")
    before = {n: at.session_state[f"_storage_clean_{n}"] for n in stores}
    for _ in range(3):
        at.run()
        assert not at.exception, at.exception
    assert github == []
    assert {n: at.session_state[f"_storage_clean_{n}"] for n in stores} == before
    assert all(at.session_state[f"_storage_meta_{n}"]["saved"] is None for n in stores)
    assert not at.success


# ── 💾 Spara är oförändrad ───────────────────────────────────────────────────
def test_the_save_button_keeps_its_key_label_and_one_row(github):
    at = _run({"tiggre": (True, None), "scorecard": (True, None)}, "tiggre", "Tiggre")
    (row,) = list(at.main.children.values())
    assert row.proto.id.endswith("-save_tiggre_row")
    fc = row.proto.flex_container
    assert fc.direction == type(fc).Direction.Value("HORIZONTAL") and fc.align == type(fc).Align.Value("ALIGN_CENTER")
    btn = at.button(key="save_tiggre")
    assert btn.label == "💾 Spara" and btn.proto.type == "primary" and not btn.disabled
    assert "⚠️ Du har osparade ändringar." in _text(at)
    btn.click().run()                                                            # 💾 Spara sparar bara sidans lager
    assert not at.exception, at.exception
    assert github == ["tiggre"]
    assert any("Sparat — commit tig1234" in s.value for s in at.success)


def test_the_new_key_stays_outside_the_save_prefix_and_follows_custom_keys(github):
    """Durrett och Wolf Asymmetry delar confidence-lagret med egna 💾-nycklar — Spara alla-nyckeln följer dem."""
    at = _run({"confidence": (True, None), "producers": (True, None)}, "confidence", "Durrett / Confidence score",
              key="save_durrett")
    (btn,) = _all_buttons(at)
    assert btn.key == "arken_saveall_durrett" and at.button(key="save_durrett").label == "💾 Spara"
    assert btn.label == "💾 Spara alla (2)" and "Osparat i andra ark: Granskningsarken" in _text(at)
    for key in ("arken_saveall_durrett", "arken_saveall_tiggre"):
        assert "st-key-save_" not in f"st-key-{key}" and not key.startswith("arken_focus_")
    import storage_ui
    assert storage_ui._all_key("save_asymmetry") == "arken_saveall_asymmetry"
    assert storage_ui._all_key("save_confidence") == "arken_saveall_confidence"


def test_the_list_is_dirty_stores_intersected_with_store_label(monkeypatch):
    """Listan byggs ur dirty_stores() — en monkeypatchad is_dirty utan laddade lager kan aldrig ta fram knappen."""
    import storage_ui
    from review.routing import STORE_LABEL
    monkeypatch.setattr(storage, "is_dirty", lambda name: True)
    monkeypatch.setattr(storage, "dirty_stores", lambda: [])
    assert storage_ui.arken_dirty("tiggre") == []
    monkeypatch.setattr(storage, "dirty_stores", lambda: ["alerts", "holdings", "insider", "tiggre"])
    assert storage_ui.arken_dirty("tiggre") == [("insider", STORE_LABEL["insider"]), ("tiggre", "Tiggre")]
    assert storage_ui.arken_dirty("holdings") == []
    monkeypatch.setattr(storage, "dirty_stores", lambda: ["holdings", "tiggre"])
    assert storage_ui.arken_dirty("tiggre") == []
    # ett lager vars läsning misslyckades (load_failed/load_error, som 💾 Spara) räknas inte
    monkeypatch.setattr(storage, "dirty_stores", lambda: ["insider", "scorecard", "tiggre"])
    monkeypatch.setattr(storage, "load_failed", lambda name: "502" if name == "scorecard" else None)
    monkeypatch.setattr(storage, "load_error", lambda name: "502" if name == "insider" else None)
    assert storage_ui.arken_dirty("tiggre") == []
    # scorecardets egen sida: tiggre går att spara → knappen, och båda spärrade arken (sidans eget med) namnges
    blocked = [("insider", STORE_LABEL["insider"]), ("scorecard", "Master Scorecard")]
    assert storage_ui._arken("scorecard") == ([("tiggre", "Tiggre")], blocked)
    monkeypatch.setattr(storage, "load_error", lambda name: None)
    assert storage_ui.arken_dirty("scorecard") == [("insider", STORE_LABEL["insider"]), ("tiggre", "Tiggre")]
    assert storage_ui._arken("tiggre")[1] == [("scorecard", "Master Scorecard")]


# ── storage.save_many och importkvittot ──────────────────────────────────────
@pytest.fixture
def session(monkeypatch):
    state: dict = {}
    monkeypatch.setattr(streamlit, "session_state", state)
    return state


def _store(state: dict, name: str, dirty: bool, failed=None) -> None:
    state[name] = {"rows": [dict(OTHER)], "note": "ändrad" if dirty else ""}
    state[f"_storage_clean_{name}"] = storage._fingerprint({"rows": [dict(OTHER)], "note": ""})
    state[f"_storage_meta_{name}"] = {"error": failed, "load_failed": failed, "saved": None, "migrated": False}


def test_save_many_saves_each_dirty_store_once_and_refuses_a_failed_load(session, github, monkeypatch):
    _store(session, "tiggre", True)
    _store(session, "producers", False)
    _store(session, "scorecard", True, failed="GitHub svarade 502.")
    calls = []
    real = storage.save_session
    monkeypatch.setattr(storage, "save_session", lambda name: calls.append(name) or real(name))
    done, failed = storage.save_many(["tiggre", "producers", "scorecard"])
    assert calls == ["tiggre", "scorecard"]                                      # bara de osparade
    assert github == ["tiggre"]                                                  # scorecard vägrades före skrivningen
    assert done == ["tiggre", "producers"]                                       # rent lager räknas som klart
    assert [n for n, _e in failed] == ["scorecard"] and "Läsningen av scorecard misslyckades" in failed[0][1]
    assert not storage.is_dirty("tiggre") and storage.is_dirty("scorecard")
    assert storage.last_saved("tiggre")["sha"] == "tig1234"


def test_the_import_receipt_save_goes_through_save_many_unchanged(session, github, monkeypatch):
    """Kvittots 💾 (review/chatgpt_ui._save_stores): samma (done, failed) som förut — failed som 'lager: fel'."""
    from review import chatgpt_ui
    _store(session, "producers", False)
    _store(session, "insider", True)
    _store(session, "scorecard", True, failed="HTTP 500")
    seen = []
    real = storage.save_many
    monkeypatch.setattr(storage, "save_many", lambda names: seen.append(list(names)) or real(names))
    chatgpt_ui._save_stores(["producers", "insider", "scorecard"], "k1")
    assert seen == [["producers", "insider", "scorecard"]]
    done, failed = session["rv_imp_saved_k1"]
    assert done == ["producers", "insider"] and github == ["insider"]
    assert len(failed) == 1 and failed[0].startswith("scorecard: Läsningen av scorecard misslyckades (HTTP 500)")
