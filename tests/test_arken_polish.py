"""
Arken våg 2, PR 7 — putsa arken.

- Snacken "Spara ↑" (ui/shell): på ett ARKEN-ark där bara ANDRA ARKEN-ark är osparade finns inget osparat 💾 Spara
  (sidans eget är sekundärt), bara "💾 Spara alla (N)" (storage_ui.save_bar, arken_saveall_<sida>). Snacken scrollar
  då dit i stället — samma scrollning som till 💾 Spara, som fortfarande går först.
- review/answers.parse_number: 'US$ 1 250', 'C$ 3,5', 'A$ 12' och 'US$1250' blir tal + enhet USD/CAD/AUD, precis som
  'USD 1 250' — talet räknas aldrig om, och en annan valuta än arkets varnar och kryssas ur som förut.
- Poängmodellens 'Hämta nu' (help=, sc_live_<id>) får samma knappstil som Rick Rules och Royaltys (review/card).
- Kodblocksformens promptruta (rv_codebox_<nyckel>): kopieringsknappen får 44 × 44 px på pekskärm/telefon.
- "Visa prompten" står kvar när du byter till kodblocksformen och tillbaka (standard: av).

Påhittade bolag (EXA.ST 'Exempel Guld AB'), inget nätverk. Att öppna sidan skriver inget i något ark.
"""
import copy
import json
import os
import re
import sys

import pytest
import streamlit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import storage  # noqa: E402
import storage_ui  # noqa: E402
from review import answers as an  # noqa: E402
from review import chatgpt_ui as ui  # noqa: E402
from review import export as ex  # noqa: E402
from review import importer as im  # noqa: E402
from ui import shell  # noqa: E402
from ui.tokens import ACCENT  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _decls(css: str, selector: str) -> dict:
    """Deklarationerna i regeln som börjar med selector (första träffen), som {egenskap: värde}."""
    at = css.index(selector + " {")
    body = css[at + len(selector) + 2:css.index("}", at)]
    out = {}
    for part in body.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = " ".join(v.split())
    return out


# ═════════════════════════════════════════════════════════════════════════════
#  Snacken: faller tillbaka på "💾 Spara alla"
# ═════════════════════════════════════════════════════════════════════════════
def _snack_handler() -> str:
    js = shell._NAV_JS
    at = js.index("t.closest('.wolf-snack')")
    return js[at:js.index("}, true);", at)]


def test_the_snack_falls_back_to_save_all_after_the_dirty_save():
    body = _snack_handler()
    first = body.index(f"d.querySelector('{shell.SAVE_DIRTY}')")
    then = body.index(f"|| d.querySelector('{shell.SAVE_ALL}')")
    assert first < then                                         # 💾 Spara först, Spara alla bara utan den
    assert body.count("scrollIntoView") == 1                    # samma scrollning som förut — inget klick
    assert ".click()" not in body
    assert shell.SAVE_DIRTY in shell._NAV_JS                    # som förut (test_design_theme)
    assert "<" not in shell.nav_js("review/tiggre|")[len("<script>"):-len("</script>")]


def test_the_fallback_selects_the_save_all_key_and_never_a_save_key():
    for key in ("save_tiggre", "save_durrett", "save_scorecard"):
        cls = "st-key-" + storage_ui._all_key(key)
        assert cls.startswith("st-key-arken_saveall_")              # SAVE_ALL:s [class*="st-key-arken_saveall_"]
        assert "st-key-save_" not in cls                            # SAVE_DIRTY och sparradens stil rörs inte
    assert "st-key-save_" not in shell.SAVE_ALL and "kind=" not in shell.SAVE_ALL   # knappen är alltid sekundär


def _save_app():
    import os as _o
    import sys as _s
    _s.path.insert(0, _o.environ["PR7_ROOT"])
    import storage_ui as su
    su.save_bar("tiggre", "Tiggre-arket")


def test_only_another_arken_store_dirty_draws_save_all_and_no_dirty_save(monkeypatch):
    """Läget snacken nu täcker: sidans 💾 Spara är sekundär (SAVE_DIRTY träffar inget), Spara alla finns."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("PR7_ROOT", ROOT)
    monkeypatch.setattr(storage, "load_failed", lambda name: None)
    monkeypatch.setattr(storage, "load_error", lambda name: None)
    monkeypatch.setattr(storage, "last_saved", lambda name: None)
    at = AppTest.from_function(_save_app, default_timeout=60)
    at.session_state["tiggre"] = {"candidates": []}
    at.session_state["_storage_clean_tiggre"] = json.dumps({"candidates": []}, sort_keys=True, default=str)
    at.session_state["producers"] = {"producers": [], "royalty": []}
    at.session_state["_storage_clean_producers"] = "annat fingeravtryck"         # ett annat ARKEN-ark är osparat
    at.run()
    assert not at.exception, at.exception
    own = at.button(key="save_tiggre")
    assert own.proto.type == "secondary"                         # inget osparat 💾 Spara på sidan
    (save_all,) = [b for b in at.button if str(b.key).startswith("arken_saveall_")]
    assert save_all.key == "arken_saveall_tiggre" and save_all.label == "💾 Spara alla (1)"
    assert save_all.proto.type == "secondary"


# ═════════════════════════════════════════════════════════════════════════════
#  US$ / C$ / A$ före talet
# ═════════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize("raw,value,unit", [
    ("US$ 1 250", 1250.0, "USD"), ("US$1250", 1250.0, "USD"), ("C$ 3,5", 3.5, "CAD"), ("A$ 12", 12.0, "AUD"),
    ("us$ 7", 7.0, "USD"), ("-US$ 5", -5.0, "USD"), ("US$ 45/oz", 45.0, "USD/oz"), ("C$ 45.2 M", 45.2, "CAD M"),
    ("A$1 250,5", 1250.5, "AUD"),
])
def test_dollar_with_a_country_prefix_becomes_the_iso_unit(raw, value, unit):
    v, u, w = an.parse_number(raw)
    assert v == pytest.approx(value) and u == unit and w == ""


def test_the_country_dollar_reads_exactly_like_the_iso_code():
    for prefixed, iso in (("US$ 1 250", "USD 1 250"), ("C$ 3,5", "CAD 3,5"), ("A$ 12 M", "AUD 12 M"),
                          ("US$ 45/oz", "USD 45/oz")):
        assert an.parse_number(prefixed) == an.parse_number(iso), prefixed
    v, u, w = an.parse_number("US$ ~1 200")                      # ungefärligt: samma varning som 'USD ~1 200'
    assert (v, u) == (1200.0, "USD") and w == "ungefärligt värde i svaret"


def test_the_country_dollar_never_guesses():
    for raw in ("CA$ 5", "US $ 5", "A$", "C$ abc", "NZ$ 5"):     # bara US$, C$ och A$ — resten som förut
        v, _u, err = an.parse_number(raw)
        assert v is None and "inte ett tal" in err, raw
    assert an.parse_number("$1250") == (1250.0, "$", "")          # bara '$' står kvar som '$'
    v, _u, err = an.parse_number("A$ 2", currency=False)          # poäng 0–2 läses som förr
    assert v is None and "inte ett tal" in err


def _exp():
    row = {"id": "p1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Koppar", "price": 4.1}
    stores = {"producers": {"producers": [row], "royalty": []}}
    return ex.build("EXA.ST", stores, ["rule"], rows={"rule": row})


def test_a_country_dollar_answer_is_imported_and_a_mismatch_stays_unticked():
    """'US$ 1 250' mot arkets MUSD: USD, förkryssad som 'USD 1 250'. 'C$ 1 250': talet står kvar, valutan varnar och
    raden kryssas aldrig i — inget räknas om."""
    head = ex.ANSWER_HEADER
    ok = im.check(an.read_text("\n".join([head, "EXA.ST;rule:nav_musd;US$ 1 250;;43-101 2025;primary;;high;"])),
                  _exp())
    (c,) = ok.changes
    assert (c.new, c.unit) == (1250.0, "USD") and c.default_use
    bad = im.check(an.read_text("\n".join([head, "EXA.ST;rule:nav_musd;C$ 1 250;;43-101 2025;primary;;high;"])),
                   _exp())
    (c,) = bad.changes
    assert (c.new, c.unit) == (1250.0, "CAD") and not c.default_use
    assert any("Valutan CAD" in w for w in c.warnings)


# ═════════════════════════════════════════════════════════════════════════════
#  Arksidorna (AppTest): Poängmodellens Hämta nu, kodblocksformen, "Visa prompten"
# ═════════════════════════════════════════════════════════════════════════════
STORES = {
    "producers": {"producers": [], "royalty": []},
    "scoring": {"sprott": [{"id": "s1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Guld",
                            "date": "2026-12-01", "factors": {}}],
                "durrett": []},
    "tiggre": {"candidates": [], "positions": [], "closed": [], "parked": []},
    "insider": {"signals": []},
    "holdings": {"swing": [], "ovtlyr": [], "long": [], "momentum": [], "tiggre": [], "closed": [], "cash": 0},
    "scorecard": {"cards": {}},
    "confidence": {"companies": {}, "commodity_overrides": {}},
}
K = "sprott_s1"                                                  # underlagets nyckel på Sprott-kortet s1


@pytest.fixture
def page(monkeypatch):
    """Poängmodellen ur en fejkad lagring — ingen GitHub, ingen Gist, ingen Börsdata, ingen sifferuppdatering."""
    import borsdata_api
    import commodity_prices
    import gist_storage
    import judgment_hints as jh
    import refresh_ui
    import screens_ui

    def _never(*a, **k):
        raise AssertionError("sidan får inte hämta eller spara när den öppnas")
    monkeypatch.setattr(storage, "session_load", lambda name, default=None, legacy_file=None:
                        streamlit.session_state.setdefault(name, copy.deepcopy(STORES.get(name, default))))
    monkeypatch.setattr(storage, "load_error", lambda name: None)
    monkeypatch.setattr(storage, "is_dirty", lambda name: False)
    monkeypatch.setattr(storage, "last_saved", lambda name: None)
    monkeypatch.setattr(storage, "save_json", _never)
    monkeypatch.setattr(storage, "save_session", _never)
    monkeypatch.setattr(refresh_ui, "load_refresh", lambda: {})
    monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
    monkeypatch.setattr(gist_storage, "load_blob", lambda *a, **k: None)
    monkeypatch.setattr(jh, "gather_for", lambda t: {})
    monkeypatch.setattr(borsdata_api, "BorsdataAPI", _never)
    monkeypatch.setattr(commodity_prices, "spot", lambda name: None)
    monkeypatch.setattr(ui, "registry_sheet_map", lambda: None)
    monkeypatch.setenv("PR7_ROOT", ROOT)

    def run():
        from streamlit.testing.v1 import AppTest

        def app():
            import os as _o
            import sys as _s
            _s.path.insert(0, _o.environ["PR7_ROOT"])
            import scoring
            scoring.render_scoring_page()

        at = AppTest.from_function(app, default_timeout=120)
        at.run()
        assert not at.exception, at.exception
        return at
    return run


def _styles(at) -> str:
    return "\n".join(m.value for m in at.markdown if m.value.lstrip().startswith("<style>"))


def _untouched(at) -> None:
    for name, data in STORES.items():
        if name in at.session_state:
            got = json.dumps(at.session_state[name], sort_keys=True, default=str)
            assert got == json.dumps(data, sort_keys=True, default=str), name


def _prompts(at) -> list:
    return [c.value for c in at.code if c.value.startswith("Underlag för köpbeslut")]


def _walk(node):
    kids = getattr(node, "children", None)
    for ch in (kids.values() if isinstance(kids, dict) else []):
        yield ch
        yield from _walk(ch)


def _box(at, key: str):
    """Behållaren med nyckeln key (st.container(key=…)) på sidan (at.main), eller None."""
    for node in _walk(at.main):
        pid = getattr(getattr(node, "proto", None), "id", "")
        if isinstance(pid, str) and pid.endswith(f"-{key}"):
            return node
    return None


def test_scoring_fetch_now_gets_the_same_button_style_as_rick_rule(page):
    from review import card
    import scoring
    at = page()
    btn = at.button(key="sc_live_s1")
    assert btn.label == "Hämta nu" and btn.help                 # help= kvar: knappen ligger ett omslag djupare
    css = _styles(at)
    for sel in ('[class*="st-key-sc_live_"] .stButton [data-testid="stTooltipHoverTarget"] > button[kind="secondary"]',
                '[class*="st-key-sc_live_"] .stButton > div > button[kind="secondary"]'):   # datorn och pekskärmen
        assert sel in css, sel
    ours = _decls(scoring.FETCH_CSS, scoring._LIVE_TIP_BTN)
    theirs = _decls(card.CSS, card._TIP_BTN)                      # Rick Rules och Royalty C:s Hämta nu
    assert ours == theirs
    for css_ in (scoring.FETCH_CSS, card.CSS):                    # en källa: review/card.TIP_DECL
        assert css_.count(card.TIP_DECL) == 1
    assert ours["min-height"] == "44px" and ours["border"] == f"1px solid {ACCENT}"
    assert ours["text-transform"] == "uppercase" and ours["font-size"] == "14px"
    assert _decls(scoring.FETCH_CSS, scoring._LIVE_TIP_IN) == {"font": "inherit", "letter-spacing": "inherit"}
    assert "sc_live_" not in card.CSS                             # Rick Rule och Royalty C: som förut
    _untouched(at)


def test_code_form_copy_button_gets_a_44px_touch_target_only_in_its_box(page):
    at = page()
    assert _box(at, ui.CODE_BOX + K) is None and ui.CODE_CSS.strip() not in _styles(at)   # filformen: som förut
    at.toggle(key=f"rv_form_{K}").set_value(True).run()
    assert not at.exception, at.exception
    box = _box(at, ui.CODE_BOX + K)
    assert box is not None
    [prompt] = [c.value for c in box.code]                        # promptrutan står i rutan
    assert prompt.startswith("Underlag för köpbeslut") and ex.CODE_RULE in prompt
    assert ui.CODE_CSS.strip() in "\n".join(m.value for m in box.markdown)
    media = re.search(r"@media ([^{]+)\{(.*)\}\s*$", ui.CODE_CSS.strip(), re.S)
    assert media and media.group(1).strip() == "(hover: none), (max-width: 640px)"   # datorn med mus: orörd
    rule = media.group(2)
    sel = rule[:rule.index("{")].strip()
    assert sel == ('[class*="st-key-rv_codebox_"] [data-testid="stCode"] '
                   '[data-testid="stElementToolbarButton"] button')
    parts = [p for p in rule[rule.index("{") + 1:].split(";") if ":" in p]
    decl = {k.strip(): v.strip() for k, v in (p.split(":", 1) for p in parts)}
    assert decl["min-width"] == "44px" and decl["min-height"] == "44px"
    for prefix in ("save_", "arken_focus_", "arken_saveall_", "rf_all_", "sc_all_", "qf_", "pcss_"):
        assert not ui.CODE_BOX.startswith(prefix) and not ui.PROMPT_KEEP.startswith(prefix)
    _untouched(at)


def test_show_prompt_stays_on_across_the_code_form_and_defaults_off(page):
    at = page()
    tog = at.toggle(key=f"rv_prompt_{K}")
    assert tog.value is False and tog.label == "Visa prompten" and not _prompts(at)    # standard: av
    assert ui.PROMPT_KEEP + K not in at.session_state                                   # inget skrivet vid öppning
    tog.set_value(True).run()
    [plain] = _prompts(at)
    assert "Bifogat:" in plain
    at.toggle(key=f"rv_form_{K}").set_value(True).run()            # kodblocksformen: reglaget ritas inte
    assert not at.exception, at.exception
    assert not [t for t in at.toggle if t.key == f"rv_prompt_{K}"]
    at.run()                                                       # en omritning till med kodblocksformen
    at.toggle(key=f"rv_form_{K}").set_value(False).run()           # tillbaka: valet står kvar
    assert not at.exception, at.exception
    assert at.toggle(key=f"rv_prompt_{K}").value is True
    assert _prompts(at) == [plain]                                 # samma filprompt som innan
    at.toggle(key=f"rv_prompt_{K}").set_value(False).run()         # av, och av står också kvar
    at.toggle(key=f"rv_form_{K}").set_value(True).run()
    at.toggle(key=f"rv_form_{K}").set_value(False).run()
    assert at.toggle(key=f"rv_prompt_{K}").value is False and not _prompts(at)
    _untouched(at)


def test_the_page_opens_without_writing_and_with_todays_defaults(page):
    at = page()
    assert at.toggle(key=f"rv_form_{K}").value is False
    assert at.radio(key=f"rv_scope_{K}").value == ui.SCOPE_HERE
    assert not [k for k in at.session_state.filtered_state if str(k).startswith((ui.PROMPT_KEEP, ui.ASKED))]
    _untouched(at)
