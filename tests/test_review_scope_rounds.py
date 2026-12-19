"""
review/export + review/chatgpt_ui — ett underlag för alla ark bolaget finns i, i omgångar, med svaret som kodblock
(Arken våg 1, PR 6).

Standardläget (det här arket, alla fält, svaret som fil) ger prompten och CSV:n som förut, tecken för tecken — låst
mot en fryst kopia av build_prompt före PR 6 och, när git har commiten, mot main efter PR 3 (#360). limit_round tar
högst n tomma ChatGPT-fält (köpkritiska först) i både prompten och filen, och fält ChatGPT inte hittade förra
omgången står sist, märkta. Kodblocksformen bär poängskalan per fält och arkets värden, utan 'Bifogat:'-raden.

AppTest: att öppna kortet skriver inget och läser inga andra ark, "Visa prompten" är fortfarande av, "Alla ark"
listar andra arks nycklar med kortets låsta rad och sifferuppdateringen, och ett inklistrat kodblock läses in i den
vanliga rutan — de tomma raderna minns till nästa omgång. "Alla ark" från Wolf Asymmetry frågar Durrett 10-stegs
egna fält och varje delat fält en gång; utan registrets karta tas ett annat bolags bara rad inte med. Påhittade
bolag, inget nätverk.
"""
import copy
import csv
import io
import json
import os
import subprocess
import sys
import types
from typing import Optional

import pytest
import streamlit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import storage  # noqa: E402
from review import catalog as cat  # noqa: E402
from review import chatgpt_ui as ui  # noqa: E402
from review import export as ex  # noqa: E402
from review import importer as im  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "410a0a10a8464ad31810ae6f3bd89fbe010ff99e"  # main efter PR 3 (#360), samma träd som PR 6 byggde på
T = "EXA.ST"
NAME = "Exempel Guld AB"


def _cand(cid: str, added: str, **extra) -> dict:
    return {"id": cid, "ticker": T, "name": NAME, "added": added, "screen": {}, "downside": -40.0, "factors": {},
            "catalysts": [], **extra}


STORES = {
    "producers": {"producers": [{"id": "p1", "ticker": T, "name": NAME, "commodity": "Guld", "date": "2026-09-01",
                                 "price": 2400.0}], "royalty": []},
    "scoring": {"sprott": [], "durrett": []},
    "insider": {"signals": []},
    # två kandidater på samma ticker: c1 har NAV, c2 inte — kortets låsta rad syns på det
    "tiggre": {"candidates": [_cand("c1", "2026-09-01", nav=500.0), _cand("c2", "2026-09-02")],
               "positions": [], "closed": [], "parked": []},
    "holdings": {"swing": [], "ovtlyr": [], "long": [], "momentum": [], "tiggre": [], "closed": [], "cash": 0},
    "scorecard": {"cards": {}},
    "confidence": {"companies": {}, "commodity_overrides": {}},
}
BLOB = {"rows": {"producers:p1": {"asof": "2026-10-28", "ev_ebitda": 5.2}}}   # nattens Börsdata för Rick Rule-raden


# ── build_prompt som den var i 4a561e7 (fryst kopia — standardläget får inte ändras) ─────────────────────────────
_OLD_RULES = (
    "Fyll BARA i kolumnerna som börjar med \"Fyll i:\", och bara på rader där \"Vem fyller\" är ChatGPT eller "
    "Bedömning. Rader med Börsdata har redan sitt tal.",
    "Rader med \"Bara du\" rör du aldrig — position, köpgrind, säljregel, kvalitetsgrind och trigger beslutar jag "
    "själv.",
    "Varje värde ska ha en källa (URL, eller dokument + sida) och ett datum (ÅÅÅÅ-MM-DD). Hittar du ingen källa: "
    "lämna raden tom. Gissa aldrig.",
    "Konvertera aldrig enheter eller valutor. Skriv talet i källans enhet och ange enheten i \"Fyll i: Enhet\" — "
    "jag räknar om själv. Står källan i en annan enhet än kolumnen Enhet: säg det i kommentaren.",
    "NAV och NPV ska alltid vara EFTER skatt. Ange studie, diskonteringsränta och metallpris i kommentaren.",
    "Poäng 0–2: välj enligt kriterierna i \"Instruktion/definition\" och motivera med en mening i "
    "\"Fyll i: Kommentar/citat\". Bedömningsrader är förslag som jag granskar.",
    "Ja/Nej: svara Ja eller Nej och citera det som stödjer svaret.",
    "Källtyp: primary (årsredovisning, kvartalsrapport, 43-101/JORC, bolagets egen rapport), independent "
    "(oberoende QP eller analys med egen modell), secondary (välrenommerad sekundärkälla), mixed, weak, "
    "unsupported. Säkerhet: high (står rakt ut), medium (härlett ur två tal), low (otydligt år eller enhet).",
    "Ändra aldrig kolumnerna Ticker, Ark, Fältnyckel, Fält, Värde nu eller Vem fyller, och lägg inte till eller "
    "ta bort rader.",
    "Svara med det ifyllda arket (.xlsx eller .csv). Kan du inte skicka en fil: svara med ett CSV-kodblock med "
    "semikolon och exakt den här rubrikraden, en rad per ifyllt fält:",
)
_OLD_HEADER = "Ticker;Fältnyckel;Värde;Enhet;Källa;Källtyp;Datum;Säkerhet;Kommentar"


def _old_build_prompt(ticker: str, name: str, rows: list, strategy: str = "", dom_text: str = "",
                      missing: Optional[list] = None, file_name: str = "") -> str:
    who = {r.get("key"): r.get("who") for r in rows or []}
    sheets = list(dict.fromkeys(r.get("sheet") for r in rows or [] if r.get("sheet")))
    head = f"Underlag för köpbeslut: {name} ({ticker})" if name else f"Underlag för köpbeslut: {ticker}"
    lines = [head + (f" · strategi {strategy}" if strategy else "")]
    if sheets:
        lines.append("Ark: " + ", ".join(sheets))
    lines.append(f"Bifogat: {file_name or ex.filename(ticker, 'xlsx')} — fliken \"Fyll i\" "
                 f"(instruktionen står också i fliken \"Instruktion\").")
    lines += ["", "Du hjälper mig att fylla i det som saknas i min granskning av aktien. Panelens regler räknar "
                  "poäng, grindar och beslut själva — du hittar fakta och föreslår bedömningar, och jag granskar "
                  "varje rad innan något skrivs in.", "", "Så här fyller du i:"]
    lines += [f"{i}. {rule}" for i, rule in enumerate(_OLD_RULES, 1)]
    lines.append(_OLD_HEADER)
    gaps = list(missing or [])
    if gaps:
        lines += ["", "Saknas för köpbeslut (börja här):"]
        for it in gaps:
            sheet = cat.SHEETS[it.sheet].label if it.sheet in cat.SHEETS else it.sheet
            key = f"{it.sheet}:{it.path}" if it.path else ""
            if not it.path or who.get(key) == cat.BARA_DU:
                tail = " [beslutas av mig — fyll inte i]"
            elif who.get(key) == cat.BORSDATA:
                tail = " [Börsdata — fylls i arket]"
            else:
                tail = f" [{key}]"
            lines.append(f"- {sheet} · {it.label} — {it.reason}{tail}")
    if dom_text:
        lines += ["", "Arkens dom just nu (Thor) — bara bakgrund, ändra inget efter den:", dom_text.strip()]
    todo = [r for r in rows or [] if r.get("who") in (cat.CHATGPT, cat.BEDOMNING) and cat.is_empty(r.get("value"))]
    if todo:
        lines += ["", f"Fält att fylla i ({len(todo)} st — Fältnyckel · fält · enhet · tillåtet):"]
        for r in todo:
            unit = f" · {r['unit']}" if r.get("unit") else ""
            lines.append(f"- {r['key']} · {r['label']}{unit} · {r['allowed']}")
    return "\n".join(lines)


def _exports():
    """Underlag för fixturen: ett ark, kortets ark plus Scorecardet och alla ark — utan, med tom och med läst blob."""
    for sheets in (["rule"], ["tiggre"], ["rule", "scorecard"], None):
        for blob in (None, {}, BLOB):
            yield ex.build(T, copy.deepcopy(STORES), sheets, blob=blob)


def _todo(rows: list) -> list:
    return [r for r in rows if ex.is_todo(r)]


def _todo_lines(prompt: str) -> list:
    """Raderna under 'Fält att fylla i' (utan instruktionsraderna)."""
    tail = prompt.split("Fält att fylla i (", 1)[1].splitlines()[1:]
    return [x for x in tail if x.startswith("- ")]


# ── Standardläget är oförändrat ──────────────────────────────────────────────
def test_the_default_prompt_and_csv_are_byte_identical_to_before():
    n = 0
    for exp in _exports():
        out = ex.limit_round(exp.rows)                          # standard: inga omgångar
        assert out == exp.rows and all(a is b for a, b in zip(out, exp.rows))
        assert ex.to_csv(out) == ex.to_csv(exp.rows)
        for args in ((), ("Rick Rule", "Arkens dom: PASS")):
            for fname in ("underlag_EXA-ST_2026-12-19.xlsx", ""):
                old = _old_build_prompt(exp.ticker, exp.name, exp.rows, *args, exp.missing, fname)
                assert ex.build_prompt(exp.ticker, exp.name, out, *args, exp.missing, fname) == old
                assert ex.build_prompt(exp.ticker, exp.name, out, *args, exp.missing, fname, round_note="",
                                       answer_form=ex.FORM_FILE, with_hints=None, later=()) == old
                n += 1
    assert n == 4 * 3 * 4


def _base_module():
    """review/export.py ur BASE, eller None när git eller commiten inte finns (t.ex. en grund klon)."""
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:review/export.py"], capture_output=True,
                             check=True, timeout=30).stdout.decode("utf-8")
    except Exception:
        return None
    mod = types.ModuleType("_export_base")
    sys.modules["_export_base"] = mod
    try:
        exec(compile(src, "_export_base", "exec"), mod.__dict__)
    finally:
        sys.modules.pop("_export_base", None)
    return mod


def test_the_default_prompt_matches_the_base_commit_itself():
    """Extra lås mot själva commiten. Efter en squash-merge (eller i en grund klon) finns den inte och testet hoppas
    över — det bestående låset är den frysta kopian (test_the_default_prompt_and_csv_are_byte_identical_to_before)."""
    base = _base_module()
    if base is None:
        pytest.skip(f"git eller commiten {BASE} saknas — den frysta kopian ovan låser ändå")
    for exp in _exports():
        for fname in ("underlag_EXA-ST_2026-12-19.xlsx", ""):
            assert (ex.build_prompt(exp.ticker, exp.name, ex.limit_round(exp.rows), "", "", exp.missing, fname)
                    == base.build_prompt(exp.ticker, exp.name, exp.rows, "", "", exp.missing, fname))
        assert ex.to_csv(ex.limit_round(exp.rows)) == base.to_csv(exp.rows)


# ── Omgångar ─────────────────────────────────────────────────────────────────
def test_limit_round_caps_the_fields_to_fill_and_keeps_the_context_rows():
    exp = ex.build(T, copy.deepcopy(STORES), None, blob=BLOB)
    todo = _todo(exp.rows)
    assert len(todo) > 40
    out = ex.limit_round(exp.rows, 30)
    asked = _todo(out)
    assert [r["key"] for r in asked] == [r["key"] for r in todo[:30]]       # underlagets ordning
    assert asked[0]["required"]                                              # köpkritiska först
    assert [r for r in out if not ex.is_todo(r)] == [r for r in exp.rows if not ex.is_todo(r)]
    # filen har samma omgång: bakgrundsraderna och de 30 fälten — inte resten
    table = list(csv.reader(io.StringIO(ex.to_csv(out).decode("utf-8-sig")), delimiter=";"))
    keys = [row[2] for row in table[1:]]
    assert len(keys) == len(out) and set(r["key"] for r in asked) <= set(keys)
    assert not set(r["key"] for r in todo[30:]) & set(keys)
    assert ex.limit_round(exp.rows, len(todo) + 5) == exp.rows               # allt ryms: samma rader


def test_fields_not_found_last_round_come_last_marked_and_nothing_is_mutated():
    exp = ex.build(T, copy.deepcopy(STORES), ["tiggre"], blob={})
    todo = _todo(exp.rows)
    skip = [todo[0]["key"], todo[1]["key"]]
    out = ex.limit_round(exp.rows, 60, skip)
    asked = _todo(out)
    assert [r["key"] for r in asked[-2:]] == skip and all(r.get("_again") for r in asked[-2:])
    assert [r["key"] for r in out[-2:]] == skip                              # sist i filen också
    assert [r["key"] for r in asked[:-2]] == [r["key"] for r in todo[2:]]    # de nya först, i samma ordning
    assert not any("_again" in r for r in exp.rows)                          # underlagets rader är orörda
    short = ex.limit_round(exp.rows, 5, skip)
    assert [r["key"] for r in _todo(short)] == [r["key"] for r in todo[2:7]]  # de nya fälten tar omgången
    p = ex.build_prompt(exp.ticker, exp.name, out, missing=exp.missing)
    lines = _todo_lines(p)
    assert lines[-2].startswith(f"- {skip[0]} · ") and lines[-2].endswith(f" · {ex.AGAIN}")
    assert lines[-1].startswith(f"- {skip[1]} · ") and lines[-1].endswith(f" · {ex.AGAIN}")
    assert not any(x.endswith(ex.AGAIN) for x in lines[:-2])


def test_a_capped_round_says_so_and_marks_the_gaps_left_for_the_next_round():
    exp = ex.build(T, copy.deepcopy(STORES), ["tiggre"], blob={})
    todo = _todo(exp.rows)
    out = ex.limit_round(exp.rows, 5)
    asked = {r["key"] for r in _todo(out)}
    later = {r["key"] for r in todo} - asked
    note = ex.round_line(len(asked), len(todo))
    p = ex.build_prompt(exp.ticker, exp.name, out, missing=exp.missing, round_note=note, later=later)
    assert p.splitlines()[2] == note and note.startswith(f"Omgång: 5 av {len(todo)} fält")
    assert "Fält att fylla i (5 st " in p
    gaps = p.split("Saknas för köpbeslut (börja här):\n", 1)[1].split("\n\n", 1)[0].splitlines()
    for it in exp.missing:
        key = f"{it.sheet}:{it.path}"
        line = next(x for x in gaps if x.startswith(f"- {cat.SHEETS[it.sheet].label} · {it.label} — "))
        if key in later:
            assert line.endswith("[nästa omgång — fyll inte i nu]"), line
        elif key in asked:
            assert line.endswith(f"[{key}]"), line


# ── Kodblocksformen ──────────────────────────────────────────────────────────
def test_the_code_block_form_carries_the_score_rubric_and_the_sheet_values():
    exp = ex.build(T, copy.deepcopy(STORES), ["tiggre"], blob={})     # c1: NAV 500 står i arket
    p = ex.build_prompt(exp.ticker, exp.name, exp.rows, missing=exp.missing, answer_form=ex.FORM_CODE)
    assert "Bifogat:" not in p and ex.RULES[-1] not in p
    assert f"10. {ex.CODE_RULE}\n{ex.ANSWER_HEADER}" in p
    scores = [r for r in _todo(exp.rows) if r["_kind"] == cat.SCORE02 and r["hint"].strip()]
    assert scores
    for r in scores:                                                  # poängskalan står under varje fält
        assert f"- {r['key']} · {r['label']} · 0, 1, 2\n  Instruktion/definition: {r['hint'].strip()}" in p
    assert "Instruktion/definition: Riskpoäng — lägre är bättre. 0 = " in p
    assert "Värde nu i arken (" in p and "- tiggre:nav · NAV = NPV after tax: 500" in p
    plain = ex.build_prompt(exp.ticker, exp.name, exp.rows, missing=exp.missing)
    assert "Instruktion/definition: " not in plain and "Värde nu i arken" not in plain and "Bifogat:" in plain
    assert "  Instruktion/definition: " in ex.build_prompt(exp.ticker, exp.name, exp.rows, with_hints=True)
    assert "  Instruktion/definition: " not in ex.build_prompt(exp.ticker, exp.name, exp.rows,
                                                               answer_form=ex.FORM_CODE, with_hints=False)


ANSWER = "\n".join([
    "Här är kodblocket:", "```csv", ex.ANSWER_HEADER,
    f"{T};tiggre:mcap;120;MUSD;Q3-rapporten s. 4;primary;2026-10-01;high;Börsvärde 30 sep",
    f"{T};tiggre:screen.fs;;;;;;;",
    f"{T};tiggre:screen.permits;;;;;;;",
    "```"])


def test_a_code_block_answer_with_empty_rows_reads_back_and_counts_them_as_not_found():
    exp = ex.build(T, copy.deepcopy(STORES), ["tiggre"], blob={}, rows={"tiggre": _cand("c2", "2026-09-02")})
    res = im.check(im.read_text(ANSWER), exp)
    assert [c.key for c in res.changes] == ["tiggre:mcap"]
    assert [f.key for f in res.blank] == ["tiggre:screen.fs", "tiggre:screen.permits"]


# ── AppTest ──────────────────────────────────────────────────────────────────
def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


@pytest.fixture
def page(monkeypatch):
    """Arken ur en fejkad lagring; session_stores räknas (de andra arken läses bara efter "Alla ark")."""
    held = {"stores": copy.deepcopy(STORES)}          # run(…, stores=) byter fixturen före körningen
    monkeypatch.setattr(storage, "session_load", lambda name, default=None, legacy_file=None:
                        streamlit.session_state.setdefault(name, copy.deepcopy(held["stores"].get(name, default))))
    monkeypatch.setattr(storage, "load_error", lambda name: None)
    monkeypatch.setattr(storage, "is_dirty", lambda name: False)
    monkeypatch.setattr(storage, "last_saved", lambda name: None)

    def _no_save(*a, **k):
        raise AssertionError("underlaget och importen får aldrig spara till GitHub")
    monkeypatch.setattr(storage, "save_json", _no_save)
    monkeypatch.setattr(storage, "save_session", _no_save)
    import gist_storage
    import refresh_ui
    import screens_ui
    monkeypatch.setattr(refresh_ui, "load_refresh", lambda: copy.deepcopy(BLOB))
    monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
    monkeypatch.setattr(gist_storage, "load_blob", lambda *a, **k: None)
    monkeypatch.setattr(ui, "registry_sheet_map", lambda: None)
    calls = []
    real = ui.session_stores

    def _counted():
        calls.append(1)
        return real()
    monkeypatch.setattr(ui, "session_stores", _counted)
    monkeypatch.setenv("SR_TEST_ROOT", ROOT)

    def run(module: str, fn: str, kw: dict, stores: Optional[dict] = None):
        from streamlit.testing.v1 import AppTest
        if stores is not None:
            held["stores"] = copy.deepcopy(stores)
        monkeypatch.setenv("SR_MOD", module)
        monkeypatch.setenv("SR_FN", fn)
        monkeypatch.setenv("SR_KW", json.dumps(kw))

        def app():
            import importlib
            import json as _j
            import os as _o
            import sys as _s
            _s.path.insert(0, _o.environ["SR_TEST_ROOT"])
            getattr(importlib.import_module(_o.environ["SR_MOD"]), _o.environ["SR_FN"])(**_j.loads(_o.environ["SR_KW"]))

        at = AppTest.from_function(app, default_timeout=120)
        at.run()
        assert not at.exception, (module, at.exception)
        return at
    run.calls = calls
    return run


def _prompts(at) -> list:
    return [c.value for c in at.code if c.value.startswith("Underlag för köpbeslut")]


def _untouched(at, ref: Optional[dict] = None) -> None:
    for name in ("producers", "scoring", "insider", "tiggre", "scorecard", "confidence"):
        if name in at.session_state:
            assert _same(at.session_state[name], (ref or STORES)[name]), name


CARDS = (("tiggre", "render_tiggre_page", {}, "tiggre_c2"),
         ("producers", "render_producers_page", {"sheet": "Rick Rule"}, "rule_p1"))


@pytest.mark.parametrize("module,fn,kw,k", CARDS)
def test_opening_a_card_writes_nothing_reads_no_other_sheet_and_keeps_todays_defaults(page, module, fn, kw, k):
    at = page(module, fn, kw)
    assert page.calls == []                                     # inga andra ark läses när kortet öppnas
    scope, rnd = at.radio(key=f"rv_scope_{k}"), at.radio(key=f"rv_round_{k}")
    assert scope.value == ui.SCOPE_HERE and list(scope.options) == [ui.SCOPE_HERE, ui.SCOPE_ALL]
    assert rnd.value == "alla" and list(rnd.options) == ["30 fält", "60 fält", "alla"]     # ≥ 44 px breda
    form = at.toggle(key=f"rv_form_{k}")
    assert form.value is False and form.label == "Svara som kodblock (mobil)"
    tog = at.toggle(key=f"rv_prompt_{k}")
    assert tog.value is False and tog.label == "Visa prompten"      # prompten är fortfarande av
    assert not _prompts(at)
    assert not [x for x in at.session_state.filtered_state if str(x).startswith(ui.ASKED)]
    _untouched(at)


def test_the_cards_default_prompt_is_the_one_from_before(page):
    at = page("tiggre", "render_tiggre_page", {})
    at.toggle(key="rv_prompt_tiggre_c2").set_value(True).run()
    assert not at.exception, at.exception
    [shown] = _prompts(at)
    c2 = copy.deepcopy(STORES["tiggre"]["candidates"][1])
    exp = ex.build(T, {"tiggre": copy.deepcopy(STORES["tiggre"])}, ["tiggre"], blob=copy.deepcopy(BLOB), name=NAME,
                   rows={"tiggre": c2})
    assert shown == _old_build_prompt(exp.ticker, exp.name, exp.rows, "", "", exp.missing, ex.filename(T, "xlsx"))
    assert page.calls == []
    _untouched(at)


def test_alla_ark_lists_the_other_sheets_and_keeps_the_cards_locked_row(page):
    at = page("tiggre", "render_tiggre_page", {})
    at.radio(key="rv_scope_tiggre_c2").set_value(ui.SCOPE_ALL).run()
    assert not at.exception, at.exception
    assert page.calls                                           # nu — efter valet — läses arken
    at.toggle(key="rv_prompt_tiggre_c2").set_value(True).run()
    [p2] = _prompts(at)
    assert p2.splitlines()[1].startswith("Ark: Tiggre-arket, Rick Rule")    # kortets ark först
    todo2 = _todo_lines(p2)
    assert any(x.startswith("- rule:") for x in todo2)          # andra arks nycklar
    assert any(x.startswith("- tiggre:nav · ") for x in todo2)  # c2:s egen rad (tom NAV), inte c1:s
    assert any(x.startswith("- rule:ev_musd · ") for x in todo2)            # Börsdata saknar talet → ChatGPT
    assert not any(x.startswith("- rule:ev_ebitda · ") for x in todo2)      # nattens Börsdata-förslag följer med
    at.toggle(key="rv_prompt_tiggre_c2").set_value(False).run()
    at.radio(key="rv_scope_tiggre_c1").set_value(ui.SCOPE_ALL).run()
    at.toggle(key="rv_prompt_tiggre_c1").set_value(True).run()
    [p1] = _prompts(at)
    assert not any(x.startswith("- tiggre:nav · ") for x in _todo_lines(p1))   # c1 har NAV 500
    assert any(x.startswith("- rule:") for x in _todo_lines(p1))
    _untouched(at)                                              # valet skriver ingenting


def test_the_code_block_form_shows_the_prompt_reads_the_paste_and_asks_the_blanks_last(page):
    at = page("tiggre", "render_tiggre_page", {})
    at.toggle(key="rv_form_tiggre_c2").set_value(True).run()
    assert not at.exception, at.exception
    [p] = _prompts(at)                                          # direkt — inget "Visa prompten" behövs
    assert ex.CODE_RULE in p and "Bifogat:" not in p and "  Instruktion/definition: " in p
    at.text_area(key="rv_imp_txt_tiggre_c2_0").set_value(ANSWER).run()
    assert not at.exception, at.exception
    cands = at.session_state["tiggre"]["candidates"]
    assert cands[1].get("mcap") is None                         # inget skrivs innan knappen
    assert list(at.session_state[ui.ASKED + T]) == ["tiggre:screen.fs", "tiggre:screen.permits"]
    _untouched(at)
    at.button(key="rv_imp_go_tiggre_c2").click().run()
    assert not at.exception, at.exception
    cands = at.session_state["tiggre"]["candidates"]
    assert cands[1]["mcap"] == 120.0 and cands[0].get("mcap") is None
    lines = _todo_lines(_prompts(at)[0])                        # kodblocksformen med alla fält: också sist, märkta
    assert [x.split(" · ")[0] for x in lines[-2:]] == ["- tiggre:screen.fs", "- tiggre:screen.permits"]
    assert all(x.endswith(ex.AGAIN) for x in lines[-2:]) and not any(x.endswith(ex.AGAIN) for x in lines[:-2])
    at.radio(key="rv_round_tiggre_c2").set_value("60").run()    # allt ryms: de tomma sist, märkta
    lines = _todo_lines(_prompts(at)[0])
    assert [x.split(" · ")[0] for x in lines[-2:]] == ["- tiggre:screen.fs", "- tiggre:screen.permits"]
    assert all(x.endswith(ex.AGAIN) for x in lines[-2:]) and not any(x.endswith(ex.AGAIN) for x in lines[:-2])
    at.radio(key="rv_round_tiggre_c2").set_value("30").run()    # nya fält tar omgången
    p30 = _prompts(at)[0]
    assert "Omgång: 30 av " in p30 and "Fält att fylla i (30 st " in p30
    assert "Feasibility Study complete (DFS/BFS) — " in p30 and "[nästa omgång — fyll inte i nu]" in p30
    assert any("Omgång: 30 av " in c.value for c in at.caption)
    at.radio(key="rv_round_tiggre_c2").set_value("alla").run()  # tillbaka till standardläget: inget märkt
    at.toggle(key="rv_form_tiggre_c2").set_value(False).run()
    at.toggle(key="rv_prompt_tiggre_c2").set_value(True).run()
    [plain] = _prompts(at)
    assert "Bifogat:" in plain and ex.AGAIN not in plain and "Omgång:" not in plain
    _untouched(at, dict(STORES, tiggre=at.session_state["tiggre"]))     # bara Tiggre-kortet c2 fick sitt mcap


# ── "Alla ark": Durrett 10-steg + Wolf Asymmetry, och raden utan registrets karta ────────────────────────────────
COMPANY = {"ticker": T, "name": NAME, "commodity": "Guld", "stage": "developer", "fields": {}}
WITH_DURRETT = dict(copy.deepcopy(STORES), confidence={"companies": {T: COMPANY}, "commodity_overrides": {}})
# Rick Rule har bara en rad på den bara formen 'EXA' — ett annat (påhittat) bolag
OTHER = {"id": "p9", "ticker": "EXA", "name": "Exempel USA Inc", "commodity": "Koppar", "date": "2026-09-01",
         "price": 9.0, "aisc": 777.0}
WITH_OTHER = dict(copy.deepcopy(STORES), producers={"producers": [OTHER], "royalty": []})


def test_alla_ark_from_wolf_asymmetry_asks_durretts_own_fields_and_each_shared_field_once():
    stores = copy.deepcopy(WITH_DURRETT)
    row = stores["confidence"]["companies"][T]
    wanted, left = ui._all_sheets(T, ["asymmetry"], stores, None)
    assert wanted[0] == "asymmetry" and "confidence" in wanted and not left
    assert "asymmetry" not in ui._all_sheets(T, ["confidence"], stores, None)[0]  # Durrett täcker Wolf Asymmetry
    exp = ex.merge_shared(ex.build(T, stores, wanted, rows={"asymmetry": row, "confidence": row}))
    asym = {f.path for f in cat.fields_for("asymmetry", row)}
    conf = {f.path for f in cat.fields_for("confidence", row)}
    assert asym < conf
    shared = [r for r in exp.rows if r["_sheet"] in cat.CONFIDENCE_SHEETS]
    paths = [r["_path"] for r in shared]
    assert len(paths) == len(set(paths)) and set(paths) == conf               # varje Durrett-fält, en gång
    assert {r["_path"] for r in shared if r["_sheet"] == "asymmetry"} == asym  # kortets egna nycklar för sina fält
    keys = [r["key"] for r in exp.rows]
    assert keys.count("confidence:fields.atm_program") == 1 and "asymmetry:fields.atm_program" not in keys
    # luckorna: Wolf Asymmetrys alla och Durretts alla — en Durrett-lucka i ett delat fält på kortets nyckel
    got = {(it.sheet, it.path) for it in exp.missing}
    assert {(it.sheet, it.path) for it in ex.build(T, stores, ["asymmetry"], rows={"asymmetry": row}).missing} <= got
    for it in ex.build(T, stores, ["confidence"], rows={"confidence": row}).missing:
        assert ("confidence", it.path) in got or ("asymmetry", it.path in asym and it.path) in got, it
    moved = [it for it in exp.missing if it.sheet == "asymmetry" and it.reason.startswith("Durrett 10-steg: ")]
    assert moved
    for it in moved:                                                          # köpkritisk på kortets rad
        assert next(r for r in exp.rows if r["key"] == f"asymmetry:{it.path}")["required"]
    p = ex.build_prompt(exp.ticker, exp.name, exp.rows, missing=exp.missing, answer_form=ex.FORM_CODE)
    assert not any(f"[confidence:{x}]" in p for x in asym)                   # ingen lucka på en andra nyckel
    todo = [x.split(" · ")[0][2:] for x in _todo_lines(p)]
    assert len(todo) == len({x.split(":", 1)[1] if x.split(":")[0] in cat.CONFIDENCE_SHEETS else x for x in todo})
    one = ex.build(T, stores, ["confidence"], rows={"confidence": row})      # utan båda arken: oförändrat
    before = list(one.rows)
    assert ex.merge_shared(one) is one and one.rows == before


def test_alla_ark_without_the_registry_map_leaves_out_another_companys_bare_row():
    stores = copy.deepcopy(WITH_OTHER)
    wanted, left = ui._all_sheets(T, ["tiggre"], stores, None)
    assert "rule" not in wanted and left == [("rule", "EXA")]
    assert "scorecard" in wanted          # kortet importen skriver i: kandidaten med exakt ticker (Tiggre)
    assert ui._all_sheets(T, ["tiggre"], stores, {"EXA": "EXA"}) == (["tiggre", "scorecard"], [])   # kartan avgör
    assert "rule" in ui._all_sheets(T, ["tiggre"], stores, {"EXA": "EXA.ST"})[0]
    assert ui._row_on("rule", T, stores) == "EXA" and ui._row_on("tiggre", T, stores) == T
    # en utländsk notering tar aldrig den bara raden, och en bar korttickers egen rad är ingen tvekan
    assert ui._all_sheets("EXB.TO", [], stores, None) == ([], [])
    assert ui._all_sheets("EXA", [], stores, None)[1] == []


def _asym_card(page):
    at = page("asymmetry.ui", "render_asymmetry_page", {}, stores=WITH_DURRETT)
    at.radio(key="asym_mode").set_value("Ark").run()
    assert not at.exception, at.exception
    [k] = [str(r.key)[len("rv_scope_"):] for r in at.radio if str(r.key).startswith("rv_scope_")]
    # sidan lägger själv till sina standardnycklar i lagret när den läses — jämför med det, inte med fixturen
    ref = {n: copy.deepcopy(at.session_state[n]) for n in WITH_DURRETT if n in at.session_state}
    return at, k, dict(copy.deepcopy(WITH_DURRETT), **ref)


def test_the_wolf_asymmetry_card_in_alla_ark_lists_durretts_fields_once(page):
    at, k, ref = _asym_card(page)
    at.radio(key=f"rv_scope_{k}").set_value(ui.SCOPE_ALL).run()
    at.toggle(key=f"rv_form_{k}").set_value(True).run()
    assert not at.exception, at.exception
    [p] = _prompts(at)
    assert p.splitlines()[1].startswith("Ark: Wolf Asymmetry")
    todo = [x.split(" · ")[0][2:] for x in _todo_lines(p)]
    assert todo.count("confidence:fields.atm_program") == 1
    conf_paths = [x.split(":", 1)[1] for x in todo if x.split(":")[0] in cat.CONFIDENCE_SHEETS]
    assert len(conf_paths) == len(set(conf_paths))                          # ingen sökväg två gånger
    assert any(x.startswith("asymmetry:") for x in todo) and any(x.startswith("rule:") for x in todo)
    _untouched(at, ref)                                                     # valet skriver ingenting
    # svaret läses in i samma kort: Wolf Asymmetrys och Durretts nycklar hamnar i samma bolagsrad
    ans = "\n".join(["```csv", ex.ANSWER_HEADER,
                     f"{T};asymmetry:fields.npv_musd;250;MUSD;Q3 s.4;primary;2026-10-01;high;NPV efter skatt",
                     f"{T};confidence:fields.atm_program;Nej;;Q3 s.9;primary;2026-10-01;high;Inget ATM-program",
                     f"{T};confidence:fields.dilution_score;;;;;;;", "```"])
    at.text_area(key=f"rv_imp_txt_{k}_0").set_value(ans).run()
    assert not at.exception, at.exception
    _untouched(at, ref)                                                     # inget skrivs innan knappen
    assert list(at.session_state[ui.ASKED + T]) == ["confidence:fields.dilution_score"]
    at.button(key=f"rv_imp_go_{k}").click().run()
    assert not at.exception, at.exception
    got = at.session_state["confidence"]["companies"][T]["fields"]
    assert got["npv_musd"]["value"] == 250.0 and got["atm_program"]["value"] is False


def test_alla_ark_without_the_map_says_which_sheet_was_left_out_and_sends_none_of_its_figures(page):
    at = page("tiggre", "render_tiggre_page", {}, stores=WITH_OTHER)
    at.radio(key="rv_scope_tiggre_c2").set_value(ui.SCOPE_ALL).run()
    at.toggle(key="rv_form_tiggre_c2").set_value(True).run()
    assert not at.exception, at.exception
    [p] = _prompts(at)
    assert "Rick Rule" not in p.splitlines()[1] and "\n- rule:" not in p
    assert "Exempel USA Inc" not in p and "777" not in p and "Koppar" not in p
    caps = " ".join(c.value for c in at.caption)
    assert "Registrets tickerkarta kunde inte läsas, så Rick Rule ('EXA') togs inte med" in caps
    _untouched(at, WITH_OTHER)


def test_thors_code_block_text_points_to_a_sheet_not_to_an_import_box_it_lacks(page):
    kw = {"ticker": T, "stores": STORES, "sheets": None, "key": "thor_x", "importable": False, "blob": None,
          "name": NAME}
    at = page("review.chatgpt_ui", "render_export", kw)
    assert not [r for r in at.radio if str(r.key).startswith("rv_scope_")]      # Thor tar redan alla ark
    assert "i valfritt ark bolaget finns i" in at.toggle(key="rv_form_thor_x").help
    at.toggle(key="rv_form_thor_x").set_value(True).run()
    assert not at.exception, at.exception
    caps = " ".join(c.value for c in at.caption)
    assert "klistra in kodblocket ChatGPT svarar med i valfritt ark bolaget finns i — ingen fil behövs" in caps
    assert "Läs tillbaka svaret" not in caps and "Läs tillbaka svaret" not in at.toggle(key="rv_form_thor_x").help


def test_alla_ark_reads_the_nightly_numbers_also_from_the_scorecard(page):
    kw = {"ticker": T, "stores": None, "sheets": ["scorecard"], "key": "sc_x", "blob": None, "name": NAME,
          "targets": {}}
    at = page("review.chatgpt_ui", "render_export", kw)
    at.radio(key="rv_scope_sc_x").set_value(ui.SCOPE_ALL).run()
    at.toggle(key="rv_form_sc_x").set_value(True).run()
    assert not at.exception, at.exception
    todo = _todo_lines(_prompts(at)[0])
    assert any(x.startswith("- rule:ev_musd · ") for x in todo)             # Börsdata saknar talet → ChatGPT
    assert not any(x.startswith("- rule:ev_ebitda · ") for x in todo)       # nattens förslag, som från Rick Rule
    _untouched(at)
