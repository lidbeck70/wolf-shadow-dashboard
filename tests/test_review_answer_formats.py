"""
review/answers + review/importer — ChatGPT-svaret läses in i de format ChatGPT faktiskt skickar (PR 2, våg 1).

Nytt: en Markdown-tabell med lodstreck (kopiera-knappen), ett svar uppdelat i flera kodblock (ett fortsättningsblock
utan rubrikrad läses ihop), en valuta före talet ('USD 1 250' → tal + enhet, aldrig omräknat) och arkets namn som
prefix ('Rick Rule:unit_cost'). Ett kodblock som inte lästes står i svarets notes — och syns i importen — i stället
för att raderna försvinner tyst. Dagens garantier står kvar: ren text är inget svar, 'abc' och '12-24' är inga tal,
extraktionens JSON har källan 's. 4', och ett CSV-svar utan staket läses som förr även om ett ensamt slutstaket
följer. Påhittade bolag, inget nätverk.
"""
import copy
import json
import os
import sys

import pytest
import streamlit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import controls as ctl  # noqa: E402
import storage  # noqa: E402
from review import answers as an  # noqa: E402
from review import catalog as cat  # noqa: E402
from review import export as ex  # noqa: E402
from review import importer as im  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD = ex.ANSWER_HEADER
PIPE_HEAD = "| " + " | ".join(HEAD.split(";")) + " |"
ROW1 = "EXA.ST;rule:mine_life;9;år;Rapport 2026 s. 4;primary;2026-08-01;high;"
ROW2 = "EXA.ST;rule:nav_musd;2100;MUSD;43-101 2025;primary;2026-03-01;high;efter skatt"


def _row(**kw) -> dict:
    return {"id": "p1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Koppar", "price": 4.1, **kw}


def _exp(row=None):
    row = row if row is not None else _row()
    stores = {"producers": {"producers": [row], "royalty": []}}
    return ex.build("EXA.ST", stores, ["rule"], rows={"rule": row}), row


def _fence(*lines) -> str:
    return "```csv\n" + "\n".join(lines) + "\n```"


# ── Markdown-tabellen ────────────────────────────────────────────────────────
def test_a_pipe_table_is_read():
    """Kopiera-knappen ger tabellen med text runt, justeringsrad, kodformat och ett ';' i en cell."""
    text = "\n".join([
        "Här är svaret för Exempel Guld AB:", "",
        PIPE_HEAD,
        "|---|:---|---:|---|---|---|---|---|---|",
        "| EXA.ST | `rule:mine_life` | 9 | år | Rapport 2026; s. 4 | primary | 2026-08-01 | high | a \\| b |",
        "| EXA.ST | rule:nav_musd | 2 100 | MUSD | 43-101 2025 | primary | 2026-03-01 | medium | |",
        "", "Säg till om du vill ha mer."])
    got = an.read_text(text)
    assert [(a.line, a.ticker, a.key, a.value) for a in got] == [
        (2, "EXA.ST", "rule:mine_life", "9"), (3, "EXA.ST", "rule:nav_musd", "2 100")]
    a = got[0]
    assert (a.unit, a.source, a.source_type, a.date, a.confidence, a.comment) == (
        "år", "Rapport 2026; s. 4", "primary", "2026-08-01", "high", "a | b")    # cellen delas aldrig på ';'
    assert got.notes == []
    # i ett kodstaket läses tabellen likadant, och granskningen före Skriv in är densamma som för CSV
    fenced = an.read_text("```markdown\n" + text + "\n```")
    assert [(a.key, a.value) for a in fenced] == [(a.key, a.value) for a in got]
    e, _r = _exp()
    res = im.check(got, e)
    assert {c.key: c.new for c in res.changes} == {"rule:mine_life": 9.0, "rule:nav_musd": 2100.0}


# ── Flera kodblock ───────────────────────────────────────────────────────────
def test_a_csv_split_in_two_blocks_is_merged():
    """ChatGPT delar ett långt svar: andra blocket fortsätter utan rubrikrad — båda raderna läses."""
    text = "Del 1:\n" + _fence(HEAD, ROW1) + "\n(fortsättning)\n" + _fence(ROW2)
    got = an.read_text(text)
    assert [(a.line, a.key) for a in got] == [(2, "rule:mine_life"), (3, "rule:nav_musd")]
    assert got.notes == []
    assert got[1].value == "2100" and got[1].comment == "efter skatt"
    # två block som båda har rubrikraden läses också båda
    both = an.read_text(_fence(HEAD, ROW1) + "\n" + _fence(HEAD, ROW2))
    assert [a.key for a in both] == ["rule:mine_life", "rule:nav_musd"] and both.notes == []
    # samma sak med en tabell som fortsätter i nästa block
    pipe = lambda r: "| " + " | ".join(r.split(";")) + " |"    # noqa: E731
    tab = an.read_text(_fence(PIPE_HEAD, "|---|---|---|---|---|---|---|---|---|", pipe(ROW1)) + "\n"
                       + _fence(pipe(ROW2)))
    assert [a.key for a in tab] == ["rule:mine_life", "rule:nav_musd"] and tab.notes == []
    # ett avklippt svar: sista staket stängs aldrig — blocket läses ändå
    cut = an.read_text(_fence(HEAD, ROW1) + "\n```csv\n" + ROW2)
    assert [a.key for a in cut] == ["rule:mine_life", "rule:nav_musd"] and cut.notes == []
    assert [a.key for a in an.read_text("```csv\n" + HEAD + "\n" + ROW1)] == ["rule:mine_life"]


def test_a_stray_block_is_reported_not_dropped():
    """Ett block som inte är en fortsättning (andra kolumner, inget svar) läses inte — men det står i notes."""
    short = "EXA.ST;rule:nav_musd;2100;MUSD"                    # sista kolumnerna saknas — inte samma antal
    got = an.read_text(_fence(HEAD, ROW1) + "\n" + _fence(short) + "\n```\nTack!\n```")
    assert [a.key for a in got] == ["rule:mine_life"]
    assert len(got.notes) == 1
    note = got.notes[0]
    assert note.startswith("2 kodblock lästes inte (block 2 och 3 av 3) — kontrollera att svaret kom med helt")
    # ett block före rubrikraden har inga kolumner att läsas med — det står också i notes
    early = an.read_text(_fence(ROW2) + "\n" + _fence(HEAD, ROW1))
    assert [a.key for a in early] == ["rule:mine_life"]
    assert early.notes and early.notes[0].startswith("1 kodblock lästes inte (block 1 av 2)")
    # JSON-svaret läses som förr; ett block bredvid det står i notes
    rows = [{"Ticker": "EXA.ST", "Fältnyckel": "rule:mine_life", "Värde": 9, "Källa": "x", "Säkerhet": "high"}]
    js = an.read_text("```json\n" + json.dumps(rows) + "\n```\n" + _fence(HEAD, ROW2))
    assert [a.key for a in js] == ["rule:mine_life"] and js.notes[0].startswith("1 kodblock lästes inte (block 2")
    # ett tomt kodblock har inget att tappa
    assert an.read_text(_fence(HEAD, ROW1) + "\n```\n```").notes == []
    # avklippt mitt i en rad: blocket läses inte (en halv rad gissas aldrig) — och det syns
    cut = an.read_text(_fence(HEAD, ROW1) + "\n```csv\n" + ROW2 + "\nEXA.ST;rule:unit_cost;2,")
    assert [a.key for a in cut] == ["rule:mine_life"] and cut.notes[0].startswith("1 kodblock lästes inte")


def test_one_block_reads_exactly_as_before_without_notes():
    text = "Svar:\n" + _fence(HEAD, ROW1, ROW2) + "\nLycka till"
    got = an.read_text(text)
    assert isinstance(got, list) and got.notes == []
    assert [(a.line, a.key, a.value, a.unit, a.source) for a in got] == [
        (2, "rule:mine_life", "9", "år", "Rapport 2026 s. 4"), (3, "rule:nav_musd", "2100", "MUSD", "43-101 2025")]
    assert [a.key for a in an.read_text("\n".join([HEAD, ROW1]))] == ["rule:mine_life"]
    file_rows = an.read_file(("\ufeff" + _fence(HEAD, ROW1) + "\n" + _fence("x")).encode("utf-8"), "svar.txt")
    assert [a.key for a in file_rows] == ["rule:mine_life"] and file_rows.notes    # uppladdad text likadant


def test_a_stray_closing_fence_after_unfenced_csv_reads_as_before():
    """Bara slutstaketet kom med (början klipptes bort vid kopieringen): texten läses som förr, inget fel."""
    for tail in ("\n```\nTack!", "\n```\nTack!\n```", "\n```\n\nSäg till om du vill ha fler fält.", "\n```"):
        got = an.read_text(HEAD + "\n" + ROW1 + tail)
        assert [(a.line, a.key, a.value) for a in got] == [(2, "rule:mine_life", "9")], tail
        assert got.notes == [], tail
    # ett avklippt svar (inget före första staketet) läses fortfarande till slutet
    assert [a.key for a in an.read_text("Svar:\n```csv\n" + HEAD + "\n" + ROW1)] == ["rule:mine_life"]
    with pytest.raises(an.ImportFormatError):
        an.read_text("hej\nbara text\n```\nTack!")


def test_a_continuation_row_may_leave_out_an_empty_last_column():
    """ChatGPT skriver ofta inget ';' efter en tom Kommentar — fortsättningsblocket läses ändå."""
    row2 = ROW2.rsplit(";", 1)[0]                              # 8 kolumner: Kommentar och dess ';' saknas
    got = an.read_text(_fence(HEAD, ROW1) + "\n" + _fence(row2))
    assert [(a.line, a.key, a.value, a.confidence, a.comment) for a in got] == [
        (2, "rule:mine_life", "9", "high", ""), (3, "rule:nav_musd", "2100", "high", "")]
    assert got.notes == []
    # fler kolumner än rubrikraden, eller fler saknade kolumner: inte en fortsättning — det står i notes
    for odd in (ROW2 + ";extra", ROW2.rsplit(";", 2)[0], "EXA.ST;rule:nav_musd;2100"):
        res = an.read_text(_fence(HEAD, ROW1) + "\n" + _fence(odd))
        assert [a.key for a in res] == ["rule:mine_life"] and res.notes, odd


def test_prose_naming_the_key_above_a_table_does_not_hide_it():
    """Kopiera-knappen tar med texten ovanför: 'fältnyckel' eller 'Key' där gör inte tabellen oläslig."""
    table = "\n".join([PIPE_HEAD, "|---|---|---|---|---|---|---|---|---|",
                       "| EXA.ST | rule:mine_life | 9 | år | s. 4 | primary | 2026-08-01 | high | |"])
    for prose in ("Här är en rad per fältnyckel:", "Key figures for Exempel Guld AB:"):
        for text in (prose + "\n\n" + table, "```markdown\n" + prose + "\n" + table + "\n```"):
            got = an.read_text(text)
            assert [(a.line, a.key, a.value, a.unit) for a in got] == [(2, "rule:mine_life", "9", "år")], text
    # CSV läses som förr när texten ovanför nämner nyckeln
    got = an.read_text("En rad per fältnyckel; se nedan\n" + _fence(HEAD, ROW1))
    assert [a.key for a in got] == ["rule:mine_life"]


def test_a_text_line_with_a_pipe_after_the_table_is_not_a_row():
    """'Källor: … | …' under tabellen är text, inte ett svar från ett annat bolag; fetstil är bara formatering."""
    bold = "| " + " | ".join(f"**{h}**" for h in HEAD.split(";")) + " |"
    text = "\n".join(["Här är svaret:", "", bold, "|---|---|---|---|---|---|---|---|---|",
                      "| EXA.ST | **rule:mine_life** | **9** | år | s. 4 | primary | 2026-08-01 | high | |", "",
                      "Källor: 43-101 (2025) | Q2-rapport s. 3"])
    got = an.read_text(text)
    assert [(a.ticker, a.key, a.value) for a in got] == [("EXA.ST", "rule:mine_life", "9")]
    e, _r = _exp()
    assert im.other_tickers(got, e) == {}
    assert [(c.key, c.new) for c in im.check(got, e).changes] == [("rule:mine_life", 9.0)]
    # en tabell utan lodstreck först läses som förr
    plain = "Ticker | Fältnyckel | Värde\n--- | --- | ---\nEXA.ST | rule:mine_life | 9"
    assert [(a.key, a.value) for a in an.read_text(plain)] == [("rule:mine_life", "9")]


def test_the_unread_note_explains_continuation_only_for_row_blocks():
    """Förklaringen om fortsättningsblock står bara när ett oläst block ser ut som tabellrader."""
    thanks = an.read_text(_fence(HEAD, ROW1) + "\n```\nTack!\n```").notes
    assert thanks == ["1 kodblock lästes inte (block 2 av 2) — kontrollera att svaret kom med helt."]
    rows = an.read_text(_fence(HEAD, ROW1) + "\n" + _fence("EXA.ST;rule:nav_musd;2100")).notes
    assert len(rows) == 1 and "samma tecken mellan kolumnerna" in rows[0] and "avgränsare" not in rows[0]
    js = [{"Ticker": "EXA.ST", "Fältnyckel": "rule:mine_life", "Värde": 9}]
    notes = an.read_text("```json\n" + json.dumps(js) + "\n```\n" + _fence(HEAD, ROW2)).notes
    assert notes == ["1 kodblock lästes inte (block 2 av 2) — kontrollera att svaret kom med helt."]


# ── Valuta före talet ────────────────────────────────────────────────────────
@pytest.mark.parametrize("raw,value,unit", [
    ("USD 1 250", 1250.0, "USD"), ("CAD 45.2 M", 45.2, "CAD M"), ("SEK 12,5", 12.5, "SEK"),
    ("kr 12", 12.0, "kr"), ("€1250/oz", 1250.0, "€/oz"), ("£ 3,5", 3.5, "£"), ("-$3,2", -3.2, "$"),
    ("usd 1250", 1250.0, "usd"),
])
def test_a_currency_before_the_number_becomes_the_unit(raw, value, unit):
    v, u, w = an.parse_number(raw)
    assert v == pytest.approx(value) and u == unit and w == ""


def test_currency_prefix_never_guesses():
    v, u, w = an.parse_number("$1,250")                        # som '1,250': decimal, med varning
    assert v == pytest.approx(1.25) and u == "$" and "tusental" in w
    for raw in ("USD", "USD 12–14", "kronor 12", "XYZ 12", "USD abc"):
        v, _u, err = an.parse_number(raw)
        assert v is None and "inte ett tal" in err, raw
    # poäng 0–2 läses som förr — en valuta gör inte '2' till en poäng
    ds = next(f for f in cat.fields_for("rule", {}, position_pct=99.0) if f.path == ctl.DS_FIELDS[0].key)
    assert "0, 1 eller 2" in an.coerce(ds, "USD 2")[1]


def test_usd_prefix_reads_and_a_currency_mismatch_stays_unticked():
    """'USD 1 250' blir 1250 med enheten USD; 'CAD 1 250' mot arkets MUSD varnar och kryssas aldrig i."""
    e, _r = _exp()
    ok = im.check(an.read_text("\n".join([HEAD, "EXA.ST;rule:nav_musd;USD 1 250;;43-101 2025;primary;;high;"])), e)
    (c,) = ok.changes
    assert (c.new, c.unit) == (1250.0, "USD") and c.default_use
    bad = im.check(an.read_text("\n".join([HEAD, "EXA.ST;rule:nav_musd;CAD 1 250;;43-101 2025;primary;;high;"])), e)
    (c,) = bad.changes
    assert c.new == 1250.0 and c.unit == "CAD"                  # talet står kvar — inget räknat om
    assert any("Valutan CAD" in w for w in c.warnings) and not c.default_use


# ── Arkprefixet ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("key", ["Rick Rule:unit_cost", "rick  rule : unit_cost", "Rule: unit_cost", " RULE:unit_cost",
                                 "rule:unit_cost"])
def test_sheet_prefix_case_spacing_and_label_resolve(key):
    e, _r = _exp()
    f, why = im.resolve(key, e.fields)
    assert why == "" and f.key == "rule:unit_cost"


def test_sheet_label_prefix_reads_into_the_sheet_and_unknown_stays_unknown():
    e, _r = _exp()
    res = im.check(an.read_text("\n".join([HEAD, "EXA.ST;Rick Rule:unit_cost;2,5;USD/lb;Q2 s. 3;primary;;high;"])), e)
    assert [(c.key, c.new) for c in res.changes] == [("rule:unit_cost", 2.5)] and not res.issues
    assert im.answer_sheets(an.read_text("\n".join([HEAD, "EXA.ST;Rick Rule:unit_cost;2,5;;;;;;"])), e,
                            "EXA.ST") == ["rule"]
    assert im.resolve("Rick:unit_cost", e.fields) == (None, "okänd fältnyckel")             # inte ett arknamn
    assert im.resolve("rule:UNIT_COST", e.fields) == (None, "okänd fältnyckel")             # bara prefixet
    f, why = im.resolve("Royalty C:level", e.fields)
    assert f is None and why.startswith("hör till Royalty C")


# ── Dagens garantier ─────────────────────────────────────────────────────────
def test_todays_guarantees_hold():
    with pytest.raises(an.ImportFormatError):
        an.read_text("hej\nbara text")
    with pytest.raises(an.ImportFormatError):
        an.read_text("```\nhej\n```\n```\nbara text\n```")
    for raw in ("abc", "12-24"):
        v, _u, err = an.parse_number(raw)
        assert v is None and "inte ett tal" in err
    schema = {"fields": {"aisc": {"value": 1250, "unit": "USD/oz", "page": 4, "quote": "AISC $1,250",
                                  "confidence": "high"}}}
    got = an.read_text("```json\n" + json.dumps(schema) + "\n```")
    assert len(got) == 1 and got[0].source == "s. 4" and got.notes == []


# ── Importen visar raden (AppTest) ───────────────────────────────────────────
STORES = {
    "producers": {"producers": [{"id": "p1", "ticker": "EXA.ST", "name": "Exempel Guld AB", "commodity": "Guld",
                                 "date": "2026-09-01", "price": 3000.0}], "royalty": []},
    "scoring": {"sprott": [], "durrett": []},
    "insider": {"signals": []},
    "tiggre": {"candidates": [], "positions": [], "closed": [], "parked": []},
    "holdings": {"swing": [], "ovtlyr": [], "long": [], "momentum": [], "tiggre": [], "closed": [], "cash": 0},
    "scorecard": {"cards": {}},
    "confidence": {"companies": {}, "commodity_overrides": {}},
}


def _app():
    import os as _o
    import sys as _s
    _s.path.insert(0, _o.environ["AF_TEST_ROOT"])
    import producers
    producers.render_producers_page(sheet="Rick Rule")


def test_the_import_shows_the_unread_block_and_writes_nothing(monkeypatch):
    from streamlit.testing.v1 import AppTest
    stores = copy.deepcopy(STORES)
    monkeypatch.setattr(storage, "session_load", lambda name, default=None, legacy_file=None:
                        streamlit.session_state.setdefault(name, copy.deepcopy(stores.get(name, default))))
    monkeypatch.setattr(storage, "load_error", lambda name: None)
    monkeypatch.setattr(storage, "is_dirty", lambda name: False)
    monkeypatch.setattr(storage, "last_saved", lambda name: None)

    def _no_save(*a, **k):
        raise AssertionError("importen får aldrig spara till GitHub")
    monkeypatch.setattr(storage, "save_json", _no_save)
    monkeypatch.setattr(storage, "save_session", _no_save)
    import gist_storage
    import refresh_ui
    import screens_ui
    monkeypatch.setattr(refresh_ui, "load_refresh", lambda: {})
    monkeypatch.setattr(screens_ui, "load_screens", lambda: {})
    monkeypatch.setattr(gist_storage, "load_blob", lambda *a, **k: None)
    monkeypatch.setenv("AF_TEST_ROOT", ROOT)
    at = AppTest.from_function(_app, default_timeout=90)
    at.run()
    assert not at.exception, at.exception
    answer = (_fence(HEAD, "EXA.ST;rule:mine_life;14;år;43-101 2025;primary;2025-03-01;high;") + "\n"
              + _fence("EXA.ST;rule:nav_musd;2100"))
    at.text_area(key="rv_imp_txt_rule_p1_0").set_value(answer).run()
    assert not at.exception, at.exception
    warns = " ".join(w.value for w in at.warning)
    assert "1 kodblock lästes inte (block 2 av 2)" in warns
    assert at.session_state["producers"]["producers"][0].get("mine_life") is None    # inget skrivs före knappen
    assert at.button(key="rv_imp_go_rule_p1").label == "Skriv in 1 ändring"
