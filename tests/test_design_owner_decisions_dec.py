"""
Ägarens beslut 2026-12-02 (efter PR 24):

  1. ⚙️ Inställningar: de låsta regelkorten ligger i EN hopfälld rad, "Reglerna (låsta) · 15 strategier"
     (st.expander, nyckel settings_rules, 44 px). Samma kort ur rules_rows(), varje värde ordagrant; noten om
     källan syns under raden. Inget skrivs när sidan öppnas.
  2. 🎯 Scorecard: nyckeltalsparet (de två st.metric i kpis_scorecard) syns kvar på telefonen — ingen CSS döljer det.

Bara visning: reglerna, raderna och nycklarna är desamma.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_watch_ui as twu  # noqa: E402
from ui import settings as us  # noqa: E402
from ui import shell, tables  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _settings():
    from ui.settings import render_settings_page
    render_settings_page()


def _settings_app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    import data_health
    monkeypatch.setattr(data_health, "run_all_probes", lambda: [])                  # inga nätverksprober
    repo = twu.fake_repo(monkeypatch, {"settings": {"capital": None}})
    return AppTest.from_function(_settings, default_timeout=60), repo


def _no_css_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


# ── 1. Inställningar: reglerna hopfällda ─────────────────────────────────────
def test_settings_rules_sit_in_one_collapsed_row_with_every_card_inside(monkeypatch):
    import strategy_rules as sr
    at, repo = _settings_app(monkeypatch)
    before = json.dumps(repo, sort_keys=True)
    at.run()
    assert not at.exception, at.exception
    assert json.dumps(repo, sort_keys=True) == before                              # öppna sidan skriver inget
    n = len(sr.PLAYBOOKS)                                                          # 15 i dag
    assert len(us.rules_rows()) == n
    title = f"Reglerna (låsta) · {n} strategier"
    rules = [e for e in at.expander if e.label.startswith(us.RULES_TITLE)]
    assert len(rules) == 1
    (exp,) = rules
    assert exp.label == title
    assert exp.proto.expanded is False                                             # hopfälld när sidan öppnas
    inside = [m.value for m in exp.markdown if "wolf-rule-cards" in m.value]
    assert inside == [tables.cards_html(us.rules_rows(), "Strategi")]              # samma kort, i raden
    assert len([m for m in at.markdown if "wolf-rule-cards" in m.value]) == 1      # bara där, en gång
    # ingen dubbel rubrik ovanför raden; noten om källan syns utanför den
    assert not [m for m in at.markdown if m.value.strip() == "#### Reglerna (låsta)"]
    note = [m for m in at.markdown if "Ur strategy_rules.py och allokeraren" in m.value]
    assert note and not [m for m in exp.markdown if "Ur strategy_rules.py och allokeraren" in m.value]
    # sidans övriga delar som förr: kapitalet, benchmarktabellen, kalkylatorn och datakällorna
    assert at.number_input(key="settings_capital").value == 0.0
    labels = [e.label for e in at.expander]
    assert labels.index(title) < labels.index("Positionskalkylator") < labels.index("Datakällor")
    assert [d for d in at.dataframe if "Standardbolag" in d.value.columns]


def test_the_collapsed_row_is_a_44px_target_and_keyed():
    assert us.RULES_KEY == tables.SETTINGS_RULES_KEY == "settings_rules"
    css = _no_css_comments(tables.SETTINGS_RULES_CSS)
    assert f".st-key-{us.RULES_KEY} summary {{ min-height: 44px; box-sizing: border-box; }}" in css
    sels = [s.strip() for chunk in re.findall(r"([^{}]+)\{[^{}]*\}", css) for s in chunk.split(",") if s.strip()]
    assert sels == [f".st-key-{us.RULES_KEY} summary"]                             # når bara den raden
    assert tables.SETTINGS_RULES_CSS in shell.parts_css() and tables.SETTINGS_RULES_CSS in shell.shell_css()
    # nyckeln sitter på expanderanropet självt (inte i en kommentar)
    import ast
    tree = ast.parse(open(os.path.join(ROOT, "ui", "settings.py"), encoding="utf-8").read())
    calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
             and c.func.attr == "expander" and any(k.arg == "key" for k in c.keywords)]
    keys = [ast.unparse(k.value) for c in calls for k in c.keywords if k.arg == "key"]
    assert keys == ["RULES_KEY"]
    exp = [k for c in calls for k in c.keywords if k.arg == "expanded"]
    assert [ast.unparse(k.value) for k in exp] == ["False"]


# ── 2. Scorecard: nyckeltalsparet syns på telefonen ──────────────────────────
def test_scorecard_metric_pair_stays_visible_on_the_phone():
    """Ingen regel i panelens stilblock döljer paret: varken en som pekar på kpis_scorecard, på alla kpis_-rader
    (skalets form) eller på st.metric i allmänhet. Pseudoelementen (skalets ::before-dekor) räknas inte."""
    from review import card as rcard
    from ui import css as ucss
    sheets = [rcard.CSS, shell.parts_css(), shell.nav_css(), shell.shell_css(), ucss.CYBERPUNK_CSS]
    hits = 0
    for css in sheets:
        flat = _no_css_comments(css)
        for m in re.finditer(r"([^{}]*)\{([^{}]*)\}", flat):
            sel, body = m.group(1), m.group(2).replace(" ", "")
            if "::" in sel.split(",")[-1] and all("::" in x for x in sel.split(",")):
                continue                                                            # dekor (::before/::after)
            if "kpis_" in sel or 'data-testid="stMetric' in sel:
                hits += 1
                assert "display:none" not in body and "visibility:hidden" not in body, m.group(0)
    assert hits                                                                     # reglerna för paret lästes
    src = open(os.path.join(ROOT, "scorecard.py"), encoding="utf-8").read()
    assert 'key="kpis_scorecard"' in src                                            # paret står kvar i sidan
