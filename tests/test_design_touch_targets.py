"""
LIDSKJALV — tryckytorna panelen över och Plotlys verktygsrad på pekskärm (§2.4, §8.7, §3.5.15 regel 5).

  · ui/shell.TOUCH_CSS ligger i skalets stilblock (parts_css) före tabellernas regler: knappar med help= (båda
    omslagen), popover-knappen, ⓘ i etiketter, kryssrutor OCH reglage, radioval, expanderns rad, fälten och deras
    ikonknappar är minst 44 px på alla sidor — även de gamla Viking-sidorna, vars filer inte rörs
  · tal- och textfältets inre ruta fyller den högre rutan (ingen dubbelram); ikonknapparna är 44 px breda bara på
    telefonen och från 1024 px — vid 641–1023 px står smala fält sida vid sida och behöver sin bredd till värdet
  · i en kolumnrad på datorn står kryssrutan kvar överst (i linje med grannfältets etikett); på telefonen i mitten
  · Plotlys verktygsrad döljs bara på pekskärm (hover: none) — datorn behåller den; Streamlits verktygsrad står kvar
  · inget annat döljs, bara storlekar ändras (inga färger, ramar eller typsnitt), inga sidnycklar eller etiketter
  · rälsarnas chip behåller sitt utseende, och sidornas egna 44 px-regler (Positioner, ARKEN, tabellerna) finns kvar
    och vinner — de ligger senare i dokumentet eller har högre specificitet
"""
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import holdings  # noqa: E402
from review import card as rcard  # noqa: E402
from ui import shell, tables  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSS = shell.TOUCH_CSS
MEDIA = re.compile(r"@media ([^{]+?)\s*\{((?:[^{}]*\{[^{}]*\})*[^{}]*)\}")


def _src(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def _flat(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def _selectors(sels: str) -> list:
    """Selektorlistan delad på komman utanför parenteser (':is(a, b) c' är EN selektor)."""
    out, depth, cur = [], 0, ""
    for ch in sels:
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return [" ".join(s.split()) for s in out + [cur] if s.strip()]


def _rules(css: str) -> dict:
    """{selektor: {egenskap: värde}} för reglerna i css (utan @media); !important tas bort ur värdet."""
    out = {}
    for sels, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        decls = {}
        for d in body.split(";"):
            if ":" in d:
                k, v = d.split(":", 1)
                decls[k.strip()] = v.replace("!important", "").strip()
        for s in _selectors(sels):
            out.setdefault(s, {}).update(decls)
    return out


def _split(css: str):
    """(reglerna utanför @media, {fråga: reglerna i den})."""
    flat = _flat(css)
    media = {}
    for q, body in MEDIA.findall(flat):
        media.setdefault(q.strip(), {}).update(_rules(body))
    return _rules(MEDIA.sub("", flat)), media


TOP, MEDIAS = _split(CSS)


# ── Platsen i stilblocket ────────────────────────────────────────────────────
def test_touch_css_sits_in_the_shell_after_the_buttons_and_before_the_tables():
    parts = shell.parts_css()
    assert parts.count(CSS) == 1 and CSS in shell.shell_css()
    # tabellernas reglage och Inställningars rad (samma specificitet) vinner på ordningen
    assert parts.index("LIDSKJALV · byggstenarna") < parts.index(CSS) < parts.index(tables.CSS)
    assert parts.index(CSS) < parts.index(tables.SETTINGS_RULES_CSS)
    block = shell.style_block()
    assert block.count("<style") == 1 and block.count("</style>") == 1 and "<" not in CSS


# ── 44 px panelen över ───────────────────────────────────────────────────────
def test_help_wrapped_and_popover_buttons_are_44px():
    # help= lägger knappen ett omslag djupare: datorn (stTooltipHoverTarget) och pekskärmen (ett eget div)
    assert shell.HELP_BTN == ('.stButton [data-testid="stTooltipHoverTarget"] > button', '.stButton > div > button')
    for sel in shell.HELP_BTN + (shell.POPOVER_BTN,):
        assert TOP[sel] == {"min-height": "44px"}, sel                  # bara höjden — utseendet står kvar
    assert shell.POPOVER_BTN == '[data-testid="stPopoverButton"]'


def test_label_help_icons_get_44px_without_growing_the_label_row():
    icon = TOP[shell.LABEL_HELP]
    assert icon["min-width"] == icon["min-height"] == "44px" and icon["margin"] == "-14px"   # 16 + 2 × 14 = 44
    assert icon["display"] == "inline-flex" and icon["align-items"] == icon["justify-content"] == "center"
    assert '[data-testid="stWidgetLabel"]' in shell.LABEL_HELP and '[data-testid="stMetricLabel"]' in shell.LABEL_HELP


def test_checkboxes_and_toggles_are_44px_rows():
    rule = TOP['[data-testid="stCheckbox"] label']
    assert rule == {"min-height": "44px", "align-items": "center", "box-sizing": "border-box"}
    # st.toggle har samma DOM i 1.59 (stCheckbox, input role=switch): tabellernas reglage är en st.toggle och
    # träffas av samma selektor — så träffar skalets regel alla reglage
    assert '[data-testid="stCheckbox"] label' in tables.CSS and "st.toggle(" in _src("ui", "tables.py")


def test_a_checkbox_in_a_column_row_keeps_its_place_on_desktop_only():
    col = '[data-testid="stColumn"] [data-testid="stCheckbox"] label'
    assert MEDIAS["(min-width: 641px)"][col] == {"align-items": "flex-start"}
    assert col not in TOP                                                # telefonen staplar kolumnerna: mitten
    assert all(col not in rules for q, rules in MEDIAS.items() if q != "(min-width: 641px)")


def test_radio_options_outside_the_rails_and_expander_rows_are_44px():
    opt = TOP[shell.OPTION]
    assert opt == {"min-height": "44px", "box-sizing": "border-box", "display": "flex", "align-items": "center"}
    assert TOP[shell.SUMMARY] == {"min-height": "44px", "box-sizing": "border-box"}
    assert shell.SUMMARY == '[data-testid="stExpander"] summary'


def test_fields_and_their_icon_buttons_are_44px():
    assert set(shell.FIELDS) == {'[data-testid="stNumberInputContainer"]', '[data-testid="stTextInputRootElement"]',
                                 '.stDateInput [data-baseweb="input"]', '.react-aria-ComboBox > [role="group"]',
                                 '.stMultiSelect [data-baseweb="select"] > div'}
    for sel in shell.FIELDS:
        assert TOP[sel] == {"min-height": "44px"}, sel
    for sel in shell.ICON_BTNS:
        assert TOP[sel] == {"min-height": "44px"}, sel                  # höjden överallt
    assert {'[data-testid="stNumberInputStepDown"]', '[data-testid="stNumberInputStepUp"]',
            '[data-testid="stFileUploader"] button'} <= set(shell.ICON_BTNS)
    # tal- och textfältets inre ruta (egen ram i CYBERPUNK_CSS) fyller den högre rutan — annars två ramar
    for sel in ('[data-testid="stNumberInputContainer"] > input', '[data-testid="stTextInputRootElement"] > input'):
        assert TOP[sel] == {"align-self": "stretch", "height": "auto"}, sel
    assert '[data-testid="stTextInputRootElement"]' in shell.FIELDS


def test_icon_buttons_are_44px_wide_only_where_the_fields_are_wide_enough():
    """Vid 641–1023 px står kolumnerna sida vid sida: 44 px breda stegknappar och rullgardinspilar tryckte undan
    smala fälts värde. Bredden gäller på telefonen (kolumnerna staplas) och från 1024 px."""
    wide = "(max-width: 640px), (min-width: 1024px)"
    for sel in shell.ICON_BTNS:
        assert MEDIAS[wide][sel] == {"min-width": "44px"}, sel
        assert "min-width" not in TOP[sel], sel
        assert all(sel not in rules for q, rules in MEDIAS.items() if q != wide), sel
    assert re.search(r"@media \(max-width: 640px\), \(min-width: 1024px\) \{\s*" +
                     re.escape(shell._sel(shell.ICON_BTNS)) + r" \{ min-width: 44px; \}\s*\}", CSS)


# ── Plotlys verktygsrad ──────────────────────────────────────────────────────
def test_plotly_mode_bar_is_hidden_on_touch_screens_only():
    assert shell.MODEBAR == '[data-testid="stPlotlyChart"] .modebar-container'
    assert MEDIAS["(hover: none)"] == {shell.MODEBAR: {"display": "none"}}
    assert re.search(r"@media \(hover: none\) \{\s*" + re.escape(shell.MODEBAR) + r" \{ display: none !important; \}",
                     CSS)
    assert shell.MODEBAR not in TOP                                      # datorn (hovring) behåller den
    assert _flat(CSS).count("modebar") == 1
    assert "stElementToolbar" not in CSS                                 # Streamlits egen verktygsrad står kvar


def test_the_mode_bar_class_exists_in_streamlits_plotly():
    import streamlit
    static = os.path.join(os.path.dirname(streamlit.__file__), "static", "static", "js")
    chunks = glob.glob(os.path.join(static, "PlotlyChart*.js"))
    assert chunks
    text = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in chunks)
    assert "modebar-container" in text and "modebar-btn" in text


# ── Bara storlekar, inget döljs ──────────────────────────────────────────────
ALLOWED = {"min-height", "min-width", "box-sizing", "align-items", "justify-content", "display", "margin",
           "align-self", "height"}


def test_nothing_is_hidden_but_the_mode_bar_and_only_sizes_change():
    every = dict(TOP)
    for rules in MEDIAS.values():
        every.update(rules)
    assert len(every) >= 18
    for sel, decls in every.items():
        assert set(decls) <= ALLOWED, (sel, decls)                       # inga färger, ramar, typsnitt eller luft
        hidden = decls.get("display") == "none" or decls.get("visibility") == "hidden" or decls.get("opacity") == "0"
        assert not hidden or sel == shell.MODEBAR, sel
        assert decls.get("display") in (None, "none", "flex", "inline-flex"), sel
        assert decls.get("height") in (None, "auto"), sel                # aldrig en fast höjd
    flat = _flat(CSS)
    assert "st-key-" not in flat and "aria-label" not in flat and "kind=" not in flat   # inga nycklar eller etiketter
    assert "wolf-bar" not in flat and 'role="tab"' not in flat and "main_tabs" not in flat   # märkesraden, flikarna


# ── Rälsarna och sidornas egna regler ────────────────────────────────────────
def test_the_rails_keep_their_chip_look():
    """Varje räls valregel är mer specifik (rälsens nyckel framför OPTION) och sätter samma egenskaper som skalets
    radioregel, med samma värden — chipen ser ut som förut."""
    nav = _rules(MEDIA.sub("", _flat(shell.nav_css())))
    l2, l3 = shell.rail_keys()
    rails = [f".st-key-{k}" for k in l2 + l3] + list(shell.PAGE_RAILS)
    mine = TOP[shell.OPTION]
    for rail in rails:
        sel = f"{rail} {shell.OPTION}"
        own = nav[sel]
        assert sel.endswith(shell.OPTION) and sel != shell.OPTION
        assert {k: own.get(k) for k in mine} == mine, rail


def test_pages_keep_their_own_44px_rules_and_draw_them_later():
    css = holdings.page_css()
    scope, page = shell.page_scope("holdings"), holdings._PAGE
    for rule in (f"{scope} summary {{ min-height: 44px; box-sizing: border-box; }}",
                 f'{page} [data-testid="stCheckbox"] label {{ min-height: 44px; align-items: center; '
                 f"box-sizing: border-box; }}",
                 f'{scope} [data-testid="stNumberInputContainer"] {{ min-height: 44px; }}',
                 f'{scope} [data-testid="stNumberInputContainer"] button {{ min-width: 44px; min-height: 44px; }}',
                 f"{scope} .react-aria-ComboBox > div {{ min-height: 44px; }}",
                 f"{scope} .react-aria-ComboBox button {{ min-width: 44px; min-height: 44px; }}",
                 f'{scope} [data-testid="stPopoverButton"] {{ min-height: 44px; }}',
                 f'{scope} [data-testid="stFileUploader"] button {{ min-height: 44px; }}'):
        assert rule in css, rule
    assert 'page_style(page_css(), "holdings")' in _src("holdings.py")   # sidans block ritas efter skalets
    assert '[data-testid="stCheckbox"] label { min-height: 44px; align-items: center; box-sizing: border-box; }' \
        in rcard.CSS
    assert 'page_style(CSS, "arken")' in _src("review", "card.py")
