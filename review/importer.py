"""
review/importer.py — ChatGPT-svaret tillbaka in i arket: kontrollera, visa skillnaden, skriv först efter ja.

  check(answers, exp)     svaret (review.answers) mot underlaget (review.export.Export): annan ticker, okänd
                          fältnyckel och ogiltiga värden avvisas, 'Bara du' hoppas över, en enhet eller valuta som
                          skiljer sig ger en VARNING (review.units) — ingenting räknas om
  apply(changes, rows)    skriver de valda ändringarna i arkens rader: platta ark får värdet plus radens 'sources'
                          {fält: {värdet, "ChatGPT: <källa> · <datum>"}} (catalog.set_source — källan visas bara
                          medan värdet står kvar), Durrett/Wolf Asymmetry ett Datapoint med källa ('ChatGPT:
                          <källa>', källtyp ur svaret eller 'unsupported'). Tiggres katalysatorer får id och status,
                          en tom plats svaret hoppade över tas bort, och källan står på katalysatorns id
                          ('catalysts.#<id>.date') — inte på platsen i listan
  widget_keys(…)          widgetnycklarna som ska släppas så att kortet ritas om med de nya värdena
  other_tickers(…)        svarets rader för ett annat bolag, per bolag — importen visar EN ruta per bolag i stället
                          för en rad per avvisad rad; split_issues delar check:s issues likadant (issues är orörda)
  answer_sheets(…)        arken ett annat bolags rader pekar på — där importen letar efter bolaget

Inget sparas härifrån — 💾 Spara sköter GitHub som vanligt. Rena funktioner, ingen Streamlit.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import lukacs
from ai import extract_prompt as xp
from confidence.data.provenance import dp
from review import catalog as cat
from review import units
from review.answers import Answer, ImportFormatError, blank, coerce, iso_date, read_file, read_text  # noqa: F401

SOURCE_TYPES = ("primary", "independent", "secondary", "mixed", "weak", "unsupported")
UNSUPPORTED = "unsupported"
CONFIDENCES = ("high", "medium", "low")
OVERWRITE = "skriver över värdet i arket — kryssa själv om det ska bytas"


@dataclass
class Change:
    """Ett värde som skiljer sig från arket och går att skriva in."""
    field: cat.SheetField
    old: Any
    new: Any
    unit: str = ""
    source: str = ""
    source_type: str = ""
    date: Optional[str] = None
    confidence: str = ""
    comment: str = ""
    warnings: list = field(default_factory=list)

    @property
    def sheet(self) -> str:
        return self.field.sheet

    @property
    def path(self) -> str:
        return self.field.path

    @property
    def key(self) -> str:
        return self.field.key

    @property
    def overwrites(self) -> bool:
        """Står det redan ett värde i arket (ditt, Börsdatas eller ett tidigare svar)?"""
        return not cat.is_empty(self.old)

    @property
    def default_use(self) -> bool:
        """Förkryssad bara med säkerhet high/medium, en källa, utan varning och i ett tomt fält — allt annat kryssar
        du själv. Ett värde som skriver över arkets är aldrig förkryssat, hur säkert svaret än är."""
        return (self.confidence in ("high", "medium") and bool(self.source) and not self.warnings
                and not self.overwrites)


@dataclass
class Result:
    changes: list = field(default_factory=list)
    issues: list = field(default_factory=list)       # [(rad, nyckel, text)] — avvisade
    ignored: list = field(default_factory=list)      # [(rad, nyckel, text)] — hoppade över med flit
    same: int = 0                                    # värden som redan stod i arket
    same_keys: list = field(default_factory=list)    # [SheetField] — de som redan stod (kvittot per ark)
    blank: list = field(default_factory=list)        # [SheetField] — fält ChatGPT skulle fylla som står tomma

    def signature(self) -> str:
        """Kort fingeravtryck av ändringarna — nytt svar, ny tabell (kryssen följer inte med till ett annat svar)."""
        text = "|".join(f"{c.key}={c.new!r}" for c in self.changes)
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


# ── Kontrollen ───────────────────────────────────────────────────────────────
def _forms(ticker: str, sheet_map: Optional[dict] = None) -> set:
    """Arkformerna (thor.dossier.sheet_forms) med samma karta som underlaget — svarets ticker prövas mot de rader
    underlaget lästes ur: 'EQX' är inte EQX.TO, och med registrets karta är 'TEL' inte Telenor TEL.OL."""
    t = str(ticker or "").strip().upper()
    if not t:
        return set()
    try:
        from thor.dossier import sheet_forms
        out = {x.upper() for x in sheet_forms(t, sheet_map) if x}
    except Exception:
        out = set()
    return out | {t}


def _source_type(raw: str) -> tuple:
    s = str(raw or "").strip().lower()
    s = {"primär": "primary", "oberoende": "independent", "sekundär": "secondary", "blandad": "mixed",
         "svag": "weak", "saknas": UNSUPPORTED, "ingen": UNSUPPORTED}.get(s, s)
    if not s:
        return "", ""
    return (s, "") if s in SOURCE_TYPES else ("", f"okänd källtyp ”{raw}” — lämnad tom")


def _confidence(raw: str) -> str:
    s = str(raw or "").strip().lower()
    return {"hög": "high", "medel": "medium", "låg": "low"}.get(s, s if s in CONFIDENCES else "")


def known_path(sheet: str, path: str) -> bool:
    """Finns fältet i arket i någon form — största positionen (alla kontroller), producent eller utvecklare,
    kärninnehav, Lukacs FV och fem katalysatorer? Skiljer 'visas inte just nu' från en påhittad nyckel."""
    if sheet in cat.CONFIDENCE_SHEETS:
        from confidence.config import FIELD_BY_KEY
        return path.startswith("fields.") and path.split(".", 1)[1] in FIELD_BY_KEY
    import controls as ctl
    seen: set = set()
    for kind in (ctl.PRODUCER, ctl.DEVELOPER):
        probe = {"csm_kind": kind, "is_core": True, "fv_manual": True, "nd_ebitda": 99.0, "catalysts": [{}] * 5}
        try:
            seen |= {f.path for f in cat.fields_for(sheet, probe, position_pct=99.0)}
        except Exception:
            continue
    return path in seen


def target_key(f: cat.SheetField) -> tuple:
    """Var värdet hamnar: (arkets rad, sökväg). Durrett 10-steg och Wolf Asymmetry delar bolagsraden — samma fält
    i båda är ett och samma värde."""
    return ("confidence" if f.sheet in cat.CONFIDENCE_SHEETS else f.sheet), f.path


def _bare(k: str, fields: dict) -> list:
    """Träffarna för en nyckel utan arkprefix: sökvägen eller 'fields.<nyckel>', annars extraktionens alias med
    samma tal (faktor 1). Durrett/Wolf Asymmetry räknas en gång — de skriver samma värde."""
    def _hits(name):
        return [f for f in fields.values() if f.path == name or f.path == f"fields.{name}"]
    hits = _hits(k)
    for other, factor in xp.ALIASES.get(k, ()):
        if hits:
            break
        if factor == 1.0:
            hits = _hits(other)
    return list({target_key(f): f for f in hits}.values())


def _space(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _sheet_prefix(sheet: str) -> str:
    """Arkprefixet som arkets nyckel: skiftläge och mellanrum spelar ingen roll ('Rule ' → 'rule'), och arkets
    namn exakt som det står i underlaget räknas som nyckeln ('Rick Rule' → 'rule'). Annars oförändrat (utan
    mellanrum runt) — en okänd nyckel förblir okänd."""
    s = _space(sheet).lower()
    if s in cat.SHEETS:
        return s
    return next((k for k, sh in cat.SHEETS.items() if _space(sh.label).lower() == s), _space(sheet))


def _split_key(k: str) -> tuple:
    """('rule', 'unit_cost') ur 'Rick Rule: unit_cost' — arkprefixet som _sheet_prefix, sökvägen utan mellanrum runt."""
    sheet, path = str(k).split(":", 1)
    return _sheet_prefix(sheet), path.strip()


def resolve(key: str, fields: dict, rows: Optional[dict] = None, own: Optional[set] = None) -> tuple:
    """(SheetField, '') för fältnyckeln, eller (None, skäl). Utan arkprefix ('unit_cost') räcker en entydig träff;
    extraktionens alias (AISC = unit_cost …) gäller bara där talet är detsamma (faktor 1 — inget räknas om).
    Arkprefixet läses som _sheet_prefix: 'Rule: unit_cost' och 'Rick Rule:unit_cost' är 'rule:unit_cost'.

    Med routningen (rows = källraderna, own = kortets egna ark) prövas en nyckel utan prefix i tur och ordning mot
    kortets egna ark, arken bolaget finns i och sist alla — en tom mall för ett ark där bolaget saknas gör aldrig
    en nyckel som förr var entydig i kortet tvetydig."""
    k = str(key or "").strip()
    if not k:
        return None, "fältnyckel saknas"
    if k in fields:
        return fields[k], ""
    if ":" in k:
        sheet, path = _split_key(k)
        if f"{sheet}:{path}" in fields:
            return fields[f"{sheet}:{path}"], ""
        here = {f.sheet for f in fields.values()}
        if sheet in cat.CONFIDENCE_SHEETS:                       # Durrett och Wolf Asymmetry delar lager
            for s in cat.CONFIDENCE_SHEETS:
                if f"{s}:{path}" in fields:
                    return fields[f"{s}:{path}"], ""
            if here & set(cat.CONFIDENCE_SHEETS):
                here.add(sheet)
        if sheet in cat.SHEETS:
            if sheet not in here:
                return None, f"hör till {cat.SHEETS[sheet].label} — läs in svaret där"
            if known_path(sheet, path):
                return None, "fältet visas inte i det här kortet just nu (t.ex. AQS/CSM under positionsgränsen)"
        return None, "okänd fältnyckel"
    pools = []
    if own:
        pools.append({x: f for x, f in fields.items() if f.sheet in own})
    if rows is not None:
        pools.append({x: f for x, f in fields.items() if rows.get(f.sheet) is not None})
    pools.append(fields)
    for pool in pools:
        hits = _bare(k, pool)
        if len(hits) == 1:
            return hits[0], ""
        if len(hits) > 1:
            return None, "fältnyckeln finns i flera ark — skriv den med arkprefix (t.ex. rule:unit_cost)"
    return None, "okänd fältnyckel"


def check(answers: list, exp, writable: Optional[set] = None, blocked: Optional[dict] = None) -> Result:
    """Svaret mot underlaget exp (review.export.Export med fields och source_rows). writable = arken svaret får
    skriva i härifrån (None = alla i underlaget); ett annat arks rader hoppas över med en hänvisning dit.
    blocked = {ark: skäl} för ark där bolaget finns men som inte tar emot svar (review.routing.Plan.blocked)."""
    res = Result()
    fields = getattr(exp, "fields", None) or {}
    rows = getattr(exp, "source_rows", None) or {}
    smap = getattr(exp, "sheet_map", None)
    want = _forms(getattr(exp, "ticker", ""), smap)
    label = {s: cat.SHEETS[s].label for s in cat.SHEETS}
    blocked = blocked or {}
    own = getattr(exp, "own_sheets", None)
    shown_who = getattr(exp, "shown_who", None) or {r.get("key"): r.get("who")
                                                     for r in getattr(exp, "rows", None) or [] if isinstance(r, dict)}
    resolved, siblings = [], {}
    other_blank: list = []                           # tomma rader för ett annat bolag — räknas inte som luckor här
    told: set = set()                                # spärrade ark vars skäl redan står bland de avvisade
    for a in answers or []:
        if blank(a.value):
            if a.ticker and want and not (_forms(a.ticker, smap) & want):
                other_blank.append(a)
                continue
            f = resolve(a.key, fields, rows, own)[0] if str(a.key or "").strip() else None
            bsheet = ("confidence" if f is not None and f.sheet in cat.CONFIDENCE_SHEETS and "confidence" in blocked
                      else f.sheet if f is not None else None)
            if bsheet in blocked:                 # arket tar inte emot svar — inga luckor där, men skälet syns
                if bsheet not in told:
                    told.add(bsheet)
                    res.issues.append((a.line, f.key, blocked[bsheet]))
                continue
            row = rows.get(f.sheet) if f is not None else None
            who = (str(getattr(a, "who", "") or "").strip() or shown_who.get(f.key, f.who)) if f is not None else None
            # 'Vem fyller' ur filen (underlaget ChatGPT fick), annars som kortets underlag visade raden
            if (f is not None and row is not None and who in (cat.CHATGPT, cat.BEDOMNING)
                    and cat.is_empty(cat.get_value(row, f.path))):
                res.blank.append(f)                # ett fält ChatGPT skulle fylla och som fortfarande är tomt
            continue
        if a.ticker and want and not (_forms(a.ticker, smap) & want):
            res.issues.append((a.line, a.key, f"annan ticker ({a.ticker}) — underlaget gäller {exp.ticker}"))
            continue
        f, why = resolve(a.key, fields, rows, own)
        if f is None and ":" in str(a.key or "") and blocked:
            sheet, path = _split_key(str(a.key).strip())
            bsheet = "confidence" if sheet in cat.CONFIDENCE_SHEETS and "confidence" in blocked else sheet
            if bsheet in blocked and bsheet in cat.SHEETS and known_path(bsheet, path):
                res.issues.append((a.line, a.key, blocked[bsheet]))   # t.ex. lagret gick inte att läsa: ladda om
                continue
        if f is None:
            (res.ignored if why.startswith(("hör till", "fältet visas inte")) else res.issues).append(
                (a.line, a.key, why))
            continue
        if f.who == cat.BARA_DU:
            res.ignored.append((a.line, f.key, "Bara du — beslutas av dig, fylls aldrig i av ChatGPT"))
            continue
        if f.sheet in blocked:
            res.issues.append((a.line, f.key, blocked[f.sheet]))
            continue
        if rows.get(f.sheet) is None:
            res.issues.append((a.line, f.key, f"bolaget finns inte i {label.get(f.sheet, f.sheet)} än — lägg in "
                                              f"det i arket först"))
            continue
        if writable is not None and f.sheet not in writable:
            res.ignored.append((a.line, f.key, f"hör till {label.get(f.sheet, f.sheet)} — läs in svaret där"))
            continue
        resolved.append((a, f))
        siblings[f.key] = str(a.unit or "").strip()
    if other_blank and not any(t.startswith("annan ticker") for _l, _k, t in res.issues):
        a0 = other_blank[0]
        res.issues.append((a0.line, a0.key, f"annan ticker ({a0.ticker}) — underlaget gäller {exp.ticker}; "
                                            f"{len(other_blank)} tomma rader för {a0.ticker} räknas inte"))
    classes = {f.sheet: coerce(f, a.value)[0] for a, f in resolved if f.path == "fcf_kvalitet"}
    picked: dict = {}                                 # {mål: (svarets rad, Change)}
    for a, f in resolved:
        new, err, unit_in_value, warn = coerce(f, a.value)
        if err:
            res.issues.append((a.line, f.key, f"{f.label}: {err}"))
            continue
        if new is None:
            continue
        row = rows.get(f.sheet) or {}
        if f.path.endswith(".target_yield"):
            # Lukacs: yielden är låst till FCF-klassens band — ett fel, inte en varning (lukacs.yield_error). Svarets
            # klass gäller om den byts i samma svar, annars kortets (arkets standard C).
            err_y = lukacs.yield_error(classes.get(f.sheet) or cat.get_value(row, "fcf_kvalitet") or "C", new)
            if err_y:
                res.issues.append((a.line, f.key, f"{f.label}: {err_y}"))
                continue
        unit = str(a.unit or "").strip() or unit_in_value
        notes = [warn] if warn else []
        if f.kind in (cat.NUMBER, cat.INT):
            notes += units.warnings(f, unit, row, siblings)
        stype, st_warn = _source_type(a.source_type)
        notes += [st_warn] if st_warn else []
        when = iso_date(a.date) if str(a.date or "").strip() else None
        if str(a.date or "").strip() and when is None:
            notes.append(f"datumet ”{a.date}” är inte ÅÅÅÅ-MM-DD — utelämnat")
        source = str(a.source or "").strip()
        if not source:
            notes.append("källa saknas")
        old = cat.get_value(row, f.path)
        tk = target_key(f)
        if cat.same_value(old, new):              # står redan i arket
            if tk in picked:                      # svarets sista rad bekräftar arkets värde — den gäller
                prev, _ch = picked.pop(tk)
                res.ignored.append((prev, f.key, f"dubbel rad — rad {a.line} gäller"))
            res.same += 1
            res.same_keys.append(f)
            continue
        if not cat.is_empty(old):
            notes.append(OVERWRITE)
        if tk in picked:                          # den tidigare raden faller bort — den sista gäller
            res.ignored.append((picked[tk][0], f.key, f"dubbel rad — rad {a.line} gäller"))
        picked[tk] = a.line, Change(f, old, new, unit=unit, source=source, source_type=stype, date=when,
                            confidence=_confidence(a.confidence), comment=str(a.comment or "").strip()[:1000],
                            warnings=notes)
    res.changes = [ch for _line, ch in picked.values()]
    return res


# ── Annan ticker: en ruta per bolag ──────────────────────────────────────────
OTHER_TICKER = "annan ticker ("          # början på check:s skäl för en rad med ett annat bolags ticker


def same_company(a, b, sheet_map: Optional[dict] = None) -> bool:
    """Samma bolag i arkformerna (_forms, som check): 'BOL.ST' och 'BOL' ja, 'EQX' och EQX.TO nej — och med
    registrets karta är 'TEL' inte Telenor TEL.OL."""
    return bool(_forms(a, sheet_map) & _forms(b, sheet_map))


def other_tickers(answers: list, exp) -> dict:
    """{ticker: antal rader} för svarets rader med ett annat bolags ticker än underlaget exp — samma prövning som
    check (underlagets karta). Tomma rader räknas med och varje rad en gång; ett bolag i två former ('BOL' och
    'BOL.ST') är en grupp under formen som stod först. Flest rader först, sedan svarets ordning. Tom ticker räknas
    som kortets (check godtar den)."""
    smap = getattr(exp, "sheet_map", None)
    want = _forms(getattr(exp, "ticker", ""), smap)
    if not want:
        return {}
    seen: dict = {}                                   # ticker → former (en gång per form)
    groups: dict = {}                                 # gruppens namn → [former, rader, första plats]
    for i, a in enumerate(answers or []):
        t = str(getattr(a, "ticker", "") or "").strip().upper()
        if not t:
            continue
        fs = seen[t] if t in seen else seen.setdefault(t, _forms(t, smap))
        if fs & want:
            continue
        hit = next((g for g in groups.values() if g[0] & fs), None)
        if hit is None:
            groups[t] = [set(fs), 1, i]
        else:
            hit[0] |= fs
            hit[1] += 1
    order = sorted(groups.items(), key=lambda kv: (-kv[1][1], kv[1][2]))
    return {name: g[1] for name, g in order}


def split_issues(issues: list) -> tuple:
    """(annan ticker, övriga) ur check:s res.issues, i samma ordning — inget skäl ändras. Raderna med annan ticker
    visas som en ruta per bolag (other_tickers), de övriga listas som förr."""
    other = [i for i in issues or [] if str(i[2] if len(i) > 2 else "").startswith(OTHER_TICKER)]
    rest = [i for i in issues or [] if not str(i[2] if len(i) > 2 else "").startswith(OTHER_TICKER)]
    return other, rest


def _sheet_of(key: str, fields: dict) -> Optional[str]:
    """Arket en fältnyckel pekar på: prefixet ('confidence:…', 'rule:…'), annars underlagets fält. Durrett och Wolf
    Asymmetry delar raden — båda blir 'confidence'."""
    k = str(key or "").strip()
    if not k:
        return None
    sheet = _split_key(k)[0] if ":" in k else None
    if sheet is None:
        f, _why = resolve(k, fields)
        sheet = f.sheet if f is not None else None
    if sheet not in cat.SHEETS:
        return None
    return "confidence" if sheet in cat.CONFIDENCE_SHEETS else sheet


def answer_sheets(answers: list, exp, ticker: str) -> list:
    """Arken svarets rader för bolaget ticker pekar på (Fältnyckeln), i svarets ordning — tomma rader räknas, en
    nyckel som inte går att placera hoppas över. Tom lista när ingen rad går att placera."""
    smap = getattr(exp, "sheet_map", None)
    want = _forms(ticker, smap)
    fields = getattr(exp, "fields", None) or {}
    out: list = []
    for a in answers or []:
        if not want or not (_forms(getattr(a, "ticker", ""), smap) & want):
            continue
        s = _sheet_of(getattr(a, "key", ""), fields)
        if s and s not in out:
            out.append(s)
    return out


# ── Skriva in ────────────────────────────────────────────────────────────────
def provenance(ch: Change) -> str:
    """Källraden i ett platt ark: 'ChatGPT: <källa> · <datum>'."""
    src = f"ChatGPT: {ch.source}" if ch.source else "ChatGPT (källa saknas)"
    return src + (f" · {ch.date}" if ch.date else "")


def point(ch: Change):
    """Datapoint för Durrett/Wolf Asymmetry-arket: ESTIMATE (bedömningar MODELLED), källtypen ur svaret eller
    'unsupported' när den saknas — då sänker den Data Quality i stället för att låtsas vara primärkälla."""
    return dp(ch.new, kind="MODELLED" if ch.field.who == cat.BEDOMNING else "ESTIMATE",
              source=f"ChatGPT: {ch.source}" if ch.source else "ChatGPT", source_type=ch.source_type or UNSUPPORTED,
              pub_date=ch.date or None, confidence=ch.confidence, unit=ch.unit or ch.field.unit,
              note=ch.comment[:300])


def _finish_catalysts(row: dict) -> dict:
    """Katalysatorerna efter inskrivningen. En plats som svaret hoppade över (svaret skrev katalysator 2 i en tom
    lista) blir en tom rad utan id — den tas bort, så att listan inte får en '? / ?'-rad som arket skriver status
    på när det öppnas. En katalysator som svaret lade till får id och status Väntar, som när den läggs in i arket;
    raderna du lagt in själv rörs inte. Returnerar {svarets plats: platsen nu} för raderna som står kvar."""
    import uuid
    import tiggre
    cats = row.get("catalysts")
    if not isinstance(cats, list):
        return {}
    kept, moved = [], {}
    for i, c in enumerate(cats):
        if not isinstance(c, dict) or not (c.get("id") or c.get("name") or c.get("date")):
            continue
        if not c.get("id"):
            c["id"] = uuid.uuid4().hex[:8]
            c.setdefault("status", tiggre.CAT_WAITING)
        moved[i] = len(kept)
        kept.append(c)
    cats[:] = kept
    return moved


def _moved(path: str, moved: Optional[dict]) -> Optional[str]:
    """Svarets katalysatorplats ('catalysts.1.date') som platsen efter _finish_catalysts, None om raden är borta."""
    if moved is None or not path.startswith("catalysts."):
        return path
    parts = path.split(".", 2)
    if len(parts) < 3 or not parts[1].isdigit() or int(parts[1]) not in moved:
        return None
    return f"catalysts.{moved[int(parts[1])]}.{parts[2]}"


def apply(changes: list, rows: dict, paths: Optional[dict] = None) -> int:
    """Skriver ändringarna i raderna {ark: rad} (samma objekt som sessionen håller). Returnerar antalet.

    Källan skrivs sist: först när Tiggres katalysatorer fått id och listan dragits ihop, så att den hamnar på
    katalysatorn (catalog.source_key) och inte på svarets plats — och källor som inte hör till något släpps."""
    n, sourced = 0, []
    for ch in changes or []:
        row = (rows or {}).get(ch.sheet)
        if not isinstance(row, dict):
            continue
        if ch.sheet in cat.CONFIDENCE_SHEETS:
            cat.set_value(row, ch.path, point(ch))
        else:
            cat.set_value(row, ch.path, ch.new)
            sourced.append((row, ch))
        n += 1
    tg = (rows or {}).get("tiggre")
    moved = None
    if isinstance(tg, dict) and any(c.sheet == "tiggre" and c.path.startswith("catalysts.") for c in changes or []):
        moved = _finish_catalysts(tg)
    for row, ch in sourced:
        path = _moved(ch.path, moved if ch.sheet == "tiggre" else None)
        if paths is not None:
            paths[id(ch)] = path                          # platsen värdet hamnade på (kvittot)
        if path is not None:
            cat.set_source(row, path, ch.new, provenance(ch))
    for row in {id(r): r for r, _ch in sourced}.values():
        cat.prune_sources(row)
    return n


def widget_keys(keys, tokens=(), prefixes=()) -> list:
    """Widgetnycklarna som håller kortets värden: nyckeln har radens id (eller kortnyckel) som eget led
    ('pr_c_<id>', 'csm_<id>_Bear_price'), eller börjar med ett prefix ('cf_<TICKER>_'). Underlagets egna
    nycklar (rv_) rörs inte."""
    toks = [str(t) for t in tokens or () if str(t or "").strip()]
    out = []
    for k in keys or ():
        s = str(k)
        if s.startswith("rv_"):
            continue
        if any(f"_{t}_" in f"_{s}_" for t in toks) or any(s.startswith(p) for p in prefixes or ()):
            out.append(k)
    return out
