"""
review/answers.py — läs ChatGPT-svaret och tolka varje värde i fältets typ.

  read_file(data, name)   det ifyllda arket: Excel (.xlsx, fliken 'Fyll i') eller CSV/TXT/JSON
  read_text(text)         inklistrat svar: CSV-kodblocket (';', ',' eller tabb), en Markdown-tabell med lodstreck
                          eller JSON — även extraktionens schema. Ett svar i flera kodblock läses ihop; ett block som
                          inte gick att läsa står i svarets notes (Answers) i stället för att försvinna tyst
  coerce(field, raw)      ett värde i fältets typ: decimalkomma, tusentalsmellanrum, %, Ja/Nej, val, 0–2, datum —
                          en valuta före talet ('USD 1 250') blir enhet, räknas aldrig om

Rubrikraden känns igen både i hela exporten (kolumnerna 'Fyll i: …') och i det korta svaret
'Ticker;Fältnyckel;Värde;…'. Rena funktioner, ingen Streamlit.
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional

from review import catalog as cat
from review import units

MAX_TEXT = 1000
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


class ImportFormatError(ValueError):
    """Svaret gick inte att läsa som arket (ingen rubrikrad, trasig JSON, Excel utan openpyxl)."""


@dataclass
class Answer:
    """En ifylld rad ur svaret — råa strängar (eller Excel-cellens tal)."""
    line: int
    ticker: str = ""
    key: str = ""
    value: Any = ""
    unit: str = ""
    source: str = ""
    source_type: str = ""
    date: str = ""
    confidence: str = ""
    comment: str = ""
    who: str = ""                                    # 'Vem fyller' ur hela underlaget — tomt i det korta svaret


class Answers(list):
    """Svarsraderna (en vanlig lista av Answer) plus notes: en rad per sak i svaret som inte lästes, t.ex. ett
    kodblock — importen visar dem, så att inga rader försvinner utan att du märker det."""

    def __init__(self, rows=(), notes=()):
        super().__init__(rows)
        self.notes = list(notes)


# ── Rubrikraden ──────────────────────────────────────────────────────────────
_ANSWER_COLS = {
    "värde": "value", "value": "value", "enhet": "unit", "unit": "unit",
    "källa": "source", "kalla": "source", "source": "source",
    "källtyp": "source_type", "kalltyp": "source_type", "source type": "source_type", "source_type": "source_type",
    "sourcetype": "source_type", "datum": "date", "date": "date",
    "säkerhet": "confidence", "sakerhet": "confidence", "confidence": "confidence",
    "kommentar": "comment", "kommentar/citat": "comment", "comment": "comment", "citat": "comment", "quote": "comment",
}
_META_COLS = {"ticker": "ticker", "fältnyckel": "key", "faltnyckel": "key", "field key": "key", "fieldkey": "key",
              "key": "key", "nyckel": "key", "vem fyller": "who"}
_FILL = "fyll i:"
_HEAD = re.compile(r"(?i)f[äa]ltnyckel|\bkey\b")


def _norm(h) -> str:
    s = re.sub(r"\s+", " ", str(h or "").replace(_BOM, "").strip().lower())
    return re.sub(r"\s*\(.*\)\s*$", "", s).strip()


def _columns(header: list) -> dict:
    """{kolumnindex: fältnamn}. Hela exporten (kolumnerna 'Fyll i: …') eller det korta svaret (Ticker;Fältnyckel;…)."""
    names = [_norm(h) for h in header]
    full = any(n.startswith(_FILL) for n in names)
    out: dict = {}
    for i, n in enumerate(names):
        key = None
        if n.startswith(_FILL):
            key = _ANSWER_COLS.get(n[len(_FILL):].strip())
        elif n in _META_COLS:
            key = _META_COLS[n]
        elif not full:                      # i hela exporten är 'Enhet' och 'Värde nu' arkets, inte svaret
            key = _ANSWER_COLS.get(n)
        if key and key not in out.values():
            out[i] = key
    return out


def cell(v) -> Any:
    """En cell som tal (Excel) eller text; datum som ÅÅÅÅ-MM-DD."""
    if isinstance(v, datetime):
        return v.date().isoformat()
    if isinstance(v, date):
        return v.isoformat()
    if v is None:
        return ""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v).strip()


NO_HEADER = "Hittar ingen rubrikrad med Fältnyckel — svara med arket eller CSV-blocket med rubrikraden ur prompten."


def _header(rows: list) -> tuple:
    """(rubrikradens index, {kolumnindex: fältnamn}) — rubrikraden hittas på 'Fältnyckel'/'Key'; (None, {}) utan."""
    for i, r in enumerate(rows):
        cols = _columns(list(r))
        if "key" in cols.values():
            return i, cols
    return None, {}


def _answers(rows: list, start: int = 0, cols: Optional[dict] = None) -> list:
    """Raderna under rubrikraden som Answer (rubrikraden hittas på 'Fältnyckel'/'Key'). cols = kolumnerna ur ett
    tidigare kodblocks rubrikrad: då är alla rader svarsrader (ett fortsättningsblock). start = raderna i de
    kodblock som lästes före — radnumren löper vidare."""
    if cols is None:
        head_at, cols_at = _header(rows)
    else:
        head_at, cols_at = -1, cols
    if head_at is None:
        raise ImportFormatError(NO_HEADER)
    out = []
    for j, r in enumerate(rows[head_at + 1:], head_at + 2 + start):  # radnummer som i filen (rubriken = rad 1)
        r = list(r)
        a = Answer(line=j)
        for i, name in cols_at.items():
            if i < len(r):
                setattr(a, name, cell(r[i]) if name == "value" else str(cell(r[i])))
        if not str(a.key).strip() and cat.is_empty(a.value):
            continue
        out.append(a)
    return out


def _from_json(obj) -> list:
    if isinstance(obj, dict) and isinstance(obj.get("fields"), dict):     # extraktionens schema (ai/extract_prompt)
        out = []
        for i, (k, v) in enumerate(obj["fields"].items(), 1):
            if not isinstance(v, dict) or v.get("value") in (None, ""):
                continue
            page = v.get("page")
            out.append(Answer(line=i, ticker=str(obj.get("ticker") or ""), key=str(k), value=cell(v.get("value")),
                              unit=str(v.get("unit") or ""), source=f"s. {page}" if page not in (None, "") else "",
                              confidence=str(v.get("confidence") or ""), comment=str(v.get("quote") or "")))
        return out
    if isinstance(obj, dict):
        obj = obj.get("rows") or obj.get("answers") or obj.get("svar")
    if not isinstance(obj, list) or not all(isinstance(r, dict) for r in obj):
        raise ImportFormatError("JSON-svaret är varken en lista med rader eller extraktionens schema.")
    keys = list(dict.fromkeys(k for r in obj for k in r))
    return _answers([keys] + [[r.get(k, "") for k in keys] for r in obj])


_FENCE = re.compile(r"```[^\n`]*\n(.*?)```", re.S)
_TAIL = re.compile(r"```[^\n`]*\n(.*)", re.S)          # ett sista staket som aldrig stängs (svaret klipptes av)
_PIPE = re.compile(r"(?<!\\)\|")                      # lodstreck som skiljer celler (ett '\|' är text i cellen)
_PIPE_RULE = re.compile(r"^:?-+:?$")                  # Markdown-tabellens |---|:---:|-rad
_TICKS = re.compile(r"^`([^`]*)`$")                   # `rule:unit_cost` — kodformat i cellen, inte en del av värdet
_BOLD = re.compile(r"^(\*\*|__)(.+)\1$")              # **Fältnyckel** — fetstil i cellen, inte en del av värdet
_DELIMS = (";", "\t", ",", "|")


def _delim(body: str) -> str:
    """Avgränsaren ur rubrikraden: ';', tabb, ',' eller '|' (tabell). Först som förr tecknet som raden med Fältnyckel
    (annars den första) har flest av; hittar det ingen rubrikrad prövas de andra — text ovanför tabellen som nämner
    'fältnyckel' eller 'key' gör då inte att tabellen läses med fel tecken."""
    lines = body.splitlines()
    head = next((ln for ln in lines if _HEAD.search(ln)), lines[0] if lines else "")
    order = sorted(_DELIMS, key=lambda d: (head.count(d), d == ";"), reverse=True)
    return next((d for d in order if _header(_rows(body, d))[0] is not None), order[0])


def _pipe_rows(body: str) -> list:
    """En Markdown-tabell som cellistor. Cellerna delas direkt på lodstrecken — ett ';' i en cell är text och
    texten sätts aldrig ihop igen. |---|-raden och rader utan lodstreck (text runt tabellen) hoppas över. Börjar
    tabellens rader med '|' är bara sådana rader tabellrader — en textrad med ett '|' i blir aldrig en svarsrad."""
    lines = [ln.strip() for ln in body.splitlines()]
    lead = any(s.startswith("|") for s in lines)
    out = []
    for s in lines:
        if not _PIPE.search(s) or (lead and not s.startswith("|")):
            continue
        s = s[1:] if s.startswith("|") else s
        s = s[:-1] if s.endswith("|") and not s.endswith("\\|") else s
        cells = [c.strip().replace("\\|", "|") for c in _PIPE.split(s)]
        cells = [_TICKS.sub(r"\1", _BOLD.sub(r"\2", c).strip()).strip() for c in cells]
        if cells and all(_PIPE_RULE.match(c) for c in cells):
            continue
        out.append(cells)
    return out


def _rows(body: str, delim: str) -> list:
    return _pipe_rows(body) if delim == "|" else list(csv.reader(io.StringIO(body), delimiter=delim))


def _filled(r) -> bool:
    return any(str(c).strip() for c in r)


def _numbers(idx: list) -> str:
    s = [str(i + 1) for i in idx]
    return s[0] if len(s) == 1 else ", ".join(s[:-1]) + " och " + s[-1]


def _unread(idx: list, total: int, rows: bool = False) -> str:
    """Raden om kodblocken som inte lästes (idx = blockens plats i svaret). rows = något av dem ser ut som
    tabellrader — då står det också hur ett block utan rubrikrad läses."""
    note = (f"{len(idx)} kodblock lästes inte (block {_numbers(idx)} av {total}) — kontrollera att svaret kom med "
            f"helt.")
    if rows:
        note += (" Ett block utan rubrikrad läses bara som fortsättning på ett block med rubrikrad: samma tecken "
                 "mellan kolumnerna och lika många kolumner (en tom sista kolumn får saknas).")
    return note


def _tabular(body: str) -> bool:
    """Ser blocket ut som tabellrader (någon rad med fler än en cell)? Ett 'Tack!' gör det inte."""
    return any(len(r) > 1 for r in _rows(body, _delim(body)) if _filled(r))


def _blocks(blocks: list) -> Answers:
    """CSV-blocken eller tabellerna i svarets ordning. Ett block med rubrikrad sätter kolumnerna; ett följande block
    utan rubrikrad, med samma avgränsare och lika många kolumner i varje rad (en tom sista kolumn får saknas, men
    Fältnyckel och Värde måste finnas), är en fortsättning och läses ihop med det. Övriga block läses inte — de står
    i notes. Ingen rubrikrad alls: ImportFormatError som förr."""
    out, skipped, cur, start = Answers(), [], None, 0
    for i, body in enumerate(blocks):
        delim = _delim(body)
        rows = _rows(body, delim)
        head_at, cols = _header(rows)
        if head_at is None:
            rows = _rows(body, cur[0]) if cur is not None else []      # läst med rubrikblockets avgränsare
            filled = [r for r in rows if _filled(r)]
            if not filled or any(not cur[3] <= len(r) <= cur[1] for r in filled):
                if body:                                               # ett tomt kodblock har inget att tappa
                    skipped.append(i)
                continue
            out += _answers(rows, start, cur[2])
        else:
            out += _answers(rows, start)
            width = len(rows[head_at])
            need = max((j for j, n in cols.items() if n in ("key", "value")), default=0) + 1
            cur = (delim, width, cols, max(width - 1, need))           # (avgränsare, kolumner, fält, minst)
        start += len(rows)
    if cur is None:                              # ingen rubrikrad i något block — samma fel som förr
        raise ImportFormatError(NO_HEADER)
    if skipped:
        out.notes.append(_unread(skipped, len(blocks), any(_tabular(blocks[i]) for i in skipped)))
    return out


def _fenced(raw: str) -> list:
    """Kodblocken i svaret: varje block med staket runt, och ett sista block vars staket aldrig stängs (ett avklippt
    svar — läses till slutet). Står svarets rubrikrad före första staketet är ett ensamt sista staket i stället
    slutet på ett block vars början inte kom med — då är det inget block, och texten läses som förr."""
    found = list(_FENCE.finditer(raw))
    out = [m.group(1).strip() for m in found]
    tail = _TAIL.search(raw, found[-1].end() if found else 0)
    if tail:
        before = raw[:(found[0] if found else tail).start()]
        if _header(_rows(before, _delim(before)))[0] is None:
            out.append(tail.group(1).strip())
    return out


def read_text(text: str) -> list:
    """Inklistrat svar: CSV-kodblocket, en Markdown-tabell eller JSON (ett kodstaket runt räcker att det finns).

    Ett svar i flera kodblock läses ihop (_blocks); ett kodblock som inte lästes står i svarets notes (Answers).
    Har inget kodblock rubrikraden läses hela texten, som när inget staket finns."""
    raw = str(text or "").replace(_BOM, "").strip()
    fenced = _fenced(raw)
    blocks = fenced or [raw]
    at = next((i for i, b in enumerate(blocks) if b.startswith(("{", "["))), None)
    body = blocks[at] if at is not None else None
    if body is None and raw.startswith(("{", "[")):
        body = raw
    if body is not None:
        try:
            obj = json.loads(body)
        except ValueError as exc:
            raise ImportFormatError(f"JSON-svaret gick inte att läsa: {exc}") from None
        skipped = [i for i, b in enumerate(fenced) if b and i != at] if at is not None else []
        return Answers(_from_json(obj), [_unread(skipped, len(fenced))] if skipped else [])
    if fenced:
        try:
            return _blocks(fenced)
        except ImportFormatError:
            pass        # inget kodblock har rubrikraden — t.ex. bara ett avslutande staket kom med: läs hela texten
    return _blocks([raw])


EMPTY_FILE = ("{name} är tom (0 byte) — filen kom inte med hela. Ladda ner arket från ChatGPT igen (på iPhone: "
              "öppna filen och välj Spara i Filer, vänta tills den laddats ner helt) eller klistra in CSV-svaret i "
              "rutan bredvid.")


def _sheet_rows(wb) -> list:
    """Raderna ur fliken med svaret: 'Fyll i' först, sedan den aktiva fliken och därefter övriga — den första som
    har en rubrikrad med Fältnyckel. ChatGPT byter ibland namn på fliken eller lägger Instruktion först."""
    from review.export import SHEET_FILL
    order = ([wb[SHEET_FILL]] if SHEET_FILL in wb.sheetnames else []) + [wb.active] + list(wb.worksheets)
    seen, first = set(), None
    for ws in order:
        if ws is None or id(ws) in seen:
            continue
        seen.add(id(ws))
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        first = rows if first is None else first
        if any("key" in _columns(r).values() for r in rows[:50]):
            return rows
    return first or []


def read_file(data: bytes, name: str = "") -> list:
    """Den uppladdade filen: Excel känns igen på zip-signaturen, allt annat läses som text (UTF-8, annars cp1252)."""
    data = bytes(data or b"")
    if not data.strip():
        raise ImportFormatError(EMPTY_FILE.format(name=name or "Filen"))
    if data[:2] == b"PK":
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise ImportFormatError("Excel kräver paketet openpyxl — spara som CSV eller klistra in svaret.") from None
        try:
            wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        except Exception as exc:
            raise ImportFormatError(f"Excel-filen gick inte att öppna: {exc}") from None
        return _answers(_sheet_rows(wb))
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return read_text(data.decode(enc))
        except UnicodeDecodeError:
            continue
    raise ImportFormatError(f"{name or 'Filen'} gick inte att läsa som text.")


# ── Ett värde i fältets typ ──────────────────────────────────────────────────
_SPACES = r"\s\xa0\N{NARROW NO-BREAK SPACE}'"
_NUM = re.compile(rf"^([+\-−–]?)\s*(\d[\d{_SPACES}.,]*)\s*(.*)$")
_APPROX = re.compile(r"^(?:~|≈|ca\.?\s|c:a\s|cirka\s|approx\.?\s|about\s)", re.I)
_UNIT_TEXT = re.compile(r"^[%A-Za-zÅÄÖåäö$€£/×.\s0-9]+$")
# Valuta före talet ('USD 1 250', '$1,250', 'kr 12'): valutakoderna enhetskontrollen känner (units._CCY, tre
# bokstäver) plus $ € £ och kr — blir talets enhet, räknas aldrig om. Dollarn med landsprefix ('US$ 1 250', 'C$ 3,5',
# 'A$ 12') blir ISO-koden (_DOLLAR), alltså samma enhet som 'USD 1 250'
_CCY_CODES = "|".join(c for c in units._CCY if len(c) == 3)
_CCY_PREFIX = re.compile(rf"^([+\-−–]?)\s*((?:{_CCY_CODES}|kr\.?)(?![A-Za-zÅÄÖåäö])|(?:US|C|A)\$|[$€£])\s*", re.I)
_DOLLAR = {"us$": "USD", "c$": "CAD", "a$": "AUD"}
_BLANKS = {"", "-", "–", "—", "n/a", "na", "null", "none", "saknas", "okänt", "okant", "?", "tomt"}
_BOOL = {"ja": True, "j": True, "yes": True, "y": True, "true": True, "sant": True, "1": True,
         "nej": False, "n": False, "no": False, "false": False, "falskt": False, "0": False}


def blank(raw) -> bool:
    """Tomt svar: inget värde, eller ett 'vet inte' (null, N/A, –) — ingenting att skriva in."""
    if raw is None or isinstance(raw, bool):
        return raw is None
    if isinstance(raw, (int, float)):
        return raw != raw
    return str(raw).strip().lower() in _BLANKS


def parse_number(raw, currency: bool = True) -> tuple:
    """(tal, enhet efter talet, varning eller fel) ur '1 250,5', '1,250.5', '45 %', '1250 USD/oz'.

    (None, '', fel) när det inte är ett tal. Ett ensamt skiljetecken med tre siffror efter ('1,250') läses som
    decimal — svaret är svenskt — men varnas, för det kan vara tusental. En valuta före talet ('USD 1 250',
    'CAD 45.2 M') blir enheten ('USD', 'CAD M') — talet räknas aldrig om, så enhetskontrollen varnar som för
    '1 250 USD'. 'US$ 1 250', 'C$ 3,5' och 'A$ 12' ger på samma sätt USD, CAD och AUD. currency=False: ingen valuta
    före talet (val och poäng 0–2 läses som förr)."""
    if isinstance(raw, bool):
        return None, "", "inte ett tal"
    if isinstance(raw, (int, float)):
        return (None, "", "inte ett tal") if raw != raw else (float(raw), "", "")
    s = str(raw or "").strip()
    warn = ""
    if _APPROX.match(s):
        s, warn = _APPROX.sub("", s).strip(), "ungefärligt värde i svaret"
    ccy = ""
    m = _CCY_PREFIX.match(s) if currency else None
    if m:
        ccy, s = m.group(2), (m.group(1) + s[m.end():]).strip()
        ccy = _DOLLAR.get(ccy.lower(), ccy)                              # 'US$' → 'USD' — bara namnet, aldrig talet
        if _APPROX.match(s):                                             # 'USD ~1 200'
            s, warn = _APPROX.sub("", s).strip(), "ungefärligt värde i svaret"
    m = _NUM.match(s)
    if not m:
        return None, "", f"inte ett tal (”{raw}”)"
    sign, rest = m.group(1), m.group(3).strip()
    digits = re.sub(rf"[{_SPACES}]", "", m.group(2)).rstrip(".,")
    if "," in digits and "." in digits:
        dec = "," if digits.rfind(",") > digits.rfind(".") else "."
        digits = digits.replace("." if dec == "," else ",", "").replace(",", ".")
    elif digits.count(",") > 1 or digits.count(".") > 1:
        digits = digits.replace(",", "").replace(".", "")                # tusentalstecken
    elif "," in digits or "." in digits:
        whole, frac = digits.split("," if "," in digits else ".")
        if len(frac) == 3 and whole not in ("", "0") and len(whole) <= 3:
            warn = f"”{raw}” läst som {whole},{frac} (decimal) — var det tusental? Kontrollera."
        digits = f"{whole}.{frac}"
    try:
        v = float(digits)
    except ValueError:
        return None, "", f"inte ett tal (”{raw}”)"
    if rest and not _UNIT_TEXT.match(rest):
        return None, "", f"inte ett tal (”{raw}”)"
    if ccy:                                                              # 'USD' + 'M' → 'USD M', '$' + '/oz' → '$/oz'
        rest = ccy + ("" if not rest or rest.startswith("/") else " ") + rest
    return (-v if sign in ("-", "−", "–") else v), rest, warn


def _month(s: str) -> Optional[str]:
    s = s.strip()
    if re.match(r"^\d{4}-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?$", s):
        return s
    m = re.match(r"^(\d{4})\s*-?\s*([QqHh])([1-4])$", s) or re.match(r"^([QqHh])([1-4])\s*-?\s*(\d{4})$", s)
    if not m:
        return None
    g = m.groups()
    year, kind, n = (g[0], g[1], g[2]) if g[0].isdigit() else (g[2], g[0], g[1])
    if kind.upper() == "H" and n not in ("1", "2"):
        return None
    return f"{year}-{kind.upper()}{n}"


def iso_date(raw) -> Optional[str]:
    """ÅÅÅÅ-MM-DD (eller ÅÅÅÅ-MM), annars None."""
    s = str(cell(raw)).strip().replace("/", "-")
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        try:
            return date.fromisoformat(s).isoformat()
        except ValueError:
            return None
    return s if re.match(r"^\d{4}-(0[1-9]|1[0-2])$", s) else None


def _choice(f: cat.SheetField, raw) -> tuple:
    s = str(cell(raw)).strip()
    for c in f.choices:
        if str(c).strip().lower() == s.lower():
            return c, ""
    v, _u, _w = parse_number(raw, currency=False)
    if v is not None:
        for c in f.choices:
            if isinstance(c, (int, float)) and not isinstance(c, bool) and float(c) == v:
                return c, ""
    m = re.match(r"^\s*(\d+)\s*[—–\-:(]", s)                            # '2 — Nettokassa'
    if m:
        for c in f.choices:
            if str(c) == m.group(1):
                return c, ""
    return None, f"ogiltigt val ”{s}” — tillåtna: {', '.join(str(c) for c in f.choices)}"


def _number(f: cat.SheetField, raw) -> tuple:
    v, unit, warn = parse_number(raw)
    if v is None:
        return None, warn, "", ""
    if f.kind == cat.INT:
        if abs(v - round(v)) > 1e-9:
            return None, f"heltal krävs ({v:g})", "", ""
        v = int(round(v))
    # Lukacs target-yield prövas mot FCF-klassens band i importen (klassen kan bytas i samma svar)
    banded = f.path.endswith(".target_yield")
    if f.lo is not None and v < (0.0 if banded else f.lo):
        return None, f"under {(0.0 if banded else f.lo):g} är inte tillåtet ({v:g})", "", ""
    if f.hi is not None and v > f.hi and not banded:
        return None, f"över {f.hi:g} är inte tillåtet ({v:g})", "", ""
    return v, "", unit, warn


def coerce(f: cat.SheetField, raw) -> tuple:
    """(värde, fel, enhet ur värdet, varning). Tomt svar = (None, '', '', '') — inget att skriva."""
    if blank(raw):
        return None, "", "", ""
    kind = f.kind
    if kind == cat.BOOL:
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw in (0, 1):
            return bool(raw), "", "", ""
        b = _BOOL.get(str(raw).strip().lower())
        return (b, "", "", "") if b is not None else (None, f"Ja eller Nej krävs (”{raw}”)", "", "")
    if kind == cat.SCORE02:
        v, _u, _w = parse_number(raw, currency=False)
        if v is None:
            m = re.match(r"^\s*([0-2])\s*(?:p|poäng)?\s*(?:[—–\-:(].*)?$", str(raw))
            v = float(m.group(1)) if m else None
        if v is None or v not in (0.0, 1.0, 2.0):
            return None, f"0, 1 eller 2 krävs (”{raw}”)", "", ""
        return int(v), "", "", ""
    if kind == cat.CHOICE or (kind == cat.INT and f.choices):
        v, err = _choice(f, raw)
        return (v, "", "", "") if not err else (None, err, "", "")
    if kind in (cat.NUMBER, cat.INT):
        return _number(f, raw)
    if kind == cat.DATE:
        d = iso_date(raw)
        return (d, "", "", "") if d and len(d) == 10 else (None, f"datum ÅÅÅÅ-MM-DD krävs (”{raw}”)", "", "")
    if kind == cat.MONTH:
        d = _month(str(cell(raw)))
        return (d, "", "", "") if d else (None, f"månad ÅÅÅÅ-MM krävs (”{raw}”)", "", "")
    if isinstance(raw, float) and raw.is_integer():
        raw = int(raw)
    return str(cell(raw)).strip()[:MAX_TEXT], "", "", ""
