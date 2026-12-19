"""
review/newrow.py — ett bolag in i ett ark: raden byggs på ett ställe.

  new_row(sheet, ticker, name, …)   exakt den rad arkets eget formulär ("➕ Nytt bolag", "➕ Ny kandidat",
                                    "➕ Ny signal") byggde förut — samma nycklar i samma ordning, samma standardvärden —
                                    med identiteten ur universum-registret ovanpå när den skickas med
  registry_identity(ticker, name)   den identiteten (refresh_ui.registry_identity: ins_id, Börsdatas namn bd_name och
                                    namnet när du lämnat det tomt) — bara på ditt klick, tom utan register

Ark (review.catalog.SHEETS): rule (Rick Rule), royalty (Royalty C), sprott och durrett (Poängmodellens två modeller),
tiggre, insider och confidence (🧭 Durrett 10-steg — ett CompanyInput, inte en dict).

Inget gissas: råvaran är tom om du inte valt en (kortet föreslår den med Använd). Royalty-nivån och Durretts Typ
(stage och maturity, ur arkets _TYPE_PRESET) måste skickas med — saknas de blir det ValueError, aldrig CompanyInputs
standard (developer/pea). Insider tar skanningens kluster (insider.auto_to_signal) när det skickas med. new_row är ren:
ingen Streamlit, inget nätverk, inget sparas — arket lägger raden i sessionens lager och 💾 sparar.
"""

from __future__ import annotations

import uuid
from datetime import date
from typing import Optional

SHEETS = ("rule", "royalty", "sprott", "durrett", "tiggre", "insider", "confidence")


def _uid() -> str:
    return uuid.uuid4().hex[:8]


def _today() -> str:
    return date.today().isoformat()


def _with_identity(row: dict, identity: Optional[dict]) -> dict:
    """Registrets identitet ovanpå raden: ins_id och bd_name, namnet bara när raden saknar ett (det du skrev vinner)."""
    for k, v in (identity or {}).items():
        if k == "name" and str(row.get("name") or "").strip():
            continue
        row[k] = v
    return row


def _rule(t: str, name: str, uid: str, today: str, commodity: str = "") -> dict:
    return {"id": uid, "ticker": t, "name": name, "commodity": commodity, "date": today}


def _royalty(t: str, name: str, uid: str, today: str, level=None) -> dict:
    if level is None:
        raise ValueError("Royalty C: Nivå väljer du — ingen standard.")
    return {"id": uid, "ticker": t, "name": name, "level": level, "date": today}


def _scoring(t: str, name: str, uid: str, today: str, commodity: str = "") -> dict:
    return {"id": uid, "ticker": t, "name": name, "commodity": commodity, "date": today, "factors": {}}


def _tiggre(t: str, name: str, uid: str, today: str) -> dict:
    return {"id": uid, "ticker": t, "name": name, "added": today, "screen": {},
            "downside": -40.0, "factors": {}, "catalysts": []}


def _insider(t: str, name: str, uid: str, today: str, found: Optional[str] = None,
             cluster: Optional[dict] = None) -> dict:
    import insider as ins
    found = str(found or "").strip() or today
    if not cluster:
        return {"id": uid, "ticker": t, "name": name, "found": found,
                "role": ins.ROLE_OTHER, "gate": ins.GATE_BLANK, "trigger": ""}
    # Skanningen har bolaget: dess kluster som arkrad (samma som skanningens '➕ Lägg in i arket'), med det du skrev
    # i formuläret — tickern, Upptäckt och namnet om du skrev ett. Kommentaren säger vad som inte bedömdes.
    row = ins.auto_to_signal(cluster)
    row["id"] = uid
    row["ticker"] = t
    row["name"] = name or str(row.get("name") or "")
    row["found"] = found
    return row


def _confidence(t: str, name: str, identity: Optional[dict], commodity: str = "",
                stage: Optional[str] = None, maturity: Optional[str] = None):
    from confidence import config as ccfg
    from confidence.data.models import CompanyInput
    if stage not in ccfg.STAGES or maturity not in ccfg.MATURITY:
        raise ValueError("Durrett 10-steg: Typ (stage och maturity) väljer du — ingen standard.")
    c = CompanyInput(ticker=t, name=name, commodity=commodity, stage=stage, maturity=maturity)
    ident = identity or {}
    iid = ident.get("ins_id")
    if isinstance(iid, int) and not isinstance(iid, bool) and iid > 0:
        c.ins_id = iid                                  # bd_name har ingen plats i CompanyInput
    if not c.name and str(ident.get("name") or "").strip():
        c.name = str(ident["name"]).strip()
    return c


_BUILDERS = {"rule": _rule, "royalty": _royalty, "sprott": _scoring, "durrett": _scoring,
             "tiggre": _tiggre, "insider": _insider}


def new_row(sheet: str, ticker, name: str = "", *, identity: Optional[dict] = None, uid: Optional[str] = None,
            today: Optional[str] = None, **fields):
    """Arkets nya rad för bolaget. ticker i versaler, namnet trimmat; uid och today som arkens egna (_uid, _today)
    när de inte skickas med. fields: rule/sprott/durrett commodity (tom som standard), royalty level (krävs),
    insider found och cluster (skanningens), confidence commodity, stage och maturity (krävs). identity =
    registry_identity(...) — tom ger raden exakt som formuläret byggde den förut."""
    t = str(ticker or "").strip().upper()
    if not t:
        raise ValueError("Ticker krävs.")
    nm = str(name or "").strip()
    if sheet == "confidence":
        return _confidence(t, nm, identity, **fields)
    build = _BUILDERS.get(sheet)
    if build is None:
        raise KeyError(f"okänt ark {sheet!r}")
    return _with_identity(build(t, nm, uid or _uid(), today or _today(), **fields), identity)


def registry_identity(ticker, name: str = "") -> dict:
    """refresh_ui.registry_identity för ett bolag du lägger in — anropas bara på klicket. Tom dict utan register,
    utan träff eller om refresh_ui inte går att läsa: då blir raden som förut."""
    try:
        import refresh_ui
        return refresh_ui.registry_identity(ticker, name)
    except Exception:
        return {}


__all__ = ["SHEETS", "new_row", "registry_identity"]
