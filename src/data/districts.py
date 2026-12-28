"""District registry and harmonisation for Punjab wheat yield data.

CRS reports list new districts (Murree, Talagang, Wazirabad, Kot Addu) that did not exist in
earlier years. To keep one consistent unit across seasons, each is merged into its parent.
Islamabad appears in the CRS tables but is not part of Punjab province, so it is excluded.
"""
from __future__ import annotations

import re

CANONICAL = [
    "attock", "rawalpindi", "jhelum", "chakwal",
    "sargodha", "khushab", "mianwali", "bhakkar",
    "faisalabad", "toba_tek_singh", "jhang", "chiniot",
    "gujrat", "mandi_bahauddin", "hafizabad",
    "gujranwala", "sialkot", "narowal",
    "sheikhupura", "nankana_sahib", "lahore", "kasur",
    "okara", "sahiwal", "pakpattan",
    "multan", "lodhran", "khanewal", "vehari",
    "muzaffargarh", "layyah", "dera_ghazi_khan", "rajanpur",
    "bahawalpur", "rahim_yar_khan", "bahawalnagar",
]

EXCLUDED = "__excluded__"
PUNJAB_TOTAL = "__punjab__"


def normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


_ALIASES = {normalise(d): d for d in CANONICAL}
_ALIASES.update({
    "jehlum": "jhelum",                       # spelling used in the 2021-22 report
    "rykhan": "rahim_yar_khan",               # "R.Y. Khan" in the 2021-22 report
    "nankanasb": "nankana_sahib",
    "ttsingh": "toba_tek_singh", "tobateksingh": "toba_tek_singh",
    "mbdin": "mandi_bahauddin", "mandibahauddin": "mandi_bahauddin",
    "dgkhan": "dera_ghazi_khan", "deraghazikhan": "dera_ghazi_khan",
    "muzzafargargh": "muzaffargarh", "muzzafargarh": "muzaffargarh",
    "rajan pur".replace(" ", ""): "rajanpur",
    "rahimyarkhan": "rahim_yar_khan", "ryk": "rahim_yar_khan",
    "nankanasahib": "nankana_sahib", "sheikhupura": "sheikhupura",
    # new districts -> parent districts
    "murree": "rawalpindi", "muree": "rawalpindi",
    "talagang": "chakwal",
    "wazirabad": "gujranwala",
    "kotaddu": "muzaffargarh",
    "taunsa": "dera_ghazi_khan",
    # not Punjab province
    "islamabad": EXCLUDED, "ictislamabad": EXCLUDED,
    "leiah": "layyah",
})


_NEW_DISTRICTS = {"murree", "muree", "talagang", "wazirabad", "kotaddu", "taunsa"}


def resolve_district(raw_name: str) -> tuple[str | None, str]:
    """Return (district_id, status); status is ok | merged | excluded | aggregate | unknown."""
    key = normalise(raw_name)
    if key in ("punjab", "thepunjab"):         # 2021-22 report prints "THE PUNJAB"
        return PUNJAB_TOTAL, "aggregate"
    if "punjab" in key or key.endswith("dv") or "division" in key:
        return None, "aggregate"          # NORTH/SOUTH PUNJAB subtotals: intentionally ignored
    target = _ALIASES.get(key)
    if target is None:
        return None, "unknown"
    if target == EXCLUDED:
        return EXCLUDED, "excluded"
    return target, ("merged" if key in _NEW_DISTRICTS else "ok")
