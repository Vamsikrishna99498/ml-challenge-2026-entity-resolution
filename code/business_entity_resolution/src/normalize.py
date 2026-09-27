"""Name / address normalization.

Every record is reduced to a few comparable fields:
    name_core     name tokens without legal-form words (e.g. "raj investments")
    name_legal    sorted canonical legal-form tokens (e.g. "llp")
    name_nospace  name_core without spaces (matches domain-style names)
    addr_norm     normalized address text, abbreviations canonicalized
    addr_nums     sorted distinct numbers in the address (leading zeros stripped)
    is_native     1 when the raw name was written in a non-Latin script

Everything is rule-based and offline; transliteration uses anyascii (ISC license).
Rules are country-agnostic so they apply unchanged to countries unseen in training.
"""

import re
from multiprocessing import Pool

import polars as pl
from anyascii import anyascii

from config import N_THREADS

# Legal-form words -> canonical token. Removed from name_core, kept in name_legal.
LEGAL = {
    "inc": "inc", "incorporated": "inc", "corp": "corp", "corporation": "corp",
    "co": "co", "company": "co", "llc": "llc", "llp": "llp", "elelpi": "llp", "lp": "lp",
    "ltd": "ltd", "limited": "ltd", "limiteda": "ltd", "pvt": "pvt", "private": "pvt",
    "praivet": "pvt", "praivheta": "pvt", "plc": "plc", "pllc": "pllc", "public": "public",
    "sa": "sa", "sas": "sas", "sasu": "sas", "sarl": "sarl", "eurl": "eurl", "sci": "sci",
    "ets": "ets", "etablissements": "ets", "gmbh": "gmbh", "ei": "ei", "the": "", "and": "",
    "dba": "", "aka": "",
}

# Spelling variants of common name words.
NAME_MAP = {"shri": "sri", "shree": "sri", "shreee": "sri", "enterprise": "enterprises"}

# Address token canonicalization. "saint" and "st" collapse together on purpose:
# the data uses SAINT as a noisy expansion of St (street) and St as short for Saint.
ADDR_MAP = {
    "street": "st", "saint": "st", "str": "st", "sainte": "ste",
    "road": "rd", "avenue": "ave", "av": "ave", "boulevard": "blvd", "bd": "blvd",
    "bld": "blvd", "drive": "dr", "lane": "ln", "court": "ct", "place": "pl",
    "terrace": "ter", "highway": "hwy", "parkway": "pkwy", "circle": "cir",
    "square": "sq", "rue": "r", "impasse": "imp", "allee": "all", "chemin": "ch",
    "route": "rte", "north": "n", "south": "s", "east": "e", "west": "w",
    "apartment": "apt", "suite": "ste_", "floor": "fl", "building": "bldg",
    "number": "no", "near": "nr", "opposite": "opp", "opp": "opp", "sector": "sec",
    "nagar": "ngr", "marg": "mrg", "salai": "mrg",
}
ADDR_DROP = {"null", "na", "none", "nan", "unit", "township", "po", "box", "ph"}

_URL = re.compile(r"(?:https?://)?(?:www\.)?([a-z0-9-]+)\.(?:com|net|org|in|co|fr|us|biz|info)(?:\.[a-z]{2})?\b")
_OCR = {"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b"}
_OCR_RE = re.compile(r"(?<=[a-z])[0134578](?=[a-z])")
_NONALNUM = re.compile(r"[^a-z0-9]+")
_ORDINAL = re.compile(r"^(\d+)(?:st|nd|rd|th)$")
_DIGITS = re.compile(r"\d+")


def _is_native(s):
    """True when the string has letters outside Latin/Latin-1 (Devanagari, Tamil...)."""
    return any(ord(ch) > 0x24F and ch.isalpha() for ch in s)


def _ascii_lower(s):
    """Transliterate to ASCII (anyascii), lower-case, and spell out "&" as "and"."""
    s = anyascii(s or "").lower()
    s = s.replace("&", " and ")
    return s


def normalize_name(raw):
    """Return (name_core, name_legal, name_nospace, domain)."""
    s = _ascii_lower(raw)
    domain = ""
    m = _URL.search(s)
    if m:
        domain = m.group(1).replace("-", "")
        s = _URL.sub(" " + m.group(1) + " ", s)
    s = _OCR_RE.sub(lambda m: _OCR[m.group(0)], s)
    s = s.replace(".", "")  # l.l.c. -> llc, s.a.s. -> sas
    tokens = _NONALNUM.sub(" ", s).split()
    core, legal = [], []
    for t in tokens:
        if t in LEGAL:
            if LEGAL[t]:
                legal.append(LEGAL[t])
        else:
            core.append(NAME_MAP.get(t, t))
    if not core:  # name made only of legal words: keep them as the core
        core = legal
    name_core = " ".join(core)
    return name_core, " ".join(sorted(set(legal))), "".join(core), domain


def normalize_address(raw):
    """Return (addr_norm, addr_nums)."""
    s = _ascii_lower(raw)
    s = s.replace(".", " ")
    tokens = _NONALNUM.sub(" ", s).split()
    out, nums = [], set()
    for t in tokens:
        m = _ORDINAL.match(t)
        if m:
            t = m.group(1)
        if t.isdigit():
            t = t.lstrip("0") or "0"
            nums.add(t)
            out.append(t)
            continue
        if t in ADDR_DROP:
            continue
        # split mixed tokens like "1056c" / "af0684" into letters and numbers
        if any(ch.isdigit() for ch in t):
            for d in _DIGITS.findall(t):
                d = d.lstrip("0") or "0"
                nums.add(d)
                out.append(d)
            t = _DIGITS.sub("", t)
            if not t:
                continue
        out.append(ADDR_MAP.get(t, t))
    return " ".join(out), " ".join(sorted(nums, key=lambda x: (len(x), x)))


def _normalize_rows(rows):
    """Normalize a list of (name, address) rows; runs inside a worker process."""
    res = []
    for name, addr in rows:
        core, legal, nospace, domain = normalize_name(name)
        a, nums = normalize_address(addr)
        res.append((core, legal, nospace, domain, a, nums, int(_is_native(name or ""))))
    return res


def normalize_frame(df):
    """Add normalized columns to a raw source frame (parallel over rows)."""
    rows = list(zip(df["business_name"].to_list(), df["business_address"].to_list()))
    chunk = 50_000
    parts = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    with Pool(N_THREADS) as pool:
        out = [r for part in pool.map(_normalize_rows, parts) for r in part]
    cols = ["name_core", "name_legal", "name_nospace", "domain", "addr_norm", "addr_nums", "is_native"]
    norm = pl.DataFrame(out, schema=cols, orient="row")
    return pl.concat([df.select("entity_id", "country"), norm], how="horizontal")


if __name__ == "__main__":
    tests = [
        ("Raj Investments LLP", "6(29), C.I.T. Colony, 2Nd Main Road Mylapore, Chennai, Tamil Nadu"),
        ("ராஜ் இன்வெஸ்ட்மெண்ட்ஸ் எல்எல்பி", "6(29), C.i.t. Colony, 2Nd Main Road Mylapore, Chennai, தமிழ்நாடு"),
        ("maurewilliamscolombier.com", "Wayne Ave, Ticonderoga Townshiip, New York"),
        ("PAYNE-ENRTPRMISES", "3315 FREMONT SAINT, PEORIA, IL"),
        ("Shri Aditya Consu1tancy Limited Center", "No-96/2, Coimbatore, TN"),
        ("White Foundation L.L.P. | www.whitefoun.com", "KL, Ernakulam, Building No. 60/49E"),
        ("Dahlia Power Reliable", "KANSAS CITY, MO, 630 45ND TERRACE, null"),
        ("Conscrits Conseil E.U.R.L.", "Nouvelle-Aquitaine, 24 B Avenue Du Maréchal Foch Pyla, La Teste-de-buch"),
        ("-- Holloway Peak Inc Seafood", "AF-0684, Uttar Pradesh, GHAZIABAD, 9487203"),
    ]
    for n, a in tests:
        print(normalize_name(n), "|", normalize_address(a))
