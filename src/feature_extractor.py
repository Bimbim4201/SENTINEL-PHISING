"""
SENTINEL - ekstraksi fitur URL: 22 fitur dataset (CSV_FEATURE_NAMES) + 19 fitur leksikal tambahan (EXTRA_FEATURE_NAMES).

Fitur dihitung dari string URL mentah. Kolom tld/subdomain memakai daftar suffix di
`tld_suffixes.json` (satu folder dengan modul ini; daftar diambil dari kolom `tld` pada dataset).
Aturan mengikuti perilaku `tldextract` tanpa domain privat: suffix terpanjang yang cocok;
bila tidak ada suffix yang dikenal -> tld kosong dan domain = label terakhir.
"""
from __future__ import annotations

import ipaddress
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

CSV_FEATURE_NAMES = [          # kolom bawaan Dataset.csv (dicocokkan dengan CSV pada bagian 1)
    "url_len", "dom_len", "is_ip", "tld_len", "subdom_cnt",
    "letter_cnt", "digit_cnt", "special_cnt",
    "eq_cnt", "qm_cnt", "amp_cnt", "dot_cnt", "dash_cnt", "under_cnt",
    "letter_ratio", "digit_ratio", "spec_ratio",
    "is_https", "slash_cnt", "entropy", "path_len", "query_len",
]
EXTRA_FEATURE_NAMES = [        # fitur tambahan: dihitung dari string URL saja (tanpa data label)
    "kw_cnt", "longest_token", "host_len", "host_digit_cnt", "host_dash_cnt", "host_tok_cnt",
    "dom_digit_ratio", "path_digit_ratio", "path_depth", "param_cnt", "at_cnt", "has_port",
    "has_punycode", "is_shortener", "is_free_host", "tld_cheap", "tld_gov_edu", "tld_cctld"
]
FEATURE_NAMES = CSV_FEATURE_NAMES + EXTRA_FEATURE_NAMES

# Pengetahuan domain (daftar tetap, BUKAN dipelajari dari label dataset)
SENSITIVE_KEYWORDS = (
    "login", "signin", "sign-in", "log-in", "verify", "verif", "secure", "security", "account", "update", "confirm",
    "password", "passwd", "wallet", "bank", "payment", "billing", "invoice", "support", "helpdesk", "recover", "unlock",
    "suspend", "authenticate", "validate", "webmail", "claim", "reward", "prize", "bonus", "free", "gift", "crypto",
    "metamask", "ledger", "binance", "coinbase", "paypal", "apple", "microsoft", "office365", "outlook", "netflix",
    "amazon", "facebook", "instagram", "whatsapp",
)
SHORTENER_HOSTS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy", "rebrand.ly", "shorturl.at",
    "tiny.cc", "qrco.de", "q-r.to", "l.ead.me", "s.id", "t.ly", "lnkd.in", "bl.ink", "soo.gd", "v.gd", "u.to",
})
FREE_HOSTING = (                # platform hosting gratis yang sering disalahgunakan (layanan dokumen Google sengaja TIDAK dimasukkan)
    "pages.dev", "github.io", "netlify.app", "vercel.app", "web.app", "firebaseapp.com", "weebly.com", "wixsite.com",
    "blogspot.com", "herokuapp.com", "workers.dev", "glitch.me", "000webhostapp.com", "webflow.io", "godaddysites.com",
    "framer.app", "carrd.co", "r2.dev", "ipfs.io", "myshopify.com",
)
CHEAP_TLDS = frozenset({
    "xyz", "top", "icu", "club", "online", "site", "shop", "vip", "cc", "tk", "ml", "ga", "cf", "gq", "buzz", "live", "click",
    "link", "work", "info", "store", "tech", "space", "website", "cyou", "sbs", "rest", "bond", "cfd", "monster", "lol", "fun",
    "today", "life", "pw", "ws", "su",
})
GOV_EDU_TLDS = frozenset({"edu", "gov", "mil", "int"})
GOV_EDU_SECOND = frozenset({"ac", "edu", "gov", "go", "mil"})
_TOKEN_RE = re.compile(r"[^a-z0-9]+")
_PORT_RE = re.compile(r":\d+$")

_SUFFIX_FILE = Path(__file__).resolve().parent / "tld_suffixes.json"
SUFFIXES = frozenset(json.loads(_SUFFIX_FILE.read_text(encoding="utf-8"))) if _SUFFIX_FILE.exists() else frozenset()


def _entropy(s: str) -> float:
    n = len(s)
    if n == 0:
        return 0.0
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def split_host(host: str) -> tuple[str, str, int]:
    """host -> (domain terdaftar, suffix/tld, jumlah label subdomain)."""
    if not host:
        return "", "", 0
    if _is_ip(host):
        return host, "", 0
    labels = host.split(".")
    for i in range(len(labels)):                    # suffix terpanjang = indeks terkecil
        cand = ".".join(labels[i:])
        if cand in SUFFIXES:
            if i == 0:                              # host sendiri adalah suffix
                return host, cand, 0
            return ".".join(labels[i - 1:]), cand, i - 1
    return labels[-1], "", len(labels) - 1          # suffix tidak dikenal


def extract_features(url: str) -> dict:
    u = url.strip()
    p = urlparse(u)
    host = (p.hostname or "").strip(".")
    dom, tld, subdom = split_host(host)
    low = u.lower()
    tokens = [t for t in _TOKEN_RE.split(low) if t]
    last = tld.split(".")[-1] if tld else ""
    path, query = p.path, p.query
    netloc_host = p.netloc.split("@")[-1]
    n = len(u)
    letters = sum(ch.isalpha() for ch in u)
    digits = sum(ch.isdigit() for ch in u)
    special = n - letters - digits
    return {
        "url_len": n, "dom_len": len(dom), "is_ip": int(_is_ip(host)), "tld_len": len(tld), "subdom_cnt": subdom,
        "letter_cnt": letters, "digit_cnt": digits, "special_cnt": special,
        "eq_cnt": u.count("="), "qm_cnt": u.count("?"), "amp_cnt": u.count("&"),
        "dot_cnt": u.count("."), "dash_cnt": u.count("-"), "under_cnt": u.count("_"),
        "letter_ratio": letters / n if n else 0.0, "digit_ratio": digits / n if n else 0.0,
        "spec_ratio": special / n if n else 0.0,
        "is_https": int(p.scheme.lower() == "https"), "slash_cnt": u.count("/"),
        "entropy": _entropy(u), "path_len": len(path), "query_len": len(query),
        # --- fitur tambahan ---
        "kw_cnt": sum(k in low for k in SENSITIVE_KEYWORDS),
        "longest_token": max((len(t) for t in tokens), default=0),
        "host_len": len(host), "host_digit_cnt": sum(ch.isdigit() for ch in host), "host_dash_cnt": host.count("-"),
        "host_tok_cnt": len([t for t in _TOKEN_RE.split(host) if t]),
        "dom_digit_ratio": (sum(ch.isdigit() for ch in dom) / len(dom)) if dom else 0.0,
        "path_digit_ratio": (sum(ch.isdigit() for ch in path) / len(path)) if path else 0.0,
        "path_depth": path.count("/"), "param_cnt": (query.count("&") + 1) if query else 0,
        "at_cnt": u.count("@"), "has_port": int(bool(_PORT_RE.search(netloc_host))),
        "has_punycode": int("xn--" in host),
        "is_shortener": int(host.removeprefix("www.") in SHORTENER_HOSTS),
        "is_free_host": int(any(host == f or host.endswith("." + f) for f in FREE_HOSTING)),
        "tld_cheap": int(last in CHEAP_TLDS),
        "tld_gov_edu": int(last in GOV_EDU_TLDS or ("." in tld and tld.split(".")[0] in GOV_EDU_SECOND)),
        "tld_cctld": int(len(last) == 2 and "." not in tld),
    }


def extract_features_df(urls) -> pd.DataFrame:
    urls = list(urls)
    table = {u: extract_features(u) for u in dict.fromkeys(urls)}      # dedup -> cepat
    return pd.DataFrame([table[u] for u in urls], columns=FEATURE_NAMES)
