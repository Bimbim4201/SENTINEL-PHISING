"""
SENTINEL - pipeline inferensi detektor phishing.

Menerima string URL mentah -> fitur (src/feature_extractor.py) -> model terlatih ->
status, skor risiko (%), dan alasan yang bisa dibaca manusia.

Modul ini juga dipakai notebook training (build_features / build_features_batch) supaya
fitur saat training dan saat inferensi dihitung dengan kode yang SAMA.

Contoh:
    from src.inference import SentinelDetector
    det = SentinelDetector()                      # memuat models/sentinel_best.joblib
    hasil = det.predict("http://secure-bca-login.example.com/verify")
"""
from __future__ import annotations

import hashlib
import importlib.metadata as _md
import json
import math
import re
import warnings
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd

try:  # dipanggil sebagai paket (src.inference)
    from src import feature_extractor as _fe
except ImportError:  # dipanggil langsung dari dalam folder src/
    import feature_extractor as _fe

FEATURE_NAMES = list(_fe.FEATURE_NAMES)
extract_features = _fe.extract_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_URL_LEN = 8192          # batas panjang input saat inferensi (anti input abnormal)

# ---------------------------------------------------------------------------
# Skenario fitur
#   full   : 22 fitur dataset, dihitung dari URL lengkap.
#   origin : hanya sifat nama domain (skema dipaksa https, "www." dibuang, path/query/port
#            diabaikan). Menetralkan jalan pintas HTTPS/query/path yang tidak seimbang antar kelas.
# ---------------------------------------------------------------------------
ORIGIN_FEATURES = [
    "url_len", "dom_len", "is_ip", "tld_len", "subdom_cnt", "letter_cnt", "digit_cnt", "special_cnt",
    "dot_cnt", "dash_cnt", "under_cnt", "letter_ratio", "digit_ratio", "spec_ratio", "entropy",
    "kw_cnt", "longest_token", "host_len", "host_digit_cnt", "host_dash_cnt", "host_tok_cnt", "dom_digit_ratio",
    "has_punycode", "is_shortener", "is_free_host", "tld_cheap", "tld_gov_edu", "tld_cctld",
]
SCENARIOS = {"full": list(FEATURE_NAMES), "origin": ORIGIN_FEATURES}

_CTRL_RE = re.compile(r"[\x00-\x20\x7f]")                 # spasi & karakter kontrol
_SCHEME_RE = re.compile(r"^([a-z][a-z0-9+.\-]*):(//)?")
_BAD_SCHEMES = {"javascript", "data", "vbscript", "file", "mailto", "tel", "blob", "about"}


def validate_url(raw_url, max_len: int | None = None, strict: bool = False) -> str:
    """Pastikan input berupa string URL tidak kosong; kembalikan versi ter-strip.

    strict=True (dipakai SentinelDetector.predict): tolak spasi/karakter kontrol di dalam URL dan
    skema selain http/https (javascript:, file://, data:, ftp://, ...). Tidak dipakai saat training
    supaya pembersihan data tidak berubah.
    """
    if not isinstance(raw_url, str):
        raise ValueError(f"URL harus berupa string, diterima: {type(raw_url).__name__}")
    s = raw_url.strip()
    if not s:
        raise ValueError("URL tidak boleh kosong")
    if max_len is not None and len(s) > max_len:
        raise ValueError(f"URL terlalu panjang ({len(s)} > {max_len} karakter)")
    if strict:
        if _CTRL_RE.search(s):
            raise ValueError("URL memuat spasi/karakter kontrol; kodekan (mis. %20) atau periksa input")
        m = _SCHEME_RE.match(s.lower())
        if m:
            scheme, has_slashes = m.group(1), bool(m.group(2))
            if scheme in _BAD_SCHEMES or (has_slashes and scheme not in ("http", "https")):
                raise ValueError(f"Skema URL tidak didukung: {scheme!r} (hanya http/https)")
    return s


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_file(model_path) -> None:
    """Bandingkan SHA-256 file model dengan <model>.sha256. joblib/pickle dapat menjalankan kode saat dimuat,
    jadi file yang tidak cocok TIDAK boleh dimuat. Tanpa file checksum -> hanya peringatan."""
    model_path = Path(model_path)
    sidecar = model_path.with_name(model_path.name + ".sha256")
    if not sidecar.exists():
        warnings.warn(f"{sidecar.name} tidak ada: integritas model tidak dapat diverifikasi. "
                      "joblib/pickle dapat menjalankan kode -> muat hanya model dari sumber tepercaya.")
        return
    expected = sidecar.read_text(encoding="utf-8").split()[0].strip().lower()
    actual = _sha256(model_path)
    if actual != expected:
        raise RuntimeError(f"Checksum model TIDAK cocok ({model_path.name}): file berubah/rusak. Model tidak dimuat.")


def to_origin_url(raw_url: str) -> str:
    """Ubah URL apa pun menjadi 'https://<host tanpa www>'."""
    s = validate_url(raw_url).lower()
    if "://" not in s:
        s = "http://" + s
    try:
        host = (urlparse(s).hostname or "").strip(".")
    except ValueError:                       # mis. IPv6 rusak: 'http://[abc'
        host = ""
    host = re.sub(r"^www\.", "", host)
    if not host:
        raise ValueError("Nama host tidak dapat dibaca dari URL")
    return "https://" + host


def _extract(target: str, columns: list[str]) -> list:
    try:
        feats = extract_features(target)
        vals = [feats[k] for k in columns]
    except Exception as e:                   # noqa: BLE001 - ubah semua kegagalan jadi ValueError
        raise ValueError(f"Gagal mengekstrak fitur: {e}") from e
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
        raise ValueError("Fitur memuat nilai non-numerik/tak hingga")
    return vals


def build_features(raw_url: str, scenario: str = "full") -> dict:
    """Fitur satu URL untuk skenario tertentu (urutan sesuai SCENARIOS[scenario])."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Skenario tidak dikenal: {scenario!r}")
    s = validate_url(raw_url, MAX_URL_LEN)
    target = to_origin_url(s) if scenario == "origin" else s
    cols = SCENARIOS[scenario]
    return dict(zip(cols, _extract(target, cols)))


def build_features_batch(urls, scenario: str = "full") -> pd.DataFrame:
    """Versi massal build_features (dedup target dulu -> cepat). Jalur ekstraksi IDENTIK."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Skenario tidak dikenal: {scenario!r}")
    cols = SCENARIOS[scenario]
    targets = [to_origin_url(u) if scenario == "origin" else validate_url(u) for u in urls]
    table = {t: _extract(t, cols) for t in dict.fromkeys(targets)}
    return pd.DataFrame([table[t] for t in targets], columns=cols)


# ---------------------------------------------------------------------------
# Penjelasan (alasan) berbasis aturan terhadap statistik referensi URL AMAN
# ---------------------------------------------------------------------------
def _reasons(feats: dict, ref: dict, scenario: str) -> list[dict]:
    obj = "Nama domain" if scenario == "origin" else "URL"
    out: list[dict] = []

    def add(feature: str, message: str) -> None:
        out.append({"feature": feature, "value": feats[feature],
                    "reference": ref.get(feature), "message": message})

    g = lambda k, d=0.0: float(ref.get(k, d))  # noqa: E731
    f = lambda k: feats.get(k, 0)              # noqa: E731

    if f("url_len") > max(g("url_len", 26) * 1.5, g("url_len", 26) + 10):
        add("url_len", f"{obj} panjang ({feats['url_len']} karakter; pembanding URL aman ~{g('url_len', 26):.0f}).")
    if f("dot_cnt") >= g("dot_cnt", 2) + 2:
        add("dot_cnt", f"{obj} memuat banyak titik ({feats['dot_cnt']}).")
    if f("dash_cnt") > g("dash_cnt", 0):
        add("dash_cnt", f"Ada tanda hubung ({feats['dash_cnt']}), pola umum pada domain tiruan.")
    if f("under_cnt") >= 1:
        add("under_cnt", f"Mengandung garis bawah ({feats['under_cnt']}x).")
    if f("digit_ratio") >= max(g("digit_ratio", 0) + 0.10, 0.15):
        add("digit_ratio", f"Proporsi angka tinggi ({feats['digit_ratio']:.0%} dari karakter).")
    if f("entropy") > g("entropy", 3.8) + 0.6:
        add("entropy", f"Susunan karakter acak (entropi {feats['entropy']:.2f}; pembanding ~{g('entropy', 3.8):.2f}).")
    if f("qm_cnt") >= 1:
        add("qm_cnt", "Mengandung parameter query ('?').")
    if f("eq_cnt") >= 1:
        add("eq_cnt", f"Mengandung tanda '=' ({feats['eq_cnt']}x) pada parameter.")
    if f("amp_cnt") >= 1:
        add("amp_cnt", f"Mengandung banyak parameter ('&' {feats['amp_cnt']}x).")
    if f("slash_cnt") > g("slash_cnt", 3) + 1:
        add("slash_cnt", f"Path URL dalam ({feats['slash_cnt']} garis miring).")
    if f("path_len") > 40:
        add("path_len", f"Path panjang ({feats['path_len']} karakter).")
    if f("subdom_cnt") > g("subdom_cnt", 1):
        add("subdom_cnt", f"Memakai subdomain berlapis ({feats['subdom_cnt']}).")
    if f("is_ip") == 1:
        add("is_ip", "Host berupa alamat IP, bukan nama domain.")
    if f("kw_cnt") >= 1:
        add("kw_cnt", f"Memuat kata kunci sensitif/nama merek ({feats['kw_cnt']} cocok), mis. login, verify, secure.")
    if f("is_shortener") == 1:
        add("is_shortener", "Memakai layanan pemendek URL yang menyembunyikan tujuan.")
    if f("is_free_host") == 1:
        add("is_free_host", "Dihosting di platform gratis yang sering disalahgunakan untuk phishing.")
    if f("has_punycode") == 1:
        add("has_punycode", "Domain memuat punycode (xn--) yang dapat meniru karakter lain.")
    if f("at_cnt") >= 1:
        add("at_cnt", "Mengandung '@', dapat menyamarkan tujuan sebenarnya.")
    if f("has_port") == 1:
        add("has_port", "Memakai nomor port eksplisit.")
    if f("tld_cheap") == 1:
        add("tld_cheap", "TLD murah yang sering dipakai untuk phishing.")
    if f("tld_len") == 0 and f("is_ip") == 0:
        add("tld_len", "TLD tidak dikenali (tidak ada di daftar suffix data latih).")
    return out


def _warn_version_mismatch(meta: dict | None) -> None:
    for pkg, saved in ((meta or {}).get("versions") or {}).items():
        try:
            cur = _md.version(pkg)
        except Exception:  # noqa: BLE001
            warnings.warn(f"Paket '{pkg}' (v{saved} saat training) tidak terpasang.")
            continue
        if cur != saved:
            warnings.warn(f"Versi '{pkg}' berbeda: training {saved}, terpasang {cur}. "
                          "Hasil bisa berbeda / model gagal dimuat; samakan dengan requirements_inference.txt.")


class SentinelDetector:
    """Membungkus model + fitur + threshold + statistik referensi menjadi satu objek."""

    def __init__(self, model_path: str | Path | None = None,
                 reference_path: str | Path | None = None):
        model_path = Path(model_path) if model_path else PROJECT_ROOT / "models" / "sentinel_best.joblib"
        reference_path = Path(reference_path) if reference_path else PROJECT_ROOT / "data" / "processed" / "reference_stats.json"
        if not model_path.exists():
            raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")

        verify_model_file(model_path)             # tolak file yang berubah sebelum di-unpickle
        bundle = joblib.load(model_path)
        for key in ("model", "model_name", "scenario", "features", "threshold"):
            if key not in bundle:
                raise ValueError(f"Bundle model rusak/tidak lengkap: kunci '{key}' tidak ada")
        self.model = bundle["model"]
        self.model_name: str = bundle["model_name"]
        self.scenario: str = bundle["scenario"]
        self.features: list[str] = list(bundle["features"])
        self.threshold: float = float(bundle["threshold"])
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Skenario pada bundle tidak dikenal: {self.scenario!r}")
        if self.features != SCENARIOS[self.scenario]:   # jaga agar fitur training == fitur kode saat ini
            raise RuntimeError("Daftar fitur pada model berbeda dengan feature_extractor saat ini "
                               f"(model: {self.features}; kode: {SCENARIOS[self.scenario]}).")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"Threshold di luar [0,1]: {self.threshold}")
        self.importance: dict = bundle.get("feature_importance", {})
        self.metrics: dict = bundle.get("test_metrics", {})
        self.meta: dict = bundle.get("meta", {})
        _warn_version_mismatch(self.meta)

        # Model GPU (XGBoost) harus bisa jalan di mesin tanpa GPU
        try:
            if "device" in self.model.get_params():
                self.model.set_params(device="cpu")
        except Exception:  # noqa: BLE001
            pass

        ref = bundle.get("reference_stats")
        if not ref:
            ref = json.loads(reference_path.read_text(encoding="utf-8"))
        self.reference: dict = ref

    # -- inti ---------------------------------------------------------------
    def predict(self, url: str, top_n: int = 5) -> dict:
        """
        Returns dict:
          status        : "Phishing" | "Aman"
          is_phishing   : bool
          risk_percent  : SKOR risiko model 0-100 (bukan probabilitas terkalibrasi)
          risk_level    : "Rendah" | "Sedang" | "Tinggi"
          threshold_percent : ambang keputusan yang dipakai
          reasons       : daftar {feature, value, reference, message}, diurutkan menurut kepentingan fitur
          notes         : catatan/peringatan keterbatasan model
          features      : fitur yang dihitung
        Raises ValueError bila input bukan string / kosong / terlalu panjang / host tidak terbaca.
        """
        url = validate_url(url, MAX_URL_LEN, strict=True)
        feats = build_features(url, self.scenario)
        X = pd.DataFrame([feats], columns=self.features)
        p = float(self.model.predict_proba(X)[0, 1])
        is_phish = p >= self.threshold

        reasons = _reasons(feats, self.reference, self.scenario)
        reasons.sort(key=lambda r: self.importance.get(r["feature"], 0.0), reverse=True)

        level = "Rendah" if not is_phish else ("Tinggi" if p >= max(self.threshold, 0.8) else "Sedang")
        return {
            "url": url,
            "status": "Phishing" if is_phish else "Aman",
            "is_phishing": bool(is_phish),
            "risk_percent": round(p * 100, 2),
            "risk_level": level,
            "threshold_percent": round(self.threshold * 100, 2),
            "reasons": reasons[:top_n],
            "notes": self._notes(url),
            "features": feats,
            "model": f"{self.model_name} ({self.scenario})",
        }

    def predict_batch(self, urls: list[str]) -> pd.DataFrame:
        rows = []
        for u in urls:
            try:
                r = self.predict(u)
                rows.append({"url": u, "status": r["status"], "risk_percent": r["risk_percent"]})
            except Exception as e:  # noqa: BLE001 - satu URL buruk tidak boleh menggagalkan batch
                rows.append({"url": u, "status": f"Error: {e}", "risk_percent": None})
        return pd.DataFrame(rows)

    # -- catatan keterbatasan -----------------------------------------------
    def _notes(self, url: str) -> list[str]:
        notes = ["Model hanya menganalisis pola string URL; bukan pengganti blocklist/reputasi domain. "
                 "Skor risiko adalah skor model, bukan probabilitas terkalibrasi."]
        if self.meta.get("deploy_ready") is False:
            notes.append("PERINGATAN: model ini belum memenuhi kriteria kelayakan ("
                         + "; ".join(self.meta.get("deploy_problems") or ["lihat reports/deploy_readiness.json"])
                         + "). Jangan dijadikan satu-satunya penentu keputusan.")
        if self.scenario == "origin":
            notes.append("Analisis hanya pada nama domain; path dan query tidak dinilai.")
        else:
            s = url.strip().lower()
            if s.startswith("https://") or "?" in s:
                notes.append(
                    "Pada data latih, URL ber-HTTPS atau ber-query jauh lebih sering phishing daripada URL HTTP/tanpa query "
                    "(artefak cara data dikumpulkan). Situs sah dengan HTTPS dan parameter panjang masih bisa dinilai terlalu berisiko."
                )
        return notes


if __name__ == "__main__":  # uji cepat: python -m src.inference <url>
    import sys

    det = SentinelDetector()
    for u in sys.argv[1:] or ["https://www.google.com", "http://secure-bca-login.example.com/verify?id=1"]:
        print(json.dumps(det.predict(u), indent=2, ensure_ascii=False))
