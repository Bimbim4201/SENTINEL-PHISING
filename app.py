"""
SENTINEL - Aplikasi Streamlit detektor URL phishing.

Memakai paket deploy dari notebook training:
    src/, models/*.joblib (+ .sha256), data/processed/reference_stats.json
Jalankan:  python -m streamlit run app.py
"""
from __future__ import annotations

import io
import sys
import warnings
from html import escape as esc
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

st.set_page_config(page_title="SENTINEL - Detektor Phishing", page_icon="🛡️", layout="centered")

EXAMPLES = {
    "google.com": "https://www.google.com",
    "Tokopedia + query": "https://www.tokopedia.com/p/handphone?page=2&sort=1",
    "Login palsu BCA": "https://klikbca-verify-account.com/signin?id=88",
    "Host berupa IP": "http://185.22.4.9/login/verify.php",
    "Pemendek URL": "https://bit.ly/3xYzAbC",
    "Subdomain berlapis": "http://paypal.com.account-update.secure-login.example.xyz/confirm",
}
MAX_BATCH = 2000
SC_SHORT = {"full": "URL lengkap", "origin": "nama domain saja"}
GREEN, AMBER, RED = "#16a34a", "#d97706", "#dc2626"

# ---------------------------------------------------------------------------
# Gaya
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.block-container{padding-top:2.2rem;max-width:980px}
.hero{padding:22px 26px;border-radius:16px;margin-bottom:18px;color:#fff;
      background:linear-gradient(135deg,#1e3a8a 0%,#2563eb 60%,#38bdf8 100%)}
.hero h1{margin:0;font-size:1.7rem;font-weight:800;letter-spacing:.3px;color:#fff}
.hero p{margin:4px 0 0;opacity:.9;font-size:.95rem}
.card{border:1px solid rgba(100,116,139,.28);border-radius:14px;padding:16px 18px;margin-bottom:10px;
      background:rgba(100,116,139,.05)}
.muted{color:rgba(100,116,139,1);font-size:.8rem;text-transform:uppercase;letter-spacing:.6px;font-weight:600}
.verdict{font-size:1.55rem;font-weight:800;line-height:1.2;margin:4px 0 2px}
.sub{font-size:.88rem;margin-bottom:6px}
.bar{position:relative;height:12px;border-radius:999px;background:rgba(100,116,139,.22);margin:12px 0 6px}
.bar .fill{position:absolute;left:0;top:0;bottom:0;border-radius:999px}
.bar .thr{position:absolute;top:-4px;bottom:-4px;width:3px;border-radius:2px;background:#0f172a}
.barlab{display:flex;justify-content:space-between;font-size:.8rem;color:rgba(100,116,139,1)}
.card ul{margin:10px 0 0;padding-left:1.1rem;font-size:.88rem}
.card li{margin-bottom:3px}
.banner{border-radius:12px;padding:12px 16px;margin:6px 0 14px;font-size:.95rem;border:1px solid}
.urlbox{font-family:ui-monospace,monospace;font-size:.85rem;word-break:break-all;
        padding:8px 12px;border-radius:8px;background:rgba(100,116,139,.1);margin-bottom:12px}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.75rem;font-weight:700;color:#fff}
section[data-testid="stSidebar"] .block-container{padding-top:1.5rem}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Memuat model (semua skenario yang tersedia di folder models/)
# ---------------------------------------------------------------------------
REQUIRED = ["src/inference.py", "src/feature_extractor.py", "src/tld_suffixes.json"]


@st.cache_resource(show_spinner="Memuat model...")
def load_detectors():
    """Muat setiap models/*.joblib yang punya file .sha256; satu detektor per skenario."""
    from src.inference import SentinelDetector
    dets, warns, errs = {}, [], []
    files = sorted((APP_DIR / "models").glob("*.joblib"), key=lambda p: (p.name == "sentinel_best.joblib", p.name))
    for p in files:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                det = SentinelDetector(model_path=p)
            warns += [f"{p.name}: {w.message}" for w in caught]
            dets.setdefault(det.scenario, det)
        except Exception as e:  # noqa: BLE001
            errs.append(f"{p.name}: {e}")
    return dets, warns, errs


has_models = bool(list((APP_DIR / "models").glob("*.joblib")))
missing = [f for f in REQUIRED if not (APP_DIR / f).exists()] + ([] if has_models else ["models/*.joblib"])
if missing:
    st.markdown('<div class="hero"><h1>🛡️ SENTINEL</h1><p>Detektor URL phishing</p></div>', unsafe_allow_html=True)
    st.error("File model belum lengkap. Ekstrak `sentinel_deploy.zip` ke folder yang sama dengan `app.py`. "
             "Untuk dua skenario, salin juga `sentinel_full_*` dan `sentinel_origin_*` (beserta `.sha256`) ke `models/`.")
    st.code("\n".join(missing))
    st.stop()

DETECTORS, load_warnings, load_errors = load_detectors()
if not DETECTORS:
    st.markdown('<div class="hero"><h1>🛡️ SENTINEL</h1><p>Detektor URL phishing</p></div>', unsafe_allow_html=True)
    st.error("Tidak ada model yang berhasil dimuat.")
    st.code("\n".join(load_errors))
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
options = (["Bandingkan keduanya"] if len(DETECTORS) > 1 else []) + list(DETECTORS)
with st.sidebar:
    st.markdown("### 🛡️ SENTINEL")
    mode_sc = st.radio("Skenario model", options,
                       format_func=lambda x: x if x == "Bandingkan keduanya" else f"{x} — {SC_SHORT.get(x, '')}",
                       help="full: menilai URL utuh (skema, path, query). origin: hanya nama domain.")
    ACTIVE = list(DETECTORS) if mode_sc == "Bandingkan keduanya" else [mode_sc]
    st.markdown("**Status model**")
    for sc, d in DETECTORS.items():
        ok = d.meta.get("deploy_ready") is not False
        pill = f'<span class="pill" style="background:{GREEN if ok else AMBER}">{"layak" if ok else "belum layak"}</span>'
        st.markdown(f"`{sc}` · {d.model_name} · {len(d.features)} fitur · ambang {d.threshold * 100:.1f}% &nbsp;{pill}",
                    unsafe_allow_html=True)
    tech = []
    for sc, d in DETECTORS.items():
        for pr in (d.meta.get("deploy_problems") or []):
            tech.append(f"**[{sc}]** {pr}")
    tech += [f"_{w}_" for w in load_warnings] + [f"**Gagal dimuat:** {e}" for e in load_errors]
    if tech:
        with st.expander(f"⚠️ Peringatan teknis ({len(tech)})"):
            for t in tech:
                st.markdown(f"- {t}")
    st.caption("Model hanya menganalisis pola string URL, bukan isi halaman atau reputasi domain. "
               "Skor adalah skor model, bukan probabilitas terkalibrasi.")

st.markdown('<div class="hero"><h1>🛡️ SENTINEL</h1><p>Periksa apakah sebuah URL berpotensi phishing, '
            'lengkap dengan alasan penilaiannya.</p></div>', unsafe_allow_html=True)

tab_single, tab_batch, tab_model = st.tabs(["🔎 Cek satu URL", "📋 Cek banyak URL", "📊 Tentang model"])


# ---------------------------------------------------------------------------
# Komponen tampilan
# ---------------------------------------------------------------------------
def style_of(r: dict):
    p, t = r["risk_percent"], r["threshold_percent"]
    if r["is_phishing"]:
        return RED, "🚨 PHISHING", f"Risiko {r['risk_level'].lower()}"
    if p >= 0.85 * t:
        return AMBER, "✅ AMAN", "Skor mendekati ambang — tetap waspada"
    return GREEN, "✅ AMAN", "Risiko rendah"


def result_card(sc: str, det, r: dict) -> None:
    color, verdict, sub = style_of(r)
    p, t = min(max(r["risk_percent"], 0), 100), min(max(r["threshold_percent"], 0), 100)
    reasons = "".join(f"<li>{esc(x['message'])}</li>" for x in r["reasons"][:5]) \
        or "<li>Tidak ada ciri mencurigakan yang menonjol.</li>"
    st.markdown(f"""
<div class="card" style="border-top:5px solid {color}">
  <div class="muted">{esc(sc)} · {esc(SC_SHORT.get(sc, ''))} · {esc(det.model_name)}</div>
  <div class="verdict" style="color:{color}">{verdict}</div>
  <div class="sub" style="color:{color}">{esc(sub)}</div>
  <div class="bar"><span class="fill" style="width:{p}%;background:{color}"></span><span class="thr" style="left:{t}%"></span></div>
  <div class="barlab"><span>Skor risiko <b>{p:.1f}%</b></span><span>▏ambang {t:.1f}%</span></div>
  <ul>{reasons}</ul>
</div>""", unsafe_allow_html=True)
    extra = [n for n in r["notes"][1:]]
    with st.expander("Catatan & detail fitur"):
        for n in extra:
            st.caption("• " + n)
        ref = det.reference
        st.dataframe(pd.DataFrame({"fitur": list(r["features"]), "nilai": list(r["features"].values()),
                                   "median URL aman": [ref.get(k) for k in r["features"]]}),
                     hide_index=True, height=260)


def banner(text: str, color: str) -> None:
    st.markdown(f'<div class="banner" style="border-color:{color};background:{color}1a;color:inherit">{text}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 1: satu URL
# ---------------------------------------------------------------------------
with tab_single:
    st.session_state.setdefault("url_input", "")
    st.caption("Coba contoh:")
    items = list(EXAMPLES.items())
    for row in (items[:3], items[3:]):
        for col, (label, ex_url) in zip(st.columns(3), row):
            if col.button(label, key=f"ex_{label}", width="stretch"):
                st.session_state["url_input"] = ex_url
                st.session_state["last_url"] = ex_url

    with st.form("cek_url", border=False):
        c_in, c_btn = st.columns([5, 1], vertical_alignment="bottom")
        url = c_in.text_input("URL", key="url_input", placeholder="https://contoh.com/halaman")
        go = c_btn.form_submit_button("Periksa", type="primary", width="stretch")
    if go:
        st.session_state["last_url"] = url

    last = st.session_state.get("last_url")
    if last:
        results, err = {}, None
        for sc in ACTIVE:
            try:
                results[sc] = DETECTORS[sc].predict(last, top_n=5)
            except ValueError as e:
                err = f"Input tidak valid: {e}"
                break
            except Exception as e:  # noqa: BLE001
                err = f"Terjadi kesalahan saat memproses URL: {e}"
                break
        if err:
            st.error(err)
        else:
            st.markdown(f'<div class="urlbox">{esc(last)}</div>', unsafe_allow_html=True)
            if len(results) > 1:
                verdicts = {r["status"] for r in results.values()}
                if len(verdicts) == 1:
                    v = verdicts.pop()
                    banner(f"<b>Kedua skenario sepakat: {v}.</b>", RED if v == "Phishing" else GREEN)
                else:
                    detail = " · ".join(f"<code>{sc}</code> → <b>{r['status']}</b>" for sc, r in results.items())
                    banner(f"<b>Hasil berbeda.</b> {detail}. Perlakukan URL ini dengan hati-hati.", AMBER)
            for col, (sc, r) in zip(st.columns(len(results)), results.items()):
                with col:
                    result_card(sc, DETECTORS[sc], r)
            st.caption(next(iter(results.values()))["notes"][0])

# ---------------------------------------------------------------------------
# Tab 2: banyak URL
# ---------------------------------------------------------------------------
with tab_batch:
    mode = st.radio("Sumber data", ["Tempel daftar URL", "Unggah CSV"], horizontal=True, label_visibility="collapsed")
    urls: list = []
    if mode == "Tempel daftar URL":
        text = st.text_area("Satu URL per baris", height=160, placeholder="https://www.google.com\nhttp://185.22.4.9/login.php")
        urls = [ln.strip() for ln in text.splitlines() if ln.strip()]
    else:
        up = st.file_uploader("File CSV", type=["csv"])
        if up is not None:
            try:
                raw = pd.read_csv(up, keep_default_na=False)
            except Exception as e:  # noqa: BLE001
                st.error(f"CSV tidak dapat dibaca: {e}")
                raw = None
            if raw is not None and len(raw.columns):
                default = list(raw.columns).index("url") if "url" in raw.columns else 0
                col = st.selectbox("Kolom berisi URL", list(raw.columns), index=default)
                urls = raw[col].astype(str).tolist()

    if urls:
        st.caption(f"{len(urls)} URL siap diperiksa" + (f" (hanya {MAX_BATCH} pertama yang diproses)" if len(urls) > MAX_BATCH else ""))
    if st.button("Periksa semua", type="primary", disabled=not urls):
        urls = urls[:MAX_BATCH]
        rows, bar = [], st.progress(0.0, text="Memproses...")
        for i, u in enumerate(urls, 1):
            row = {"url": u}
            for sc in ACTIVE:
                try:
                    r = DETECTORS[sc].predict(u)
                    row[f"status_{sc}"], row[f"risiko_{sc}(%)"] = r["status"], r["risk_percent"]
                    row[f"alasan_{sc}"] = r["reasons"][0]["message"] if r["reasons"] else ""
                except Exception as e:  # noqa: BLE001 - satu URL buruk tidak boleh menggagalkan batch
                    row[f"status_{sc}"], row[f"risiko_{sc}(%)"], row[f"alasan_{sc}"] = "Error", None, str(e)
            if len(ACTIVE) > 1:
                row["sepakat"] = "Ya" if len({row[f"status_{sc}"] for sc in ACTIVE}) == 1 else "Tidak"
            rows.append(row)
            if i % 25 == 0 or i == len(urls):
                bar.progress(i / len(urls), text=f"Memproses {i}/{len(urls)}")
        bar.empty()
        st.session_state["batch_result"] = pd.DataFrame(rows)

    res = st.session_state.get("batch_result")
    if res is not None and len(res):
        scs = [c[len("status_"):] for c in res.columns if c.startswith("status_")]
        mcols = st.columns(len(scs) * 2 + (1 if "sepakat" in res else 0))
        for i, sc in enumerate(scs):
            mcols[2 * i].metric(f"Phishing ({sc})", int((res[f"status_{sc}"] == "Phishing").sum()))
            mcols[2 * i + 1].metric(f"Aman ({sc})", int((res[f"status_{sc}"] == "Aman").sum()))
        if "sepakat" in res:
            mcols[-1].metric("Berbeda hasil", int((res["sepakat"] == "Tidak").sum()))
        cfg = {f"risiko_{sc}(%)": st.column_config.ProgressColumn(f"Risiko {sc}", min_value=0, max_value=100, format="%.1f%%")
               for sc in scs}
        st.dataframe(res.sort_values(f"risiko_{scs[0]}(%)", ascending=False, na_position="last"),
                     hide_index=True, column_config=cfg)
        buf = io.StringIO()
        res.to_csv(buf, index=False)
        st.download_button("⬇️ Unduh hasil (CSV)", buf.getvalue().encode("utf-8"), "hasil_sentinel.csv", "text/csv")

# ---------------------------------------------------------------------------
# Tab 3: tentang model
# ---------------------------------------------------------------------------
with tab_model:
    st.caption("Metrik dihitung pada data test yang dipisah per host. FN = phishing yang lolos, FP = situs aman yang diblokir.")
    for col, (sc, d) in zip(st.columns(len(DETECTORS)), DETECTORS.items()):
        m = d.metrics
        with col:
            st.markdown(f"#### `{sc}` · {d.model_name}")
            a, b = st.columns(2)
            a.metric("Recall", f"{m.get('Recall', float('nan')):.3f}")
            b.metric("Precision", f"{m.get('Precision', float('nan')):.3f}")
            a.metric("Accuracy", f"{m.get('Accuracy', float('nan')):.3f}")
            b.metric("ROC-AUC", f"{m.get('ROC_AUC', float('nan')):.3f}")
            st.markdown(f"**FN** {m.get('FN')} · **FP** {m.get('FP')} · TP {m.get('TP')} · TN {m.get('TN')}")
            if d.importance:
                st.caption("Fitur paling berpengaruh")
                st.bar_chart(pd.Series(d.importance).sort_values(ascending=False).head(8)[::-1], horizontal=True, height=260)
            with st.expander("Detail"):
                meta = d.meta
                st.json({"dataset": meta.get("dataset"), "n_train": meta.get("n_train"), "n_test": meta.get("n_test"),
                         "aturan_threshold": meta.get("threshold_rule"), "versi_library": meta.get("versions")}, expanded=False)

    st.markdown("##### Perbedaan skenario")
    st.markdown(
        "- **full** menilai URL utuh (skema, path, query, port). Informasinya paling lengkap, tetapi ikut mewarisi bias dataset: "
        "URL phishing jauh lebih sering ber-HTTPS dan ber-query.\n"
        "- **origin** hanya menilai nama domain. Bebas dari bias itu, tetapi tidak bisa menangkap phishing yang hanya mencurigakan di path-nya."
    )
    st.markdown("##### Keterbatasan")
    st.markdown(
        "- Daftar suffix TLD berasal dari dataset; TLD yang tidak ada di dataset dianggap tidak dikenal.\n"
        "- `.edu`/`.gov` cenderung dianggap aman karena komposisi dataset.\n"
        "- Model hanya melihat string URL, bukan isi halaman atau reputasi domain."
    )
