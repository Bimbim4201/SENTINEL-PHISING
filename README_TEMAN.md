# SENTINEL - cara menjalankan

1. Pasang Python 3.12 (3.11 juga bisa). Versi 3.10 TIDAK bisa karena numpy 2.4 tidak tersedia.
2. Di dalam folder ini:
       python3 -m venv .venv
       source .venv/bin/activate          (Windows: .venv\\Scripts\\activate)
       pip install -r requirements.txt
3. Jalankan:
       python -m streamlit run app.py
4. Buka http://localhost:8501

Cek model benar: tab 'Tentang model' harus menampilkan
  full   (XGBoost)  : FN 233, FP 120, recall 0,926
  origin (LightGBM) : FN 976, FP 80,  recall 0,689
Jangan ubah isi folder models/ dan src/ - model, daftar TLD, dan ekstraktor fitur harus berasal dari satu hasil training.
