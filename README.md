# Praktik Bab 1–2 Streamlit dengan Dry Bean

## 1. Persiapan
Pastikan Python dan VS Code sudah terpasang. Simpan file dataset `Dry_Bean_Dataset.xlsx` di komputer.

## 2. Buat environment (Windows PowerShell)
```powershell
py -m venv env
.\env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Jika PowerShell menolak aktivasi, gunakan Command Prompt:
```cmd
env\Scripts\activate
```

## 3. Jalankan aplikasi
```powershell
streamlit run app.py
```
Buka alamat lokal yang ditampilkan di terminal (umumnya http://localhost:8501).

## 4. Masukkan dataset asli
Pada sidebar aplikasi, klik **Unggah dataset Dry Bean (CSV/XLSX)** lalu pilih `Dry_Bean_Dataset.xlsx`.
Pastikan kolom target bernama `Class` dan berisi tujuh kelas: BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA.

## 5. Isi praktik
- Beranda & Dataset: melihat ukuran, preview, tipe data, nilai kosong, distribusi kelas.
- 1. Dasar dan Elemen Text: `st.write`, markdown, title, header, subheader, caption, code, text, latex, divider.
- 2. Menampilkan Data: dataframe, table, metric, json.
- 3. Menampilkan Grafik: line, area, bar, pyplot/scatter, dan map demonstrasi.
- 4. Input Form: button, data editor, checkbox, radio, selectbox, multiselect, slider, select_slider, text/number input, text area, date/time, file uploader, camera, color picker, download.
- 5. Media: image, audio, video.
- 6. Layout & Container: sidebar, columns, tabs, expander, container, empty.
- 7. Control Flow: stop, form, form submit, rerun.

## Catatan penyesuaian dari modul
Modul ditulis pada 2023 dan memakai beberapa API versi lama. Untuk Streamlit modern, `st.experimental_data_editor` diganti `st.data_editor`, `st.experimental_rerun()` diganti `st.rerun()`, dan `use_container_width=True` secara bertahap diganti dengan opsi lebar yang baru pada versi tertentu. Kode proyek ini memakai API yang lebih kompatibel dengan versi Streamlit modern.

Data contoh sintetis otomatis ditampilkan jika dataset asli belum diunggah. Data sintetis hanya untuk mencoba antarmuka, bukan untuk analisis atau laporan hasil Dry Bean.
