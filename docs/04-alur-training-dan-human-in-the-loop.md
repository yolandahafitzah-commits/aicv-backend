# Alur Training Model dan Konsep Human-in-the-Loop

## Perbedaan Fase Pakai (Inference) dan Fase Belajar (Training)

Salah satu hal terpenting untuk dipahami saat menjelaskan sistem AICV adalah perbedaan antara tombol **Proses & Ranking CV** dengan tombol **Start Training**. Ketika HRD mengunggah berkas CV dan menekan **Proses & Ranking CV**, sistem berada pada fase *inference*. Pada fase ini AI hanya membaca model yang sudah tersimpan untuk menghitung kemiripan teks dan mengurutkan kandidat, tanpa mengubah bobot kecerdasan model sama sekali.

Sebaliknya, pada fase *training* atau *fine-tuning*, bobot di dalam jaringan saraf model diperbarui secara bertahap agar semakin peka terhadap pola kecocokan yang diharapkan oleh perusahaan. Proses belajar ini membutuhkan pasangan data yang sudah memiliki kunci jawaban berupa tingkat relevansi dari manusia, dan hanya berjalan ketika dijalankan melalui skrip `process_ai/training/train.py` ataupun melalui tombol **Start Training** pada tab **Training** di antarmuka web.

## Mengapa Tidak Melatih Langsung dari Skor AI Sendiri

Secara teknis, data hasil ranking memang sudah berisi pasangan *Job Description* dan teks CV yang diekstrak dari PDF. Namun, sistem sengaja tidak melatih ulang model secara otomatis hanya dari angka skor buatan AI itu sendiri. Jika AI kebetulan keliru menilai sebuah CV yang sebenarnya tidak relevan dengan skor tinggi, lalu angka keliru tersebut langsung dijadikan bahan latihan tanpa koreksi manusia, model justru akan memperkuat kesalahannya sendiri dari waktu ke waktu.

Untuk menjembatani hal tersebut, AICV menerapkan konsep **Human-in-the-Loop**, yaitu menggabungkan kecepatan pemrosesan AI dengan penilaian langsung dari HRD sebagai pengawas kualitas data. Dengan alur ini, hasil kerja harian HRD saat menyaring CV sekaligus menjadi sumber data latihan yang semakin lama semakin kaya dan akurat.

## Cara Kerja Koreksi HRD hingga Model Baru Terbentuk

Pada panel hasil ranking sebelah kanan, di setiap kartu kandidat tersedia tombol **Koreksi HRD (untuk training)** dengan empat pilihan nilai, yaitu `3` (*Sangat Cocok*), `2` (*Cocok*), `1` (*Kurang*), dan `0` (*Tidak Cocok*). Setelah meninjau CV kandidat melalui ringkasan maupun tombol *Preview teks CV*, HRD cukup memilih nilai yang sesuai lalu menekan **Simpan ke Dataset Training**. Backend melalui `POST /training/feedback` akan mengambil teks penuh CV dan *Job Description* dari berkas log sesi tersebut, menormalkan rating `0–3` menjadi skala `0.0–1.0`, lalu menyimpannya secara persisten ke dalam file `process_ai/data/processed/hrd_feedback_dataset.json`. Jika kandidat yang sama dinilai ulang pada lowongan yang sama, data lama otomatis diperbarui agar tidak terjadi duplikasi.

Ketika jumlah data koreksi HRD dirasa sudah cukup, HRD atau admin dapat membuka tab **Training**, memilih sumber data (`Data Rating HRD`, `Dataset PoC Excel`, atau `Gabungan`), menentukan nama folder model keluaran, memilih model dasar awal (`sentence-transformers/all-MiniLM-L6-v2` atau model lokal sebelumnya), serta mengatur *epochs* dan *batch size*. Saat tombol **Start Training** ditekan, FastAPI menjalankan `train_model` di latar belakang (*background thread*) menggunakan fungsi kerugian `CosineSimilarityLoss` sehingga aplikasi web tetap responsif dan tidak terblokir. Antarmuka web terus memantau progres melalui `GET /training/status`, dan begitu selesai, model baru tersimpan di folder `process_ai/models/<nama_model>/`, cache model lama dibersihkan, serta model baru langsung muncul dan terpilih otomatis pada dropdown **Model AI**.

## Evaluasi Kualitas dan Kecepatan Model

Untuk mengetahui secara objektif apakah sebuah model benar-benar bekerja baik sebelum maupun sesudah dilatih, tersedia skrip evaluasi offline di `process_ai/training/evaluate.py` dan `process_ai/training/benchmark.py`. Skrip `evaluate.py` mengukur keselarasan urutan ranking model terhadap label penilaian manusia menggunakan metrik `NDCG@K`, lalu membandingkannya dengan metode `TF-IDF` serta mengekspor hasilnya ke `process_ai/data/outputs/`. Sementara itu, `benchmark.py` melakukan pemanasan model (*warm-up*) diikuti beberapa kali pengujian berulang untuk mencatat rata-rata dan median waktu eksekusi ke `Hasil_Pengukuran_Latency.xlsx`.

## Catatan Praktis Bahasa Model

Model dasar bawaan yang dipakai saat ini adalah `sentence-transformers/all-MiniLM-L6-v2`, yang dilatih terutama pada korpus Bahasa Inggris. Oleh karena itu, hasil terbaik diperoleh ketika *Job Description* dan CV yang dibandingkan sama-sama ditulis dalam Bahasa Inggris. Jika suatu saat perusahaan ingin menyaring campuran CV Bahasa Indonesia dan Inggris secara bersamaan, basis modelnya dapat diganti ke model *multilingual* atau di-fine-tune menggunakan dataset berlabel dua bahasa dalam jumlah yang memadai.
