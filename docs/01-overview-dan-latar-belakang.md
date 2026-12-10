# Overview dan Latar Belakang Sistem AICV

## Masalah yang Ingin Diselesaikan

Dalam proses rekrutmen sehari-hari, tim HRD sering menerima puluhan hingga ratusan berkas CV untuk satu lowongan kerja dalam waktu bersamaan. Memeriksa setiap CV secara manual membutuhkan waktu lama dan sangat rawan melewatkan kandidat yang sebenarnya potensial, terutama ketika pelamar menulis pengalamannya dengan istilah yang sedikit berbeda dari kalimat yang tertulis di deskripsi pekerjaan (*Job Description*). Pencarian kata kunci biasa sering kali gagal karena hanya mencocokkan kesamaan kata secara persis, bukan kesamaan makna.

Sistem **AICV (AI CV Ranking)** dibangun untuk membantu HRD melakukan penyaringan awal (*shortlisting*) secara cepat dan terukur. Melalui antarmuka web, HRD cukup menuliskan judul posisi (*Title Job*) beserta deskripsi pekerjaannya (*Job Description*), lalu mengunggah banyak CV kandidat sekaligus dalam format PDF, DOCX, atau TXT. Dalam hitungan detik, sistem akan membaca seluruh isi dokumen, menilai tingkat kemiripan makna antara kebutuhan lowongan dan profil masing-masing pelamar, lalu mengurutkan kandidat dari yang paling relevan hingga yang paling jauh.

## Mengapa Menggunakan AI Semantik Dibanding Kata Kunci Biasa

Pendekatan pencocokan teks tradisional seperti `TF-IDF` bekerja dengan menghitung frekuensi kata yang sama persis antara lowongan dan CV. Kelemahannya, jika lowongan menuliskan kalimat *"membangun layanan backend dan REST API"* sementara CV kandidat menuliskan *"developing server-side web services and HTTP endpoints"*, `TF-IDF` bisa menganggap keduanya tidak cocok hanya karena kata-katanya berbeda.

Untuk mengatasi keterbatasan tersebut, AICV menggunakan model bahasa berbasis *Transformer* dari keluarga **SentenceTransformers**, yaitu `all-MiniLM-L6-v2` (beserta model hasil *fine-tuning* lokal yang diturunkan darinya). Model ini mengubah kalimat atau paragraf menjadi representasi vektor angka (*embedding*) yang menangkap makna semantik. Kalimat yang artinya berdekatan akan menghasilkan vektor dengan arah yang hampir sama, sehingga kecocokan tetap terbaca meskipun pilihan katanya berbeda. Pada sistem ini, `TF-IDF` tetap disediakan sebagai pembanding (*baseline*) guna membuktikan bahwa pendekatan AI semantik memberikan hasil evaluasi yang lebih selaras dengan penilaian manusia.

## Peran Notebook PoC Awal dan Dataset Dummy

Sebelum menjadi aplikasi web yang utuh, proyek ini berawal dari eksperimen di dalam notebook `POC_AI_CV_RANKING.ipynb` bersama file data uji `process_ai/data/raw/PoC_Dummy_Dataset_ISO27001.xlsx`. File Excel tersebut bukanlah dataset pelatihan berskala besar, melainkan skenario uji coba berskala kecil yang berisi satu deskripsi pekerjaan (*ISO/IEC 27001:2022 Consultant*), lima profil CV sintetis, dan label penilaian juri (*Reviewer_Labels*) bernilai nol sampai tiga.

Notebook PoC digunakan untuk membuktikan empat hal mendasar sebelum masuk ke tahap pengembangan aplikasi, yaitu memeriksa apakah panjang CV sering melebihi batas token model, menguji teknik pemotongan teks (*chunking*) agar bagian bawah CV tidak terbuang, membandingkan akurasi urutan ranking AI terhadap TF-IDF menggunakan metrik `NDCG@5`, serta mengukur kecepatan prosesnya. Setelah konsep di notebook terbukti berjalan baik, seluruh logika inti tersebut dimigrasi ke struktur kode Python modular yang dilengkapi API, antarmuka web React, fitur pencatatan log, pelatihan ulang berbasis masukan HRD, dan pengemasan Docker.

## Posisi Sistem dalam Pengambilan Keputusan HRD

Penting untuk dipahami dan dijelaskan kepada pengguna bahwa skor kemiripan yang dihasilkan sistem bukanlah nilai kelulusan mutlak atau probabilitas diterima kerja, melainkan indikator kedekatan semantik untuk membantu HRD memprioritaskan CV mana yang perlu dibaca lebih dulu. Hal-hal yang bersifat syarat administratif atau aturan keras, seperti batas usia, domisili, atau verifikasi masa kerja secara eksak, tetap perlu ditinjau oleh tim HRD setelah daftar kandidat terurut rapi oleh sistem.
