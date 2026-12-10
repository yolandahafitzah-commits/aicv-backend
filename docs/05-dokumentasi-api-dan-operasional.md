# Dokumentasi API dan Panduan Operasional

## Ringkasan Endpoint Backend FastAPI

Seluruh layanan backend disediakan oleh aplikasi FastAPI di `api/main.py` dan juga memiliki dokumentasi interaktif bawaan di jalur `/docs` (Swagger UI) maupun `/redoc`. Ketika diakses lewat container frontend Nginx di port `5173`, seluruh endpoint berikut dipanggil menggunakan awalan `/api`, misalnya `/api/health` atau `/api/rank/files`, sedangkan jika diakses langsung ke server backend di port `8000` cukup menggunakan jalur tanpa awalan `/api`.

Untuk pemantauan dan manajemen model, endpoint `GET /health` mengembalikan status kesiapan server, model default yang aktif, serta ukuran *chunk* yang digunakan. Endpoint `GET /models` mendaftar seluruh model lokal yang tersedia di dalam folder `process_ai/models/` lengkap dengan informasi apakah model tersebut sudah dimuat di memori atau baru akan dimuat saat pertama kali dipakai.

Untuk kebutuhan pemeringkatan CV, tersedia empat endpoint sesuai format masukan. Endpoint `POST /rank/files` menerima data formulir (`multipart/form-data`) berisi `job_title`, `job_description`, pilihan `model` opsional, dan daftar banyak berkas CV (`.pdf`, `.docx`, `.txt`, `.md`). Endpoint `POST /rank` menerima payload JSON berisi `job_title`, `job_description`, `model` opsional, dan daftar objek kandidat berisi `candidate_id` serta `cv_text`. Endpoint `POST /rank/excel` menerima unggahan berkas `.xlsx` atau `.xls` yang memiliki sheet `Job_Description` dan `CV_Dataset`. Sedangkan endpoint `POST /rank/tfidf` melayani pemeringkatan berbasis `TF-IDF` sebagai pembanding non-neural. Setiap pemanggilan endpoint pemeringkatan otomatis menyimpan arsip lengkapnya ke folder `process_ai/logging/` dan mengembalikan nama berkas `log_file` pada respons.

Untuk audit riwayat dan proses training, endpoint `GET /logs` menampilkan daftar sesi pemeringkatan terbaru beserta kandidat peringkat pertamanya, `GET /logs/{filename}` mengambil seluruh isi log termasuk teks hasil ekstraksi CV dan skor per *chunk*, serta `DELETE /logs/{filename}` menghapus file log tertentu. Sementara itu, endpoint `GET /training/feedback`, `POST /training/feedback`, dan `DELETE /training/feedback` mengelola kumpulan data hasil rating HRD, sedangkan `POST /training/start` dan `GET /training/status` memulai serta memantau proses *fine-tuning* model di latar belakang.

## Menjalankan Aplikasi Menggunakan Docker Compose

Cara paling rapi untuk menjalankan seluruh sistem di komputer ini adalah melalui Docker Compose di WSL2 pada masing-masing folder repository. Jalankan `wsl docker compose up -d --build` di folder `aicv-backend/` terlebih dahulu untuk menyalakan `aicv-api` di `127.0.0.1:8000` sekaligus membuat network `aicv-network`, lalu jalankan `wsl docker compose up -d --build` di folder `aicv-frontend/` untuk menyalakan `aicv-frontend` di `127.0.0.1:5173`. Setelah kedua container menyala, pengguna cukup membuka `http://127.0.0.1:5173` di browser untuk memakai antarmuka HRD, dan dapat menghentikan layanan kapan saja dengan `wsl docker compose down` tanpa kehilangan data di `process_ai/data/`, `process_ai/models/`, maupun `process_ai/logging/`.

## Membagikan Akses ke Luar Jaringan dengan Ngrok

Karena konfigurasi Nginx pada container frontend sudah meneruskan seluruh permintaan `/api/` ke container backend di dalam jaringan Docker, proses *tunneling* keluar jaringan lokal menjadi sangat ringkas. Pengguna cukup menjalankan perintah `ngrok http 5173` pada PowerShell Windows, lalu membagikan alamat `https://...ngrok-free.app` yang muncul kepada penguji atau tim HRD di perangkat lain. Siapa pun yang membuka tautan tersebut otomatis terhubung ke frontend dan backend sekaligus tanpa perlu mengubah pengaturan URL API di browser maupun mengurus dua *tunnel* yang berbeda.

Apabila suatu saat pengguna juga ingin mengekspos halaman Swagger `/docs` milik port `8000` secara bersamaan, konfigurasi `ngrok.yml` dapat diisi dua *tunnel* (`5173` dan `8000`) lalu dijalankan dengan `ngrok start --all`. Pada backend sudah diaktifkan pengaturan `AICV_CORS_ORIGINS="*"` sehingga akses lintas domain tetap berjalan lancar.

## Menjalankan Skrip Evaluasi dan Training Offline

Di luar aplikasi web, pengembang atau peneliti tetap dapat menjalankan skrip offline dari direktori `aicv-backend/` menggunakan virtual environment Python `.venv`. Perintah `..\.venv\Scripts\python.exe -m process_ai.training.evaluate` (atau `python -m process_ai.training.evaluate` jika `.venv` berada di dalam `aicv-backend/`) akan mengevaluasi performa model dan mengekspor laporan perbandingan `NDCG` serta pemeriksaan token ke folder `process_ai/data/outputs/`. Perintah `python -m process_ai.training.benchmark` menjalankan pengukuran *latency* ke folder yang sama, dan `python -m process_ai.training.train --source feedback` dapat dipakai apabila ingin melatih model langsung dari terminal.
