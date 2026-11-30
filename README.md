# AI Face Scanner

Proyek mata kuliah Deep Learning, kelas LE01, Bina Nusantara University, semester ganjil 2026/2027.

Sistem yang direncanakan mengenali bentuk wajah, warna kulit, warna rambut, dan kacamata dari satu foto, lalu memberi rekomendasi gaya rambut, warna rambut, dan bingkai kacamata. Repository ini berisi **eksperimen awal Modul A: klasifikasi bentuk wajah** ke lima kelas (Heart, Oblong, Oval, Round, Square).

**Anggota:** Cherysh Amanda Ovelia, Joquin Marvel Ang, Klaus Anson, Wayne Casey

## Struktur

```
notebooks/
  01_data_preparation.ipynb    pemeriksaan data, duplikat, split, praproses
  02_baseline_e1.ipynb         baseline E0 dan eksperimen E1
  03_experiments_e2_e4.ipynb   eksperimen E2, E3, E4
data/processed/                daftar file train, validasi, test (CSV)
results/                       metrik, tabel, dan grafik
requirements.txt
```

Dataset, bobot model, dan foto wajah tidak disertakan. Output foto pada notebook 01 dihapus; jalankan notebook untuk menampilkannya kembali.

## Dataset

[Face Shape Dataset (Kaggle)](https://www.kaggle.com/datasets/niten19/face-shape-dataset): 5.000 gambar, 800 train dan 200 test per kelas. Sebanyak 43 gambar train dikeluarkan karena rusak atau kembar (`results/excluded.csv`).

| Split | Jumlah |
|---|---|
| Train | 3.363 |
| Validasi | 594 |
| Test (belum dipakai) | 1.000 |

Unduh dataset dan ekstrak sehingga susunannya menjadi:

```
data/raw/FaceShape Dataset/
  training_set/Heart, Oblong, Oval, Round, Square
  testing_set/Heart, Oblong, Oval, Round, Square
```

## Cara menjalankan

Dijalankan dengan Python 3.12 dan GPU NVIDIA RTX 4050 Laptop 6 GB, di Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Tanpa GPU NVIDIA, ganti `cu124` menjadi `cpu` (training jauh lebih lambat).

Buka notebook di VS Code atau Jupyter, pilih kernel `.venv`, lalu jalankan berurutan: **01, 02, 03**. Notebook 03 mengunduh bobot ResNet-50 ImageNet (sekitar 98 MB) dan membaca hasil E0 dan E1 dari notebook 02.

## Eksperimen dan hasil validasi

Semua skenario memakai split yang sama, seed 42, Adam, batch size 32, dan 10 epoch. Setiap skenario mengubah satu variabel terhadap pembandingnya.

| ID | Yang diubah | Pembanding | Akurasi | Macro-F1 | Waktu | Parameter |
|---|---|---|---|---|---|---|
| E0 | Baseline: CNN A0, lr 1e-3, tanpa augmentasi | - | 36,70% | 0,330 | 82 detik | 390.181 |
| E1 | Ditambah augmentasi | E0 | 35,19% | 0,303 | 149 detik | 390.181 |
| E2 | Learning rate 1e-4 | E0 | 39,73% | 0,394 | 83 detik | 390.181 |
| E3 | ResNet-50 dari nol | E2 | 31,65% | 0,297 | 283 detik | 23.518.277 |
| **E4** | **Bobot awal ImageNet, fine-tuning penuh** | E3 | **81,65%** | **0,817** | 289 detik | 23.518.277 |

E0 sampai E2 underfitting. E4 terbaik, tetapi overfitting (akurasi train 100%).

![Kurva E0 dan E1](results/curves.png)
![Kurva E2 sampai E4](results/curves_e2_e4.png)

## Keterbatasan

- Hasil dari satu seed dan data validasi; data test belum dipakai.
- Menurut deskripsi Kaggle, dataset hanya berisi selebritas perempuan.
- Orang yang sama mungkin muncul di lebih dari satu split.
- Belum diperiksa dengan Grad-CAM apakah model melihat kontur wajah.

## Penggunaan AI

Claude (Claude Code) dipakai untuk membantu membuat dan menjalankan kode, menyusun grafik dan analisis awal, serta menulis dokumentasi ini. Rincian ada pada AI Usage Log di laporan.
