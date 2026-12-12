# Makalah-PCD-13523081

## Deskripsi

Program ini mengimplementasikan kompresi citra menggunakan *Block-Based Singular Value Decomposition* (SVD) dengan pendekatan *Adaptive Rank Selection*. Metode ini membagi citra menjadi blok-blok berukuran tertentu, kemudian menentukan rank berdasarkan kompleksitas setiap blok yang dihitung dari variansi dan kekuatan tepi menggunakan operator Sobel. Dengan demikian, blok yang memiliki lebih banyak detail dapat memperoleh rank lebih tinggi, sedangkan blok yang relatif homogen menggunakan rank lebih rendah.

Program ini juga menyediakan penajaman citra secara adaptif dan seragam sebagai metode pembanding. Hasil rekonstruksi dievaluasi menggunakan PSNR, SSIM, EPI, dan rasio kompresi (CR). Program menghasilkan visualisasi citra, peta rank, peta penguatan, grafik perbandingan, serta file CSV berisi hasil pengujian dan analisis sensitivitas parameter lambda.

## Cara Menjalankan

1. Clone repository ini:

```bash
git clone https://github.com/JethroJNS/adaptive-rank-block-svd.git
```

2. Navigasi ke direktori repositori:

```bash
cd Makalah-PCD-13523081
```

3. Instal dependensi yang diperlukan:

```bash
pip install numpy pandas scipy matplotlib scikit-image
```

4. Jalankan program:

```bash
python main.py
```

Secara default, program menggunakan enam citra dari pustaka `scikit-image` dengan ukuran maksimum 512 piksel dan ukuran blok 16 × 16. Hasil pengujian akan disimpan dalam folder `hasil`.

Untuk menggunakan citra sendiri, jalankan program dengan argumen berikut:

```bash
python main.py --images nama_folder
```

Beberapa parameter yang dapat diatur melalui command line:

- `--block`: ukuran blok citra (default: 16).
- `--ranks`: target rata-rata rank (default: 2 3 4).
- `--k_min`: rank minimum (default: 1).
- `--w_var`: bobot variansi dalam perhitungan kompleksitas (default: 0.5).
- `--lam_max`: penguatan maksimum penajaman adaptif (default: 0.3).
- `--out`: direktori penyimpanan hasil (default: hasil).