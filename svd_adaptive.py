import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import color, data, io, img_as_float
from skimage.metrics import structural_similarity


# 1. Pemuatan citra
def to_gray(img):
    img = img_as_float(img)
    if img.ndim == 3:
        img = color.rgb2gray(img[..., :3])
    return np.clip(img * 255.0, 0, 255)


def load_images(folder=None, max_size=512):
    out = {}
    if folder:
        files = []
        for ext in ("png", "jpg", "jpeg", "bmp", "tif", "tiff"):
            files += glob.glob(os.path.join(folder, f"*.{ext}"))
        for f in sorted(files):
            out[os.path.splitext(os.path.basename(f))[0]] = to_gray(io.imread(f))
    else:
        for name in ("camera", "astronaut", "coffee", "chelsea", "moon", "rocket"):
            out[name] = to_gray(getattr(data, name)())
    for k, v in out.items():
        h, w = v.shape
        s = max(h, w) / max_size
        if s > 1:
            out[k] = ndi.zoom(v, 1 / s, order=1)
    return out


# 2. Block-Based SVD
def pad_to_block(img, b):
    h, w = img.shape
    ph, pw = (-h) % b, (-w) % b
    return np.pad(img, ((0, ph), (0, pw)), mode="edge")


def split_blocks(img, b):
    H, W = img.shape
    return (img.reshape(H // b, b, W // b, b).swapaxes(1, 2).reshape(-1, b, b))


def merge_blocks(blocks, shape, b):
    H, W = shape
    return (blocks.reshape(H // b, W // b, b, b).swapaxes(1, 2).reshape(H, W))


def svd_reconstruct(blocks, ranks):
    # Rekonstruksi tiap blok dengan rank k_i (vektorisasi)
    U, S, Vt = np.linalg.svd(blocks, full_matrices=False)
    idx = np.arange(S.shape[1])[None, :]
    S_k = np.where(idx < ranks[:, None], S, 0.0)
    return np.einsum("nij,nj,njk->nik", U, S_k, Vt)


# 3. Adaptive Rank Selection
def sobel_mag(img):
    gx = ndi.sobel(img, axis=1, mode="reflect")
    gy = ndi.sobel(img, axis=0, mode="reflect")
    return np.hypot(gx, gy)


def block_complexity(img_p, b, w_var=0.5):
    # Skor kompleksitas blok s_i in [0,1]
    blocks = split_blocks(img_p, b)
    var = blocks.var(axis=(1, 2))                       # V_i
    grad = split_blocks(sobel_mag(img_p), b).mean(axis=(1, 2))

    def pct(x):
        r = np.argsort(np.argsort(x)).astype(float)
        return r / max(len(x) - 1, 1)

    return w_var * pct(var) + (1 - w_var) * pct(grad)


def allocate_ranks(score, b, target_mean_rank, k_min=1):
    # k_i = clip(round(k_min + alpha * s_i), k_min, b)
    def mean_k(alpha):
        return np.clip(np.round(k_min + alpha * score), k_min, b).mean()

    lo, hi = 0.0, 4.0 * b
    for _ in range(60):
        mid = (lo + hi) / 2
        if mean_k(mid) < target_mean_rank:
            lo = mid
        else:
            hi = mid
    return np.clip(np.round(k_min + hi * score), k_min, b).astype(int)


def compression_ratio(ranks, b, n_pixels_orig, bits_value=8, bits_coef=8):
    # CR = bit citra asli / bit SVD
    side = np.ceil(np.log2(b)) if np.ndim(ranks) else 0
    bits = np.sum(ranks * (2 * b + 1) * bits_coef) + len(np.atleast_1d(ranks)) * side
    return (n_pixels_orig * bits_value) / bits


# 4. Image sharpening
def unsharp_uniform(img, sigma=1.2, lam=0.8):
    M = img - ndi.gaussian_filter(img, sigma)
    return np.clip(img + lam * M, 0, 255)


def local_activity(img, win=7):
    # Aktivitas lokal dari citra rekonstruksi (tidak butuh side-information)
    mu = ndi.uniform_filter(img, win)
    sd = np.sqrt(np.maximum(ndi.uniform_filter(img ** 2, win) - mu ** 2, 0))
    g = ndi.uniform_filter(sobel_mag(img), win)

    def norm(x):
        lo, hi = np.percentile(x, 5), np.percentile(x, 95)
        return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)

    return 0.5 * norm(sd) + 0.5 * norm(g)


def adaptive_enhance(img, sigma=1.2, lam_max=1.5, lam_min=0.0, win=7, clip_t=25.0):
    # I_enh = I + lambda(x,y) * M
    M = img - ndi.gaussian_filter(img, sigma)
    M = np.clip(M, -clip_t, clip_t)
    A = ndi.gaussian_filter(local_activity(img, win), 1.0)
    lam = lam_min + (lam_max - lam_min) * A
    return np.clip(img + lam * M, 0, 255), lam


# 5. Metrik
def psnr(ref, x, peak=255.0):
    mse = np.mean((ref - x) ** 2)
    return np.inf if mse == 0 else 10 * np.log10(peak ** 2 / mse)


def ssim(ref, x):
    return structural_similarity(ref, x, data_range=255.0)


def epi(ref, x):
    # Korelasi Pearson antara peta tepi (magnitudo Sobel) referensi dan hasil
    e1, e2 = sobel_mag(ref).ravel(), sobel_mag(x).ravel()
    return float(np.corrcoef(e1, e2)[0, 1])


def evaluate(ref, x):
    return dict(PSNR=psnr(ref, x), SSIM=ssim(ref, x), EPI=epi(ref, x))


# 6. Pipeline per citra
def run_image(name, img, b, target_ranks, args, save_dir):
    h, w = img.shape
    img_p = pad_to_block(img, b)
    blocks = split_blocks(img_p, b)
    score = block_complexity(img_p, b, args.w_var)
    rows, artifacts = [], {}

    for tr in target_ranks:
        # (A) rank tetap
        k_fix = np.full(len(blocks), int(tr))
        A = merge_blocks(svd_reconstruct(blocks, k_fix), img_p.shape, b)[:h, :w]
        A = np.clip(A, 0, 255)

        # (B) adaptif, rata-rata rank sama dengan (A)
        k_ad = allocate_ranks(score, b, tr, k_min=args.k_min)
        B = merge_blocks(svd_reconstruct(blocks, k_ad), img_p.shape, b)[:h, :w]
        B = np.clip(B, 0, 255)

        # (C) adaptif + penajaman adaptif
        C, lam = adaptive_enhance(B, args.sigma, args.lam_max, 0.0, args.win, args.clip)

        # (D) rank tetap + unsharp seragam (ablasi)
        D = unsharp_uniform(A, args.sigma, args.lam_uniform)

        # (E) rank tetap + penajaman adaptif (ablasi)
        E, _ = adaptive_enhance(A, args.sigma, args.lam_max, 0.0, args.win, args.clip)

        n = h * w
        cr_fix = compression_ratio(k_fix, b, n)
        cr_ad = compression_ratio(k_ad, b, n)

        for label, rec, cr in [
            ("A. SVD rank tetap", A, cr_fix),
            ("B. SVD adaptif", B, cr_ad),
            ("C. SVD adaptif + penajaman adaptif", C, cr_ad),
            ("D. Rank tetap + unsharp seragam", D, cr_fix),
            ("E. Rank tetap + penajaman adaptif", E, cr_fix),
        ]:
            rows.append(dict(Citra=name, TargetRank=tr, Metode=label,
                             MeanRank=float(k_ad.mean() if label[0] in "BC" else tr),
                             CR=cr, **evaluate(img, rec)))
        artifacts[tr] = dict(A=A, B=B, C=C, D=D, E=E, k_ad=k_ad, lam=lam)

    # Visualisasi (rank tengah)
    tr = target_ranks[len(target_ranks) // 2]
    ar = artifacts[tr]
    fig, ax = plt.subplots(2, 4, figsize=(18, 9))
    items = [("Asli", img), ("A. Rank tetap", ar["A"]), ("B. Adaptif", ar["B"]),
             ("C. Adaptif + penajaman", ar["C"])]
    for a, (t, im) in zip(ax[0], items):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title(t if t == "Asli" else f"{t}\nPSNR={psnr(img, im):.2f}  SSIM={ssim(img, im):.3f}  EPI={epi(img, im):.3f}")
        a.axis("off")
    gh, gw = h_p_blocks = img_p.shape[0] // b, img_p.shape[1] // b
    im1 = ax[1, 0].imshow(ar["k_ad"].reshape(gh, gw), cmap="viridis")
    ax[1, 0].set_title(f"Peta rank adaptif (rata-rata {ar['k_ad'].mean():.2f})"); ax[1, 0].axis("off")
    plt.colorbar(im1, ax=ax[1, 0], fraction=0.046)
    im2 = ax[1, 1].imshow(ar["lam"], cmap="magma")
    ax[1, 1].set_title("Peta penguatan λ(x,y)"); ax[1, 1].axis("off")
    plt.colorbar(im2, ax=ax[1, 1], fraction=0.046)
    for a, t, im in [(ax[1, 2], "|Galat| A", ar["A"]), (ax[1, 3], "|Galat| C", ar["C"])]:
        e = a.imshow(np.abs(img - im), cmap="hot", vmin=0, vmax=60)
        a.set_title(t); a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{name}_visual.png"), dpi=110)
    plt.close()

    # Crop detail (zoom) pada area dengan aktivitas tertinggi
    act = ndi.uniform_filter(sobel_mag(img), 64)
    cy, cx = np.unravel_index(np.argmax(act[32:-32, 32:-32]), act[32:-32, 32:-32].shape)
    cy += 32; cx += 32
    sl = (slice(max(cy - 32, 0), cy + 32), slice(max(cx - 32, 0), cx + 32))
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.5))
    for a, (t, im) in zip(ax, [("Asli", img), ("A. Rank tetap", ar["A"]),
                               ("B. Adaptif", ar["B"]), ("C. Adaptif + penajaman", ar["C"])]):
        a.imshow(im[sl], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        a.set_title(t); a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{name}_zoom.png"), dpi=110)
    plt.close()
    return rows


# 7. Program utama
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default=None, help="folder citra (opsional)")
    p.add_argument("--out", default="hasil")
    p.add_argument("--block", type=int, default=16)
    p.add_argument("--ranks", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--k_min", type=int, default=1)
    p.add_argument("--w_var", type=float, default=0.5, help="bobot variansi vs gradien")
    p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument("--lam_max", type=float, default=0.3)
    p.add_argument("--lam_uniform", type=float, default=0.3)
    p.add_argument("--win", type=int, default=7)
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--max_size", type=int, default=512)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    imgs = load_images(args.images, args.max_size)
    print(f"{len(imgs)} citra dimuat: {list(imgs)}")

    rows = []
    for name, im in imgs.items():
        print("memproses", name)
        rows += run_image(name, im, args.block, args.ranks, args, args.out)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "hasil_lengkap.csv"), index=False)

    summ = (df.groupby(["TargetRank", "Metode"])[["MeanRank", "CR", "PSNR", "SSIM", "EPI"]]
              .mean().round(4))
    summ.to_csv(os.path.join(args.out, "ringkasan_rata2.csv"))
    pd.set_option("display.width", 200)
    print("\n=== Rata-rata seluruh citra ===")
    print(summ.to_string())

    # Sweep lambda (analisis sensitivitas) pada rank tengah
    sweep = []
    tr = args.ranks[len(args.ranks) // 2]
    for name, im in imgs.items():
        h, w = im.shape
        ip = pad_to_block(im, args.block); bl = split_blocks(ip, args.block)
        kk = allocate_ranks(block_complexity(ip, args.block, args.w_var), args.block, tr, args.k_min)
        Bm = np.clip(merge_blocks(svd_reconstruct(bl, kk), ip.shape, args.block)[:h, :w], 0, 255)
        for lm in [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2]:
            Cm, _ = adaptive_enhance(Bm, args.sigma, lm, 0.0, args.win, args.clip)
            Um = unsharp_uniform(Bm, args.sigma, lm)
            sweep.append(dict(Citra=name, Lambda=lm, Tipe="Adaptif", **evaluate(im, Cm)))
            sweep.append(dict(Citra=name, Lambda=lm, Tipe="Seragam", **evaluate(im, Um)))
    sw = pd.DataFrame(sweep).groupby(["Tipe", "Lambda"])[["PSNR", "SSIM", "EPI"]].mean().round(4)
    sw.to_csv(os.path.join(args.out, "sweep_lambda.csv"))
    print(f"\n=== Sweep lambda (rank target {tr}, SVD adaptif sebagai dasar) ===")
    print(sw.to_string())

    # Grafik rate-distortion
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for m, g in df.groupby("Metode"):
        gg = g.groupby("TargetRank")[["CR", "PSNR", "SSIM", "EPI"]].mean().sort_values("CR")
        for a, met in zip(ax, ["PSNR", "SSIM", "EPI"]):
            a.plot(gg["CR"], gg[met], "o-", label=m)
            a.set_xlabel("Rasio kompresi"); a.set_ylabel(met); a.grid(alpha=.3)
    ax[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "grafik_CR_vs_metrik.png"), dpi=120)
    plt.close()
    print(f"\nSemua keluaran tersimpan di folder: {args.out}/")


if __name__ == "__main__":
    main()