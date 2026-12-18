"""Resumable dataset downloader for DAWN and BDD100K (train + val)."""

import argparse
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

DAWN_REPO_URL = "https://github.com/AWOD-Team/awod-dataset2.git"
BDD_VAL_URL = "https://huggingface.co/datasets/Myszz/BDD100k/resolve/main/val.zip"
BDD_TRAIN_URL = "https://huggingface.co/datasets/Myszz/BDD100k/resolve/main/train.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download DAWN and BDD100K datasets.")
    parser.add_argument(
        "--dataset",
        choices=["dawn", "bdd100k-val", "bdd100k-train", "all"],
        required=True,
    )
    parser.add_argument("--data-root", type=str, default="D:/ai-data")
    parser.add_argument("--keep-zips", action="store_true", help="Keep downloaded zip archives after extraction.")
    parser.add_argument("--force", action="store_true", help="Re-download/re-extract even if target exists.")
    return parser.parse_args()


def _download_resumable(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        cmd = [
            curl_bin,
            "-L",
            "-C",
            "-",
            "--retry",
            "5",
            "--retry-delay",
            "3",
            "--fail",
            "-o",
            str(dest),
            url,
        ]
        print(f"Downloading {url} -> {dest}")
        subprocess.run(cmd, check=True)
        return

    print(f"Downloading (urllib) {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as handle:
        shutil.copyfileobj(resp, handle, length=1024 * 1024)


def _extract_zip(zip_path: Path, out_dir: Path) -> None:
    print(f"Extracting {zip_path} -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def download_dawn(data_root: Path, force: bool = False) -> None:
    target = data_root / "dawn"
    if target.exists() and any(target.rglob("*.jpg")) and not force:
        print(f"DAWN already exists at {target}; skipping.")
        return

    tmp_repo = data_root / "_tmp_awod_dataset2"
    if tmp_repo.exists():
        shutil.rmtree(tmp_repo)
    if target.exists() and force:
        shutil.rmtree(target)

    print(f"Sparse-cloning DAWN from {DAWN_REPO_URL}")
    subprocess.run(
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", DAWN_REPO_URL, str(tmp_repo)],
        check=True,
    )
    subprocess.run(["git", "-C", str(tmp_repo), "sparse-checkout", "set", "DAWN"], check=True)
    src_dawn = tmp_repo / "DAWN"
    target.mkdir(parents=True, exist_ok=True)
    for item in src_dawn.iterdir():
        dest_item = target / item.name
        if dest_item.exists():
            shutil.rmtree(dest_item)
        shutil.move(str(item), str(dest_item))
    shutil.rmtree(tmp_repo, ignore_errors=True)
    n_imgs = sum(1 for _ in target.rglob("*.jpg"))
    print(f"DAWN ready at {target} ({n_imgs} .jpg images)")


def download_bdd_split(
    data_root: Path,
    split: str,
    url: str,
    keep_zips: bool = False,
    force: bool = False,
) -> None:
    bdd_dir = data_root / "bdd100k"
    marker = bdd_dir / split / "annotations" / f"bdd100k_labels_images_{split}.json"
    if marker.exists() and not force:
        n_imgs = sum(1 for _ in (bdd_dir / split / "images").glob("*.jpg"))
        print(f"BDD100K {split} already exists at {bdd_dir / split} ({n_imgs} images); skipping.")
        return

    zip_path = bdd_dir / "_downloads" / f"{split}.zip"
    _download_resumable(url, zip_path)
    _extract_zip(zip_path, bdd_dir)
    if not keep_zips and zip_path.exists():
        zip_path.unlink()
    n_imgs = sum(1 for _ in (bdd_dir / split / "images").glob("*.jpg"))
    print(f"BDD100K {split} ready at {bdd_dir / split} ({n_imgs} .jpg images, labels={marker.exists()})")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("dawn", "all"):
        download_dawn(data_root, force=args.force)
    if args.dataset in ("bdd100k-val", "all"):
        download_bdd_split(data_root, "val", BDD_VAL_URL, keep_zips=args.keep_zips, force=args.force)
    if args.dataset in ("bdd100k-train", "all"):
        download_bdd_split(data_root, "train", BDD_TRAIN_URL, keep_zips=args.keep_zips, force=args.force)


if __name__ == "__main__":
    main()
