"""Download and SHA-256 check the official OpenAI ViT-L/14 archive."""
import concurrent.futures as cf
from pathlib import Path
import argparse, hashlib, subprocess

URL = "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt"
SHA = URL.split("/")[-2]
SIZE = 932768134
CHUNK = 8 * 1024 * 1024


def download(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "ViT-L-14.pt"
    if out.exists():
        if hashlib.sha256(out.read_bytes()).hexdigest() == SHA:
            return out
        raise ValueError("Existing archive failed SHA-256 check")

    def fetch(i):
        lo = i * CHUNK
        hi = min(SIZE, lo + CHUNK) - 1
        dest = folder / f"ViT-L-14.part{i}"
        if dest.exists() and dest.stat().st_size == hi - lo + 1:
            return dest
        tmp = dest.with_suffix(f".tmp{i}")
        for retry in range(4):
            p = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "200",
                    "--connect-timeout",
                    "20",
                    "--range",
                    f"{lo}-{hi}",
                    "--max-filesize",
                    str(hi - lo + 1),
                    "-o",
                    str(tmp),
                    "-D",
                    "-",
                    URL + f"?part={i}&r={retry}",
                ],
                capture_output=True,
            )
            if (
                not p.returncode
                and f"content-range: bytes {lo}-{hi}/{SIZE}" in p.stdout.decode().lower()
                and tmp.stat().st_size == hi - lo + 1
            ):
                tmp.replace(dest)
                return dest
        raise IOError(f"Failed range {lo}-{hi}")

    parts = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(fetch, range((SIZE + CHUNK - 1) // CHUNK)):
            parts.append(part)
            print(len(parts), part.name, flush=True)
    sha = hashlib.sha256()
    with out.with_suffix(".partial").open("wb") as f:
        for part in parts:
            b = part.read_bytes()
            sha.update(b)
            f.write(b)
    if sha.hexdigest() != SHA:
        raise ValueError("Invalid weight digest")
    out.with_suffix(".partial").replace(out)
    for part in parts:
        part.unlink()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    print(download(args.folder, args.workers))
