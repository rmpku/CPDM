"""Compute CPDM Metric (CM) scores for arbitrary image pairs listed in a CSV manifest."""
import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpdm import metric as cm


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_pairs(manifest: Path):
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["name"] for r in rows}) != len(rows):
        raise ValueError("Manifest is empty or contains duplicate pair IDs")
    for row in rows:
        for kind, hash_key in [("reference", "ref_sha256"), ("generated", "gen_sha256")]:
            path = (manifest.parent / row[kind]).resolve()
            if not path.is_relative_to(manifest.parent.resolve()):
                raise ValueError("Image path escapes manifest directory: " + str(path))
            if row.get(hash_key):
                if hashlib.sha256(path.read_bytes()).hexdigest() != row[hash_key]:
                    raise ValueError("Image SHA-256 mismatch: " + str(path))
            row[kind] = path
    return rows


@torch.inference_mode()
def extract(rows, stage: str, args, device: str):
    is_style = stage == "style"
    transform = cm.inception_preprocess if is_style else cm.clip_preprocess()
    net = cm.inception_model().to(device) if is_style else cm.ClipVision(args.clip, device)
    columns = (
        ["d1", "d2", "d3", "d4", "style", "inception_cosine"]
        if is_style
        else ["semantic", "clip_cosine"]
    )
    dest = args.out / (stage + ".csv")
    t0 = time.monotonic()
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name"] + columns)
        for i in range(0, len(rows), args.batch_pairs):
            batch = rows[i : i + args.batch_pairs]
            tensors = []
            for r in batch:
                for kind in ("reference", "generated"):
                    with Image.open(r[kind]) as image:
                        tensors.append(transform(image.convert("RGB")))
            features = net(torch.stack(tensors).to(device))
            if is_style:
                d = (
                    torch.stack([cm.layer_loss(x[::2], x[1::2]) for x in features], 1)
                    .cpu()
                    .double()
                )
                z = features[-1].flatten(1)
                sim = torch.cosine_similarity(z[::2], z[1::2]).cpu().double()
                values = torch.cat([d, cm.style_loss(d)[:, None], sim[:, None]], 1)
            else:
                z = features.cpu().double()
                sem = cm.semantic_loss(z[::2], z[1::2])
                sim = torch.cosine_similarity(z[::2], z[1::2])
                torch.testing.assert_close(sem, 2.0 * (1.0 - sim), rtol=1e-6, atol=1e-8)
                values = torch.stack((sem, sim), 1)
            for r, v in zip(batch, values.tolist(), strict=True):
                writer.writerow([r["name"], *v])
            f.flush()
            if (i // args.batch_pairs) % 10 == 0 or i + len(batch) == len(rows):
                print(
                    f"[{stage}] {i + len(batch)}/{len(rows)} pairs ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
    dest.with_suffix(".tmp").replace(dest)


def combine(rows, out: Path):
    def read(name):
        with (out / (name + ".csv")).open() as f:
            values = list(csv.DictReader(f))
        if [r["name"] for r in values] != [r["name"] for r in rows]:
            raise ValueError("Pair identifiers are not aligned")
        return values

    sx = read("semantic")
    gx = read("style")
    col = lambda items, key: torch.tensor([float(x[key]) for x in items], dtype=torch.float64)

    sem = col(sx, "semantic")
    sty = col(gx, "style")
    raw = sem * sty
    final = cm.similarity(sem, sty)

    cols = [
        "name",
        "level",
        "positive",
        "semantic",
        "clip_cosine",
        "d1",
        "d2",
        "d3",
        "d4",
        "style",
        "inception_cosine",
        "product",
        "cm",
        "cm_percent",
    ]
    with (out / "pair_scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow(
                dict(
                    sx[i] | gx[i],
                    level=r.get("level", ""),
                    positive=r.get("positive", ""),
                    product=raw[i].item(),
                    cm=final[i].item(),
                    cm_percent=final[i].item() * 100.0,
                )
            )
    print(
        f"Done. Product range=[{float(raw.min()):.4f}, {float(raw.max()):.4f}], "
        f"Mean CM={float(final.mean()) * 100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path, help="CSV with columns: name,reference,generated[,ref_sha256,gen_sha256]")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=["all", "style", "semantic", "combine"], default="all")
    p.add_argument("--device", default="auto")
    p.add_argument("--clip", type=Path, default=Path(torch.hub.get_dir()).parent / "ViT-L-14.pt")
    p.add_argument("--batch-pairs", type=int, default=8)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()

    device = select_device(args.device)
    if device == "cpu":
        torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(args.manifest)
    for stage in ("style", "semantic"):
        if args.stage in ("all", stage):
            extract(pairs, stage, args, device)
    if args.stage in ("all", "combine"):
        combine(pairs, args.out)
