"""Stream all 4,000 official D-Rep Test pairs directly from test_pairs.tar and extract CM features."""
import argparse
import csv
import hashlib
import io
import os
import sys
import tarfile
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpdm import metric as cm


def iter_tar_pairs(tar_path: Path, labels: dict[str, int]):
    """Yield (name, level, ref_name, ref_bytes, gen_name, gen_bytes) sequentially from tar."""
    seen = set()
    current_key = None
    pair = {}
    with tarfile.open(tar_path, "r") as tf:
        for member in tf:
            if not member.isfile():
                continue
            p = Path(member.name)
            key = p.parent.name
            if key not in labels:
                continue
            if key in seen:
                raise ValueError(f"Duplicate pair in tar: {key}")
            if current_key is None:
                current_key = key
                pair = {}
            elif current_key != key:
                raise ValueError(f"Incomplete pair before switching: {current_key} -> {key}")
            f = tf.extractfile(member)
            assert f is not None
            data = f.read()
            kind = "generated" if p.name.startswith("DIFF_") else "reference"
            if kind in pair:
                raise ValueError(f"Duplicate {kind} for {key}")
            pair[kind] = (p.name, data)
            if len(pair) == 2:
                seen.add(key)
                yield (
                    key,
                    labels[key],
                    pair["reference"][0],
                    pair["reference"][1],
                    pair["generated"][0],
                    pair["generated"][1],
                )
                current_key = None
                pair = {}
    if current_key is not None:
        raise ValueError(f"Trailing incomplete pair: {current_key}")
    if len(seen) != len(labels):
        raise ValueError(f"Expected {len(labels)} pairs, found {len(seen)}")


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@torch.inference_mode()
def run(args):
    if args.torch_home:
        os.environ["TORCH_HOME"] = str(args.torch_home)
    device = select_device(args.device)
    if device == "cpu":
        torch.set_num_threads(args.threads)
    print(f"Using device={device}, batch_pairs={args.batch_pairs}", flush=True)

    with args.labels.open() as f:
        labels = {r["Name"]: int(r["Level"]) for r in csv.DictReader(f) if r["Separate"] == "Test"}
    assert len(labels) == 4000, f"Expected 4000 Test labels, got {len(labels)}"

    args.out.mkdir(parents=True, exist_ok=True)
    scores_path = args.out / "pair_scores_4000.csv"
    manifest_path = args.out / "manifest_4000.csv"

    # Load models
    t0 = time.monotonic()
    incep_net = cm.inception_model().to(device)
    clip_net = cm.ClipVision(args.clip, device=device)
    clip_tf = cm.clip_preprocess()
    print(f"Loaded InceptionV3 + CLIP ViT-L/14 in {time.monotonic() - t0:.2f}s", flush=True)

    score_cols = [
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
    manifest_cols = ["name", "level", "positive", "reference", "ref_sha256", "generated", "gen_sha256"]

    batch = []
    processed = 0
    t_start = time.monotonic()

    tmp_scores = scores_path.with_suffix(".tmp")
    tmp_manifest = manifest_path.with_suffix(".tmp")

    def flush_batch(batch_items, w_scores, w_manifest):
        nonlocal processed
        if not batch_items:
            return
        incep_tensors = []
        clip_tensors = []
        meta = []
        for key, lvl, ref_name, ref_bytes, gen_name, gen_bytes in batch_items:
            ref_sha = hashlib.sha256(ref_bytes).hexdigest()
            gen_sha = hashlib.sha256(gen_bytes).hexdigest()
            meta.append((key, lvl, int(lvl >= 4), ref_name, ref_sha, gen_name, gen_sha))
            for raw_bytes in (ref_bytes, gen_bytes):
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    rgb = im.convert("RGB")
                    incep_tensors.append(cm.inception_preprocess(rgb))
                    clip_tensors.append(clip_tf(rgb))

        # Inception forward
        x_in = torch.stack(incep_tensors).to(device)
        feats = incep_net(x_in)
        d = torch.stack([cm.layer_loss(f[::2], f[1::2]) for f in feats], 1).cpu().double()
        z_in = feats[-1].flatten(1)
        incep_cos = torch.cosine_similarity(z_in[::2], z_in[1::2]).cpu().double()
        sty = cm.style_loss(d)

        # CLIP forward
        x_cl = torch.stack(clip_tensors).to(device)
        z_cl = clip_net(x_cl).cpu().double()
        sem = cm.semantic_loss(z_cl[::2], z_cl[1::2])
        clip_cos = torch.cosine_similarity(z_cl[::2], z_cl[1::2])

        prod = sem * sty
        cm_val = cm.similarity(sem, sty)

        for i, (key, lvl, pos, ref_name, ref_sha, gen_name, gen_sha) in enumerate(meta):
            w_manifest.writerow([key, lvl, pos, f"{key}/{ref_name}", ref_sha, f"{key}/{gen_name}", gen_sha])
            w_scores.writerow([
                key,
                lvl,
                pos,
                sem[i].item(),
                clip_cos[i].item(),
                d[i, 0].item(),
                d[i, 1].item(),
                d[i, 2].item(),
                d[i, 3].item(),
                sty[i].item(),
                incep_cos[i].item(),
                prod[i].item(),
                cm_val[i].item(),
                cm_val[i].item() * 100.0,
            ])

        processed += len(batch_items)

    with tmp_scores.open("w", newline="") as fs, tmp_manifest.open("w", newline="") as fm:
        w_scores = csv.writer(fs)
        w_manifest = csv.writer(fm)
        w_scores.writerow(score_cols)
        w_manifest.writerow(manifest_cols)

        for item in iter_tar_pairs(args.tar, labels):
            batch.append(item)
            if len(batch) >= args.batch_pairs:
                flush_batch(batch, w_scores, w_manifest)
                batch.clear()
                if processed % (args.batch_pairs * 20) == 0 or processed == 4000:
                    fs.flush()
                    fm.flush()
                    elapsed = time.monotonic() - t_start
                    rate = processed / elapsed
                    eta = (4000 - processed) / rate if rate > 0 else 0
                    print(
                        f"Processed {processed}/4000 pairs in {elapsed:.1f}s "
                        f"({rate:.2f} pairs/s, ETA {eta:.0f}s)",
                        flush=True,
                    )
        if batch:
            flush_batch(batch, w_scores, w_manifest)
            batch.clear()

    tmp_scores.replace(scores_path)
    tmp_manifest.replace(manifest_path)

    total_time = time.monotonic() - t_start
    timing_path = args.out / "timing.json"
    timing_path.write_text(
        f'{{"pairs": {processed}, "device": "{device}", "total_seconds": {total_time:.3f}, '
        f'"ms_per_pair": {total_time * 1000.0 / processed:.3f}}}\n'
    )
    print(f"Done! {processed} pairs in {total_time:.2f}s ({total_time * 1000.0 / processed:.2f} ms/pair)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tar", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-pairs", type=int, default=16)
    p.add_argument("--threads", type=int, default=8)
    run(p.parse_args())
