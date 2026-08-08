"""SigLIP 2 zero-shot scene labels for images BioCLIP2 left as 'unknown'.

Runs after bioclip_predict. Takes every file whose top BioCLIP score is below
--bioclip-threshold (i.e. no confident animal/plant) and scores it against the
scene vocabulary in scene_labels.txt. Writes:

    OUTPUT_DIR/classification/siglip2_scenes.csv
        file_name, scene, scene_score, decision   (decision: scene | review)

bioclip_rename reads this file: 'scene' rows get a scene name/keywords,
'review' rows (nothing cleared the review threshold) are quarantined for
a human.

--all scores EVERY image instead (including _review/, excluding
_monochrome/) and additionally writes every label clearing
MULTILABEL_THRESHOLD to

    OUTPUT_DIR/classification/siglip2_labels.csv
        file_name, label, score           (long format, several rows/file)

which retag_labels turns into searchable keywords on all files — species
files included. The argmax CSV is still written in --all mode, covering
everything, which is harmless to the rename cascade (it only consults
below-threshold rows).

Both CSVs append incrementally and resume on re-run (keyed on the argmax
CSV), so a killed job picks up where it died — resubmit to resume.

BioCLIP2 knows the tree of life but nothing about sunsets, fields, or benches,
so a scene image gets forced into a junk low-confidence taxon — this pass is
what turns those into useful, searchable tags.
"""

import argparse
import csv
import os
import time
from pathlib import Path

import polars as pl
import torch

from .config import NAME_THRESHOLD, image_paths, resolve_target
from .profiling import Meter

MODEL_ID = os.getenv("SCENE_MODEL", "google/siglip2-so400m-patch14-384")
SCENE_THRESHOLD = float(os.getenv("SCENE_THRESHOLD", "0.10"))
MULTILABEL_THRESHOLD = float(os.getenv("MULTILABEL_THRESHOLD", "0.10"))
# SigLIP2 was trained on this template; bare phrases score much lower.
PROMPT_TEMPLATE = "This is a photo of {}."
BATCH_SIZE = 16
LABELS_PATH = Path(__file__).resolve().parent / "scene_labels.txt"


def _load_labels() -> tuple[list[str], list[str]]:
    slugs, prompts = [], []
    for line in LABELS_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        slug, prompt = line.split("=", 1)
        slugs.append(slug.strip())
        prompts.append(prompt.strip())
    return slugs, prompts


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SigLIP2 scene labels for BioCLIP-unknown images."
    )
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--archive", action="store_true")
    parser.add_argument(
        "--all",
        dest="all_files",
        action="store_true",
        help=(
            "Score every image (not just BioCLIP-unknowns) and write the "
            "multi-label CSV for retag_labels."
        ),
    )
    parser.add_argument(
        "--bioclip-threshold",
        type=float,
        default=NAME_THRESHOLD,
        help=(
            "Files with a BioCLIP top score below this are treated "
            "as scenes."
        ),
    )
    parser.add_argument(
        "--scene-threshold",
        type=float,
        default=SCENE_THRESHOLD,
        help="Below this SigLIP score a file is sent to review, not tagged.",
    )
    parser.add_argument(
        "--multilabel-threshold",
        type=float,
        default=MULTILABEL_THRESHOLD,
        help="Labels scoring at least this go to siglip2_labels.csv (--all).",
    )
    return parser.parse_args()


def _unknown_files(predictions_csv: Path, threshold: float) -> list[str]:
    """Full file paths (as stored by predict) whose top score is below
    cutoff."""
    top = (
        pl.read_csv(predictions_csv)
        .sort("score", descending=True)
        .group_by("file_name", maintain_order=True)
        .first()
        .filter(pl.col("score") < threshold)
    )
    return [str(n) for n in top["file_name"].to_list()]


def _done_files(out_csv: Path) -> set[str]:
    if not out_csv.exists() or not out_csv.stat().st_size:
        return set()
    try:
        return set(
            pl.read_csv(out_csv, columns=["file_name"])
            .get_column("file_name")
            .to_list()
        )
    except Exception:
        return set()


def _pooled(features):
    """get_*_features returns a tensor or an output object by version."""
    return features if torch.is_tensor(features) else features.pooler_output


def _text_embeds(model, processor, prompts: list[str], device: str):
    """Normalized text embeddings, computed once instead of per batch."""
    texts = [PROMPT_TEMPLATE.format(p) for p in prompts]
    inputs = processor(
        text=texts, padding="max_length", max_length=64, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        emb = _pooled(model.get_text_features(**inputs))
    return emb / emb.norm(p=2, dim=-1, keepdim=True)


def _batch_probs(model, processor, images, txt, device, check_inputs=None):
    """Sigmoid label probabilities for a batch of images.

    Mirrors SiglipModel.forward: normalized image/text embeddings,
    logit_scale.exp() * sim + logit_bias. check_inputs (first batch only)
    re-runs the full forward pass and asserts the manual path matches, so
    a transformers version drift fails loudly instead of skewing scores.
    """
    inputs = processor(images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        img = _pooled(model.get_image_features(**inputs))
        img = img / img.norm(p=2, dim=-1, keepdim=True)
        logits = (
            img @ txt.t() * model.logit_scale.exp() + model.logit_bias
        )
        probs = logits.sigmoid()
        if check_inputs is not None:
            ref = model(**check_inputs).logits_per_image.sigmoid()
            if not torch.allclose(probs, ref, atol=1e-4):
                raise RuntimeError(
                    "precomputed-text scores diverge from model forward — "
                    "check transformers version"
                )
    return probs


def run(
    large: bool = False,
    bioclip_threshold: float = NAME_THRESHOLD,
    scene_threshold: float = SCENE_THRESHOLD,
    multilabel_threshold: float = MULTILABEL_THRESHOLD,
    archive: bool = False,
    all_files: bool = False,
) -> None:
    root, out_dir, recursive, label = resolve_target(
        large=large, archive=archive
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if all_files:
        paths = image_paths(root, recursive=recursive, include_review=True)
    else:
        predictions_csv = out_dir / "bioclip2_predictions.csv"
        if not predictions_csv.exists():
            raise FileNotFoundError(
                f"Run bioclip_predict first: {predictions_csv} missing."
            )
        names = _unknown_files(predictions_csv, bioclip_threshold)
        paths = [Path(n) for n in names if Path(n).is_file()]

    slugs, prompts = _load_labels()
    out_csv = out_dir / "siglip2_scenes.csv"
    labels_csv = out_dir / "siglip2_labels.csv"
    done = _done_files(out_csv)
    todo = [p for p in paths if str(p) not in done]
    mode = "all files" if all_files else "unknown files"
    print(f"{label}={root}")
    print(
        f"{mode}: {len(paths)} (done {len(done)}, todo {len(todo)}) | "
        f"labels: {len(slugs)}"
    )
    print(f"scene-threshold={scene_threshold} model={MODEL_ID}")
    if all_files:
        print(f"multilabel-threshold={multilabel_threshold} -> {labels_csv}")

    if not todo:
        if not out_csv.exists():
            pl.DataFrame(
                schema=["file_name", "scene", "scene_score", "decision"]
            ).write_csv(out_csv)
        print("Nothing to score.")
        return

    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    txt = _text_embeds(model, processor, prompts, device)

    # append incrementally so progress survives a crash; resume keys on
    # the argmax CSV (exactly one row per scored file)
    new_scenes = not out_csv.exists() or not out_csv.stat().st_size
    scenes_f = open(out_csv, "a", newline="")
    scenes_w = csv.writer(scenes_f)
    if new_scenes:
        scenes_w.writerow(["file_name", "scene", "scene_score", "decision"])
    labels_f = labels_w = None
    if all_files:
        new_labels = not labels_csv.exists() or not labels_csv.stat().st_size
        labels_f = open(labels_csv, "a", newline="")
        labels_w = csv.writer(labels_f)
        if new_labels:
            labels_w.writerow(["file_name", "label", "score"])

    meter = Meter("scene_predict")
    n_scene = n_rows = 0
    t0 = time.perf_counter()
    with meter.stage("siglip", n_items=len(todo)):
        for i in range(0, len(todo), BATCH_SIZE):
            chunk = todo[i : i + BATCH_SIZE]
            images, kept = [], []
            for p in chunk:
                try:
                    images.append(Image.open(p).convert("RGB"))
                    kept.append(p)
                except OSError as exc:
                    print(f"  unreadable, skipped: {p} ({exc})")
            if not kept:
                continue
            check = None
            if i == 0:
                check = processor(
                    text=[PROMPT_TEMPLATE.format(p) for p in prompts],
                    images=images,
                    padding="max_length",
                    max_length=64,
                    return_tensors="pt",
                ).to(device)
            probs = _batch_probs(
                model, processor, images, txt, device, check_inputs=check
            )
            for path, row in zip(kept, probs):
                j = int(row.argmax())
                score = float(row[j])
                decision = "scene" if score >= scene_threshold else "review"
                n_scene += decision == "scene"
                n_rows += 1
                scenes_w.writerow(
                    [str(path), slugs[j], round(score, 4), decision]
                )
                if labels_w is not None:
                    for k, s in enumerate(row.tolist()):
                        if s >= multilabel_threshold:
                            labels_w.writerow(
                                [str(path), slugs[k], round(s, 4)]
                            )
            scenes_f.flush()
            if labels_f is not None:
                labels_f.flush()
            print(f"  {min(i + BATCH_SIZE, len(todo))}/{len(todo)}")

    scenes_f.close()
    if labels_f is not None:
        labels_f.close()
    meter.report(out_dir)
    print(
        f"scenes={n_scene} review={n_rows - n_scene} "
        f"in {time.perf_counter() - t0:.1f}s -> {out_csv}"
    )


def main() -> None:
    args = _parse_args()
    run(
        large=args.large,
        bioclip_threshold=args.bioclip_threshold,
        scene_threshold=args.scene_threshold,
        multilabel_threshold=args.multilabel_threshold,
        archive=args.archive,
        all_files=args.all_files,
    )


if __name__ == "__main__":
    main()
