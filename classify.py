"""One-command classify + name pipeline for TEST_ROOT / TEST_LARGE_ROOT.

Runs the three stages in order:

    1. bioclip_predict  BioCLIP2 species  -> bioclip2_predictions.csv   (GPU)
    2. scene_predict    SigLIP2 scenes    -> siglip2_scenes.csv         (GPU)
    3. bioclip_rename   filenames + tags  -> rename_plan.csv, renames   (CPU)

Each stage is also runnable on its own (python -m classification.<stage>)
— this just chains them. Predict and name stay separate so you can re-tune
the naming threshold and re-run stage 3 without paying for GPU inference
again.

    uv run python -m classification.classify           # dry run (plan only)
    uv run python -m classification.classify --apply   # rename + embed tags
    uv run python -m classification.classify --large   # use TEST_LARGE_ROOT
"""

import argparse

from . import bioclip_predict, bioclip_rename, scene_predict
from .config import NAME_THRESHOLD


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full classify + name pipeline."
    )
    parser.add_argument("--large", action="store_true",
                        help="use TEST_LARGE_ROOT")
    parser.add_argument("--archive", action="store_true",
                        help="whole nested DATASET_CLONE, renamed in place")
    parser.add_argument("--threshold", type=float, default=NAME_THRESHOLD)
    parser.add_argument("--apply", action="store_true",
                        help="rename + embed tags")
    args = parser.parse_args()
    large, archive = args.large, args.archive

    print("== 1/3 BioCLIP2 predict ==")
    bioclip_predict.run(large=large, archive=archive)
    print("\n== 2/3 SigLIP2 scenes ==")
    scene_predict.run(large=large, bioclip_threshold=args.threshold,
                      archive=archive)
    print("\n== 3/3 rename + tag ==")
    bioclip_rename.run(threshold=args.threshold, apply=args.apply,
                       large=large, archive=archive)


if __name__ == "__main__":
    main()
