import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(dotenv_path=REPO_ROOT / ".env")

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

# archive has some truncated JPEGs — load what's there instead of raising
from PIL import Image, ImageFile  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True

# a handful of scanned posters/panoramas exceed PIL's ~89MP decompression-bomb
# ceiling; the archive is a trusted source, so lift the cap instead of warning
Image.MAX_IMAGE_PIXELS = None


def resolve_env_path(value: str) -> Path:
    path = Path(os.path.expandvars(value)).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


# optional at import so --archive runs don't need the test dirs set;
# require_test_root() raises when a test-mode run actually needs one
_test_root = os.getenv("TEST_ROOT")
TEST_ROOT = resolve_env_path(_test_root) if _test_root else None
_test_large_root = os.getenv("TEST_LARGE_ROOT")
TEST_LARGE_ROOT = (
    resolve_env_path(_test_large_root) if _test_large_root else None
)
DATASET_CLONE = (
    resolve_env_path(os.environ["DATASET_CLONE"])
    if os.getenv("DATASET_CLONE")
    else None
)
DATASET_ROOT = (
    resolve_env_path(os.environ["DATASET_ROOT"])
    if os.getenv("DATASET_ROOT")
    else None
)
DATASET_DEMO = (
    resolve_env_path(os.environ["DATASET_DEMO"])
    if os.getenv("DATASET_DEMO")
    else None
)
OUTPUT_DIR = resolve_env_path(os.getenv("OUTPUT_DIR", "data"))
CLASSIFICATION_DIR = OUTPUT_DIR / "classification"
NAME_THRESHOLD = float(os.getenv("BIOCLIP_NAME_THRESHOLD", "0.20"))

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".gif", ".webp", ".heic", ".nef",
}
# never rename/predict inside these (outputs, not source images)
SPECIAL_DIRS = {"_monochrome", "_review"}


def classification_dir(*, large: bool = False) -> Path:
    if large:
        return CLASSIFICATION_DIR / "large"
    return CLASSIFICATION_DIR


def require_test_root(*, large: bool = False) -> Path:
    if large:
        if TEST_LARGE_ROOT is None:
            raise FileNotFoundError(
                "TEST_LARGE_ROOT not set in .env"
            )
        root = TEST_LARGE_ROOT
        label = "TEST_LARGE_ROOT"
    else:
        if TEST_ROOT is None:
            raise FileNotFoundError(
                "TEST_ROOT not set in .env (see .env.example)"
            )
        root = TEST_ROOT
        label = "TEST_ROOT"
    if not root.exists():
        raise FileNotFoundError(f"{label} not found: {root}")
    return root


def require_demo_roots(require_exists: bool = True) -> tuple[Path, Path]:
    """(DATASET_ROOT, DATASET_DEMO) for make_demo, validated.
    require_exists=False lets a dry run plan without the mounts."""
    if DATASET_ROOT is None:
        raise FileNotFoundError("DATASET_ROOT not set in .env")
    if require_exists and not DATASET_ROOT.exists():
        raise FileNotFoundError(f"DATASET_ROOT not found: {DATASET_ROOT}")
    if DATASET_DEMO is None:
        raise FileNotFoundError("DATASET_DEMO not set in .env")
    for root in (DATASET_ROOT, DATASET_CLONE):
        if root and DATASET_DEMO.is_relative_to(root):
            raise ValueError(f"DATASET_DEMO must not live inside {root}")
    return DATASET_ROOT, DATASET_DEMO


def require_archive_root() -> Path:
    if DATASET_CLONE is None:
        raise FileNotFoundError("DATASET_CLONE not set in .env")
    if not DATASET_CLONE.exists():
        raise FileNotFoundError(f"DATASET_CLONE not found: {DATASET_CLONE}")
    return DATASET_CLONE


def resolve_target(*, large: bool = False, archive: bool = False):
    """(root, out_dir, recursive, label) for a run mode.

    archive = the whole nested DATASET_CLONE (recursive, renamed in place);
    large / default = the flat TEST_LARGE_ROOT / TEST_ROOT sample dirs."""
    if archive:
        out = CLASSIFICATION_DIR / "archive"
        return require_archive_root(), out, True, "DATASET_CLONE"
    root = require_test_root(large=large)
    out = CLASSIFICATION_DIR / "large" if large else CLASSIFICATION_DIR
    label = "TEST_LARGE_ROOT" if large else "TEST_ROOT"
    return root, out, False, label


def image_paths(
    root: Path, *, recursive: bool, include_review: bool = False
) -> list[Path]:
    """Image files under root. Recursive skips _monochrome/_review buckets;
    include_review keeps _review (the multi-label pass tags those too —
    _monochrome stays excluded, scans don't want scene labels)."""
    skip_dirs = SPECIAL_DIRS - ({"_review"} if include_review else set())
    items = root.rglob("*") if recursive else root.iterdir()
    out = []
    for p in items:
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if recursive and set(p.relative_to(root).parts) & skip_dirs:
            continue
        out.append(p)
    return sorted(out)
