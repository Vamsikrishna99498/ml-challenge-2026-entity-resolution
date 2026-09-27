"""Stage 'prep': normalize every source table once and cache it as parquet;
create the train/validation split of Source 1 ids."""

import time

import polars as pl

import io_utils as io
import translit
from config import SEED, VAL_FRACTION, WORK_DIR
from normalize import LEGAL, normalize_frame

_TRANSLIT = None


def norm_path(split, source):
    """Parquet cache path for one normalized source table."""
    return WORK_DIR / "norm" / f"{split}_source{source}.parquet"


def load_norm_raw(split, source):
    """Normalized table as cached, before the transliteration dictionary is applied."""
    return pl.read_parquet(norm_path(split, source))


def load_norm(split, source):
    """Normalized table with the learned transliteration dictionary applied."""
    global _TRANSLIT
    df = load_norm_raw(split, source)
    if _TRANSLIT is None and translit.dict_path().exists():
        _TRANSLIT = pl.read_parquet(translit.dict_path())
    if _TRANSLIT is not None:
        df = translit.apply(df, _TRANSLIT, LEGAL)
    return df


def val_ids_path():
    """Path of the saved validation split (train S1 ids)."""
    return WORK_DIR / "val_s1_ids.parquet"


def load_val_ids():
    """Validation S1 ids (10% of train S1, fixed seed)."""
    return pl.read_parquet(val_ids_path())["entity_id"]


def run(splits=("train", "test")):
    """Normalize every available source table (rebuilding stale caches), create the
    validation split and learn the transliteration dictionary."""
    (WORK_DIR / "norm").mkdir(parents=True, exist_ok=True)
    for split in splits:
        for source in (1, 2, 3):
            out = norm_path(split, source)
            tsv = io.source_tsv_path(split, source)
            if not tsv.exists():
                continue  # inference-only runs have no train files
            if io.cache_is_fresh(out, tsv):
                continue
            t = time.time()
            normalize_frame(io.load_source(split, source)).write_parquet(out)
            io.mark_cache(out, tsv)
            print(f"normalized {split} source{source} in {time.time() - t:.0f}s")
    has_train = io.source_tsv_path("train", 1).exists()
    if "train" in splits and has_train and not val_ids_path().exists():
        s1 = io.load_source("train", 1).select("entity_id")
        s1.sample(fraction=VAL_FRACTION, seed=SEED).write_parquet(val_ids_path())
    if "train" in splits and has_train and not translit.work_dict_path().exists():
        translit.learn(load_norm_raw, load_val_ids())


if __name__ == "__main__":
    run()
