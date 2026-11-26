from __future__ import annotations

import argparse
import csv
import io
import math
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


CLASS_NAMES = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
]
DEFAULT_FRACTION = 1 / 6
# Keep a small margin below the dashboard/API 200 MiB upload ceiling.
DEFAULT_MAX_UPLOAD_MIB = 190
METADATA_FILENAME = "UrbanSound8K.csv"


def locate_dataset(dataset_path: Path) -> tuple[Path, Path, Path]:
    """Return (dataset root, audio directory, metadata CSV)."""
    candidates = [dataset_path]
    if (dataset_path / "UrbanSound8K").is_dir():
        candidates.append(dataset_path / "UrbanSound8K")

    for root in candidates:
        audio_dir = root / "audio"
        metadata_options = [
            root / "metadata" / METADATA_FILENAME,
            root / METADATA_FILENAME,
        ]
        metadata_csv = next((path for path in metadata_options if path.is_file()), None)
        if audio_dir.is_dir() and metadata_csv is not None:
            return root, audio_dir, metadata_csv

    raise FileNotFoundError(
        "Could not find UrbanSound8K. Expected a folder containing audio/fold1...fold10 "
        "and metadata/UrbanSound8K.csv."
    )


def load_metadata(metadata_csv: Path) -> tuple[list[str], list[dict[str, str]]]:
    with metadata_csv.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("The metadata CSV is empty or has no header.")

        required = {"slice_file_name", "fold", "fsID"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                "UrbanSound8K metadata is missing required columns: "
                + ", ".join(sorted(missing))
            )
        if not ({"class", "class_name", "classID"} & set(reader.fieldnames)):
            raise ValueError(
                "Metadata must contain a 'class', 'class_name', or 'classID' column."
            )

        rows: list[dict[str, str]] = []
        for row in reader:
            label = (row.get("class") or row.get("class_name") or "").strip()
            if not label and (row.get("classID") or "").strip():
                try:
                    class_id = int(row["classID"])
                    label = CLASS_NAMES[class_id]
                except (ValueError, IndexError):
                    raise ValueError(f"Invalid classID in metadata row: {row.get('classID')!r}")
            if label not in CLASS_NAMES:
                raise ValueError(f"Unknown or missing class label: {label!r}")

            filename = (row.get("slice_file_name") or "").strip()
            fold = (row.get("fold") or "").strip()
            fs_id = (row.get("fsID") or "").strip()
            if not filename or Path(filename).name != filename:
                raise ValueError(f"Invalid audio filename in metadata: {filename!r}")
            if not fold.isdigit() or not fs_id:
                raise ValueError(f"Invalid fold or missing fsID for {filename!r}.")

            # Keep UrbanSound8K's group ID and fold so the server can make
            # source-disjoint train/validation splits.
            row["class"] = label
            rows.append(row)

        return list(reader.fieldnames), rows


def allocate_per_class(
    rows: list[dict[str, str]], fraction: float
) -> dict[str, int]:
    """Allocate an exact total sample count while preserving class proportions."""
    counts = Counter(row["class"] for row in rows)
    exact = {name: counts[name] * fraction for name in CLASS_NAMES}
    allocations = {name: math.floor(exact[name]) for name in CLASS_NAMES}
    target_total = round(len(rows) * fraction)
    remainder = target_total - sum(allocations.values())

    # Largest-remainder allocation keeps the final total as close as possible
    # to exactly the requested fraction while preserving class proportions.
    ranked_classes = sorted(
        CLASS_NAMES,
        key=lambda name: (exact[name] - allocations[name], counts[name]),
        reverse=True,
    )
    for name in ranked_classes[:remainder]:
        allocations[name] += 1

    too_small = [name for name, count in allocations.items() if count < 5]
    if too_small:
        raise ValueError(
            "The requested fraction gives fewer than five recordings to: "
            + ", ".join(too_small)
            + ". Increase --fraction to satisfy the retraining endpoint."
        )
    return allocations


def choose_rows(
    rows: list[dict[str, str]], allocations: dict[str, int], seed: int
) -> list[dict[str, str]]:
    """Sample per class, preferring distinct fsID groups when available."""
    rng = random.Random(seed)
    rows_by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        rows_by_class[row["class"]].append(row)

    selected: list[dict[str, str]] = []
    for class_name in CLASS_NAMES:
        class_rows = rows_by_class[class_name]
        requested = allocations[class_name]
        if len(class_rows) < requested:
            raise ValueError(
                f"Class {class_name!r} has {len(class_rows)} recordings, "
                f"but {requested} were requested."
            )

        by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in class_rows:
            by_source[row["fsID"]].append(row)

        source_ids = list(by_source)
        rng.shuffle(source_ids)
        class_selection: list[dict[str, str]] = []
        for source_id in source_ids:
            if len(class_selection) >= requested:
                break
            class_selection.append(rng.choice(by_source[source_id]))

        selected_row_ids = {id(row) for row in class_selection}
        remaining = [row for row in class_rows if id(row) not in selected_row_ids]
        rng.shuffle(remaining)
        class_selection.extend(remaining[: requested - len(class_selection)])
        selected.extend(class_selection)

    rng.shuffle(selected)
    return selected


def _write_archive(
    output_path: Path,
    fieldnames: list[str],
    selected_rows: list[dict[str, str]],
    audio_dir: Path,
) -> None:
    """Write selected WAV recordings and their matching metadata to a ZIP."""
    metadata_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        metadata_buffer, fieldnames=fieldnames, extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(selected_rows)

    with zipfile.ZipFile(
        output_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        archive.writestr(METADATA_FILENAME, metadata_buffer.getvalue())
        for row in selected_rows:
            audio_path = audio_dir / f"fold{row['fold']}" / row["slice_file_name"]
            if not audio_path.is_file():
                raise FileNotFoundError(
                    f"Audio referenced in metadata was not found: {audio_path}"
                )
            archive_name = (
                f"audio/fold{row['fold']}/{row['slice_file_name']}"
            )
            archive.write(audio_path, archive_name)


def create_zip(
    dataset_path: Path,
    output_path: Path,
    fraction: float,
    seed: int,
    max_upload_mib: float,
) -> None:
    """Create a balanced subset and automatically keep its ZIP under the size cap.

    The initial selection defaults to half of one-third (one-sixth) of the
    complete dataset. If the compressed ZIP is still too large, the fraction
    is reduced in balanced steps until it fits or the five-recordings-per-class
    minimum prevents further reduction.
    """
    _, audio_dir, metadata_csv = locate_dataset(dataset_path)
    fieldnames, all_rows = load_metadata(metadata_csv)
    class_totals = Counter(row["class"] for row in all_rows)
    minimum_fraction = max(5 / class_totals[name] for name in CLASS_NAMES)
    max_upload_bytes = int(max_upload_mib * 1024 * 1024)

    current_fraction = fraction
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected_rows: list[dict[str, str]] = []
    archive_size = 0

    for attempt in range(12):
        allocations = allocate_per_class(all_rows, current_fraction)
        selected_rows = choose_rows(all_rows, allocations, seed)
        _write_archive(output_path, fieldnames, selected_rows, audio_dir)
        archive_size = output_path.stat().st_size

        if archive_size <= max_upload_bytes:
            break

        if current_fraction <= minimum_fraction + 1e-9:
            output_path.unlink(missing_ok=True)
            raise ValueError(
                "The ZIP is still larger than the upload limit even at the "
                "minimum of five recordings per class. Consider lowering the "
                "upload limit only if the API is configured to accept it, or "
                "use shorter/smaller audio files."
            )

        # File sizes are not perfectly proportional to recording counts, so
        # rebuild and measure. The 3% margin avoids repeatedly landing just
        # above the configured limit after compression.
        size_ratio = max_upload_bytes / archive_size
        proposed_fraction = current_fraction * min(0.95, size_ratio * 0.97)
        current_fraction = max(minimum_fraction, proposed_fraction)
    else:
        output_path.unlink(missing_ok=True)
        raise ValueError(
            "Could not fit the selected dataset under the upload limit after "
            "12 balanced size-adjustment attempts."
        )

    class_counts = Counter(row["class"] for row in selected_rows)
    print("\nUrbanSound8K retraining ZIP created")
    print("=" * 60)
    print(f"Source recordings:       {len(all_rows):,}")
    print(f"Requested fraction:      {fraction:.2%} (half of one-third = one-sixth)")
    print(f"Actual selected share:   {len(selected_rows) / len(all_rows):.2%}")
    print(f"Selected recordings:     {len(selected_rows):,}")
    print(f"ZIP size:                {archive_size / (1024 * 1024):.2f} MiB")
    print(f"Configured upload limit: {max_upload_mib:.0f} MiB")
    print(f"Output:                  {output_path.resolve()}")
    print("\nSelected recordings per class:")
    for class_name in CLASS_NAMES:
        print(f"  {class_name:<20} {class_counts[class_name]:>4}")

    if current_fraction < fraction:
        print(
            "\nNote: The selection was reduced proportionally to stay below "
            "the upload-size limit."
        )
    print("\nThe ZIP is within the configured upload limit and is ready to upload.")
    print("The archive contains matching metadata and WAV recordings.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a stratified fraction of UrbanSound8K for model retraining."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="UrbanSound8K folder containing audio/ and metadata/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/retraining/urbansound8k_one_sixth.zip"),
        help="Output ZIP path.",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=DEFAULT_FRACTION,
        help="Fraction of the full dataset to select (default: 0.166667).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for repeatable sampling (default: 42).",
    )
    parser.add_argument(
        "--max-upload-mib",
        type=float,
        default=DEFAULT_MAX_UPLOAD_MIB,
        help="Dashboard upload limit in MiB (default: 190 for a margin below 200 MiB).",
    )
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be greater than 0 and at most 1.")
    if args.max_upload_mib <= 0:
        parser.error("--max-upload-mib must be greater than zero.")
    return args


def main() -> int:
    args = parse_args()
    try:
        create_zip(
            dataset_path=args.dataset,
            output_path=args.output,
            fraction=args.fraction,
            seed=args.seed,
            max_upload_mib=args.max_upload_mib,
        )
    except (FileNotFoundError, ValueError, OSError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
