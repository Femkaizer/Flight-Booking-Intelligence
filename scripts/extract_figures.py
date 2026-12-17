"""
Extract figure images from the project notebooks into a single `Figures/` tree.

Structure produced:

    Figures/
      01_Data_Understanding/
        booking_completion_distribution.png
        ...
      02_Data_Cleaning/
      03_EDA/
      04_Behavioral_Segmentation/

Each output file is named after the figure title used in the notebook.
Multi-panel figures (e.g. 2x2 subplot grids) are kept as a single file under
their combined topic name.

Usage:
    python scripts/extract_figures.py
"""

import base64
import json
from pathlib import Path

# --- Mapping: notebook -> [(cell index, output image index, filename stem)] ---
# Filenames are snake_case versions of the figure titles in the notebooks.
FIGURE_MAP = {
    "01_Data_Understanding": [
        (19, 0, "booking_completion_distribution"),
        (22, 0, "numerical_features_distribution"),
        (23, 0, "number_of_passengers_distribution"),
        (25, 0, "numerical_features_boxplot"),
    ],
    "02_Data_Cleaning": [
        (19, 0, "duplicate_removal_impact_on_conversion"),
    ],
    "03_EDA": [
        (12, 0, "booking_completion_rate_by_sales_channel"),
        (20, 0, "booking_completion_rate_by_purchase_lead"),
        (24, 0, "travel_group_size_distribution"),
        (27, 0, "booking_completion_rate_by_travel_group_size"),
        (31, 0, "booking_completion_rate_by_length_of_stay"),
        (32, 0, "length_of_stay_distribution_by_booking_status"),
        (36, 0, "booking_completion_rate_by_trip_type"),
        (40, 0, "booking_conversion_by_travel_group_and_stay_duration"),
    ],
    "04_Behavioral_Segmentation": [
        (9, 0, "original_vs_log_transformed_distributions"),
        (15, 0, "cluster_selection_metrics"),
        (26, 0, "traveler_behavioral_segmentation_pca"),
        (29, 0, "behavioral_segment_distribution"),
        (31, 0, "behavioral_segment_profile_heatmap"),
        (34, 0, "booking_completion_rate_by_behavioral_segment"),
        (35, 0, "sales_channel_distribution_by_segment"),
        (41, 0, "behavioral_segment_opportunity_matrix"),
    ],
}

# Image mime types accepted from notebook outputs, in priority order.
MIME_TYPES = ("image/png", "image/jpeg")


def extract_figure(notebook_path: Path, cell_index: int, image_index: int):
    """Return the base64 payload of the requested image output of a cell."""
    with notebook_path.open(encoding="utf-8") as fh:
        notebook = json.load(fh)

    cell = notebook["cells"][cell_index]
    seen = 0
    for output in cell.get("outputs", []):
        data = output.get("data", {})
        for mime in MIME_TYPES:
            if mime in data:
                if seen == image_index:
                    return data[mime]
                seen += 1
    return None


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    notebooks_dir = root / "Notebooks"
    figures_dir = root / "Figures"

    written = 0
    missing = []

    for notebook_name, entries in FIGURE_MAP.items():
        notebook_path = notebooks_dir / f"{notebook_name}.ipynb"
        target_dir = figures_dir / notebook_name
        target_dir.mkdir(parents=True, exist_ok=True)

        for cell_index, image_index, stem in entries:
            payload = extract_figure(notebook_path, cell_index, image_index)
            if payload is None:
                missing.append(f"{notebook_name} cell {cell_index}")
                continue

            binary = base64.b64decode(payload)
            out_path = target_dir / f"{stem}.png"
            out_path.write_bytes(binary)
            written += 1
            print(f"  {out_path.relative_to(root)}  ({len(binary):,} bytes)")

    print(f"\n{written} figure(s) written into {figures_dir.relative_to(root)}/")
    if missing:
        print(f"WARNING: could not find images for: {', '.join(missing)}")


if __name__ == "__main__":
    main()
