#!/usr/bin/env python3
"""Remove embedded titles from selected PNG figures.

The script preserves the original image dimensions and content placement. It
only paints over the title band with the figure background color so the title
can be carried by the paper caption instead.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]

TITLE_BANDS = {
    "figures/fig_3_subreddit_post_frequency.png": [
        (0, 0, 2961, 95),
    ],
    "figures/fig_4_gold_class_distribution.png": [
        (760, 0, 2170, 78),
    ],
    "figures/fig_8_macro_f1_cross_family.png": [
        (0, 0, 3000, 178),
    ],
    "figures/fig_10_mistral_per_class_f1.png": [
        (0, 0, 3071, 218),
        (1440, 205, 1665, 235),
    ],
}


def main() -> None:
    for relative_path, boxes in TITLE_BANDS.items():
        path = ROOT / relative_path
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)
        for box in boxes:
            draw.rectangle(box, fill=(255, 255, 255))
        image.save(path)


if __name__ == "__main__":
    main()
