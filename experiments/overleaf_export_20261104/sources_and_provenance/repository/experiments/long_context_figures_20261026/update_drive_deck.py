#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Patch a freshly downloaded Drive PPTX; upload remains a separate connector action.

Replaces the selection figure in place and adds/replaces two KV figures. Native
content and slides outside those three targets must survive byte-for-byte.
"""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from PIL import Image
from pptx import Presentation

ROOT = Path(__file__).resolve().parent
TAG = "long-context-20261026::"
FIGURES = ("10_mesh_selection_comparison", "12_kv_content_and_capacity", "13_kv_sharding_impact")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_picture(slide, presentation, path, item, old=None):
    with Image.open(path) as image:
        pixels_w, pixels_h = image.size
    scale = min(presentation.slide_width / pixels_w, presentation.slide_height / pixels_h)
    width, height = int(pixels_w * scale), int(pixels_h * scale)
    parent, index = None, None
    if old is not None:
        parent = old._element.getparent()
        index = parent.index(old._element)
        parent.remove(old._element)
    picture = slide.shapes.add_picture(
        str(path), (presentation.slide_width - width) // 2, (presentation.slide_height - height) // 2, width=width
    )
    picture.name = TAG + item["name"]
    picture._element.nvPicPr.cNvPr.set("descr", item["description"])
    if parent is not None:
        parent.remove(picture._element)
        parent.insert(index, picture._element)
    slide.notes_slide.notes_text_frame.text = item["notes"]


def update(source, destination):
    presentation = Presentation(source)
    original = {slide.slide_id: slide._element.xml for slide in presentation.slides}
    originals = len(presentation.slides)
    existing = {}
    for slide in presentation.slides:
        for shape in slide.shapes:
            if shape.name.startswith(TAG):
                name = shape.name[len(TAG) :]
                if name == "10_mesh_selection_gap":
                    name = "10_mesh_selection_comparison"
                if name in FIGURES:
                    if name in existing:
                        raise ValueError(f"Duplicate figure {name} in source deck")
                    existing[name] = (slide, shape)
    if "10_mesh_selection_comparison" not in existing:
        raise ValueError("Could not identify the old selection plot; inspect the fresh Drive deck")
    metadata = {item["name"]: item for item in json.loads((ROOT / "provenance.json").read_text())["figures"]}
    blank = next(layout for layout in presentation.slide_layouts if layout.name.upper() == "BLANK")
    modified, added = [], []
    for name in FIGURES:
        item = metadata[name]
        if name in existing:
            slide, old = existing[name]
            modified.append(slide.slide_id)
        else:
            slide = presentation.slides.add_slide(blank)
            old = None
            added.append(slide.slide_id)
        fit_picture(slide, presentation, ROOT / "plots" / f"{name}.png", item, old)
    presentation.save(destination)
    check = Presentation(destination)
    assert len(check.slides) == originals + len(added)
    for slide in check.slides:
        if slide.slide_id in original and slide.slide_id not in modified:
            assert slide._element.xml == original[slide.slide_id], f"Unrelated slide {slide.slide_id} changed"
    for name in FIGURES:
        matches = [(slide, shape) for slide in check.slides for shape in slide.shapes if shape.name == TAG + name]
        assert len(matches) == 1
        slide, picture = matches[0]
        assert hashlib.sha256(picture.image.blob).hexdigest() == digest(ROOT / "plots" / f"{name}.png")
        assert abs(picture.width / picture.height - picture.image.size[0] / picture.image.size[1]) < 0.00001
        assert slide.notes_slide.notes_text_frame.text == metadata[name]["notes"]
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
    audit = dict(
        file_id="1N_FEPkIa-1KL41UT7GrZeWHj2f6sSQZV",
        source_sha256=digest(source),
        updated_sha256=digest(destination),
        original_slides=originals,
        total_slides=len(check.slides),
        modified_slide_numbers=[i for i, slide in enumerate(check.slides, 1) if slide.slide_id in modified],
        added_slide_numbers=[i for i, slide in enumerate(check.slides, 1) if slide.slide_id in added],
        preserved_slide_ids=[sid for sid in original if sid not in modified],
        figures=list(FIGURES),
    )
    (destination.parent / "kv_upload_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("preserve the downloaded original by selecting a distinct output path")
    print(json.dumps(update(args.input, args.output), indent=2))


if __name__ == "__main__":
    main()
