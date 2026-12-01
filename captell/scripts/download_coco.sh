#!/bin/bash
# COCO val2017 images (~780 MB) and captions -> data/coco/
set -e
cd "$(dirname "$0")/.."
mkdir -p data/coco && cd data/coco
curl -sSL -o ann.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q -o ann.zip "annotations/captions_val2017.json" && rm ann.zip
curl -sSL -o val2017.zip http://images.cocodataset.org/zips/val2017.zip
unzip -q val2017.zip && rm val2017.zip
echo "images: $(ls val2017 | wc -l)"
