"""
Convertit des annotations au format COCO (export Roboflow) vers le
format YOLO (un .txt par image).

Repris de Drone_Software/covert_coco_to_yolo.py, chemins absolus Windows
remplacés par des arguments en ligne de commande.
"""
import argparse
import json
import os


def convert(json_path: str, output_dir: str):
    image_folder = os.path.join(output_dir, "images")
    label_folder = os.path.join(output_dir, "labels")
    os.makedirs(image_folder, exist_ok=True)
    os.makedirs(label_folder, exist_ok=True)

    with open(json_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    image_id_to_filename = {img["id"]: img["file_name"] for img in coco_data["images"]}
    image_id_to_size = {img["id"]: (img["width"], img["height"]) for img in coco_data["images"]}

    annotations_by_image = {}
    for ann in coco_data["annotations"]:
        image_id = ann["image_id"]
        bbox = ann["bbox"]
        category_id = ann["category_id"]
        annotations_by_image.setdefault(image_id, []).append((bbox, category_id))

    for image_id, anns in annotations_by_image.items():
        filename = image_id_to_filename[image_id]
        width, height = image_id_to_size[image_id]
        yolo_lines = []
        for bbox, category_id in anns:
            x, y, w, h = bbox
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            w /= width
            h /= height
            yolo_lines.append(f"{category_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")

        base = os.path.splitext(filename)[0]
        with open(os.path.join(label_folder, f"{base}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))

    print("✅ Conversion terminée ! Les fichiers sont dans :", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True, help="Chemin vers _annotations.coco.json")
    parser.add_argument("--output", required=True, help="Dossier de sortie (images/ + labels/)")
    args = parser.parse_args()
    convert(args.json, args.output)
