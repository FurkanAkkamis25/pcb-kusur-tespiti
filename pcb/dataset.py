"""PCB Defects veri setini okuma (Peking Üniversitesi, Kaggle: akhatova/pcb-defects)."""
import glob
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
CLASSES_TR = {
    "missing_hole": "Eksik delik",
    "mouse_bite": "Kenar oyuğu",
    "open_circuit": "Kopuk yol",
    "short": "Kısa devre",
    "spur": "Çapak",
    "spurious_copper": "Fazla bakır",
}
DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "PCB_DATASET")

# Geliştirme kartlarında eşikler ayarlanır, test kartları yalnızca son ölçümde kullanılır.
DEV_BOARDS = ["01", "04", "05", "06", "07"]
TEST_BOARDS = ["08", "09", "10", "11", "12"]


@dataclass
class Sample:
    name: str
    board: str
    defect_class: str
    image_path: str
    rotated_path: str
    reference_path: str
    boxes: list  # [(x0, y0, x1, y1, sınıf), ...]


def load_samples(root=DEFAULT_ROOT, boards=None):
    samples = []
    for xml_path in sorted(glob.glob(os.path.join(root, "Annotations", "*", "*.xml"))):
        folder = os.path.basename(os.path.dirname(xml_path))
        name = os.path.splitext(os.path.basename(xml_path))[0]
        board = name[:2]
        if boards is not None and board not in boards:
            continue
        boxes = []
        for obj in ET.parse(xml_path).getroot().findall("object"):
            bb = obj.find("bndbox")
            boxes.append((
                int(bb.find("xmin").text), int(bb.find("ymin").text),
                int(bb.find("xmax").text), int(bb.find("ymax").text),
                obj.find("name").text.strip().lower(),
            ))
        samples.append(Sample(
            name=name,
            board=board,
            defect_class=folder.lower(),
            image_path=os.path.join(root, "images", folder, name + ".jpg"),
            rotated_path=os.path.join(root, "rotation", folder + "_rotation", name + ".jpg"),
            reference_path=os.path.join(root, "PCB_USED", board + ".JPG"),
            boxes=boxes,
        ))
    return samples
