"""Small checks that require no dataset, credentials, or downloaded weights."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from run import eye_label, index_images, operating_point, split_rows


class RetinalEvaluationTest(unittest.TestCase):
    def test_explicit_eye_keywords(self):
        self.assertEqual(eye_label("normal fundus， normal fundus")[0], 0)
        self.assertEqual(eye_label("moderate non proliferative diabetic retinopathy")[0], 1)
        for keyword in ["", "lens dust", "suspected glaucoma", "normal fundus;cataract", "unmapped text"]:
            self.assertIsNone(eye_label(keyword)[0], keyword)

    def test_own_eye_annotation_and_conflicting_pixel_quarantine(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            fields = ["ID", "filename", "Left-Fundus", "Right-Fundus",
                      "Left-Diagnostic Keywords", "Right-Diagnostic Keywords"]
            rows = [
                [1, "1_right.jpg", "1_left.jpg", "1_right.jpg", "normal fundus", "cataract"],
                [2, "2_left.jpg", "2_left.jpg", "2_right.jpg", "normal fundus", "cataract"],
                [3, "3_right.jpg", "3_left.jpg", "3_right.jpg", "cataract", "normal fundus"],
            ]
            csv_path = root / "full_df.csv"
            with csv_path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(fields)
                writer.writerows(rows)
            Image.new("RGB", (4, 4), (0, 0, 0)).save(root / "1_right.jpg")
            Image.new("RGB", (4, 4), (0, 0, 0)).save(root / "2_left.jpg")
            Image.new("RGB", (4, 4), (255, 255, 255)).save(root / "3_right.jpg")
            kept, audit = index_images(csv_path, root)
            self.assertEqual([(r["filename"], r["label"]) for r in kept], [("3_right.jpg", 0)])
            self.assertEqual(audit["quarantined_label_conflict_images"], 2)

    def test_repeated_patient_and_linked_groups_never_cross_split(self):
        rows = [{"patient": str(i), "component": str(i // 2),
                 "digest": f"{i}_{eye}", "label": (i + eye) % 2}
                for i in range(120) for eye in (0, 1)]
        parts = split_rows(rows)
        self.assertEqual(sum(map(len, parts.values())), len(rows))
        for key in ["patient", "component", "digest"]:
            sets = [{r[key] for r in rs} for rs in parts.values()]
            self.assertEqual(len(set.union(*sets)), sum(map(len, sets)))

    def test_confusion_orientation(self):
        result = operating_point(np.array([0, 0, 0, 1, 1]), [.1, .2, .8, .2, .8], .5)
        self.assertEqual([result[k] for k in ("TN", "FP", "FN", "TP")], [2, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
