"""Patient-grouped, educational ODIR-5K binary fundus classification baseline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
IMAGE_SIZE = 128
LABELS = ["NORMAL", "ANNOTATED_ABNORMAL"]
THRESHOLDS = np.around(np.arange(.20, .81, .02), 2)
EYE_NAME = re.compile(r"^\d+_(left|right)\.(?:jpg|jpeg|png)$", re.I)
QUALITY = re.compile(r"(?:quality|blur|ungradable|unreadable|no fundus|image offset|missing|no image|"
                     r"overexpos|underexpos|lens dust|media opacity)", re.I)
UNCERTAIN = re.compile(r"\b(?:suspect\w*|suspici\w*|possible|probable|query|uncertain|rule out|no evidence of|without|negative for|no diabetic retinopathy)\b|[?？]", re.I)
ABNORMAL = re.compile(r"\b(?:retinopath\w*|glaucoma\w*|cataract\w*|myopi\w*|macular degeneration|macular edema|"
                      r"macular hole|drusen|retinal detachment|retinal hemorrhage|vitreous hemorrhage|"
                      r"chorioretinal atrophy|epiretinal membrane|retinal vein occlusion|retinal artery occlusion|"
                      r"retinitis pigmentosa|optic atrophy|optic disc edema)\b", re.I)


def eye_label(keyword: str) -> tuple[int | None, str]:
    text = " ".join(unicodedata.normalize("NFKC", keyword or "").casefold().split())
    tokens = {tok.strip() for tok in re.split(r"[,;、]", text) if tok.strip()}
    if not tokens:
        return None, "missing_keyword"
    if QUALITY.search(text):
        return None, "quality_flag"
    if UNCERTAIN.search(text):
        return None, "uncertain_keyword"
    if tokens == {"normal fundus"}:
        return 0, "normal"
    if "normal fundus" not in text and ABNORMAL.search(text):
        return 1, "abnormal"
    return None, "unmapped_or_ambiguous_keyword"


def image_digest(path: Path) -> str:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        prefix = f"{rgb.width}x{rgb.height}:".encode()
        return hashlib.sha256(prefix + rgb.tobytes()).hexdigest()


def index_images(csv_path: Path, images: Path):
    counts = Counter()
    candidates = defaultdict(list)
    required = {"ID", "filename", "Left-Fundus", "Right-Fundus",
                "Left-Diagnostic Keywords", "Right-Diagnostic Keywords"}
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV missing required columns: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            counts["csv_rows"] += 1
            patient = (row["ID"] or "").strip()
            filename = (row["filename"] or "").strip()
            match = EYE_NAME.fullmatch(filename)
            if not patient or not match:
                counts["unverified_patient_or_side"] += 1
                continue
            side = match.group(1).capitalize()
            if filename.casefold() != (row[f"{side}-Fundus"] or "").strip().casefold():
                counts["side_metadata_mismatch"] += 1
                continue
            label, reason = eye_label(row[f"{side}-Diagnostic Keywords"])
            # Retain unknown annotations in the audit so a duplicate cannot silently
            # convert an ambiguous/quality-flagged example into a definite example.
            candidates[filename].append((patient, label, reason))
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    digests = defaultdict(list)
    for filename, rows in sorted(candidates.items()):
        counts["duplicate_metadata_rows"] += len(rows) - 1
        if len(set(rows)) != 1:
            counts["conflicting_filename_metadata"] += 1
            # Connect any associated IDs even though this image will be excluded.
            for patient, _, _ in rows[1:]:
                union(rows[0][0], patient)
            patient, _, _ = rows[0]
            label, reason = None, "conflicting_filename_metadata"
        else:
            patient, label, reason = rows[0]
        path = images / filename
        if not path.is_file():
            counts["missing_image"] += 1
            continue
        try:
            digest = image_digest(path)
        except (OSError, UnidentifiedImageError):
            counts["unreadable_image"] += 1
            continue
        digests[digest].append({"filename": filename, "patient": patient,
                                "label": label, "reason": reason, "digest": digest})

    kept = []
    for copies in digests.values():
        for row in copies[1:]:
            union(copies[0]["patient"], row["patient"])
        labels = {row["label"] for row in copies}
        if len(labels) != 1:
            counts["quarantined_label_conflict_images"] += len(copies)
            counts["quarantined_label_conflict_groups"] += 1
        elif copies[0]["label"] is None:
            counts[copies[0]["reason"] + "_images"] += len(copies)
        else:
            counts["removed_duplicate_pixel_images"] += len(copies) - 1
            kept.append(copies[0])
    for row in kept:
        row["component"] = root(row["patient"])
    counts["included_images"] = len(kept)
    return kept, dict(counts)


def class_counts(rows):
    return {name: sum(row["label"] == idx for row in rows) for idx, name in enumerate(LABELS)}


def split_rows(rows):
    """Approximate stratification by selecting deterministic patient-group splits."""
    def grouped_split(sub, test_ratio, seed):
        y = np.array([row["label"] for row in sub])
        groups = [row["component"] for row in sub]
        candidates = [
            (a, b) for a, b in GroupShuffleSplit(
                n_splits=96, test_size=test_ratio, random_state=seed
            ).split(y, y, groups=groups)
            if np.unique(y[a]).size == np.unique(y[b]).size == 2
        ]
        if not candidates:
            raise ValueError("No patient-grouped split has both labels in both partitions.")
        a, b = min(candidates, key=lambda inds: abs(len(inds[1]) / len(y) - test_ratio)
                   + abs(float(y[inds[1]].mean() - y.mean())))
        return [sub[i] for i in a], [sub[i] for i in b]
    work, test = grouped_split(rows, .15, SEED)
    train, val = grouped_split(work, .15 / .85, SEED + 1)
    parts = {"train": train, "validation": val, "internal_test": test}
    for key in ("patient", "component", "digest"):
        sets = [{row[key] for row in subset} for subset in parts.values()]
        if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise RuntimeError(f"Unexpected {key} overlap across split.")
    return parts


def operating_point(y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    if y.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Labels and finite model scores must align.")
    tn, fp, fn, tp = map(int, confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel())
    if not (tn + fp and tp + fn):
        raise ValueError("Evaluation requires both label classes.")
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {"threshold": float(threshold), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "sensitivity": sensitivity, "specificity": specificity,
            "balanced_accuracy": (sensitivity + specificity) / 2,
            "accuracy": (tn + tp) / len(y),
            "positive_precision": tp / (tp + fp) if tp + fp else None}


def select_threshold(y, scores):
    candidates = [operating_point(y, scores, t) for t in THRESHOLDS]
    # Balanced accuracy gives equal weight to the two annotation classes. This
    # is descriptive, not a medical utility function.
    return max(candidates, key=lambda r: (r["balanced_accuracy"], -abs(r["threshold"] - .50),
                                         r["threshold"]))


def evaluate(y, scores, threshold):
    return {**operating_point(y, scores, threshold),
            "roc_auc": float(roc_auc_score(y, scores)),
            "average_precision": float(average_precision_score(y, scores))}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def dataset(tf, images, rows, batch_size):
    paths = [str(images / r["filename"]) for r in rows]
    ds = tf.data.Dataset.from_tensor_slices(paths)

    def decode(path):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, [IMAGE_SIZE, IMAGE_SIZE])

    return ds.map(decode, num_parallel_calls=2).batch(batch_size).prefetch(1)


def model_parts(tf, weights):
    backbone = tf.keras.applications.MobileNetV2(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
                                                  include_top=False, weights=weights)
    backbone.trainable = False
    features = tf.keras.Sequential([
        tf.keras.layers.Input((IMAGE_SIZE, IMAGE_SIZE, 3)),
        tf.keras.layers.Rescaling(1 / 127.5, offset=-1),
        backbone,
        tf.keras.layers.GlobalAveragePooling2D(),
    ], name="frozen_features")
    head = tf.keras.Sequential([
        tf.keras.layers.Input((1280,)), tf.keras.layers.Dropout(.2),
        tf.keras.layers.Dense(1, name="abnormal_logit"),
    ], name="binary_head")
    head.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                 loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
                 metrics=[tf.keras.metrics.AUC(name="roc_auc", from_logits=True)])
    return backbone, features, head


def gradcam(tf, backbone, head, rgb):
    """Local positive-class activation for one RGB image, not lesion localization."""
    image = tf.image.resize(rgb, [IMAGE_SIZE, IMAGE_SIZE])
    image = tf.cast(image, tf.float32) / 127.5 - 1
    # Watch the input so gradients are recorded even with a frozen backbone.
    with tf.GradientTape() as tape:
        tape.watch(image)
        conv = backbone(image[None], training=False)
        logit = head(tf.reduce_mean(conv, axis=(1, 2)), training=False)[0, 0]
    grad = tape.gradient(logit, conv)
    if grad is None:
        raise RuntimeError("Grad-CAM gradients were not recorded.")
    weights = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(conv * weights, axis=-1))[0]
    heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat))
    return heat.numpy(), float(tf.sigmoid(logit).numpy())


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows, counts = index_images(args.csv, args.images)
    parts = split_rows(rows)
    audit = {
        "cohort_filters": counts,
        "parts": {k: {"eye_counts": class_counts(rs),
                      "retained_source_patient_ids": len({r["patient"] for r in rs}),
                      "connected_patient_groups": len({r["component"] for r in rs})}
                  for k, rs in parts.items()},
        "asserted_disjoint": ["recorded_patient_id", "duplicate-linked_patient_group", "decoded_pixel_hash"],
        "split_seeds": [SEED, SEED + 1],
        "test_status": "internal exploratory, not external clinical validation",
    }
    write_json(out / "split_audit.json", audit)
    print(json.dumps(audit, indent=2))
    if args.audit_only:
        return

    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    backbone, features, head = model_parts(tf, None if args.weights == "none" else args.weights)
    # Frozen embedding extraction is deterministic. Training/validation only here.
    X, y = {}, {}
    for key in ("train", "validation"):
        split = parts[key]
        X[key] = features.predict(dataset(tf, args.images, split, args.batch_size), verbose=0)
        y[key] = np.asarray([r["label"] for r in split], dtype=np.float32)
    class_sizes = class_counts(parts["train"])
    class_weight = {i: len(y["train"]) / (2 * class_sizes[k]) for i, k in enumerate(LABELS)}
    best = out / "best_head.keras"
    history = head.fit(
        X["train"], y["train"], validation_data=(X["validation"], y["validation"]),
        batch_size=args.batch_size, epochs=args.epochs, class_weight=class_weight, verbose=2,
        callbacks=[
          tf.keras.callbacks.ModelCheckpoint(str(best), monitor="val_roc_auc", mode="max", save_best_only=True),
          tf.keras.callbacks.EarlyStopping(monitor="val_roc_auc", mode="max", patience=3),
          tf.keras.callbacks.CSVLogger(str(out / "history.csv")),
        ],
    )
    head = tf.keras.models.load_model(best)
    predict = lambda feature_array: tf.sigmoid(head.predict(feature_array, verbose=0).ravel()).numpy()
    val_scores = predict(X["validation"])
    locked = select_threshold(y["validation"], val_scores)
    write_json(out / "threshold.json", {"chosen_on": "validation", "objective": "balanced accuracy",
                                          "checkpoint": best.name, "validation": locked,
                                          "candidate_grid": THRESHOLDS.tolist()})
    test = parts["internal_test"]
    test_features = features.predict(dataset(tf, args.images, test, args.batch_size), verbose=0)
    y_test = np.asarray([r["label"] for r in test], dtype=np.float32)
    test_scores = predict(test_features)
    # Private outputs use row positions rather than filenames or patient IDs.
    for name, actual, scores in [("validation", y["validation"], val_scores), ("internal_test", y_test, test_scores)]:
        with (out / f"{name}_predictions.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["row", "actual", "score", "prediction"])
            writer.writerows((i, int(a), float(s), int(s >= locked["threshold"]))
                             for i, (a, s) in enumerate(zip(actual, scores, strict=True)))
    metrics = {
        "target": "known abnormal eye annotation versus exact normal fundus annotation",
        "evaluation": "internal exploratory patient-grouped image-level result",
        "weights": args.weights, "backbone_frozen": True, "size": IMAGE_SIZE,
        "seed": SEED, "tensorflow": tf.__version__, "numpy": np.__version__,
        "label_encoding": dict(enumerate(LABELS)),
        "matrix_orientation": "rows=actual, columns=predicted; labels [NORMAL, ANNOTATED_ABNORMAL]",
        "checkpoint_rule": "maximum validation ROC-AUC",
        "best_checkpoint_epoch": 1 + int(np.argmax(history.history["val_roc_auc"])),
        "epochs_requested": args.epochs, "epochs_completed": len(history.epoch),
        "validation": evaluate(y["validation"], val_scores, locked["threshold"]),
        "internal_test": evaluate(y_test, test_scores, locked["threshold"]),
        "internal_test_majority_reference_accuracy": float(np.mean(y_test == np.argmax(list(class_sizes.values())))),
    }
    write_json(out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))

    if args.gradcam_image:
        rgb = tf.io.decode_image(tf.io.read_file(str(args.gradcam_image)), channels=3, expand_animations=False)
        cam, cam_score = gradcam(tf, backbone, head, rgb)
        encoded = Image.fromarray(np.round(cam * 255).astype(np.uint8))
        encoded.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR).save(out / "local_gradcam.png")
        print(f"Local Grad-CAM saved (positive score {cam_score:.3f}); not a clinical explanation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="path to full_df.csv")
    parser.add_argument("--images", type=Path, required=True, help="path to preprocessed_images folder")
    parser.add_argument("--output", type=Path, required=True, help="fresh private results directory")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet",
                        help="none is for synthetic smoke checks, not transfer-learning results")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--gradcam-image", type=Path, help="optional private, local RGB image for CAM")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a fresh or empty directory.")
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("--epochs, --batch-size, and --threads must be positive.")
    run(args)


if __name__ == "__main__":
    main()
