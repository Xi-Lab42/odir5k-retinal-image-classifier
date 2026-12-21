# ODIR-5K fundus image classification

An educational **MobileNetV2 transfer-learning baseline** using an explicit eye-level annotation rule, patient-grouped evaluation, and an optional local Grad-CAM check. It is not a diagnostic tool, disease classifier, or public photo-upload service.

This is a refactor of a prototype developed while studying deep learning. The original notebook mixed patient-level labels, eye-level labels, cropping, and fine-tuning experiments. It repeatedly checked validation scores and showed example images in its outputs. This release has one documented baseline and does not carry over those results or include medical images, row-level annotations, patient identifiers, credentials, weights, or a hosted demo.

## Run

Use Python 3.12. Download the [ODIR-5K Kaggle distribution](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) under its terms. Extract `full_df.csv` and `preprocessed_images/` outside the repository. Do not copy the dataset to GitHub. The mirror does not specify the original data license; no dataset rights are granted here.

```bash
python -m pip install -r requirements.txt
python run.py --csv /data/ODIR/full_df.csv --images /data/ODIR/preprocessed_images --output runs/audit --audit-only
python run.py --csv /data/ODIR/full_df.csv --images /data/ODIR/preprocessed_images --output runs/baseline --epochs 5
python -m unittest -v test_run
```

Use a new private output directory on each run. ImageNet initialization downloads the standard Keras MobileNetV2 pretrained backbone if it is not cached. `--weights none` is intended only for synthetic smoke checks. For an example Colab workflow, open [retinal_fundus_baseline.ipynb](retinal_fundus_baseline.ipynb). The CLI and notebook use the same code.

## What the labels mean

- Match the image's left/right filename to the **same eye's** fundus filename and diagnostic keywords. Do not use the aggregate ODIR patient categories as eye labels.
- **NORMAL** means the annotation contains only `normal fundus`, allowing repeated copies of that token. **ANNOTATED_ABNORMAL** means it matches the documented allowlist in `run.py` (e.g. cataract, diabetic retinopathy, glaucoma, or certain other findings). It does not mean every abnormal image is covered or that a diagnosis has been confirmed.
- Exclude missing or ambiguous keywords, explicit image-quality or uncertainty flags, unrecognized labels, and records whose filename cannot be matched to the relevant eye. This changes the evaluation cohort and class prevalence relative to the source dataset.
- Collapse redundant metadata and same-label exact pixel duplicates. Quarantine identical pixels with different or uncertain labels and link patient IDs touched by duplicate pixels before splitting. Exact pixel comparison does not detect recompressed images, crops, or additional unidentified near duplicates.

## Evaluation

1. Create approximately 70% training, 15% validation, and 15% internal test partitions. All images with the same recorded patient ID or duplicate-linked patient component stay on one side. The code asserts no overlap by recorded ID, connected component, or decoded pixel hash. This is not proof of distinct real people when source IDs are imperfect.
2. Resize to **128 × 128** RGB and freeze an ImageNet-pretrained MobileNetV2. Train a small binary head with class weights derived from training only. This is a new fixed baseline; differences from the old 224px notebook do not establish that one model is better.
3. Choose the checkpoint by validation ROC-AUC and lock an operating point on validation by maximizing balanced accuracy. The internal test is scored only after this step. It is a new split of an already explored dataset, not a new independent source population.
4. Save an aggregate audit, threshold metadata, and computed metrics. The matrix uses **rows = actual annotation, columns = predicted class**, with `NORMAL=0` and `ANNOTATED_ABNORMAL=1`. The output is image-level rather than a patient-level prediction or assessment. Prediction CSVs and checkpoints are generated for local use only and should not be published.

### Three-epoch pilot

See [results with the confusion matrix](RESULTS.md) and [machine-generated aggregate metrics](pilot-metrics.json). At the validation-selected 0.58 threshold, the internal test correctly flagged **237 of 485** ANNOTATED_ABNORMAL images and missed **248**. It correctly cleared **358 of 423** NORMAL images and falsely flagged **65**. This operating point favored specificity over sensitivity; it is not evidence that the baseline could safely screen patients. For the pilot configuration, use the same command with `--output runs/pilot --epochs 3`.

### Optional Grad-CAM

Add `--gradcam-image /private/path/example.jpg` to an authorized local run. The code uses the same backbone, trained head, resize, and normalization as prediction. It saves a private grayscale activation map, not the source image. Grad-CAM shows coarse activation related to the positive model score. It does **not** locate a lesion or establish why a clinical decision is correct. The notebook has no public interface and ships without example images or generated saliency outputs.

## Limits

The labels are imperfect annotations and the restricted cohort is not a representative clinic population. There is no independent external validation, severity assessment, calibrated disease probability, or clinical safety claim. Metrics must come from this workflow, not the original notebook's validation outputs.

**Data references:** [Official ODIR Grand Challenge](https://odir2019.grand-challenge.org/) and [Kaggle ODIR-5K distribution](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k).
