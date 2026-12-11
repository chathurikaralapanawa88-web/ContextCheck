# Dataset Preparation and Integrity Guide

## Included evidence

This repository includes:

- `artifacts/embedding_sha256.json`: pinned official file sizes and SHA-256
  values;
- `reports/phase1_data_validation.json`: aggregate annotation, join and
  embedding-integrity results;
- `results/phase2/provenance/provenance_verification.json`: canonical run
  provenance.

Raw annotations and embedding binaries are intentionally excluded.

## Required files

Obtain NewsCLIPpings `merged_balanced` annotations and place them at:

```text
Assignment3_Data/merged_balanced/train.json
Assignment3_Data/merged_balanced/val.json
Assignment3_Data/merged_balanced/test.json
```

Obtain the six CLIP embedding files at:

```text
news_clippings/embeddings/clip_image_embeddings/clip_image_embeddings_{train,val,test}.pkl
news_clippings/embeddings/clip_text_embeddings/clip_text_embeddings_{train,val,test}.pkl
```

Expected official split sizes:

| Split | Rows | Pairs |
|---|---:|---:|
| Train | 71,072 | 35,536 |
| Validation | 7,024 | 3,512 |
| Test | 7,264 | 3,632 |
| Total | 85,360 | 42,680 |

Each pair has one original and one mismatch and is balanced overall.

## Safe verification order

```powershell
.\.venv\Scripts\python -m scripts.verify_provenance
.\.venv\Scripts\python -m scripts.validate_data
```

The provenance script hashes each embedding before deserialization. The
validation script then uses the restricted NumPy unpickler and checks schema,
joins, dimensions, finite values and zero vectors. Stop if any command fails.

## Join and grouping rules

- Join text embeddings by annotation caption `id`.
- Join image embeddings by `image_id`.
- Keep both rows sharing a caption `id` together in CV and bootstrap.
- Preserve the official train/validation/test splits.
- IDs are grouping/join keys only, never model features.
- `source_dataset` is diagnostic-only after training.

## Leakage and preprocessing

`similarity_score`, IDs, `source_dataset`, `falsified` and any label-derived
metadata are forbidden model features. Every original row has
`similarity_score=1`; every generated mismatch is below 1, making the field a
direct label proxy.

Embeddings are L2-normalized using training data row by row without a learned
normalization parameter. `StandardScaler` for the 1025-D interaction features is
fitted only inside each training fold or on the full training split.

## Integrity results

The audited local files had:

- zero duplicate annotation rows;
- zero malformed pair groups;
- zero missing required joins;
- zero cross-split caption-ID or image-ID overlap;
- all six pickles as 512-D `float32`;
- zero invalid, nonfinite or zero-valued vectors.

Within-split image reuse exists. Caption-pair grouping avoids splitting the
known original/mismatch pair but does not cluster every distinct caption pair
that reuses the same image.
