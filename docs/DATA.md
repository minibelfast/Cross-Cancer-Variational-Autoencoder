# Data requirements and provenance

## Files not included in Git

The repository contains code, configurations, and small provenance records only. It does not include:

- raw scRNA-seq expression matrices;
- HEST Visium matrices or full-resolution histology images;
- large model checkpoints;
- generated embeddings, corrected-expression matrices, or result archives;
- API tokens, SSH keys, passwords, or personal account details.

## Required inputs for the complete analyses

### Real single-cell cohorts

The original project data are reused for count-valid cell selection. The revision-specific input builder produces:

- `revision2_disentangled/real/validation/validation_zinb_valid.h5ad`;
- discovery input under `revision1_final/real50k/discovery/discovery_50k.h5ad`.

Source datasets and accession identifiers are documented in the manuscript and Table S1. The six CRC samples with continuous `after_QC` values are excluded from ZINB fitting rather than rounded into integer counts. The retained validation cohort has 43,716 cells and the discovery cohort has 50,000 integer-count cells.

### HEST Visium

The spatial pipeline expects HEST assets and metadata under the original analysis root:

```text
/data2/hest_data/HEST_v1_3_0.csv
/data2/hest_data/<sample-specific files>
```

The eight evaluated slides are INT21, INT23, NCBI600, NCBI601, NCBI642, NCBI643, TENX39, and TENX53. The preprocessing script is `revision1_final/scripts/prepare_spatial.py`; it generates `revision1_final/spatial/spatial_adata.h5ad` and `spatial_obs.csv`.

INT21 and INT23 are marked `Internal` in the source metadata. Obtain author/owner confirmation before public display or redistribution of their derived maps. Other datasets retain their original license and accession conditions.

### Foundation-model checkpoints

`revision2_disentangled/src/download_foundation_assets.py` downloads official public checkpoints and records URLs, byte sizes, and SHA-256 hashes:

- scGPT continual-pretrained checkpoint;
- Geneformer V2-104M safetensors.

Large weights are intentionally excluded. `models/provenance` contains source URLs, hashes, official configurations, and the simulated/real gene mappings.

## Expected generated directories

The following directories are placeholders in Git and are populated by the user:

```text
revision1_final/spatial/
revision2_disentangled/original_figure2_grid/data/
revision2_disentangled/models/
revision2_disentangled/results/
revision2_disentangled/real/
revision2_disentangled/spatial/
examples/output/
```

Do not commit generated data or large result files back to the repository. See `.gitignore`.

## Data-derived statements

The quickstart uses only synthetic integer counts generated at runtime. It does not emulate a real patient cohort. All biological claims must be evaluated using the original datasets and the complete preprocessing/evaluation protocol, not the quickstart output.
