# Analysis and reproducibility guide

## Environments

The reference model environment is Python 3.10 with PyTorch 2.4.1, scvi-tools 1.3.3, Scanpy 1.11.5, and RTX 3090 GPUs. scGPT and Geneformer may require separate compatible PyTorch builds. Use `CC_VAE_PYTHON` and `CC_VAE_FOUNDATION_PYTHON` to select them explicitly. Seurat v5 RPCA additionally requires R and the Seurat packages.

## Analysis stages

1. **Model/API tests:** `pytest -q` and the generated-count quickstart.
2. **Original baselines:** original CC-VAE and default scVI, followed by uncorrected PCA, Harmony, and BBKNN.
3. **Final ablations:** complete model plus no-adversarial, no-hierarchy, no-residual, and no-structure variants.
4. **Extended models:** Seurat v5, scANVI, scPoli, scGPT, and Geneformer, followed by scIB evaluation and median-only plotting.
5. **Controlled simulations:** true-rare states, biological/technical dominance, confounding from 0% to 100%, and an empirical negative-binomial generator.
6. **Real cohorts:** donor-aware development and locked validation, shared and shared+cancer outputs, and negative controls.
7. **Spatial evaluation:** strict leave-one-slide-out HD/scVI comparisons and a separate 18-model transductive-expression track.
8. **Spatial-domain maps and resolution stability:** target-specific Leiden domains, colour keys, and 128 resolution evaluations.

Complete confounding is treated as non-identifiable. Undefined metrics are not imputed, and methods without compatible corrected-expression outputs are marked not applicable rather than zero.

## Reproducibility records

- `models/provenance`: foundation checkpoint URLs, SHA-256 values, configurations, and gene mappings.
- `environment`: runtime and package-version exports.
- `docs/analysis_completeness.json`: saved completeness validation from the analysis root.
- `docs/VALIDATION.md`: installable-package installation, regression, quickstart, and build checks.

## Document generation

`final_docgen` contains manuscript content builders, DOCX generation, supplementary workbooks, actual-line extraction, and response generation. Install JavaScript dependencies before using those utilities:

```bash
cd final_docgen
npm ci
```

Manuscript PDF rendering uses `export_word_pdfs.ps1` and requires Microsoft Word on Windows. Generated JSON tables, DOCX, PDFs, figures, and archives are analysis outputs and are excluded from Git.

## Compute policy

No large analysis job runs automatically during installation, testing, or repository configuration. GPU selection, epochs, and foundation environments are explicit. Run each stage only after its required inputs and dependencies are available. Do not use a smaller or different dataset to claim equivalence with the manuscript's results.
