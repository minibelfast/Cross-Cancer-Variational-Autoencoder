# GitHub upload checklist

The packaging workflow does not create a repository, tag, release, or external upload.

1. Select and approve a software license. Add the full license as `LICENSE`; see `LICENSE_NOTICE.md`.
2. Verify author names, repository URL, release title, and version.
3. Confirm that no raw matrices, large checkpoints, `.pypirc`, tokens, SSH keys, generated results, or virtual environments are staged.
4. Confirm INT21/INT23 permissions before publishing derived spatial maps.
5. Run `pytest -q`, quickstart, and `python -m build --no-isolation` in a clean environment.
6. Inspect `MANIFEST_SHA256.json` and verify the release archive against its `.sha256` file.
7. After approval, upload the repository to GitHub and create the release:

   ```bash
   git init
   git add .
   git commit -m "CC-VAE 2.0.0: model and complete analysis code"
   gh repo create Cross-Cancer-Variational-Autoencoder --public --source=. --push
   git tag -a v2.0.0 -m "CC-VAE 2.0.0"
   git push origin v2.0.0
   ```

8. Add release assets and notes only after the actual release URL exists. Do not claim a DOI or accession that has not been issued.

The source archive contains `src/cc_vae`, `revision1_final`, `revision2_disentangled`, `legacy`, `final_docgen`, `analysis`, `docs`, `models/provenance`, and `environment`. Generated data, outputs, credentials, and caches are excluded.
