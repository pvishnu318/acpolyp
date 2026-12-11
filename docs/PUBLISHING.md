# Publishing checklist (Phase XX, step 85)

These steps need the owners' GitHub, Zenodo and Hugging Face accounts. Status: steps 1 to 5 are done (see each heading); repeat 2 to 5 for a new release.

## 0. What may and may not be published

| Item | Publish? | Why |
|---|---|---|
| Code, tests, configs, split id lists, paper and report sources, figures | Yes (MIT) | Figures contain a few attributed Kvasir frames as illustrative panels; see `docs/LICENSING.md` |
| Kvasir / Kvasir-SEG images | **No** | Not redistributable; the downloader fetches them from Simula |
| `model.safetensors` (107 MB) | Hugging Face only, with a research-only licence | Weights trained on Kvasir inherit the research and education restriction |
| `data/`, `outputs/runs/`, caches | **No** | Large and derived from the dataset (already git-ignored) |

If you want a commercial product, ask Simula for written permission first (contact on https://datasets.simula.no/kvasir/).

## 1. Fill in the placeholders

Done: authors, affiliation, ORCID and the repository URL (https://github.com/pvishnu318/acpolyp) are filled in
`CITATION.cff`, `.zenodo.json`, `LICENSE`, `paper/main.tex` and `report/main.tex`, and the PDFs are rebuilt.
The first commits carry the placeholder identity "ACPolyp author"; commits from now on use the first author's name.

## 2. Run the gate

```bash
python scripts/prepublish_check.py
```

It must print `OK`. It fails on placeholders, tracked data or weights, files over 20 MB, secrets and uncommitted changes.
Commit the placeholder edits first.

## 3. GitHub (done: `main` and tag `v1.0.0` are pushed to https://github.com/pvishnu318/acpolyp)

Create an empty public repository named as in `CITATION.cff` (no README, no licence, so the history pushes cleanly), then:

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USER/acpolyp.git
git push -u origin main
git tag v1.0.0
git push origin v1.0.0
```

The branch is `main`.

## 4. Zenodo (DOI for the code)

1. Sign in to https://zenodo.org with GitHub and switch the repository on under Account, GitHub.
2. On GitHub, open Releases, Draft a new release, choose the existing tag `v1.0.0` and publish it (a bare tag does not trigger Zenodo). Zenodo archives it and reads `.zenodo.json` / `CITATION.cff`.
3. Done for v1.0.0 (2026-11-03, DOI 10.5281/zenodo.23906296) and v1.0.1 (2026-12-10, DOI 10.5281/zenodo.25060970, after the verified fresh-clone reproduction). The concept DOI 10.5281/zenodo.23906295 always resolves to the latest version.
4. Copy the DOI badge into the top of `README.md` and the DOI into `CITATION.cff`, commit, push.

## 5. Hugging Face (weights and model card) (done: https://huggingface.co/VishnuRuthlessCoder/acpolyp-v1, gated with manual approval)

```bash
pip install -U huggingface_hub
huggingface-cli login
huggingface-cli repo create acpolyp-v1 --type model
cp docs/HF_MODEL_CARD.md outputs/artifacts/acpolyp-v1/README.md
huggingface-cli upload YOUR_USER/acpolyp-v1 outputs/artifacts/acpolyp-v1 .
```

Do not paste your token into chat, scripts or the repository; `login` stores it locally.
Then, on the model page, open Settings and enable **Gated model** (access requests, manual approval) so every user
must accept the research-only terms before downloading. Newer `huggingface_hub` versions name the CLI `hf`
(`hf auth login`, `hf repos create`, `hf upload`); the old `huggingface-cli` name may print a deprecation notice.

## 6. After publishing

* Put the three links (GitHub, Zenodo DOI, Hugging Face) into the README header.
* Verify from a clean machine: `git clone`, create a venv, `pip install -r requirements.txt`, `pytest`.
  The full pipeline was re-run from a fresh clone for v1.0.1 (about 7 h; `docs/REPRODUCTION.md`): 261 of 279 paper numbers bit-identical, the rest within 0.01.
* Do not describe the project as a clinical tool, a state-of-the-art result or a working improvement from contour
  guidance. The supported claims are the audit, the null result, calibration and the conformal analysis.
