# MedSight AI

Local research viewer for frontal chest radiographs. This prototype has no clinical clearance. Do not use it to diagnose, rule out disease or prioritize patient care. Use only de-identified data, including any text embedded in images.

## Run locally

Use Python 3.11–3.13 with curl on PATH. From the project root in an isolated environment run

```shell
python -m pip install -r requirements.txt
python -m scripts.fetch_weights
python -m scripts.chest_sample
python -m streamlit run app/main.py --server.address 127.0.0.1
python -m uvicorn app.api.routes:app --host 127.0.0.1 --port 8000
```

Run the last two commands in separate terminals. On Windows, use a virtual environment named .venv in the project root. Double-click Start-MedSight.cmd there to start both services. Select an example and click **Analyze Case**, or upload a frontal PNG, JPEG or single-frame chest CR/DX DICOM. Both CT viewers are display-only. See the DICOM series requirements below. Raster uploads require the user to verify modality, view and orientation. Unsupported DICOM codecs can fail to decode.

The API accepts multipart POST /api/analyze. Omitting the file selects ChestMNIST validation example 0. Check image_source before interpreting an API response. Each label includes its 7 × 7 positive activation map, calibrated score, review cutoff, note assertion and citation. The API returns anatomical pixel counts. The viewer shows the actual masks. GET /api/config lists class-specific cutoffs. Legacy status fields SUPPORTED and REJECTED mean above and below a research cutoff only.

## Image analysis

* [TorchXRayVision](https://mlmed.org/torchxrayvision/models.html) CheXpert DenseNet-121, CPU inference. The shared pipeline resizes grayscale pixels to 224 × 224 and maps intensities to [-1024, 1024]. The raw score is sigmoid of the classifier logit before operating-point normalization. Seven labels overlap with ChestMNIST.
* The activation map weights the last rectified feature maps by the selected linear head. Its unrectified spatial mean plus bias recovers the logit. The display clips negative contributions and scales each map separately. No lesion boxes or spatial accuracy claims are inferred.
* [ChestX-Det](https://github.com/Deepwise-AILab/ChestX-Det-Dataset) PSPNet receives a 512 × 512 input. Lung and heart masks use a zero logit cutoff and nearest-neighbor resizing. They describe anatomy. The Montgomery benchmark evaluates combined lung masks only. Heart and individual lung masks still need separate evaluation.
* Invalid inputs, missing calibration and missing weights stop inference. There are no preset image scores. The old fixed-prior confidence and OR gate utilities are unused in this workflow.

## Reproduce the benchmark

Run `python -m scripts.evaluate` to regenerate [the calibration profile and metrics](data/chest_metrics.json). Run `python -m pytest -q` after downloading the models and examples. The sample downloader uses byte ranges against a pinned [ChestMNIST 224 mirror](https://huggingface.co/datasets/danjacobellis/chestmnist_224) with [MedMNIST label order](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py). It stores the first 1,000 validation and 1,000 test images in ignored data/raw files. Respect [MedMNIST](https://medmnist.com/) and source dataset terms. Record order may cause selection bias.

For each label, logistic regression on validation logits fits Platt scaling. A validation F1 maximum selects an exploratory review cutoff. Both are frozen before test scoring. Exact decoded-image overlap is checked. The mirror lacks patient identifiers for independent checks. The labels originate from report mining and are imperfect. Small positive counts and distribution shift limit calibration. Neither clinical performance nor segmentation quality follows from this test. Lower Brier is better. AUROC measures ranking. AP summarizes precision and recall.

## Notes and references

Clause rules identify explicit affirmation, negation, uncertainty and conflicts. Rules can misread complex phrasing. Notes and reference text never change classifier scores. A local TF-IDF index retrieves seven curated background summaries from the [Fleischner Society glossary](https://pmc.ncbi.nlm.nih.gov/articles/PMC10902601/) and [Clinical Methods](https://www.ncbi.nlm.nih.gov/books/NBK355/). Reports use constrained templates with source links. This small library cannot answer arbitrary clinical questions.

Optional **Summarize reference** sends the retrieved public title and passage to Gemini only when clicked. Set GEMINI_API_KEY and optionally GEMINI_MODEL in a local untracked .env. Generated text can be wrong and is excluded from scoring and exported reports. All primary functions work offline after setup.

## External lung segmentation benchmark

The Evaluation tab reports the overlap between PSPNet predictions and manual lung outlines from the [NLM Montgomery dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC4256233/). The downloader uses a [pinned public mirror](https://huggingface.co/datasets/Famatsu123/montgomery-shenzhen-tuberculosis-cxr/tree/4f02780016fe097c1f0919b14909ef50f261d5d1/MontgomerySet). Review the source dataset terms before use. Only aggregate results belong in version control.

From the project root with the models installed, run

```shell
python -m scripts.montgomery
python -m scripts.evaluate_lungs
```

The first command downloads 138 images and 276 manual masks under data/raw. The second computes Dice and intersection over union for each image, then writes the unweighted means and percentile intervals from 5,000 image-level bootstrap resamples to data/lung_metrics.json. If interrupted, add --resume to the second command only when the data, model and scoring code are unchanged.

The benchmark uses the existing zero-logit cutoff and 512 × 512 model grid. Manual masks are resized by nearest neighbor. Taking the union of the two lungs avoids ambiguity in side naming but cannot detect swapped sides. This score does not measure heart segmentation, disease classification, lesion localization or clinical performance. Training-set overlap with the pretrained model has not been independently audited.

The ChestMNIST table includes 95% Wilson intervals for sensitivity and specificity at the frozen cutoffs. They treat images as independent and exclude variation from fitting cutoffs.

## Local CT display

Choose **DICOM CT viewer** and select a complete de-identified series together. Remove identifying metadata and embedded text first. The viewer accepts 2–512 uncompressed little-endian, single-frame CT files (16-bit MONOCHROME2, linear HU scaling) up to 300 MiB total and 100 million voxels. It requires standard axial orientation, square pixels, a shared frame of reference, consistent in-plane position and uniform slice spacing. Slices are sorted by patient Z position. Missing slices at regular intervals cannot be detected. The viewer applies the selected window for display. It does not analyze CT or send it to the X-ray models.

## Docker Compose

After downloading model weights and example data on the host, use a Linux container engine and run

```shell
docker compose build medsight-app
docker compose up -d --wait
docker compose ps
```

The dashboard and API share the CPU image and mount data and model weights read-only. Open http://127.0.0.1:8501 and http://127.0.0.1:8000/docs. Only the dashboard receives optional Gemini settings at runtime. Stop both services with `docker compose down`. Health checks confirm HTTP availability. Use **Analyze Case** on an example to exercise the models.

| Purpose | Command |
|---|---|
| Activate environment | `.\.venv\Scripts\Activate.ps1` |
| Run complete project | `python launch.py` |
| Run tests | `python -m pytest -q` |
| Install dependencies | `python -m pip install -r requirements.txt` |
| Download AI models | `python -m scripts.fetch_weights` |
| Download sample X-rays | `python -m scripts.chest_sample` |