# DeepGuard: human-centric deepfake video detection
 
Final Year Project. DeepGuard checks videos of people (talking, moving, full body) and answers
**FAKE / UNSURE / REAL**. It is built for a bilingual (English / Bahasa Melayu) WhatsApp bot for elderly users.
This repository holds the code that builds and evaluates the model. Datasets, trained weights and results are not
included.
 
## Model: 3 branches + fusion
| Branch | Input | Model |
|---|---|---|
| Face | 16 face crops (MTCNN, 224 px) | ResNet-18 + Bi-LSTM + attention |
| Motion | person crops (Faster R-CNN) → 15 optical-flow images (Farneback) | ResNet-18 + Bi-LSTM + attention |
| Appearance | person crops → frozen CLIP ViT-B/16 embeddings + frame differences + trajectory step size and curvature | Bi-LSTM + attention + MLP |
| Fusion | the three branch scores | logistic regression (with face / without face) |
 
The decision thresholds are chosen on validation videos at WhatsApp quality only: FAKE above one threshold,
REAL below another, UNSURE in between. Test results are never used to tune anything.
 
## Run order (Google Colab, GPU)
1. `import_previous.py`: bring in the earlier face model (once)
2. `prepare_data.py`: list the videos and split them 70 / 15 / 15 by person
3. `whatsapp_sim.py`: make WhatsApp-compressed and forwarded copies
4. `extract_faces.py`: face crops
5. `extract_features.py`: person crops, optical flow, CLIP features
6. `train_branches.py`: train the motion and appearance branches, score the face branch
7. `fuse_calibrate.py`: fit the fusion and choose the thresholds on validation videos
8. `evaluate.py`: test-set report (AUC, accuracy, precision, recall, F1, EER, confusion matrix)
 
All paths and settings are in `config.py`.
 
## Supporting files
`config.py` settings · `splits_v3.py`, `swapsplit.py` person-level split rules · `faces.py` face crops ·
`features.py` person crops, flow, CLIP · `model.py` networks · `data.py`, `data_v3.py` data loading ·
`engine.py` face scoring · `fusion_v3.py` fusion, thresholds and decision rule · `utils.py` helpers
 
## Datasets (not included; research and non-commercial use only)
Celeb-DF v2 · DeepFakeDetection (DFD) · FaceForensics++ c23 · DF26 · SynthForensics · TT-DF ·
RAVDESS and LAV-DF real clips · own WhatsApp test clips (with consent).
Splits are by person, so nobody appears in both training and testing, and some generators are held out for
testing only.
 
## Data dictionary
 
### Video list: `<dataset>_manifest.csv` (made by `prepare_data.py`, one row per video)
| Column | Type | Meaning | Example / values |
|---|---|---|---|
| `video_id` | text | Unique name of the video, built from its folder and file name | e.g. `<folder>__<file name>` |
| `path` | text | Video file, relative to the data folder | `<dataset folder>/…/<file>.mp4` |
| `label` | 0 / 1 | Ground truth | `0` = real, `1` = fake |
| `dataset` | text | Source dataset | e.g. `celeb`, `dfd`, `ffpp`, `df26`, `df26_unseen`, `synthforensics`, `ttdf` |
| `group` | text | Person or source video; the split is made on this, so one person is never in two splits | a person or source-video ID |
| `split` | text | Which set the video belongs to | `train`, `val`, `test` |
| `scenario` | text | Sub-folder or scene type inside the dataset | e.g. `Celeb-real`, `Celeb-synthesis` |
| `generator` | text | Fake-making method (empty for real videos) | e.g. `Deepfakes`, `FaceSwap`, `MagicDance` |
| `category` | text | Kind of video | `talking`, `full_body`, `everyday` |
| `holdout` | 0 / 1 | `1` = generator never seen in training (test only) | `0` / `1` |
 
### Video versions (made by `whatsapp_sim.py`)
| Version | Meaning |
|---|---|
| `orig` | Original file |
| `wa_sd` | WhatsApp standard quality: 480p, CRF 28–33, max 1000 kbps |
| `wa_hd` | WhatsApp HD quality: 720p, CRF 23–27, max 2500 kbps |
| `wa_fwd` | Forwarded copy: the `wa_sd` settings applied a second time |
 
### Model inputs (made by `extract_faces.py` and `extract_features.py`)
| Input | Shape | Used by |
|---|---|---|
| Face crops | 16 × 224 × 224 RGB | Face branch |
| Optical-flow images (direction in red / green, speed in blue) | 15 × 224 × 224 | Motion branch |
| CLIP ViT-B/16 embeddings (`<video_id>.npy`) | 16 × 512 | Appearance branch |
| Trajectory features: 15 step sizes, 14 curvatures, 8 summary statistics | 37 | Appearance branch |
 
### Results per test video: `results/test_per_video.csv` (made by `evaluate.py`)
| Column | Type | Meaning |
|---|---|---|
| `dataset`, `video_id`, `label`, `category`, `holdout`, `generator` | | Copied from the manifest |
| `quality` | text | `original`, `whatsapp` or `forwarded` |
| `version` | text | Which version was scored (`orig`, `wa_sd`, `wa_hd`, `wa_fwd`) |
| `person` | true / false | Whether a person was found in the video |
| `face`, `motion`, `appearance` | 0–1 | Each branch's probability that the video is fake (`face` is empty when no face was found) |
| `v1_p`, `v2_p`, `v3_p` | 0–1 | Probability of fake from each model version (v3 = fused score) |
| `v1_bot`, `v2_bot`, `v3_bot` | text | The bot's answer: `FAKE`, `UNSURE`, `REAL`, or `CANNOT` (no face or person to check) |
 
### Other outputs
| File | Contents |
|---|---|
| `results/test_summary.csv` | One row per group × quality × model: AUC, accuracy, balanced accuracy, precision, recall, specificity, F1, EER, confusion counts (TN, FP, FN, TP) and bot answer shares |
| `models/fusion.json` | Fusion weights (with face / without face), the bot's FAKE and REAL thresholds, the safety-rule threshold and the validation-chosen single cut-off |
| `results/REPORT_v3.md` | Readable test report with the tables above |
