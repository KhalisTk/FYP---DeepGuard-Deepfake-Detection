Yes, you can remove explain_video.py without breaking anything. Nothing imports it: not the pipeline (steps 1–9) and not the bot. It's a standalone tool you run by hand on a single video.

It's what made the "why" pictures for your manual tests, like the OpenArt fake and the Pexels videos. For one video it shows:

the face, person and optical-flow crops
the motion, CLIP-change and curvature graphs
the bar chart of which model pushed the score towards FAKE or REAL
the feature table compared with typical values

I'd keep it if:

your report or slides use any of those pictures. Keeping the script shows how they were made.
you plan to demo the system in your presentation or viva. It's the quickest way to explain a decision live.

It's safe to remove if you won't use those pictures or demo it. Nothing else changes.

i just want to upload into github the main codes needed to create the model i dont need all the other stuff

I made a smaller zip, DeepGuard_code.zip, with only the code that builds the model. It has 19 .py files and a new short README. I checked that every file it imports is included and that they all compile.

What's in it:

Steps: import_previous.py and step1 to step7, which take you from the raw videos to the trained model and the test report.
Files those steps need: config.py, utils.py, splits_v3.py, swapsplit.py, data.py, data_v3.py, engine.py, model.py, faces.py, features.py, fusion_v3.py.
README: the model design, the run order and the list of datasets.

What's left out:

step8 and the WhatsApp bot (infer.py, bot/).
step9 and explain_video.py.
add_testvid.py and all the get_*.py download scripts.

None of the steps you uploaded need these.

Correction: earlier I said RAVDESS and LAV-DF weren't part of v3. That was wrong: they provide some of the real training and validation videos. They're listed in the new README.

To upload, unzip DeepGuard_code.zip and open the DeepGuard folder. On your repo page, click "uploading an existing file", drag in everything from that folder, and click Commit changes.

DeepGuard code
ZIP

can u change these into just what it is ? or the name - 1

I've renamed the step files to plain names in a new DeepGuard_code.zip. I couldn't use numbers in front, like 1_prepare_data.py. Some step files load each other by name, and Python can't load a file whose name starts with a number.

Old	New
step1_prepare_data.py	prepare_data.py
step2_whatsapp_sim.py	whatsapp_sim.py
step3_extract_faces.py	extract_faces.py
step4_extract_features.py	extract_features.py
step5_train_branches.py	train_branches.py
step6_fuse_calibrate.py	fuse_calibrate.py
step7_evaluate.py	evaluate.py

I updated every place inside the code that used the old names and checked that everything still compiles. The README now lists the run order (1–8), so the order isn't lost.

Your Colab notebook still runs the old step... names from the Drive zip. Keep using Drive for Colab; this renamed version is just for GitHub.

DeepGuard code
ZIP

how do i upload into github?

First, check your repo still exists and is empty, then:

1. Unzip on your laptop

Download DeepGuard_code.zip from this chat.
Right-click it → Extract All → Extract.
Open the new folder, then the DeepGuard folder inside it. You should see README.md and the .py files.

2. Open the upload page

Go to https://github.com/KhalisTk/FYP---DeepGuard-Deepfake-Detection
If the repo is empty, click the blue link "uploading an existing file" (in the "Quick setup" box).
If it already has files, click Add file (top right) → Upload files.

3. Drag the files in

In the DeepGuard folder, press Ctrl + A to select all 20 files.
Drag them onto the GitHub page, where it says "Drag files here".
Wait until every file shows in the list below.

4. Save

Scroll down. In the first box, type a message like DeepGuard v3 code.
Leave "Commit directly to the main branch" selected.
Click the green Commit changes button.

Refresh the repo page and you'll see the files, with the README shown underneath.

To change a file later, open it on GitHub and click the ✏️ pencil icon. Or upload a new version with the same name; it replaces the old one.

can u give me the code to add . data dictionary in the readme

I've added a Data dictionary section to the README, with the column names and values taken from the code. It describes:

The video list: one row per video, with video_id, path, label (0 = real, 1 = fake), dataset, group (the person the split is made on), split, scenario, generator, category and holdout.
The 4 video versions: original, WhatsApp SD, WhatsApp HD and forwarded, with their compression settings.
What each model takes in: 16 face crops, 15 optical-flow images, 16 × 512 CLIP features and 37 trajectory features.
The per-video results file: each model's score and the bot's answer (FAKE / UNSURE / REAL / CANNOT).
The other outputs: the summary CSV, fusion.json and the report.

To put it on GitHub:

If you've already uploaded: open your repo, click README.md, then the ✏️ pencil icon. Select everything (Ctrl + A), delete it, and paste in the whole new README.md. Then click Commit changes.
If you haven't uploaded yet: use the updated DeepGuard_code.zip, which already has the new README inside.
README
Document
·MD
DeepGuard code
ZIP



README
 · MD
# DeepGuard v3: human-centric deepfake video detection
 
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
