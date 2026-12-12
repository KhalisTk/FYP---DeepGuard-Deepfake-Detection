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
