# Source data

No source record and no feature derived from an individual record is distributed here.
Obtain each dataset from its provider, under its own terms of use, and place it under `sr_dmlr/raw/`:

| Folder | Dataset | Provider | Expected content |
|---|---|---|---|
| `raw/abide/` | ABIDE-I, Preprocessed Connectomes Project (CC200, `filt_global`) | http://preprocessed-connectomes-project.org/abide/ | `Phenotypic_V1_0b_preprocessed1.csv` and one folder per diagnostic group with the `*.1D` ROI time series |
| `raw/kdef/` | Karolinska Directed Emotional Faces, KDEF (Lundqvist, Flykt and Öhman, 1998) | https://kdef.se/ (registration and terms of use) | `KDEF/<person folder>/*.JPG`; only the 980 front-view images (angle code `S`) are used |
| `raw/engagnition/` | Engagnition (Kim et al., Scientific Data 11:299, 2024, doi:10.1038/s41597-024-03132-3) | link given in the data descriptor | one folder per condition containing the `P*` participant folders |

Then run, from `sr_dmlr/`:

```
python scripts/step1_features.py raw      # features/abide.npz, emotion.npz, engagement.npz
python ../sr_dmlr_kdef/scripts/step22_face_features_kdef.py   # features/emotion_facenet.npz and emotion_dupgroups.npy (KDEF, MTCNN + FaceNet/VGGFace2)
```

The `features/` folder created by these steps contains individual-level derived data and must not be redistributed.


## Article version

The article uses KDEF as the facial source (folder `sr_dmlr_kdef/`). The scripts in `sr_dmlr/` belong to an
earlier version that used ASD Emotions and are kept only for the record. The 2026 revision scripts are in
`review_2026/` (see `review_2026/README.md`).
