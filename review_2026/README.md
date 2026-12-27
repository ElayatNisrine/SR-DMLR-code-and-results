# 2026 revision: scripts and results

| File | Purpose | Article |
|---|---|---|
| `../blockaudit/src/blockaudit/localise.py` | Localisation audit (Algorithm 1): distance-correlation grouping, DCR and DOMIAS per group, permutation tests, Holm; unit tests in `blockaudit/tests/test_localise.py` | Sections 2.6, 3.2 |
| `replication_clinique.py` → `results/replication_clinique.csv` | Clinical localisation, 100 seeds per dataset: flag rate, precision and recall of the flagged cluster, oracle with both attacks and Holm, complete-record audit, TPR at 5% FPR, null control | Section 3.2, Table 4 |
| `step68_optionA_pilot.py` → `results/step68_optionA_pilot_clinical.csv` | Pilot in which the auditor must also find its own columns (Wasserstein matching) | Sections 2.6, 3.2 |
| `step70_face_person_level.py` → `results/step70_face_person_level.csv` | Facial audit with person-level splits and person-level permutations, including the null control | Section 3.5 |
| `../sr_dmlr_kdef/scripts/step22_face_features_kdef.py` | KDEF face extraction (MTCNN + FaceNet) and person identifiers | Section 2.1 |

Run `replication_clinique.py REPO 100` and `step68_optionA_pilot.py` from the repository root;
run `step70_face_person_level.py` from `sr_dmlr_kdef/scripts/`, where the features and `step41_dump/` are produced.
