# SMRITI Datasets Registry & Licences

> Per `SMRITI_PROTOTYPE_PLAN.md` §5 and §9: all dataset links and licences are verified before downloading, and research-only restrictions are noted explicitly.

## 1. Core Anomaly & Crime Surveillance Datasets

| Dataset | Verified Source / Mirror | Licence / Usage Terms | Status in Prototype | Notes |
|---|---|---|---|---|
| **UCF-Crime (Kaggle Mirror)** | `kagglehub.dataset_download("minhajuddinmeraj/anomalydetectiondatasetucf")` (Mirror of UCF CRCV Anomaly Detection Dataset: https://www.crcv.ucf.edu/projects/real-world/) | Kaggle mirror lists "Unknown". Original UCF-Crime (Sultani et al., CVPR 2018) is distributed strictly for **academic/research use only**; videos originate from YouTube/LiveLeak and carry third-party copyright. Non-commercial research only. | **Primary training & eval dataset** | 13 crime classes (`Abuse`, `Arrest`, `Arson`, `Assault`, `Burglary`, `Explosion`, `Fighting`, `RoadAccidents`, `Robbery`, `Shooting`, `Shoplifting`, `Stealing`, `Vandalism`) + `NormalVideos`. |
| **XD-Violence** | Project page: https://roc-ng.github.io/XD-Violence/ (Code/wrappers MIT; raw videos via author OneDrive/Baidu links) | **Academic/research use only**; requires citation of Wu et al. (ECCV 2020) and adherence to privacy/non-malicious constraints. | Documented (optional expansion / cross-dataset test) | ~4,754 untrimmed videos across 6 classes (`Abuse`, `Car Accident`, `Explosion`, `Fighting`, `Riot`, `Shooting`) + Normal. |
| **CCTV-Fights** | NTU ROSE Lab (Perez et al., ICIP 2019): https://rose1.ntu.edu.sg/dataset/cctvFights/ | **Academic research only**; redistribution of raw videos restricted. | Documented (optional fight benchmark) | ~1,000 real CCTV & mobile fight videos with temporal annotations. |
| **RWF-2000** | Official GitHub: https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection (Cheng et al., ICPR 2020) | **Non-commercial academic use only**; explicit ban on modification, redistribution, or commercial use without SMIIP Lab approval. | Documented (optional fight cross-dataset test) | 2,000 surveillance-style clips (1,000 Fight / 1,000 NonFight). |
| **ShanghaiTech Campus / CUHK Avenue / UCSD Ped1-Ped2** | ShanghaiTech: https://svip-lab.github.io/dataset/campus_dataset.html ; Avenue: http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html ; UCSD: http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm | **Academic/research use only**. | Documented (normal footage & fixed-camera test) | Fixed-camera campus scenes; strong negative/normal test footage. |

## 2. Specialist Object Datasets (Fire/Smoke & Weapons)

| Dataset | Verified Source / Mirror | Licence / Usage Terms | Notes |
|---|---|---|---|
| **D-Fire** | GitHub: https://github.com/gaia-solutions-on-demand/DFireDataset (Kaggle mirror: `phylake1337/fire-dataset` / CC0 mirrors) | Repository code under **MIT**; dataset images primarily **CC0 / Public Domain** (check individual mirrors). | >21,000 fire & smoke images in YOLO format; strong baseline for YOLOv8 fire/smoke detector. |
| **FASDD** | Flame and Smoke Detection Dataset (ScienceDB / GitHub) | **CC BY 4.0** / academic research. | Multi-source fire & smoke imagery across surveillance and aerial views. |
| **Granada/Olmos Weapon Dataset** | University of Granada (Olmos et al., Neurocomputing 2018): https://sci2s.ugr.es/weapons-detection | **Academic research only**. | Handgun detection images in YOLO/Pascal VOC format. |
| **Roboflow Universe Fire / Weapon Sets** | https://universe.roboflow.com | Varies per dataset (CC BY 4.0 / Public Domain / ODbL) — must verify per workspace before download. | Useful for hard negatives (phones, tools, red lights). |

## 3. Compliance & Privacy Notes
- All public datasets listed above are **research benchmarks**, not Indian ICCC street camera feeds.
- **No face recognition or person re-identification** is built into SMRITI.
- Production deployment in Ahmedabad ICCC requires licensed or authority-owned pilot footage and explicit retention/privacy approval.
