Fetal Health Analysis

Which fetal heart rate (FHR) markers differ between normal and abnormal labour outcomes? This project explores the question with two cardiotocography (CTG) datasets: one labelled by experts and one with measured neonatal blood values.

This is a student data analysis project. It is not a clinical tool and must not be used for medical decisions.

Hypotheses
Abnormal short-term variability, prolonged decelerations and severe decelerations differ between the Normal, Suspect and Pathological classes.
FHR patterns differ between newborns with pH < 7.15 (acidemia) and pH ≥ 7.15.
A combination of reduced short-term variability and deceleration rate discriminates acidemia better than either marker alone.

Data
Dataset	Records	Outcome
CTU-UHB Intrapartum CTG Database	552 raw recordings with clinical data	Umbilical artery pH
Fetal Health Classification (Kaggle)	2126 (2113 after removing duplicates)	

The datasets define their markers differently, so they are analysed separately and compared only descriptively.

Project structure
.
├── Exploration_cleaning.ipynb   # loading, feature extraction, cleaning
├── Eda.ipynb                    # exploratory analysis
├── Hypothesis_testing.ipynb     # tests for the three hypotheses
├── ctu_utils.py                 # CTU-UHB readers, features, plots, data loading
└── data/
    ├── raw/
    │   ├── ctu-uhb-ctgdb-1.0.0/          # .hea and .dat files
    │   └── fetal_cardio/fetal_health.csv
    └── processed/                        # created CSV files
How to run
Install the dependencies:
bash
pip install numpy pandas scipy matplotlib seaborn statsmodels scikit-learn jupyter
Download both datasets and place them as shown above.
Create the data/processed/ folder if it does not exist.
From the project root, run the notebooks in this order:
Exploration_cleaning.ipynb (writes clinical_ctu_chb.csv and ctg.csv)
Eda.ipynb
Hypothesis_testing.ipynb

Method

CTU-UHB features are computed from the last 30 minutes of the first stage of labour, or of the recording where no second stage is marked. Zero FHR values are treated as missing, and gaps of up to 10 seconds are interpolated.

Feature	Definition used here
Baseline	Median FHR of the window
Short-term variability	Mean absolute change between consecutive 1-second means
Long-term variability	Mean FHR range within 1-minute blocks
Deceleration / acceleration	At least 15 bpm below / above baseline for at least 15 s
Prolonged deceleration	Deceleration of at least 120 s

Statistical tests: Kruskal-Wallis, chi-square and a permutation test (H1); Mann-Whitney U with Holm correction (H2); AUC with bootstrap confidence intervals (H3).

Results

H1: supported. All three markers differed between classes (p < 0.05). The effect was large for abnormal short-term variability and moderate to large for prolonged decelerations (present in 4% of normal, 5% of suspect and 54% of pathological records). Severe decelerations occur in only 7 records.

H2: supported for two of five markers. Long-term variability and deceleration rate were higher in the acidemic group, both with small effects. Short-term variability narrowly missed significance. Baseline and acceleration rate showed no significant difference.

H3: not supported.

Score	AUC
Reduced short-term variability	0.425
Deceleration rate	0.625
Combination	0.555

The combination did worse than deceleration rate alone, because short-term variability was not reduced in acidemic newborns.

Overall: the markers were clearly associated with expert CTG classes, but only weakly with measured acidemia.

Limitations
The Kaggle classes are expert readings of the CTGs, so their association with CTG markers is expected.
pH is measured at birth, while the CTU-UHB features exclude the second stage of labour.
Artefact handling is limited to zeros and short gaps.
Feature detection rules are simplified and not clinically validated.
Several subgroups are very small.
CTU-UHB data on PhysioNet, https://doi.org/10.13026/C22013 (Open Data Commons Attribution License v1.0).
Ayres-de-Campos D, Bernardes J, Garrido A, Marques-de-Sá J, Pereira-Leite L. SisPorto 2.0: a program for automated analysis of cardiotocograms. Journal of Maternal-Fetal Medicine. 2000;9(5):311-318.
Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation. 2000;101(23):e215-e220.
