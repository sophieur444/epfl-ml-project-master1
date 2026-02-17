# Project 1 — Mean Girls
EPFL — CS-433 / Machine Learning (Fall 2025)  
Repository for Class Project 1 (deadline: 2025-10-31). This README explains the project objective, repository contents, how to initialize and run the code, and how to reproduce our submission.

---

## 1. Project objective
The goal of this project is to implement basic ML methods from scratch (using only Python standard library + NumPy), apply them end-to-end on a real medical dataset (BRFSS-derived) to predict coronary heart disease (MICHD), perform exploratory data analysis and feature engineering, train/evaluate models, produce predictions for the aicrowd competition and write a concise 2‑page LaTeX report describing our findings.

Deliverables required by the course:
- implementations.py: correct implementations of the six required methods (see section 4).
- run.py (or run.ipynb): reproducible pipeline that outputs the same CSV used for our best aicrowd submission.
- reports/project1_report.pdf: the course 2‑page report (references allowed on a third page).
- GitHub repository link for code.

This repository contains all code, utilities and documentation to reproduce our results.

---

## 2. Team (authors)
- Esther Barriol ([estherbarriol](https://github.com/estherbarriol)) — esther.barriol@epfl.ch  
- Lilian Noé ([Lil-Noe](https://github.com/Lil-Noe)) — lilian.noe@epfl.ch  
- Sophie Urrea ([sophieur444](https://github.com/sophieur444)) — sophie.urreabordones@epfl.ch


---

## 3. Quick repo structure
- implementations.py — required ML implementations (primary grading target).
- run.py — reproducible pipeline (preprocessing → training/inference → submission).
- train.py — used to run and evaluate different models on training dataset.
- src/preprocess/ — folder containing files used for preprocessing the data.
- src/utils/ — folder with all useful methods.
- reports/project1_report.pdf — final 2‑page report.
- dataset/ (not committed) — place x_train.csv, y_train.csv, x_test.csv here when running locally.
- submissions.csv — most recent generated submission CSV file.
- README.md — this file.
- visualisation.py - file with code that was used to create the project graphs

---

## 4. Required implementations
All required methods are implemented in implementations.py. Each function returns (w, loss) where:
- w: final weight vector (1‑D numpy array, shape (D,))
- loss: scalar loss value corresponding to w. For regularized methods (ridge, reg_logistic_regression) the returned loss DOES NOT include the penalty term (as required).

Implemented functions:
- mean_squared_error_gd(y, tx, initial_w, max_iters, gamma)  
  Linear regression via gradient descent. MSE uses 0.5 factor (lecture convention).
- mean_squared_error_sgd(y, tx, initial_w, max_iters, gamma)  
  Stochastic gradient descent (mini-batch size 1). Shuffles dataset each epoch.
- least_squares(y, tx)  
  Closed-form least squares using numpy.linalg (but not numpy.linalg.lstsq).
- ridge_regression(y, tx, lambda_)  
  Closed-form ridge regression (lambda_ name avoids reserved word).
- logistic_regression(y, tx, initial_w, max_iters, gamma)  
  Logistic regression (y ∈ {0,1}) using gradient descent.
- reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma)  
  Regularized logistic regression (L2). Loss returned excludes penalty term.

Implementation notes:
- All vectors are 1‑D (shape (D,)), no (D,1) arrays.
- Iterative methods return only the final w and associated loss.
- Functions are documented with docstrings and expected shapes.

---

## 5. Setup (how to initialize the project)
Recommended: create a Python venv and install minimal dependencies.

1. Create & activate venv (recommended)
   - python -m venv .venv
   - source .venv/bin/activate  (Linux/macOS)  
     or .venv\Scripts\activate (Windows)

2. Install dependencies
   - pip install --upgrade pip
   - pip install -r requirements.txt
   - Optional (only for visualization): pip install matplotlib seaborn

3. Get dataset
   - Create an account using your epfl.ch email and join the competition:
     https://www.aicrowd.com/challenges/epfl-machine-learning-project-1
   - Download the three files:
     - x_train.csv
     - y_train.csv
     - x_test.csv
   - Place them (without renaming) in the repository under a directory named data/:
     data/x_train.csv  
     data/y_train.csv  
     data/x_test.csv

Important: Do not use external ML/data libraries (pandas, scikit-learn, PyTorch, TF, etc.) — project rule.

---

## 6. How to run (usage)
run.py is the final useful script. It is used to apply a chosen model to the dataset and create a .csv file of predictions.

- How to use it as it is (from repo root):
  - python run.py

Default behavior:
- run.py will create a submission CSV under the name submission.csv.
- It loads dataset and apply preprocessing steps, training and predict results of the test set.

---

## 7. Preprocessing, feature engineering & validation
Full details and exact choices are documented in reports/project1_report.pdf. Short summary:

Preprocessing
- Missing values handled by median (numerical) or mode (categorical) imputation.
- Categorical features encoded manually (one-hot for low-cardinality; ordinal mapping where meaningful).
- Consistent feature ordering and transformations are saved so inference reproduces training transforms.

Feature engineering
- Interaction features and aggregated indicators created from domain-related variables.
- Low-variance features removed; highly correlated features considered for elimination.
- Feature selection and final feature set chosen by cross-validation.

Validation
- Stratified train/validation splits and k-fold cross-validation for hyperparameter selection.
- Grid search over L2 penalty and learning rate; final hyperparameters chosen using CV score.
- Test set (x_test.csv) used only for final submission to aicrowd (leaderboard). Local estimates rely on held-out validation.

All preprocessing and selection steps are implemented in code and reproducible via run.py.

---

## 8. Reproducing the exact aicrowd submission
- The exact CSV used for our best aicrowd submission is saved at:
  submission.csv
- The link to the ai crowd submission from our team is [here](https://www.aicrowd.com/challenges/epfl-machine-learning-project-1/submissions/301780)

- To reproduce the exact CSV:
  - python run.py

- We set and expose RNG seeds (numpy) in run.py for reproducibility.

---

## 9. Testing & grading 
- implementations.py was written to match the function signatures and conventions required by the course (returns (w, loss), vector shapes, loss conventions).
- We ran the course grading tests (from the official repo) locally to validate outputs; any minor mismatches discovered were corrected.
- If the grader requires a specific entry point or script invocation, please use run.py or run the provided grading helper scripts as described.

Recommended inspection order:
1. implementations.py — verify the six required functions and docstrings.
2. run.py — see how the pipeline runs and how to reproduce the submission CSV.
3. reports/project1_report.pdf — overview of data preprocessing, modeling and results.

If you want to see intermediate artifacts (feature lists, cross‑validation results, confusion matrices), we can produce a short notebook in experiments/ summarizing them.

---

## 10. Academic integrity & course rules
- We followed the Project 1 rules: only Python standard library + NumPy used for algorithmic parts. Visualization libs are only used for plotting.
- No external datasets or code were used.
- The code and report are original work of the listed team members; references are cited in the report where external sources were consulted.

---

## 11. Contact / support
If you need additional information, want us to re-run experiments with specific seeds/configurations, or require logs for grading, contact:
- sophieur444 (GitHub): https://github.com/sophieur444  
- Email: sophie.urreabordones@epfl.ch

We are happy to provide additional logs, run extra tests, or include extra documentation if requested.

---

## 12. References
- Course page: https://epfml.github.io/cs433-2025/  
- Project instructions & grading tests: https://github.com/epfml/ML_course/tree/main/projects/project1  
- AICrowd contest: https://www.aicrowd.com/challenges/epfl-machine-learning-project-1  
- BRFSS dataset background: https://www.cdc.gov/brfss/annual_data/annual_2015.html

---

Thank you for reviewing our submission.

[LaTex Report](https://www.overleaf.com/project/68d55148d4da193b9416346f)
