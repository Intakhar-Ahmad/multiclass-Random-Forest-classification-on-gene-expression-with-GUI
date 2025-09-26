Multiclass RF Tkinter GUI

A Python application with a Tkinter-based GUI for multiclass Random Forest classification on tabular datasets (e.g., gene expression). The tool ingests Excel files with metadata and expression sheets, performs stratified cross-validation, and outputs performance metrics, classification reports, and visualizations.

Features

User-friendly GUI with Tkinter

Accepts Excel datasets with required sheets:

metadata (columns: SampleID, Y_multiclass)

expression (rows indexed by SampleID; features = columns)

label_mapping (optional): ClassName, ClassID

Cross-validation with configurable folds

Outputs:

metrics_summary.csv (accuracy, F1, AUC)

rf_report.txt (detailed classification report)

rf_confusion_matrix.png

rf_roc_ovr.png

rf_predictions.csv (per-sample predictions)

pca_true.png, pca_pred.png (sanity-check PCA plots)

(optional) rf_predictions_perfold.csv

Installation

Clone the repo and install dependencies:

git clone https://github.com/yourusername/Multiclass-RF-Tkinter-GUI.git
cd Multiclass-RF-Tkinter-GUI
pip install -r requirements.txt


Dependencies:

scikit-learn

pandas

numpy

matplotlib

openpyxl

Usage

Run the GUI:

python done2.py


Select your Excel file (must include metadata + expression).

Choose an output folder.

Adjust parameters: number of estimators, CV folds, and per-fold save toggle.

Click Run.

Outputs will be saved in the chosen output folder.

Example Workflow

Prepare TNBC_three_groups_multiclass.xlsx with:

metadata:

SampleID	Y_multiclass
S1	0
S2	1

expression:

	GeneA	GeneB	GeneC
S1	1.2	3.4	0.7
S2	2.1	0.8	4.5

Run the script and get:

rf_confusion_matrix.png → confusion matrix plot

rf_roc_ovr.png → ROC curves (OvR)

metrics_summary.csv → accuracy, F1, AUC summary
