# Predicting Hospital Readmission Risk via Latent Variable Analysis of Patient Pathways

## Overview

This project aims to develop a predictive model for hospital readmission risk using latent variable analysis of patient pathways.  By analyzing patient data, we identify underlying latent factors contributing to readmission and build a model to predict the likelihood of readmission for individual patients. This allows for proactive interventions targeted at high-risk patients, ultimately leading to improved patient outcomes and reduced healthcare costs.  The analysis includes data preprocessing, latent variable extraction (e.g., using PCA or Factor Analysis), model training, and performance evaluation.


## Technologies Used

This project utilizes the following Python libraries:

* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn


## How to Run

1. **Install Dependencies:**  Ensure you have Python 3 installed. Navigate to the project directory in your terminal and install the required libraries using pip:

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Script:** Execute the main script using:

   ```bash
   python main.py
   ```


## Example Output

The script will print key analysis results and metrics to the console, including model performance indicators (e.g., AUC, precision, recall).  Additionally, the script generates several visualization files (e.g., plots showing the distribution of latent variables, model performance curves) saved in the `output` directory.  These visualizations aid in understanding the model's performance and the underlying factors contributing to readmission risk.  The exact file names and contents will depend on the specific analysis performed.