# Telecom Customer Intelligence

## Project Overview
Telecom Customer Intelligence is a Machine Learning project designed to analyze telecom customer data, predict customer churn, discover customer segments, identify service associations, and generate business recommendations.

The project uses Python and several Machine Learning techniques to transform raw telecom data into actionable business insights.

## Project Objectives
- Clean and prepare telecom customer datasets.
- Perform Exploratory Data Analysis (EDA).
- Predict customer monthly bills using Regression.
- Predict customer churn using Classification.
- Optimize machine learning models using Hyperparameter Tuning.
- Segment customers using Clustering algorithms.
- Discover relationships between telecom services using Association Rules.
- Integrate customer segments with churn information.
- Generate data-driven business recommendations.

## Project Structure

```text
Telecom_Customer_Intelligence/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── part1_data_cleaning/
│   ├── part2_regression/
│   ├── part3_classification/
│   ├── part4_model_tuning/
│   ├── part5_clustering/
│   ├── part6_association/
│   ├── part7_integration/
│   ├── part8_business_report/
│   └── utils/
│
├── tests/
│
├── models/
│
├── outputs/
│
├── main.py
├── requirements.txt
└── README.md
```

## Project Parts

### Part 1: Data Cleaning and EDA
- Data loading and inspection.
- Missing value analysis and handling.
- Duplicate detection.
- Outlier detection.
- Exploratory Data Analysis.
- Data quality reporting.

### Part 2: Regression
- Simple Linear Regression.
- Multiple Linear Regression.
- Model evaluation using R², RMSE, and MAE.
- Coefficient analysis.
- Residual analysis.

### Part 3: Classification
- Customer churn prediction.
- Training multiple classification algorithms.
- Model evaluation and comparison.
- Feature importance analysis.
- Business cost comparison.

### Part 4: Model Tuning
- Cross-validation.
- Grid Search.
- Randomized Search.
- Hyperparameter optimization.
- Final model evaluation.

### Part 5: Customer Segmentation
- Data preprocessing and scaling.
- K-Means clustering.
- Hierarchical clustering.
- DBSCAN clustering.
- Principal Component Analysis (PCA).
- Customer profiling and segment recommendations.

### Part 6: Association Rules
- Market basket preparation.
- Service frequency analysis.
- Apriori algorithm.
- Association rule generation.
- Bundle recommendations.

### Part 7: Integration
- Merge customer segments with customer data.
- Analyze churn rates by segment.
- Compare customer features across segments.

### Part 8: Business Report
- Churn insights.
- Billing insights.
- Segmentation insights.
- Bundle insights.
- Final business recommendations.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- MLxtend
- Joblib
- Pytest

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd Telecom_Customer_Intelligence
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the main script:

```bash
python main.py
```

Individual project scripts can also be executed from the project root.

## Running Tests

Run all tests:

```bash
python -m pytest tests -v
```

## Outputs
The project generates:
- Data quality reports.
- Exploratory analysis charts.
- Regression evaluation results.
- Classification evaluation metrics.
- Tuned machine learning models.
- Clustering visualizations and customer profiles.
- Association rules and bundle recommendations.
- Integrated customer segment reports.
- Business recommendations.

## Author
Mohamed Attia Saad

Junior Machine Learning Engineer | AI Engineer

Alexandria, Egypt

## Project Status
The project includes eight analytical parts covering data preparation, machine learning, customer segmentation, association analysis, integration, and business reporting.

The main execution pipeline and final testing are subject to validation.
