# Happiness Analysis: Internet Use and Well-being among Caregivers (ESS11)

## Project Overview
This project investigates the relationship between internet use frequency and subjective happy levels specifically among **caregivers** (individuals who take care of family or friends). 

Using the **European Social Survey Round 11 (2023)** data, the analysis employs:
- **Statistical Testing**: ANOVA and Chi-square tests.
- **Regression Models**: Multiple Linear Regression (OLS).
- **Machine Learning**: Optimized Random Forest Regressor for feature importance.
- **Interactive Dashboard**: A Dash-based web application for dynamic data visualization.

Since the original data is too large; please download it from the ESS website (https://ess.sikt.no/en/datafile/242aaa39-3bbb-40f5-98bf-bfb1ce53d8ef).

---

## File Structure
- `Final_Exam_Wei_Zheng.py`: The main Python script (contains cleaning, analysis, and dashboard).
- `ESS11-E04_0.csv`: The original dataset from ESS.
- `Mini_ESS11.csv`: The cleaned and filtered dataset (auto-generated).
- `requirements.txt`: List of Python libraries required to run the project.
- `README.md`: This project documentation.

---

## Installation & Usage

### 1. Prerequisites
Ensure you have **Anaconda** or a Python 3.x environment installed.


### 2. Install Dependencies
Open your Terminal, navigate to the project folder, and run:
```bash
pip install -r requirements.txt


### 3. Run the Analysis
Execute the script using Python or run it directly in Spyder:

python "Final_Exam_Wei_Zheng.py"


### 4. Access the Dashboard
Once the script is running, open your web browser and go to: http://127.0.0.1:8050/


## Key Findings
Income & Internet: Household income and internet use frequency are the strongest positive predictors of happy.

Age: Shows a non-linear relationship with happy levels.

Gender: ANOVA results indicate that gender does not significantly impact happy levels among caregivers in this sample.


Submitted by Wei Zheng
Date: December 2025
Course: Python Continuation
