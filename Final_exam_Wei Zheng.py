#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 29 04:22:56 2025

ESS11 Analysis: Internet Use and Happiness among Caregivers

Description: This script performs data cleaning on the ESS11 dataset, 
    specifically focusing on caregivers. It includes correlation 
    analysis, OLS regression models, random forest regressor and an interactive Dash 
    dashboard for visualization.

@author: zhengwei

Data: December 2025
"""

#%%
# 1. Data Loading

import pandas as pd
import os
import sys

# Loading data from ESS

def get_data_path(filename='ESS11-E04_0.csv'):
    """
    Dynamically locate the data file relative to the script's location.
    """
    try:
        # Get the folder where this .py file is saved
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        # Fallback if running in certain interactive environments
        script_dir = os.getcwd()
        
    return os.path.join(script_dir, filename)

# Define the filename
data_filename = 'ESS11-E04_0.csv'
file_path = get_data_path(data_filename)

# Check and Load
if os.path.exists(file_path):
    df_original = pd.read_csv(file_path, low_memory=False)
    # Set the working directory to the script's folder automatically
    os.chdir(os.path.dirname(file_path))
    print(f"✅ Successfully loaded dataset from: {file_path}")
    print(f"✅ Total rows: {len(df_original)}")
else:
    print(f"❌ Error: Could not find {data_filename} in the script directory.")
    print(f"Current lookup path: {file_path}")
    # Prevent the script from crashing further down
    sys.exit()

#%%

# 2. Data Cleaning

# Choosing variables
# DV:happy;
# IV: netusoft (frequency of using internet);
# Filter: hlpfmly (whether take care of family or friends);
# Controls: agea, gndr, eduyrs, hinctnta

import numpy as np
import pandas as pd

# Selecting specified variables
DV = 'happy'
IV = 'netusoft'
Filter = 'hlpfmly'
Controls = ['agea', 'gndr', 'eduyrs', 'hinctnta', 'hhmmb']

column_names = [DV, IV, Filter] + Controls

# Coping with missing values
df_clean = df_original[column_names].copy()

cleaning_rules = {
    'happy': [77, 88, 99],
    'netusoft': [7, 8, 9],
    'hlpfmly': [7, 8, 9],
    'gndr': [9],
    'agea': [999],
    'eduyrs': [77, 88, 99],
    'hinctnta': [77, 88, 99]
}

for col, missing_codes in cleaning_rules.items():
    if col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        df_clean[col] = df_clean[col].replace(missing_codes, np.nan)

Mini_ESS11 = df_clean[df_clean['hlpfmly'] == 1].dropna()

## categorize internet use
def netuse_class(score):
    """
    Categorizes the frequency of internet use based on numeric scores.

    Args:
        score (int/float): Numeric code from netusoft variable.
        
    Returns:
        str: Qualitative category (e.g., 'Never', 'Every day').
    """
    if score <= 1: return 'Never'
    if score <= 2: return 'Only occasionally'
    if score <= 3: return 'A few times a week'
    if score <= 4: return 'Most days'
    return 'Every day'

Mini_ESS11['netuse_group'] = Mini_ESS11['netusoft'].apply(netuse_class)

## categorize happy
def happy_level(score):
    """
    Groups the 0-10 happiness scale into four descriptive levels.

    Args:
        score (int/float): Numeric happiness score.
        
    Returns:
        str: Category name (e.g., 'Low (0-5)', 'High (9-10)').
    """
    if score <= 1: return 'Non (0-1)'
    if score <= 5: return 'Low (0-5)'
    if score <= 8: return 'Medium (6-8)'
    return 'High (9-10)'

Mini_ESS11['happy_group'] = Mini_ESS11['happy'].apply(happy_level)


print(f"Clean done!")
print(f"Original dataset: {len(df_original)} rows")
print(f"Sample of caregivers after cleaning: {len(Mini_ESS11)} rows")

#%%

# Tansfer to current working dirctory and save final file

Mini_ESS11.to_csv('Mini_ESS11.csv', index=False)
print("✅ Final dataset has been saved to Mini_ESS11.csv")

#%%

# 3. Data Review

print(Mini_ESS11.describe())

# Summary statistics of focal variables
summary = Mini_ESS11[['happy', 'netusoft']].agg(['mean', 'median', 'std', 'skew']).round(2)
print("--- Happiness & Internet Use Summary Statistics ---")
print(summary)


# Distribution
## Internet Use (Proportions)
net_dist = Mini_ESS11['netusoft'].value_counts(normalize=True).sort_index() * 100
print("\n--- Internet Use Distribution (%) ---")
print(net_dist.map('{:.1f}%'.format))

## Happy (Proportions)
happy_dist = Mini_ESS11['happy'].value_counts(normalize=True).sort_index() * 100
print("\n--- Happiness Distribution (%) ---")
print(happy_dist.map('{:.1f}%'.format))


# Relevant Proportions

# The proportions of high happy samples by different internet use frequency
prop_table = pd.crosstab(Mini_ESS11['netuse_group'], Mini_ESS11['happy_group'], normalize='index') * 100
print("\n--- Proportion of Happy Levels by Internet Use (%) ---")
print(prop_table.round(1))

# The mean of happy by different frequency of internet use
mean_comparison = Mini_ESS11.groupby('netuse_group')['happy'].mean().round(2)
print("\n--- Average Happy by Internet Use Frequency ---")
print(mean_comparison)

#%%

# Visualizing

import matplotlib.pyplot as plt
import seaborn as sns

net_order = ['Never', 'Only occasionally', 'A few times a week', 'Most days', 'Every day']
happy_order = ['Non (0-1)', 'Low (0-5)', 'Medium (6-8)', 'High (9-10)']

prop_table_final = pd.crosstab(Mini_ESS11['netuse_group'], 
                                Mini_ESS11['happy_group'], 
                                normalize='index') * 100

prop_table_final = prop_table_final.reindex(index=net_order, columns=happy_order)

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 4, figsize=(22, 7))

# Distribution of Happy
sns.histplot(Mini_ESS11['happy'], bins=11, kde=True, ax=axes[0], color='skyblue')
axes[0].set_title('Distribution of Happy', fontsize=14)
axes[0].set_xlabel('Happy Level (0-10)')
axes[0].set_ylabel('Use Frequency')

# Mean Comparison
sns.barplot(data=Mini_ESS11, x='netuse_group', y='happy', order=net_order, ax=axes[1], errorbar=('ci', 95), palette='Blues_d')
axes[1].set_title('Average Happy by Internet Use', fontsize=14)
axes[1].set_xlabel('Internet Use Frequency')
axes[1].set_ylabel('Mean Happy Score')
axes[1].set_ylim(0, 10)
axes[1].tick_params(axis='x', rotation=20)

# Proportions of happy
prop_table.plot(kind='bar', stacked=True, ax=axes[2], 
                color=['#ff9999','#66b3ff','#99ff99','#ffcc99'])
axes[2].set_title('Composition of Happy Levels', fontsize=14)
axes[2].set_xlabel('Internet Use Frequency')
axes[2].set_ylabel('Percentage (%)')
axes[2].legend(title='Happy Group', bbox_to_anchor=(1.05, 1), loc='upper left')
axes[2].tick_params(axis='x', rotation=20)

# Boxplot
sns.boxplot(x='netuse_group', y='happy', data=Mini_ESS11, order=net_order, palette='Set3')
plt.title('Relationship between Internet Use and Happiness (Caregivers)')
plt.xlabel('Internet Usage Frequency')
plt.ylabel('Happy Level (0-10)')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tick_params(axis='x', labelsize=10, rotation=20)

plt.tight_layout()
plt.show()

#%%

# Pearson's $r$ - correlation between IV & Controls and DV
# Conclusion:
## Household Income & Internet use: strongest positive associations with happy
## Age & Household Size: near-zero correlation with happy

import seaborn as sns
import matplotlib.pyplot as plt

name_mapping = {
    'happy': 'Happy Level',
    'netusoft': 'Internet Use',
    'agea': 'Age',
    'eduyrs': 'Years of Education',
    'hinctnta': 'Household Income',
    'hhmmb': 'Household Size',
    'gndr': 'Gender'
    }

# use numeric value
features = ['happy', 'netusoft', 'agea', 'eduyrs', 'hinctnta', 'hhmmb']
df_corr = Mini_ESS11[features].rename(columns=name_mapping)

corr_matrix = df_corr.corr()

# plot
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Correlation Heatmap: Identifying Predictive Power of IV and Controls')
plt.tick_params(axis='x', labelsize=10, rotation=20)
plt.show()

print("Correlation with Happy :")
print(corr_matrix['Happy Level'].sort_values(ascending=False))

#%%

# Anova analysis - Explanatory power of IV and gender
# Do caregiers with different internet frequencies have different average happy scores?
# Conclusion - IV yes, but gender no

from scipy import stats

# The impact of gender on happy
# 1 = Male, 2 = Female
group1 = Mini_ESS11[Mini_ESS11['gndr'] == 1]['happy']
group2 = Mini_ESS11[Mini_ESS11['gndr'] == 2]['happy']

f_stat, p_val = stats.f_oneway(group1, group2)

print(f"ANOVA for Gender: F={f_stat:.2f}, p-value={p_val:.4f}")

# The impact of internet use on happy
groups = [Mini_ESS11[Mini_ESS11['netuse_group'] == g]['happy'] for g in net_order]
f_stat_net, p_val_net = stats.f_oneway(*groups)

print(f"ANOVA for Internet Groups: F={f_stat_net:.2f}, p-value={p_val_net:.4f}")

#%%

# Chi-square Test
# Do caregivers with different internet frequencies have completely different happy levels (e.g., a distribution of High and Low happy)?
# Conclusion - Yes

from scipy.stats import chi2_contingency

contingency_table = pd.crosstab(Mini_ESS11['netuse_group'], Mini_ESS11['happy_group'])

chi2, p, dof, ex = chi2_contingency(contingency_table)

print(f"Chi-square Statistic: {chi2:.2f}")
print(f"P-value: {p:.4e}")

#%%

# Multiple Linear Regression
# Conclusion:
## Internet use with happy: significant positive correlated
## Houshold income with happy: significant positive correlated, strongest predictor(biggest t-value)
## Household size with happy: no significant relationship
## Age, gender, education with happy: relative low significant positive relationship

import statsmodels.api as sm

features = ['netusoft', 'agea', 'eduyrs', 'hinctnta', 'hhmmb', 'gndr'] # should be numeric value
X = Mini_ESS11[features]
y = Mini_ESS11['happy']

X_with_const = sm.add_constant(X)

MultipleOLS_model = sm.OLS(y, X_with_const).fit()

print(MultipleOLS_model.summary())

#%%

# Coefficient Plot - verify the results of mutiple linear regression

import pandas as pd
import matplotlib.pyplot as plt

# Coefficient Plot
coef_df = pd.DataFrame({
    'Variable': MultipleOLS_model.params.index,
    'Coef': MultipleOLS_model.params.values,
    'Std_Err': MultipleOLS_model.bse.values
})

# remove constant
coef_df = coef_df[coef_df['Variable'] != 'const']

name_mapping = {
    'netusoft': 'Internet Use',
    'agea': 'Age',
    'eduyrs': 'Education',
    'hinctnta': 'Household Income',
    'hhmmb': 'Household Size',
    'gndr': 'Gender'
}
coef_df['Variable'] = coef_df['Variable'].map(name_mapping)


plt.figure(figsize=(10, 6))

# calculate 95% confidence interval (1.96 * SE)
plt.errorbar(coef_df['Coef'], range(len(coef_df)), xerr=coef_df['Std_Err']*1.96,
             fmt='o', color='#2c3e50', markersize=8, capsize=5)

plt.axvline(x=0, color='red', linestyle='--')
plt.yticks(range(len(coef_df)), coef_df['Variable'])
plt.title('Impact of Factors on Happiness', fontsize=14)
plt.xlabel('Coefficient Value')
plt.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.show()

#%%

# Residual Plot - verify the results of mutiple linear regression
## The residuals are typically distributed around the zero line
## Without heteroscedasticity or nonlinear distortion

import seaborn as sns
import matplotlib.pyplot as plt

y_pred = MultipleOLS_model.predict(X_with_const)
residuals = MultipleOLS_model.resid

plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_pred, y=residuals, alpha=0.5)
plt.axhline(y=0, color='red', linestyle='--')

plt.title('Residuals vs. Predicted Values', fontsize=14)
plt.xlabel('Predicted Happy Score')
plt.ylabel('Residuals (Error)')
plt.show()

#%%

# Random Forest Regressor - which one has the strongest power of prediction
# Conclusion:
## Random Forest R2 Score: -0.1739 - Model is overfitted

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# remove hhmmb (non-significant)
features = ['netusoft', 'agea', 'eduyrs', 'hinctnta', 'gndr']
X = Mini_ESS11[features]
y = Mini_ESS11['happy']

# 1. categorize to trian(80%) and test(20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. create and train model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# 3. predict and evaluate
y_pred = rf_model.predict(X_test)
print(f"Random Forest R2 Score: {r2_score(y_test, y_pred):.4f}")

# 4. extract importances
importances = pd.DataFrame({
    'Feature': features,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\n--- Feature Importance from Random Forest ---")
print(importances)

#%%

# optimize above model: 5-Fold CV R2 Scores: [0.0424267  0.01115691 0.04091561 0.06210008 0.03626414]

# Mean R2 Score: 0.0386
## Household income: most powerful
## Age: important, indicate non-linear relationship
## Internet use: significant
## Gender: not important - aligns with Anova

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
import numpy as np

# optimize parameter
rf_optimized = RandomForestRegressor(
    n_estimators=100,
    max_depth=5,
    min_samples_leaf=50,
    random_state=42
)

# 2. average R2
cv_scores = cross_val_score(rf_optimized, X, y, cv=5, scoring='r2')

print(f"5-Fold CV R2 Scores: {cv_scores}")
print(f"Mean R2 Score: {np.mean(cv_scores):.4f}")

rf_optimized.fit(X, y)
importances = pd.Series(rf_optimized.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nOptimized Feature Importance:")
print(importances)

#%%

# Plot the result of optimized model

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

importance_data = {
    'Variable': ['Household Income', 'Age', 'Internet Use', 'Years of Education', 'Gender'],
    'Importance': [0.608637, 0.187991, 0.150690, 0.044187, 0.008495]
}
df_importance = pd.DataFrame(importance_data)

plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

ax = sns.barplot(
    x='Importance', 
    y='Variable', 
    data=df_importance, 
    palette='viridis' # the more important the variable, the darker the color
)

for p in ax.patches:
    ax.annotate(f'{p.get_width():.3f}', 
                (p.get_width() + 0.01, p.get_y() + p.get_height() / 2), 
                ha='center', va='center', fontsize=10, color='black')

plt.title('Feature Importance for Predicting Happy (Optimized Random Forest)', fontsize=14, pad=20)
plt.xlabel('Importance Score (Relative Contribution to happy)', fontsize=12)
plt.ylabel('Predictor Variables', fontsize=12)

plt.xlim(0, 0.7)

plt.tight_layout()
plt.show()

#%%
# Dashboard and Visualisation
# "pip install dash plotly" should be installed in the console

import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

#%%

# 1. Automated extract value
name_mapping = {
    'netusoft': 'Internet Use',
    'agea': 'Age',
    'eduyrs': 'Years of Education',
    'hinctnta': 'Household Income',
    'gndr': 'Gender',
    'hhmmb': 'Household Size'
}

# --- Extract multiple OLS data ---
ols_res = pd.DataFrame({
    'Variable': MultipleOLS_model.params.index,
    'Coef': MultipleOLS_model.params.values,
    'Std_Err': MultipleOLS_model.bse.values,
    'P_Value': MultipleOLS_model.pvalues.values
})

# calculate 95% confidence interval
conf_int = MultipleOLS_model.conf_int()
ols_res['Conf_Low'] = conf_int[0].values
ols_res['Conf_High'] = conf_int[1].values

# remove constant
ols_res = ols_res[ols_res['Variable'] != 'const'].copy()
ols_res['Display_Name'] = ols_res['Variable'].map(name_mapping)


# --- Extract Optimized Random Forest data ---
# Importances features = ['netusoft', 'agea', 'eduyrs', 'hinctnta', 'gndr'], excluded hhmmb
rf_res = pd.DataFrame({
    'Variable': features, 
    'Importance': rf_optimized.feature_importances_
})
rf_res['Display_Name'] = rf_res['Variable'].map(name_mapping)
rf_res = rf_res.sort_values('Importance', ascending = True)


# 2. Create dashboard
app = dash.Dash(__name__)

app.layout = html.Div(style={'fontFamily': 'Segoe UI, Arial', 'backgroundColor': '#f0f2f5', 'padding': '30px'}, children=[
    
    html.Div(style={'backgroundColor': '#2c3e50', 'padding': '20px', 'borderRadius': '10px', 'marginBottom': '20px'}, children=[
        html.H1("Caregiver Well-being Analysis Dashboard", style={'textAlign': 'center', 'color': 'white', 'margin': '0'}),
        html.P("Automated Model Insights from ESS11 Data", style={'textAlign': 'center', 'color': '#bdc3c7', 'marginTop': '5px'})
    ]),

    # Interactive Control Interface
    html.Div(style={'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '10px', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)', 'marginBottom': '20px'}, children=[
        html.Label("🔍 Filter by Gender:", style={'fontWeight': 'bold', 'marginRight': '15px'}),
        dcc.Dropdown(
            id='gender-dropdown',
            options=[
                {'label': 'All Caregivers', 'value': 'all'},
                {'label': 'Male', 'value': 1},
                {'label': 'Female', 'value': 2}
            ],
            value='all',
            clearable=False,
            style={'width': '250px', 'display': 'inline-block', 'verticalAlign': 'middle'}
        ),
        html.Span(" (Affects Distribution and Performance plots)", style={'fontSize': '12px', 'color': '#7f8c8d', 'marginLeft': '10px'})
    ]),

    # First row: Comparing models
    html.Div(className='row', style={'display': 'flex', 'justifyContent': 'space-between', 'marginBottom': '20px'}, children=[
        # OLS
        html.Div(style={'width': '49%', 'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '10px', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'}, children=[
            dcc.Graph(id='ols-plot')
        ]),
        # RF
        html.Div(style={'width': '49%', 'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '10px', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'}, children=[
            dcc.Graph(
                figure=px.bar(rf_res, x='Importance', y='Display_Name', orientation='h',
                              title="Machine Learning: Feature Importance (Optimized RF)",
                              color='Importance', color_continuous_scale='Viridis',
                              template='plotly_white')
            )
        ]),
    ]),

    # second row：Summary statistics and Predicted performance
    html.Div(className='row', style={'display': 'flex', 'justifyContent': 'space-between'}, children=[
        # Distribution of happy
        html.Div(style={'width': '49%', 'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '10px', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'}, children=[
            dcc.Graph(id='dist-plot')
        ]),
        # Predicted vs. Actual
        html.Div(style={'width': '49%', 'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '10px', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'}, children=[
            dcc.Graph(id='perf-plot')
        ]),
    ])
])


# 3. Reactive callbacks

@app.callback(
    [Output('ols-plot', 'figure'),
     Output('dist-plot', 'figure'),
     Output('perf-plot', 'figure')],
    [Input('gender-dropdown', 'value')]
)
def update_graphs(selected_gender):
    """
    Updates all dashboard visualizations based on the selected gender filter.

    Logic:
        1. Filters the dataset (Mini_ESS11) by gender.
        2. Generates an OLS coefficient plot with confidence intervals.
        3. Generates a histogram for happiness distribution.
        4. Predicts happy using the OLS model and generates a performance scatter plot.

    Args:
        selected_gender (str/int): The gender code (1, 2) or 'all' from the dropdown.

    Returns:
        tuple: Three Plotly Figure objects for the OLS plot, distribution, and performance.
    """
    # filter data
    if selected_gender == 'all':
        dff = Mini_ESS11
    else:
        dff = Mini_ESS11[Mini_ESS11['gndr'] == selected_gender]

    # 1) OLS coefficient plot (with P-value hover information)
    fig_ols = go.Figure()
    fig_ols.add_trace(go.Scatter(
        x=ols_res['Coef'], y=ols_res['Display_Name'],
        mode='markers',
        error_x=dict(type='data', array=ols_res['Coef']-ols_res['Conf_Low'], visible=True, thickness=2, width=4),
        marker=dict(color='#e74c3c', size=12, symbol='diamond'),
        hovertemplate="Variable: %{y}<br>Coef: %{x:.4f}<br>P-Value: %{customdata:.4f}<extra></extra>",
        customdata=ols_res['P_Value']
    ))
    fig_ols.add_vline(x=0, line_dash="dash", line_color="#7f8c8d")
    fig_ols.update_layout(title="Statistical Inference: OLS Coefficients (95% CI)", 
                          xaxis_title="Impact on Happy", yaxis_title="", template='plotly_white')

    # 2) Distribution of happy
    fig_dist = px.histogram(dff, x='happy', nbins=11, range_x=[-0.5, 10.5],
                            title=f"Distribution of Happy (Filtered)",
                            color_discrete_sequence=['#3498db'], template='plotly_white')
    fig_dist.update_layout(bargap=0.1)

    # 3. Model Predicted Appearence (scatplot) - use the observation of multiple OLS
    sample_size = min(1000, len(dff))
    dff_sample = dff.sample(sample_size)
    # calculate predicted value of related variables
    X_sample = dff_sample[['netusoft', 'agea', 'eduyrs', 'hinctnta', 'hhmmb', 'gndr']]
    X_sample = sm.add_constant(X_sample, has_constant='add')
    y_pred = MultipleOLS_model.predict(X_sample)

    fig_perf = px.scatter(x=dff_sample['happy'], y=y_pred, 
                          labels={'x': 'Actual Happy', 'y': 'Predicted Happy'},
                          title="Evaluation: Actual vs. Predicted (OLS)",
                          opacity=0.4, trendline="ols", template='plotly_white')

    return fig_ols, fig_dist, fig_perf

if __name__ == '__main__':
    app.run(debug=True, port=8050, jupyter_mode="external")