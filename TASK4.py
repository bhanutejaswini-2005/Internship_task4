import pandas as pd
import numpy as np
import scipy.stats as stats
from statsmodels.stats import weightstats as stests
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
import matplotlib.pyplot as plt

# 1. Load dataset (Control vs Test group results)
# Expected columns: 'group' (control/treatment), 'converted' (0/1), 'device', 'session_duration'
ab_data = pd.read_csv("ab_test_data.csv")
print("Sample Data:\n", ab_data.head())

# 2. Data Summary and Key Stats
# Control: 10,000 visitors, 750 conversions (7.5%)
# Treatment: 10,000 visitors, 900 conversions (9.0%)
conv_old = ab_data[ab_data['group'] == 'control']['converted'].sum()
conv_new = ab_data[ab_data['group'] == 'treatment']['converted'].sum()
n_old = ab_data[ab_data['group'] == 'control'].shape[0]
n_new = ab_data[ab_data['group'] == 'treatment'].shape[0]

# 3. Two-Proportion Z-Test (One-tailed)
# H0: p_new <= p_old | H1: p_new > p_old
z_score, p_value = proportions_ztest([conv_new, conv_old], [n_new, n_old], alternative='larger')
print(f"Z-score: {z_score:.2f}, p-value: {p_value:.6f}")

# 4. Confidence Interval Visualization
ci_old = proportion_confint(conv_old, n_old, alpha=0.05)
ci_new = proportion_confint(conv_new, n_new, alpha=0.05)

plt.figure(figsize=(10,6))
plt.errorbar(x=[0,1], y=[0.075, 0.09], 
             yerr=[[0.075-ci_old[0], 0.09-ci_new[0]], [ci_old[1]-0.075, ci_new[1]-0.09]], 
             fmt='o', capsize=10)
plt.xticks([0,1], ['Control', 'Treatment'])
plt.ylabel('Conversion Rate')
plt.title('95% Confidence Intervals\nNew (9.0% ± 0.6%) vs Control (7.5% ± 0.5%)')
plt.grid(alpha=0.2)
plt.show()

# 5. Advanced Testing: Chi-Square (Categorical Relationships)
contingency_table = pd.crosstab(ab_data['device'], ab_data['converted'])
chi2, chi_p, dof, ex = stats.chi2_contingency(contingency_table)
print(f"Chi-square p-value: {chi_p:.5f}")

# 6. Advanced Testing: T-Test (Continuous Metrics)
duration_control = ab_data[ab_data['group']=='control']['session_duration']
duration_treatment = ab_data[ab_data['group']=='treatment']['session_duration']
t_stat, t_p = stats.ttest_ind(duration_treatment, duration_control)
print(f"T-test p-value: {t_p:.4f}")