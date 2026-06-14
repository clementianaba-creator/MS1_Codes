#!/usr/bin/env python
# coding: utf-8

# In[1]:


"""
Trend Analysis for AGPP: OLS, Theil-Sen, and Mann-Kendall
No assumptions on results – all calculated fresh.
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import TheilSenRegressor
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# USER CONFIGURATION – UPDATE THESE BASED ON YOUR EXCEL FILE
# ============================================================================

DATA_PATH = r"D:\3S_MS1_data\China_Terrestrial Ecosystem_Annual_GPP-Var.xlsx"
OUTPUT_PATH = r"F:\1_PhD_3S_Integration\1_THESIS RESEARCH\3_Publications\Manuscript_1\Major Revision\trend_analysis_results.csv"

# Column names – CHANGE THESE TO MATCH YOUR EXCEL FILE
COL_YEAR = "Year"              # column containing year
COL_AGPP = "AGPP"             # column containing AGPP values
COL_ECOSYSTEM = "Ecosystem_Type"  # column containing ecosystem classification

# Ecosystem names as they appear in your data
ECOSYSTEMS = ["Forest", "Grassland", "Farmland", "Wetland", "Shrubland"]

# ============================================================================
# FUNCTIONS
# ============================================================================

def ols_trend(years, values):
    """
    Ordinary Least Squares trend.
    Returns: slope (gC m-2 yr-1), p-value, intercept, r_value
    """
    slope, intercept, r_value, p_value, std_err = stats.linregress(years, values)
    return {
        'slope': slope,
        'p_value': p_value,
        'intercept': intercept,
        'r_value': r_value,
        'method': 'OLS'
    }

def theil_sen_trend(years, values):
    """
    Theil-Sen estimator (median of pairwise slopes).
    Robust to outliers.
    """
    X = years.reshape(-1, 1)
    model = TheilSenRegressor(random_state=42, fit_intercept=True)
    model.fit(X, values)
    slope = model.coef_[0]
    intercept = model.intercept_
    
    # Theil-Sen does not provide a p-value natively.
    # We use Mann-Kendall for significance instead.
    return {
        'slope': slope,
        'intercept': intercept,
        'method': 'Theil-Sen'
    }

def mann_kendall_trend(years, values):
    """
    Mann-Kendall test for trend significance.
    Returns p-value and tau (Kendall rank correlation).
    """
    tau, p_value = stats.kendalltau(years, values)
    return {
        'tau': tau,
        'p_value': p_value,
        'method': 'Mann-Kendall'
    }

def compute_trends_for_group(years, values):
    """
    Compute all three trend estimates for a single time series.
    """
    # Ensure years are sorted
    sort_idx = np.argsort(years)
    years_sorted = np.array(years)[sort_idx]
    values_sorted = np.array(values)[sort_idx]
    
    # OLS
    ols = ols_trend(years_sorted, values_sorted)
    
    # Theil-Sen
    sen = theil_sen_trend(years_sorted, values_sorted)
    
    # Mann-Kendall
    mk = mann_kendall_trend(years_sorted, values_sorted)
    
    return {
        'ols_slope': ols['slope'],
        'ols_p': ols['p_value'],
        'sen_slope': sen['slope'],
        'mk_p': mk['p_value'],
        'mk_tau': mk['tau'],
        'n_years': len(years_sorted)
    }

# ============================================================================
# MAIN ANALYSIS
# ============================================================================

def main():
    print("=" * 70)
    print("AGPP Trend Analysis: OLS, Theil-Sen, Mann-Kendall")
    print("=" * 70)
    
    # Read data
    print(f"\nReading data from: {DATA_PATH}")
    df = pd.read_excel(DATA_PATH)
    print(f"Loaded {len(df)} rows")
    print(f"Columns found: {list(df.columns)}")
    
    # Check required columns exist
    required_cols = [COL_YEAR, COL_AGPP, COL_ECOSYSTEM]
    for col in required_cols:
        if col not in df.columns:
            print(f"\nERROR: Column '{col}' not found in the Excel file.")
            print(f"Available columns: {list(df.columns)}")
            print("\nPlease update COL_YEAR, COL_AGPP, or COL_ECOSYSTEM in the script.")
            return
    
    # Filter to study period (2002-2020)
    df = df[(df[COL_YEAR] >= 2002) & (df[COL_YEAR] <= 2020)].copy()
    print(f"Filtered to 2002-2020: {len(df)} rows")
    
    # Group by ecosystem and year, calculate mean AGPP (if panel data)
    # If data is already aggregated, this will still work (mean of one value)
    print("\nAggregating by ecosystem and year (mean AGPP per ecosystem-year)...")
    grouped = df.groupby([COL_ECOSYSTEM, COL_YEAR])[COL_AGPP].mean().reset_index()
    grouped.columns = ['Ecosystem', 'Year', 'AGPP_mean']
    print(f"Aggregated to {len(grouped)} ecosystem-year combinations")
    
    # Compute trends for each ecosystem
    results = []
    print("\n" + "-" * 70)
    print(f"{'Ecosystem':<15} {'OLS slope':>12} {'OLS p':>10} {'Sen slope':>12} {'MK p':>10} {'N years':>8}")
    print("-" * 70)
    
    for ecosystem in ECOSYSTEMS:
        eco_data = grouped[grouped['Ecosystem'] == ecosystem].copy()
        if len(eco_data) < 5:  # Need at least 5 years for meaningful trend
            print(f"{ecosystem:<15} {'INSUFFICIENT DATA':>25}")
            results.append({
                'Ecosystem': ecosystem,
                'ols_slope': np.nan,
                'ols_p': np.nan,
                'sen_slope': np.nan,
                'mk_p': np.nan,
                'mk_tau': np.nan,
                'n_years': len(eco_data),
                'note': 'Insufficient data'
            })
            continue
        
        years = eco_data['Year'].values
        values = eco_data['AGPP_mean'].values
        
        trends = compute_trends_for_group(years, values)
        
        print(f"{ecosystem:<15} {trends['ols_slope']:>+12.2f} {trends['ols_p']:>10.4f} "
              f"{trends['sen_slope']:>+12.2f} {trends['mk_p']:>10.4f} {trends['n_years']:>8}")
        
        results.append({
            'Ecosystem': ecosystem,
            'ols_slope_gC_m2_yr': trends['ols_slope'],
            'ols_p_value': trends['ols_p'],
            'sen_slope_gC_m2_yr': trends['sen_slope'],
            'mk_p_value': trends['mk_p'],
            'mk_tau': trends['mk_tau'],
            'n_years': trends['n_years'],
            'note': ''
        })
    
    print("-" * 70)
    
    # National trend (average AGPP across all ecosystems, weighted by area?)
    # Simple approach: mean across all rows (unweighted by area)
    print("\n" + "=" * 70)
    print("National Trend (mean AGPP across all ecosystems, unweighted)")
    print("=" * 70)
    
    yearly_national = grouped.groupby('Year')['AGPP_mean'].mean().reset_index()
    years_nat = yearly_national['Year'].values
    values_nat = yearly_national['AGPP_mean'].values
    
    nat_trends = compute_trends_for_group(years_nat, values_nat)
    
    print(f"OLS slope: {nat_trends['ols_slope']:+.2f} gC m-2 yr-1, p = {nat_trends['ols_p']:.4f}")
    print(f"Theil-Sen slope: {nat_trends['sen_slope']:+.2f} gC m-2 yr-1")
    print(f"Mann-Kendall p = {nat_trends['mk_p']:.4f}, tau = {nat_trends['mk_tau']:.3f}")
    
    results.append({
        'Ecosystem': 'National (unweighted)',
        'ols_slope_gC_m2_yr': nat_trends['ols_slope'],
        'ols_p_value': nat_trends['ols_p'],
        'sen_slope_gC_m2_yr': nat_trends['sen_slope'],
        'mk_p_value': nat_trends['mk_p'],
        'mk_tau': nat_trends['mk_tau'],
        'n_years': nat_trends['n_years'],
        'note': 'Mean of ecosystem means, unweighted by area'
    })
    
    # Save results to CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")
    
    # Summary interpretation
    print("\n" + "=" * 70)
    print("INTERPRETATION SUMMARY (based on Mann-Kendall p < 0.05)")
    print("=" * 70)
    for _, row in results_df.iterrows():
        if pd.isna(row['mk_p']):
            continue
        if row['mk_p'] < 0.05:
            direction = "increasing" if row['sen_slope_gC_m2_yr'] > 0 else "decreasing"
            print(f"{row['Ecosystem']:<20} Significant {direction} trend (p = {row['mk_p']:.4f})")
        else:
            print(f"{row['Ecosystem']:<20} No significant trend (p = {row['mk_p']:.4f})")
    
    print("\n" + "=" * 70)
    print("COMPARISON: OLS vs Theil-Sen")
    print("=" * 70)
    for _, row in results_df.iterrows():
        if pd.isna(row['ols_slope_gC_m2_yr']):
            continue
        diff = abs(row['ols_slope_gC_m2_yr'] - row['sen_slope_gC_m2_yr'])
        if diff < 5:
            agreement = "Good agreement"
        elif diff < 15:
            agreement = "Moderate agreement"
        else:
            agreement = "DISAGREEMENT - check for outliers"
        print(f"{row['Ecosystem']:<20} OLS={row['ols_slope_gC_m2_yr']:+.1f}, Sen={row['sen_slope_gC_m2_yr']:+.1f} -> {agreement}")
    
    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)

if __name__ == "__main__":
    main()


# In[2]:


"""
Trend Analysis for AGPP: OLS, Theil-Sen, and Mann-Kendall
No assumptions on results – all calculated fresh.
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import TheilSenRegressor
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# USER CONFIGURATION – CORRECTED FOR YOUR EXCEL FILE
# ============================================================================

DATA_PATH = r"D:\3S_MS1_data\China_Terrestrial Ecosystem_Annual_GPP-Var.xlsx"
OUTPUT_PATH = r"F:\1_PhD_3S_Integration\1_THESIS RESEARCH\3_Publications\Manuscript_1\Major Revision\trend_analysis_results.csv"

# Column names – CORRECTED based on your file
COL_YEAR = "Observation_Year"
COL_AGPP = "AGPP（gC m-2 yr-1)"   # Note: fullwidth parentheses
COL_ECOSYSTEM = "Ecosystem_Type"

# Ecosystem names as they appear in your data (verify these)
# If the exact names differ, the script will show you what's available
ECOSYSTEMS = ["Forest", "Grassland", "Farmland", "Wetland", "Shrubland"]

# ============================================================================
# FUNCTIONS
# ============================================================================

def ols_trend(years, values):
    """
    Ordinary Least Squares trend.
    Returns: slope (gC m-2 yr-1), p-value, intercept, r_value
    """
    slope, intercept, r_value, p_value, std_err = stats.linregress(years, values)
    return {
        'slope': slope,
        'p_value': p_value,
        'intercept': intercept,
        'r_value': r_value,
        'method': 'OLS'
    }

def theil_sen_trend(years, values):
    """
    Theil-Sen estimator (median of pairwise slopes).
    Robust to outliers.
    """
    X = years.reshape(-1, 1)
    model = TheilSenRegressor(random_state=42, fit_intercept=True)
    model.fit(X, values)
    slope = model.coef_[0]
    intercept = model.intercept_
    
    return {
        'slope': slope,
        'intercept': intercept,
        'method': 'Theil-Sen'
    }

def mann_kendall_trend(years, values):
    """
    Mann-Kendall test for trend significance.
    Returns p-value and tau (Kendall rank correlation).
    """
    tau, p_value = stats.kendalltau(years, values)
    return {
        'tau': tau,
        'p_value': p_value,
        'method': 'Mann-Kendall'
    }

def compute_trends_for_group(years, values):
    """
    Compute all three trend estimates for a single time series.
    """
    # Ensure years are sorted
    sort_idx = np.argsort(years)
    years_sorted = np.array(years)[sort_idx]
    values_sorted = np.array(values)[sort_idx]
    
    # OLS
    ols = ols_trend(years_sorted, values_sorted)
    
    # Theil-Sen
    sen = theil_sen_trend(years_sorted, values_sorted)
    
    # Mann-Kendall
    mk = mann_kendall_trend(years_sorted, values_sorted)
    
    return {
        'ols_slope': ols['slope'],
        'ols_p': ols['p_value'],
        'sen_slope': sen['slope'],
        'mk_p': mk['p_value'],
        'mk_tau': mk['tau'],
        'n_years': len(years_sorted)
    }

# ============================================================================
# MAIN ANALYSIS
# ============================================================================

def main():
    print("=" * 70)
    print("AGPP Trend Analysis: OLS, Theil-Sen, Mann-Kendall")
    print("=" * 70)
    
    # Read data
    print(f"\nReading data from: {DATA_PATH}")
    df = pd.read_excel(DATA_PATH)
    print(f"Loaded {len(df)} rows")
    print(f"Columns found: {list(df.columns)}")
    
    # Check required columns exist
    required_cols = [COL_YEAR, COL_AGPP, COL_ECOSYSTEM]
    for col in required_cols:
        if col not in df.columns:
            print(f"\nERROR: Column '{col}' not found in the Excel file.")
            print(f"Available columns: {list(df.columns)}")
            print("\nPlease update COL_YEAR, COL_AGPP, or COL_ECOSYSTEM in the script.")
            return
    
    # Filter to study period (2002-2020)
    df = df[(df[COL_YEAR] >= 2002) & (df[COL_YEAR] <= 2020)].copy()
    print(f"Filtered to 2002-2020: {len(df)} rows")
    
    # Show unique ecosystem types found in data
    unique_ecosystems = df[COL_ECOSYSTEM].unique()
    print(f"\nEcosystem types found in data: {unique_ecosystems}")
    
    # Use actual ecosystem names from data (or map to standard names)
    # For now, use all unique ecosystems found
    ECOSYSTEMS_TO_ANALYZE = list(unique_ecosystems)
    print(f"Analyzing these ecosystems: {ECOSYSTEMS_TO_ANALYZE}")
    
    # Group by ecosystem and year, calculate mean AGPP (if multiple sites per ecosystem-year)
    print("\nAggregating by ecosystem and year (mean AGPP per ecosystem-year)...")
    grouped = df.groupby([COL_ECOSYSTEM, COL_YEAR])[COL_AGPP].mean().reset_index()
    grouped.columns = ['Ecosystem', 'Year', 'AGPP_mean']
    print(f"Aggregated to {len(grouped)} ecosystem-year combinations")
    
    # Compute trends for each ecosystem
    results = []
    print("\n" + "-" * 80)
    print(f"{'Ecosystem':<20} {'OLS slope':>12} {'OLS p':>10} {'Sen slope':>12} {'MK p':>10} {'N years':>8}")
    print("-" * 80)
    
    for ecosystem in ECOSYSTEMS_TO_ANALYZE:
        eco_data = grouped[grouped['Ecosystem'] == ecosystem].copy()
        if len(eco_data) < 5:  # Need at least 5 years for meaningful trend
            print(f"{ecosystem:<20} {'INSUFFICIENT DATA':>25}")
            results.append({
                'Ecosystem': ecosystem,
                'ols_slope_gC_m2_yr': np.nan,
                'ols_p_value': np.nan,
                'sen_slope_gC_m2_yr': np.nan,
                'mk_p_value': np.nan,
                'mk_tau': np.nan,
                'n_years': len(eco_data),
                'note': 'Insufficient data (less than 5 years)'
            })
            continue
        
        years = eco_data['Year'].values
        values = eco_data['AGPP_mean'].values
        
        trends = compute_trends_for_group(years, values)
        
        print(f"{ecosystem:<20} {trends['ols_slope']:>+12.2f} {trends['ols_p']:>10.4f} "
              f"{trends['sen_slope']:>+12.2f} {trends['mk_p']:>10.4f} {trends['n_years']:>8}")
        
        results.append({
            'Ecosystem': ecosystem,
            'ols_slope_gC_m2_yr': trends['ols_slope'],
            'ols_p_value': trends['ols_p'],
            'sen_slope_gC_m2_yr': trends['sen_slope'],
            'mk_p_value': trends['mk_p'],
            'mk_tau': trends['mk_tau'],
            'n_years': trends['n_years'],
            'note': ''
        })
    
    print("-" * 80)
    
    # National trend (mean AGPP across all ecosystems, unweighted by area)
    print("\n" + "=" * 70)
    print("National Trend (mean AGPP across all ecosystems, unweighted)")
    print("=" * 70)
    
    yearly_national = grouped.groupby('Year')['AGPP_mean'].mean().reset_index()
    years_nat = yearly_national['Year'].values
    values_nat = yearly_national['AGPP_mean'].values
    
    nat_trends = compute_trends_for_group(years_nat, values_nat)
    
    print(f"OLS slope: {nat_trends['ols_slope']:+.2f} gC m-2 yr-1, p = {nat_trends['ols_p']:.4f}")
    print(f"Theil-Sen slope: {nat_trends['sen_slope']:+.2f} gC m-2 yr-1")
    print(f"Mann-Kendall p = {nat_trends['mk_p']:.4f}, tau = {nat_trends['mk_tau']:.3f}")
    
    results.append({
        'Ecosystem': 'National (unweighted)',
        'ols_slope_gC_m2_yr': nat_trends['ols_slope'],
        'ols_p_value': nat_trends['ols_p'],
        'sen_slope_gC_m2_yr': nat_trends['sen_slope'],
        'mk_p_value': nat_trends['mk_p'],
        'mk_tau': nat_trends['mk_tau'],
        'n_years': nat_trends['n_years'],
        'note': 'Mean of ecosystem means, unweighted by area'
    })
    
    # Save results to CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")
    
    # Summary interpretation
    print("\n" + "=" * 70)
    print("INTERPRETATION SUMMARY (based on Mann-Kendall p < 0.05)")
    print("=" * 70)
    for _, row in results_df.iterrows():
        if pd.isna(row['mk_p_value']):
            continue
        if row['mk_p_value'] < 0.05:
            direction = "increasing" if row['sen_slope_gC_m2_yr'] > 0 else "decreasing"
            print(f"{row['Ecosystem']:<25} Significant {direction} trend (p = {row['mk_p_value']:.4f})")
        else:
            print(f"{row['Ecosystem']:<25} No significant trend (p = {row['mk_p_value']:.4f})")
    
    print("\n" + "=" * 70)
    print("COMPARISON: OLS vs Theil-Sen (absolute difference)")
    print("=" * 70)
    for _, row in results_df.iterrows():
        if pd.isna(row['ols_slope_gC_m2_yr']):
            continue
        diff = abs(row['ols_slope_gC_m2_yr'] - row['sen_slope_gC_m2_yr'])
        if diff < 5:
            agreement = "Good agreement"
        elif diff < 15:
            agreement = "Moderate agreement"
        else:
            agreement = "DISAGREEMENT - check for outliers"
        print(f"{row['Ecosystem']:<25} OLS={row['ols_slope_gC_m2_yr']:+.1f}, Sen={row['sen_slope_gC_m2_yr']:+.1f} -> {agreement}")
    
    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)

if __name__ == "__main__":
    main()


# In[1]:


"""
Trend Analysis for AGPP (National and Ecosystem-specific)
Using original weighting: mean across all site-years per year (no ecosystem grouping first)

Methods:
- Ordinary Least Squares (OLS) – slope and p-value
- Theil-Sen Estimator – median of pairwise slopes (robust to outliers)
- Mann-Kendall – p-value and Z-statistic (non-parametric trend test)

No assumptions on results – all calculated fresh.
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import TheilSenRegressor
import pymannkendall as mk
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_PATH = r"D:\3S_MS1_data\China_Terrestrial Ecosystem_Annual_GPP-Var.xlsx"
OUTPUT_PATH = r"F:\1_PhD_3S_Integration\1_THESIS RESEARCH\3_Publications\Manuscript_1\Major Revision\trend_analysis_site_year_weighted.csv"

# Column names (from your file)
COL_YEAR = "Observation_Year"
COL_AGPP = "AGPP（gC m-2 yr-1)"   # Note: fullwidth parentheses
COL_ECOSYSTEM = "Ecosystem_Type"

# ============================================================================
# FUNCTIONS
# ============================================================================

def ols_trend(years, values):
    """
    Ordinary Least Squares trend.
    Returns: slope (gC m-2 yr-1), p-value, intercept, r_value, r_squared
    """
    slope, intercept, r_value, p_value, std_err = stats.linregress(years, values)
    return {
        'method': 'OLS',
        'slope': slope,
        'p_value': p_value,
        'intercept': intercept,
        'r_value': r_value,
        'r_squared': r_value**2
    }

def theil_sen_trend(years, values):
    """
    Theil-Sen estimator (median of pairwise slopes).
    Robust to outliers.
    Returns: slope (gC m-2 yr-1), intercept
    """
    X = years.reshape(-1, 1)
    model = TheilSenRegressor(random_state=42, fit_intercept=True)
    model.fit(X, values)
    slope = model.coef_[0]
    intercept = model.intercept_
    return {
        'method': 'Theil-Sen',
        'slope': slope,
        'intercept': intercept
    }

def mann_kendall_test(values):
    """
    Mann-Kendall test for trend significance using pymannkendall.
    Returns: p-value, Z-statistic, tau, trend direction, slope (Sen's slope from mk)
    """
    result = mk.original_test(values)
    return {
        'method': 'Mann-Kendall',
        'trend': result.trend,           # 'increasing', 'decreasing', or 'no trend'
        'p_value': result.p,
        'z_score': result.z,
        'tau': result.Tau,
        'sen_slope': result.slope,       # Sen's slope from mk (same as Theil-Sen)
        'intercept': result.intercept
    }

def compute_all_trends(years, values, name):
    """
    Compute OLS, Theil-Sen, and Mann-Kendall for a single time series.
    """
    # Ensure years are sorted
    sort_idx = np.argsort(years)
    years_sorted = np.array(years)[sort_idx]
    values_sorted = np.array(values)[sort_idx]
    
    # OLS
    ols = ols_trend(years_sorted, values_sorted)
    
    # Theil-Sen
    sen = theil_sen_trend(years_sorted, values_sorted)
    
    # Mann-Kendall
    mk_res = mann_kendall_test(values_sorted)
    
    return {
        'name': name,
        'n_years': len(years_sorted),
        'ols_slope': ols['slope'],
        'ols_p': ols['p_value'],
        'ols_r2': ols['r_squared'],
        'sen_slope': sen['slope'],
        'mk_p': mk_res['p_value'],
        'mk_z': mk_res['z_score'],
        'mk_tau': mk_res['tau'],
        'mk_trend_direction': mk_res['trend']
    }

# ============================================================================
# MAIN ANALYSIS
# ============================================================================

def main():
    print("=" * 80)
    print("AGPP TREND ANALYSIS (Site-Year Weighted – Original Method)")
    print("=" * 80)
    print("\nWeighting: Mean across ALL site-years per year (no ecosystem grouping first)")
    print("Same aggregation method as original manuscript.\n")
    
    # Read data
    print(f"Reading data from: {DATA_PATH}")
    df = pd.read_excel(DATA_PATH)
    print(f"Loaded {len(df)} rows")
    
    # Filter to study period (2002-2020)
    df = df[(df[COL_YEAR] >= 2002) & (df[COL_YEAR] <= 2020)].copy()
    print(f"Filtered to 2002-2020: {len(df)} rows")
    
    # ========================================================================
    # NATIONAL TREND (site-year weighted, same as original)
    # ========================================================================
    print("\n" + "=" * 80)
    print("NATIONAL TREND (mean across all site-years per year)")
    print("=" * 80)
    
    annual_agpp = df.groupby(COL_YEAR)[COL_AGPP].mean()
    years_nat = annual_agpp.index.values
    values_nat = annual_agpp.values
    
    nat_trends = compute_all_trends(years_nat, values_nat, "National (site-year weighted)")
    
    print(f"\nYears: {years_nat[0]} – {years_nat[-1]} (n = {nat_trends['n_years']})")
    print(f"\nOLS:")
    print(f"  Slope: {nat_trends['ols_slope']:+.2f} gC m⁻² yr⁻¹")
    print(f"  p-value: {nat_trends['ols_p']:.4f}")
    print(f"  R²: {nat_trends['ols_r2']:.4f}")
    print(f"\nTheil-Sen Estimator:")
    print(f"  Slope: {nat_trends['sen_slope']:+.2f} gC m⁻² yr⁻¹")
    print(f"\nMann-Kendall:")
    print(f"  Trend direction: {nat_trends['mk_trend_direction']}")
    print(f"  p-value: {nat_trends['mk_p']:.4f}")
    print(f"  Z-score: {nat_trends['mk_z']:+.2f}")
    print(f"  Tau: {nat_trends['mk_tau']:.3f}")
    
    # ========================================================================
    # ECOSYSTEM-SPECIFIC TRENDS (site-year weighted)
    # ========================================================================
    print("\n" + "=" * 80)
    print("ECOSYSTEM-SPECIFIC TRENDS (mean across site-years per ecosystem per year)")
    print("=" * 80)
    
    ecosystem_names = sorted(df[COL_ECOSYSTEM].unique())
    results = [nat_trends]
    
    print(f"\n{'Ecosystem':<15} {'OLS slope':>12} {'OLS p':>10} {'Sen slope':>12} {'MK p':>10} {'MK Z':>10} {'MK trend':>12}")
    print("-" * 85)
    
    for ecosystem in ecosystem_names:
        eco_data = df[df[COL_ECOSYSTEM] == ecosystem]
        annual_eco = eco_data.groupby(COL_YEAR)[COL_AGPP].mean()
        
        if len(annual_eco) < 5:
            print(f"{ecosystem:<15} {'INSUFFICIENT DATA':>60}")
            results.append({
                'name': ecosystem,
                'n_years': len(annual_eco),
                'ols_slope': np.nan,
                'ols_p': np.nan,
                'ols_r2': np.nan,
                'sen_slope': np.nan,
                'mk_p': np.nan,
                'mk_z': np.nan,
                'mk_tau': np.nan,
                'mk_trend_direction': 'Insufficient data'
            })
            continue
        
        years_eco = annual_eco.index.values
        values_eco = annual_eco.values
        
        eco_trends = compute_all_trends(years_eco, values_eco, ecosystem)
        results.append(eco_trends)
        
        print(f"{ecosystem:<15} {eco_trends['ols_slope']:>+12.2f} {eco_trends['ols_p']:>10.4f} "
              f"{eco_trends['sen_slope']:>+12.2f} {eco_trends['mk_p']:>10.4f} "
              f"{eco_trends['mk_z']:>+10.2f} {eco_trends['mk_trend_direction']:>12}")
    
    print("-" * 85)
    
    # ========================================================================
    # SAVE RESULTS
    # ========================================================================
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n\nResults saved to: {OUTPUT_PATH}")
    
    # ========================================================================
    # SUMMARY INTERPRETATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("SUMMARY INTERPRETATION (based on Mann-Kendall α = 0.05)")
    print("=" * 80)
    
    for _, row in results_df.iterrows():
        if pd.isna(row['mk_p']):
            continue
        if row['mk_p'] < 0.05:
            direction = "increasing" if row['sen_slope'] > 0 else "decreasing"
            significance = "SIGNIFICANT"
        else:
            direction = "increasing" if row['sen_slope'] > 0 else "decreasing"
            significance = "NOT significant"
        
        print(f"{row['name']:<30} {significance} {direction} trend (MK p = {row['mk_p']:.4f}, "
              f"Sen slope = {row['sen_slope']:+.1f} gC m⁻² yr⁻¹)")
    
    # ========================================================================
    # COMPARISON: OLS vs Theil-Sen vs MK
    # ========================================================================
    print("\n" + "=" * 80)
    print("METHOD COMPARISON")
    print("=" * 80)
    
    for _, row in results_df.iterrows():
        if pd.isna(row['ols_slope']):
            continue
        print(f"\n{row['name']}:")
        print(f"  OLS slope:      {row['ols_slope']:+.2f} gC m⁻² yr⁻¹ (p = {row['ols_p']:.4f})")
        print(f"  Theil-Sen slope:{row['sen_slope']:+.2f} gC m⁻² yr⁻¹")
        print(f"  Mann-Kendall:   p = {row['mk_p']:.4f}, Z = {row['mk_z']:+.2f}")
        
        diff = abs(row['ols_slope'] - row['sen_slope'])
        if diff < 5:
            print(f"  → OLS and Theil-Sen: Good agreement (diff = {diff:.1f})")
        elif diff < 15:
            print(f"  → OLS and Theil-Sen: Moderate agreement (diff = {diff:.1f})")
        else:
            print(f"  → OLS and Theil-Sen: DISAGREEMENT (diff = {diff:.1f}) - check for outliers")
    
    print("\n" + "=" * 80)
    print("Analysis complete.")
    print("=" * 80)

if __name__ == "__main__":
    main()


# In[2]:


import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Read data
df = pd.read_excel(r"D:\3S_MS1_data\China_Terrestrial Ecosystem_Annual_GPP-Var.xlsx")

# Get unique sites (first occurrence of each Site_ID)
sites = df.drop_duplicates(subset=['Site_ID'])

# Plot
fig, ax = plt.subplots(figsize=(12, 8), subplot_kw={'projection': ccrs.PlateCarree()})
ax.set_extent([73, 136, 18, 54])  # China bounds

# Add map features
ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
ax.add_feature(cfeature.OCEAN, alpha=0.3)
ax.add_feature(cfeature.LAND, alpha=0.1)

# Plot sites
scatter = ax.scatter(sites['Longitude_E'], sites['Latitude_N'], 
                     c='red', s=20, alpha=0.7, transform=ccrs.PlateCarree())

ax.set_title('Observation Sites for Driver Variable Interpolation')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')

plt.savefig('observation_density_map.png', dpi=300, bbox_inches='tight')
plt.show()


# In[3]:


import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.patches import Rectangle
import numpy as np

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_PATH = r"D:\3S_MS1_data\China_Terrestrial Ecosystem_Annual_GPP-Var.xlsx"
OUTPUT_PATH = r"F:\1_PhD_3S_Integration\1_THESIS RESEARCH\3_Publications\Manuscript_1\Major Revision\Figure_S8_Observation_Density_Map.png"

# China extent (latitude, longitude)
CHINA_EXTENT = [73, 136, 18, 54]  # [west, east, south, north]

# ============================================================================
# READ DATA
# ============================================================================
df = pd.read_excel(DATA_PATH)

# Get unique sites (first occurrence of each Site_ID)
sites = df.drop_duplicates(subset=['Site_ID']).copy()
print(f"Total unique sites: {len(sites)}")

# Count sites by broad region (for reporting)
east_sites = sites[sites['Longitude_E'] > 110]
west_sites = sites[sites['Longitude_E'] <= 110]
print(f"Sites in eastern China (Longitude > 110°E): {len(east_sites)}")
print(f"Sites in western China (Longitude ≤ 110°E): {len(west_sites)}")

# ============================================================================
# CREATE MAP
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 10), subplot_kw={'projection': ccrs.PlateCarree()})

# Set China extent
ax.set_extent(CHINA_EXTENT, crs=ccrs.PlateCarree())

# ============================================================================
# ADD BASEMAP FEATURES
# ============================================================================
# Coastlines
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='black')
# Borders (all borders – will be partially covered by the custom rectangle)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor='black', linestyle=':')
# Ocean and land with transparency
ax.add_feature(cfeature.OCEAN, alpha=0.2, color='lightblue')
ax.add_feature(cfeature.LAND, alpha=0.1, color='lightgray')
# Rivers (optional – for context)
ax.add_feature(cfeature.RIVERS, linewidth=0.3, edgecolor='blue', alpha=0.5)

# ============================================================================
# DRAW CUSTOM CHINA EXTENT BOX (LEFT AND BOTTOM LINES ONLY)
# ============================================================================
# Get extent coordinates
west, east, south, north = CHINA_EXTENT

# Draw only left and bottom borders
# Left border (vertical line at west)
ax.plot([west, west], [south, north], color='black', linewidth=1.5, linestyle='-', 
        transform=ccrs.PlateCarree())
# Bottom border (horizontal line at south)
ax.plot([west, east], [south, south], color='black', linewidth=1.5, linestyle='-', 
        transform=ccrs.PlateCarree())

# Note: Top and right borders are NOT drawn

# ============================================================================
# PLOT OBSERVATION SITES
# ============================================================================
# Color by ecosystem type (optional – or use single color)
ecosystem_colors = {
    'Forest': '#2E8B57',      # forest green
    'Grassland': '#FFD700',    # gold
    'Farmland': '#8B4513',     # saddle brown
    'Wetland': '#1E90FF',      # dodger blue
    'Shrubland': '#FF4500'     # orange red
}

# Check which ecosystem types are present
unique_ecosystems = sites['Ecosystem_Type'].unique()
print(f"Ecosystem types present: {unique_ecosystems}")

# Plot each ecosystem with different color
for eco, color in ecosystem_colors.items():
    if eco in unique_ecosystems:
        eco_sites = sites[sites['Ecosystem_Type'] == eco]
        ax.scatter(eco_sites['Longitude_E'], eco_sites['Latitude_N'],
                  c=color, s=30, alpha=0.8, edgecolors='black', linewidth=0.3,
                  transform=ccrs.PlateCarree(), label=eco, zorder=5)

# If you prefer a single color for all sites (simpler), use this instead:
# ax.scatter(sites['Longitude_E'], sites['Latitude_N'],
#           c='red', s=30, alpha=0.7, edgecolors='black', linewidth=0.3,
#           transform=ccrs.PlateCarree(), zorder=5)

# ============================================================================
# ADD INSET MAP FOR REGIONAL CONTEXT (OPTIONAL)
# ============================================================================
# Create inset axes for a small Asia context map
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ax_inset = inset_axes(ax, width="25%", height="25%", loc="lower right",
                      bbox_to_anchor=(0, 0, 1, 1), bbox_transform=ax.transAxes)
ax_inset.set_extent([60, 150, 0, 60], crs=ccrs.PlateCarree())
ax_inset.add_feature(cfeature.COASTLINE, linewidth=0.5)
ax_inset.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')
ax_inset.add_feature(cfeature.OCEAN, alpha=0.3)
ax_inset.add_feature(cfeature.LAND, alpha=0.1)
# Highlight China region
ax_inset.plot([west, west, east, east, west], [south, north, north, south, south],
              color='red', linewidth=1, transform=ccrs.PlateCarree())
ax_inset.set_title('China location', fontsize=8)

# ============================================================================
# FORMATTING
# ============================================================================
ax.set_title('Distribution of Observation Sites for Driver Variable Interpolation', 
             fontsize=14, fontweight='bold')
ax.set_xlabel('Longitude', fontsize=12)
ax.set_ylabel('Latitude', fontsize=12)

# Add gridlines for reference
gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
gl.top_labels = False
gl.right_labels = False
gl.left_labels = True
gl.bottom_labels = True

# Add legend
ax.legend(loc='lower left', title='Ecosystem Type', fontsize=9)

# Add text annotation about site density
ax.text(0.02, 0.98, f"Total sites: {len(sites)}\n"
        f"Eastern China ( >110°E): {len(east_sites)}\n"
        f"Western China ( ≤110°E): {len(west_sites)}",
        transform=ax.transAxes, fontsize=9, verticalalignment='top',
        bbox=dict(boxstyle="round", facecolor='white', alpha=0.7))

# ============================================================================
# SAVE
# ============================================================================
plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
print(f"\nMap saved to: {OUTPUT_PATH}")
plt.show()


# In[4]:


import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_PATH = r"D:\3S_MS1_data\China_Terrestrial Ecosystem_Annual_GPP-Var.xlsx"
OUTPUT_PATH = r"F:\1_PhD_3S_Integration\1_THESIS RESEARCH\3_Publications\Manuscript_1\Major Revision\Figure_S8_Observation_Density_Map.png"

# China extent (west, east, south, north)
CHINA_EXTENT = [73, 136, 18, 54]

# ============================================================================
# READ DATA
# ============================================================================
df = pd.read_excel(DATA_PATH)

# Get unique sites (first occurrence of each Site_ID)
sites = df.drop_duplicates(subset=['Site_ID']).copy()
print(f"Total unique sites: {len(sites)}")

# Count sites by broad region (for reporting)
east_sites = sites[sites['Longitude_E'] > 110]
west_sites = sites[sites['Longitude_E'] <= 110]
print(f"Sites in eastern China (Longitude > 110°E): {len(east_sites)}")
print(f"Sites in western China (Longitude ≤ 110°E): {len(west_sites)}")

# Ecosystem types present
unique_ecosystems = sites['Ecosystem_Type'].unique()
print(f"Ecosystem types present: {unique_ecosystems}")

# ============================================================================
# CREATE MAIN MAP
# ============================================================================
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

# Set China extent
ax.set_extent(CHINA_EXTENT, crs=ccrs.PlateCarree())

# ============================================================================
# ADD BASEMAP FEATURES
# ============================================================================
# Coastlines
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='black')
# Borders (all borders – will be partially covered by custom lines)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor='black', linestyle=':')
# Ocean and land with transparency
ax.add_feature(cfeature.OCEAN, alpha=0.2, color='lightblue')
ax.add_feature(cfeature.LAND, alpha=0.1, color='lightgray')
# Rivers (optional – for context)
ax.add_feature(cfeature.RIVERS, linewidth=0.3, edgecolor='blue', alpha=0.3)

# ============================================================================
# DRAW CUSTOM CHINA EXTENT BOX (LEFT AND BOTTOM LINES ONLY)
# ============================================================================
west, east, south, north = CHINA_EXTENT

# Left border (vertical line at west)
ax.plot([west, west], [south, north], color='black', linewidth=1.5, linestyle='-', 
        transform=ccrs.PlateCarree())
# Bottom border (horizontal line at south)
ax.plot([west, east], [south, south], color='black', linewidth=1.5, linestyle='-', 
        transform=ccrs.PlateCarree())

# Note: Top and right borders are NOT drawn

# ============================================================================
# PLOT OBSERVATION SITES (Single color – simpler and cleaner)
# ============================================================================
ax.scatter(sites['Longitude_E'], sites['Latitude_N'],
           c='red', s=25, alpha=0.8, edgecolors='black', linewidth=0.3,
           transform=ccrs.PlateCarree(), zorder=5)

# ============================================================================
# ADD GRIDLINES
# ============================================================================
gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5, linestyle='--')
gl.top_labels = False
gl.right_labels = False
gl.left_labels = True
gl.bottom_labels = True
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlabel_style = {'size': 10}
gl.ylabel_style = {'size': 10}

# ============================================================================
# ADD INSET MAP (Corrected method)
# ============================================================================
# Create inset axes using add_axes (position: [left, bottom, width, height])
# This avoids the set_extent issue
ax_inset = fig.add_axes([0.75, 0.15, 0.15, 0.2], projection=ccrs.PlateCarree())
ax_inset.set_extent([60, 150, 0, 60], crs=ccrs.PlateCarree())
ax_inset.add_feature(cfeature.COASTLINE, linewidth=0.5)
ax_inset.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')
ax_inset.add_feature(cfeature.OCEAN, alpha=0.3)
ax_inset.add_feature(cfeature.LAND, alpha=0.1)

# Highlight China region on inset
china_rect_x = [west, west, east, east, west]
china_rect_y = [south, north, north, south, south]
ax_inset.plot(china_rect_x, china_rect_y, color='red', linewidth=1.0, 
              transform=ccrs.PlateCarree())
ax_inset.set_title('China', fontsize=8)

# ============================================================================
# FORMATTING
# ============================================================================
ax.set_title('Distribution of Observation Sites for Driver Variable Interpolation', 
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Longitude', fontsize=12)
ax.set_ylabel('Latitude', fontsize=12)

# Add text annotation about site density
ax.text(0.02, 0.98, f"Total sites: {len(sites)}\n"
        f"Eastern China (>110°E): {len(east_sites)}\n"
        f"Western China (≤110°E): {len(west_sites)}",
        transform=ax.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle="round", facecolor='white', alpha=0.8, edgecolor='gray'))

# ============================================================================
# SAVE AND DISPLAY
# ============================================================================
plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
print(f"\nMap saved to: {OUTPUT_PATH}")
plt.show()


# In[5]:


import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_PATH = r"D:\3S_MS1_data\China_Terrestrial Ecosystem_Annual_GPP-Var.xlsx"
OUTPUT_PATH = r"F:\1_PhD_3S_Integration\1_THESIS RESEARCH\3_Publications\Manuscript_1\Major Revision\Figure_S8_Observation_Density_Map.png"

# China extent (west, east, south, north)
CHINA_EXTENT = [73, 136, 18, 54]

# ============================================================================
# READ DATA
# ============================================================================
df = pd.read_excel(DATA_PATH)

# Get unique sites (first occurrence of each Site_ID)
sites = df.drop_duplicates(subset=['Site_ID']).copy()
print(f"Total unique sites: {len(sites)}")

# Count sites by broad region (for reporting)
east_sites = sites[sites['Longitude_E'] > 110]
west_sites = sites[sites['Longitude_E'] <= 110]
print(f"Sites in eastern China (Longitude > 110°E): {len(east_sites)}")
print(f"Sites in western China (Longitude ≤ 110°E): {len(west_sites)}")

# Ecosystem types present
unique_ecosystems = sites['Ecosystem_Type'].unique()
print(f"Ecosystem types present: {unique_ecosystems}")

# ============================================================================
# CREATE MAIN MAP
# ============================================================================
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

# Set China extent
ax.set_extent(CHINA_EXTENT, crs=ccrs.PlateCarree())

# ============================================================================
# ADD BASEMAP FEATURES
# ============================================================================
# Coastlines
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='black')
# Borders (all borders – will be partially covered by custom lines)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor='black', linestyle=':')
# Ocean and land with transparency
ax.add_feature(cfeature.OCEAN, alpha=0.2, color='lightblue')
ax.add_feature(cfeature.LAND, alpha=0.1, color='lightgray')
# Rivers (optional – for context)
ax.add_feature(cfeature.RIVERS, linewidth=0.3, edgecolor='blue', alpha=0.3)

# ============================================================================
# DRAW CUSTOM CHINA EXTENT BOX (LEFT AND BOTTOM LINES ONLY)
# ============================================================================
west, east, south, north = CHINA_EXTENT

# Left border (vertical line at west)
ax.plot([west, west], [south, north], color='black', linewidth=1.5, linestyle='-', 
        transform=ccrs.PlateCarree())
# Bottom border (horizontal line at south)
ax.plot([west, east], [south, south], color='black', linewidth=1.5, linestyle='-', 
        transform=ccrs.PlateCarree())

# Note: Top and right borders are NOT drawn

# ============================================================================
# PLOT OBSERVATION SITES (LARGER POINTS)
# ============================================================================
ax.scatter(sites['Longitude_E'], sites['Latitude_N'],
           c='red', s=50, alpha=0.8, edgecolors='black', linewidth=0.5,
           transform=ccrs.PlateCarree(), zorder=5)

# ============================================================================
# ADD GRIDLINES
# ============================================================================
gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5, linestyle='--')
gl.top_labels = False
gl.right_labels = False
gl.left_labels = True
gl.bottom_labels = True
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlabel_style = {'size': 10}
gl.ylabel_style = {'size': 10}

# ============================================================================
# ADD INSET MAP (No "China" text, only outline)
# ============================================================================
# Create inset axes using add_axes (position: [left, bottom, width, height])
ax_inset = fig.add_axes([0.75, 0.15, 0.15, 0.2], projection=ccrs.PlateCarree())
ax_inset.set_extent([60, 150, 0, 60], crs=ccrs.PlateCarree())
ax_inset.add_feature(cfeature.COASTLINE, linewidth=0.5)
ax_inset.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')
ax_inset.add_feature(cfeature.OCEAN, alpha=0.3)
ax_inset.add_feature(cfeature.LAND, alpha=0.1)

# Highlight China region on inset (red outline only – no text)
china_rect_x = [west, west, east, east, west]
china_rect_y = [south, north, north, south, south]
ax_inset.plot(china_rect_x, china_rect_y, color='red', linewidth=1.0, 
              transform=ccrs.PlateCarree())

# No title/text added to inset – only the red outline

# ============================================================================
# FORMATTING
# ============================================================================
ax.set_title('Distribution of Observation Sites for Driver Variable Interpolation', 
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Longitude', fontsize=12)
ax.set_ylabel('Latitude', fontsize=12)

# Add text annotation about site density
ax.text(0.02, 0.98, f"Total sites: {len(sites)}\n"
        f"Eastern China (>110°E): {len(east_sites)}\n"
        f"Western China (≤110°E): {len(west_sites)}",
        transform=ax.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle="round", facecolor='white', alpha=0.8, edgecolor='gray'))

# ============================================================================
# SAVE AND DISPLAY
# ============================================================================
plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
print(f"\nMap saved to: {OUTPUT_PATH}")
plt.show()


# In[6]:


import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_PATH = r"D:\3S_MS1_data\China_Terrestrial Ecosystem_Annual_GPP-Var.xlsx"
OUTPUT_PATH = r"F:\1_PhD_3S_Integration\1_THESIS RESEARCH\3_Publications\Manuscript_1\Major Revision\Figure_S8_Observation_Density_Map.png"

# China extent (west, east, south, north)
CHINA_EXTENT = [73, 136, 18, 54]

# ============================================================================
# READ DATA
# ============================================================================
df = pd.read_excel(DATA_PATH)

# Get unique sites (first occurrence of each Site_ID)
sites = df.drop_duplicates(subset=['Site_ID']).copy()
print(f"Total unique sites: {len(sites)}")

# Count sites by broad region (for reporting)
east_sites = sites[sites['Longitude_E'] > 110]
west_sites = sites[sites['Longitude_E'] <= 110]
print(f"Sites in eastern China (Longitude > 110°E): {len(east_sites)}")
print(f"Sites in western China (Longitude ≤ 110°E): {len(west_sites)}")

# Ecosystem types present
unique_ecosystems = sites['Ecosystem_Type'].unique()
print(f"Ecosystem types present: {unique_ecosystems}")

# ============================================================================
# CREATE MAIN MAP
# ============================================================================
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

# Set China extent
ax.set_extent(CHINA_EXTENT, crs=ccrs.PlateCarree())

# ============================================================================
# ADD BASEMAP FEATURES
# ============================================================================
# Coastlines
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='black')
# Borders (all borders – will be partially covered by custom lines)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor='black', linestyle=':')
# Ocean and land with transparency
ax.add_feature(cfeature.OCEAN, alpha=0.2, color='lightblue')
ax.add_feature(cfeature.LAND, alpha=0.1, color='lightgray')
# Rivers (optional – for context)
ax.add_feature(cfeature.RIVERS, linewidth=0.3, edgecolor='blue', alpha=0.3)

# ============================================================================
# DRAW CUSTOM CHINA EXTENT BOX (LEFT AND BOTTOM LINES ONLY)
# ============================================================================
west, east, south, north = CHINA_EXTENT

# Left border (vertical line at west)
ax.plot([west, west], [south, north], color='black', linewidth=1.5, linestyle='-', 
        transform=ccrs.PlateCarree())
# Bottom border (horizontal line at south)
ax.plot([west, east], [south, south], color='black', linewidth=1.5, linestyle='-', 
        transform=ccrs.PlateCarree())

# Note: Top and right borders are NOT drawn

# ============================================================================
# PLOT OBSERVATION SITES (LARGER POINTS)
# ============================================================================
ax.scatter(sites['Longitude_E'], sites['Latitude_N'],
           c='red', s=50, alpha=0.8, edgecolors='black', linewidth=0.5,
           transform=ccrs.PlateCarree(), zorder=5)

# ============================================================================
# ADD GRIDLINES
# ============================================================================
gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5, linestyle='--')
gl.top_labels = False
gl.right_labels = False
gl.left_labels = True
gl.bottom_labels = True
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER
gl.xlabel_style = {'size': 10}
gl.ylabel_style = {'size': 10}

# ============================================================================
# FORMATTING
# ============================================================================
ax.set_title('Distribution of Observation Sites for Driver Variable Interpolation', 
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Longitude', fontsize=12)
ax.set_ylabel('Latitude', fontsize=12)

# Add text annotation about site density (placed in top-left corner)
ax.text(0.02, 0.98, f"Total sites: {len(sites)}\n"
        f"Eastern China (>110°E): {len(east_sites)}\n"
        f"Western China (≤110°E): {len(west_sites)}",
        transform=ax.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle="round", facecolor='white', alpha=0.8, edgecolor='gray'))

# ============================================================================
# SAVE AND DISPLAY
# ============================================================================
plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
print(f"\nMap saved to: {OUTPUT_PATH}")
plt.show()


# In[7]:


from sklearn.model_selection import GroupKFold
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import r2_score

# Assuming df has columns: 'AGPP', and all predictors, plus 'Site_ID'
X = df[predictor_cols].values
y = df['AGPP'].values
groups = df['Site_ID'].values  # Each site has a unique ID

# Spatially blocked CV: all observations from same site stay together
gkf = GroupKFold(n_splits=5)
r2_scores = []

for train_idx, test_idx in gkf.split(X, y, groups):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    model = XGBRegressor(n_estimators=1000, learning_rate=0.01, max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2_scores.append(r2_score(y_test, y_pred))

print(f"Spatially blocked CV R²: mean = {np.mean(r2_scores):.3f}, std = {np.std(r2_scores):.3f}")


# In[8]:


import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_PATH = r"D:\3S_MS1_data\China_Terrestrial Ecosystem_Annual_GPP-Var.xlsx"

# Column names (from your Excel file)
COL_YEAR = "Observation_Year"
COL_AGPP = "AGPP（gC m-2 yr-1)"   # Note: fullwidth parentheses
COL_ECOSYSTEM = "Ecosystem_Type"
COL_SITE_ID = "Site_ID"

# Predictor columns (all except AGPP, year, site ID, coordinates, ecosystem)
# Based on your file columns, these are the predictor variables
PREDICTOR_COLS = [
    'MAT（℃）',
    'MAP（mm yr -1）',
    'PAR（MJ m-2 yr-1）',
    'PET（mm yr -1）',
    'VPD(kpa)',
    'ρc,yr（mgCO2m-3）',
    'SM（m3 m-3）',
    'SOC(gC m-2)',
    'STN（gN m-2)',
    'LAI（m2 m-2）',
    'MLAI（m2 m-2）'
]

# ============================================================================
# READ DATA
# ============================================================================
df = pd.read_excel(DATA_PATH)
print(f"Loaded {len(df)} rows")

# Filter to study period (2002-2020)
df = df[(df[COL_YEAR] >= 2002) & (df[COL_YEAR] <= 2020)].copy()
print(f"Filtered to 2002-2020: {len(df)} rows")

# Drop rows with missing values in predictors or AGPP
df_clean = df.dropna(subset=PREDICTOR_COLS + [COL_AGPP])
print(f"After dropping missing values: {len(df_clean)} rows")

# ============================================================================
# PREPARE DATA FOR CROSS-VALIDATION
# ============================================================================
X = df_clean[PREDICTOR_COLS].values
y = df_clean[COL_AGPP].values
groups = df_clean[COL_SITE_ID].values  # Each site has a unique ID

print(f"\nNumber of samples: {len(X)}")
print(f"Number of unique sites: {len(np.unique(groups))}")
print(f"Number of predictors: {len(PREDICTOR_COLS)}")

# ============================================================================
# RANDOM CROSS-VALIDATION (observation-level splitting)
# ============================================================================
from sklearn.model_selection import KFold

print("\n" + "=" * 70)
print("RANDOM CROSS-VALIDATION (observation-level splitting)")
print("=" * 70)

random_kf = KFold(n_splits=5, shuffle=True, random_state=42)
random_r2 = []
random_rmse = []
random_mae = []

for fold, (train_idx, test_idx) in enumerate(random_kf.split(X)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    model = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.01,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    random_r2.append(r2)
    random_rmse.append(rmse)
    random_mae.append(mae)
    
    print(f"Fold {fold+1}: R² = {r2:.4f}, RMSE = {rmse:.1f}, MAE = {mae:.1f}")

print(f"\nMEAN (Random CV): R² = {np.mean(random_r2):.4f} ± {np.std(random_r2):.4f}")
print(f"RMSE = {np.mean(random_rmse):.1f} ± {np.std(random_rmse):.1f}")
print(f"MAE = {np.mean(random_mae):.1f} ± {np.std(random_mae):.1f}")

# ============================================================================
# SPATIALLY BLOCKED CROSS-VALIDATION (site-level splitting)
# ============================================================================
print("\n" + "=" * 70)
print("SPATIALLY BLOCKED CROSS-VALIDATION (site-level splitting)")
print("=" * 70)

gkf = GroupKFold(n_splits=5)
spatial_r2 = []
spatial_rmse = []
spatial_mae = []

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    model = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.01,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    spatial_r2.append(r2)
    spatial_rmse.append(rmse)
    spatial_mae.append(mae)
    
    # Print which sites are in test fold (first few)
    test_sites = np.unique(groups[test_idx])
    print(f"Fold {fold+1}: R² = {r2:.4f}, RMSE = {rmse:.1f}, MAE = {mae:.1f}")
    print(f"  Test sites (first 5): {test_sites[:5]}...")

print(f"\nMEAN (Spatially blocked CV): R² = {np.mean(spatial_r2):.4f} ± {np.std(spatial_r2):.4f}")
print(f"RMSE = {np.mean(spatial_rmse):.1f} ± {np.std(spatial_rmse):.1f}")
print(f"MAE = {np.mean(spatial_mae):.1f} ± {np.std(spatial_mae):.1f}")

# ============================================================================
# COMPARISON TABLE
# ============================================================================
print("\n" + "=" * 70)
print("COMPARISON SUMMARY")
print("=" * 70)
print(f"{'Method':<35} {'R²':>10} {'RMSE':>10} {'MAE':>10}")
print("-" * 70)
print(f"{'Random CV (observation-level)':<35} {np.mean(random_r2):.3f}      {np.mean(random_rmse):.0f}      {np.mean(random_mae):.0f}")
print(f"{'Spatially blocked CV (site-level)':<35} {np.mean(spatial_r2):.3f}      {np.mean(spatial_rmse):.0f}      {np.mean(spatial_mae):.0f}")

# ============================================================================
# INTERPRETATION
# ============================================================================
print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)
r2_diff = np.mean(random_r2) - np.mean(spatial_r2)
print(f"R² difference (random - spatial): {r2_diff:.3f}")
if r2_diff < 0.05:
    print("→ Negligible difference: spatial autocorrelation has minimal impact on R².")
elif r2_diff < 0.10:
    print("→ Moderate difference: random CV gives slightly optimistic estimates.")
else:
    print("→ Substantial difference: spatial autocorrelation significantly inflates performance estimates.")


# In[ ]:




