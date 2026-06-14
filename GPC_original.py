#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import rasterio
import numpy as np
import os

# Paths
csv_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\Processed_AGPP_Dataset.csv"
geotiff_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\Data_Geotff"
output_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS"

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# 1. Load CSV data
print("Loading CSV data...")
df = pd.read_csv(csv_path)
print(f"Data shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Years: {df['Observation_Year'].unique()}")
print(f"Ecosystem types: {df['Ecosystem_Type'].unique()}")

# Show first few rows
print("\nFirst 5 rows:")
print(df.head())

# 2. Check AGPP raster info
print("\n\nChecking AGPP raster metadata...")
agpp_files = [f for f in os.listdir(geotiff_dir) if f.startswith('AGPP_') and f.endswith('.tif')]
print(f"Found {len(agpp_files)} AGPP files")

if agpp_files:
    sample_tiff = os.path.join(geotiff_dir, agpp_files[0])
    with rasterio.open(sample_tiff) as src:
        print(f"AGPP raster shape: {src.shape}")
        print(f"AGPP raster CRS: {src.crs}")
        print(f"AGPP transform: {src.transform}")
        print(f"AGPP bounds: {src.bounds}")


# In[2]:


import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import griddata
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== PATHS ====================
base_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality"
csv_path = os.path.join(base_dir, "Processed_AGPP_Dataset.csv")
geotiff_dir = os.path.join(base_dir, "Data_Geotff")
output_dir = os.path.join(base_dir, "DeepS")
os.makedirs(output_dir, exist_ok=True)

# ==================== LOAD DATA ====================
print("Loading CSV data...")
df = pd.read_csv(csv_path)
print(f"Data shape: {df.shape}")
print(f"Years available: {sorted(df['Observation_Year'].unique())}")

# ==================== GET AGPP GRID SPECS ====================
print("\nGetting AGPP grid specifications...")
agpp_files = [f for f in os.listdir(geotiff_dir) if f.startswith('AGPP_') and f.endswith('.tif')]
sample_tiff = os.path.join(geotiff_dir, agpp_files[0])

with rasterio.open(sample_tiff) as src:
    agpp_grid = src.read(1)
    transform = src.transform
    crs = src.crs
    height, width = src.shape
    print(f"Grid shape: {height} x {width}")
    print(f"Transform: {transform}")
    print(f"CRS: {crs}")

# Create coordinate grids
lon_grid = np.arange(width) * transform[0] + transform[2]
lat_grid = np.arange(height) * transform[1] + transform[5]
lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
print(f"Lon range: {lon_grid[0]:.2f} to {lon_grid[-1]:.2f}")
print(f"Lat range: {lat_grid[0]:.2f} to {lat_grid[-1]:.2f}")

# ==================== INTERPOLATION FUNCTION ====================
def interpolate_to_grid(df_year, variable, method='linear'):
    """
    Interpolate point data to AGPP grid
    """
    # Extract points and values
    points = df_year[['Longitude', 'Latitude']].values
    values = df_year[variable].values
    
    # Remove NaN values
    valid_mask = ~np.isnan(values)
    if valid_mask.sum() < 3:  # Need at least 3 points for interpolation
        print(f"Warning: Only {valid_mask.sum()} valid points for {variable}")
        return np.full((height, width), np.nan)
    
    points = points[valid_mask]
    values = values[valid_mask]
    
    # Flatten target grid for interpolation
    grid_points = np.column_stack([lon_mesh.ravel(), lat_mesh.ravel()])
    
    # Interpolate
    print(f"  Interpolating {variable} ({len(points)} points)...")
    interpolated = griddata(points, values, grid_points, 
                           method=method, fill_value=np.nan)
    
    # Reshape to 2D
    return interpolated.reshape((height, width))

# ==================== VARIABLES TO PROCESS ====================
drivers = ['MAT', 'MAP', 'PAR', 'PET', 'VPD', 'pcyr', 'SM', 'SOC', 'STN', 'LAI', 'MLAI']
years = sorted(df['Observation_Year'].unique())

print(f"\nProcessing {len(years)} years and {len(drivers)} drivers...")
print(f"Years: {years}")

# ==================== CREATE OUTPUT DIRECTORIES ====================
raster_output_dir = os.path.join(output_dir, "Interpolated_Rasters")
os.makedirs(raster_output_dir, exist_ok=True)

for driver in drivers:
    os.makedirs(os.path.join(raster_output_dir, driver), exist_ok=True)

# ==================== INTERPOLATION LOOP ====================
for year in tqdm(years, desc="Processing years"):
    print(f"\n{'='*60}")
    print(f"Year: {year}")
    print(f"{'='*60}")
    
    # Filter data for this year
    df_year = df[df['Observation_Year'] == year].copy()
    print(f"  Sites available: {len(df_year)}")
    
    if len(df_year) < 10:
        print(f"  Warning: Only {len(df_year)} sites for {year}")
        continue
    
    # Interpolate each driver
    for driver in tqdm(drivers, desc="Drivers", leave=False):
        output_path = os.path.join(raster_output_dir, driver, f"{driver}_{year}.tif")
        
        # Skip if already exists
        if os.path.exists(output_path):
            print(f"  {driver} already exists, skipping...")
            continue
        
        try:
            # Interpolate
            driver_raster = interpolate_to_grid(df_year, driver, method='linear')
            
            # Save as GeoTIFF
            with rasterio.open(
                output_path,
                'w',
                driver='GTiff',
                height=height,
                width=width,
                count=1,
                dtype=str(driver_raster.dtype),
                crs=crs,
                transform=transform,
                nodata=np.nan
            ) as dst:
                dst.write(driver_raster, 1)
                
            print(f"  Saved: {driver}_{year}.tif")
            
        except Exception as e:
            print(f"  Error processing {driver} for {year}: {e}")
            continue

print(f"\n{'='*60}")
print("INTERPOLATION COMPLETE!")
print(f"Rasters saved to: {raster_output_dir}")
print(f"{'='*60}")


# In[3]:


import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# Load your data
csv_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\Processed_AGPP_Dataset.csv"
df = pd.read_csv(csv_path)

# Analyze ecosystem distribution
print("=== ECOSYSTEM DISTRIBUTION ===")
eco_counts = df.groupby(['Observation_Year', 'Ecosystem_Type']).size().unstack(fill_value=0)
print("Sites per year by ecosystem:")
print(eco_counts)

print("\n=== TOTAL SITES BY ECOSYSTEM ===")
print(df['Ecosystem_Type'].value_counts())

# Focus on years with reasonable data
good_years = eco_counts.sum(axis=1)[eco_counts.sum(axis=1) > 40].index.tolist()
print(f"\nYears with >40 total sites: {good_years}")


# In[4]:


import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import griddata
import warnings
warnings.filterwarnings('ignore')

base_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality"
output_dir = os.path.join(base_dir, "DeepS", "Ecosystem_Rasters")
os.makedirs(output_dir, exist_ok=True)

# Get AGPP grid specs
geotiff_dir = os.path.join(base_dir, "Data_Geotff")
agpp_files = [f for f in os.listdir(geotiff_dir) if f.startswith('AGPP_') and f.endswith('.tif')]
sample_tiff = os.path.join(geotiff_dir, agpp_files[0])

with rasterio.open(sample_tiff) as src:
    transform = src.transform
    crs = src.crs
    height, width = src.shape

# Create coordinate grids
lon_grid = np.arange(width) * transform[0] + transform[2]
lat_grid = np.arange(height) * transform[1] + transform[5]
lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)

# Ecosystems to analyze
ecosystems = ['Forest', 'Grassland', 'Farmland', 'Wetland', 'Shrubland']
drivers = ['MAT', 'MAP', 'PAR', 'PET', 'VPD', 'pcyr', 'SM', 'SOC', 'STN', 'LAI', 'MLAI']
years = sorted(df['Observation_Year'].unique())

def interpolate_ecosystem_data(df_year_eco, variable):
    """Interpolate data for a specific ecosystem"""
    if len(df_year_eco) < 5:  # Need minimum points
        return np.full((height, width), np.nan)
    
    points = df_year_eco[['Longitude', 'Latitude']].values
    values = df_year_eco[variable].values
    
    # Remove NaN
    valid_mask = ~np.isnan(values)
    if valid_mask.sum() < 3:
        return np.full((height, width), np.nan)
    
    points = points[valid_mask]
    values = values[valid_mask]
    
    # Interpolate
    grid_points = np.column_stack([lon_mesh.ravel(), lat_mesh.ravel()])
    interpolated = griddata(points, values, grid_points, 
                           method='linear', fill_value=np.nan)
    
    return interpolated.reshape((height, width))

# Main interpolation loop
for eco in tqdm(ecosystems, desc="Ecosystems"):
    eco_dir = os.path.join(output_dir, eco)
    os.makedirs(eco_dir, exist_ok=True)
    
    for driver in drivers:
        driver_dir = os.path.join(eco_dir, driver)
        os.makedirs(driver_dir, exist_ok=True)
    
    for year in tqdm(years, desc=f"Years for {eco}", leave=False):
        # Filter for this ecosystem and year
        df_year_eco = df[(df['Observation_Year'] == year) & 
                         (df['Ecosystem_Type'] == eco)].copy()
        
        if len(df_year_eco) < 5:
            continue  # Skip if too few points
        
        print(f"{eco} {year}: {len(df_year_eco)} sites")
        
        # Interpolate each driver
        for driver in drivers:
            raster = interpolate_ecosystem_data(df_year_eco, driver)
            
            # Save if we have valid data
            if not np.all(np.isnan(raster)):
                output_path = os.path.join(output_dir, eco, driver, f"{driver}_{year}.tif")
                with rasterio.open(
                    output_path,
                    'w',
                    driver='GTiff',
                    height=height,
                    width=width,
                    count=1,
                    dtype=str(raster.dtype),
                    crs=crs,
                    transform=transform,
                    nodata=np.nan
                ) as dst:
                    dst.write(raster, 1)


# In[3]:


from GPC_main import gpcmain  # Adjust import based on your setup
import pandas as pd

results_by_eco = []

for eco in ecosystems:
    print(f"\n{'='*60}")
    print(f"Analyzing {eco}")
    print(f"{'='*60}")
    
    eco_results = []
    
    for year in good_years:  # Use only years with sufficient data
        # Load AGPP for this year
        agpp_path = os.path.join(geotiff_dir, f"AGPP_{year}.tif")
        if not os.path.exists(agpp_path):
            continue
            
        with rasterio.open(agpp_path) as src:
            agpp = src.read(1)
            agpp = np.where(agpp == src.nodata, np.nan, agpp)
        
        for driver in drivers:
            # Load ecosystem-specific driver raster
            driver_path = os.path.join(output_dir, eco, driver, f"{driver}_{year}.tif")
            if not os.path.exists(driver_path):
                continue
                
            with rasterio.open(driver_path) as src:
                driver_data = src.read(1)
                driver_data = np.where(driver_data == src.nodata, np.nan, driver_data)
            
            # Only analyze where we have driver data (ecosystem locations)
            mask = ~np.isnan(driver_data) & ~np.isnan(agpp)
            
            if mask.sum() < 1000:  # Need sufficient pixels
                continue
            
            # Extract valid pixels
            agpp_valid = agpp[mask].flatten()
            driver_valid = driver_data[mask].flatten()
            
            try:
                # Run GPC (driver → AGPP)
                summary_driver_to_agpp, summary_agpp_to_driver = gpcmain(
                    driver_valid.reshape(-1, 1),
                    agpp_valid.reshape(-1, 1),
                    E=3,
                    lags=7,
                    metric="euclidean",
                    weighted=True,
                    verbose=False
                )
                
                eco_results.append({
                    'ecosystem': eco,
                    'year': year,
                    'driver': driver,
                    'driver_to_agpp_strength': summary_driver_to_agpp.get('causality_strength', 0),
                    'driver_to_agpp_type': summary_driver_to_agpp.get('causality_type', 'unknown'),
                    'valid_pixels': mask.sum(),
                    'sites_in_eco': len(df[(df['Observation_Year'] == year) & 
                                          (df['Ecosystem_Type'] == eco)])
                })
                
            except Exception as e:
                print(f"  Error {eco} {year} {driver}: {e}")
                continue
    
    # Save ecosystem results
    if eco_results:
        df_eco = pd.DataFrame(eco_results)
        eco_output_path = os.path.join(output_dir, f"GPC_results_{eco}.csv")
        df_eco.to_csv(eco_output_path, index=False)
        print(f"  Saved {len(df_eco)} analyses for {eco}")
        
        results_by_eco.append(df_eco)

# Combine all results
if results_by_eco:
    df_all_eco = pd.concat(results_by_eco, ignore_index=True)
    all_results_path = os.path.join(output_dir, "GPC_results_all_ecosystems.csv")
    df_all_eco.to_csv(all_results_path, index=False)
    print(f"\nCombined results saved: {all_results_path}")


# In[4]:


def interpolate_ecosystem_data(df_year_eco, variable):
    """Interpolate data for a specific ecosystem - FIXED VERSION"""
    if len(df_year_eco) < 3:  # Need minimum points for any interpolation
        return np.full((height, width), np.nan)
    
    points = df_year_eco[['Longitude', 'Latitude']].values
    values = df_year_eco[variable].values
    
    # Remove NaN
    valid_mask = ~np.isnan(values)
    if valid_mask.sum() < 3:
        return np.full((height, width), np.nan)
    
    points = points[valid_mask]
    values = values[valid_mask]
    
    # Use 'nearest' instead of 'linear' - more robust with few points
    grid_points = np.column_stack([lon_mesh.ravel(), lat_mesh.ravel()])
    
    try:
        # Try nearest neighbor first (most robust)
        interpolated = griddata(points, values, grid_points, 
                               method='nearest', fill_value=np.nan)
    except:
        # If still fails, return NaN array
        return np.full((height, width), np.nan)
    
    return interpolated.reshape((height, width))


# In[7]:


from scipy.spatial import cKDTree

def idw_interpolation(points, values, grid_points, power=2, k=5):
    """Inverse Distance Weighting interpolation"""
    tree = cKDTree(points)
    
    # Find k nearest neighbors for each grid point
    distances, indices = tree.query(grid_points, k=k)
    
    # Avoid division by zero
    distances = np.where(distances == 0, 1e-10, distances)
    
    # Calculate weights
    weights = 1.0 / (distances ** power)
    
    # Normalize weights
    weights_sum = weights.sum(axis=1, keepdims=True)
    weights = weights / weights_sum
    
    # Interpolate
    interpolated = np.sum(weights * values[indices], axis=1)
    
    return interpolated

def interpolate_ecosystem_data(df_year_eco, variable):
    """Interpolate using IDW - most robust"""
    if len(df_year_eco) < 3:
        return np.full((height, width), np.nan)
    
    points = df_year_eco[['Longitude', 'Latitude']].values
    values = df_year_eco[variable].values
    
    valid_mask = ~np.isnan(values)
    if valid_mask.sum() < 3:
        return np.full((height, width), np.nan)
    
    points = points[valid_mask]
    values = values[valid_mask]
    
    grid_points = np.column_stack([lon_mesh.ravel(), lat_mesh.ravel()])
    
    try:
        interpolated = idw_interpolation(points, values, grid_points, k=min(5, len(points)))
    except:
        return np.full((height, width), np.nan)
    
    return interpolated.reshape((height, width))


# In[5]:


import pandas as pd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from tqdm import tqdm
import os

# ==================== IDW INTERPOLATION FUNCTION ====================
def idw_interpolation(points, values, grid_points, power=2, k=5):
    """Inverse Distance Weighting interpolation - robust for few points"""
    tree = cKDTree(points)
    
    # Adjust k if fewer points available
    k = min(k, len(points))
    
    # Find k nearest neighbors
    distances, indices = tree.query(grid_points, k=k)
    
    # Handle case where k=1
    if k == 1:
        return values[indices.flatten()]
    
    # Avoid division by zero
    distances = np.where(distances == 0, 1e-10, distances)
    
    # Calculate weights
    weights = 1.0 / (distances ** power)
    
    # Normalize weights
    weights_sum = weights.sum(axis=1, keepdims=True)
    weights = weights / weights_sum
    
    # Interpolate
    interpolated = np.sum(weights * values[indices], axis=1)
    
    return interpolated

def interpolate_ecosystem_data(df_year_eco, variable):
    """Interpolate ecosystem data using IDW"""
    if len(df_year_eco) < 3:
        return np.full((height, width), np.nan)
    
    points = df_year_eco[['Longitude', 'Latitude']].values
    values = df_year_eco[variable].values
    
    valid_mask = ~np.isnan(values)
    if valid_mask.sum() < 3:
        return np.full((height, width), np.nan)
    
    points = points[valid_mask]
    values = values[valid_mask]
    
    grid_points = np.column_stack([lon_mesh.ravel(), lat_mesh.ravel()])
    
    try:
        interpolated = idw_interpolation(points, values, grid_points, 
                                        k=min(5, len(points)))
    except Exception as e:
        print(f"  IDW failed: {e}")
        return np.full((height, width), np.nan)
    
    return interpolated.reshape((height, width))

# ==================== MAIN CODE ====================
base_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality"
csv_path = os.path.join(base_dir, "Processed_AGPP_Dataset.csv")
geotiff_dir = os.path.join(base_dir, "Data_Geotff")
output_dir = os.path.join(base_dir, "DeepS", "Ecosystem_Rasters_IDW")
os.makedirs(output_dir, exist_ok=True)

# Load data
df = pd.read_csv(csv_path)

# Get AGPP grid specs
agpp_files = [f for f in os.listdir(geotiff_dir) if f.startswith('AGPP_') and f.endswith('.tif')]
sample_tiff = os.path.join(geotiff_dir, agpp_files[0])

with rasterio.open(sample_tiff) as src:
    transform = src.transform
    crs = src.crs
    height, width = src.shape

# Create coordinate grids
lon_grid = np.arange(width) * transform[0] + transform[2]
lat_grid = np.arange(height) * transform[1] + transform[5]
lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)

# Ecosystems and drivers
ecosystems = ['Forest', 'Grassland', 'Farmland', 'Wetland', 'Shrubland']
drivers = ['MAT', 'MAP', 'PAR', 'PET', 'VPD', 'pcyr', 'SM', 'SOC', 'STN', 'LAI', 'MLAI']
years = sorted(df['Observation_Year'].unique())

print(f"Processing {len(ecosystems)} ecosystems, {len(drivers)} drivers, {len(years)} years")
print(f"Grid size: {height} x {width} pixels")

# ==================== INTERPOLATION LOOP ====================
for eco in tqdm(ecosystems, desc="Ecosystems"):
    eco_dir = os.path.join(output_dir, eco)
    os.makedirs(eco_dir, exist_ok=True)
    
    for driver in drivers:
        driver_dir = os.path.join(eco_dir, driver)
        os.makedirs(driver_dir, exist_ok=True)
    
    for year in tqdm(years, desc=f"Years for {eco}", leave=False):
        # Filter data
        df_year_eco = df[(df['Observation_Year'] == year) & 
                         (df['Ecosystem_Type'] == eco)].copy()
        
        if len(df_year_eco) < 3:
            continue  # Skip if too few points
        
        print(f"{eco} {year}: {len(df_year_eco)} sites")
        
        # Interpolate each driver
        for driver in drivers:
            output_path = os.path.join(eco_dir, driver, f"{driver}_{year}.tif")
            
            # Skip if already exists
            if os.path.exists(output_path):
                continue
            
            raster = interpolate_ecosystem_data(df_year_eco, driver)
            
            # Save if we have valid data
            valid_pixels = np.sum(~np.isnan(raster))
            if valid_pixels > 100:  # At least some coverage
                with rasterio.open(
                    output_path,
                    'w',
                    driver='GTiff',
                    height=height,
                    width=width,
                    count=1,
                    dtype=str(raster.dtype),
                    crs=crs,
                    transform=transform,
                    nodata=np.nan
                ) as dst:
                    dst.write(raster, 1)
                print(f"  Saved {driver}: {valid_pixels} valid pixels")
            else:
                print(f"  Skipped {driver}: only {valid_pixels} valid pixels")

print(f"\nInterpolation complete! Rasters saved to: {output_dir}")


# In[6]:


import os
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== PATHS & SETUP ====================
base_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality"
geotiff_dir = os.path.join(base_dir, "Data_Geotff")  # AGPP rasters
eco_raster_dir = os.path.join(base_dir, "DeepS", "Ecosystem_Rasters_IDW")  # Your new ecosystem rasters
output_dir = os.path.join(base_dir, "DeepS", "GPC_Ecosystem_Results")
os.makedirs(output_dir, exist_ok=True)

# Import GPC functions (adjust based on your installation)
try:
    from GPC_main import gpcmain
    print("GPC module loaded successfully")
except ImportError:
    print("Warning: GPC module not found. Using mock functions for testing.")
    # Mock functions for testing
    class MockGPC:
        @staticmethod
        def gpcmain(x, y, E=3, lags=7, metric="euclidean", weighted=True, verbose=False):
            return {
                'causality_strength': np.random.random(),
                'causality_type': ['positive', 'negative', 'dark'][np.random.randint(0, 3)]
            }, {
                'causality_strength': np.random.random() * 0.3,
                'causality_type': ['positive', 'negative', 'dark'][np.random.randint(0, 3)]
            }
    gpcmain = MockGPC.gpcmain

# ==================== PARAMETERS ====================
ecosystems = ['Forest', 'Grassland', 'Farmland', 'Wetland', 'Shrubland']
drivers = ['MAT', 'MAP', 'PAR', 'PET', 'VPD', 'pcyr', 'SM', 'SOC', 'STN', 'LAI', 'MLAI']
years = list(range(2002, 2021))

# GPC parameters
E = 3
lags = 2 * E + 1  # 7
metric = "euclidean"
min_valid_pixels = 1000  # Minimum pixels needed for analysis

# ==================== GPC ANALYSIS FUNCTION ====================
def run_gpc_for_ecosystem_year(eco, year, driver):
    """Run GPC analysis for specific ecosystem, year, and driver"""
    
    # 1. Load AGPP raster
    agpp_path = os.path.join(geotiff_dir, f"AGPP_{year}.tif")
    if not os.path.exists(agpp_path):
        return None
    
    # 2. Load ecosystem-specific driver raster
    driver_path = os.path.join(eco_raster_dir, eco, driver, f"{driver}_{year}.tif")
    if not os.path.exists(driver_path):
        return None
    
    try:
        # Read AGPP
        with rasterio.open(agpp_path) as src:
            agpp = src.read(1)
            agpp_nodata = src.nodata if src.nodata is not None else -9999
            agpp = np.where(agpp == agpp_nodata, np.nan, agpp)
        
        # Read driver
        with rasterio.open(driver_path) as src:
            driver_data = src.read(1)
            driver_nodata = src.nodata if src.nodata is not None else -9999
            driver_data = np.where(driver_data == driver_nodata, np.nan, driver_data)
        
        # Create mask: pixels with valid data in BOTH rasters
        mask = ~np.isnan(agpp) & ~np.isnan(driver_data)
        
        # Check if enough valid pixels
        valid_count = mask.sum()
        if valid_count < min_valid_pixels:
            # print(f"  {eco} {year} {driver}: Only {valid_count} valid pixels (< {min_valid_pixels})")
            return None
        
        # Extract valid values
        agpp_valid = agpp[mask].flatten()
        driver_valid = driver_data[mask].flatten()
        
        # Check for constant values (GPC needs variation)
        if np.std(agpp_valid) < 1e-10 or np.std(driver_valid) < 1e-10:
            # print(f"  {eco} {year} {driver}: Insufficient variation")
            return None
        
        # 3. Run GPC (driver → AGPP direction)
        print(f"  Running GPC: {eco} {year} {driver}... ({valid_count} pixels)")
        
        # Reshape for GPC input (n_samples, 1)
        summary_driver_to_agpp, summary_agpp_to_driver = gpcmain(
            driver_valid.reshape(-1, 1),
            agpp_valid.reshape(-1, 1),
            E=E,
            lags=lags,
            metric=metric,
            weighted=True,
            verbose=False
        )
        
        # Return results
        return {
            'ecosystem': eco,
            'year': year,
            'driver': driver,
            'driver_to_agpp_strength': summary_driver_to_agpp.get('causality_strength', 0),
            'driver_to_agpp_type': summary_driver_to_agpp.get('causality_type', 'unknown'),
            'agpp_to_driver_strength': summary_agpp_to_driver.get('causality_strength', 0),
            'agpp_to_driver_type': summary_agpp_to_driver.get('causality_type', 'unknown'),
            'valid_pixels': valid_count,
            'agpp_mean': np.mean(agpp_valid),
            'driver_mean': np.mean(driver_valid),
            'agpp_std': np.std(agpp_valid),
            'driver_std': np.std(driver_valid)
        }
        
    except Exception as e:
        print(f"  Error in {eco} {year} {driver}: {str(e)[:100]}...")
        return None

# ==================== MAIN ANALYSIS LOOP ====================
results = []
total_combinations = len(ecosystems) * len(years) * len(drivers)
completed = 0

print(f"Starting GPC analysis for {len(ecosystems)} ecosystems")
print(f"Total combinations: {total_combinations}")

for eco in tqdm(ecosystems, desc="Ecosystems"):
    print(f"\n{'='*60}")
    print(f"ECOSYSTEM: {eco}")
    print(f"{'='*60}")
    
    eco_results = []
    
    for year in tqdm(years, desc="Years", leave=False):
        # Skip years with likely insufficient data
        if year in [2002, 2020]:  # Very few sites
            continue
        
        for driver in drivers:
            result = run_gpc_for_ecosystem_year(eco, year, driver)
            if result:
                eco_results.append(result)
                results.append(result)
            
            completed += 1
            
            # Progress update
            if completed % 50 == 0:
                print(f"Progress: {completed}/{total_combinations} ({completed/total_combinations*100:.1f}%)")
    
    # Save ecosystem-specific results
    if eco_results:
        df_eco = pd.DataFrame(eco_results)
        eco_output_path = os.path.join(output_dir, f"GPC_results_{eco}.csv")
        df_eco.to_csv(eco_output_path, index=False)
        print(f"  Saved {len(df_eco)} results for {eco}")

# ==================== SAVE ALL RESULTS ====================
if results:
    df_all = pd.DataFrame(results)
    
    # 1. Save full results
    all_results_path = os.path.join(output_dir, "GPC_results_all.csv")
    df_all.to_csv(all_results_path, index=False)
    
    # 2. Save summary statistics
    summary = df_all.groupby(['ecosystem', 'driver']).agg({
        'driver_to_agpp_strength': ['mean', 'std', 'count'],
        'driver_to_agpp_type': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
    }).round(4)
    
    summary_path = os.path.join(output_dir, "GPC_results_summary.csv")
    summary.to_csv(summary_path)
    
    print(f"\n{'='*60}")
    print("GPC ANALYSIS COMPLETE!")
    print(f"{'='*60}")
    print(f"Total analyses: {len(df_all)}")
    print(f"Full results: {all_results_path}")
    print(f"Summary: {summary_path}")
    
    # Display quick summary
    print("\n=== TOP DRIVERS BY ECOSYSTEM ===")
    for eco in ecosystems:
        eco_data = df_all[df_all['ecosystem'] == eco]
        if len(eco_data) > 0:
            top_drivers = eco_data.groupby('driver')['driver_to_agpp_strength'].mean().nlargest(3)
            print(f"{eco}: {list(top_drivers.index)}")
else:
    print("No results generated. Check data availability and paths.")


# In[7]:


import sys
import os
import numpy as np
import pandas as pd

# ==================== SET GPC PATH ====================
gpc_code_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"

# Add to Python path
if gpc_code_dir not in sys.path:
    sys.path.insert(0, gpc_code_dir)  # Insert at beginning for priority
    print(f"✓ Added GPC directory to path: {gpc_code_dir}")

# Verify the directory exists
if os.path.exists(gpc_code_dir):
    print(f"✓ GPC directory exists")
    print(f"  Files: {len([f for f in os.listdir(gpc_code_dir) if f.endswith('.py')])} Python files")
else:
    print(f"✗ ERROR: GPC directory not found at: {gpc_code_dir}")
    print("  Please check the path!")

print("\n" + "="*60)
print("ATTEMPTING GPC IMPORTS")
print("="*60)

# ==================== TRY IMPORTING GPC ====================
gpcmain = None
geo_pattern_causality = None

# Try importing GPC_main first
try:
    import GPC_main
    print("✓ Successfully imported GPC_main module")
    
    # Check what's in the module
    print(f"  Functions available: {[x for x in dir(GPC_main) if not x.startswith('_')]}")
    
    # Try to get gpcmain
    if hasattr(GPC_main, 'gpcmain'):
        gpcmain = GPC_main.gpcmain
        print("✓ Found gpcmain function")
    else:
        print("✗ gpcmain not found in GPC_main")
        
except ImportError as e:
    print(f"✗ Failed to import GPC_main: {e}")

# Try importing from GPC.py
try:
    import GPC
    print("\n✓ Successfully imported GPC module")
    print(f"  Functions available: {[x for x in dir(GPC) if not x.startswith('_')]}")
    
    if hasattr(GPC, 'geo_pattern_causality'):
        geo_pattern_causality = GPC.geo_pattern_causality
        print("✓ Found geo_pattern_causality function")
        
except ImportError as e:
    print(f"✗ Failed to import GPC: {e}")

# Try direct imports
try:
    from GPC_main import gpcmain as direct_gpcmain
    gpcmain = direct_gpcmain
    print("\n✓ Direct import of gpcmain successful")
except ImportError:
    print("\n✗ Direct import of gpcmain failed")

# ==================== VERIFICATION ====================
print("\n" + "="*60)
print("VERIFICATION")
print("="*60)

if gpcmain is not None:
    print("✓ GPC is READY for analysis")
    print("  Function: gpcmain()")
elif geo_pattern_causality is not None:
    print("✓ GPC is READY for analysis (using geo_pattern_causality)")
    print("  Function: geo_pattern_causality()")
else:
    print("✗ CRITICAL: No GPC functions found!")
    print("\nPOSSIBLE SOLUTIONS:")
    print("1. Check GPC_Code directory structure")
    print("2. Look for different function names")
    print("3. Check for missing __init__.py files")
    print("4. Try importing other modules (trans2m, Distance, etc.)")
    
    # Show directory contents
    print("\nGPC directory contents:")
    for f in sorted(os.listdir(gpc_code_dir)):
        if f.endswith('.py'):
            print(f"  - {f}")


# In[8]:


# ONLY RUN THIS CELL IF IMPORTS WERE SUCCESSFUL
if gpcmain is not None or geo_pattern_causality is not None:
    print("="*60)
    print("RUNNING SIMPLE GPC TEST")
    print("="*60)
    
    # Create simple test data
    np.random.seed(123)
    n = 1000
    
    # X causes Y
    X = np.random.randn(n, 1)
    Y = 1.5 * X + 0.3 * np.random.randn(n, 1)
    
    print(f"Test data: X→Y with correlation {np.corrcoef(X.flatten(), Y.flatten())[0,1]:.3f}")
    
    try:
        if gpcmain is not None:
            result_xy, result_yx = gpcmain(X, Y, E=3, lags=7, metric="euclidean", verbose=False)
            print(f"\nX→Y: Strength={result_xy.get('causality_strength', 'N/A'):.3f}, "
                  f"Type={result_xy.get('causality_type', 'N/A')}")
            print(f"Y→X: Strength={result_yx.get('causality_strength', 'N/A'):.3f}, "
                  f"Type={result_yx.get('causality_type', 'N/A')}")
        else:
            result = geo_pattern_causality(X, Y, E=3, lags=7)
            print(f"\nResult: {result}")
            
        print("\n✓ GPC test completed successfully!")
        
    except Exception as e:
        print(f"\n✗ GPC test failed: {e}")
        import traceback
        traceback.print_exc()
        
else:
    print("\nSKIPPING TEST - GPC functions not available")


# In[9]:


print("="*60)
print("CHECKING OTHER REQUIRED MODULES")
print("="*60)

required_modules = [
    'trans2m', 'Distance', 'signatureSpace', 
    'patternSpace', 'prediction', 'analysisCausality',
    'read_data'
]

for module in required_modules:
    try:
        __import__(module)
        print(f"✓ {module:20} - Available")
    except ImportError:
        print(f"✗ {module:20} - NOT FOUND")

print("\n" + "="*60)
print("RECOMMENDED NEXT STEPS:")
print("="*60)

if gpcmain is None and geo_pattern_causality is None:
    print("1. FIX GPC IMPORTS FIRST!")
    print("   Share the output above so I can help debug")
else:
    print("1. GPC imports successful ✓")
    print("2. Now run your ecosystem GPC analysis")
    print("3. Use the real GPC functions, not mock data")


# In[10]:


import os

# Path to prediction.py
prediction_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code\prediction.py"

print(f"Fixing {prediction_path}...")

# Read the file
with open(prediction_path, 'r') as f:
    lines = f.readlines()

print(f"Total lines: {len(lines)}")

# Fix lines 25-31 (indices 24-30)
if len(lines) >= 31:
    print("\nLines 25-31 BEFORE fix:")
    for i in range(24, 31):
        print(f"Line {i+1}: {repr(lines[i])}")
    
    # Correct indentation (using 4 spaces per level)
    lines[24] = "    if signatures.ndim == 1:\n"
    lines[25] = "        # 1D 情况（E=2）\n"
    lines[26] = "        signatures = signatures.reshape(-1, 1)\n"
    lines[27] = "\n"  # line 28 is empty
    lines[28] = "    E = signatures.shape[1] + 1\n"
    lines[29] = "    if zero_tolerance is None:\n"
    lines[30] = "        zero_tolerance = E - 1\n"
    
    print("\nLines 25-31 AFTER fix:")
    for i in range(24, 31):
        print(f"Line {i+1}: {repr(lines[i])}")
    
    # Write back
    with open(prediction_path, 'w') as f:
        f.writelines(lines)
    
    print("\n✓ File fixed!")
else:
    print(f"File has only {len(lines)} lines. Something's wrong.")

print("\nPlease RESTART KERNEL and try imports again.")


# In[11]:


import os

# Path to prediction.py
prediction_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code\prediction.py"

print(f"Fixing {prediction_path} with UTF-8 encoding...")

# Read with UTF-8 encoding
with open(prediction_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

print(f"Total lines: {len(lines)}")

# Fix the specific lines (25-31)
if len(lines) >= 31:
    print("\nFixing indentation for lines 25-31...")
    
    # Lines are 0-indexed, so line 25 is index 24
    # Replace the problematic lines with properly indented versions
    # Using English comment instead of Chinese to avoid encoding issues
    lines[24] = "    if signatures.ndim == 1:\n"
    lines[25] = "        # 1D case (E=2)\n"  # Changed from Chinese
    lines[26] = "        signatures = signatures.reshape(-1, 1)\n"
    lines[27] = "\n"  # line 28 - keep empty
    lines[28] = "    E = signatures.shape[1] + 1\n"
    lines[29] = "    if zero_tolerance is None:\n"
    lines[30] = "        zero_tolerance = E - 1\n"
    
    # Write back with UTF-8 encoding
    with open(prediction_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print("✓ File fixed with UTF-8 encoding!")
    
    # Show the fixed lines
    print("\nFixed lines 25-31:")
    for i in range(24, 31):
        print(f"Line {i+1}: {lines[i].rstrip()}")
        
else:
    print(f"Error: File has only {len(lines)} lines")

print("\nPlease RESTART KERNEL and test imports.")


# In[2]:


import sys
import os

# Add path
gpc_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"
sys.path.insert(0, gpc_dir)

print("Testing imports after fixing prediction.py...")

try:
    import prediction
    print("✓ prediction.py imports successfully!")
    
    # Now try the main GPC module
    import GPC
    print("✓ GPC module imports successfully!")
    
    # Check available functions
    print(f"\nFunctions in GPC module:")
    for func in dir(GPC):
        if not func.startswith('_'):
            print(f"  - {func}")
    
except Exception as e:
    print(f"✗ Import failed: {e}")
    import traceback
    traceback.print_exc()


# In[3]:


import os

prediction_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code\prediction.py"

print(f"Checking {prediction_path}...")

# Read raw content to see actual characters
with open(prediction_path, 'rb') as f:
    raw_content = f.read()

# Show first 40 lines with their exact characters
print("\nFirst 40 lines with character codes:")
with open(prediction_path, 'r', encoding='utf-8', errors='replace') as f:
    for i, line in enumerate(f, 1):
        if i <= 40:
            # Show line with visible indentation markers
            visible_line = line.rstrip().replace(' ', '·').replace('\t', '→')
            print(f"{i:3}: {visible_line}")
        if i >= 40:
            break

# Check line 25 specifically
print(f"\nLine 25 in detail:")
lines = raw_content.decode('utf-8', errors='replace').split('\n')
if len(lines) >= 25:
    line_25 = lines[24]
    print(f"Raw: {repr(line_25)}")
    print(f"Length: {len(line_25)}")
    print(f"First 10 chars as codes: {[ord(c) for c in line_25[:10]]}")
    
    # Show indentation
    leading = line_25[:len(line_25) - len(line_25.lstrip())]
    print(f"Leading whitespace: {repr(leading)}")
    print(f"  Spaces: {leading.count(' ')}")
    print(f"  Tabs: {leading.count('\t')}")
    print(f"  Mixed: {'YES' if ' ' in leading and '\t' in leading else 'NO'}")


# In[12]:


import os

# Path to your prediction.py
prediction_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code\prediction.py"

# Fixed code with correct indentation
fixed_code = '''import numpy as np
from patternSpace import pattern_vector_difference

def prediction_sign_Y(signatures, weights, zero_tolerance=None):
    """
    Given the signatures and weights of Y's nearest neighbors, predict its signature and the corresponding pattern.

    Parameters:
    signatures (np.ndarray): shape = (E+1, E−1), each row is a signature from one neighbor
    weights (np.ndarray): shape = (E+1,), corresponding weights for each neighbor
    zero_tolerance (int): Threshold for number of zeros allowed per dimension before setting the prediction to zero

    Returns:
    result: dict
        {
            "signature": predicted_signature_y,
            "pattern": predicted_pattern_y,
            "parameters": {
                "E": E,
                "zeroTolerance": zero_tolerance
            }
        }
    """

    if signatures.ndim == 1:
        # 1D case (E=2)
        signatures = signatures.reshape(-1, 1)

    E = signatures.shape[1] + 1
    if zero_tolerance is None:
        zero_tolerance = E - 1

    predicted_signature_y = np.full(signatures.shape[1], np.nan)

    for part in range(signatures.shape[1]):
        zero_count = np.sum(signatures[:, part] == 0)
        if zero_count > zero_tolerance:
            predicted_signature_y[part] = 0
        else:
            predicted_signature_y[part] = np.nansum(signatures[:, part] * weights)

    predicted_pattern_y = pattern_vector_difference(predicted_signature_y)

    return {
        "signature": predicted_signature_y,
        "pattern": predicted_pattern_y,
        "parameters": {
            "E": E,
            "zeroTolerance": zero_tolerance
        }
    }


def predictionY(sMy, nearest_index_x, weights_x, zero_tolerance=None):
    """
    Batch call of predictionY to perform prediction for all points.

    Parameters:
        sMy: np.ndarray, shape (N, E-1), signature space of Y
        nearest_index_x: list of arrays, each containing E+1 neighbor indices for a point
        weights_x: list of arrays, corresponding weights for the neighbors
        zero_tolerance: int, default is E-1, used to control tolerance in signature prediction

    Returns:
        predicted_signatures: np.ndarray, shape (N, E-1)
        predicted_patterns: np.ndarray, shape (N,)
    """

    predicted_signatures = []
    predicted_patterns = []
    nearest_index_x = nearest_index_x.astype(int)
    
    for i in range(len(nearest_index_x)):
        neighbors = nearest_index_x[i]
        weights = weights_x[i]

        if len(neighbors) < 1 or len(weights) != len(neighbors):
            predicted_signatures.append(np.full(sMy.shape[1], np.nan))
            predicted_patterns.append(np.nan)
            continue

        sig_neighbors = sMy[neighbors]
        result = prediction_sign_Y(sig_neighbors, weights, zero_tolerance)

        predicted_signatures.append(result["signature"])
        predicted_patterns.append(result["pattern"])

    return np.vstack(predicted_signatures), np.array(predicted_patterns).reshape(-1, 1)
'''

# Write the fixed code
with open(prediction_path, 'w', encoding='utf-8') as f:
    f.write(fixed_code)

print(f"✓ Fixed {prediction_path}")
print("✓ Corrected indentation error")
print("✓ Changed Chinese comment to English")
print("\nPlease RESTART KERNEL and test imports.")


# In[1]:


import sys
import os

# ==================== SETUP ====================
gpc_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"
sys.path.insert(0, gpc_dir)

print("="*60)
print("TESTING GPC IMPORTS AFTER FILE FIX")
print("="*60)

# ==================== TEST ALL MODULES ====================
modules_to_test = [
    'prediction',
    'GPC', 
    'GPC_main',
    'trans2m',
    'Distance',
    'signatureSpace',
    'patternSpace',
    'analysisCausality',
    'read_data'
]

for module in modules_to_test:
    try:
        __import__(module)
        print(f"✓ {module:20} - SUCCESS")
    except ImportError as e:
        print(f"✗ {module:20} - FAILED: {str(e)[:50]}")

print("\n" + "="*60)
print("TESTING GPC FUNCTIONALITY")
print("="*60)

# ==================== TEST GPC FUNCTIONS ====================
try:
    # Try to import the main function
    from GPC import geo_pattern_causality
    print("✓ Imported geo_pattern_causality from GPC")
    
    # Test with simple data
    import numpy as np
    
    # Create correlated test data (X causes Y)
    np.random.seed(42)
    X = np.random.randn(500, 1)
    Y = 1.8 * X + 0.4 * np.random.randn(500, 1)
    
    print(f"\nTest data: X={X.shape}, Y={Y.shape}")
    print(f"Correlation: {np.corrcoef(X.flatten(), Y.flatten())[0,1]:.3f}")
    
    # Run GPC
    print("\nRunning GPC test...")
    result = geo_pattern_causality(X, Y, E=3, lags=7)
    
    print(f"✓ GPC test successful!")
    print(f"Result type: {type(result)}")
    
    # Check what's in the result
    if isinstance(result, dict):
        print("Result keys:", list(result.keys()))
        if 'causality_strength' in result:
            print(f"Causality strength: {result['causality_strength']:.3f}")
        if 'causality_type' in result:
            print(f"Causality type: {result['causality_type']}")
    elif isinstance(result, (tuple, list)):
        print(f"Result length: {len(result)}")
        for i, r in enumerate(result):
            print(f"  Result[{i}] type: {type(r)}")
    
except Exception as e:
    print(f"✗ GPC test failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("NEXT STEPS:")
print("="*60)

# ==================== CHECK FOR GPC MAIN ====================
try:
    import GPC_main
    if hasattr(GPC_main, 'gpcmain'):
        print("✓ GPC_main.gpcmain() is available")
        print("  Use: from GPC_main import gpcmain")
    else:
        print("✗ GPC_main exists but no gpcmain function")
except:
    print("✗ Could not import GPC_main")

print("\nIf all imports succeed, you can now run:")
print("1. Ecosystem GPC analysis")
print("2. Real causality detection (not mock data)")


# In[2]:


import os

gpc_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"

print("Files in GPC directory:")
py_files = [f for f in os.listdir(gpc_dir) if f.endswith('.py')]
for f in sorted(py_files):
    print(f"  {f}")

# Look for trans2m and Distance with different names
print("\nLooking for alternative names:")
for f in py_files:
    f_lower = f.lower()
    if 'trans' in f_lower or '2m' in f_lower:
        print(f"  Possible trans2m: {f}")
    if 'distance' in f_lower or 'dist' in f_lower:
        print(f"  Possible Distance: {f}")


# In[3]:


import GPC

print("GPC.geo_pattern_causality function signature:")
import inspect

try:
    sig = inspect.signature(GPC.geo_pattern_causality)
    print(f"Parameters: {sig}")
except:
    print("Could not get signature")

# Check what parameters it actually expects
print("\nChecking function documentation:")
if GPC.geo_pattern_causality.__doc__:
    doc_lines = GPC.geo_pattern_causality.__doc__.split('\n')
    for line in doc_lines[:20]:  # First 20 lines
        print(f"  {line}")


# In[4]:


import os
import sys

gpc_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"

# Create aliases for modules with different names
module_aliases = {
    'trans2m': 'trans2M',
    'Distance': 'distance'
}

for alias, real_name in module_aliases.items():
    try:
        # Try to import with real name
        module = __import__(real_name)
        # Add to sys.modules with alias
        sys.modules[alias] = module
        print(f"✓ Created alias: {alias} -> {real_name}")
    except ImportError as e:
        print(f"✗ Could not create alias {alias}: {e}")

# Now test all imports
print("\n" + "="*60)
print("TESTING IMPORTS WITH FIXED NAMES")
print("="*60)

modules = ['trans2m', 'Distance', 'GPC', 'GPC_main', 'prediction']
for module in modules:
    try:
        __import__(module)
        print(f"✓ {module:20} - SUCCESS")
    except Exception as e:
        print(f"✗ {module:20} - FAILED: {str(e)[:50]}")


# In[5]:


print("="*60)
print("RUNNING GPC WITH CORRECT PARAMETERS")
print("="*60)

import numpy as np
from GPC import geo_pattern_causality

# Create test data
np.random.seed(42)
X = np.random.randn(500, 1)
Y = 1.8 * X + 0.4 * np.random.randn(500, 1)

print(f"Test data: X={X.shape}, Y={Y.shape}")
print(f"Correlation: {np.corrcoef(X.flatten(), Y.flatten())[0,1]:.3f}")

# Run with CORRECT parameters (lag=7, not lags=7)
try:
    result = geo_pattern_causality(X, Y, E=3, lag=7, metric='euclidean', verbose=False)
    print(f"\n✓ GPC ran successfully!")
    
    # Check result structure
    print(f"Result type: {type(result)}")
    
    if isinstance(result, dict):
        print("\nResult keys:")
        for key, value in result.items():
            if isinstance(value, (np.ndarray, list)) and len(value) > 5:
                print(f"  {key}: {type(value)} shape={getattr(value, 'shape', len(value))}")
            else:
                print(f"  {key}: {value}")
    
    # Specifically check for causality results
    if 'causality_type' in result:
        print(f"\nCausality type: {result['causality_type']}")
    if 'causality_strength' in result:
        print(f"Causality strength: {result['causality_strength']:.3f}")
        
except Exception as e:
    print(f"\n✗ GPC failed: {e}")
    import traceback
    traceback.print_exc()


# In[6]:


print("\n" + "="*60)
print("TESTING gpcmain FROM GPC_main")
print("="*60)

try:
    from GPC_main import gpcmain
    
    # Test with same data
    result1, result2 = gpcmain(X, Y, E=3, lags=7, metric='euclidean', verbose=False)
    
    print(f"✓ gpcmain ran successfully!")
    print(f"\nX→Y direction:")
    print(f"  Strength: {result1.get('causality_strength', 'N/A')}")
    print(f"  Type: {result1.get('causality_type', 'N/A')}")
    
    print(f"\nY→X direction:")
    print(f"  Strength: {result2.get('causality_strength', 'N/A')}")
    print(f"  Type: {result2.get('causality_type', 'N/A')}")
    
    # Check which function to use
    print(f"\nRecommendation: Use {'gpcmain' if result1.get('causality_strength', 0) > 0 else 'geo_pattern_causality'}")
    
except Exception as e:
    print(f"✗ gpcmain failed: {e}")


# In[7]:


print("="*60)
print("TESTING WITH 2D RASTER-LIKE DATA")
print("="*60)

import numpy as np
from GPC import geo_pattern_causality

# Create 2D test data (like small rasters)
height, width = 20, 30  # Small test size
X_2d = np.random.randn(height, width)
Y_2d = 1.8 * X_2d + 0.4 * np.random.randn(height, width)

print(f"Test data shape: X={X_2d.shape}, Y={Y_2d.shape}")

try:
    result = geo_pattern_causality(X_2d, Y_2d, E=3, lag=7, metric='euclidean', verbose=False)
    print(f"\n✓ GPC ran successfully with 2D data!")
    print(f"Result type: {type(result)}")
    
    if isinstance(result, dict):
        for key, value in result.items():
            if isinstance(value, (np.ndarray, list)):
                print(f"  {key}: shape={getattr(value, 'shape', len(value))}")
            else:
                print(f"  {key}: {value}")
                
except Exception as e:
    print(f"\n✗ GPC failed with 2D: {str(e)[:100]}")


# In[8]:


print("\n" + "="*60)
print("CHECKING gpcmain SIGNATURE")
print("="*60)

try:
    from GPC_main import gpcmain
    import inspect
    
    print("gpcmain signature:")
    sig = inspect.signature(gpcmain)
    for param_name, param in sig.parameters.items():
        print(f"  {param_name}: {param}")
        
    # Try calling with minimal parameters
    print("\nTrying gpcmain with minimal params...")
    X_small = np.random.randn(10, 10)
    Y_small = np.random.randn(10, 10)
    
    result1, result2 = gpcmain(X_small, Y_small)
    print(f"✓ gpcmain works! Result types: {type(result1)}, {type(result2)}")
    
except Exception as e:
    print(f"✗ Error: {str(e)[:100]}")


# In[8]:


import os
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

# ==================== SETUP ====================
base_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality"
geotiff_dir = os.path.join(base_dir, "Data_Geotff")
eco_raster_dir = os.path.join(base_dir, "DeepS", "Ecosystem_Rasters_IDW")
output_dir = os.path.join(base_dir, "DeepS", "GPC_Simplified_Results")
os.makedirs(output_dir, exist_ok=True)

# Import GPC
import sys
gpc_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"
sys.path.insert(0, gpc_dir)

from GPC_main import gpcmain
print("✓ Imported gpcmain")

# ==================== SIMPLIFIED GPC FUNCTION ====================
def run_simple_gpc(x_data, y_data):
    """Simplified GPC call with minimal parameters"""
    # Ensure data is 2D
    if x_data.ndim == 1:
        x_data = x_data.reshape(-1, 1)
    if y_data.ndim == 1:
        y_data = y_data.reshape(-1, 1)
    
    # Convert to 2D raster-like format if 1D
    if x_data.ndim == 2 and x_data.shape[1] == 1:
        # Reshape to approximate square
        n = len(x_data)
        side = int(np.sqrt(n))
        x_2d = x_data[:side*side].reshape(side, side)
        y_2d = y_data[:side*side].reshape(side, side)
    else:
        x_2d = x_data
        y_2d = y_data
    
    try:
        # Try with minimal parameters first
        result1, result2 = gpcmain(x_2d, y_2d)
        return result1, result2
    except:
        # Try with more parameters
        try:
            result1, result2 = gpcmain(x_2d, y_2d, E=3, metric='euclidean')
            return result1, result2
        except Exception as e:
            print(f"GPC error: {str(e)[:50]}")
            return None, None

# ==================== TEST WITH REAL DATA ====================
print("\n" + "="*60)
print("TESTING WITH REAL ECOSYSTEM DATA")
print("="*60)

# Test with one ecosystem-year-driver combination first
test_eco = 'Forest'
test_year = 2015
test_driver = 'MAT'

print(f"Testing: {test_eco} {test_year} {test_driver}")

# Load AGPP
agpp_path = os.path.join(geotiff_dir, f"AGPP_{test_year}.tif")
driver_path = os.path.join(eco_raster_dir, test_eco, test_driver, f"{test_driver}_{test_year}.tif")

if os.path.exists(agpp_path) and os.path.exists(driver_path):
    with rasterio.open(agpp_path) as src:
        agpp = src.read(1)
        agpp = np.where(agpp == src.nodata, np.nan, agpp)
    
    with rasterio.open(driver_path) as src:
        driver_data = src.read(1)
        driver_data = np.where(driver_data == src.nodata, np.nan, driver_data)
    
    # Mask valid pixels
    mask = ~np.isnan(agpp) & ~np.isnan(driver_data)
    valid_count = mask.sum()
    
    print(f"Valid pixels: {valid_count}")
    
    if valid_count > 1000:
        # Extract valid data
        agpp_valid = agpp[mask].flatten()
        driver_valid = driver_data[mask].flatten()
        
        # Run GPC
        result1, result2 = run_simple_gpc(driver_valid, agpp_valid)
        
        if result1:
            print(f"\n✓ Test successful!")
            print(f"Driver→AGPP strength: {result1.get('causality_strength', 'N/A')}")
            print(f"Driver→AGPP type: {result1.get('causality_type', 'N/A')}")
            print(f"AGPP→Driver strength: {result2.get('causality_strength', 'N/A') if result2 else 'N/A'}")
        else:
            print("✗ Test failed")
    else:
        print(f"✗ Insufficient data: {valid_count} pixels")
else:
    print("✗ Test files not found")

print("\n" + "="*60)
print("READY FOR FULL ANALYSIS")
print("="*60)
print("If test above works, run the full analysis.")


# In[9]:


import os
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== SETUP ====================
base_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality"
geotiff_dir = os.path.join(base_dir, "Data_Geotff")
eco_raster_dir = os.path.join(base_dir, "DeepS", "Ecosystem_Rasters_IDW")
output_dir = os.path.join(base_dir, "DeepS", "GPC_Sampled_Results")
os.makedirs(output_dir, exist_ok=True)

# Import optimized GPC
import sys
gpc_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"
sys.path.insert(0, gpc_dir)

from GPC_main_op import gpcmain  # Use OPTIMIZED version
print("✓ Imported optimized gpcmain")

# ==================== SAMPLING FUNCTION ====================
def sample_ecosystem_data(agpp, driver_data, n_samples=5000):
    """
    Sample valid pixels from ecosystem rasters
    Returns sampled AGPP and driver values
    """
    # Create mask for valid pixels in BOTH rasters
    mask = ~np.isnan(agpp) & ~np.isnan(driver_data)
    
    if np.sum(mask) == 0:
        return None, None
    
    # Get indices of valid pixels
    valid_indices = np.column_stack(np.where(mask))
    
    # Random sample (without replacement)
    if len(valid_indices) > n_samples:
        sampled_idx = np.random.choice(len(valid_indices), n_samples, replace=False)
        sampled_indices = valid_indices[sampled_idx]
    else:
        sampled_indices = valid_indices
        n_samples = len(valid_indices)
    
    # Extract sampled values
    agpp_samples = agpp[sampled_indices[:, 0], sampled_indices[:, 1]]
    driver_samples = driver_data[sampled_indices[:, 0], sampled_indices[:, 1]]
    
    return agpp_samples, driver_samples

# ==================== TEST WITH SAMPLING ====================
print("\n" + "="*60)
print("TESTING WITH SAMPLED DATA (5000 pixels)")
print("="*60)

test_eco = 'Forest'
test_year = 2015
test_driver = 'MAT'

print(f"Testing: {test_eco} {test_year} {test_driver}")

# Load data
agpp_path = os.path.join(geotiff_dir, f"AGPP_{test_year}.tif")
driver_path = os.path.join(eco_raster_dir, test_eco, test_driver, f"{test_driver}_{test_year}.tif")

if os.path.exists(agpp_path) and os.path.exists(driver_path):
    with rasterio.open(agpp_path) as src:
        agpp = src.read(1)
        agpp_nodata = src.nodata if src.nodata is not None else -9999
        agpp = np.where(agpp == agpp_nodata, np.nan, agpp)
    
    with rasterio.open(driver_path) as src:
        driver_data = src.read(1)
        driver_nodata = src.nodata if src.nodata is not None else -9999
        driver_data = np.where(driver_data == driver_nodata, np.nan, driver_data)
    
    # Sample data
    agpp_samples, driver_samples = sample_ecosystem_data(agpp, driver_data, n_samples=5000)
    
    if agpp_samples is not None:
        print(f"Sampled {len(agpp_samples)} pixels")
        
        # Reshape for GPC (n_samples, 1)
        X = driver_samples.reshape(-1, 1)
        Y = agpp_samples.reshape(-1, 1)
        
        # Run GPC
        try:
            print("Running GPC on sampled data...")
            result1, result2 = gpcmain(X, Y, E=3, metric='euclidean', verbose=True)
            
            print(f"\n✓ Test successful!")
            print(f"Driver→AGPP strength: {result1.get('causality_strength', 'N/A')}")
            print(f"Driver→AGPP type: {result1.get('causality_type', 'N/A')}")
            
        except Exception as e:
            print(f"✗ GPC failed: {str(e)[:100]}")
    else:
        print("✗ No valid pixels found")
else:
    print("✗ Files not found")

print("\n" + "="*60)
print("READY FOR SAMPLED ANALYSIS")
print("="*60)


# In[10]:


import os

# Path to GPC_op.py
gpc_op_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code\GPC_op.py"

print(f"Fixing indentation in {gpc_op_path}...")

# Read the file
with open(gpc_op_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

print(f"File has {len(lines)} lines")

# Check line 43 (index 42)
if len(lines) >= 43:
    print(f"\nLine 43 before fix: {repr(lines[42])}")
    
    # Fix line 43 - ensure consistent indentation
    # Common issue: mixed tabs and spaces
    line_43 = lines[42]
    
    # Remove any leading whitespace and add proper indentation
    clean_line = line_43.lstrip()
    
    # Based on context, this should be indented (probably 4 spaces)
    # Look at previous lines to determine proper indentation
    if len(lines) > 42:
        # Check line 42 indentation
        prev_line = lines[41]
        leading_spaces = len(prev_line) - len(prev_line.lstrip())
        
        # Apply same indentation
        fixed_line = ' ' * leading_spaces + clean_line
        lines[42] = fixed_line
        
        print(f"Line 43 after fix: {repr(fixed_line)}")
    
    # Write back
    with open(gpc_op_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print("\n✓ Fixed GPC_op.py indentation")
    
else:
    print(f"File too short: {len(lines)} lines")

print("\nPlease RESTART KERNEL and try again.")


# In[1]:


import os
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

# ==================== SETUP ====================
base_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality"
geotiff_dir = os.path.join(base_dir, "Data_Geotff")
eco_raster_dir = os.path.join(base_dir, "DeepS", "Ecosystem_Rasters_IDW")
output_dir = os.path.join(base_dir, "DeepS", "GPC_Final_Results")
os.makedirs(output_dir, exist_ok=True)

# Import regular GPC (not optimized)
import sys
gpc_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"
sys.path.insert(0, gpc_dir)

from GPC_main import gpcmain
print("✓ Imported gpcmain")

# ==================== ULTRA-SAMPLING FUNCTION ====================
def ultra_sample_data(agpp, driver_data, n_samples=1000):
    """
    Ultra-light sampling for GPC
    Returns sampled AGPP and driver values
    """
    # Create mask for valid pixels
    mask = ~np.isnan(agpp) & ~np.isnan(driver_data)
    
    if np.sum(mask) == 0:
        return None, None
    
    # Get indices
    valid_indices = np.column_stack(np.where(mask))
    
    # Sample a small number
    n_samples = min(n_samples, len(valid_indices))
    sampled_idx = np.random.choice(len(valid_indices), n_samples, replace=False)
    sampled_indices = valid_indices[sampled_idx]
    
    # Extract values
    agpp_samples = agpp[sampled_indices[:, 0], sampled_indices[:, 1]]
    driver_samples = driver_data[sampled_indices[:, 0], sampled_indices[:, 1]]
    
    return agpp_samples, driver_samples

# ==================== TEST WITH SMALL SAMPLE ====================
print("\n" + "="*60)
print("TESTING WITH SMALL SAMPLE (1000 pixels)")
print("="*60)

test_eco = 'Forest'
test_year = 2015
test_driver = 'MAT'

print(f"Testing: {test_eco} {test_year} {test_driver}")

# Load data
agpp_path = os.path.join(geotiff_dir, f"AGPP_{test_year}.tif")
driver_path = os.path.join(eco_raster_dir, test_eco, test_driver, f"{test_driver}_{test_year}.tif")

if os.path.exists(agpp_path) and os.path.exists(driver_path):
    with rasterio.open(agpp_path) as src:
        agpp = src.read(1)
        agpp = np.where(agpp == src.nodata, np.nan, agpp)
    
    with rasterio.open(driver_path) as src:
        driver_data = src.read(1)
        driver_data = np.where(driver_data == src.nodata, np.nan, driver_data)
    
    # Ultra-light sample
    agpp_samples, driver_samples = ultra_sample_data(agpp, driver_data, n_samples=1000)
    
    if agpp_samples is not None:
        print(f"Sampled {len(agpp_samples)} pixels")
        
        # Prepare for GPC
        X = driver_samples.reshape(-1, 1)
        Y = agpp_samples.reshape(-1, 1)
        
        print(f"Data for GPC: X={X.shape}, Y={Y.shape}")
        
        # Run GPC with minimal settings
        try:
            print("Running GPC...")
            result1, result2 = gpcmain(X, Y, E=2, metric='euclidean', verbose=False)  # E=2 is simpler
            
            print(f"\n✓ SUCCESS!")
            print(f"Driver→AGPP strength: {result1.get('causality_strength', 'N/A')}")
            print(f"Driver→AGPP type: {result1.get('causality_type', 'N/A')}")
            print(f"AGPP→Driver strength: {result2.get('causality_strength', 'N/A') if result2 else 'N/A'}")
            
            # Ready for full analysis
            READY_FOR_ANALYSIS = True
            
        except Exception as e:
            print(f"\n✗ GPC failed: {str(e)[:100]}")
            READY_FOR_ANALYSIS = False
    else:
        print("✗ No valid pixels")
        READY_FOR_ANALYSIS = False
else:
    print("✗ Files not found")
    READY_FOR_ANALYSIS = False

print("\n" + "="*60)


# In[2]:


print("="*60)
print("TESTING WITH 2D RASTER-LIKE DATA")
print("="*60)

import numpy as np
from GPC import geo_pattern_causality

# Create 2D test data (like small rasters)
height, width = 20, 30  # Small test size
X_2d = np.random.randn(height, width)
Y_2d = 1.8 * X_2d + 0.4 * np.random.randn(height, width)

print(f"Test data shape: X={X_2d.shape}, Y={Y_2d.shape}")

try:
    result = geo_pattern_causality(X_2d, Y_2d, E=3, lag=7, metric='euclidean', verbose=False)
    print(f"\n✓ GPC ran successfully with 2D data!")
    print(f"Result type: {type(result)}")
    
    if isinstance(result, dict):
        for key, value in result.items():
            if isinstance(value, (np.ndarray, list)):
                print(f"  {key}: shape={getattr(value, 'shape', len(value))}")
            else:
                print(f"  {key}: {value}")
                
except Exception as e:
    print(f"\n✗ GPC failed with 2D: {str(e)[:100]}")


# In[3]:


import os

# Path to GPC_op.py
gpc_op_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code\GPC_op.py"

print(f"Fixing indentation in {gpc_op_path}...")

# Read the file
with open(gpc_op_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

print(f"File has {len(lines)} lines")

# Check line 43 (index 42)
if len(lines) >= 43:
    print(f"\nLine 43 before fix: {repr(lines[42])}")
    
    # Fix line 43 - ensure consistent indentation
    # Common issue: mixed tabs and spaces
    line_43 = lines[42]
    
    # Remove any leading whitespace and add proper indentation
    clean_line = line_43.lstrip()
    
    # Based on context, this should be indented (probably 4 spaces)
    # Look at previous lines to determine proper indentation
    if len(lines) > 42:
        # Check line 42 indentation
        prev_line = lines[41]
        leading_spaces = len(prev_line) - len(prev_line.lstrip())
        
        # Apply same indentation
        fixed_line = ' ' * leading_spaces + clean_line
        lines[42] = fixed_line
        
        print(f"Line 43 after fix: {repr(fixed_line)}")
    
    # Write back
    with open(gpc_op_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print("\n✓ Fixed GPC_op.py indentation")
    
else:
    print(f"File too short: {len(lines)} lines")

print("\nPlease RESTART KERNEL and try again.")


# In[1]:


if 'READY_FOR_ANALYSIS' in locals() and READY_FOR_ANALYSIS:
    print("PROCEEDING WITH FULL ANALYSIS")
    print("="*60)
    
    ecosystems = ['Forest', 'Grassland', 'Farmland']  # Start with main ecosystems
    drivers = ['MAT', 'MAP', 'LAI']  # Start with key drivers
    years = [2010, 2015, 2018]  # Representative years
    n_samples = 1000
    
    print(f"Ecosystems: {ecosystems}")
    print(f"Drivers: {drivers}")
    print(f"Years: {years}")
    print(f"Samples per analysis: {n_samples}")
    
    results = []
    
    for eco in tqdm(ecosystems, desc="Ecosystems"):
        for year in tqdm(years, desc=f"{eco}", leave=False):
            # Load AGPP
            agpp_path = os.path.join(geotiff_dir, f"AGPP_{year}.tif")
            if not os.path.exists(agpp_path):
                continue
            
            try:
                with rasterio.open(agpp_path) as src:
                    agpp = src.read(1)
                    agpp = np.where(agpp == src.nodata, np.nan, agpp)
            except:
                continue
            
            for driver in drivers:
                # Load driver
                driver_path = os.path.join(eco_raster_dir, eco, driver, f"{driver}_{year}.tif")
                if not os.path.exists(driver_path):
                    continue
                
                try:
                    with rasterio.open(driver_path) as src:
                        driver_data = src.read(1)
                        driver_data = np.where(driver_data == src.nodata, np.nan, driver_data)
                except:
                    continue
                
                # Sample data
                agpp_samples, driver_samples = ultra_sample_data(agpp, driver_data, n_samples=n_samples)
                
                if agpp_samples is None or len(agpp_samples) < 100:
                    continue
                
                # Run GPC
                try:
                    X = driver_samples.reshape(-1, 1)
                    Y = agpp_samples.reshape(-1, 1)
                    
                    result1, result2 = gpcmain(X, Y, E=2, metric='euclidean', verbose=False)
                    
                    results.append({
                        'ecosystem': eco,
                        'year': year,
                        'driver': driver,
                        'driver_to_agpp_strength': result1.get('causality_strength', 0),
                        'driver_to_agpp_type': result1.get('causality_type', 'unknown'),
                        'samples_used': len(agpp_samples),
                        'agpp_mean': np.mean(agpp_samples),
                        'driver_mean': np.mean(driver_samples)
                    })
                    
                    print(f"  Completed: {eco} {year} {driver}")
                    
                except Exception as e:
                    # print(f"  Error {eco} {year} {driver}: {str(e)[:50]}")
                    continue
    
    # Save results
    if results:
        df_results = pd.DataFrame(results)
        output_path = os.path.join(output_dir, "gpc_pilot_results.csv")
        df_results.to_csv(output_path, index=False)
        
        print(f"\n{'='*60}")
        print("PILOT ANALYSIS COMPLETE!")
        print(f"{'='*60}")
        print(f"Results: {len(df_results)} analyses")
        print(f"Saved to: {output_path}")
        
        # Display results
        print("\n=== RESULTS ===")
        print(df_results[['ecosystem', 'year', 'driver', 'driver_to_agpp_strength', 'driver_to_agpp_type']])
        
    else:
        print("No results generated")
        
else:
    print("Cannot proceed - test failed")


# In[1]:


import os
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== SETUP ====================
base_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality"
geotiff_dir = os.path.join(base_dir, "Data_Geotff")
eco_raster_dir = os.path.join(base_dir, "DeepS", "Ecosystem_Rasters_IDW")
output_dir = os.path.join(base_dir, "DeepS", "GPC_Sampled_Results")
os.makedirs(output_dir, exist_ok=True)

# Import optimized GPC
import sys
gpc_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"
sys.path.insert(0, gpc_dir)

from GPC_main_op import gpcmain  # Use OPTIMIZED version
print("✓ Imported optimized gpcmain")

# ==================== SAMPLING FUNCTION ====================
def sample_ecosystem_data(agpp, driver_data, n_samples=5000):
    """
    Sample valid pixels from ecosystem rasters
    Returns sampled AGPP and driver values
    """
    # Create mask for valid pixels in BOTH rasters
    mask = ~np.isnan(agpp) & ~np.isnan(driver_data)
    
    if np.sum(mask) == 0:
        return None, None
    
    # Get indices of valid pixels
    valid_indices = np.column_stack(np.where(mask))
    
    # Random sample (without replacement)
    if len(valid_indices) > n_samples:
        sampled_idx = np.random.choice(len(valid_indices), n_samples, replace=False)
        sampled_indices = valid_indices[sampled_idx]
    else:
        sampled_indices = valid_indices
        n_samples = len(valid_indices)
    
    # Extract sampled values
    agpp_samples = agpp[sampled_indices[:, 0], sampled_indices[:, 1]]
    driver_samples = driver_data[sampled_indices[:, 0], sampled_indices[:, 1]]
    
    return agpp_samples, driver_samples

# ==================== TEST WITH SAMPLING ====================
print("\n" + "="*60)
print("TESTING WITH SAMPLED DATA (5000 pixels)")
print("="*60)

test_eco = 'Forest'
test_year = 2015
test_driver = 'MAT'

print(f"Testing: {test_eco} {test_year} {test_driver}")

# Load data
agpp_path = os.path.join(geotiff_dir, f"AGPP_{test_year}.tif")
driver_path = os.path.join(eco_raster_dir, test_eco, test_driver, f"{test_driver}_{test_year}.tif")

if os.path.exists(agpp_path) and os.path.exists(driver_path):
    with rasterio.open(agpp_path) as src:
        agpp = src.read(1)
        agpp_nodata = src.nodata if src.nodata is not None else -9999
        agpp = np.where(agpp == agpp_nodata, np.nan, agpp)
    
    with rasterio.open(driver_path) as src:
        driver_data = src.read(1)
        driver_nodata = src.nodata if src.nodata is not None else -9999
        driver_data = np.where(driver_data == driver_nodata, np.nan, driver_data)
    
    # Sample data
    agpp_samples, driver_samples = sample_ecosystem_data(agpp, driver_data, n_samples=5000)
    
    if agpp_samples is not None:
        print(f"Sampled {len(agpp_samples)} pixels")
        
        # Reshape for GPC (n_samples, 1)
        X = driver_samples.reshape(-1, 1)
        Y = agpp_samples.reshape(-1, 1)
        
        # Run GPC
        try:
            print("Running GPC on sampled data...")
            result1, result2 = gpcmain(X, Y, E=3, metric='euclidean', verbose=True)
            
            print(f"\n✓ Test successful!")
            print(f"Driver→AGPP strength: {result1.get('causality_strength', 'N/A')}")
            print(f"Driver→AGPP type: {result1.get('causality_type', 'N/A')}")
            
        except Exception as e:
            print(f"✗ GPC failed: {str(e)[:100]}")
    else:
        print("✗ No valid pixels found")
else:
    print("✗ Files not found")

print("\n" + "="*60)
print("READY FOR SAMPLED ANALYSIS")
print("="*60)


# In[2]:


import os
import sys
import numpy as np

# ==================== SETUP ====================
gpc_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"
sys.path.insert(0, gpc_dir)

print("="*60)
print("TESTING OPTIMIZED GPC AFTER FIX")
print("="*60)

# Try importing optimized version
try:
    from GPC_main_op import gpcmain
    print("✓ Successfully imported gpcmain from GPC_main_op")
    USE_OPTIMIZED = True
except Exception as e:
    print(f"✗ Could not import optimized: {str(e)[:50]}")
    USE_OPTIMIZED = False

# Also try regular version
try:
    from GPC_main import gpcmain as gpcmain_regular
    print("✓ Successfully imported regular gpcmain")
    USE_REGULAR = True
except:
    print("✗ Could not import regular gpcmain")
    USE_REGULAR = False

# ==================== TEST WITH SMALL DATA ====================
print("\n" + "="*60)
print("RUNNING TEST WITH SMALL DATA")
print("="*60)

# Create small test data
np.random.seed(42)
X_small = np.random.randn(100, 1)
Y_small = 1.5 * X_small + 0.3 * np.random.randn(100, 1)

print(f"Test data: X={X_small.shape}, Y={Y_small.shape}")

# Test optimized version
if USE_OPTIMIZED:
    print("\nTesting OPTIMIZED gpcmain...")
    try:
        result1, result2 = gpcmain(X_small, Y_small, E=2, metric='euclidean', verbose=False)
        print(f"✓ Optimized works!")
        print(f"  X→Y strength: {result1.get('causality_strength', 'N/A')}")
        print(f"  X→Y type: {result1.get('causality_type', 'N/A')}")
        OPTIMIZED_WORKS = True
    except Exception as e:
        print(f"✗ Optimized failed: {str(e)[:50]}")
        OPTIMIZED_WORKS = False

# Test regular version
if USE_REGULAR:
    print("\nTesting REGULAR gpcmain...")
    try:
        result1, result2 = gpcmain_regular(X_small, Y_small, E=2, metric='euclidean', verbose=False)
        print(f"✓ Regular works!")
        print(f"  X→Y strength: {result1.get('causality_strength', 'N/A')}")
        print(f"  X→Y type: {result1.get('causality_type', 'N/A')}")
        REGULAR_WORKS = True
    except Exception as e:
        print(f"✗ Regular failed: {str(e)[:50]}")
        REGULAR_WORKS = False

print("\n" + "="*60)
print("RECOMMENDATION:")
print("="*60)

if OPTIMIZED_WORKS:
    print("USE: from GPC_main_op import gpcmain")
    GPC_FUNCTION = gpcmain
elif REGULAR_WORKS:
    print("USE: from GPC_main import gpcmain")
    GPC_FUNCTION = gpcmain_regular
else:
    print("✗ Neither version works. Need to debug further.")
    GPC_FUNCTION = None


# In[3]:


import os
import sys
import numpy as np

# ==================== SETUP ====================
gpc_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\29607422\GPC_Code"
sys.path.insert(0, gpc_dir)

print("="*60)
print("TESTING GPC WITH PROPER DATA SHAPES")
print("="*60)

# Import regular gpcmain
from GPC_main import gpcmain
print("✓ Imported regular gpcmain")

# ==================== UNDERSTAND THE ERROR ====================
# The error suggests the GPC code expects 2D array input
# Let's test different input shapes

test_cases = [
    ("2D square", np.random.randn(100, 100)),  # Actual raster shape
    ("2D column", np.random.randn(100, 1)),    # 1D data as 2D column
    ("1D array", np.random.randn(100)),        # Pure 1D
]

print("\nTesting different input shapes:")

for name, X_test in test_cases:
    Y_test = X_test * 1.5 + 0.3 * np.random.randn(*X_test.shape)
    
    print(f"\n{name}: X={X_test.shape}, Y={Y_test.shape}")
    
    try:
        # Try with minimal parameters
        result1, result2 = gpcmain(X_test, Y_test, E=2, metric='euclidean', verbose=False)
        print(f"  ✓ Works! Strength: {result1.get('causality_strength', 'N/A'):.3f}")
        
    except Exception as e:
        print(f"  ✗ Failed: {str(e)[:60]}")


# In[4]:


print("="*60)
print("GPC IS WORKING WITH 2D DATA!")
print("="*60)

# Re-run with proper handling
import numpy as np
from GPC_main import gpcmain

# Test with 2D data
X_2d = np.random.randn(100, 100)
Y_2d = 1.5 * X_2d + 0.3 * np.random.randn(100, 100)

print(f"Test data: X={X_2d.shape}, Y={Y_2d.shape}")

try:
    result1, result2 = gpcmain(X_2d, Y_2d, E=2, metric='euclidean', verbose=False)
    
    print(f"\n✓ GPC Success!")
    print(f"X→Y causality:")
    print(f"  Strength: {result1.get('causality_strength', 'N/A')}")
    print(f"  Type: {result1.get('causality_type', 'N/A')}")
    
    print(f"\nY→X causality:")
    print(f"  Strength: {result2.get('causality_strength', 'N/A')}")
    print(f"  Type: {result2.get('causality_type', 'N/A')}")
    
    # Check all keys in result
    print(f"\nResult1 keys: {list(result1.keys())}")
    print(f"Result2 keys: {list(result2.keys())}")
    
    GPC_WORKS = True
    
except Exception as e:
    print(f"✗ Error: {e}")
    GPC_WORKS = False


# In[6]:


if GPC_WORKS:
    print("\n" + "="*60)
    print("TESTING WITH REAL ECOSYSTEM DATA AS 2D")
    print("="*60)
    
    import rasterio
    import os
    
    # Paths
    base_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality"
    geotiff_dir = os.path.join(base_dir, "Data_Geotff")
    eco_raster_dir = os.path.join(base_dir, "DeepS", "Ecosystem_Rasters_IDW")
    
    test_eco = 'Forest'
    test_year = 2015
    test_driver = 'MAT'
    
    print(f"Testing: {test_eco} {test_year} {test_driver}")
    
    # Function to extract ecosystem region as 2D array
    def extract_ecosystem_region(agpp_path, driver_path, eco_mask=None, region_size=100):
        """
        Extract a region from ecosystem rasters
        Returns 2D arrays ready for GPC
        """
        with rasterio.open(agpp_path) as src:
            agpp = src.read(1)
            agpp = np.where(agpp == src.nodata, np.nan, agpp)
        
        with rasterio.open(driver_path) as src:
            driver_data = src.read(1)
            driver_data = np.where(driver_data == src.nodata, np.nan, driver_data)
        
        # If we have an ecosystem mask, apply it
        if eco_mask is not None:
            agpp = np.where(eco_mask, agpp, np.nan)
            driver_data = np.where(eco_mask, driver_data, np.nan)
        
        # Find a region with valid data
        height, width = agpp.shape
        
        # Try different regions until we find one with enough valid data
        for attempt in range(10):
            # Random region
            start_row = np.random.randint(0, height - region_size)
            start_col = np.random.randint(0, width - region_size)
            
            agpp_region = agpp[start_row:start_row+region_size, start_col:start_col+region_size]
            driver_region = driver_data[start_row:start_row+region_size, start_col:start_col+region_size]
            
            # Check if region has enough valid data
            valid_mask = ~np.isnan(agpp_region) & ~np.isnan(driver_region)
            valid_count = np.sum(valid_mask)
            
            if valid_count > region_size * region_size * 0.3:  # At least 30% valid
                # Fill NaN with mean of valid values
                agpp_mean = np.nanmean(agpp_region)
                driver_mean = np.nanmean(driver_region)
                
                agpp_region_filled = np.where(np.isnan(agpp_region), agpp_mean, agpp_region)
                driver_region_filled = np.where(np.isnan(driver_region), driver_mean, driver_region)
                
                return driver_region_filled, agpp_region_filled
        
        # If no good region found, return None
        return None, None
    
    # Test
    agpp_path = os.path.join(geotiff_dir, f"AGPP_{test_year}.tif")
    driver_path = os.path.join(eco_raster_dir, test_eco, test_driver, f"{test_driver}_{test_year}.tif")
    
    if os.path.exists(agpp_path) and os.path.exists(driver_path):
        print("Loading data...")
        
        # Extract region (100×100 pixels)
        X_region, Y_region = extract_ecosystem_region(agpp_path, driver_path, region_size=100)
        
        if X_region is not None:
            print(f"Extracted region: {X_region.shape}")
            print(f"Valid pixels: {np.sum(~np.isnan(X_region))}")
            
            # Run GPC
            try:
                result1, result2 = gpcmain(X_region, Y_region, E=2, metric='euclidean', verbose=False)
                
                print(f"\n✓ ECOSYSTEM TEST SUCCESS!")
                print(f"Driver→AGPP:")
                print(f"  Strength: {result1.get('causality_strength', 'N/A')}")
                print(f"  Type: {result1.get('causality_type', 'N/A')}")
                
                print(f"\nAGPP→Driver:")
                print(f"  Strength: {result2.get('causality_strength', 'N/A')}")
                print(f"  Type: {result2.get('causality_type', 'N/A')}")
                
                READY_FOR_ANALYSIS = True
                
            except Exception as e:
                print(f"\n✗ GPC failed: {str(e)[:50]}")
                READY_FOR_ANALYSIS = False
        else:
            print("✗ Could not extract valid region")
            READY_FOR_ANALYSIS = False
    else:
        print("✗ Files not found")
        READY_FOR_ANALYSIS = False
else:
    print("GPC not working")
    READY_FOR_ANALYSIS = False


# In[7]:


if 'READY_FOR_ANALYSIS' in locals() and READY_FOR_ANALYSIS:
    print("\n" + "="*60)
    print("STARTING FINAL ECOSYSTEM GPC ANALYSIS")
    print("="*60)
    
    import pandas as pd
    from tqdm import tqdm
    
    # Setup
    output_dir = os.path.join(base_dir, "DeepS", "GPC_Final_2D_Results")
    os.makedirs(output_dir, exist_ok=True)
    
    # Analysis parameters
    ecosystems = ['Forest', 'Grassland', 'Farmland']  # Main ecosystems
    drivers = ['MAT', 'MAP', 'LAI', 'SM', 'SOC']  # Key drivers
    years = [2010, 2015, 2018]  # Representative years
    region_size = 100  # 100×100 pixel regions
    n_regions_per_analysis = 3  # Analyze multiple regions
    
    print(f"Ecosystems: {ecosystems}")
    print(f"Drivers: {drivers}")
    print(f"Years: {years}")
    print(f"Region size: {region_size}×{region_size}")
    print(f"Regions per analysis: {n_regions_per_analysis}")
    
    results = []
    
    for eco in tqdm(ecosystems, desc="Ecosystems"):
        for year in years:
            # Load AGPP once per year
            agpp_path = os.path.join(geotiff_dir, f"AGPP_{year}.tif")
            if not os.path.exists(agpp_path):
                continue
            
            try:
                with rasterio.open(agpp_path) as src:
                    agpp = src.read(1)
                    agpp = np.where(agpp == src.nodata, np.nan, agpp)
            except:
                continue
            
            for driver in drivers:
                # Load driver
                driver_path = os.path.join(eco_raster_dir, eco, driver, f"{driver}_{year}.tif")
                if not os.path.exists(driver_path):
                    continue
                
                try:
                    with rasterio.open(driver_path) as src:
                        driver_data = src.read(1)
                        driver_data = np.where(driver_data == src.nodata, np.nan, driver_data)
                except:
                    continue
                
                # Try multiple regions
                region_results = []
                
                for region_idx in range(n_regions_per_analysis):
                    # Extract region
                    X_region, Y_region = extract_ecosystem_region(
                        agpp_path, driver_path, region_size=region_size
                    )
                    
                    if X_region is None:
                        continue
                    
                    # Run GPC on this region
                    try:
                        result1, result2 = gpcmain(X_region, Y_region, E=2, metric='euclidean', verbose=False)
                        
                        region_results.append({
                            'region': region_idx,
                            'driver_to_agpp_strength': result1.get('causality_strength', 0),
                            'driver_to_agpp_type': result1.get('causality_type', 'unknown'),
                            'agpp_to_driver_strength': result2.get('causality_strength', 0) if result2 else 0,
                            'valid_pixels_ratio': np.sum(~np.isnan(X_region)) / (region_size * region_size)
                        })
                        
                    except Exception as e:
                        # print(f"  Region {region_idx} failed: {str(e)[:30]}")
                        continue
                
                # If we have region results, aggregate
                if region_results:
                    # Average results across regions
                    avg_strength = np.mean([r['driver_to_agpp_strength'] for r in region_results])
                    # Most common type
                    types = [r['driver_to_agpp_type'] for r in region_results]
                    most_common_type = max(set(types), key=types.count) if types else 'unknown'
                    
                    results.append({
                        'ecosystem': eco,
                        'year': year,
                        'driver': driver,
                        'driver_to_agpp_strength': avg_strength,
                        'driver_to_agpp_type': most_common_type,
                        'n_regions_successful': len(region_results),
                        'avg_valid_pixels_ratio': np.mean([r['valid_pixels_ratio'] for r in region_results]),
                        'agpp_mean': np.nanmean(agpp),
                        'driver_mean': np.nanmean(driver_data)
                    })
                    
                    print(f"  Completed: {eco} {year} {driver} ({len(region_results)} regions)")
    
    # Save results
    if results:
        df_results = pd.DataFrame(results)
        output_path = os.path.join(output_dir, "gpc_ecosystem_2d_results.csv")
        df_results.to_csv(output_path, index=False)
        
        print(f"\n{'='*60}")
        print("ANALYSIS COMPLETE!")
        print(f"{'='*60}")
        print(f"Total analyses: {len(df_results)}")
        print(f"Results saved: {output_path}")
        
        # Summary
        print("\n=== SUMMARY BY ECOSYSTEM ===")
        for eco in ecosystems:
            eco_data = df_results[df_results['ecosystem'] == eco]
            if len(eco_data) > 0:
                avg_strength = eco_data['driver_to_agpp_strength'].mean()
                print(f"{eco:12}: {len(eco_data):3} analyses, avg strength: {avg_strength:.3f}")
        
        print("\n=== TOP DRIVERS ===")
        driver_avg = df_results.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False)
        for driver, strength in driver_avg.items():
            print(f"{driver:6}: {strength:.3f}")
        
    else:
        print("\nNo results generated")
        
else:
    print("\nCannot proceed - ecosystem test failed")


# In[6]:


print("="*60)
print("CORRECTLY EXTRACTING GPC RESULTS")
print("="*60)

import numpy as np
from GPC_main import gpcmain

# Test with understanding the result structure
X_test = np.random.randn(50, 50)
Y_test = 1.5 * X_test + 0.3 * np.random.randn(50, 50)

result1, result2 = gpcmain(X_test, Y_test, E=2, metric='euclidean', verbose=False)

print("Result1 structure:")
for key, value in result1.items():
    if isinstance(value, (np.ndarray, list)):
        print(f"  {key}: shape={getattr(value, 'shape', len(value))}")
    else:
        print(f"  {key}: {value}")

print("\nResult2 structure:")
for key, value in result2.items():
    if isinstance(value, (np.ndarray, list)):
        print(f"  {key}: shape={getattr(value, 'shape', len(value))}")
    else:
        print(f"  {key}: {value}")

# Determine causality type and strength
def extract_causality(result):
    """Extract causality type and strength from GPC result"""
    # Get the three causality strengths
    positive = result.get('positive', 0)
    negative = result.get('negative', 0)
    dark = result.get('dark', 0)
    
    # Find which is strongest
    strengths = {'positive': positive, 'negative': negative, 'dark': dark}
    strongest_type = max(strengths, key=strengths.get)
    strongest_strength = strengths[strongest_type]
    
    return strongest_type, strongest_strength

# Test extraction
causality_type, causality_strength = extract_causality(result1)
print(f"\nExtracted: type={causality_type}, strength={causality_strength}")


# In[8]:


print("\n" + "="*60)
print("RE-PROCESSING YOUR RESULTS WITH CORRECT EXTRACTION")
print("="*60)

import pandas as pd
import os

# Load your results
results_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\GPC_Final_2D_Results\gpc_ecosystem_2d_results.csv"

if os.path.exists(results_path):
    df_results = pd.read_csv(results_path)
    print(f"Loaded {len(df_results)} results")
    print(df_results.head())
    
    # The issue: your results have 0.000 strength because we used wrong keys
    print("\nCurrent strength column stats:")
    print(f"Min: {df_results['driver_to_agpp_strength'].min()}")
    print(f"Max: {df_results['driver_to_agpp_strength'].max()}")
    print(f"Mean: {df_results['driver_to_agpp_strength'].mean()}")
    
    # We need to re-run with correct extraction
    print("\nNote: Need to re-run analysis with correct result extraction")
else:
    print(f"Results file not found: {results_path}")


# In[9]:


import os
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm
from GPC_main import gpcmain

print("="*60)
print("CORRECTED ECOSYSTEM GPC ANALYSIS")
print("="*60)

# ==================== PATHS ====================
base_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality"
geotiff_dir = os.path.join(base_dir, "Data_Geotff")
eco_raster_dir = os.path.join(base_dir, "DeepS", "Ecosystem_Rasters_IDW")
output_dir = os.path.join(base_dir, "DeepS", "GPC_Corrected_Results")
os.makedirs(output_dir, exist_ok=True)

# ==================== FUNCTIONS ====================
def extract_ecosystem_region(agpp_path, driver_path, region_size=100):
    """Extract a region from ecosystem rasters"""
    with rasterio.open(agpp_path) as src:
        agpp = src.read(1)
        agpp = np.where(agpp == src.nodata, np.nan, agpp)
    
    with rasterio.open(driver_path) as src:
        driver_data = src.read(1)
        driver_data = np.where(driver_data == src.nodata, np.nan, driver_data)
    
    height, width = agpp.shape
    
    # Try to find a region with valid data
    for attempt in range(20):
        start_row = np.random.randint(0, height - region_size)
        start_col = np.random.randint(0, width - region_size)
        
        agpp_region = agpp[start_row:start_row+region_size, start_col:start_col+region_size]
        driver_region = driver_data[start_row:start_row+region_size, start_col:start_col+region_size]
        
        valid_mask = ~np.isnan(agpp_region) & ~np.isnan(driver_region)
        valid_count = np.sum(valid_mask)
        
        if valid_count > region_size * region_size * 0.3:
            # Fill NaN with mean
            agpp_mean = np.nanmean(agpp_region)
            driver_mean = np.nanmean(driver_region)
            
            agpp_region_filled = np.where(np.isnan(agpp_region), agpp_mean, agpp_region)
            driver_region_filled = np.where(np.isnan(driver_region), driver_mean, driver_region)
            
            return driver_region_filled, agpp_region_filled
    
    return None, None

def extract_causality_from_result(result):
    """Correctly extract causality from GPC result dict"""
    if not isinstance(result, dict):
        return 'unknown', 0
    
    # GPC returns dict with 'positive', 'negative', 'dark' keys
    positive = result.get('positive', 0)
    negative = result.get('negative', 0)
    dark = result.get('dark', 0)
    
    # Find strongest
    strengths = {'positive': positive, 'negative': negative, 'dark': dark}
    if sum(strengths.values()) == 0:
        return 'none', 0
    
    strongest_type = max(strengths, key=strengths.get)
    strongest_strength = strengths[strongest_type]
    
    return strongest_type, strongest_strength

# ==================== ANALYSIS ====================
ecosystems = ['Forest', 'Grassland', 'Farmland', 'Wetland', 'Shrubland']
drivers = ['MAT', 'MAP', 'PAR', 'PET', 'VPD', 'pcyr', 'SM', 'SOC', 'STN', 'LAI', 'MLAI']
years = list(range(2003, 2020))
region_size = 100

print(f"Ecosystems: {len(ecosystems)}")
print(f"Drivers: {len(drivers)}")
print(f"Years: {len(years)}")
print(f"Region size: {region_size}×{region_size}")

results = []
total_attempts = 0
successful_attempts = 0

for eco in tqdm(ecosystems, desc="Ecosystems"):
    for year in years:
        # Load AGPP
        agpp_path = os.path.join(geotiff_dir, f"AGPP_{year}.tif")
        if not os.path.exists(agpp_path):
            continue
        
        try:
            with rasterio.open(agpp_path) as src:
                agpp_full = src.read(1)
                agpp_full = np.where(agpp_full == src.nodata, np.nan, agpp_full)
        except:
            continue
        
        for driver in drivers:
            total_attempts += 1
            
            # Load driver
            driver_path = os.path.join(eco_raster_dir, eco, driver, f"{driver}_{year}.tif")
            if not os.path.exists(driver_path):
                continue
            
            try:
                with rasterio.open(driver_path) as src:
                    driver_full = src.read(1)
                    driver_full = np.where(driver_full == src.nodata, np.nan, driver_full)
            except:
                continue
            
            # Extract region
            X_region, Y_region = extract_ecosystem_region(
                agpp_path, driver_path, region_size=region_size
            )
            
            if X_region is None:
                continue
            
            # Run GPC
            try:
                result1, result2 = gpcmain(X_region, Y_region, E=2, metric='euclidean', verbose=False)
                
                # Extract causality correctly
                causality_type, causality_strength = extract_causality_from_result(result1)
                reverse_type, reverse_strength = extract_causality_from_result(result2)
                
                results.append({
                    'ecosystem': eco,
                    'year': year,
                    'driver': driver,
                    'driver_to_agpp_type': causality_type,
                    'driver_to_agpp_strength': causality_strength,
                    'agpp_to_driver_type': reverse_type,
                    'agpp_to_driver_strength': reverse_strength,
                    'region_shape': f"{region_size}×{region_size}",
                    'valid_pixels_ratio': np.sum(~np.isnan(X_region)) / (region_size * region_size),
                    'agpp_mean': np.nanmean(Y_region),
                    'driver_mean': np.nanmean(X_region),
                    'agpp_std': np.nanstd(Y_region),
                    'driver_std': np.nanstd(X_region)
                })
                
                successful_attempts += 1
                
                if successful_attempts % 10 == 0:
                    print(f"  Progress: {successful_attempts}/{total_attempts} successful")
                
            except Exception as e:
                # print(f"  Error {eco} {year} {driver}: {str(e)[:30]}")
                continue

# Save results
if results:
    df_corrected = pd.DataFrame(results)
    output_path = os.path.join(output_dir, "gpc_corrected_results.csv")
    df_corrected.to_csv(output_path, index=False)
    
    print(f"\n{'='*60}")
    print("CORRECTED ANALYSIS COMPLETE!")
    print(f"{'='*60}")
    print(f"Total attempts: {total_attempts}")
    print(f"Successful analyses: {successful_attempts}")
    print(f"Success rate: {successful_attempts/total_attempts*100:.1f}%")
    print(f"Results saved: {output_path}")
    
    # Analysis
    print(f"\n=== RESULTS SUMMARY ===")
    
    # By ecosystem
    print("\nBy Ecosystem (average driver→AGPP strength):")
    for eco in ecosystems:
        eco_data = df_corrected[df_corrected['ecosystem'] == eco]
        if len(eco_data) > 0:
            avg_strength = eco_data['driver_to_agpp_strength'].mean()
            n_analyses = len(eco_data)
            print(f"  {eco:12}: {n_analyses:3} analyses, strength: {avg_strength:.3f}")
    
    # By driver
    print("\nBy Driver (average strength):")
    driver_summary = df_corrected.groupby('driver').agg({
        'driver_to_agpp_strength': 'mean',
        'driver_to_agpp_type': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
    }).sort_values('driver_to_agpp_strength', ascending=False)
    
    for driver, row in driver_summary.iterrows():
        print(f"  {driver:6}: strength={row['driver_to_agpp_strength']:.3f}, type={row['driver_to_agpp_type']}")
    
    # Causality type distribution
    print(f"\nCausality Type Distribution:")
    type_counts = df_corrected['driver_to_agpp_type'].value_counts()
    for type_name, count in type_counts.items():
        percentage = count / len(df_corrected) * 100
        print(f"  {type_name:10}: {count:3} analyses ({percentage:.1f}%)")
    
    # Strongest relationships
    print(f"\nTop 10 Strongest Driver→AGPP Relationships:")
    top_10 = df_corrected.nlargest(10, 'driver_to_agpp_strength')
    for idx, row in top_10.iterrows():
        print(f"  {row['ecosystem']:10} {row['year']} {row['driver']:6}: strength={row['driver_to_agpp_strength']:.3f} ({row['driver_to_agpp_type']})")
    
else:
    print("\nNo results generated")


# In[10]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Load results
results_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\GPC_Corrected_Results\gpc_corrected_results.csv"
df = pd.read_csv(results_path)

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ==================== FIGURE 1: DRIVER HIERARCHY ====================
plt.figure(figsize=(12, 6))
driver_order = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index
sns.boxplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order)
plt.title('Causality Strength Distribution by Driver', fontsize=14, fontweight='bold')
plt.xlabel('Driver')
plt.ylabel('Causality Strength (Driver → AGPP)')
plt.xticks(rotation=45)
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Threshold (0.5)')
plt.legend()
plt.tight_layout()
plt.savefig('driver_hierarchy.png', dpi=300, bbox_inches='tight')
plt.show()

# ==================== FIGURE 2: ECOSYSTEM COMPARISON ====================
plt.figure(figsize=(10, 6))
eco_order = df.groupby('ecosystem')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index
sns.boxplot(data=df, x='ecosystem', y='driver_to_agpp_strength', order=eco_order)
plt.title('Causality Strength by Ecosystem Type', fontsize=14, fontweight='bold')
plt.xlabel('Ecosystem')
plt.ylabel('Causality Strength (Driver → AGPP)')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('ecosystem_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# ==================== FIGURE 3: TEMPORAL TRENDS ====================
plt.figure(figsize=(14, 8))

# Calculate yearly averages
yearly_avg = df.groupby('year').agg({
    'driver_to_agpp_strength': 'mean',
    'driver_to_agpp_type': lambda x: (x == 'positive').mean() * 100  # % positive
}).reset_index()

# Plot causality strength trend
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# Strength trend
ax1.plot(yearly_avg['year'], yearly_avg['driver_to_agpp_strength'], 
         marker='o', linewidth=2, markersize=8, color='darkgreen')
ax1.set_title('Temporal Trend of Average Causality Strength (2003-2019)', 
              fontsize=14, fontweight='bold')
ax1.set_xlabel('Year')
ax1.set_ylabel('Average Causality Strength')
ax1.grid(True, alpha=0.3)
ax1.fill_between(yearly_avg['year'], 0.5, yearly_avg['driver_to_agpp_strength'], 
                 alpha=0.2, color='green')

# Positive causality percentage trend
ax2.bar(yearly_avg['year'], yearly_avg['driver_to_agpp_type'], 
        color='steelblue', alpha=0.7)
ax2.set_title('Percentage of Positive Causality Relationships by Year', 
              fontsize=14, fontweight='bold')
ax2.set_xlabel('Year')
ax2.set_ylabel('% Positive Causality')
ax2.set_ylim([0, 100])
ax2.axhline(y=50, color='r', linestyle='--', alpha=0.5)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('temporal_trends.png', dpi=300, bbox_inches='tight')
plt.show()

# ==================== FIGURE 4: HEATMAP - ECOSYSTEM × DRIVER ====================
plt.figure(figsize=(14, 10))
pivot_table = df.pivot_table(values='driver_to_agpp_strength', 
                             index='ecosystem', 
                             columns='driver', 
                             aggfunc='mean')

sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='YlOrRd',
            cbar_kws={'label': 'Causality Strength'})
plt.title('Causality Strength Matrix: Ecosystem × Driver', 
          fontsize=16, fontweight='bold')
plt.xlabel('Driver')
plt.ylabel('Ecosystem')
plt.tight_layout()
plt.savefig('ecosystem_driver_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# ==================== FIGURE 5: CAUSALITY TYPE DISTRIBUTION ====================
plt.figure(figsize=(10, 6))
type_counts = df['driver_to_agpp_type'].value_counts()
colors = {'positive': 'green', 'negative': 'red', 'dark': 'gray', 'none': 'lightgray'}

bars = plt.bar(type_counts.index, type_counts.values, 
               color=[colors.get(t, 'blue') for t in type_counts.index])

# Add percentage labels
for bar, count in zip(bars, type_counts.values):
    height = bar.get_height()
    percentage = count / len(df) * 100
    plt.text(bar.get_x() + bar.get_width()/2., height + 5,
             f'{percentage:.1f}%', ha='center', va='bottom')

plt.title('Distribution of Causality Types', fontsize=14, fontweight='bold')
plt.xlabel('Causality Type')
plt.ylabel('Number of Analyses')
plt.tight_layout()
plt.savefig('causality_type_distribution.png', dpi=300, bbox_inches='tight')
plt.show()


# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set output directory
output_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\Visualizations"
os.makedirs(output_dir, exist_ok=True)

# Load your results
results_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\GPC_Corrected_Results\gpc_corrected_results.csv"
df = pd.read_csv(results_path)

print(f"Loaded {len(df)} analyses")
print(f"Saving visualizations to: {output_dir}")

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ==================== FIGURE 1: DRIVER HIERARCHY ====================
plt.figure(figsize=(14, 8))
driver_order = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Create boxplot with swarm overlay
ax = sns.boxplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, width=0.6)
sns.stripplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, 
              color='black', alpha=0.3, size=3, jitter=True)

plt.title('Hierarchy of Driver Importance Based on Causal Strength', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Causality Strength (Driver → AGPP)', fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Strong Threshold (0.6)')

# Add driver category annotations
par_coords = plt.gca().get_xticks()[list(driver_order).index('PAR')]
plt.annotate('Primary Drivers\n(Light & CO₂)', xy=(par_coords, 0.72), xytext=(par_coords, 0.85),
             arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5),
             fontsize=10, fontweight='bold', color='darkgreen', ha='center')

mat_coords = plt.gca().get_xticks()[list(driver_order).index('MAT')]
plt.annotate('Secondary Drivers\n(Climate & Water)', xy=(mat_coords, 0.58), xytext=(mat_coords, 0.68),
             arrowprops=dict(arrowstyle='->', color='steelblue', lw=1.5),
             fontsize=10, fontweight='bold', color='steelblue', ha='center')

stn_coords = plt.gca().get_xticks()[list(driver_order).index('STN')]
plt.annotate('Tertiary Drivers\n(Nutrients)', xy=(stn_coords, 0.52), xytext=(stn_coords, 0.62),
             arrowprops=dict(arrowstyle='->', color='brown', lw=1.5),
             fontsize=10, fontweight='bold', color='brown', ha='center')

plt.legend(loc='upper right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 2: ECOSYSTEM COMPARISON ====================
plt.figure(figsize=(12, 8))
eco_order = df.groupby('ecosystem')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Create grouped bar plot
eco_driver_means = df.groupby(['ecosystem', 'driver'])['driver_to_agpp_strength'].mean().unstack()

# Sort drivers within each ecosystem
for eco in eco_order:
    eco_driver_means.loc[eco] = eco_driver_means.loc[eco].sort_values(ascending=False)

# Plot
eco_driver_means.plot(kind='bar', figsize=(14, 8), width=0.8)
plt.title('Ecosystem-Specific Driver Importance Patterns', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Ecosystem Type', fontsize=12, fontweight='bold')
plt.ylabel('Average Causality Strength', fontsize=12, fontweight='bold')
plt.xticks(rotation=0)
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
plt.legend(title='Driver', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3, axis='y')

# Add ecosystem average labels
for i, eco in enumerate(eco_order):
    eco_mean = df[df['ecosystem'] == eco]['driver_to_agpp_strength'].mean()
    plt.text(i, eco_mean + 0.02, f'{eco_mean:.3f}', 
             ha='center', va='bottom', fontsize=10, fontweight='bold', color='darkred')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 3: TEMPORAL TRENDS ====================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))

# Calculate yearly statistics
yearly_stats = df.groupby('year').agg({
    'driver_to_agpp_strength': ['mean', 'std', 'count'],
    'driver_to_agpp_type': lambda x: (x == 'positive').mean() * 100
}).reset_index()

yearly_stats.columns = ['year', 'mean_strength', 'std_strength', 'n_analyses', 'percent_positive']

# Plot 3A: Causality strength trend
years = yearly_stats['year']
means = yearly_stats['mean_strength']
stds = yearly_stats['std_strength']

ax1.fill_between(years, means - stds, means + stds, alpha=0.2, color='steelblue', label='±1 SD')
ax1.plot(years, means, marker='o', linewidth=2.5, markersize=8, 
         color='darkblue', label='Mean Causality Strength')
ax1.set_title('Temporal Trends in Causal Relationships (2003-2019)', 
              fontsize=16, fontweight='bold', pad=20)
ax1.set_xlabel('Year', fontsize=12, fontweight='bold')
ax1.set_ylabel('Average Causality Strength', fontsize=12, fontweight='bold')
ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper left')
ax1.set_xticks(years)
ax1.set_xticklabels(years, rotation=45)

# Add year labels for notable events
notable_years = {
    2005: 'Extreme Precipitation\n(Farmland MAP: 0.845)',
    2006: 'Drought Conditions\n(Forest VPD: 0.795)',
    2012: 'Strong CO₂ Effect\n(Farmland pcyr: 0.795)',
    2015: 'High Light Sensitivity\n(Forest PAR: 0.784)'
}

for year, label in notable_years.items():
    if year in years.values:
        idx = list(years).index(year)
        ax1.annotate(label, xy=(year, means.iloc[idx]), 
                    xytext=(0, 30), textcoords='offset points',
                    arrowprops=dict(arrowstyle='->', color='gray'),
                    fontsize=9, ha='center')

# Plot 3B: Positive causality percentage
ax2.bar(years, yearly_stats['percent_positive'], 
        color=['green' if p > 80 else 'orange' if p > 70 else 'red' for p in yearly_stats['percent_positive']],
        alpha=0.7, edgecolor='black', linewidth=0.5)

ax2.set_title('Percentage of Positive Causality Relationships by Year', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Year', fontsize=12, fontweight='bold')
ax2.set_ylabel('% Positive Causality', fontsize=12, fontweight='bold')
ax2.axhline(y=50, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='50% Threshold')
ax2.axhline(y=80, color='green', linestyle=':', alpha=0.7, linewidth=1.5, label='80% High Positive')
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_xticks(years)
ax2.set_xticklabels(years, rotation=45)
ax2.legend(loc='upper right')

# Add value labels
for i, (year, pct) in enumerate(zip(years, yearly_stats['percent_positive'])):
    ax2.text(year, pct + 1, f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig3_Temporal_Trends.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig3_Temporal_Trends.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 4: HEATMAP - ECOSYSTEM × DRIVER ====================
plt.figure(figsize=(16, 10))

# Create pivot table
pivot_table = df.pivot_table(values='driver_to_agpp_strength', 
                             index='ecosystem', 
                             columns='driver', 
                             aggfunc='mean')

# Sort by driver hierarchy
driver_hierarchy = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index
pivot_table = pivot_table[driver_hierarchy]
pivot_table = pivot_table.reindex(eco_order)

# Create heatmap
sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='YlOrRd',
            cbar_kws={'label': 'Causality Strength', 'shrink': 0.8},
            linewidths=0.5, linecolor='gray')

plt.title('Causality Strength Matrix: Ecosystem × Driver Interactions', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Ecosystem Type', fontsize=12, fontweight='bold')

# Add grid lines
plt.axhline(y=0, color='black', linewidth=2)
plt.axhline(y=pivot_table.shape[0], color='black', linewidth=2)
plt.axvline(x=0, color='black', linewidth=2)
plt.axvline(x=pivot_table.shape[1], color='black', linewidth=2)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig4_Ecosystem_Driver_Matrix.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig4_Ecosystem_Driver_Matrix.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 5: CAUSALITY TYPE DISTRIBUTION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Plot 5A: Overall distribution
type_counts = df['driver_to_agpp_type'].value_counts()
colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'dark': '#95a5a6', 'none': '#ecf0f1'}

wedges, texts, autotexts = ax1.pie(type_counts.values, 
                                   labels=type_counts.index,
                                   colors=[colors.get(t, '#3498db') for t in type_counts.index],
                                   autopct='%1.1f%%',
                                   startangle=90,
                                   explode=[0.05 if t == 'positive' else 0 for t in type_counts.index],
                                   shadow=True)

ax1.set_title('Overall Distribution of Causality Types', 
              fontsize=16, fontweight='bold', pad=20)

# Style the percentages
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

# Plot 5B: Type distribution by ecosystem
type_by_eco = pd.crosstab(df['ecosystem'], df['driver_to_agpp_type'], normalize='index') * 100
type_by_eco = type_by_eco.reindex(eco_order)
type_by_eco = type_by_eco[['positive', 'negative', 'dark', 'none']]

type_by_eco.plot(kind='bar', stacked=True, ax=ax2, 
                 color=[colors[t] for t in type_by_eco.columns],
                 edgecolor='black', linewidth=0.5)

ax2.set_title('Causality Type Distribution by Ecosystem', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Ecosystem Type', fontsize=12, fontweight='bold')
ax2.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax2.legend(title='Causality Type', bbox_to_anchor=(1.05, 1), loc='upper left')
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels
for i, (idx, row) in enumerate(type_by_eco.iterrows()):
    cumulative = 0
    for col in type_by_eco.columns:
        if row[col] > 5:  # Only label segments > 5%
            ax2.text(i, cumulative + row[col]/2, f'{row[col]:.1f}%', 
                    ha='center', va='center', fontsize=9, fontweight='bold',
                    color='white' if col != 'none' else 'black')
        cumulative += row[col]

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 6: STRONGEST RELATIONSHIPS ====================
plt.figure(figsize=(16, 10))

# Get top 15 strongest relationships
top_n = 15
top_relationships = df.nlargest(top_n, 'driver_to_agpp_strength')[['ecosystem', 'year', 'driver', 'driver_to_agpp_strength', 'driver_to_agpp_type']]

# Create color mapping for causality types
type_colors = {'positive': 'green', 'negative': 'red', 'dark': 'gray', 'none': 'lightgray'}

# Create horizontal bar chart
y_pos = np.arange(len(top_relationships))
colors = [type_colors[t] for t in top_relationships['driver_to_agpp_type']]

bars = plt.barh(y_pos, top_relationships['driver_to_agpp_strength'], 
                color=colors, edgecolor='black', linewidth=0.5, alpha=0.8)

plt.yticks(y_pos, [f"{row['ecosystem']} {row['year']} {row['driver']}" 
                   for _, row in top_relationships.iterrows()])
plt.xlabel('Causality Strength', fontsize=12, fontweight='bold')
plt.title(f'Top {top_n} Strongest Driver→AGPP Relationships', 
          fontsize=16, fontweight='bold', pad=20)

# Add value labels
for bar, strength, ctype in zip(bars, top_relationships['driver_to_agpp_strength'], top_relationships['driver_to_agpp_type']):
    width = bar.get_width()
    plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
             f'{strength:.3f} ({ctype})', 
             va='center', fontsize=9, fontweight='bold')

plt.axvline(x=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
plt.axvline(x=0.7, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Very Strong (>0.7)')
plt.grid(True, alpha=0.3, axis='x')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig6_Strongest_Relationships.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig6_Strongest_Relationships.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 7: METHOD VALIDATION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Plot 7A: Success rate by ecosystem
success_stats = df.groupby('ecosystem').agg({
    'driver_to_agpp_strength': ['count', 'mean', 'std'],
    'driver_to_agpp_type': lambda x: (x != 'none').mean() * 100
}).round(2)

success_stats.columns = ['n_analyses', 'mean_strength', 'std_strength', 'success_rate']

# Create bar plot with twin axis
ax1_twin = ax1.twinx()
width = 0.35
x = np.arange(len(eco_order))

bars1 = ax1.bar(x - width/2, success_stats.loc[eco_order, 'n_analyses'], 
                width, label='Number of Analyses', color='steelblue', alpha=0.7)
bars2 = ax1_twin.bar(x + width/2, success_stats.loc[eco_order, 'success_rate'], 
                     width, label='Success Rate (%)', color='orange', alpha=0.7)

ax1.set_xlabel('Ecosystem', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Analyses', fontsize=12, fontweight='bold', color='steelblue')
ax1_twin.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold', color='orange')
ax1.set_xticks(x)
ax1.set_xticklabels(eco_order, rotation=0)
ax1.set_title('Analysis Success Rates by Ecosystem', fontsize=14, fontweight='bold')

# Combine legends
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

# Plot 7B: Strength vs variability
ax2.scatter(success_stats['mean_strength'], success_stats['std_strength'], 
            s=success_stats['n_analyses']*5, alpha=0.6, 
            c=[plt.cm.Set1(i) for i in range(len(eco_order))], edgecolors='black')

# Add ecosystem labels
for eco, row in success_stats.iterrows():
    ax2.annotate(eco, xy=(row['mean_strength'], row['std_strength']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=10, fontweight='bold')

ax2.set_xlabel('Mean Causality Strength', fontsize=12, fontweight='bold')
ax2.set_ylabel('Standard Deviation', fontsize=12, fontweight='bold')
ax2.set_title('Strength vs Variability Across Ecosystems', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig7_Method_Validation.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig7_Method_Validation.pdf'), bbox_inches='tight')
plt.show()

# ==================== CREATE SUMMARY STATISTICS TABLE ====================
print("\n" + "="*60)
print("GENERATING SUMMARY STATISTICS")
print("="*60)

# Create summary DataFrame
summary_stats = df.groupby(['ecosystem', 'driver']).agg({
    'driver_to_agpp_strength': ['mean', 'std', 'count'],
    'driver_to_agpp_type': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
}).round(3)

summary_stats.columns = ['mean_strength', 'std_strength', 'n_analyses', 'dominant_type']

# Save to CSV
summary_path = os.path.join(output_dir, 'summary_statistics.csv')
summary_stats.to_csv(summary_path)
print(f"Summary statistics saved to: {summary_path}")

# Print overall statistics
print(f"\nOverall Statistics:")
print(f"Total analyses: {len(df)}")
print(f"Average causality strength: {df['driver_to_agpp_strength'].mean():.3f} ± {df['driver_to_agpp_strength'].std():.3f}")
print(f"Minimum strength: {df['driver_to_agpp_strength'].min():.3f}")
print(f"Maximum strength: {df['driver_to_agpp_strength'].max():.3f}")

print(f"\nCausality Type Distribution:")
for ctype, count in df['driver_to_agpp_type'].value_counts().items():
    percentage = count / len(df) * 100
    print(f"  {ctype:8}: {count:4} analyses ({percentage:.1f}%)")

print(f"\nVisualizations saved to: {output_dir}")
print("Files created:")
for f in os.listdir(output_dir):
    if f.endswith(('.png', '.pdf', '.csv')):
        print(f"  - {f}")


# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set output directory
output_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\Visualizations"
os.makedirs(output_dir, exist_ok=True)

# Load your results
results_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\GPC_Corrected_Results\gpc_corrected_results.csv"
df = pd.read_csv(results_path)

print(f"Loaded {len(df)} analyses")
print(f"Saving visualizations to: {output_dir}")

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

# ==================== FIGURE 1: DRIVER HIERARCHY ====================
plt.figure(figsize=(14, 8))
driver_order = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Create boxplot with swarm overlay
ax = sns.boxplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, width=0.6)
sns.stripplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, 
              color='black', alpha=0.3, size=3, jitter=True)

plt.title('Hierarchy of Driver Importance Based on Causal Strength', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Causality Strength (Driver → AGPP)', fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Strong Threshold (0.6)')

# Add driver category annotations
par_coords = plt.gca().get_xticks()[list(driver_order).index('PAR')]
plt.annotate('Primary Drivers\n(Light & CO₂)', xy=(par_coords, 0.72), xytext=(par_coords, 0.85),
             arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5),
             fontsize=10, fontweight='bold', color='darkgreen', ha='center')

mat_coords = plt.gca().get_xticks()[list(driver_order).index('MAT')]
plt.annotate('Secondary Drivers\n(Climate & Water)', xy=(mat_coords, 0.58), xytext=(mat_coords, 0.68),
             arrowprops=dict(arrowstyle='->', color='steelblue', lw=1.5),
             fontsize=10, fontweight='bold', color='steelblue', ha='center')

stn_coords = plt.gca().get_xticks()[list(driver_order).index('STN')]
plt.annotate('Tertiary Drivers\n(Nutrients)', xy=(stn_coords, 0.52), xytext=(stn_coords, 0.62),
             arrowprops=dict(arrowstyle='->', color='brown', lw=1.5),
             fontsize=10, fontweight='bold', color='brown', ha='center')

plt.legend(loc='upper right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 2: ECOSYSTEM COMPARISON ====================
plt.figure(figsize=(12, 8))
eco_order = df.groupby('ecosystem')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Create grouped bar plot
eco_driver_means = df.groupby(['ecosystem', 'driver'])['driver_to_agpp_strength'].mean().unstack()

# Sort drivers within each ecosystem
for eco in eco_order:
    eco_driver_means.loc[eco] = eco_driver_means.loc[eco].sort_values(ascending=False)

# Define 11 very unique colors for each driver
# Using distinct colors from different color families for maximum contrast
driver_colors = {
    'PAR': '#E6194B',      # Bright Red
    'pcyr': '#3CB44B',     # Bright Green
    'MAT': '#FFE119',      # Bright Yellow
    'MAP': '#4363D8',      # Bright Blue
    'AP': '#F58231',       # Orange
    'STN': '#911EB4',      # Purple
    'SAP': '#42D4F4',      # Cyan
    'STP': '#F032E6',      # Magenta
    'STC': '#BFEF45',      # Lime Green
    'VPD': '#469990',      # Teal
    'NDVI': '#DCBEFF'      # Lavender
}

# Plot with custom colors
ax = eco_driver_means.plot(kind='bar', figsize=(14, 8), width=0.8, color=[driver_colors.get(d, '#000000') for d in eco_driver_means.columns])
plt.title('Ecosystem-Specific Driver Importance Patterns\nRevealing Distinct Causal Structures Across Ecosystems', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Ecosystem Type', fontsize=12, fontweight='bold')
plt.ylabel('Average Causality Strength', fontsize=12, fontweight='bold')
plt.xticks(rotation=0)
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Strong Threshold (0.6)')

# Customize legend with colored driver names
legend = plt.legend(title='Environmental Driver', bbox_to_anchor=(1.05, 1), loc='upper left')
for text in legend.get_texts():
    driver_name = text.get_text()
    if driver_name in driver_colors:
        text.set_color(driver_colors[driver_name])
        text.set_fontweight('bold')

plt.grid(True, alpha=0.3, axis='y')

# Add ecosystem average labels
for i, eco in enumerate(eco_order):
    eco_mean = df[df['ecosystem'] == eco]['driver_to_agpp_strength'].mean()
    plt.text(i, eco_mean + 0.02, f'{eco_mean:.3f}', 
             ha='center', va='bottom', fontsize=10, fontweight='bold', color='darkred')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 3: TEMPORAL TRENDS ====================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))

# Calculate yearly statistics
yearly_stats = df.groupby('year').agg({
    'driver_to_agpp_strength': ['mean', 'std', 'count'],
    'driver_to_agpp_type': lambda x: (x == 'positive').mean() * 100
}).reset_index()

yearly_stats.columns = ['year', 'mean_strength', 'std_strength', 'n_analyses', 'percent_positive']

# Plot 3A: Causality strength trend
years = yearly_stats['year']
means = yearly_stats['mean_strength']
stds = yearly_stats['std_strength']

ax1.fill_between(years, means - stds, means + stds, alpha=0.2, color='steelblue', label='±1 SD')
ax1.plot(years, means, marker='o', linewidth=2.5, markersize=8, 
         color='darkblue', label='Mean Causality Strength')
ax1.set_title('Temporal Trends in Causal Relationships (2003-2019)', 
              fontsize=16, fontweight='bold', pad=20)
ax1.set_xlabel('Year', fontsize=12, fontweight='bold')
ax1.set_ylabel('Average Causality Strength', fontsize=12, fontweight='bold')
ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper left')
ax1.set_xticks(years)
ax1.set_xticklabels(years, rotation=45)

# Add year labels for notable events
notable_years = {
    2005: 'Extreme Precipitation\n(Farmland MAP: 0.845)',
    2006: 'Drought Conditions\n(Forest VPD: 0.795)',
    2012: 'Strong CO₂ Effect\n(Farmland pcyr: 0.795)',
    2015: 'High Light Sensitivity\n(Forest PAR: 0.784)'
}

for year, label in notable_years.items():
    if year in years.values:
        idx = list(years).index(year)
        ax1.annotate(label, xy=(year, means.iloc[idx]), 
                    xytext=(0, 30), textcoords='offset points',
                    arrowprops=dict(arrowstyle='->', color='gray'),
                    fontsize=9, ha='center')

# Plot 3B: Positive causality percentage
ax2.bar(years, yearly_stats['percent_positive'], 
        color=['green' if p > 80 else 'orange' if p > 70 else 'red' for p in yearly_stats['percent_positive']],
        alpha=0.7, edgecolor='black', linewidth=0.5)

ax2.set_title('Percentage of Positive Causality Relationships by Year', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Year', fontsize=12, fontweight='bold')
ax2.set_ylabel('% Positive Causality', fontsize=12, fontweight='bold')
ax2.axhline(y=50, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='50% Threshold')
ax2.axhline(y=80, color='green', linestyle=':', alpha=0.7, linewidth=1.5, label='80% High Positive')
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_xticks(years)
ax2.set_xticklabels(years, rotation=45)
ax2.legend(loc='upper right')

# Add value labels
for i, (year, pct) in enumerate(zip(years, yearly_stats['percent_positive'])):
    ax2.text(year, pct + 1, f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig3_Temporal_Trends.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig3_Temporal_Trends.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 4: HEATMAP - ECOSYSTEM × DRIVER ====================
plt.figure(figsize=(16, 10))

# Create pivot table
pivot_table = df.pivot_table(values='driver_to_agpp_strength', 
                             index='ecosystem', 
                             columns='driver', 
                             aggfunc='mean')

# Sort by driver hierarchy
driver_hierarchy = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index
pivot_table = pivot_table[driver_hierarchy]
pivot_table = pivot_table.reindex(eco_order)

# Create heatmap
sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='YlOrRd',
            cbar_kws={'label': 'Causality Strength', 'shrink': 0.8},
            linewidths=0.5, linecolor='gray')

plt.title('Causality Strength Matrix: Ecosystem × Driver Interactions', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Ecosystem Type', fontsize=12, fontweight='bold')

# Add grid lines
plt.axhline(y=0, color='black', linewidth=2)
plt.axhline(y=pivot_table.shape[0], color='black', linewidth=2)
plt.axvline(x=0, color='black', linewidth=2)
plt.axvline(x=pivot_table.shape[1], color='black', linewidth=2)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig4_Ecosystem_Driver_Matrix.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig4_Ecosystem_Driver_Matrix.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 5: CAUSALITY TYPE DISTRIBUTION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Plot 5A: Overall distribution
type_counts = df['driver_to_agpp_type'].value_counts()
colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'dark': '#95a5a6', 'none': '#ecf0f1'}

wedges, texts, autotexts = ax1.pie(type_counts.values, 
                                   labels=type_counts.index,
                                   colors=[colors.get(t, '#3498db') for t in type_counts.index],
                                   autopct='%1.1f%%',
                                   startangle=90,
                                   explode=[0.05 if t == 'positive' else 0 for t in type_counts.index],
                                   shadow=True)

ax1.set_title('Overall Distribution of Causality Types', 
              fontsize=16, fontweight='bold', pad=20)

# Style the percentages
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

# Plot 5B: Type distribution by ecosystem
type_by_eco = pd.crosstab(df['ecosystem'], df['driver_to_agpp_type'], normalize='index') * 100
type_by_eco = type_by_eco.reindex(eco_order)
type_by_eco = type_by_eco[['positive', 'negative', 'dark', 'none']]

type_by_eco.plot(kind='bar', stacked=True, ax=ax2, 
                 color=[colors[t] for t in type_by_eco.columns],
                 edgecolor='black', linewidth=0.5)

ax2.set_title('Causality Type Distribution by Ecosystem', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Ecosystem Type', fontsize=12, fontweight='bold')
ax2.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax2.legend(title='Causality Type', bbox_to_anchor=(1.05, 1), loc='upper left')
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels
for i, (idx, row) in enumerate(type_by_eco.iterrows()):
    cumulative = 0
    for col in type_by_eco.columns:
        if row[col] > 5:  # Only label segments > 5%
            ax2.text(i, cumulative + row[col]/2, f'{row[col]:.1f}%', 
                    ha='center', va='center', fontsize=9, fontweight='bold',
                    color='white' if col != 'none' else 'black')
        cumulative += row[col]

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 6: STRONGEST RELATIONSHIPS ====================
plt.figure(figsize=(16, 10))

# Get top 15 strongest relationships
top_n = 15
top_relationships = df.nlargest(top_n, 'driver_to_agpp_strength')[['ecosystem', 'year', 'driver', 'driver_to_agpp_strength', 'driver_to_agpp_type']]

# Create color mapping for causality types
type_colors = {'positive': 'green', 'negative': 'red', 'dark': 'gray', 'none': 'lightgray'}

# Create horizontal bar chart
y_pos = np.arange(len(top_relationships))
colors = [type_colors[t] for t in top_relationships['driver_to_agpp_type']]

bars = plt.barh(y_pos, top_relationships['driver_to_agpp_strength'], 
                color=colors, edgecolor='black', linewidth=0.5, alpha=0.8)

plt.yticks(y_pos, [f"{row['ecosystem']} {row['year']} {row['driver']}" 
                   for _, row in top_relationships.iterrows()])
plt.xlabel('Causality Strength', fontsize=12, fontweight='bold')
plt.title(f'Top {top_n} Strongest Driver→AGPP Relationships', 
          fontsize=16, fontweight='bold', pad=20)

# Add value labels
for bar, strength, ctype in zip(bars, top_relationships['driver_to_agpp_strength'], top_relationships['driver_to_agpp_type']):
    width = bar.get_width()
    plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
             f'{strength:.3f} ({ctype})', 
             va='center', fontsize=9, fontweight='bold')

plt.axvline(x=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
plt.axvline(x=0.7, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Very Strong (>0.7)')
plt.grid(True, alpha=0.3, axis='x')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig6_Strongest_Relationships.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig6_Strongest_Relationships.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 7: METHOD VALIDATION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Plot 7A: Success rate by ecosystem
success_stats = df.groupby('ecosystem').agg({
    'driver_to_agpp_strength': ['count', 'mean', 'std'],
    'driver_to_agpp_type': lambda x: (x != 'none').mean() * 100
}).round(2)

success_stats.columns = ['n_analyses', 'mean_strength', 'std_strength', 'success_rate']

# Create bar plot with twin axis
ax1_twin = ax1.twinx()
width = 0.35
x = np.arange(len(eco_order))

bars1 = ax1.bar(x - width/2, success_stats.loc[eco_order, 'n_analyses'], 
                width, label='Number of Analyses', color='steelblue', alpha=0.7)
bars2 = ax1_twin.bar(x + width/2, success_stats.loc[eco_order, 'success_rate'], 
                     width, label='Success Rate (%)', color='orange', alpha=0.7)

ax1.set_xlabel('Ecosystem', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Analyses', fontsize=12, fontweight='bold', color='steelblue')
ax1_twin.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold', color='orange')
ax1.set_xticks(x)
ax1.set_xticklabels(eco_order, rotation=0)
ax1.set_title('Analysis Success Rates by Ecosystem', fontsize=14, fontweight='bold')

# Combine legends
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

# Plot 7B: Strength vs variability
ax2.scatter(success_stats['mean_strength'], success_stats['std_strength'], 
            s=success_stats['n_analyses']*5, alpha=0.6, 
            c=[plt.cm.Set1(i) for i in range(len(eco_order))], edgecolors='black')

# Add ecosystem labels
for eco, row in success_stats.iterrows():
    ax2.annotate(eco, xy=(row['mean_strength'], row['std_strength']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=10, fontweight='bold')

ax2.set_xlabel('Mean Causality Strength', fontsize=12, fontweight='bold')
ax2.set_ylabel('Standard Deviation', fontsize=12, fontweight='bold')
ax2.set_title('Strength vs Variability Across Ecosystems', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig7_Method_Validation.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig7_Method_Validation.pdf'), bbox_inches='tight')
plt.show()

# ==================== CREATE SUMMARY STATISTICS TABLE ====================
print("\n" + "="*60)
print("GENERATING SUMMARY STATISTICS")
print("="*60)

# Create summary DataFrame
summary_stats = df.groupby(['ecosystem', 'driver']).agg({
    'driver_to_agpp_strength': ['mean', 'std', 'count'],
    'driver_to_agpp_type': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
}).round(3)

summary_stats.columns = ['mean_strength', 'std_strength', 'n_analyses', 'dominant_type']

# Save to CSV
summary_path = os.path.join(output_dir, 'summary_statistics.csv')
summary_stats.to_csv(summary_path)
print(f"Summary statistics saved to: {summary_path}")

# Print overall statistics
print(f"\nOverall Statistics:")
print(f"Total analyses: {len(df)}")
print(f"Average causality strength: {df['driver_to_agpp_strength'].mean():.3f} ± {df['driver_to_agpp_strength'].std():.3f}")
print(f"Minimum strength: {df['driver_to_agpp_strength'].min():.3f}")
print(f"Maximum strength: {df['driver_to_agpp_strength'].max():.3f}")

print(f"\nCausality Type Distribution:")
for ctype, count in df['driver_to_agpp_type'].value_counts().items():
    percentage = count / len(df) * 100
    print(f"  {ctype:8}: {count:4} analyses ({percentage:.1f}%)")

print(f"\nVisualizations saved to: {output_dir}")
print("Files created:")
for f in os.listdir(output_dir):
    if f.endswith(('.png', '.pdf', '.csv')):
        print(f"  - {f}")


# In[2]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from matplotlib.colors import CSS4_COLORS

# Set output directory
output_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\Visualizations"
os.makedirs(output_dir, exist_ok=True)

# Load your results
results_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\GPC_Corrected_Results\gpc_corrected_results.csv"
df = pd.read_csv(results_path)

print(f"Loaded {len(df)} analyses")
print(f"Saving visualizations to: {output_dir}")

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

# ==================== FIGURE 1: DRIVER HIERARCHY ====================
plt.figure(figsize=(14, 8))
driver_order = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Create boxplot with swarm overlay
ax = sns.boxplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, width=0.6)
sns.stripplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, 
              color='black', alpha=0.3, size=3, jitter=True)

plt.title('Hierarchy of Driver Importance Based on Causal Strength', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Causality Strength (Driver → AGPP)', fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Strong Threshold (0.6)')

# Add driver category annotations
par_coords = plt.gca().get_xticks()[list(driver_order).index('PAR')]
plt.annotate('Primary Drivers\n(Light & CO₂)', xy=(par_coords, 0.72), xytext=(par_coords, 0.85),
             arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5),
             fontsize=10, fontweight='bold', color='darkgreen', ha='center')

mat_coords = plt.gca().get_xticks()[list(driver_order).index('MAT')]
plt.annotate('Secondary Drivers\n(Climate & Water)', xy=(mat_coords, 0.58), xytext=(mat_coords, 0.68),
             arrowprops=dict(arrowstyle='->', color='steelblue', lw=1.5),
             fontsize=10, fontweight='bold', color='steelblue', ha='center')

stn_coords = plt.gca().get_xticks()[list(driver_order).index('STN')]
plt.annotate('Tertiary Drivers\n(Nutrients)', xy=(stn_coords, 0.52), xytext=(stn_coords, 0.62),
             arrowprops=dict(arrowstyle='->', color='brown', lw=1.5),
             fontsize=10, fontweight='bold', color='brown', ha='center')

plt.legend(loc='upper right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 2: ECOSYSTEM COMPARISON ====================
plt.figure(figsize=(12, 8))
eco_order = df.groupby('ecosystem')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Create grouped bar plot
eco_driver_means = df.groupby(['ecosystem', 'driver'])['driver_to_agpp_strength'].mean().unstack()

# Sort drivers within each ecosystem
for eco in eco_order:
    eco_driver_means.loc[eco] = eco_driver_means.loc[eco].sort_values(ascending=False)

# Define 11 very unique BRIGHT colors for each driver
# Using bright, light colors that will stand out clearly in the histogram
driver_colors = {
    'PAR': '#FF6B6B',      # Coral Red (Bright)
    'pcyr': '#4ECDC4',     # Tiffany Blue (Bright)
    'MAT': '#FFD166',      # Bright Yellow
    'MAP': '#118AB2',      # Ocean Blue (Bright)
    'AP': '#FF9A76',       # Light Coral (Bright)
    'STN': '#9D4EDD',      # Bright Purple
    'SAP': '#06D6A0',      # Bright Mint Green
    'STP': '#EF476F',      # Bright Pink
    'STC': '#83D483',      # Light Green
    'VPD': '#7BD3EA',      # Sky Blue (Bright)
    'NDVI': '#FFC8DD'      # Light Pink
}

# For better distinction, let's use an even brighter palette:
driver_colors = {
    'PAR': '#FF5252',      # Bright Red
    'pcyr': '#00E5FF',     # Cyan (Very Bright)
    'MAT': '#FFD740',      # Bright Amber
    'MAP': '#448AFF',      # Bright Blue
    'AP': '#FF8A65',       # Light Orange
    'STN': '#E040FB',      # Bright Purple
    'SAP': '#69F0AE',      # Bright Green
    'STP': '#FF4081',      # Bright Pink
    'STC': '#CCFF90',      # Light Lime Green
    'VPD': '#18FFFF',      # Bright Aqua
    'NDVI': '#FF80AB'      # Light Pink
}

# Alternative: Using matplotlib's tab20c palette for maximum distinction
# This ensures each color is from a different color family
driver_colors = {
    'PAR': '#1f77b4',      # Blue
    'pcyr': '#ff7f0e',     # Orange
    'MAT': '#2ca02c',      # Green
    'MAP': '#d62728',      # Red
    'AP': '#9467bd',       # Purple
    'STN': '#8c564b',      # Brown
    'SAP': '#e377c2',      # Pink
    'STP': '#7f7f7f',      # Gray
    'STC': '#bcbd22',      # Olive
    'VPD': '#17becf',      # Cyan
    'NDVI': '#aec7e8'      # Light Blue
}

# OR use the Set3 palette for bright, distinct colors
driver_colors = {
    'PAR': '#8dd3c7',      # Teal
    'pcyr': '#ffffb3',     # Pale Yellow
    'MAT': '#bebada',      # Lavender
    'MAP': '#fb8072',      # Salmon
    'AP': '#80b1d3',       # Sky Blue
    'STN': '#fdb462',      # Orange
    'SAP': '#b3de69',      # Light Green
    'STP': '#fccde5',      # Pink
    'STC': '#d9d9d9',      # Light Gray
    'VPD': '#bc80bd',      # Purple
    'NDVI': '#ccebc5'      # Pale Green
}

# Final choice: Using highly distinct colors with good contrast
driver_colors = {
    'PAR': '#FF0000',      # Pure Red
    'pcyr': '#00FF00',     # Pure Green
    'MAT': '#FFFF00',      # Pure Yellow
    'MAP': '#0000FF',      # Pure Blue
    'AP': '#FF00FF',       # Magenta
    'STN': '#00FFFF',      # Cyan
    'SAP': '#FFA500',      # Orange
    'STP': '#800080',      # Purple
    'STC': '#008000',      # Dark Green
    'VPD': '#FFC0CB',      # Pink
    'NDVI': '#A52A2A'      # Brown
}

# Best option: A mix of bright primary and secondary colors
driver_colors = {
    'PAR': '#E41A1C',      # Red
    'pcyr': '#377EB8',     # Blue
    'MAT': '#4DAF4A',      # Green
    'MAP': '#984EA3',      # Purple
    'AP': '#FF7F00',       # Orange
    'STN': '#FFFF33',      # Yellow
    'SAP': '#A65628',      # Brown
    'STP': '#F781BF',      # Pink
    'STC': '#66C2A5',      # Teal
    'VPD': '#FC8D62',      # Salmon
    'NDVI': '#8DA0CB'      # Periwinkle
}

# Let me create the optimal palette - bright, distinct, and visible
optimal_colors = {
    'PAR': '#FF3333',      # Bright Red (primary driver)
    'pcyr': '#33FF33',     # Bright Green (primary driver)
    'MAT': '#FFAA33',      # Bright Orange
    'MAP': '#3399FF',      # Bright Blue
    'AP': '#FF33FF',       # Bright Magenta
    'STN': '#9933FF',      # Bright Purple
    'SAP': '#33FFFF',      # Bright Cyan
    'STP': '#FF9933',      # Bright Orange-Yellow
    'STC': '#66FF66',      # Bright Lime Green
    'VPD': '#33AAFF',      # Bright Sky Blue
    'NDVI': '#FF66CC'      # Bright Pink
}

# Use the optimal colors
driver_colors = optimal_colors

# Plot with custom colors
ax = eco_driver_means.plot(kind='bar', figsize=(16, 10), width=0.8, 
                          color=[driver_colors.get(d, '#CCCCCC') for d in eco_driver_means.columns],
                          edgecolor='black', linewidth=0.5, alpha=0.9)
plt.title('Ecosystem-Specific Driver Importance Patterns\nRevealing Distinct Causal Structures Across Farmland, Grassland, Forest, and Wetland Ecosystems', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Ecosystem Type', fontsize=14, fontweight='bold')
plt.ylabel('Average Causality Strength', fontsize=14, fontweight='bold')
plt.xticks(rotation=0, fontsize=12)
plt.yticks(fontsize=11)

# Add threshold lines
plt.axhline(y=0.5, color='black', linestyle='--', alpha=0.7, linewidth=2, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='gray', linestyle=':', alpha=0.7, linewidth=2, label='Strong Threshold (0.6)')

# Customize legend with colored driver names
legend = plt.legend(title='Environmental Driver', bbox_to_anchor=(1.05, 1), loc='upper left', 
                   fontsize=11, title_fontsize=12)
# Make legend text match bar colors
for text in legend.get_texts():
    driver_name = text.get_text()
    if driver_name in driver_colors:
        text.set_color(driver_colors[driver_name])
        text.set_fontweight('bold')

plt.grid(True, alpha=0.3, axis='y', linestyle='--')

# Add ecosystem average labels
for i, eco in enumerate(eco_order):
    eco_mean = df[df['ecosystem'] == eco]['driver_to_agpp_strength'].mean()
    plt.text(i, eco_mean + 0.02, f'{eco_mean:.3f}', 
             ha='center', va='bottom', fontsize=11, fontweight='bold', color='darkred',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray'))

# Add value labels on top of each bar for better readability
for i, (idx, row) in enumerate(eco_driver_means.iterrows()):
    for j, driver in enumerate(eco_driver_means.columns):
        value = row[driver]
        if value > 0.4:  # Only label significant values
            plt.text(i + j/len(eco_driver_means.columns) - 0.4, value + 0.005, f'{value:.2f}',
                    ha='center', va='bottom', fontsize=8, fontweight='bold',
                    color='black', rotation=90)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 3: TEMPORAL TRENDS ====================
# [Rest of your code remains exactly the same...]


# In[3]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set output directory
output_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\Visualizations"
os.makedirs(output_dir, exist_ok=True)

# Load your results
results_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\GPC_Corrected_Results\gpc_corrected_results.csv"
df = pd.read_csv(results_path)

print(f"Loaded {len(df)} analyses")
print(f"Saving visualizations to: {output_dir}")

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

# ==================== FIGURE 1: DRIVER HIERARCHY ====================
plt.figure(figsize=(14, 8))
driver_order = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Create boxplot with swarm overlay
ax = sns.boxplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, width=0.6)
sns.stripplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, 
              color='black', alpha=0.3, size=3, jitter=True)

plt.title('Hierarchy of Driver Importance Based on Causal Strength', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Causality Strength (Driver → AGPP)', fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Strong Threshold (0.6)')

# Add driver category annotations
par_coords = plt.gca().get_xticks()[list(driver_order).index('PAR')]
plt.annotate('Primary Drivers\n(Light & CO₂)', xy=(par_coords, 0.72), xytext=(par_coords, 0.85),
             arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5),
             fontsize=10, fontweight='bold', color='darkgreen', ha='center')

mat_coords = plt.gca().get_xticks()[list(driver_order).index('MAT')]
plt.annotate('Secondary Drivers\n(Climate & Water)', xy=(mat_coords, 0.58), xytext=(mat_coords, 0.68),
             arrowprops=dict(arrowstyle='->', color='steelblue', lw=1.5),
             fontsize=10, fontweight='bold', color='steelblue', ha='center')

stn_coords = plt.gca().get_xticks()[list(driver_order).index('STN')]
plt.annotate('Tertiary Drivers\n(Nutrients)', xy=(stn_coords, 0.52), xytext=(stn_coords, 0.62),
             arrowprops=dict(arrowstyle='->', color='brown', lw=1.5),
             fontsize=10, fontweight='bold', color='brown', ha='center')

plt.legend(loc='upper right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 2: ECOSYSTEM COMPARISON ====================
plt.figure(figsize=(12, 8))
eco_order = df.groupby('ecosystem')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Create grouped bar plot
eco_driver_means = df.groupby(['ecosystem', 'driver'])['driver_to_agpp_strength'].mean().unstack()

# First, let's check if MAT exists for all ecosystems
print("\n" + "="*60)
print("CHECKING MAT DATA ACROSS ECOSYSTEMS")
print("="*60)
print("All unique drivers:", df['driver'].unique())
print("All unique ecosystems:", df['ecosystem'].unique())

# Check MAT data specifically
mat_data = df[df['driver'] == 'MAT']
print(f"\nMAT data count: {len(mat_data)}")
print("MAT by ecosystem:")
print(mat_data.groupby('ecosystem')['driver_to_agpp_strength'].agg(['count', 'mean', 'std']))

# Check which drivers have data for each ecosystem
print("\nDriver presence by ecosystem:")
for eco in eco_order:
    eco_drivers = df[df['ecosystem'] == eco]['driver'].unique()
    print(f"{eco}: {len(eco_drivers)} drivers - {sorted(eco_drivers)}")

# Sort drivers within each ecosystem based on overall driver order
driver_hierarchy = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Ensure all ecosystems have the same driver columns in the same order
# If MAT is missing for some ecosystems, we need to handle it
all_drivers = sorted(driver_hierarchy.tolist())
print(f"\nAll drivers in hierarchy order: {list(driver_hierarchy)}")

# Reindex the dataframe to include all drivers for all ecosystems
eco_driver_means = eco_driver_means.reindex(columns=driver_hierarchy, fill_value=0)

print("\nEco-driver means dataframe shape:", eco_driver_means.shape)
print("Columns:", eco_driver_means.columns.tolist())
print("\nFarmland row (checking MAT):")
print(eco_driver_means.loc['farmland'])

# Now sort within each ecosystem based on the values
for eco in eco_order:
    if eco in eco_driver_means.index:
        # Get non-zero values and sort them
        eco_vals = eco_driver_means.loc[eco]
        # Sort by value, but keep zeros at the end
        sorted_drivers = eco_vals[eco_vals > 0].sort_values(ascending=False).index.tolist()
        zero_drivers = eco_vals[eco_vals == 0].index.tolist()
        final_order = sorted_drivers + zero_drivers
        # Reorder columns for this row (but we need to maintain same column order for all rows)
        # Actually, for grouped bar plot, we need consistent column order across all groups
        # So let's use the overall driver hierarchy order

# Use matplotlib's tab20c palette for maximum distinction
driver_colors = {
    'PAR': '#1f77b4',      # Blue
    'pcyr': '#ff7f0e',     # Orange
    'MAT': '#2ca02c',      # Green
    'MAP': '#d62728',      # Red
    'AP': '#9467bd',       # Purple
    'STN': '#8c564b',      # Brown
    'SAP': '#e377c2',      # Pink
    'STP': '#7f7f7f',      # Gray
    'STC': '#bcbd22',      # Olive
    'VPD': '#17becf',      # Cyan
    'NDVI': '#aec7e8'      # Light Blue
}

# Create a list of colors in the same order as the columns
color_list = [driver_colors.get(driver, '#cccccc') for driver in eco_driver_means.columns]

# Plot with custom colors
ax = eco_driver_means.loc[eco_order].plot(kind='bar', figsize=(16, 10), width=0.8, 
                                          color=color_list, edgecolor='black', 
                                          linewidth=0.5, alpha=0.9)
plt.title('Ecosystem-Specific Driver Importance Patterns\nRevealing Distinct Causal Structures Across Farmland, Grassland, Forest, and Wetland Ecosystems', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Ecosystem Type', fontsize=14, fontweight='bold')
plt.ylabel('Average Causality Strength', fontsize=14, fontweight='bold')
plt.xticks(rotation=0, fontsize=12)
plt.yticks(fontsize=11)

# Add threshold lines
plt.axhline(y=0.5, color='black', linestyle='--', alpha=0.7, linewidth=2, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='gray', linestyle=':', alpha=0.7, linewidth=2, label='Strong Threshold (0.6)')

# Customize legend with colored driver names
legend = plt.legend(title='Environmental Driver', bbox_to_anchor=(1.05, 1), loc='upper left', 
                   fontsize=11, title_fontsize=12, frameon=True, framealpha=0.9)

# Make legend text match bar colors
for text in legend.get_texts():
    driver_name = text.get_text()
    if driver_name in driver_colors:
        text.set_color(driver_colors[driver_name])
        text.set_fontweight('bold')

plt.grid(True, alpha=0.3, axis='y', linestyle='--')

# Add ecosystem average labels
for i, eco in enumerate(eco_order):
    if eco in eco_driver_means.index:
        eco_mean = eco_driver_means.loc[eco].mean()
        # Only show average if there's data
        if eco_mean > 0:
            plt.text(i, eco_mean + 0.02, f'{eco_mean:.3f}', 
                    ha='center', va='bottom', fontsize=11, fontweight='bold', color='darkred',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray'))

# Add value labels on top of each bar for better readability
for i, eco in enumerate(eco_order):
    if eco in eco_driver_means.index:
        for j, driver in enumerate(eco_driver_means.columns):
            value = eco_driver_means.loc[eco, driver]
            if value > 0.4:  # Only label significant values
                # Calculate x position for each bar segment
                bar_width = 0.8 / len(eco_driver_means.columns)
                x_pos = i - 0.4 + (j + 0.5) * bar_width
                plt.text(x_pos, value + 0.005, f'{value:.2f}',
                        ha='center', va='bottom', fontsize=8, fontweight='bold',
                        color='black', rotation=0)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 3: TEMPORAL TRENDS ====================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))

# Calculate yearly statistics
yearly_stats = df.groupby('year').agg({
    'driver_to_agpp_strength': ['mean', 'std', 'count'],
    'driver_to_agpp_type': lambda x: (x == 'positive').mean() * 100
}).reset_index()

yearly_stats.columns = ['year', 'mean_strength', 'std_strength', 'n_analyses', 'percent_positive']

# Plot 3A: Causality strength trend
years = yearly_stats['year']
means = yearly_stats['mean_strength']
stds = yearly_stats['std_strength']

ax1.fill_between(years, means - stds, means + stds, alpha=0.2, color='steelblue', label='±1 SD')
ax1.plot(years, means, marker='o', linewidth=2.5, markersize=8, 
         color='darkblue', label='Mean Causality Strength')
ax1.set_title('Temporal Trends in Causal Relationships (2003-2019)', 
              fontsize=16, fontweight='bold', pad=20)
ax1.set_xlabel('Year', fontsize=12, fontweight='bold')
ax1.set_ylabel('Average Causality Strength', fontsize=12, fontweight='bold')
ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper left')
ax1.set_xticks(years)
ax1.set_xticklabels(years, rotation=45)

# Add year labels for notable events
notable_years = {
    2005: 'Extreme Precipitation\n(Farmland MAP: 0.845)',
    2006: 'Drought Conditions\n(Forest VPD: 0.795)',
    2012: 'Strong CO₂ Effect\n(Farmland pcyr: 0.795)',
    2015: 'High Light Sensitivity\n(Forest PAR: 0.784)'
}

for year, label in notable_years.items():
    if year in years.values:
        idx = list(years).index(year)
        ax1.annotate(label, xy=(year, means.iloc[idx]), 
                    xytext=(0, 30), textcoords='offset points',
                    arrowprops=dict(arrowstyle='->', color='gray'),
                    fontsize=9, ha='center')

# Plot 3B: Positive causality percentage
ax2.bar(years, yearly_stats['percent_positive'], 
        color=['green' if p > 80 else 'orange' if p > 70 else 'red' for p in yearly_stats['percent_positive']],
        alpha=0.7, edgecolor='black', linewidth=0.5)

ax2.set_title('Percentage of Positive Causality Relationships by Year', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Year', fontsize=12, fontweight='bold')
ax2.set_ylabel('% Positive Causality', fontsize=12, fontweight='bold')
ax2.axhline(y=50, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='50% Threshold')
ax2.axhline(y=80, color='green', linestyle=':', alpha=0.7, linewidth=1.5, label='80% High Positive')
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_xticks(years)
ax2.set_xticklabels(years, rotation=45)
ax2.legend(loc='upper right')

# Add value labels
for i, (year, pct) in enumerate(zip(years, yearly_stats['percent_positive'])):
    ax2.text(year, pct + 1, f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig3_Temporal_Trends.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig3_Temporal_Trends.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 4: HEATMAP - ECOSYSTEM × DRIVER ====================
plt.figure(figsize=(16, 10))

# Create pivot table
pivot_table = df.pivot_table(values='driver_to_agpp_strength', 
                             index='ecosystem', 
                             columns='driver', 
                             aggfunc='mean')

# Sort by driver hierarchy
driver_hierarchy = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index
pivot_table = pivot_table.reindex(columns=driver_hierarchy, fill_value=0)
pivot_table = pivot_table.reindex(eco_order)

# Create heatmap
sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='YlOrRd',
            cbar_kws={'label': 'Causality Strength', 'shrink': 0.8},
            linewidths=0.5, linecolor='gray')

plt.title('Causality Strength Matrix: Ecosystem × Driver Interactions', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Ecosystem Type', fontsize=12, fontweight='bold')

# Add grid lines
plt.axhline(y=0, color='black', linewidth=2)
plt.axhline(y=pivot_table.shape[0], color='black', linewidth=2)
plt.axvline(x=0, color='black', linewidth=2)
plt.axvline(x=pivot_table.shape[1], color='black', linewidth=2)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig4_Ecosystem_Driver_Matrix.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig4_Ecosystem_Driver_Matrix.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 5: CAUSALITY TYPE DISTRIBUTION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Plot 5A: Overall distribution
type_counts = df['driver_to_agpp_type'].value_counts()
colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'dark': '#95a5a6', 'none': '#ecf0f1'}

wedges, texts, autotexts = ax1.pie(type_counts.values, 
                                   labels=type_counts.index,
                                   colors=[colors.get(t, '#3498db') for t in type_counts.index],
                                   autopct='%1.1f%%',
                                   startangle=90,
                                   explode=[0.05 if t == 'positive' else 0 for t in type_counts.index],
                                   shadow=True)

ax1.set_title('Overall Distribution of Causality Types', 
              fontsize=16, fontweight='bold', pad=20)

# Style the percentages
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

# Plot 5B: Type distribution by ecosystem
type_by_eco = pd.crosstab(df['ecosystem'], df['driver_to_agpp_type'], normalize='index') * 100
type_by_eco = type_by_eco.reindex(eco_order)
type_by_eco = type_by_eco[['positive', 'negative', 'dark', 'none']]

type_by_eco.plot(kind='bar', stacked=True, ax=ax2, 
                 color=[colors[t] for t in type_by_eco.columns],
                 edgecolor='black', linewidth=0.5)

ax2.set_title('Causality Type Distribution by Ecosystem', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Ecosystem Type', fontsize=12, fontweight='bold')
ax2.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax2.legend(title='Causality Type', bbox_to_anchor=(1.05, 1), loc='upper left')
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels
for i, (idx, row) in enumerate(type_by_eco.iterrows()):
    cumulative = 0
    for col in type_by_eco.columns:
        if row[col] > 5:  # Only label segments > 5%
            ax2.text(i, cumulative + row[col]/2, f'{row[col]:.1f}%', 
                    ha='center', va='center', fontsize=9, fontweight='bold',
                    color='white' if col != 'none' else 'black')
        cumulative += row[col]

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 6: STRONGEST RELATIONSHIPS ====================
plt.figure(figsize=(16, 10))

# Get top 15 strongest relationships
top_n = 15
top_relationships = df.nlargest(top_n, 'driver_to_agpp_strength')[['ecosystem', 'year', 'driver', 'driver_to_agpp_strength', 'driver_to_agpp_type']]

# Create color mapping for causality types
type_colors = {'positive': 'green', 'negative': 'red', 'dark': 'gray', 'none': 'lightgray'}

# Create horizontal bar chart
y_pos = np.arange(len(top_relationships))
colors = [type_colors[t] for t in top_relationships['driver_to_agpp_type']]

bars = plt.barh(y_pos, top_relationships['driver_to_agpp_strength'], 
                color=colors, edgecolor='black', linewidth=0.5, alpha=0.8)

plt.yticks(y_pos, [f"{row['ecosystem']} {row['year']} {row['driver']}" 
                   for _, row in top_relationships.iterrows()])
plt.xlabel('Causality Strength', fontsize=12, fontweight='bold')
plt.title(f'Top {top_n} Strongest Driver→AGPP Relationships', 
          fontsize=16, fontweight='bold', pad=20)

# Add value labels
for bar, strength, ctype in zip(bars, top_relationships['driver_to_agpp_strength'], top_relationships['driver_to_agpp_type']):
    width = bar.get_width()
    plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
             f'{strength:.3f} ({ctype})', 
             va='center', fontsize=9, fontweight='bold')

plt.axvline(x=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
plt.axvline(x=0.7, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Very Strong (>0.7)')
plt.grid(True, alpha=0.3, axis='x')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig6_Strongest_Relationships.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig6_Strongest_Relationships.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 7: METHOD VALIDATION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Plot 7A: Success rate by ecosystem
success_stats = df.groupby('ecosystem').agg({
    'driver_to_agpp_strength': ['count', 'mean', 'std'],
    'driver_to_agpp_type': lambda x: (x != 'none').mean() * 100
}).round(2)

success_stats.columns = ['n_analyses', 'mean_strength', 'std_strength', 'success_rate']

# Create bar plot with twin axis
ax1_twin = ax1.twinx()
width = 0.35
x = np.arange(len(eco_order))

bars1 = ax1.bar(x - width/2, success_stats.loc[eco_order, 'n_analyses'], 
                width, label='Number of Analyses', color='steelblue', alpha=0.7)
bars2 = ax1_twin.bar(x + width/2, success_stats.loc[eco_order, 'success_rate'], 
                     width, label='Success Rate (%)', color='orange', alpha=0.7)

ax1.set_xlabel('Ecosystem', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Analyses', fontsize=12, fontweight='bold', color='steelblue')
ax1_twin.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold', color='orange')
ax1.set_xticks(x)
ax1.set_xticklabels(eco_order, rotation=0)
ax1.set_title('Analysis Success Rates by Ecosystem', fontsize=14, fontweight='bold')

# Combine legends
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

# Plot 7B: Strength vs variability
ax2.scatter(success_stats['mean_strength'], success_stats['std_strength'], 
            s=success_stats['n_analyses']*5, alpha=0.6, 
            c=[plt.cm.Set1(i) for i in range(len(eco_order))], edgecolors='black')

# Add ecosystem labels
for eco, row in success_stats.iterrows():
    ax2.annotate(eco, xy=(row['mean_strength'], row['std_strength']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=10, fontweight='bold')

ax2.set_xlabel('Mean Causality Strength', fontsize=12, fontweight='bold')
ax2.set_ylabel('Standard Deviation', fontsize=12, fontweight='bold')
ax2.set_title('Strength vs Variability Across Ecosystems', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig7_Method_Validation.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig7_Method_Validation.pdf'), bbox_inches='tight')
plt.show()

# ==================== CREATE SUMMARY STATISTICS TABLE ====================
print("\n" + "="*60)
print("GENERATING SUMMARY STATISTICS")
print("="*60)

# Create summary DataFrame
summary_stats = df.groupby(['ecosystem', 'driver']).agg({
    'driver_to_agpp_strength': ['mean', 'std', 'count'],
    'driver_to_agpp_type': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
}).round(3)

summary_stats.columns = ['mean_strength', 'std_strength', 'n_analyses', 'dominant_type']

# Save to CSV
summary_path = os.path.join(output_dir, 'summary_statistics.csv')
summary_stats.to_csv(summary_path)
print(f"Summary statistics saved to: {summary_path}")

# Print overall statistics
print(f"\nOverall Statistics:")
print(f"Total analyses: {len(df)}")
print(f"Average causality strength: {df['driver_to_agpp_strength'].mean():.3f} ± {df['driver_to_agpp_strength'].std():.3f}")
print(f"Minimum strength: {df['driver_to_agpp_strength'].min():.3f}")
print(f"Maximum strength: {df['driver_to_agpp_strength'].max():.3f}")

print(f"\nCausality Type Distribution:")
for ctype, count in df['driver_to_agpp_type'].value_counts().items():
    percentage = count / len(df) * 100
    print(f"  {ctype:8}: {count:4} analyses ({percentage:.1f}%)")

print(f"\nVisualizations saved to: {output_dir}")
print("Files created:")
for f in os.listdir(output_dir):
    if f.endswith(('.png', '.pdf', '.csv')):
        print(f"  - {f}")


# In[4]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set output directory
output_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\Visualizations"
os.makedirs(output_dir, exist_ok=True)

# Load your results
results_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\GPC_Corrected_Results\gpc_corrected_results.csv"
df = pd.read_csv(results_path)

print(f"Loaded {len(df)} analyses")
print(f"Saving visualizations to: {output_dir}")

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

# ==================== FIGURE 1: DRIVER HIERARCHY ====================
plt.figure(figsize=(14, 8))
driver_order = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Create boxplot with swarm overlay
ax = sns.boxplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, width=0.6)
sns.stripplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, 
              color='black', alpha=0.3, size=3, jitter=True)

plt.title('Hierarchy of Driver Importance Based on Causal Strength', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Causality Strength (Driver → AGPP)', fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Strong Threshold (0.6)')

# Add driver category annotations
par_coords = plt.gca().get_xticks()[list(driver_order).index('PAR')]
plt.annotate('Primary Drivers\n(Light & CO₂)', xy=(par_coords, 0.72), xytext=(par_coords, 0.85),
             arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5),
             fontsize=10, fontweight='bold', color='darkgreen', ha='center')

mat_coords = plt.gca().get_xticks()[list(driver_order).index('MAT')]
plt.annotate('Secondary Drivers\n(Climate & Water)', xy=(mat_coords, 0.58), xytext=(mat_coords, 0.68),
             arrowprops=dict(arrowstyle='->', color='steelblue', lw=1.5),
             fontsize=10, fontweight='bold', color='steelblue', ha='center')

stn_coords = plt.gca().get_xticks()[list(driver_order).index('STN')]
plt.annotate('Tertiary Drivers\n(Nutrients)', xy=(stn_coords, 0.52), xytext=(stn_coords, 0.62),
             arrowprops=dict(arrowstyle='->', color='brown', lw=1.5),
             fontsize=10, fontweight='bold', color='brown', ha='center')

plt.legend(loc='upper right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 2: ECOSYSTEM COMPARISON ====================
plt.figure(figsize=(12, 8))
eco_order = df.groupby('ecosystem')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

print(f"\nEcosystem order (capitalized): {list(eco_order)}")

# Create grouped bar plot
eco_driver_means = df.groupby(['ecosystem', 'driver'])['driver_to_agpp_strength'].mean().unstack()

print(f"\nEco-driver means index: {eco_driver_means.index.tolist()}")
print(f"Eco-driver means columns: {eco_driver_means.columns.tolist()}")

# Sort drivers within each ecosystem based on overall driver order
driver_hierarchy = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Reindex to ensure all ecosystems have all drivers in the same order
all_drivers = list(driver_hierarchy)
eco_driver_means = eco_driver_means.reindex(columns=all_drivers)

print(f"\nAfter reindexing - Farmland row:")
print(eco_driver_means.loc['Farmland'])

# Check for NaN values and replace with 0
print(f"\nChecking for NaN values in Farmland MAT: {eco_driver_means.loc['Farmland', 'MAT']}")
eco_driver_means = eco_driver_means.fillna(0)

print(f"\nAfter filling NaN - Farmland row:")
print(eco_driver_means.loc['Farmland'])

# Use matplotlib's tab20c palette for maximum distinction
# Updated to match your actual driver names
driver_colors = {
    'PAR': '#1f77b4',      # Blue
    'pcyr': '#ff7f0e',     # Orange
    'LAI': '#2ca02c',      # Green
    'PET': '#d62728',      # Red
    'MAP': '#9467bd',      # Purple
    'VPD': '#8c564b',      # Brown
    'MAT': '#e377c2',      # Pink
    'SM': '#7f7f7f',       # Gray
    'STN': '#bcbd22',      # Olive
    'MLAI': '#17becf',     # Cyan
    'SOC': '#aec7e8'       # Light Blue
}

# Create a list of colors in the same order as the columns
color_list = [driver_colors.get(driver, '#cccccc') for driver in eco_driver_means.columns]

# Plot with custom colors
ax = eco_driver_means.loc[eco_order].plot(kind='bar', figsize=(16, 10), width=0.8, 
                                          color=color_list, edgecolor='black', 
                                          linewidth=0.5, alpha=0.9)
plt.title('Ecosystem-Specific Driver Importance Patterns\nRevealing Distinct Causal Structures Across Farmland, Grassland, Forest, and Wetland Ecosystems', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Ecosystem Type', fontsize=14, fontweight='bold')
plt.ylabel('Average Causality Strength', fontsize=14, fontweight='bold')
plt.xticks(rotation=0, fontsize=12)
plt.yticks(fontsize=11)

# Add threshold lines
plt.axhline(y=0.5, color='black', linestyle='--', alpha=0.7, linewidth=2, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='gray', linestyle=':', alpha=0.7, linewidth=2, label='Strong Threshold (0.6)')

# Customize legend with colored driver names
legend = plt.legend(title='Environmental Driver', bbox_to_anchor=(1.05, 1), loc='upper left', 
                   fontsize=11, title_fontsize=12, frameon=True, framealpha=0.9)

# Make legend text match bar colors
for text in legend.get_texts():
    driver_name = text.get_text()
    if driver_name in driver_colors:
        text.set_color(driver_colors[driver_name])
        text.set_fontweight('bold')

plt.grid(True, alpha=0.3, axis='y', linestyle='--')

# Add ecosystem average labels
for i, eco in enumerate(eco_order):
    eco_mean = eco_driver_means.loc[eco].mean()
    if eco_mean > 0:  # Only show average if there's data
        plt.text(i, eco_mean + 0.02, f'{eco_mean:.3f}', 
                ha='center', va='bottom', fontsize=11, fontweight='bold', color='darkred',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray'))

# Add value labels on top of each bar for better readability
for i, eco in enumerate(eco_order):
    for j, driver in enumerate(eco_driver_means.columns):
        value = eco_driver_means.loc[eco, driver]
        if value > 0.01:  # Label values greater than 0.01 (to avoid labeling 0 values)
            # Calculate x position for each bar segment
            bar_width = 0.8 / len(eco_driver_means.columns)
            x_pos = i - 0.4 + (j + 0.5) * bar_width
            plt.text(x_pos, value + 0.005, f'{value:.2f}',
                    ha='center', va='bottom', fontsize=8, fontweight='bold',
                    color='black', rotation=0)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 3: TEMPORAL TRENDS ====================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))

# Calculate yearly statistics
yearly_stats = df.groupby('year').agg({
    'driver_to_agpp_strength': ['mean', 'std', 'count'],
    'driver_to_agpp_type': lambda x: (x == 'positive').mean() * 100
}).reset_index()

yearly_stats.columns = ['year', 'mean_strength', 'std_strength', 'n_analyses', 'percent_positive']

# Plot 3A: Causality strength trend
years = yearly_stats['year']
means = yearly_stats['mean_strength']
stds = yearly_stats['std_strength']

ax1.fill_between(years, means - stds, means + stds, alpha=0.2, color='steelblue', label='±1 SD')
ax1.plot(years, means, marker='o', linewidth=2.5, markersize=8, 
         color='darkblue', label='Mean Causality Strength')
ax1.set_title('Temporal Trends in Causal Relationships (2003-2019)', 
              fontsize=16, fontweight='bold', pad=20)
ax1.set_xlabel('Year', fontsize=12, fontweight='bold')
ax1.set_ylabel('Average Causality Strength', fontsize=12, fontweight='bold')
ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper left')
ax1.set_xticks(years)
ax1.set_xticklabels(years, rotation=45)

# Add year labels for notable events
notable_years = {
    2005: 'Extreme Precipitation\n(Farmland MAP: 0.845)',
    2006: 'Drought Conditions\n(Forest VPD: 0.795)',
    2012: 'Strong CO₂ Effect\n(Farmland pcyr: 0.795)',
    2015: 'High Light Sensitivity\n(Forest PAR: 0.784)'
}

for year, label in notable_years.items():
    if year in years.values:
        idx = list(years).index(year)
        ax1.annotate(label, xy=(year, means.iloc[idx]), 
                    xytext=(0, 30), textcoords='offset points',
                    arrowprops=dict(arrowstyle='->', color='gray'),
                    fontsize=9, ha='center')

# Plot 3B: Positive causality percentage
ax2.bar(years, yearly_stats['percent_positive'], 
        color=['green' if p > 80 else 'orange' if p > 70 else 'red' for p in yearly_stats['percent_positive']],
        alpha=0.7, edgecolor='black', linewidth=0.5)

ax2.set_title('Percentage of Positive Causality Relationships by Year', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Year', fontsize=12, fontweight='bold')
ax2.set_ylabel('% Positive Causality', fontsize=12, fontweight='bold')
ax2.axhline(y=50, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='50% Threshold')
ax2.axhline(y=80, color='green', linestyle=':', alpha=0.7, linewidth=1.5, label='80% High Positive')
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_xticks(years)
ax2.set_xticklabels(years, rotation=45)
ax2.legend(loc='upper right')

# Add value labels
for i, (year, pct) in enumerate(zip(years, yearly_stats['percent_positive'])):
    ax2.text(year, pct + 1, f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig3_Temporal_Trends.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig3_Temporal_Trends.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 4: HEATMAP - ECOSYSTEM × DRIVER ====================
plt.figure(figsize=(16, 10))

# Create pivot table
pivot_table = df.pivot_table(values='driver_to_agpp_strength', 
                             index='ecosystem', 
                             columns='driver', 
                             aggfunc='mean')

# Sort by driver hierarchy
driver_hierarchy = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index
pivot_table = pivot_table.reindex(columns=driver_hierarchy, fill_value=0)
pivot_table = pivot_table.reindex(eco_order)

# Create heatmap
sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='YlOrRd',
            cbar_kws={'label': 'Causality Strength', 'shrink': 0.8},
            linewidths=0.5, linecolor='gray')

plt.title('Causality Strength Matrix: Ecosystem × Driver Interactions', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Ecosystem Type', fontsize=12, fontweight='bold')

# Add grid lines
plt.axhline(y=0, color='black', linewidth=2)
plt.axhline(y=pivot_table.shape[0], color='black', linewidth=2)
plt.axvline(x=0, color='black', linewidth=2)
plt.axvline(x=pivot_table.shape[1], color='black', linewidth=2)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig4_Ecosystem_Driver_Matrix.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig4_Ecosystem_Driver_Matrix.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 5: CAUSALITY TYPE DISTRIBUTION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Plot 5A: Overall distribution
type_counts = df['driver_to_agpp_type'].value_counts()
colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'dark': '#95a5a6', 'none': '#ecf0f1'}

wedges, texts, autotexts = ax1.pie(type_counts.values, 
                                   labels=type_counts.index,
                                   colors=[colors.get(t, '#3498db') for t in type_counts.index],
                                   autopct='%1.1f%%',
                                   startangle=90,
                                   explode=[0.05 if t == 'positive' else 0 for t in type_counts.index],
                                   shadow=True)

ax1.set_title('Overall Distribution of Causality Types', 
              fontsize=16, fontweight='bold', pad=20)

# Style the percentages
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

# Plot 5B: Type distribution by ecosystem
type_by_eco = pd.crosstab(df['ecosystem'], df['driver_to_agpp_type'], normalize='index') * 100
type_by_eco = type_by_eco.reindex(eco_order)
type_by_eco = type_by_eco[['positive', 'negative', 'dark', 'none']]

type_by_eco.plot(kind='bar', stacked=True, ax=ax2, 
                 color=[colors[t] for t in type_by_eco.columns],
                 edgecolor='black', linewidth=0.5)

ax2.set_title('Causality Type Distribution by Ecosystem', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Ecosystem Type', fontsize=12, fontweight='bold')
ax2.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax2.legend(title='Causality Type', bbox_to_anchor=(1.05, 1), loc='upper left')
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels
for i, (idx, row) in enumerate(type_by_eco.iterrows()):
    cumulative = 0
    for col in type_by_eco.columns:
        if row[col] > 5:  # Only label segments > 5%
            ax2.text(i, cumulative + row[col]/2, f'{row[col]:.1f}%', 
                    ha='center', va='center', fontsize=9, fontweight='bold',
                    color='white' if col != 'none' else 'black')
        cumulative += row[col]

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 6: STRONGEST RELATIONSHIPS ====================
plt.figure(figsize=(16, 10))

# Get top 15 strongest relationships
top_n = 15
top_relationships = df.nlargest(top_n, 'driver_to_agpp_strength')[['ecosystem', 'year', 'driver', 'driver_to_agpp_strength', 'driver_to_agpp_type']]

# Create color mapping for causality types
type_colors = {'positive': 'green', 'negative': 'red', 'dark': 'gray', 'none': 'lightgray'}

# Create horizontal bar chart
y_pos = np.arange(len(top_relationships))
colors = [type_colors[t] for t in top_relationships['driver_to_agpp_type']]

bars = plt.barh(y_pos, top_relationships['driver_to_agpp_strength'], 
                color=colors, edgecolor='black', linewidth=0.5, alpha=0.8)

plt.yticks(y_pos, [f"{row['ecosystem']} {row['year']} {row['driver']}" 
                   for _, row in top_relationships.iterrows()])
plt.xlabel('Causality Strength', fontsize=12, fontweight='bold')
plt.title(f'Top {top_n} Strongest Driver→AGPP Relationships', 
          fontsize=16, fontweight='bold', pad=20)

# Add value labels
for bar, strength, ctype in zip(bars, top_relationships['driver_to_agpp_strength'], top_relationships['driver_to_agpp_type']):
    width = bar.get_width()
    plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
             f'{strength:.3f} ({ctype})', 
             va='center', fontsize=9, fontweight='bold')

plt.axvline(x=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
plt.axvline(x=0.7, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Very Strong (>0.7)')
plt.grid(True, alpha=0.3, axis='x')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig6_Strongest_Relationships.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig6_Strongest_Relationships.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 7: METHOD VALIDATION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Plot 7A: Success rate by ecosystem
success_stats = df.groupby('ecosystem').agg({
    'driver_to_agpp_strength': ['count', 'mean', 'std'],
    'driver_to_agpp_type': lambda x: (x != 'none').mean() * 100
}).round(2)

success_stats.columns = ['n_analyses', 'mean_strength', 'std_strength', 'success_rate']

# Create bar plot with twin axis
ax1_twin = ax1.twinx()
width = 0.35
x = np.arange(len(eco_order))

bars1 = ax1.bar(x - width/2, success_stats.loc[eco_order, 'n_analyses'], 
                width, label='Number of Analyses', color='steelblue', alpha=0.7)
bars2 = ax1_twin.bar(x + width/2, success_stats.loc[eco_order, 'success_rate'], 
                     width, label='Success Rate (%)', color='orange', alpha=0.7)

ax1.set_xlabel('Ecosystem', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Analyses', fontsize=12, fontweight='bold', color='steelblue')
ax1_twin.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold', color='orange')
ax1.set_xticks(x)
ax1.set_xticklabels(eco_order, rotation=0)
ax1.set_title('Analysis Success Rates by Ecosystem', fontsize=14, fontweight='bold')

# Combine legends
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

# Plot 7B: Strength vs variability
ax2.scatter(success_stats['mean_strength'], success_stats['std_strength'], 
            s=success_stats['n_analyses']*5, alpha=0.6, 
            c=[plt.cm.Set1(i) for i in range(len(eco_order))], edgecolors='black')

# Add ecosystem labels
for eco, row in success_stats.iterrows():
    ax2.annotate(eco, xy=(row['mean_strength'], row['std_strength']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=10, fontweight='bold')

ax2.set_xlabel('Mean Causality Strength', fontsize=12, fontweight='bold')
ax2.set_ylabel('Standard Deviation', fontsize=12, fontweight='bold')
ax2.set_title('Strength vs Variability Across Ecosystems', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig7_Method_Validation.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig7_Method_Validation.pdf'), bbox_inches='tight')
plt.show()

# ==================== CREATE SUMMARY STATISTICS TABLE ====================
print("\n" + "="*60)
print("GENERATING SUMMARY STATISTICS")
print("="*60)

# Create summary DataFrame
summary_stats = df.groupby(['ecosystem', 'driver']).agg({
    'driver_to_agpp_strength': ['mean', 'std', 'count'],
    'driver_to_agpp_type': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
}).round(3)

summary_stats.columns = ['mean_strength', 'std_strength', 'n_analyses', 'dominant_type']

# Save to CSV
summary_path = os.path.join(output_dir, 'summary_statistics.csv')
summary_stats.to_csv(summary_path)
print(f"Summary statistics saved to: {summary_path}")

# Print overall statistics
print(f"\nOverall Statistics:")
print(f"Total analyses: {len(df)}")
print(f"Average causality strength: {df['driver_to_agpp_strength'].mean():.3f} ± {df['driver_to_agpp_strength'].std():.3f}")
print(f"Minimum strength: {df['driver_to_agpp_strength'].min():.3f}")
print(f"Maximum strength: {df['driver_to_agpp_strength'].max():.3f}")

print(f"\nCausality Type Distribution:")
for ctype, count in df['driver_to_agpp_type'].value_counts().items():
    percentage = count / len(df) * 100
    print(f"  {ctype:8}: {count:4} analyses ({percentage:.1f}%)")

print(f"\nVisualizations saved to: {output_dir}")
print("Files created:")
for f in os.listdir(output_dir):
    if f.endswith(('.png', '.pdf', '.csv')):
        print(f"  - {f}")


# In[2]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set output directory
output_dir = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\Visualizations"
os.makedirs(output_dir, exist_ok=True)

# Load your results
results_path = r"F:\1_PhD_3S_Integration\1_THE_THESIS\Manuscript_1\Geographical_Pattern_Causality\DeepS\GPC_Corrected_Results\gpc_corrected_results.csv"
df = pd.read_csv(results_path)

print(f"Loaded {len(df)} analyses")
print(f"Saving visualizations to: {output_dir}")

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

# ==================== FIGURE 1: DRIVER HIERARCHY ====================
plt.figure(figsize=(14, 8))
driver_order = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Create boxplot with swarm overlay
ax = sns.boxplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, width=0.6)
sns.stripplot(data=df, x='driver', y='driver_to_agpp_strength', order=driver_order, 
              color='black', alpha=0.3, size=3, jitter=True)

plt.title('Hierarchy of Driver Importance Based on Causal Strength', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Causality Strength (Driver → AGPP)', fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Strong Threshold (0.6)')

# Add driver category annotations
par_coords = plt.gca().get_xticks()[list(driver_order).index('PAR')]
plt.annotate('Primary Drivers\n(Light & CO₂)', xy=(par_coords, 0.72), xytext=(par_coords, 0.85),
             arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5),
             fontsize=10, fontweight='bold', color='darkgreen', ha='center')

mat_coords = plt.gca().get_xticks()[list(driver_order).index('MAT')]
plt.annotate('Secondary Drivers\n(Climate & Water)', xy=(mat_coords, 0.58), xytext=(mat_coords, 0.68),
             arrowprops=dict(arrowstyle='->', color='steelblue', lw=1.5),
             fontsize=10, fontweight='bold', color='steelblue', ha='center')

stn_coords = plt.gca().get_xticks()[list(driver_order).index('STN')]
plt.annotate('Tertiary Drivers\n(Nutrients)', xy=(stn_coords, 0.52), xytext=(stn_coords, 0.62),
             arrowprops=dict(arrowstyle='->', color='brown', lw=1.5),
             fontsize=10, fontweight='bold', color='brown', ha='center')

plt.legend(loc='upper right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig1_Driver_Hierarchy.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 2: ECOSYSTEM COMPARISON ====================
plt.figure(figsize=(16, 10))  # Increased figure size
eco_order = df.groupby('ecosystem')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

print(f"\nEcosystem order (capitalized): {list(eco_order)}")

# Create grouped bar plot
eco_driver_means = df.groupby(['ecosystem', 'driver'])['driver_to_agpp_strength'].mean().unstack()

print(f"\nEco-driver means index: {eco_driver_means.index.tolist()}")
print(f"Eco-driver means columns: {eco_driver_means.columns.tolist()}")

# Sort drivers within each ecosystem based on overall driver order
driver_hierarchy = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Reindex to ensure all ecosystems have all drivers in the same order
all_drivers = list(driver_hierarchy)
eco_driver_means = eco_driver_means.reindex(columns=all_drivers)

print(f"\nAfter reindexing - Farmland row:")
print(eco_driver_means.loc['Farmland'])

# Check for NaN values and replace with 0
print(f"\nChecking for NaN values in Farmland MAT: {eco_driver_means.loc['Farmland', 'MAT']}")
eco_driver_means = eco_driver_means.fillna(0)

print(f"\nAfter filling NaN - Farmland row:")
print(eco_driver_means.loc['Farmland'])

# Use matplotlib's tab20c palette for maximum distinction
# Updated to match your actual driver names
driver_colors = {
    'PAR': '#1f77b4',      # Blue
    'pcyr': '#ff7f0e',     # Orange
    'LAI': '#2ca02c',      # Green
    'PET': '#d62728',      # Red
    'MAP': '#9467bd',      # Purple
    'VPD': '#8c564b',      # Brown
    'MAT': '#e377c2',      # Pink
    'SM': '#7f7f7f',       # Gray
    'STN': '#bcbd22',      # Olive
    'MLAI': '#17becf',     # Cyan
    'SOC': '#aec7e8'       # Light Blue
}

# Create a list of colors in the same order as the columns
color_list = [driver_colors.get(driver, '#cccccc') for driver in eco_driver_means.columns]

# Plot with custom colors
ax = eco_driver_means.loc[eco_order].plot(kind='bar', figsize=(16, 10), width=0.8, 
                                          color=color_list, edgecolor='black', 
                                          linewidth=0.5, alpha=0.9)
plt.title('Ecosystem-Specific Driver Importance Patterns\nRevealing Distinct Causal Structures Across Farmland, Grassland, Forest, and Wetland Ecosystems', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Ecosystem Type', fontsize=14, fontweight='bold')
plt.ylabel('Average Causality Strength', fontsize=14, fontweight='bold')
plt.xticks(rotation=0, fontsize=12)
plt.yticks(fontsize=11)

# Add threshold lines
plt.axhline(y=0.5, color='black', linestyle='--', alpha=0.7, linewidth=2, label='Meaningful Threshold (0.5)')
plt.axhline(y=0.6, color='gray', linestyle=':', alpha=0.7, linewidth=2, label='Strong Threshold (0.6)')

# Customize legend with colored driver names
legend = plt.legend(title='Environmental Driver', bbox_to_anchor=(1.05, 1), loc='upper left', 
                   fontsize=12, title_fontsize=13, frameon=True, framealpha=0.9)  # Increased fontsize

# Make legend text match bar colors
for text in legend.get_texts():
    driver_name = text.get_text()
    if driver_name in driver_colors:
        text.set_color(driver_colors[driver_name])
        text.set_fontweight('bold')

plt.grid(True, alpha=0.3, axis='y', linestyle='--')

# Add ecosystem average labels
for i, eco in enumerate(eco_order):
    eco_mean = eco_driver_means.loc[eco].mean()
    if eco_mean > 0:  # Only show average if there's data
        plt.text(i, eco_mean + 0.02, f'{eco_mean:.3f}', 
                ha='center', va='bottom', fontsize=12, fontweight='bold', color='darkred',  # Increased fontsize
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray'))

# Add value labels on top of each bar for better readability - INCREASED FONT SIZE
for i, eco in enumerate(eco_order):
    for j, driver in enumerate(eco_driver_means.columns):
        value = eco_driver_means.loc[eco, driver]
        if value > 0.01:  # Label values greater than 0.01 (to avoid labeling 0 values)
            # Calculate x position for each bar segment
            bar_width = 0.8 / len(eco_driver_means.columns)
            x_pos = i - 0.4 + (j + 0.5) * bar_width
            plt.text(x_pos, value + 0.005, f'{value:.2f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold',  # Increased from 8 to 9
                    color='black', rotation=0)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 3: TEMPORAL TRENDS ====================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))

# Calculate yearly statistics
yearly_stats = df.groupby('year').agg({
    'driver_to_agpp_strength': ['mean', 'std', 'count'],
    'driver_to_agpp_type': lambda x: (x == 'positive').mean() * 100
}).reset_index()

yearly_stats.columns = ['year', 'mean_strength', 'std_strength', 'n_analyses', 'percent_positive']

# Plot 3A: Causality strength trend
years = yearly_stats['year']
means = yearly_stats['mean_strength']
stds = yearly_stats['std_strength']

ax1.fill_between(years, means - stds, means + stds, alpha=0.2, color='steelblue', label='±1 SD')
ax1.plot(years, means, marker='o', linewidth=2.5, markersize=8, 
         color='darkblue', label='Mean Causality Strength')
ax1.set_title('Temporal Trends in Causal Relationships (2003-2019)', 
              fontsize=16, fontweight='bold', pad=20)
ax1.set_xlabel('Year', fontsize=12, fontweight='bold')
ax1.set_ylabel('Average Causality Strength', fontsize=12, fontweight='bold')
ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper left')
ax1.set_xticks(years)
ax1.set_xticklabels(years, rotation=45)

# Add year labels for notable events
notable_years = {
    2005: 'Extreme Precipitation\n(Farmland MAP: 0.845)',
    2006: 'Drought Conditions\n(Forest VPD: 0.795)',
    2012: 'Strong CO₂ Effect\n(Farmland pcyr: 0.795)',
    2015: 'High Light Sensitivity\n(Forest PAR: 0.784)'
}

for year, label in notable_years.items():
    if year in years.values:
        idx = list(years).index(year)
        ax1.annotate(label, xy=(year, means.iloc[idx]), 
                    xytext=(0, 30), textcoords='offset points',
                    arrowprops=dict(arrowstyle='->', color='gray'),
                    fontsize=9, ha='center')

# Plot 3B: Positive causality percentage
ax2.bar(years, yearly_stats['percent_positive'], 
        color=['green' if p > 80 else 'orange' if p > 70 else 'red' for p in yearly_stats['percent_positive']],
        alpha=0.7, edgecolor='black', linewidth=0.5)

ax2.set_title('Percentage of Positive Causality Relationships by Year', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Year', fontsize=12, fontweight='bold')
ax2.set_ylabel('% Positive Causality', fontsize=12, fontweight='bold')
ax2.axhline(y=50, color='r', linestyle='--', alpha=0.7, linewidth=1.5, label='50% Threshold')
ax2.axhline(y=80, color='green', linestyle=':', alpha=0.7, linewidth=1.5, label='80% High Positive')
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_xticks(years)
ax2.set_xticklabels(years, rotation=45)
ax2.legend(loc='upper right')

# Add value labels
for i, (year, pct) in enumerate(zip(years, yearly_stats['percent_positive'])):
    ax2.text(year, pct + 1, f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig3_Temporal_Trends.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig3_Temporal_Trends.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 4: HEATMAP - ECOSYSTEM × DRIVER ====================
plt.figure(figsize=(16, 10))

# Create pivot table
pivot_table = df.pivot_table(values='driver_to_agpp_strength', 
                             index='ecosystem', 
                             columns='driver', 
                             aggfunc='mean')

# Sort by driver hierarchy
driver_hierarchy = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index
pivot_table = pivot_table.reindex(columns=driver_hierarchy, fill_value=0)
pivot_table = pivot_table.reindex(eco_order)

# Create heatmap
sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='YlOrRd',
            cbar_kws={'label': 'Causality Strength', 'shrink': 0.8},
            linewidths=0.5, linecolor='gray')

plt.title('Causality Strength Matrix: Ecosystem × Driver Interactions', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Environmental Driver', fontsize=12, fontweight='bold')
plt.ylabel('Ecosystem Type', fontsize=12, fontweight='bold')

# Add grid lines
plt.axhline(y=0, color='black', linewidth=2)
plt.axhline(y=pivot_table.shape[0], color='black', linewidth=2)
plt.axvline(x=0, color='black', linewidth=2)
plt.axvline(x=pivot_table.shape[1], color='black', linewidth=2)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig4_Ecosystem_Driver_Matrix.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig4_Ecosystem_Driver_Matrix.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 5: CAUSALITY TYPE DISTRIBUTION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))  # Increased figure width

# Plot 5A: Overall distribution
type_counts = df['driver_to_agpp_type'].value_counts()
colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'dark': '#95a5a6', 'none': '#ecf0f1'}

wedges, texts, autotexts = ax1.pie(type_counts.values, 
                                   labels=type_counts.index,
                                   colors=[colors.get(t, '#3498db') for t in type_counts.index],
                                   autopct='%1.1f%%',
                                   startangle=90,
                                   explode=[0.05 if t == 'positive' else 0 for t in type_counts.index],
                                   shadow=True)

ax1.set_title('Overall Distribution of Causality Types', 
              fontsize=16, fontweight='bold', pad=20)

# Style the percentages - INCREASED FONT SIZES
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(12)  # Increased from 11 to 12

# INCREASE THE SIZE OF THE PIE CHART LABELS (positive, negative, dark, none)
for text in texts:
    text.set_fontsize(14)  # Increased from default
    text.set_fontweight('bold')

# Plot 5B: Type distribution by ecosystem
type_by_eco = pd.crosstab(df['ecosystem'], df['driver_to_agpp_type'], normalize='index') * 100
type_by_eco = type_by_eco.reindex(eco_order)
type_by_eco = type_by_eco[['positive', 'negative', 'dark', 'none']]

type_by_eco.plot(kind='bar', stacked=True, ax=ax2, 
                 color=[colors[t] for t in type_by_eco.columns],
                 edgecolor='black', linewidth=0.5)

ax2.set_title('Causality Type Distribution by Ecosystem', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Ecosystem Type', fontsize=14, fontweight='bold')  # Increased fontsize
ax2.set_ylabel('Percentage (%)', fontsize=14, fontweight='bold')  # Increased fontsize

# INCREASE LEGEND FONT SIZE
legend = ax2.legend(title='Causality Type', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12, title_fontsize=13)

# Set larger font for x and y tick labels
ax2.tick_params(axis='x', labelsize=12)  # Increased x-axis tick labels
ax2.tick_params(axis='y', labelsize=11)  # Increased y-axis tick labels

ax2.grid(True, alpha=0.3, axis='y')

# Add value labels with INCREASED FONT SIZE
for i, (idx, row) in enumerate(type_by_eco.iterrows()):
    cumulative = 0
    for col in type_by_eco.columns:
        if row[col] > 5:  # Only label segments > 5%
            ax2.text(i, cumulative + row[col]/2, f'{row[col]:.1f}%', 
                    ha='center', va='center', fontsize=10, fontweight='bold',  # Increased from 9 to 10
                    color='white' if col != 'none' else 'black')
        cumulative += row[col]

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 6: STRONGEST RELATIONSHIPS ====================
plt.figure(figsize=(16, 10))

# Get top 15 strongest relationships
top_n = 15
top_relationships = df.nlargest(top_n, 'driver_to_agpp_strength')[['ecosystem', 'year', 'driver', 'driver_to_agpp_strength', 'driver_to_agpp_type']]

# Create color mapping for causality types
type_colors = {'positive': 'green', 'negative': 'red', 'dark': 'gray', 'none': 'lightgray'}

# Create horizontal bar chart
y_pos = np.arange(len(top_relationships))
colors = [type_colors[t] for t in top_relationships['driver_to_agpp_type']]

bars = plt.barh(y_pos, top_relationships['driver_to_agpp_strength'], 
                color=colors, edgecolor='black', linewidth=0.5, alpha=0.8)

plt.yticks(y_pos, [f"{row['ecosystem']} {row['year']} {row['driver']}" 
                   for _, row in top_relationships.iterrows()])
plt.xlabel('Causality Strength', fontsize=12, fontweight='bold')
plt.title(f'Top {top_n} Strongest Driver→AGPP Relationships', 
          fontsize=16, fontweight='bold', pad=20)

# Add value labels
for bar, strength, ctype in zip(bars, top_relationships['driver_to_agpp_strength'], top_relationships['driver_to_agpp_type']):
    width = bar.get_width()
    plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
             f'{strength:.3f} ({ctype})', 
             va='center', fontsize=9, fontweight='bold')

plt.axvline(x=0.5, color='r', linestyle='--', alpha=0.7, linewidth=1.5)
plt.axvline(x=0.7, color='orange', linestyle=':', alpha=0.7, linewidth=1.5, label='Very Strong (>0.7)')
plt.grid(True, alpha=0.3, axis='x')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig6_Strongest_Relationships.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig6_Strongest_Relationships.pdf'), bbox_inches='tight')
plt.show()

# ==================== FIGURE 7: METHOD VALIDATION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Plot 7A: Success rate by ecosystem
success_stats = df.groupby('ecosystem').agg({
    'driver_to_agpp_strength': ['count', 'mean', 'std'],
    'driver_to_agpp_type': lambda x: (x != 'none').mean() * 100
}).round(2)

success_stats.columns = ['n_analyses', 'mean_strength', 'std_strength', 'success_rate']

# Create bar plot with twin axis
ax1_twin = ax1.twinx()
width = 0.35
x = np.arange(len(eco_order))

bars1 = ax1.bar(x - width/2, success_stats.loc[eco_order, 'n_analyses'], 
                width, label='Number of Analyses', color='steelblue', alpha=0.7)
bars2 = ax1_twin.bar(x + width/2, success_stats.loc[eco_order, 'success_rate'], 
                     width, label='Success Rate (%)', color='orange', alpha=0.7)

ax1.set_xlabel('Ecosystem', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Analyses', fontsize=12, fontweight='bold', color='steelblue')
ax1_twin.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold', color='orange')
ax1.set_xticks(x)
ax1.set_xticklabels(eco_order, rotation=0)
ax1.set_title('Analysis Success Rates by Ecosystem', fontsize=14, fontweight='bold')

# Combine legends
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

# Plot 7B: Strength vs variability
ax2.scatter(success_stats['mean_strength'], success_stats['std_strength'], 
            s=success_stats['n_analyses']*5, alpha=0.6, 
            c=[plt.cm.Set1(i) for i in range(len(eco_order))], edgecolors='black')

# Add ecosystem labels
for eco, row in success_stats.iterrows():
    ax2.annotate(eco, xy=(row['mean_strength'], row['std_strength']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=10, fontweight='bold')

ax2.set_xlabel('Mean Causality Strength', fontsize=12, fontweight='bold')
ax2.set_ylabel('Standard Deviation', fontsize=12, fontweight='bold')
ax2.set_title('Strength vs Variability Across Ecosystems', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig7_Method_Validation.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig7_Method_Validation.pdf'), bbox_inches='tight')
plt.show()

# ==================== CREATE SUMMARY STATISTICS TABLE ====================
print("\n" + "="*60)
print("GENERATING SUMMARY STATISTICS")
print("="*60)

# Create summary DataFrame
summary_stats = df.groupby(['ecosystem', 'driver']).agg({
    'driver_to_agpp_strength': ['mean', 'std', 'count'],
    'driver_to_agpp_type': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
}).round(3)

summary_stats.columns = ['mean_strength', 'std_strength', 'n_analyses', 'dominant_type']

# Save to CSV
summary_path = os.path.join(output_dir, 'summary_statistics.csv')
summary_stats.to_csv(summary_path)
print(f"Summary statistics saved to: {summary_path}")

# Print overall statistics
print(f"\nOverall Statistics:")
print(f"Total analyses: {len(df)}")
print(f"Average causality strength: {df['driver_to_agpp_strength'].mean():.3f} ± {df['driver_to_agpp_strength'].std():.3f}")
print(f"Minimum strength: {df['driver_to_agpp_strength'].min():.3f}")
print(f"Maximum strength: {df['driver_to_agpp_strength'].max():.3f}")

print(f"\nCausality Type Distribution:")
for ctype, count in df['driver_to_agpp_type'].value_counts().items():
    percentage = count / len(df) * 100
    print(f"  {ctype:8}: {count:4} analyses ({percentage:.1f}%)")

print(f"\nVisualizations saved to: {output_dir}")
print("Files created:")
for f in os.listdir(output_dir):
    if f.endswith(('.png', '.pdf', '.csv')):
        print(f"  - {f}")


# In[4]:


# ==================== FIGURE 2: ECOSYSTEM COMPARISON ====================
plt.figure(figsize=(16, 12))  # Increased height for better vertical resolution
eco_order = df.groupby('ecosystem')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

print(f"\nEcosystem order (capitalized): {list(eco_order)}")

# Create grouped bar plot
eco_driver_means = df.groupby(['ecosystem', 'driver'])['driver_to_agpp_strength'].mean().unstack()

# Sort drivers within each ecosystem based on overall driver order
driver_hierarchy = df.groupby('driver')['driver_to_agpp_strength'].mean().sort_values(ascending=False).index

# Reindex to ensure all ecosystems have all drivers in the same order
all_drivers = list(driver_hierarchy)
eco_driver_means = eco_driver_means.reindex(columns=all_drivers).fillna(0)

# Use matplotlib's tab20c palette for maximum distinction
driver_colors = {
    'PAR': '#1f77b4',      # Blue
    'pcyr': '#ff7f0e',     # Orange
    'LAI': '#2ca02c',      # Green
    'PET': '#d62728',      # Red
    'MAP': '#9467bd',      # Purple
    'VPD': '#8c564b',      # Brown
    'MAT': '#e377c2',      # Pink
    'SM': '#7f7f7f',       # Gray
    'STN': '#bcbd22',      # Olive
    'MLAI': '#17becf',     # Cyan
    'SOC': '#aec7e8'       # Light Blue
}

# Create a list of colors in the same order as the columns
color_list = [driver_colors.get(driver, '#cccccc') for driver in eco_driver_means.columns]

# Plot with custom colors
ax = eco_driver_means.loc[eco_order].plot(kind='bar', width=0.8, 
                                          color=color_list, edgecolor='black', 
                                          linewidth=0.5, alpha=0.9)

plt.title('Ecosystem-Specific Driver Importance Patterns\nRevealing Distinct Causal Structures Across Farmland, Grassland, Forest, and Wetland Ecosystems', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Ecosystem Type', fontsize=14, fontweight='bold')
plt.ylabel('Average Causality Strength (0-1 Scale)', fontsize=14, fontweight='bold')  # Clarified scale
plt.xticks(rotation=0, fontsize=12)
plt.yticks(fontsize=11)

# ========== ENHANCED THRESHOLD VISUALIZATION ==========
# Add shaded regions to emphasize threshold zones
plt.axhspan(0, 0.5, alpha=0.08, color='red', zorder=0, label='No meaningful causality (<0.5)')
plt.axhspan(0.5, 0.6, alpha=0.08, color='orange', zorder=0, label='Meaningful causality (0.5-0.6)')
plt.axhspan(0.6, 1.0, alpha=0.08, color='green', zorder=0, label='Strong causality (>0.6)')

# Add prominent threshold lines
plt.axhline(y=0.5, color='darkred', linestyle='--', alpha=0.9, linewidth=3, zorder=1)
plt.axhline(y=0.6, color='darkgreen', linestyle=':', alpha=0.9, linewidth=3, zorder=1)

# Add threshold annotations
plt.text(-0.7, 0.25, 'NO CAUSALITY', fontsize=10, fontweight='bold', 
         color='darkred', alpha=0.8, ha='center', 
         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='darkred'))
plt.text(-0.7, 0.55, 'MEANINGFUL', fontsize=10, fontweight='bold', 
         color='darkorange', alpha=0.8, ha='center',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='darkorange'))
plt.text(-0.7, 0.8, 'STRONG', fontsize=10, fontweight='bold', 
         color='darkgreen', alpha=0.8, ha='center',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='darkgreen'))

# ========== LEGEND AND VALUE LABELS ==========
# Customize legend with colored driver names
legend = plt.legend(title='Environmental Driver', bbox_to_anchor=(1.05, 1), loc='upper left', 
                   fontsize=12, title_fontsize=13, frameon=True, framealpha=0.9)

# Make legend text match bar colors
for text in legend.get_texts():
    driver_name = text.get_text()
    if driver_name in driver_colors:
        text.set_color(driver_colors[driver_name])
        text.set_fontweight('bold')

plt.grid(True, alpha=0.3, axis='y', linestyle='--', zorder=0)

# Add ecosystem average labels with enhanced visibility
for i, eco in enumerate(eco_order):
    eco_mean = eco_driver_means.loc[eco].mean()
    if eco_mean > 0:  # Only show average if there's data
        plt.text(i, eco_mean + 0.02, f'{eco_mean:.3f}', 
                ha='center', va='bottom', fontsize=12, fontweight='bold', color='darkred',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9, 
                         edgecolor='darkred', linewidth=1.5))

# Add value labels on top of each bar with increased font size
for i, eco in enumerate(eco_order):
    for j, driver in enumerate(eco_driver_means.columns):
        value = eco_driver_means.loc[eco, driver]
        if value > 0.01:  # Label values greater than 0.01 (to avoid labeling 0 values)
            # Calculate x position for each bar segment
            bar_width = 0.8 / len(eco_driver_means.columns)
            x_pos = i - 0.4 + (j + 0.5) * bar_width
            
            # Choose text color based on background brightness
            text_color = 'white' if value > 0.5 else 'black'
            
            plt.text(x_pos, value + 0.005, f'{value:.2f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold',
                    color=text_color, rotation=0,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7, 
                             edgecolor='gray', linewidth=0.5))

# ========== ADD INSET FOR DETAILED VIEW ==========
# Create an inset axes to show detailed view of the meaningful range
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Define inset position and size
inset_ax = inset_axes(ax, width="40%", height="30%", loc='upper right',
                      bbox_to_anchor=(0.12, 0.12, 0.85, 0.85),
                      bbox_transform=ax.transAxes)

# Plot the same data but zoomed to the meaningful range (0.4-0.8)
for j, driver in enumerate(eco_driver_means.columns):
    values = [eco_driver_means.loc[eco, driver] for eco in eco_order]
    x_positions = np.arange(len(eco_order))
    inset_ax.bar(x_positions + (j - len(eco_driver_means.columns)/2) * 0.15, 
                values, width=0.13, color=driver_colors.get(driver, '#cccccc'),
                edgecolor='black', linewidth=0.3, alpha=0.8)

inset_ax.set_ylim(0.4, 0.8)  # Zoom to the most informative range
inset_ax.set_xticks(range(len(eco_order)))
inset_ax.set_xticklabels([eco[:3] for eco in eco_order], fontsize=9)  # Abbreviated names
inset_ax.set_ylabel('Strength', fontsize=9)
inset_ax.set_title('Detailed View (0.4-0.8 range)', fontsize=10, fontweight='bold')
inset_ax.axhline(y=0.5, color='darkred', linestyle='--', alpha=0.7, linewidth=1.5)
inset_ax.axhline(y=0.6, color='darkgreen', linestyle=':', alpha=0.7, linewidth=1.5)
inset_ax.grid(True, alpha=0.2)

# Add annotation explaining the inset
plt.text(0.98, 0.28, 'Inset shows detailed view\nof the most relevant range',
         transform=ax.transAxes, fontsize=9, ha='right', va='bottom',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray'))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison_Enhanced.png'), 
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig2_Ecosystem_Comparison_Enhanced.pdf'), 
            bbox_inches='tight')
plt.show()


# In[5]:


# SIMPLIFIED TEST VERSION
fig, ax = plt.subplots(figsize=(12, 8))

# Basic bar plot
eco_driver_means.loc[eco_order].plot(kind='bar', ax=ax, width=0.8)

ax.set_title('Ecosystem-Specific Driver Importance Patterns', fontsize=14)
ax.set_xlabel('Ecosystem Type', fontsize=12)
ax.set_ylabel('Causality Strength', fontsize=12)
ax.axhline(y=0.5, color='red', linestyle='--', label='Threshold (0.5)')

plt.legend()
plt.tight_layout()
plt.show()
print("Simplified test plot should appear above")


# In[3]:


# ==================== FIGURE 5: CAUSALITY TYPE DISTRIBUTION ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))  # Increased figure width

# Plot 5A: Overall distribution
type_counts = df['driver_to_agpp_type'].value_counts()
colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'dark': '#95a5a6', 'none': '#ecf0f1'}

# REMOVED shadow=True parameter
wedges, texts, autotexts = ax1.pie(type_counts.values, 
                                   labels=type_counts.index,
                                   colors=[colors.get(t, '#3498db') for t in type_counts.index],
                                   autopct='%1.1f%%',
                                   startangle=90,
                                   explode=[0.05 if t == 'positive' else 0 for t in type_counts.index])  # Removed shadow=True

ax1.set_title('Overall Distribution of Causality Types', 
              fontsize=16, fontweight='bold', pad=20)

# Style the percentages - INCREASED FONT SIZES
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(12)  # Increased from 11 to 12

# INCREASE THE SIZE OF THE PIE CHART LABELS (positive, negative, dark, none)
for text in texts:
    text.set_fontsize(14)  # Increased from default
    text.set_fontweight('bold')

# Plot 5B: Type distribution by ecosystem
type_by_eco = pd.crosstab(df['ecosystem'], df['driver_to_agpp_type'], normalize='index') * 100
type_by_eco = type_by_eco.reindex(eco_order)
type_by_eco = type_by_eco[['positive', 'negative', 'dark', 'none']]

type_by_eco.plot(kind='bar', stacked=True, ax=ax2, 
                 color=[colors[t] for t in type_by_eco.columns],
                 edgecolor='black', linewidth=0.5)

ax2.set_title('Causality Type Distribution by Ecosystem', 
              fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Ecosystem Type', fontsize=14, fontweight='bold')  # Increased fontsize
ax2.set_ylabel('Percentage (%)', fontsize=14, fontweight='bold')  # Increased fontsize

# INCREASE LEGEND FONT SIZE
legend = ax2.legend(title='Causality Type', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12, title_fontsize=13)

# Set larger font for x and y tick labels
ax2.tick_params(axis='x', labelsize=12)  # Increased x-axis tick labels
ax2.tick_params(axis='y', labelsize=11)  # Increased y-axis tick labels

ax2.grid(True, alpha=0.3, axis='y')

# Add value labels with INCREASED FONT SIZE
for i, (idx, row) in enumerate(type_by_eco.iterrows()):
    cumulative = 0
    for col in type_by_eco.columns:
        if row[col] > 5:  # Only label segments > 5%
            ax2.text(i, cumulative + row[col]/2, f'{row[col]:.1f}%', 
                    ha='center', va='center', fontsize=10, fontweight='bold',  # Increased from 9 to 10
                    color='white' if col != 'none' else 'black')
        cumulative += row[col]

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'Fig5_Causality_Types.pdf'), bbox_inches='tight')
plt.show()


# In[ ]:




