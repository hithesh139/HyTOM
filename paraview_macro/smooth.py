from paraview.simple import *

# ================================================================
# CONFIGURATION BLOCK
# ================================================================
# Common field names in HyTOM/Topology Optimization
POSSIBLE_FIELDS = ["Density", "rho", "vol_frac", "density"]

# Threshold parameters
THRESHOLD_MIN = 0.1
THRESHOLD_MAX = 1.0

# Smoothing parameters
SMOOTH_METHOD = "WindowedSinc" # Options: "WindowedSinc" (No shrinking) or "Laplacian" (Fast)
SMOOTH_ITERATIONS = 400
PASS_BAND = 0.1 # For WindowedSinc (lower = smoother, typically 0.1-0.001)

# Visuals
COLOR_BY_DENSITY = True
SHOW_NORMALS = True      # Smooth Phong shading (Generate Surface Normals)
AUTO_RENDER = True
# ================================================================

# 1. SETUP: Get active source
active_source = GetActiveSource()
if not active_source:
    raise RuntimeError("Please select a source (PVD or VTU) in the Pipeline Browser.")

# 2. FIELD DETECTION
# Try to find a density-like field in the available cell data
cell_data = active_source.CellData
scalar_to_use = None

for field_name in POSSIBLE_FIELDS:
    if cell_data.GetArray(field_name):
        scalar_to_use = field_name
        break

if not scalar_to_use:
    # Fallback: Just use the first available cell scalar if possible
    available_arrays = [cell_data.GetArrayName(i) for i in range(cell_data.GetNumberOfArrays())]
    if available_arrays:
        scalar_to_use = available_arrays[0]
        print(f"Warning: Density field not found. Using first available field: {scalar_to_use}")
    else:
        raise RuntimeError("No cell-data scalars found in the active source.")

print(f"Applying smoothing pipeline using field: {scalar_to_use}")

# 3. APPLY FILTERS
# --- Threshold ---
threshold = Threshold(registrationName='Threshold_Auto', Input=active_source)
threshold.Scalars = ['CELLS', scalar_to_use]
threshold.LowerThreshold = THRESHOLD_MIN
threshold.UpperThreshold = THRESHOLD_MAX

# --- Extract Surface ---
extractSurface = ExtractSurface(registrationName='Surface_Auto', Input=threshold)

# --- Smooth ---
if SMOOTH_METHOD == "WindowedSinc":
    # Windowed Sinc is often preferred for preserving volume
    smooth = WindowedSincPolyDataFilter(registrationName='Smooth_Auto', Input=extractSurface)
    smooth.NumberofIterations = SMOOTH_ITERATIONS
    smooth.PassBand = PASS_BAND
else:
    # Default Laplacian Smoothing
    smooth = Smooth(registrationName='Smooth_Auto', Input=extractSurface)
    smooth.NumberofIterations = SMOOTH_ITERATIONS

# --- Normals (for smooth shading) ---
final_output = smooth
if SHOW_NORMALS:
    final_output = GenerateSurfaceNormals(registrationName='Normals_Auto', Input=smooth)
    final_output.FeatureAngle = 60

# 4. VISUALIZATION UPDATES
renderView1 = GetActiveViewOrCreate('RenderView')

# Hide all intermediate steps
Hide(active_source, renderView1)
Hide(threshold, renderView1)
Hide(extractSurface, renderView1)
Hide(smooth, renderView1)

# Show final result
display = Show(final_output, renderView1)
display.Representation = 'Surface'

if COLOR_BY_DENSITY:
    ColorBy(display, ('CELLS', scalar_to_use))
    # Update color transfer function
    display.RescaleTransferFunctionToDataRange(True, False)
    display.SetScalarBarVisibility(renderView1, True)

# Refine display properties for "Publication Look"
display.Specular = 0.2
display.SpecularPower = 10
display.Ambient = 0.1

if AUTO_RENDER:
    Render()
    print("Done: Pipeline applied and view updated.")