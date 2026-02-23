"""
1D Longwave Upwelling Radiative Transfer Model

Use the Schwarzschild eq for radiative transfer and apply layer by layer
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Physical Constants
BOLTZMANN_CONST = 5.670374419e-8 # W / m2 K4
M_WV = 0.01802 # kg / mol, molar mass of water vapor
R_GAS = 8.3154 # J/ mol K, ideal gas const

# Model parameters
ABSORPTION_COEFF = 0.1 #m2/kg
SURFACE_EMISSIVITY = 0.95

def load_data(filepath="./data/temp_flux_profile_data.csv"):
    df = pd.read_csv(filepath)

    # Clean data so one row per timestamp/layer
    df = (
        df.groupby(['datetime', 'altitude_km'], as_index=False)
        .first()
        .sort_values('altitude_km')
        .reset_index(drop=True)
    )

    # Rename cols and scale to necessary units
    df = df.rename(columns={
        'altitude_km': 'alt_km',
        'radiosonde_temp_c': 'T_air_C',
        'radiosonde_dewpoint_c': 'T_dew_C',
        'device4_ir_object_c': 'T_ir_C'
    })

    df['alt_m'] = df['alt_km'] * 1e3
    df['T_air_K'] = df['T_air_C'] + 273.15
    df['T_dew_K'] = df['T_dew_C'] + 273.15
    df['T_ir_K']  = df['T_ir_C']  + 273.15

    # Drop the few na rows
    df = df.dropna(subset=['T_air_C', 'T_dew_C'])

    return df

def compute_water_vapor_density(T_air_K, T_dew_C):
    """
    Use saturation vapor pressure at dewpoint temp
    """

    # Compute saturation vapor pressure using Buck equation
    water_vapor_pressure = 611.21 * np.exp((18.678 - (T_dew_C / 234.5)) * (T_dew_C / (257.14 + T_dew_C)))

    # Apply ideal gas law to convert pressure -> density
    water_vapor_density = (water_vapor_pressure * M_WV) / (R_GAS * T_air_K) # kg/m3

    return water_vapor_density

def compute_upwelling_profile(df, surface_flux, absorption_coeff=ABSORPTION_COEFF):
    """
    Apply Schwarzschild equation at each layer of atmosphere
    """

    # Compute water vapor density at each level
    df["water_vapor_density"] = compute_water_vapor_density(df["T_air_K"].values, df["T_dew_C"].values)

    # Initialize flux array
    F_up = np.zeros(len(df))

    # Apply surface boundary condition
    F_up[0] = surface_flux

    # Compute layer by layer, bottom to top
    for i in range(len(df) - 1):
        # Compute thickness of layer
        thickness = df['alt_m'].iloc[i+1] - df['alt_m'].iloc[i]

        # Average across top/bottom of layer for mean
        T_layer = (df["T_air_K"].iloc[i+1] + df["T_air_K"].iloc[i]) / 2
        water_vapor_density_layer = (df["water_vapor_density"].iloc[i+1] + df["water_vapor_density"].iloc[i]) / 2

        # Compute optical depth of the layer
        # optical_depth = absorption_coeff * water_vapor_density * thickness
        optical_depth = absorption_coeff * water_vapor_density_layer * thickness

        # Compute thermal emission of the layer
        emission_layer = BOLTZMANN_CONST * T_layer**4

        # Schwarzschild equation
        transmittance = np.exp(-optical_depth)
        emissivity = 1.0 - transmittance

        F_up[i+1] = F_up[i] * transmittance + emission_layer * emissivity

    df["F_up_modeled"] = F_up

    return df

def convert_to_flux(T_ir_K):
    """
    Convert thermopile from blackbody temp T_ir to flux for comparison against model

    F_ir = BOLTXMANN_CONST * T_ir^4
    """

    return BOLTZMANN_CONST * T_ir_K**4

def near_surface_initial_condition(T_surface_K, surface_emissivity=SURFACE_EMISSIVITY):
    """
    Estimate surface flux (initial condition)
    """

    return surface_emissivity * BOLTZMANN_CONST * T_surface_K**4

def run_sensitivity_analysis(df, surface_flux, absorption_coeffs):
    """
    Run sensitivity analysis to find ideal absorption coeff
    """
    results = {}
    for k in absorption_coeffs:
        df_copy = df.copy()
        df_copy = compute_upwelling_profile(df_copy, surface_flux, absorption_coeff=k)

        valid = df_copy["F_up_measured"].notna()
        rmse = np.sqrt(np.mean((df_copy.loc[valid, 'F_up_modeled'] - df_copy.loc[valid, 'F_up_measured'])**2))

        results[k] = {
            "data": df_copy,
            "rmse": rmse
        }

        # Extract best coeff
        best_coeff = min(results, key=lambda k: results[k]['rmse'])
    
    return results, best_coeff

def plot_sensitivity_analysis(results, best_kappa):
    """
    Two-panel figure:
        Left:  Upwelling flux profiles for each kappa, colored by value,
               with measured thermopile and best-fit kappa highlighted
        Right: RMSE vs kappa — the calibration curve
    """
    kappas = sorted(results.keys())
    rmses  = [results[k]['rmse'] for k in kappas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Sensitivity Analysis — Absorption Coefficient κ", fontsize=13, fontweight='bold')

    # --- Colormap: low kappa = light blue, high kappa = dark blue ---
    cmap   = plt.cm.Blues
    norm   = plt.Normalize(vmin=min(kappas), vmax=max(kappas))
    sm     = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

    # ----------------------------------------------------------------
    # Panel 1: Flux profiles
    # ----------------------------------------------------------------
    for k in kappas:
        df_k   = results[k]['data']
        alt_km = df_k['alt_km']

        is_best   = np.isclose(k, best_kappa)
        linewidth = 2.5 if is_best else 0.8
        zorder    = 5   if is_best else 2
        alpha     = 1.0 if is_best else 0.5

        ax1.plot(df_k['F_up_modeled'], alt_km,
                 color=cmap(norm(k)), linewidth=linewidth,
                 alpha=alpha, zorder=zorder,
                 label=f'κ={k:.2f} (best)' if is_best else None)

    # Thermopile measurements
    df_any = results[kappas[0]]['data']
    valid  = df_any['F_up_measured'].notna()
    ax1.scatter(df_any.loc[valid, 'F_up_measured'],
                df_any.loc[valid, 'alt_km'],
                color='crimson', s=8, zorder=6, label='Thermopile (measured)')

    fig.colorbar(sm, ax=ax1, label='κ  [m² kg⁻¹]', pad=0.02)
    ax1.set_xlabel('Upwelling LW Flux  [W m⁻²]', fontsize=11)
    ax1.set_ylabel('Altitude  [km]', fontsize=11)
    ax1.set_title('Flux Profiles by κ', fontsize=11)
    ax1.legend(fontsize=9, loc='upper right')
    ax1.grid(True, alpha=0.3)

    # ----------------------------------------------------------------
    # Panel 2: RMSE vs kappa (the calibration curve)
    # ----------------------------------------------------------------
    ax2.plot(kappas, rmses, color='steelblue', linewidth=2, zorder=2)
    ax2.scatter(kappas, rmses, color='steelblue', s=20, zorder=3)

    # Highlight best kappa
    best_rmse = results[best_kappa]['rmse']
    ax2.scatter(best_kappa, best_rmse, color='crimson', s=80, zorder=5,
                label=f'Best κ = {best_kappa:.3f}\nRMSE = {best_rmse:.2f} W/m²')
    ax2.axvline(best_kappa, color='crimson', linestyle='--', alpha=0.5)

    ax2.set_xlabel('κ  [m² kg⁻¹]', fontsize=11)
    ax2.set_ylabel('RMSE  [W m⁻²]', fontsize=11)
    ax2.set_title('RMSE vs Absorption Coefficient', fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('./figures/sensitivity_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    #print("Saved: sensitivity_analysis.png")

def plot_results(df, absorption_coeff=ABSORPTION_COEFF):
    """
    Generate a multi-panel figure:
        Left:   Upwelling flux profile — model vs. thermopile measurement
        Center: Input temperature and dewpoint profiles
        Right:  Water vapor density profile
    """
    fig = plt.figure(figsize=(16, 8))
    fig.suptitle("1D Longwave Upwelling Radiative Transfer — Balloon Profile",
                 fontsize=14, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    alt_km = df['alt_km']

    # --- Panel 1: Upwelling flux profiles ---
    # Primary model output
    ax1.plot(df['F_up_modeled'], alt_km,
             color='steelblue', linewidth=2.5, label=f'Model (κ={round(absorption_coeff, 1)})', zorder=5)

    # Thermopile measurement (if available)
    if 'T_ir_K' in df.columns and df['T_ir_K'].notna().any():
        F_ir = df['F_up_measured']
        ax1.plot(F_ir, alt_km,
                 color='crimson', linewidth=2, linestyle='-',
                 label='Thermopile (measured)', zorder=6)

    ax1.set_xlabel('Upwelling LW Flux  [W m⁻²]', fontsize=11)
    ax1.set_ylabel('Altitude  [km]', fontsize=11)
    ax1.set_title('Upwelling Flux Profile', fontsize=11)
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(True, alpha=0.3)

    # --- Panel 2: Temperature and dewpoint profiles ---
    ax2.plot(df['T_air_C'], alt_km, color='darkorange', linewidth=2, label='Air Temp')
    ax2.plot(df['T_dew_C'], alt_km, color='teal',       linewidth=2, label='Dewpoint')
    ax2.set_xlabel('Temperature  [°C]', fontsize=11)
    ax2.set_title('Temperature Profile', fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_yticklabels([])

    # --- Panel 3: Water vapor density profile ---
    ax3.plot(df['water_vapor_density'] * 1000, alt_km, color='purple', linewidth=2)
    ax3.set_xlabel('Water Vapor Density  [g m⁻³]', fontsize=11)
    ax3.set_title('Water Vapor Profile', fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_yticklabels([])

    plt.savefig('./figures/radiative_transfer_results.png',dpi=150, bbox_inches='tight')
    plt.show()
    #print("Figure saved.")



## MAIN BODY ##
df = load_data()

# Convert T_ir to flux
df["F_up_measured"] = convert_to_flux(df["T_ir_K"])

# Set initial condition - use first flux observation
# In practice, suppose we took a surface flux measurement
# If this was not the case, can be estimated using near_surface_initial_condition
surface_flux = df["F_up_measured"].iloc[0]

# Calibrate absorption coefficient
absorption_coeffs = np.linspace(0.1, 1.0, 10)
absorption_results, best_absorption_coeff = run_sensitivity_analysis(df, surface_flux=surface_flux, absorption_coeffs=absorption_coeffs)

# Plot sensitivity results
plot_sensitivity_analysis(absorption_results, best_kappa=best_absorption_coeff)


# Model
df = compute_upwelling_profile(df, surface_flux=surface_flux, absorption_coeff=best_absorption_coeff)

# Plot results
plot_results(df, absorption_coeff=best_absorption_coeff)





    








