import numpy as np
import pandas as pd

def create_features(df):
    df = df.copy()
    df['power_to_weight'] = df['ep (KW)'] / df['m (kg)']
    df['displacement_per_kg'] = df['ec (cm3)'] / df['m (kg)']
    df['power_to_capacity'] = df['ep (KW)'] / df['ec (cm3)']
    df['mass_energy_interaction'] = df['m (kg)'] * df['ep (KW)']
    df['emissions_per_cc'] = df['Ewltp (g/km)'] / df['ec (cm3)']
    df['log_Erwltp'] = np.log1p(df['Ewltp (g/km)'])
    df['is_electric'] = (df['Ft'] == 'electric').astype(int)
    df['is_hybrid'] = df['Ft'].isin(['petrol/electric']).astype(int)
    return df