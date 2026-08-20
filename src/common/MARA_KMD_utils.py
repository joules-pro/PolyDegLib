import numpy as np
import pandas as pd
from typing import Optional

def MARA_analysis(features_df, monomer_mass, mass_tolerance, min_backbone_number, polymer_name=None, mz_col_name='row m/z'):
    """Generate mass remainders from monomer masses for simple homopolymers.

    Args:
        features_df (pd.DataFrame): Input features dataframe. Must contain a column with m/z values.
        monomer_mass (float): Mass of the monomer.
        mass_tolerance (float): Tolerance for grouping.
        min_backbone_number (int): Minimum number of unique backbones per group.
        polymer_name (str, optional): Name of the polymer. If provided, will be added to the column names in the output.
        mz_col_name (str, optional): Name of the column with mz values in the input dataframe. Default is 'row m/z'.

    Returns:
        pd.DataFrame: Modified dataframe with mass remainder information.
    """

    # Validate inputs
    if mass_tolerance > 0.025:
        print("Warning: mass_tolerance > 0.025 Da may group unrelated species")

    # Copy the features dataframe to avoid modifying the original
    features_df = features_df.copy()
    # Divide the mz_col_name column by the monomer mass, put the integer part in a new column called "n_monomers" and the remainder in a new column called "mass remainder"
    features_df['n_monomers'] = (features_df[mz_col_name] / monomer_mass).astype(int)
    features_df['mass_remainder'] = np.round(features_df[mz_col_name] - (features_df['n_monomers'] * monomer_mass), 5)

    # Sort the dataframe by the "mass remainder" column
    features_df = features_df.sort_values(by='mass_remainder').reset_index(drop=True)

    # Go through the dataframe and group the rows by the "mass remainder" column, using the mass_tolerance to group them
    groups = []
    current_group, current_center = [], None
    for idx, row in features_df.iterrows():
        remainder = row['mass_remainder']
        if current_group and abs(remainder - current_center) > mass_tolerance:
            groups.append({'Group ID': len(groups)+1, 'Group Members': current_group})
            current_group = []
        current_group.append(row)
        current_center = remainder
    if current_group:
        groups.append({'Group ID': len(groups)+1, 'Group Members': current_group})
    # only keep groups above the minimum backbone number
    filtered_groups = [
        g for g in groups 
        if len(set(m['n_monomers'] for m in g['Group Members'])) >= min_backbone_number
    ]
    # Create mapping for group IDs
    group_map = {}
    for group in filtered_groups:
        for member in group['Group Members']:
            key = (member.name, member['mass_remainder'], member['n_monomers'])
            group_map[key] = group['Group ID']
    # Update features dataframe with the groups IDs only
    modified_df = features_df.copy()
    modified_df['mass_rem_group_id'] = ''
    for idx in modified_df.index:
        key = (idx, modified_df.at[idx, 'mass_remainder'], modified_df.at[idx, 'n_monomers'])
        if key in group_map:
            modified_df.at[idx, 'mass_rem_group_id'] = str(group_map[key])
        else:
            modified_df.at[idx, 'mass_rem_group_id'] = np.nan
    # if polymer_name is provided, rename the columns to include the polymer name
    if polymer_name:
        modified_df = modified_df.rename(columns={
            'mass_rem_group_id': f'{polymer_name}_mass_rem_group_id',
            'mass_remainder': f'{polymer_name}_mass_remainder',
            'n_monomers': f'{polymer_name}_n_monomers'
        })
    return modified_df

def KMD_analysis(features_df: pd.DataFrame, monomer_mass: float, mass_tolerance: float, 
                 min_series_length: int, polymer_name: Optional[str] = None, mz_col_name = 'row m/z') -> pd.DataFrame:
    """Perform standard Kendrick Mass Defect (KMD) analysis for polymer homologue detection.

    Args:
        features_df (pd.DataFrame): Input features table. Must contain a column with m/z values.
        monomer_mass (float): Exact IUPAC mass of monomer/repeat unit (e.g., 14.01565 for CH2).
        mass_tolerance (float): KMD tolerance for grouping (recommended: 0.001-0.005 Da).
        min_series_length (int): Minimum peaks per series.
        polymer_name (str, optional): Prefix for output columns.
        mz_col_name (str, optional): Name of the column with mz values in the input dataframe. Default is 'row m/z'.

    Returns:
        pd.DataFrame: Input + 'kmd', 'kmd_group_id' columns (renamed if polymer_name given).
    """
    # Validate inputs
    if mass_tolerance > 0.025:
        print("Warning: mass_tolerance > 0.025 Da may group unrelated species")
    
    exact_mass_monomer = monomer_mass
    nominal_mass_monomer = np.round(exact_mass_monomer)
    
    df = features_df.copy()
    
    # Standard KMD calculation
    kendrick_mass = df[mz_col_name] * (nominal_mass_monomer / exact_mass_monomer)
    df['kmd'] = np.round(kendrick_mass) - kendrick_mass
    
    # tolerance grouping and series filtering
    df['kmd_bin'] = np.round(df['kmd'] / mass_tolerance) * mass_tolerance
    series_groups = df.groupby('kmd_bin').filter(lambda x: len(x) >= min_series_length)
    
    # Assign group IDs
    group_mapping = {}
    group_id = 1
    for kmd_bin, group in series_groups.groupby('kmd_bin'):
        group_mapping.update(dict(zip(group.index, [group_id] * len(group))))
        group_id += 1
    
    df['kmd_group_id'] = df.index.map(group_mapping).fillna(np.nan).astype('Int64')
    
        # Cleanup temp column
    if 'kmd_bin' in df.columns:
        df = df.drop(columns=['kmd_bin'])

    # Rename columns if polymer_name provided
    if polymer_name:
        df = df.rename(columns={
            'kmd': f'{polymer_name}_kmd',
            'kmd_group_id': f'{polymer_name}_kmd_group_id'})
      
    return df
