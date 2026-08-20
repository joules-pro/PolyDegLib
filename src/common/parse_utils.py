"""Parsing/export helpers for the PolyDegLib structures CSV and its predicted spectra."""

import ast
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd

import ms_pred.common as ms_common

from .misc_utils import get_pred_precursor_mass


def parse_list_like(value) -> List[str]:
    """Parse a stringified list column (e.g. "['PS']") into a list of strings.

    Args:
        value: Raw cell value — a list/tuple/set, a stringified list, a plain
            string, or None.

    Returns:
        List[str]: Parsed list of string items.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return []
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return [text]
        if isinstance(parsed, (list, tuple, set)):
            return [str(item) for item in parsed]
        return [str(parsed)]
    return [str(value)]


def mgf_entries_for_ikey_to_spec(
    df: pd.DataFrame,
    ikey_to_spec: Dict[str, Tuple[str, "ms_common.CompositeMassSpec"]],
    collision_energies: List[float],
    smiles_col: str,
    polymer_types_col: str,
    nce: bool = False,
) -> Tuple[List[Tuple[dict, np.ndarray]], int]:
    """Build (meta, spec_ar) MGF entries for every (row, collision energy) pair.

    `collision_energies` are absolute eV values used to key each CompositeMassSpec, unless
    `nce` is set, in which case they are treated as normalized collision energies (NCE) and
    converted to eV per-row using that row's own precursor mass before the lookup.

    Args:
        df (pd.DataFrame): Structures table, must contain `smiles_col` and `polymer_types_col`.
        ikey_to_spec (Dict[str, Tuple[str, ms_common.CompositeMassSpec]]): Mapping inchikey ->
            (smiles, CompositeMassSpec).
        collision_energies (List[float]): Collision energies to pull from each
            CompositeMassSpec (absolute eV, or NCE when `nce` is True).
        smiles_col (str): Column in `df` holding the product SMILES.
        polymer_types_col (str): Column in `df` holding the (stringified-list) polymer types.
        nce (bool, optional): If True, treat `collision_energies` as normalized collision
            energies and convert to eV per-row before the lookup. Default is False.

    Returns:
        Tuple[List[Tuple[dict, np.ndarray]], int]: The (meta, spec_ar) MGF entries, and the
            count of (row, collision energy) pairs skipped for lack of a matching prediction.
    """
    meta_spec_list = []
    n_skipped = 0
    df = df.reset_index(drop=True)
    for ce in collision_energies:
        for i, row in df.iterrows():
            smi = row[smiles_col]
            ikey = ms_common.inchikey_from_smiles(smi)
            entry = ikey_to_spec.get(ikey)
            if entry is None:
                n_skipped += 1
                continue
            _, composite_spec = entry
            lookup_ce = ce
            if nce:
                precursor_mass = get_pred_precursor_mass(composite_spec)
                if precursor_mass is None:
                    n_skipped += 1
                    continue
                lookup_ce = ms_common.nce_to_ev(ce, precursor_mass)
            mass_spec = composite_spec[lookup_ce]
            spec_ar = mass_spec.spec
            if spec_ar is None or len(spec_ar) == 0:
                n_skipped += 1
                continue

            # mass_spec.collision_energy is always the absolute eV used to key the spectrum;
            # when nce is set, report the pre-conversion input CE (`ce`) instead so the file
            # reflects the normalized value the caller asked for.
            reported_ce = ce if nce else mass_spec.collision_energy

            polymer_types = parse_list_like(row[polymer_types_col])
            meta = {
                "TITLE": f"structure_{i}_{mass_spec.adduct}_ce{reported_ce:.0f}",
                "SMILES": smi,
                "POLYMER_TYPES": ";".join(polymer_types),
                "COLLISION_ENERGY": reported_ce,
                "CE_TYPE": "normalized" if nce else "absolute",
                "ADDUCT": mass_spec.adduct,
                "PEPMASS": mass_spec.parent_mass,
            }
            meta_spec_list.append((meta, spec_ar))
    return meta_spec_list, n_skipped


def predicted_spectra_to_mgf(
    df: pd.DataFrame,
    ikey_to_spec: Dict[str, Tuple[str, "ms_common.CompositeMassSpec"]],
    collision_energy: float,
    out_path: Union[str, Path],
    local_config: dict = None,
    smiles_col: str = "Product_SMILES",
    polymer_types_col: str = "Polymer_Types",
) -> Path:
    """Save ICEBERG-predicted spectra for a structures table to an MGF file.

    For each row in `df`, looks up its predicted spectrum in `ikey_to_spec` (keyed by
    InChIKey, as built in the demo notebook from `load_pred_spec`) at `collision_energy`,
    and writes one MGF entry recording the product SMILES, polymer type(s), and collision
    energy as extra fields alongside the peak list.

    Args:
        df: structures table, must contain `smiles_col` and `polymer_types_col`
        ikey_to_spec: mapping inchikey -> (smiles, CompositeMassSpec), e.g. built via
            `{ms_common.inchikey_from_smiles(s): (s, spec) for s, spec in zip(*load_pred_spec(result_path))}`
        collision_energy: collision energy to pull from each CompositeMassSpec, in eV unless
            `local_config['nce']` is True, in which case it's treated as a normalized
            collision energy (NCE) and converted to eV per-row before the lookup
        out_path: where to write the .mgf file
        local_config: config dict (e.g. from `load_global_config`); only `local_config['nce']`
            is consulted here, to determine whether `collision_energy` is normalized
        smiles_col: column in `df` holding the product SMILES
        polymer_types_col: column in `df` holding the (stringified-list) polymer types

    Returns:
        Path: `out_path`, where the .mgf file was written.
    """
    nce = bool((local_config or {}).get("nce", False))
    meta_spec_list, n_skipped = mgf_entries_for_ikey_to_spec(
        df, ikey_to_spec, [collision_energy], smiles_col, polymer_types_col, nce=nce
    )
    if n_skipped:
        print(f"predicted_spectra_to_mgf: skipped {n_skipped} row(s) with no prediction at {collision_energy} eV")

    mgf_str = ms_common.build_mgf_str(meta_spec_list)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(mgf_str)
    return out_path


def predicted_spectra_to_mgf_multi(
    df: pd.DataFrame,
    adduct_to_ikey_to_spec: Dict[str, Dict[str, Tuple[str, "ms_common.CompositeMassSpec"]]],
    collision_energies: List[float],
    out_path: Union[str, Path],
    local_config: dict = None,
    smiles_col: str = "Product_SMILES",
    polymer_types_col: str = "Polymer_Types",
) -> Path:
    """Save ICEBERG-predicted spectra across multiple adducts/collision energies to one MGF file.

    Like `predicted_spectra_to_mgf`, but writes one MGF entry per (row, adduct, collision
    energy) combination into a single file.

    Args:
        df: structures table, must contain `smiles_col` and `polymer_types_col`
        adduct_to_ikey_to_spec: mapping adduct string (e.g. "[M+H]+") -> ikey_to_spec, where
            each ikey_to_spec is built the same way as in `predicted_spectra_to_mgf`
        collision_energies: collision energies to pull from each CompositeMassSpec, in eV
            unless `local_config['nce']` is True, in which case they're treated as normalized
            collision energies (NCE) and converted to eV per-row before the lookup
        out_path: where to write the combined .mgf file
        local_config: config dict (e.g. from `load_global_config`); only `local_config['nce']`
            is consulted here, to determine whether `collision_energies` are normalized
        smiles_col: column in `df` holding the product SMILES
        polymer_types_col: column in `df` holding the (stringified-list) polymer types

    Returns:
        Path: `out_path`, where the combined .mgf file was written.
    """
    nce = bool((local_config or {}).get("nce", False))
    all_entries = []
    for adduct, ikey_to_spec in adduct_to_ikey_to_spec.items():
        entries, n_skipped = mgf_entries_for_ikey_to_spec(
            df, ikey_to_spec, collision_energies, smiles_col, polymer_types_col, nce=nce
        )
        if n_skipped:
            print(f"predicted_spectra_to_mgf_multi: skipped {n_skipped} entr(y/ies) for adduct {adduct}")
        all_entries.extend(entries)

    mgf_str = ms_common.build_mgf_str(all_entries)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(mgf_str)
    return out_path
