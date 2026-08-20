#!/usr/bin/env python
"""Predict MS/MS spectra for the PolyDegLib structures library with ICEBERG.

Loads `data/PolyDegLib_structures/PolyDegLib_structures.csv` and predicts spectra for
every structure at collision energies 5-100 eV (in steps of 5) for both the [M+H]+ and
[M+Na]+ adducts. All predictions are written to a single MGF file at
`data/predicted_spectra/predicted_spectra.mgf`.

This mirrors `notebooks/iceberg_predict_polydeglib_structures.ipynb`, generalized to run
the full structures table over both adducts and the full collision energy sweep.
"""

import os
import sys
import copy
from pathlib import Path

import pandas as pd

import ms_pred.common as common
from ms_pred.iceberg.iceberg_elucidation import iceberg_prediction, load_pred_spec, load_global_config

import common as pdl_common  # PolyDegLib-dev's own src/common package (distinct from ms_pred.common above)

# repo_root/run_scripts -> repo_root, so this works regardless of where the repo is checked out
REPO_ROOT = Path(__file__).resolve().parent.parent
MS_PRED_DIR = REPO_ROOT / "ms-pred"
STRUCTURES_CSV = REPO_ROOT / "data" / "PolyDegLib_structures" / "PolyDegLib_structures.csv"
OUT_PATH = REPO_ROOT / "data" / "predicted_spectra" / "predicted_spectra_NCE.mgf"

ADDUCTS = ["[M+H]+", "[M+Na]+", "[M-H]-"]
COLLISION_ENERGIES = list(range(5, 101, 5))  # eV, 5-100 inclusive in steps of 5
nce = True # whether to use normalized collision energy (NCE) or absolute collision energy (CE) for the predictions

def main():
    df = pd.read_csv(STRUCTURES_CSV)
    smiles_list = df["Product_SMILES"].tolist()
    print(f"Loaded {len(df)} structures")

    # load_global_config() reads configs/iceberg/iceberg_elucidation.yaml in the ms-pred
    # submodule, keyed by hostname. Override python_path to the currently running
    # interpreter (this repo's venv) rather than whatever the config file has, and default
    # to CPU (cuda_devices=None) since GPU passthrough isn't guaranteed in every
    # environment this script might run in -- set it to a GPU index (e.g. 0) if you've
    # confirmed torch.cuda.is_available() is True here.
    os.chdir(MS_PRED_DIR)  # iceberg_prediction shells out to a script with a path relative to the ms-pred repo root
    config = load_global_config()
    os.chdir(REPO_ROOT)

    local_config = copy.deepcopy(config)
    local_config["python_path"] = sys.executable
    local_config["cuda_devices"] = [1, 2]  # set to an int (e.g. 0) to use a GPU
    local_config["nce"] = nce  # whether to use normalized collision energy (NCE) or absolute collision energy (CE) for the predictions 

    adduct_to_ikey_to_spec = {}
    for adduct in ADDUCTS:
        print(f"Running ICEBERG prediction for adduct {adduct} at CEs {COLLISION_ENERGIES}...")
        os.chdir(MS_PRED_DIR)
        result_path, precursor_mass = iceberg_prediction(
            smiles_list,
            COLLISION_ENERGIES,
            adduct=adduct,
            **local_config,
        )
        os.chdir(REPO_ROOT)

        pred_smiles, pred_specs = load_pred_spec(result_path)
        ikey_to_spec = {
            common.inchikey_from_smiles(smi): (smi, spec) for smi, spec in zip(pred_smiles, pred_specs)
        }
        print(f"  predicted spectra for {len(ikey_to_spec)} unique structures")
        adduct_to_ikey_to_spec[adduct] = ikey_to_spec

    out_path = pdl_common.predicted_spectra_to_mgf_multi(
        df,
        adduct_to_ikey_to_spec,
        collision_energies=COLLISION_ENERGIES,
        out_path=OUT_PATH,
        local_config=local_config,
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
