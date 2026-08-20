"""Shared utility functions, re-exported via common/__init__.py."""
from pathlib import Path
import os
import warnings
from tqdm import tqdm
from platformdirs import user_cache_dir
import numpy as np
import pickle
from joblib import Parallel, delayed

import ms_pred.common as common
from ms_pred.iceberg.iceberg_elucidation import load_pred_spec, load_real_spec

def is_parsed_mgf(entries):
    """Check whether `entries` looks like a parsed .mgf rather than the adduct_results format.

    `ms_pred.common.parse_spectra_mgf` returns a `List[Tuple[dict, np.ndarray]]`, as
    opposed to the legacy `adduct_results` format (a list of `{'adduct': ..., 'path': ...}`
    dicts pointing to an iceberg prediction result directory).

    Args:
        entries: Value to check.

    Returns:
        bool: True if `entries` looks like a parsed .mgf.
    """
    if not isinstance(entries, (list, tuple)) or len(entries) == 0:
        return False
    first = entries[0]
    return (
        isinstance(first, (list, tuple)) and len(first) == 2
        and isinstance(first[0], dict) and isinstance(first[1], np.ndarray)
    )


def get_meta_field(meta, *keys):
    """Return the first non-empty value found in `meta` among `keys`, checked in order.

    Args:
        meta (dict): Metadata dictionary to search.
        *keys (str): Candidate keys to check, in priority order.

    Returns:
        The value of the first key present in `meta` with a non-None, non-empty value,
        or None if no such key is found.
    """
    for key in keys:
        if key in meta and meta[key] not in (None, ""):
            return meta[key]
    return None


def pred_lib_from_parsed_mgf(mgf_entries, nce=False):
    """Build per-adduct predicted-spectra library data directly from a parsed .mgf (e.g.
    `ms_pred.common.parse_spectra_mgf(path)`), as an alternative to loading an iceberg
    prediction result directory via `load_pred_spec`.

    Each entry's metadata must at least provide an adduct (`ADDUCT`) and a precursor/parent
    mass (`PEPMASS`, `parentmass`, or `precursormass`); `SMILES` is used when present (e.g. for
    downstream inchikey bookkeeping) but is optional. Each entry becomes its own library
    candidate with a single collision energy; entries for the same underlying structure at
    different collision energies are treated as separate candidates, not merged.

    Args:
        mgf_entries (List[Tuple[dict, np.ndarray]]): Parsed .mgf entries, each a (meta,
            spec_ar) pair.
        nce (bool, optional): If True, treat entries whose `CE_TYPE` metadata is
            "normalized" as normalized collision energies and convert them to eV. Default
            is False.

    Returns:
        dict: Mapping adduct -> {'smiles': [...], 'specs': [CompositeMassSpec, ...],
            'precursor_masses': [...]}.

    Raises:
        ValueError: If an entry is missing an adduct or a precursor mass field.
    """
    lib = {}
    for meta, spec_ar in mgf_entries:
        adduct = get_meta_field(meta, "ADDUCT", "adduct")
        if adduct is None:
            raise ValueError(
                "Each parsed-.mgf entry needs an ADDUCT field to be used as predicted-spectra library data"
            )

        precursor_mass = get_meta_field(meta, "PEPMASS", "parentmass", "precursormass")
        if precursor_mass is None:
            raise ValueError(
                "Each parsed-.mgf entry needs a precursor mass (PEPMASS/parentmass/precursormass field)"
            )
        precursor_mass = float(precursor_mass)

        smi = get_meta_field(meta, "SMILES")

        ce = get_meta_field(meta, "COLLISION_ENERGY", "collision_energy") or 0.0
        try:
            ce = float(ce)
        except (TypeError, ValueError):
            ce = 0.0
        if nce and str(meta.get("CE_TYPE", "")).lower() == "normalized":
            ce = common.nce_to_ev(ce, precursor_mass)

        mass_spec = common.MassSpec(
            collision_energy=ce, masses=spec_ar[:, 0], intens=spec_ar[:, 1],
            root_canonical_smiles=smi, adduct=adduct,
        )
        mass_spec.process_spec_file(parentmass=precursor_mass)
        composite_spec = common.CompositeMassSpec([mass_spec])

        adduct_lib = lib.setdefault(adduct, {"smiles": [], "specs": [], "precursor_masses": []})
        adduct_lib["smiles"].append(smi)
        adduct_lib["specs"].append(composite_spec)
        adduct_lib["precursor_masses"].append(precursor_mass)
    return lib


def adduct_results_cache_key(adduct_results):
    """Build a stable string summarizing predicted-spectra library input for cache-dir hashing.

    Handles both cases: `adduct_results` as the list of `{'adduct', 'path'}` dicts,
    or a parsed .mgf (see `is_parsed_mgf`).

    Args:
        adduct_results: Legacy list of `{'adduct': ..., 'path': ...}` dicts, or a parsed
            .mgf (`List[Tuple[dict, np.ndarray]]`).

    Returns:
        str: Stable summary string suitable for hashing into a cache-directory name.
    """
    if is_parsed_mgf(adduct_results):
        rows = []
        for meta, spec_ar in adduct_results:
            adduct = get_meta_field(meta, "ADDUCT", "adduct")
            precursor_mass = get_meta_field(meta, "PEPMASS", "parentmass", "precursormass")
            rows.append(f"{adduct}:{precursor_mass}:{spec_ar.shape[0]}:{float(np.sum(spec_ar)):.6f}")
        return "parsed_mgf|" + ";".join(sorted(rows))
    else:
        paths_adducts = sorted(
            [(info["adduct"], str(Path(info["path"]).absolute())) for info in adduct_results],
            key=lambda x: x[0],
        )
        return "adduct_results|" + ";".join(f"{adduct}:{path}" for adduct, path in paths_adducts)


def create_elucidation_cache_dir(
    feat_id_to_specs,
    feat_id_to_pepmass,
    adduct_results,
    topk, ignore_precursor, limit_mass_range, step_collision_energy, nce, ppm, dist_func, real_spec_type,
    exp_name="elucidation-over-candidates"
):
    """Compute a stable cache directory for an elucidation run's parameters and inputs.

    Handles `adduct_results` (list-of-paths, or a parsed .mgf) for hashing.

    Args:
        feat_id_to_specs (dict): Mapping feature ID -> spectrum data.
        feat_id_to_pepmass (dict): Mapping feature ID -> precursor mass.
        adduct_results: List of `{'adduct': ..., 'path': ...}` dicts, or a parsed
            .mgf, describing the predicted-spectra library.
        topk (int): Number of top candidates kept per feature.
        ignore_precursor: Legacy flag controlling precursor-mass limiting; folded into the
            cache key alongside `limit_mass_range`.
        limit_mass_range: None, 'exp_mass_range', or 'common_mass_range'; controls how
            candidate masses are limited relative to the precursor.
        step_collision_energy (bool): Whether spectra are compared per collision-energy step.
        nce (bool): Whether collision energies are treated as normalized (NCE).
        ppm (float): Mass-matching tolerance in ppm.
        dist_func (str): Name of the spectral distance/similarity function used.
        real_spec_type (str): Which real-spectrum representation is used ('raw', etc.).
        exp_name (str, optional): Experiment name folded into the cache key. Default is
            "elucidation-over-candidates".

    Returns:
        Path: Directory under the user cache dir dedicated to this parameter combination.
    """

    feat_ids = sorted(feat_id_to_specs.keys())
    pepmasses = []
    for feat_id in feat_ids:
        try:
            pepmass = float(feat_id_to_pepmass[feat_id])
            pepmasses.append(pepmass)
        except (ValueError, KeyError, TypeError):
            pepmasses.append(0.0)

    paths_str = adduct_results_cache_key(adduct_results)

    param_str = exp_name + '|'
    param_str += f'n_feat_ids:{len(feat_id_to_specs)}|'
    param_str += f'feat_ids_hash:{";".join(map(str, feat_ids))}|'
    param_str += f'pepmasses_summary:{sum(pepmasses):.4f}-{len(pepmasses)}|'
    param_str += f'adduct_results:{paths_str}|'  # CHANGED
    param_str += f'topk:{topk}|ignore_precursor:{str(ignore_precursor)}|limit_mass_range:{limit_mass_range}|' \
                 f'step_collision_energy:{step_collision_energy}|'
    param_str += f'nce:{nce}|ppm:{ppm}|dist_func:{dist_func}|real_spec_type:{real_spec_type}|'

    param_hash = common.str_to_hash(param_str)
    save_dir = Path(user_cache_dir(f"ms-pred/iceberg-elucidation/elucidation-over-candidates/{param_hash}"))
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir

# --- GLOBAL WORKER STATE ---
# This variable persists in each worker's memory across multiple batch calls.
worker_lib_data = None

def init_worker(serialized_data):
    """Initialize per-worker global library state.

    Runs ONCE per worker process when the pool is created. Unpickles and bins the entire
    library in the worker's local RAM, storing it in the module-level `worker_lib_data`.

    Args:
        serialized_data (dict): Mapping adduct -> (smiles, pred_specs_bytes, precursor_masses),
            where `pred_specs_bytes` is a list of pickled spectra.

    Returns:
        None
    """
    global worker_lib_data
    worker_lib_data = {}

    for adduct, (smiles, pred_specs_bytes, precursor_masses) in serialized_data.items():
        # Unpickle objects once
        pred_specs = [pickle.loads(s) for s in pred_specs_bytes]

        # Pre-bin spectra once (Massive speedup: binning is expensive)
        for spec in pred_specs:
            spec.bin_spectrum(pool_fn='add')

        # Pre-calculate InchiKeys to avoid string processing overhead in the loop
        # (SMILES may be missing for parsed-.mgf library entries; skip those)
        inchikeys = [common.inchikey_from_smiles(s) if s else None for s in smiles]

        # Precursor masses are supplied directly when known (e.g. from a parsed .mgf's
        # PEPMASS field); otherwise fall back to recomputing from adduct + SMILES.
        if precursor_masses is None:
            precursor_masses = [get_pred_precursor_mass(s) for s in pred_specs]

        worker_lib_data[adduct] = {
            'smiles': smiles,
            'specs': pred_specs,
            'inchikeys': inchikeys,
            'precursor_masses': precursor_masses,
        }

def normalize_limit_mass_range(limit_mass_range, ignore_precursor):
    """Resolve the effective mass-range limit, folding in the legacy `ignore_precursor` flag.

    Args:
        limit_mass_range: None, 'exp_mass_range', or 'common_mass_range'.
        ignore_precursor: Legacy flag. If set and `limit_mass_range` is None, behaves as
            'exp_mass_range'.

    Returns:
        The effective mass-range limit: None, 'exp_mass_range', or 'common_mass_range'.

    Raises:
        ValueError: If `limit_mass_range` is not None, 'exp_mass_range', or
            'common_mass_range'.
    """
    if limit_mass_range is None:
        if ignore_precursor:
            return "exp_mass_range"
        return None
    if limit_mass_range not in ("exp_mass_range", "common_mass_range"):
        raise ValueError(
            "limit_mass_range must be None, 'exp_mass_range', or 'common_mass_range'"
        )
    return limit_mass_range


def get_pred_precursor_mass(pred_spec):
    """Get the precursor (parent) mass recorded on a predicted CompositeMassSpec.

    Args:
        pred_spec: A CompositeMassSpec-like mapping of collision energy -> MassSpec.

    Returns:
        float: The parent mass from an arbitrary MassSpec in `pred_spec`, or None if
            `pred_spec` is empty.
    """
    try:
        first_ms = next(iter(pred_spec.values()))
    except StopIteration:
        return None
    return first_ms.parent_mass


def score_feature_against_library(
    feat_id, spec, feat_id_to_pepmass, binned_pred_data,
    ppm, real_spec_type, nce, step_collision_energy,
    ignore_precursor, limit_mass_range, dist_func, topk
):
    """Score one feature's real spectrum against a pre-binned predicted-spectra library.

    Tight loop version using pre-binned library data.

    Args:
        feat_id: Identifier of the feature being scored.
        spec: Real spectrum data for `feat_id`.
        feat_id_to_pepmass (dict): Mapping feature ID -> experimental precursor mass.
        binned_pred_data (dict): Mapping adduct -> {'smiles', 'specs', 'inchikeys',
            'precursor_masses'} for the pre-binned predicted-spectra library.
        ppm (float): Mass-matching tolerance in ppm.
        real_spec_type (str): Which real-spectrum representation to load ('raw', etc.).
        nce (bool): Whether collision energies are normalized (NCE).
        step_collision_energy (bool): If True, compare against a single stepped spectrum;
            otherwise compare against the whole (unmerged) CompositeMassSpec.
        ignore_precursor: Legacy flag controlling precursor-mass limiting.
        limit_mass_range: None, 'exp_mass_range', or 'common_mass_range'.
        dist_func (str): Name of the spectral distance/similarity metric.
        topk (int): Number of top-scoring candidates to keep.

    Returns:
        Tuple[Any, list]: `feat_id` and its top `topk` candidates as
            `(entropy_distance, smiles, False, adduct)` tuples sorted by score ascending, or
            `(feat_id, None)` if the real spectrum could not be loaded.
    """
    precursor_mass = float(feat_id_to_pepmass[feat_id])
    precursor_mass = common.merge_mz(precursor_mass, ppm)
    
    try:
        real_spec_dict = load_real_spec({feat_id: spec}, real_spec_type, precursor_mass, nce, ppm)
    except KeyError:
        return feat_id, None

    real_spec_dict.bin_spectrum(pool_fn='max')
    
    if step_collision_energy:
        assert len(real_spec_dict.values()) == 1
        real_spec = list(real_spec_dict.values())[0]
        merge_method = 'stepped'
    else:
        # 'unmerged' compares matched-collision-energy spectra, so `other` must be the
        # whole CompositeMassSpec rather than a single MassSpec (see CompositeMassSpec.similarity).
        real_spec = real_spec_dict
        merge_method = 'unmerged'

    candidate_scores = []
    effective_limit = normalize_limit_mass_range(limit_mass_range, ignore_precursor)
    base_ignore_mass = precursor_mass if effective_limit == "exp_mass_range" else None

    for adduct, data in binned_pred_data.items():
        smiles_list = data['smiles']
        pred_specs = data['specs']
        inchikey_list = data['inchikeys']
        pred_precursor_masses = data.get('precursor_masses')

        sim = []
        for idx, ps in enumerate(pred_specs):
            if effective_limit == "common_mass_range":
                pred_precursor_mass = None
                if pred_precursor_masses is not None:
                    pred_precursor_mass = pred_precursor_masses[idx]
                else:
                    pred_precursor_mass = get_pred_precursor_mass(ps)
                if pred_precursor_mass is None:
                    ignore_mass = precursor_mass + 1
                else:
                    ignore_mass = min(precursor_mass + 1, pred_precursor_mass+1)
            elif effective_limit == "exp_mass_range":
                ignore_mass = base_ignore_mass + 1
            else:
                ignore_mass = base_ignore_mass

            sim.append(ps.similarity(
                real_spec, 
                ignore_mass=ignore_mass,
                merge_method=merge_method, 
                metric=dist_func
            ))

        for idx, s in enumerate(sim):
            # idx == true_idx logic can be added here if real_smiles is provided
            candidate_scores.append((1 - s, smiles_list[idx], False, adduct))

    candidate_scores.sort(key=lambda x: x[0])
    return feat_id, candidate_scores[:topk]

def score_feature_against_worker_library(feat_id, spec, feat_id_to_pepmass,
                                   ppm, real_spec_type, nce, step_collision_energy,
                                   ignore_precursor, limit_mass_range, dist_func, topk):
    """Score one feature's real spectrum against the worker-global predicted-spectra library.

    Modified to use the GLOBAL `worker_lib_data` directly (populated by `init_worker`).
    This allows joblib's batch_size='auto' to work.

    Args:
        feat_id: Identifier of the feature being scored.
        spec: Real spectrum data for `feat_id`.
        feat_id_to_pepmass (dict): Mapping feature ID -> experimental precursor mass.
        ppm (float): Mass-matching tolerance in ppm.
        real_spec_type (str): Which real-spectrum representation to load ('raw', etc.).
        nce (bool): Whether collision energies are normalized (NCE).
        step_collision_energy (bool): If True, compare against a single stepped spectrum;
            otherwise compare against the whole (unmerged) CompositeMassSpec.
        ignore_precursor: Legacy flag controlling precursor-mass limiting.
        limit_mass_range: None, 'exp_mass_range', or 'common_mass_range'.
        dist_func (str): Name of the spectral distance/similarity metric.
        topk (int): Number of top-scoring candidates to keep.

    Returns:
        Tuple[Any, list]: Same as `score_feature_against_library` — `feat_id` and its top
            `topk` candidates, or `(feat_id, None)` if the real spectrum could not be
            loaded.
    """
    global worker_lib_data
    # Re-use your existing logic but referencing worker_lib_data
    return score_feature_against_library(
        feat_id, spec, feat_id_to_pepmass, worker_lib_data,
        ppm, real_spec_type, nce, step_collision_energy,
        ignore_precursor, limit_mass_range, dist_func, topk
    )

def elucidation_over_spectral_library(
    feat_id_to_specs, feat_id_to_pepmass, adduct_results, local_config,
    cache_dir=None, force_recompute=False, topk=20, ignore_precursor=None,
    limit_mass_range=None, step_collision_energy=True, real_spec_type='raw',
    num_workers=1
):
    """BATCH-PROCESSING OPTIMIZED VERSION WITH GLOBAL WORKER INITIALIZATION.

    Scores every feature's real spectrum against a predicted-spectra library in parallel
    (optionally caching results to disk) and returns the top-k candidate matches per feature.

    Args:
        feat_id_to_specs (dict): Mapping feature ID -> real spectrum data.
        feat_id_to_pepmass (dict): Mapping feature ID -> experimental precursor mass.
        adduct_results: the predicted-spectra library to search, in either of two forms:
            - results dictionaries: a list of `{'adduct': ..., 'path': ...}` dicts, where `path` is an
              iceberg prediction result directory (loaded via `load_pred_spec`).
            - a parsed .mgf, i.e. the `List[Tuple[dict, np.ndarray]]` returned by
              `ms_pred.common.parse_spectra_mgf(path)`. Each entry's metadata must at least
              provide an adduct (`ADDUCT`) and a precursor mass (`PEPMASS`, `parentmass`, or
              `precursormass`); the fragment m/zs and intensities come from the accompanying
              peak array. `SMILES` is used when present but is optional. See
              `pred_lib_from_parsed_mgf` for details.
        local_config (dict): Config dict; must provide `'nce'`, `'ppm'`, and `'dist_func'`.
        cache_dir (str or Path, optional): Directory to read/write cached results. If None,
            a directory is derived from the run's parameters via
            `create_elucidation_cache_dir`. Default is None.
        force_recompute (bool, optional): If True, ignore any cached results and recompute.
            Default is False.
        topk (int, optional): Number of top candidates to keep per feature. Default is 20.
        ignore_precursor: Legacy flag. If set and limit_mass_range is None,
            then 'exp_mass_range' behavior is used. If limit_mass_range is
            provided, ignore_precursor is ignored.
        limit_mass_range: None, 'exp_mass_range', or 'common_mass_range'.
            None: do not limit masses for similarity.
            'exp_mass_range': limit by experimental precursor mass (precursor_mass - 1).
            'common_mass_range': limit by min(experimental, predicted) precursor mass.
        step_collision_energy (bool, optional): If True, compare against a single stepped
            spectrum per feature; otherwise compare against the whole (unmerged)
            CompositeMassSpec. Default is True.
        real_spec_type (str, optional): Which real-spectrum representation to load ('raw',
            etc.). Default is 'raw'.
        num_workers (int, optional): Number of worker processes to use. Default is 1.

    Returns:
        dict: Mapping feature ID -> list of top-`topk` `(1 - similarity, smiles, False,
            adduct)` tuples, sorted so that features with the best top score come first.
    """
    
    # 1. Thread limits (Critical for 32 cores to prevent context switching)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

    nce = local_config['nce']
    ppm = local_config['ppm']
    dist_func = local_config['dist_func']
    
    # 2. Cache Management
    if limit_mass_range is not None and ignore_precursor is not None:
        warnings.warn(
            "Both limit_mass_range and ignore_precursor are set; "
            "limit_mass_range takes precedence.",
            RuntimeWarning
        )
    effective_limit = normalize_limit_mass_range(limit_mass_range, ignore_precursor)
    if cache_dir is None:
        cache_dir = create_elucidation_cache_dir(
            feat_id_to_specs, feat_id_to_pepmass, adduct_results,
            topk, ignore_precursor, effective_limit, step_collision_energy, nce, ppm, 
            dist_func, real_spec_type
        )
    
    cache_dir = Path(cache_dir)
    cache_file = cache_dir / 'all_topk_results.pickle'
    
    if not force_recompute and cache_file.exists():
        print(f"Loading cached results from {cache_file}")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    # 3. Pre-serialize Library (Once for all workers)
    if is_parsed_mgf(adduct_results):
        print(f"Pre-serializing predicted-spectra library from a parsed .mgf ({len(adduct_results)} entries)...")
        pred_lib = pred_lib_from_parsed_mgf(adduct_results, nce=nce)
    else:
        print(f"Pre-serializing {len(adduct_results)} libraries...")
        pred_lib = {}
        for adduct_info in adduct_results:
            adduct = adduct_info['adduct']
            smiles, pred_specs = load_pred_spec(adduct_info['path'])
            pred_lib[adduct] = {'smiles': smiles, 'specs': pred_specs, 'precursor_masses': None}

    # Pickle objects to bytes for efficient IPC transfer
    pred_data_serialized = {
        adduct: (data['smiles'], [pickle.dumps(s) for s in data['specs']], data['precursor_masses'])
        for adduct, data in pred_lib.items()
    }

    # 4. Dynamic Task Preparation
    # Sorting features by the number of peaks (complexity) helps load balancing
    # Longest tasks start first, preventing a "tail" of idle workers at the end.
    feat_items = list(feat_id_to_specs.items())
    # feat_items.sort(key=lambda x: len(x[1]) if x[1] else 0, reverse=True)
    feat_items.sort(key=lambda x: x[1].shape[0] if x[1] is not None else 0, reverse=True)

    print(f"Processing {len(feat_items)} features on {num_workers} cores...")

    # joblib's Parallel only spawns loky worker processes (which run `initializer`) when
    # n_jobs != 1; with n_jobs=1 it runs sequentially in this process and never calls
    # init_worker, leaving the `worker_lib_data` global unset. Populate it here directly in
    # that case so score_feature_against_library has data to read.
    if num_workers == 1:
        init_worker(pred_data_serialized)

    # 5. Parallel Execution
    # backend='loky' is best for stability.
    # batch_size='auto' dynamically adjusts task chunking based on performance.
    with Parallel(
        n_jobs=num_workers, 
        backend='loky', 
        batch_size='auto',
        initializer=init_worker, 
        initargs=(pred_data_serialized,)
    ) as parallel:
        
        results = parallel(
            delayed(score_feature_against_worker_library)(
                feat_id, spec, feat_id_to_pepmass,
                ppm=ppm, 
                real_spec_type=real_spec_type, 
                nce=nce,
                step_collision_energy=step_collision_energy,
                ignore_precursor=ignore_precursor,
                limit_mass_range=effective_limit,
                dist_func=dist_func, 
                topk=topk
            ) for feat_id, spec in tqdm(feat_items, desc="Elucidation")
        )

    # 6. Result Aggregation and Final Save
    all_topk_results = {}
    for feat_id, candidate_scores in results:
        if candidate_scores is not None:
            all_topk_results[feat_id] = candidate_scores
        else:
            print(f"Skipping {feat_id}")
    
    # Sort results by the top score of each feature
    all_topk_results = {k: v for k, v in sorted(
        all_topk_results.items(), 
        key=lambda item: item[1][0][0] if item[1] else float('inf')
    )}
    
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_file, 'wb') as f:
        pickle.dump(all_topk_results, f)
    
    print(f"Computation complete. Results saved to {cache_file}")
    return all_topk_results