"""
Chemical utilities.
"""

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit import RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

def esterification_from_monomer(monomer_smiles, length):
    """
    Generate an oligomer SMILES by iterative esterification of a monomer
    with carboxylic acid and alcohol ends.

    Args:
        monomer_smiles (str): Monomer SMILES with -COOH and -OH ends.
        length (int): Number of monomer units.

    Returns:
        str: SMILES string of the resulting oligomer.
    """
    if length < 1:
        return ""

    rxn = AllChem.ReactionFromSmarts(
        '[CX3:1](=O)[OX2H1:2].[OX2H1:3][CX4:4]>>[CX3:1](=O)[O:3][CX4:4].[O:2]'

    )

    mol = Chem.MolFromSmiles(monomer_smiles)
    if mol is None:
        raise ValueError("Invalid monomer SMILES")
    
    for _ in range(length - 1):
        next_mol = Chem.MolFromSmiles(monomer_smiles)
        ps = rxn.RunReactants((mol, next_mol))
        if not ps or not ps[0]:
            raise ValueError("Reaction did not produce any products. Check your monomer structure and reaction SMARTS.")
        mol = ps[0][0]
        Chem.SanitizeMol(mol)

    return Chem.MolToSmiles(mol)

def polyamide_from_monomer(monomer_smiles, length):
    """
    Generate an oligomer SMILES by iterative condensation of a (LINEAR) monomer
    with carboxylic acid and amide ends.

    Args:
        monomer_smiles (str): Monomer SMILES with -CONH2 and -NH2 ends.
        length (int): Number of monomer units.

    Returns:
        str: SMILES string of the resulting oligomer.
    """
    if length < 1:
        return ""

    rxn = AllChem.ReactionFromSmarts("[C:1](=[O:2])[NH2:3].[NH2][C;!$([C]=O):5]>>[C:1](=[O:2])[N:3][C:5]")

    mol = Chem.MolFromSmiles(monomer_smiles)
    if mol is None:
        raise ValueError("Invalid monomer SMILES")
    
    for _ in range(length - 1):
        next_mol = Chem.MolFromSmiles(monomer_smiles)
        ps = rxn.RunReactants((mol, next_mol))
        if not ps or not ps[0]:
            raise ValueError("Reaction did not produce any products. Check your monomer structure and reaction SMARTS.")
        mol = ps[0][0]
        Chem.SanitizeMol(mol)

    return Chem.MolToSmiles(mol)

def polyalkene_from_monomer(monomer_smiles, length):
    """
    Generate an oligomer SMILES by iterative polymerization of a monomer
    with alkene ends.

    Args:
        monomer_smiles (str): Monomer SMILES with at least one -C=C- end.
        length (int): Number of monomer units.

    Returns:
        str: SMILES string of the resulting oligomer.
    """
    if length < 1:
        return ""

    initiation_rxn = AllChem.ReactionFromSmarts("[C:1]=[C:2].[C:3]=[C:4]>>[C:1][C:2][C:3][C:4]")
    prop_rxn = AllChem.ReactionFromSmarts("[CH3:1].[C:2]=[C:3]>>[C:1][C:2][C:3]")

    mol = Chem.MolFromSmiles(monomer_smiles)
    if mol is None:
        raise ValueError("Invalid monomer SMILES")
    
    # If length is 1, return the monomer itself
    if length == 1:
        return Chem.MolToSmiles(mol)

    # Initiate the polymerization
    next_mol = Chem.MolFromSmiles(monomer_smiles)
    ps = initiation_rxn.RunReactants((mol, next_mol))
    if not ps or not ps[0]:
        raise ValueError("Initiation reaction did not produce any products. Check your monomer structure and reaction SMARTS.")
    mol = ps[0][0]
    Chem.SanitizeMol(mol)
    # Propagate the polymerization
    for _ in range(length - 2):
        next_mol = Chem.MolFromSmiles(monomer_smiles)
        ps = prop_rxn.RunReactants((mol, next_mol))
        if not ps or not ps[0]:
            raise ValueError("Propagation reaction did not produce any products. Check your monomer structure and reaction SMARTS.")
        mol = ps[0][0]
        Chem.SanitizeMol(mol)

    return Chem.MolToSmiles(mol)

def polystryene_from_monomer(monomer_smiles, length):
    """
    Generate an oligomer SMILES by iterative polymerization of polystyrene monomer.

    Args:
        monomer_smiles (str): Monomer SMILES with at least one -C=C- end.
        length (int): Number of monomer units.

    Returns:
        str: SMILES string of the resulting oligomer.
    """
    if length < 1:
        return ""

    initiation_rxn = AllChem.ReactionFromSmarts("[C:1]=[C:2].[C:3]=[C:4]>>[C:1][C:2][C:3][C:4]")
    prop_rxn = AllChem.ReactionFromSmarts("[CH1:1][CH2:2][CH2:3].[C:4]=[C:5]>>[C:1][C:2][C:3][C:4][C:5]")

    mol = Chem.MolFromSmiles(monomer_smiles)
    if mol is None:
        raise ValueError("Invalid monomer SMILES")
    
    # If length is 1, return the monomer itself
    if length == 1:
        return Chem.MolToSmiles(mol)

    # Initiate the polymerization
    next_mol = Chem.MolFromSmiles(monomer_smiles)
    ps = initiation_rxn.RunReactants((mol, next_mol))
    if not ps or not ps[0]:
        raise ValueError("Initiation reaction did not produce any products. Check your monomer structure and reaction SMARTS.")
    mol = ps[0][0]
    Chem.SanitizeMol(mol)
    # Propagate the polymerization
    for _ in range(length - 2):
        next_mol = Chem.MolFromSmiles(monomer_smiles)
        ps = prop_rxn.RunReactants((mol, next_mol))
        if not ps or not ps[0]:
            raise ValueError("Propagation reaction did not produce any products. Check your monomer structure and reaction SMARTS.")
        mol = ps[0][0]
        Chem.SanitizeMol(mol)

    return Chem.MolToSmiles(mol)

def pvc_from_monomer(monomer_smiles, length):
    """
    Generate an oligomer SMILES by iterative polymerization of a viny chloride monomer.

    Args:
        monomer_smiles (str): Monomer SMILES with at least one -C=C- end.
        length (int): Number of monomer units.

    Returns:
        str: SMILES string of the resulting oligomer.
    """
    if length < 1:
        return ""

    initiation_rxn = AllChem.ReactionFromSmarts("[C:1]=[C:2]([Cl:3]).[C:4]=[C:5]([Cl:6])>>[C:1][C:2]([Cl:3])[C:4][C:5]([Cl:6])")
    prop_rxn = AllChem.ReactionFromSmarts("[CH2:1]([Cl:2]).[C:3]=[C:4]([Cl:5])>>[C:1]([Cl:2])[C:3][C:4]([Cl:5])")

    mol = Chem.MolFromSmiles(monomer_smiles)
    if mol is None:
        raise ValueError("Invalid monomer SMILES")
    
    # If length is 1, return the monomer itself
    if length == 1:
        return Chem.MolToSmiles(mol)

    # Initiate the polymerization
    next_mol = Chem.MolFromSmiles(monomer_smiles)
    ps = initiation_rxn.RunReactants((mol, next_mol))
    if not ps or not ps[0]:
        raise ValueError("Initiation reaction did not produce any products. Check your monomer structure and reaction SMARTS.")
    mol = ps[0][0]
    Chem.SanitizeMol(mol)
    # Propagate the polymerization
    for _ in range(length - 2):
        next_mol = Chem.MolFromSmiles(monomer_smiles)
        ps = prop_rxn.RunReactants((mol, next_mol))
        if not ps or not ps[0]:
            raise ValueError("Propagation reaction did not produce any products. Check your monomer structure and reaction SMARTS.")
        mol = ps[0][0]
        Chem.SanitizeMol(mol)

    return Chem.MolToSmiles(mol)

def run_polymerization(monomer_smiles, max_mass, polymer_type):
    """
    Run polymerization to generate oligomers up to a specified mass.

    Args:
        monomer_smiles (str): SMILES of the monomer.
        max_mass (float): Maximum mass of the oligomer.
        polymer_type (str): Type of polymerization ('polyamide', 'esterification', 'polyalkene', 'polystyrene').

    Returns:
        list: List of SMILES strings for the generated oligomers.
    """
    if polymer_type == 'polyamide':
        poly_func = polyamide_from_monomer
    elif polymer_type == 'polyester':
        poly_func = esterification_from_monomer
    elif polymer_type == 'polyolefin':
        poly_func = polyalkene_from_monomer
    elif polymer_type == 'polystyrene':
        poly_func = polystryene_from_monomer
    elif polymer_type == 'pvc':
        poly_func = pvc_from_monomer
    else:
        raise ValueError("Unsupported polymer type. Choose from 'polyamide', 'polyester', 'polyolefin', or 'polystyrene'.")

    oligomers = []
    
    for i in range(1, 100):
        oligomer_smiles = poly_func(monomer_smiles, i)
        mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(oligomer_smiles))
        if mass > max_mass:
            break
        oligomers.append(oligomer_smiles)

    return oligomers

def normalized_canonical_smiles(smiles: str) -> str:
    """Standardize a SMILES string and return its canonical form.

    Cleans up functional groups/charges, normalizes common patterns (e.g.
    nitro, azo groups), and strips to the uncharged parent structure before
    canonicalizing.

    Args:
        smiles (str): Input SMILES string.

    Returns:
        str: Canonical SMILES of the standardized, uncharged parent molecule.

    Raises:
        ValueError: If `smiles` cannot be parsed by RDKit.
    """
    # disable logs
    RDLogger.DisableLog('rdApp.*')
    # Parse input
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    # 1) Standardize functional groups, charges, etc.
    mol = rdMolStandardize.Cleanup(mol)  # applies default CleanupParameters [web:11][web:14]

    # 2) Normalize (MolVS-like patterns: nitro, azo, etc.)
    mol = rdMolStandardize.Normalize(mol)  # standard transformations [web:14][web:20]

    # 3) Get uncharged parent form
    mol = rdMolStandardize.ChargeParent(mol)   # uncharged parent form

    # 4) Get RDKit’s canonical SMILES
    return Chem.MolToSmiles(mol, canonical=True)