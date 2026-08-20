""" reaction_libraries.py

Access reaction libraries for the project.

""" 

# Hydrolysis library reactions dictionary
hydrolysis_reaction_library = {
    "NuSubA": "[C;!$([C]([F,Cl,Br,I])[F,Cl,Br,I]):1]([Cl,Br,I:2])>>[C:1]([OH:2])",
    "NuSubB": "[CX4:1]([C:2][F,Cl,Br,I:3])[Cl,Br,I:4]>>[CX4:1]([C:2][F,Cl,Br,I:3])[OH:4]",
    "NuSubC": "[CX4:1]([F,Cl,Br,I:2])[Cl,Br,I:3]>>[CX4:1]([F,Cl,Br,I:2])[OH:3]",
    "Hal_Elimination": "[CX4:1]([Cl,Br,I])[CX4;!H0:2]>>[C:1]=[C:2]",
    "Epoxide": "[O:1]1[C:2][C:3]1>>[OH:1][C:2][C:3][OH]",
    "OP_Ester_Base": "[P:1](=[O,S:2])([N,O,S:3][*:4])([N,O,S:5][*:6])([N,O,S:7][*:8])>>[P:1](=[O,S:2])([OH])([N,O,S:5][*:6])([N,O,S:7][*:8]).[N,O,S:3][*:4]",
    "OP_Ester_Neutral_Acid": "[P:1](=[O,S:2])([N,O,S:3][*:4])([N,O,S:5][*:6])([N,O,S:7][*:8])>>[P:1](=[O,S:2])([N,O,S:3])([N,O,S:5][*:6])([N,O,S:7][*:8]).[*:4][OH]",
    "Ester": "[CX3:1](=[O:2])([O;R0:3][*;!$(C(=O)O):4])[!N;!O:5]>>[C:1](=[O:2])([OH])[!N;!O:5].([O:3][*:4])",
    "Lactone": "[CX3;!R0:1](=[O:2])([*;R:5])[O;!R0:3][C,N,O;!R0:4]>>([C:1](=[O:2])([O])([*:5]).[O:3]([C,N,O:4]))",
    "Carbonate": "[OX2:1]([*:2])[CX3](=[O])[O:3][*:4]>>[O:1][*:2].[O:3][*:4]",
    "Cyclic_Carbonate": "[OX2:1]([*:2])[CX3;!R0](=[O])[OX2:3][*:4]>>([O:1][*:2].[O:3][*:4])",
    "Anhydride": "[OX2:1]([CX3:2](=[O:3])[!O:4])([CX3:5](=[O:6])[!O:7])>>[O:1][C:2](=[O:3])[!O:4].[O][C:5](=[O:6])[!O:7]",
    "Cyclic_Anhydride": "[O;!R0:1]([CX3;!R0:2](=[O:3])[!O:4])([CX3;!R0:5](=[O:6])[!O:7])>>([O:1][C:2](=[O:3])[!O:4].[O][C:5](=[O:6])[!O:7])",
    "Amide": "[CX3:1](=[O:2])([!O:3])[N:4]>>[C:1](=[O:2])([!O:3])([O]).[N:4]",
    "Lactam": "[C;!R0:1](=[OH0:2])[N;!R0:3]>>([C:1]([O])=[O:2].[N:3])",
    "Carbamate": "[N;H1:1]([#6,#7:2])[CX3](=[O])[OX2:3][#6,#7:4]>>[N:1][C,N:2].[O:3][#6,#7:4]",
    "Thiocarbamate": "[N;!$(N[!#6;!#1;!#7]([!#6;!#7])):1]([#6,#7:2])[CX3](=[O])[S:3][*:4]>>[N:1]([#6,#7:2]).[S:3][*:4]",
    "Urea": "[N;!$(N[!#6;!#1]):1][CX3](=[O])[N;!$(N[!#6;!#1]):4]>>[N:1].[N:4]",
    "Cyclic_Urea": "[N;!R0:1][CX3;$(C(~N)~N);!R0](=[O])>>[N:1]",
    "Sulfonyl_Urea": "[S:1](=[O:2])(=[O:3])([*:4])[NH:5][CX3](=[O])[N;!$(N[!#6;!#1;!#7]):6]>>[S:1](=[O:2])(=[O:3])([*:4])[N:5].[N:6]",
    "Nitrile": "[N:1]#[C:2][#6,#7:3]>>[N:1][C:2](=[O])[#6,#7:3]",
    "NS_Cleavage": "[N:1]([*:2])([*:3])[SX2:4][#6,#7,#8:5]>>[N:1]([*:2])[*:3].[S:4]([O])[#6,#7,#8:5]",
    "Imide": "[N;!R0;!$(N[!#6;!#1;!#7]);$(N(C=O)C=O):1]([CX3;!R0:2](=[O:3]))([CX3;!R0:4](=[O:5]))>>([N:1][C:4](=[O:5]).[C:2](=[O:3])[O])",
    "Acid_Halide": "[CX3:1](=[O:2])([*:3])[Cl,Br,I,F]>>[C:1](=[O:2])([*:3])[O]"
}

photolysis_reaction_library = {
    "Aromatic_Carboxylic_Acid_Photodecarboxylation": "[c:1][C](=[O])([O])>>[c:1]",
    "Aromatic_Carboxylic_Acid_Photodecarboxylation_to_Alcohol": "[c:1][C](=[O])([O:2])>>[c:1][O:2]"
}

def run_reaction(smiles, reaction_smarts):
    """Run a reaction on a given SMILES string using the specified reaction SMARTS.

    Args:
        smiles (str): The SMILES string of the molecule to react.
        reaction_smarts (str): The SMARTS string defining the reaction.

    Returns:
        list: A list of product SMILES strings.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    rxn = AllChem.ReactionFromSmarts(reaction_smarts)
    mol = Chem.MolFromSmiles(smiles)
    products = rxn.RunReactants((mol,))
    # convert all products (p[0], p[1], etc.) to SMILES
    product_smiles = []
    for product_set in products:
        for product in product_set:
            product_smiles.append(Chem.MolToSmiles(product))
    # remove duplicate SMILES
    product_smiles = list(set(product_smiles))
    return product_smiles

def run_reaction_library(smiles_list, reaction_library):
    """Run a library of reactions on a list of SMILES strings.

    Args:
        smiles_list (list): A list of SMILES strings to react.
        reaction_library (dict): A dictionary of reaction names and their SMARTS strings.

    Returns:
        products_df (pd.DataFrame): A DataFrame with columns 'Reactant_SMILES', 'Reaction_Name', 'Product_SMILES'.
    """
    import pandas as pd
    products_data = []
    for smiles in smiles_list:
        for reaction_name, reaction_smarts in reaction_library.items():
            product_smiles = run_reaction(smiles, reaction_smarts)
            for product in product_smiles:
                products_data.append({
                    'Reactant_SMILES': smiles,
                    'Reaction_Name': reaction_name,
                    'Product_SMILES': product
                })

    return pd.DataFrame(products_data)