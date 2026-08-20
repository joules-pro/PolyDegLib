""" plot utils.py

Set plot utils for the project.

""" 

import matplotlib as mpl
import seaborn as sns
from mpl_toolkits.axes_grid1 import make_axes_locatable
from rdkit import Chem
from rdkit.Chem import AllChem, Draw

legend_params = dict(frameon=False, facecolor='none', fancybox=False)

def set_style():
    """Apply the project's shared matplotlib/seaborn style (fonts, ticks, sizes).

    Mutates `matplotlib.rcParams` and the seaborn theme globally; takes no
    arguments and returns nothing.
    """
    # use Arial font
    mpl.rcParams['svg.fonttype'] = 'none'
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = "Arial"
    sns.set_theme(context="paper", style="ticks")
    mpl.rcParams["text.color"] = "black"
    mpl.rcParams["axes.labelcolor"] = "black"
    mpl.rcParams["axes.edgecolor"] = "black"
    mpl.rcParams["axes.labelcolor"] = "black"
    mpl.rcParams["xtick.color"] = "black"
    mpl.rcParams["ytick.color"] = "black"
    mpl.rcParams["xtick.major.size"] = 2.5
    mpl.rcParams["ytick.major.size"] = 2.5

    mpl.rcParams["xtick.major.width"] = 0.45
    mpl.rcParams["ytick.major.width"] = 0.45

    mpl.rcParams["axes.edgecolor"] = "black"
    mpl.rcParams["axes.linewidth"] = 0.45
    mpl.rcParams["font.size"] = 12
    mpl.rcParams["axes.labelsize"] = 12
    mpl.rcParams["axes.titlesize"] = 12
    mpl.rcParams["figure.titlesize"] = 12
    mpl.rcParams["legend.fontsize"] = 9
    mpl.rcParams["legend.title_fontsize"] = 9
    mpl.rcParams["xtick.labelsize"] = 9
    mpl.rcParams["ytick.labelsize"] = 9

def visualize_molecule(mol, size=(400, 200)):
    """Visualize the molecule using RDKit's 2D depiction.

    Args:
        mol (rdkit.Chem.Mol): Molecule to depict.
        size (tuple, optional): Image size in pixels as (width, height). Default is (400, 200).

    Returns:
        PIL.Image.Image: 2D depiction of the molecule.
    """
    AllChem.Compute2DCoords(mol)
    img = Draw.MolToImage(mol, size=size)
    return img