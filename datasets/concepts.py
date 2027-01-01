"""GroundDerm - Concept ontology definitions for dermoscopic analysis."""

# =============================================================================
# PH2 Dataset: 8 dermoscopic concepts
# =============================================================================

# Concept names (short codes → full names)
PH2_CONCEPT_NAMES = {
    "TPN": "typical pigment network",
    "APN": "atypical pigment network",
    "BWV": "blue-whitish veil",
    "ISTR": "irregular streaks",
    "RSTR": "regular streaks",
    "RDG": "regular dots and globules",
    "IDG": "irregular dots and globules",
    "RS": "regression structures",
}

PH2_CONCEPT_LIST = list(PH2_CONCEPT_NAMES.keys())

# Reference concepts for contrastive scoring (concept → list of negatives)
# Based on the reference paper's approach, with corrected references
PH2_CONCEPT_REFERENCES = {
    "typical pigment network": ["atypical pigment network", "absence of pigment network"],
    "atypical pigment network": ["typical pigment network", "regular pigment network"],
    "blue-whitish veil": ["clear skin", "normal skin color"],
    "irregular streaks": ["regular streaks", "no streaks"],
    "regular streaks": ["irregular streaks", "no streaks"],
    "regular dots and globules": ["irregular dots and globules", "no dots or globules"],
    "irregular dots and globules": ["regular dots and globules", "no dots or globules"],
    "regression structures": ["no regression", "normal pigmented skin"],
}

# Text templates for VLM concept scoring (multiple variants for robustness)
# Inspired by GPT-CBM's multi-description approach: improves score stability via ensemble
PH2_CONCEPT_TEMPLATES = {
    "typical pigment network": [
        "typical pigment network pattern presented in image",
        "regular and uniform pigment network",
        "pigment network with even lines and consistent spacing",
    ],
    "atypical pigment network": [
        "atypical pigment network pattern presented in image",
        "irregular and disrupted pigment network",
        "pigment network with broken lines and variable thickness",
    ],
    "blue-whitish veil": [
        "blue-whitish veil pattern presented in image",
        "blue-whitish veil overlay on lesion",
        "confluent blue-gray/white coloration overlying the lesion",
    ],
    "irregular streaks": [
        "irregular streaks pattern presented in image",
        "irregular streaks at lesion periphery",
        "asymmetric streaks without regular arrangement",
    ],
    "regular streaks": [
        "regular streaks pattern presented in image",
        "regular streaks at lesion periphery",
        "symmetric linear structures extending from lesion edge",
    ],
    "regular dots and globules": [
        "regular dots and globules pattern presented in image",
        "regular dots and globules distribution",
        "round structures of uniform size and regular spacing",
    ],
    "irregular dots and globules": [
        "irregular dots and globules pattern presented in image",
        "irregular dots and globules distribution",
        "dots and globules of variable size and asymmetric arrangement",
    ],
    "regression structures": [
        "regression structures pattern presented in image",
        "regression areas and white scar-like structures",
        "blue-gray peppering or white areas indicating regression",
    ],
}

# Natural language descriptions for LLM prompting
PH2_CONCEPT_DESCRIPTIONS = {
    "typical pigment network": "a regular, evenly distributed pigment network with uniform lines and spacing",
    "atypical pigment network": "an irregular pigment network with uneven lines, variable thickness, and disrupted spacing",
    "blue-whitish veil": "a confluent blue-whitish coloration overlying the lesion, not associated with blue nevus",
    "irregular streaks": "irregular, asymmetric extensions at the periphery of the lesion",
    "regular streaks": "regular, symmetric extensions at the periphery of the lesion",
    "regular dots and globules": "round or oval structures of uniform size and regular distribution",
    "irregular dots and globules": "dots and globules of variable size, shape, and irregular distribution",
    "regression structures": "white scar-like areas or blue-gray peppering indicating regression",
}

# Class label mappings
PH2_CLASSES = {0: "Nevus", 1: "Melanoma"}
PH2_CLASS_DESCRIPTIONS = {
    "Nevus": "A benign melanocytic skin lesion (common or atypical mole) typically showing uniform color, regular shape, and symmetric features.",
    "Melanoma": "A malignant melanocytic skin lesion showing irregular features such as asymmetry, multiple colors, irregular borders, and atypical dermoscopic structures.",
}

# Color legend from PH2 annotation
PH2_COLORS = {
    1: "white",
    2: "red",
    3: "light-brown",
    4: "dark-brown",
    5: "blue-gray",
    6: "black",
}

# =============================================================================
# Derm7pt Dataset: same 8 dermoscopic concepts, different annotation format
# Concept mapping from 7-column annotations is in datasets/derm7pt.py
# =============================================================================

DERM7PT_CONCEPT_NAMES = PH2_CONCEPT_NAMES
DERM7PT_CONCEPT_TEMPLATES = PH2_CONCEPT_TEMPLATES
DERM7PT_CONCEPT_REFERENCES = PH2_CONCEPT_REFERENCES
DERM7PT_CONCEPT_DESCRIPTIONS = PH2_CONCEPT_DESCRIPTIONS
DERM7PT_CLASSES = {0: "Non-Melanoma", 1: "Melanoma"}
DERM7PT_CLASS_DESCRIPTIONS = {
    "Non-Melanoma": "A non-melanoma skin lesion including benign nevi, seborrheic keratosis, basal cell carcinoma, dermatofibroma, and other non-melanocytic lesions.",
    "Melanoma": "A malignant melanocytic skin lesion showing irregular features such as asymmetry, multiple colors, irregular borders, and atypical dermoscopic structures.",
}

# =============================================================================
# MONET concepts (10 concepts used in Paper B/C)
# =============================================================================

MONET_CONCEPTS = [
    "asymmetry", "irregular", "blue", "white", "black",
    "brown", "erosion", "tiny", "regular", "multiple colors",
]

MONET_CONCEPT_TEMPLATES = {
    c: f"This is dermatoscopy of {c}" for c in MONET_CONCEPTS
}

# =============================================================================
# Helper: Flatten and manage concept templates
# =============================================================================

def get_concept_templates_flat():
    """Get concept templates with only the first variant (backward compatibility).
    
    Returns:
        Dict mapping concept_name → first template string.
    """
    flat = {}
    for concept, templates in PH2_CONCEPT_TEMPLATES.items():
        if isinstance(templates, list):
            flat[concept] = templates[0]
        else:
            flat[concept] = templates
    return flat


def get_all_concept_text_variants():
    """Get all text variants flattened into a single list.
    
    Returns:
        List of all template strings across all variants.
    """
    all_texts = []
    for templates in PH2_CONCEPT_TEMPLATES.values():
        if isinstance(templates, list):
            all_texts.extend(templates)
        else:
            all_texts.append(templates)
    return all_texts


# =============================================================================
# Helper: map PH2 annotation codes to binary concept vectors
# =============================================================================

def parse_ph2_concepts(row):
    """
    Parse a row from PH2_dataset.txt into an 8-element binary concept vector.
    Order: [TPN, APN, BWV, ISTR, RSTR, RDG, IDG, RS]

    Annotation codes:
      Pigment Network: T=typical(TPN=1,APN=0), AT=atypical(TPN=0,APN=1), A=absent(both 0)
      Dots/Globules:   T=typical(RDG=1,IDG=0), AT=atypical(RDG=0,IDG=1), A=absent(both 0)
      Streaks:         P=present irregular(ISTR=1), A=absent(ISTR=0,RSTR=0)
      Regression:      P=present(RS=1), A=absent(RS=0)
      Blue-Whitish Veil: P=present(BWV=1), A=absent(BWV=0)
    """
    pigment = row["pigment_network"].strip()
    dots = row["dots_globules"].strip()
    streaks = row["streaks"].strip()
    regression = row["regression_areas"].strip()
    bwv = row["blue_whitish_veil"].strip()

    tpn = 1 if pigment == "T" else 0
    apn = 1 if pigment == "AT" else 0
    bwv_val = 1 if bwv == "P" else 0
    istr = 1 if streaks == "P" else 0
    rstr = 0  # PH2 doesn't distinguish regular vs irregular streaks explicitly
    rdg = 1 if dots == "T" else 0
    idg = 1 if dots in ("AT", "P") else 0
    rs = 1 if regression == "P" else 0

    return [tpn, apn, bwv_val, istr, rstr, rdg, idg, rs]
