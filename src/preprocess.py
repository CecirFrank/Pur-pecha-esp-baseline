
"""preprocess.py
Utilities to load and preprocess a DatasetDict for pu->es translation.
Assumes dataset examples in the form:
{'translation': {'pu': '...', 'es': '...'}}
"""

from datasets import load_from_disk, DatasetDict
from typing import Optional

def load_dataset(path: str) -> DatasetDict:
    """Load a DatasetDict from disk."""
    return load_from_disk(path)

def extract_pairs(dataset, split: str = "train"):
    """Return lists of source (pu) and target (es) strings for a given split."""
    ds = dataset[split]
    sources = [ex['pu'] if 'pu' in ex else ex['translation'].get('pu') for ex in ds['translation']]
    targets = [ex['es'] if 'es' in ex else ex['translation'].get('es') for ex in ds['translation']]
    return sources, targets

# Example usage:
# dataset = load_dataset('/path/to/datasetdict')
# sources, targets = extract_pairs(dataset, 'train')
