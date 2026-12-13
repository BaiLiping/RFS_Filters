"""The filter registry used by both command-line programs."""

from .gm_cphd import GMCPHD
from .gm_phd import GMPHD
from .gnn import GNN
from .jpda import JPDA
from .pda import PDA
from .pmb import PMB
from .pmbm import PMBM

_CLASSES = {
    "gnn": GNN,
    "pda": PDA,
    "jpda": JPDA,
    "gm-phd": GMPHD,
    "gm-cphd": GMCPHD,
    "pmb": PMB,
    "pmbm": PMBM,
    "gnn-pmb": PMBM,
}
FILTERS = tuple(_CLASSES)

# These names appeared in the original nuScenes runners.
ALIASES = {"pmbmgnn": "gnn-pmb", "spa": "pmb"}


def canonical_name(name: str) -> str:
    """Resolve the legacy names before choosing a model or constructing a filter."""
    name = ALIASES.get(name, name)
    if name not in FILTERS:
        raise ValueError(f"Unknown filter {name!r}. Choose from {', '.join(FILTERS)}")
    return name


def make_filter(name: str, **kwargs):
    """Build a fresh filter for one scene or trial. Pass model= to override defaults."""
    name = canonical_name(name)
    if name == "gnn-pmb":
        kwargs["max_hypotheses"] = 1
    return _CLASSES[name](**kwargs)
