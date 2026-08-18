import os
import json
import pickle
import urllib.request
import hashlib
import re
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from types import SimpleNamespace

from utils.functional import normalize
from utils.tools import get_npz_data
from .datasplit import get_split

# PyG Imports
from torch_geometric.datasets import (
    Planetoid, Amazon, Coauthor, WikiCS, WikipediaNetwork, WebKB, Actor,
    AttributedGraphDataset, TUDataset, CitationFull, HeterophilousGraphDataset,
    LINKXDataset, DeezerEurope, LastFMAsia, FacebookPagePage
)

try:
    from ogb.nodeproppred import NodePropPredDataset
except ImportError:
    NodePropPredDataset = None

try:
    import h5py
except ImportError:
    h5py = None


FILTERED_WIKI_URL_BASE = "https://github.com/yandex-research/heterophilous-graphs/raw/main/data"
FILTERED_WIKI_FILES = {
    "chameleon": "chameleon_filtered.npz",
    "squirrel": "squirrel_filtered.npz",
}
RAW_WIKI_ALIASES = {
    "chameleon_raw": "chameleon",
    "squirrel_raw": "squirrel",
}
DATASET_NAME_ALIASES = {
    "blogcatlaog": "blogcatalog",
    "roman_empire": "roman-empire",
    "amazonratings": "amazon-ratings",
    "electronics": "electronics",
    "nba": "nba",
    "brown11": "brown11",
    "harvard1": "harvard1",
    "yale4": "yale4",
    "duke14": "duke14",
    "princeton12": "princeton12",
    "facebookpagepage": "facebook-page-page",
    "facebook-pagepage": "facebook-page-page",
    "facebook_page_page": "facebook-page-page",
    "facebook-page-page": "facebook-page-page",
    "wiki_cooc": "wiki-cooc",
    "wikicooc": "wiki-cooc",
    "wiki-cooc": "wiki-cooc",
    "bgp": "bgp",
    "acm_pap": "acm-pap",
    "acmpap": "acm-pap",
    "acm_psp": "acm-psp",
    "acmpsp": "acm-psp",
    "acm_papsp": "acm-papsp",
    "acmpapsp": "acm-papsp",
    "imdb_mam": "imdb-mam",
    "imdbmam": "imdb-mam",
    "imdb_mdm": "imdb-mdm",
    "imdbmdm": "imdb-mdm",
    "liar_nspn": "liar-nspn",
    "liarnspn": "liar-nspn",
    "liar_nsun": "liar-nsun",
    "liarnsun": "liar-nsun",
    "liar_ncn": "liar-ncn",
    "liarncn": "liar-ncn",
}

GTN_META_PATH_SPECS = {
    "acm-pap": {
        "bundle_name": "gtn-acm",
        "display_name": "ACM",
        "meta_path": "PAP",
        "edge_sequence": [0, 1],
        "target_type": "paper",
    },
    "acm-psp": {
        "bundle_name": "gtn-acm",
        "display_name": "ACM",
        "meta_path": "PSP",
        "edge_sequence": [2, 3],
        "target_type": "paper",
    },
    "acm-papsp": {
        "bundle_name": "gtn-acm",
        "display_name": "ACM",
        "meta_path": "PAPSP",
        "edge_sequence": [0, 1, 2, 3],
        "target_type": "paper",
    },
    "imdb-mam": {
        "bundle_name": "gtn-imdb",
        "display_name": "IMDB",
        "meta_path": "MAM",
        "edge_sequence": [2, 3],
        "target_type": "movie",
    },
    "imdb-mdm": {
        "bundle_name": "gtn-imdb",
        "display_name": "IMDB",
        "meta_path": "MDM",
        "edge_sequence": [0, 1],
        "target_type": "movie",
    },
}

LIAR_META_PATH_SPECS = {
    "liar-nspn": {
        "display_name": "LIAR",
        "meta_path": "NSpN",
        "field": "speaker",
        "field_mode": "single",
    },
    "liar-nsun": {
        "display_name": "LIAR",
        "meta_path": "NSuN",
        "field": "subject",
        "field_mode": "multi",
    },
    "liar-ncn": {
        "display_name": "LIAR",
        "meta_path": "NCN",
        "field": "context",
        "field_mode": "single",
    },
}

LIAR_LABELS = [
    "false",
    "half-true",
    "mostly-true",
    "true",
    "barely-true",
    "pants-fire",
]
LIAR_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")

FB100_MULTI_CLASS_DATASETS = {
    "penn94",
    "brown11",
    "harvard1",
    "yale4",
    "duke14",
    "princeton12",
}


def canonical_dataset_name(name):
    key = str(name).strip()
    if not key:
        return key
    return DATASET_NAME_ALIASES.get(key.lower(), key.lower())


# -----------------------------------------------------------------------------
# Helpers: safe .mat access (scipy.io.loadmat OR h5py.File)
# -----------------------------------------------------------------------------

def _unwrap_mat_obj(x):
    # scipy loadmat sometimes returns object arrays for MATLAB structs/sparse
    if isinstance(x, np.ndarray) and x.dtype == object and x.size == 1:
        return x.item()
    if isinstance(x, np.ndarray) and x.dtype == object and x.shape == (1, 1):
        return x[0, 0]
    return x

def _as_scipy_sparse(A):
    """
    Robustly convert various .mat-loaded adjacency formats into scipy.sparse.csr_matrix.

    Handles:
      - scipy.sparse matrices
      - MATLAB sparse wrapped as (1,1) object array
      - h5py Dataset wrappers
      - dict-like / struct-like variants are not handled unless they expose data/indices/indptr/shape or ir/jc
    """
    A = _unwrap_mat_obj(A)

    # h5py Dataset -> numpy (still may be object-wrapped)
    try:
        import h5py
        if isinstance(A, h5py.Dataset):
            A = A[()]
            A = _unwrap_mat_obj(A)
    except Exception:
        pass

    # already scipy sparse
    if sp.issparse(A):
        return A.tocsr()

    # MATLAB sparse sometimes comes as np.ndarray dtype=object (1,1) that wraps a sparse matrix
    if isinstance(A, np.ndarray) and A.dtype == object:
        A = _unwrap_mat_obj(A)
        if sp.issparse(A):
            return A.tocsr()

    # object with csr-like attributes
    for attr_set in [("data", "indices", "indptr", "shape"), ("data", "ir", "jc", "shape")]:
        if all(hasattr(A, a) for a in attr_set):
            if attr_set[1] == "indices":
                return sp.csr_matrix((A.data, A.indices, A.indptr), shape=A.shape)
            else:
                csc = sp.csc_matrix((A.data, A.ir, A.jc), shape=A.shape)
                return csc.tocsr()

    # dense ndarray (last resort) — allowed, but deezer/large graphs usually should not be dense
    if isinstance(A, np.ndarray) and A.dtype != object:
        return sp.csr_matrix(A)

    raise ValueError(f"Cannot parse adjacency type={type(A)} into scipy sparse.")

def _load_mat_any(filepath):
    """Return (mat_obj, backend_str). backend_str in {'scipy','h5py'}."""
    try:
        mat = scipy.io.loadmat(filepath)
        return mat, "scipy"
    except Exception:
        if h5py is None:
            raise ImportError(
                f"scipy.io.loadmat could not read {filepath}, and h5py is not installed "
                "for HDF5-style .mat fallback loading."
            )
        mat = h5py.File(filepath, "r")
        return mat, "h5py"


def _mat_has(mat, key):
    return key in mat.keys()


def _mat_get_array(mat, key, backend):
    """Fetch key as numpy array. Works for scipy dict-like or h5py dataset."""
    if backend == "scipy":
        # Keep scipy sparse matrices and wrapped MATLAB objects intact.
        # Converting them with np.array(...) turns sparse matrices into
        # dtype=object ndarrays, which breaks downstream tensor conversion.
        return _unwrap_mat_obj(mat[key])
    else:
        # h5py
        obj = mat[key]
        return np.array(obj)


def even_quantile_labels(vals, nclasses, verbose=True):
    """Arxiv-Year label creation by year quantiles."""
    label = -1 * np.ones(vals.shape[0], dtype=np.int64)
    interval_lst = []
    lower = -np.inf
    for k in range(nclasses):
        upper = np.nanquantile(vals, (k + 1) / nclasses)
        interval_lst.append((lower, upper))
        inds = (vals >= lower) & (vals < upper)
        label[inds] = k
        lower = upper
    label[vals >= lower] = nclasses - 1
    if verbose:
        print(f"Arxiv-Year Bins: {interval_lst}")
    return label


def _coo_edge_array_to_torch_sparse(edges, n_nodes):
    edge_index = np.asarray(edges)
    if edge_index.ndim != 2:
        raise ValueError(f"Expected 2D edge array, got shape={edge_index.shape}")
    if edge_index.shape[0] != 2:
        if edge_index.shape[1] == 2:
            edge_index = edge_index.T
        else:
            raise ValueError(f"Cannot parse edge array shape={edge_index.shape}")

    row = edge_index[0].astype(np.int64, copy=False)
    col = edge_index[1].astype(np.int64, copy=False)
    valid = row != col
    row = row[valid]
    col = col[valid]

    data = np.ones_like(row, dtype=np.float32)
    adj = sp.coo_matrix((data, (row, col)), shape=(n_nodes, n_nodes))
    adj = (adj + adj.T).tocsr()
    adj.data[:] = 1.0
    adj = adj.tocoo()
    indices = torch.from_numpy(np.vstack([adj.row, adj.col]).astype(np.int64))
    values = torch.from_numpy(adj.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, torch.Size(adj.shape)).coalesce()


def _adj_like_to_torch_sparse(adj_like, n_nodes=None):
    if torch.is_tensor(adj_like):
        tensor = adj_like.detach().cpu()
        if tensor.is_sparse:
            return tensor.to(dtype=torch.float32).coalesce()
        if tensor.ndim == 2 and tensor.shape[0] == tensor.shape[1]:
            return tensor.to(dtype=torch.float32).to_sparse().coalesce()
        return _coo_edge_array_to_torch_sparse(tensor.numpy(), int(n_nodes))

    if sp.issparse(adj_like):
        coo = adj_like.tocoo()
        indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
        values = torch.from_numpy(coo.data.astype(np.float32))
        return torch.sparse_coo_tensor(indices, values, torch.Size(coo.shape)).coalesce()

    array = np.asarray(adj_like)
    if array.ndim == 2 and array.shape[0] == array.shape[1]:
        return torch.as_tensor(array, dtype=torch.float32).to_sparse().coalesce()
    return _coo_edge_array_to_torch_sparse(array, int(n_nodes))


# -----------------------------------------------------------------------------
# Twitch MUSAE loader (CSV/JSON variants)
# -----------------------------------------------------------------------------
def _build_sparse_features_from_id_feature_pairs(df, node_col, feat_col, n_nodes):
    node_ids = df[node_col].to_numpy(dtype=np.int64)
    feat_ids = df[feat_col].to_numpy(dtype=np.int64)
    n_feats = int(feat_ids.max()) + 1 if feat_ids.size > 0 else 0
    data = np.ones_like(node_ids, dtype=np.float32)
    X = sp.coo_matrix((data, (node_ids, feat_ids)), shape=(n_nodes, n_feats)).tocsr()
    return X


def _load_twitch_musae_dir(base_dir):
    """
    Expected files (typical MUSAE):
      - *edges*.csv: columns [from,to] with node indices (often already 0..N-1)
      - *target*.csv: columns include new_id + mature (bool) (and others)
      - *features*.json OR *features*.csv
    """
    # --- find files ---
    files = os.listdir(base_dir)
    edges_fp = None
    target_fp = None
    feat_json_fp = None
    feat_csv_fp = None

    for fn in files:
        lfn = fn.lower()
        if "edges" in lfn and lfn.endswith(".csv"):
            edges_fp = os.path.join(base_dir, fn)
        if "target" in lfn and lfn.endswith(".csv"):
            target_fp = os.path.join(base_dir, fn)
        if "features" in lfn and lfn.endswith(".json"):
            feat_json_fp = os.path.join(base_dir, fn)
        if "features" in lfn and lfn.endswith(".csv"):
            feat_csv_fp = os.path.join(base_dir, fn)

    if edges_fp is None or target_fp is None:
        raise FileNotFoundError(f"[twitch] edges/target not found in: {base_dir}")

    # --- load target ---
    tgt = pd.read_csv(target_fp)

    # node index column:
    # IMPORTANT: use new_id if present to avoid giant raw IDs exploding n_nodes
    if "new_id" in tgt.columns:
        node_idx_col = "new_id"
    elif "id" in tgt.columns:
        node_idx_col = "id"
    else:
        raise ValueError(f"[twitch] target.csv missing node id column. cols={list(tgt.columns)}")

    node_idx = tgt[node_idx_col].to_numpy(dtype=np.int64)
    n_nodes = int(node_idx.max()) + 1

    # label column: prioritize 'mature' (common), else try 'target'/'label'/'y'
    label_col = None
    for cand in ["mature", "target", "label", "y"]:
        if cand in tgt.columns:
            label_col = cand
            break
    if label_col is None:
        # fallback: pick the first boolean-ish column
        for c in tgt.columns:
            if c == node_idx_col:
                continue
            if tgt[c].dtype == bool:
                label_col = c
                break
    if label_col is None:
        raise ValueError(f"[twitch] cannot find label column in target.csv. cols={list(tgt.columns)}")

    # convert label to {0,1} or int
    y_raw = tgt[label_col]
    if y_raw.dtype == bool:
        y_val = y_raw.astype(np.int64).to_numpy()
    else:
        # handle "True"/"False" strings
        if y_raw.dtype == object:
            y_val = y_raw.astype(str).str.lower().map({"true": 1, "false": 0}).fillna(y_raw).to_numpy(dtype=np.int64)
        else:
            y_val = y_raw.to_numpy(dtype=np.int64)

    labels = -1 * np.ones(n_nodes, dtype=np.int64)
    labels[node_idx] = y_val

    # sanity: unlabeled nodes
    n_unlabeled = int((labels < 0).sum())
    if n_unlabeled > 0:
        # Not fatal, but warn clearly (your current error came from treating this as fatal)
        print(f"[twitch][warn] {n_unlabeled} nodes have no label in target.csv (label=-1).")

    # --- load edges ---
    e = pd.read_csv(edges_fp)
    if not {"from", "to"}.issubset(set(e.columns)):
        raise ValueError(f"[twitch] edges.csv must have columns from,to. cols={list(e.columns)}")

    src = e["from"].to_numpy(dtype=np.int64)
    dst = e["to"].to_numpy(dtype=np.int64)

    # If edges are already in new_id space, they should be < n_nodes.
    # If not, user likely gave raw ids -> then we'd need mapping. We avoid that here.
    if src.max() >= n_nodes or dst.max() >= n_nodes:
        raise ValueError(
            f"[twitch] edge indices exceed n_nodes={n_nodes}. "
            f"Likely you are mixing raw ids and new_id. "
            f"max(from)={src.max()}, max(to)={dst.max()}."
        )

    # build undirected adjacency
    row = np.concatenate([src, dst])
    col = np.concatenate([dst, src])
    data = np.ones_like(row, dtype=np.float32)
    A = sp.coo_matrix((data, (row, col)), shape=(n_nodes, n_nodes)).tocsr()

    # --- load features ---
    X = None

    if feat_json_fp is not None:
        with open(feat_json_fp, "r") as f:
            j = json.load(f)
        # typical: dict[str(node_id)] -> list[int(feature_id)]
        pairs = []
        for k, feat_list in j.items():
            nid = int(k)
            for fid in feat_list:
                pairs.append((nid, int(fid)))
        if len(pairs) == 0:
            X = sp.identity(n_nodes, format="csr", dtype=np.float32)
        else:
            df_pairs = pd.DataFrame(pairs, columns=["node_id", "feature_id"])
            X = _build_sparse_features_from_id_feature_pairs(df_pairs, "node_id", "feature_id", n_nodes)

    elif feat_csv_fp is not None:
        fdf = pd.read_csv(feat_csv_fp)

        # Case 1) long-form pairs: (node_id, feature_id)
        pair_cols = None
        for a, b in [("node_id", "feature_id"), ("id", "feature_id"), ("new_id", "feature_id")]:
            if a in fdf.columns and b in fdf.columns:
                pair_cols = (a, b)
                break

        if pair_cols is not None:
            node_col, feat_col = pair_cols
            # if node_col is raw id but new_id exists somewhere else, this will fail.
            # we assume feature file uses same indexing as edges (0..N-1).
            X = _build_sparse_features_from_id_feature_pairs(fdf, node_col, feat_col, n_nodes)

        else:
            # Case 2) wide numeric matrix (already N x F)
            # Ensure it matches n_nodes
            if len(fdf) != n_nodes:
                raise ValueError(
                    f"[twitch] features.csv looks like wide matrix but rows={len(fdf)} != n_nodes={n_nodes}. "
                    f"Provide (node_id,feature_id) format or json."
                )
            X = sp.csr_matrix(fdf.to_numpy(dtype=np.float32))

    else:
        # no features -> identity
        X = sp.identity(n_nodes, format="csr", dtype=np.float32)

    # convert to torch
    feats = torch.from_numpy(X.toarray()).float()  # n_nodes is small for twitch -> OK
    labels_t = torch.from_numpy(labels).long()

    # adjacency as torch sparse
    A = A.tocoo()
    ei = torch.from_numpy(np.vstack([A.row, A.col]).astype(np.int64))
    av = torch.from_numpy(A.data.astype(np.float32))
    adj = torch.sparse_coo_tensor(ei, av, torch.Size(A.shape)).coalesce()

    return feats, labels_t, adj


# -----------------------------------------------------------------------------
# Facebook100 (.mat) loader: use local_info to create labels/features
# -----------------------------------------------------------------------------
FACEBOOK100_LOCAL_INFO_COLUMNS = {
    "status": 0,
    "student_fac": 0,
    "student_faculty": 0,
    "gender": 1,
    "major": 2,
    "second_major": 3,
    "minor": 3,
    "dorm": 4,
    "house": 4,
    "year": 5,
    "high_school": 6,
    "highschool": 6,
}


def _facebook100_label_col(label_col):
    if isinstance(label_col, str):
        key = label_col.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in FACEBOOK100_LOCAL_INFO_COLUMNS:
            valid = ", ".join(sorted(FACEBOOK100_LOCAL_INFO_COLUMNS.keys()))
            raise ValueError(f"[fb100] unknown local_info label column '{label_col}'. Valid: {valid}")
        return FACEBOOK100_LOCAL_INFO_COLUMNS[key], key
    return int(label_col), str(label_col)


def _remap_labels_contiguous(y):
    uniq = np.unique(y)
    mapping = {old: new for new, old in enumerate(uniq.tolist())}
    remapped = np.array([mapping[v] for v in y.tolist()], dtype=np.int64)
    return remapped, mapping


def _facebook100_localinfo_to_x_y(local_info, label_col=1, drop_label_from_x=True):
    """
    local_info: (N, K) int matrix.
    Common setting (LINKX / Non-Homophily-Large-Scale): label is gender column.
    If some entries are -1 (missing), we keep y=-1 for those nodes.
    X is one-hot over remaining columns (categorical metadata).
    """
    li = np.array(local_info)
    if li.ndim != 2:
        raise ValueError(f"[fb100] local_info must be 2D, got shape={li.shape}")

    N, K = li.shape
    label_col, label_name = _facebook100_label_col(label_col)
    if label_col < 0 or label_col >= K:
        raise ValueError(f"[fb100] invalid label_col={label_col} for local_info shape={li.shape}")

    y, label_mapping = _remap_labels_contiguous(li[:, label_col].astype(np.int64))

    # X: one-hot for each column (excluding label col if requested)
    cols = list(range(K))
    if drop_label_from_x:
        cols = [c for c in cols if c != label_col]

    blocks = []
    for c in cols:
        col = li[:, c].astype(np.int64)

        # treat negative as missing -> keep all-zero for that column
        valid = col >= 0
        if valid.sum() == 0:
            continue

        # remap values to 0..M-1
        uniq = np.unique(col[valid])
        mapper = {v: i for i, v in enumerate(uniq)}
        col_mapped = np.full(N, -1, dtype=np.int64)
        col_mapped[valid] = np.vectorize(mapper.get)(col[valid])

        rows = np.where(valid)[0]
        feats = col_mapped[valid]
        data = np.ones_like(rows, dtype=np.float32)
        M = len(uniq)
        block = sp.coo_matrix((data, (rows, feats)), shape=(N, M)).tocsr()
        blocks.append(block)

    if len(blocks) == 0:
        X = sp.identity(N, format="csr", dtype=np.float32)
    else:
        X = sp.hstack(blocks, format="csr").astype(np.float32)

    return X, y, label_name, label_mapping


# -----------------------------------------------------------------------------
# Dataset wrapper
# -----------------------------------------------------------------------------
class Dataset:
    def __init__(
        self, data, feat_norm=False, adj_norm=False, verbose=True,
        path="./data/", mat_path="./mat_data/",
        train_size=None, val_size=None, test_size=None,
        train_percent=None, val_percent=None, test_percent=None,
        train_examples_per_class=None, val_examples_per_class=None, test_examples_per_class=None,
        add_self_loop=True, split_type="default", split_mode="legacy_random",
        split_index=0, from_npz=False, facebook100_label=None, device="cuda:0"
    ):
        self.path = path
        self.mat_path = mat_path
        self.device = torch.device(device)
        self.single_graph = True
        self.self_loop = add_self_loop
        self.split_type = split_type
        self.split_mode = split_mode
        self.split_index = split_index
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.train_percent = train_percent
        self.val_percent = val_percent
        self.test_percent = test_percent
        self.train_examples_per_class = train_examples_per_class
        self.val_examples_per_class = val_examples_per_class
        self.test_examples_per_class = test_examples_per_class

        self.name = self._map_name(data)
        if facebook100_label is None:
            facebook100_label = "major" if self.name in FB100_MULTI_CLASS_DATASETS else "gender"
        self.facebook100_label = facebook100_label

        # load
        self.prepare_data(self.name, feat_norm, from_npz)

        # dtype/device
        if torch.is_tensor(self.feats):
            self.feats = self.feats.to(dtype=torch.float, device=self.device)
        else:
            self.feats = torch.as_tensor(self.feats, dtype=torch.float, device=self.device)

        self.labels = self.labels.to(dtype=torch.long, device=self.device)

        # adj to device
        self.adj = self.adj.to(self.device)

        # meta
        self.n_nodes = int(self.feats.shape[0])
        self.dim_feats = int(self.feats.shape[1])
        # allow unlabeled (-1) nodes: n_classes from labeled subset
        labeled = self.labels[self.labels >= 0]
        self.n_classes = int(labeled.max().item() + 1) if labeled.numel() > 0 else 0

        # ensure sparse adj & coalesced
        if not self.adj.is_sparse:
            self.adj = self.adj.to_sparse()
        if not self.adj.is_coalesced():
            self.adj = self.adj.coalesce()

        # estimate undirected edges
        self.n_edges = int(self.adj.indices().shape[1] // 2)

        # split
        self.split_data(verbose)

        # self-loop
        if add_self_loop:
            eye = torch.eye(self.adj.shape[0], device=self.device).to_sparse()
            self.adj = (self.adj + eye).coalesce()

        if adj_norm:
            self.adj = normalize(self.adj, add_loop=False)

        if not self.adj.is_coalesced():
            self.adj = self.adj.coalesce()

        self._print_stats()

    def _map_name(self, name):
        name = canonical_dataset_name(name)
        mapping = {
            # planetoid
            "cora": "cora",
            "citeseer": "citeseer",
            "pubmed": "pubmed",

            # linkx / nhls naming
            "twitch-gamer": "twitch-gamers",
            "twitch-gamers": "twitch-gamers",
            "snap-patents": "snap_patents",
            "snap_patents": "snap_patents",
            "arxiv-year": "arxiv-year",
            "arxiv": "arxiv-year",
            "pokec": "pokec",
            "genius": "genius",
            "wiki": "wiki",
            "wiki-cooc": "wiki-cooc",
            "bgp": "bgp",
            "acm-pap": "acm-pap",
            "acm-psp": "acm-psp",
            "acm-papsp": "acm-papsp",
            "imdb-mam": "imdb-mam",
            "imdb-mdm": "imdb-mdm",
            "liar-nspn": "liar-nspn",
            "liar-nsun": "liar-nsun",
            "liar-ncn": "liar-ncn",

            # facebook100 local mats
            "amherst41": "amherst41",
            "johnshopkins55": "johnshopkins55",
            "reed98": "reed98",
            "cornell5": "cornell5",
            "penn94": "penn94",
            "brown11": "brown11",
            "harvard1": "harvard1",
            "yale4": "yale4",
            "duke14": "duke14",
            "princeton12": "princeton12",

            # other pyg
            "deezer-europe": "deezer-europe",
            "deezer": "deezer-europe",
            "facebook-page-page": "facebook-page-page",
            "lastfm-asia": "lastfm-asia",
            "lastfm_asia": "lastfm-asia",

            # Use duplicate-filtered Wikipedia datasets by default.
            "chameleon": "chameleon",
            "chameleon-filtered": "chameleon",
            "chameleon_filtered": "chameleon",
            "chameleon-raw": "chameleon_raw",
            "chameleon_raw": "chameleon_raw",
            "squirrel": "squirrel",
            "squirrel-filtered": "squirrel",
            "squirrel_filtered": "squirrel",
            "squirrel-raw": "squirrel_raw",
            "squirrel_raw": "squirrel_raw",
        }
        return mapping.get(name, name)

    def prepare_data(self, ds_name, feat_norm, from_npz):
        print(f"Loading '{ds_name}'...")

        # --- Arxiv-Year (OGB or local .mat) ---
        if ds_name == "arxiv-year":
            mat_path = os.path.join(self.mat_path, "arxiv-year.mat")
            if os.path.exists(mat_path):
                self._load_mat_generic(mat_path, feat_norm)
            else:
                self._load_ogb_arxiv_year(feat_norm)
            return

        # --- duplicate-filtered Wikipedia datasets ---
        if ds_name in FILTERED_WIKI_FILES:
            self._load_filtered_wiki_npz(ds_name, feat_norm)
            return

        # Explicit opt-in for the old unfiltered variants.
        if ds_name in RAW_WIKI_ALIASES:
            self._load_unfiltered_wiki(RAW_WIKI_ALIASES[ds_name], feat_norm)
            return

        if ds_name == "wiki-cooc":
            self._load_wiki_cooc_npz(feat_norm)
            return

        if ds_name == "wiki":
            self._load_wiki_linkx_pt(feat_norm)
            return

        if ds_name == "bgp":
            self._load_bgp_pathnet(feat_norm)
            return

        if ds_name in GTN_META_PATH_SPECS:
            self._load_gtn_metapath_dataset(ds_name, feat_norm)
            return

        if ds_name in LIAR_META_PATH_SPECS:
            self._load_liar_metapath_dataset(ds_name, feat_norm)
            return

        if ds_name == "electronics":
            self._load_pathnet_triplet(feat_norm, dataset_dir_name="Electronics", display_name="Electronics")
            return

        if ds_name == "nba":
            self._load_pathnet_triplet(feat_norm, dataset_dir_name="Nba", display_name="NBA")
            return

        if ds_name == "facebook-page-page":
            self._load_facebook_page_page_npz(feat_norm)
            return

        # --- Twitch MUSAE csv: twitch-xx ---
        # you call: twitch-de, twitch-en, ...
        if ds_name.startswith("twitch-"):
            self._load_twitch_musae_csv(ds_name, feat_norm)
            return

        # --- Facebook100 local mats: mat_data/facebook100/*.mat ---
        fb_dir = os.path.join(self.mat_path, "facebook100")
        fb_candidates = {
            "amherst41": "Amherst41.mat",
            "johnshopkins55": "Johns Hopkins55.mat",  # note space in filename (your folder)
            "reed98": "Reed98.mat",
            "cornell5": "Cornell5.mat",
            "penn94": "Penn94.mat",
            "brown11": "Brown11.mat",
            "harvard1": "Harvard1.mat",
            "yale4": "Yale4.mat",
            "duke14": "Duke14.mat",
            "princeton12": "Princeton12.mat",
        }
        if ds_name in fb_candidates:
            fp = os.path.join(fb_dir, fb_candidates[ds_name])
            # also try underscore/hyphen variants
            if not os.path.exists(fp):
                fp2 = os.path.join(fb_dir, fb_candidates[ds_name].replace(" ", ""))
                if os.path.exists(fp2):
                    fp = fp2
            if os.path.exists(fp):
                self._load_facebook100_mat(fp, feat_norm)
                return
            # fallback to LINKXDataset if local mat not found
            print(f"[fb100][warn] local mat not found at {fp}. Falling back to PyG LINKXDataset.")
            self._load_pyg_standard(ds_name, feat_norm)
            return

        # --- local .mat (generic) ---
        mat_path = os.path.join(self.mat_path, f"{ds_name}.mat")
        if not os.path.exists(mat_path):
            mat_path = os.path.join(self.mat_path, f"{ds_name.replace('-', '_')}.mat")
        if os.path.exists(mat_path):
            self._load_mat_generic(mat_path, feat_norm)
            return

        mat_path = os.path.join(self.path, f"{ds_name}.mat")
        if not os.path.exists(mat_path):
            mat_path = os.path.join(self.path, f"{ds_name.replace('-', '_')}.mat")
        if os.path.exists(mat_path):
            self._load_mat_generic(mat_path, feat_norm)
            return

        # --- fallback to PyG ---
        print(f"Local file not found. Trying PyG download for {ds_name}...")
        self._load_pyg_standard(ds_name, feat_norm)

    # -------------------------------------------------------------------------
    # loaders
    # -------------------------------------------------------------------------
    def _load_ogb_arxiv_year(self, feat_norm, nclass=5):
        if NodePropPredDataset is None:
            raise ImportError("Install ogb to load ogbn-arxiv")
        dataset = NodePropPredDataset(name="ogbn-arxiv", root=self.path)
        graph = dataset.graph
        self.feats = torch.as_tensor(graph["node_feat"], dtype=torch.float)
        ei = torch.as_tensor(graph["edge_index"], dtype=torch.long)
        self.adj = torch.sparse_coo_tensor(
            ei, torch.ones(ei.shape[1]), (graph["num_nodes"], graph["num_nodes"])
        ).coalesce()

        node_years = graph["node_year"].flatten()
        label = even_quantile_labels(node_years, nclass, verbose=False)
        self.labels = torch.as_tensor(label, dtype=torch.long)
        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    def _load_twitch_musae_csv(self, ds_name, feat_norm):
        # ds_name: twitch-de -> language DE
        lang = ds_name.split("-", 1)[1].upper()
        base_dir = os.path.join(self.mat_path, "twitch", lang)
        if not os.path.isdir(base_dir):
            raise FileNotFoundError(f"[twitch] directory not found: {base_dir}")

        feats, labels, adj = _load_twitch_musae_dir(base_dir)
        self.feats = feats
        self.labels = labels
        self.adj = adj
        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    def _project_root(self):
        release_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        repo_root = os.path.abspath(os.path.join(release_root, ".."))
        if any(
            os.path.exists(os.path.join(repo_root, name))
            for name in ["data", "mat_data", "PathNet", "OpenGSL"]
        ):
            return repo_root
        return release_root

    def _wiki_cooc_candidates(self):
        filenames = ["wiki_cooc.npz", "wiki-cooc.npz"]
        roots = [
            self.path,
            self.mat_path,
            self._project_root(),
            os.path.join(self.path, "OpenGSL"),
            os.path.join(self.path, "Opengsl"),
            os.path.join(self.mat_path, "OpenGSL"),
            os.path.join(self.mat_path, "Opengsl"),
            os.path.join(self._project_root(), "OpenGSL"),
            os.path.join(self._project_root(), "Opengsl"),
        ]
        candidates = []
        for root in roots:
            for filename in filenames:
                candidates.append(os.path.join(root, filename))
        return candidates

    def _wiki_linkx_candidates(self):
        filenames = ["wiki_features2M.pt", "wiki_edges2M.pt", "wiki_views2M.pt"]
        roots = [
            os.path.join(self.path, "Wiki", "raw"),
            os.path.join(self.path, "wiki", "raw"),
            os.path.join(self.path, "Wiki"),
            os.path.join(self.path, "wiki"),
            self.path,
            os.path.join(self._project_root(), "data", "Wiki", "raw"),
            os.path.join(self._project_root(), "data", "wiki", "raw"),
            self._project_root(),
        ]
        candidates = []
        for root in roots:
            entry = {name: os.path.join(root, name) for name in filenames}
            candidates.append(entry)
        return candidates

    def _facebook_page_page_candidates(self):
        filenames = ["facebook.npz", "facebook-page-page.npz", "facebook_page_page.npz"]
        roots = [
            self.path,
            self.mat_path,
            self._project_root(),
            os.path.join(self.path, "FacebookPagePage"),
            os.path.join(self.path, "facebook-page-page"),
            os.path.join(self.path, "facebook_page_page"),
            os.path.join(self._project_root(), "FacebookPagePage"),
            os.path.join(self._project_root(), "facebook-page-page"),
            os.path.join(self._project_root(), "facebook_page_page"),
        ]
        candidates = []
        for root in roots:
            for filename in filenames:
                candidates.append(os.path.join(root, filename))
                candidates.append(os.path.join(root, "raw", filename))
        return candidates

    def _load_wiki_cooc_opengsl(self, feat_norm):
        try:
            import opengsl
        except Exception as exc:
            self._wiki_cooc_opengsl_error = f"{type(exc).__name__}: {exc}"
            return False

        try:
            print("  -> Loading wiki-cooc via OpenGSL")
            dataset = opengsl.data.Dataset("wiki-cooc", n_splits=1, feat_norm=feat_norm)
        except Exception as exc:
            self._wiki_cooc_opengsl_error = f"{type(exc).__name__}: {exc}"
            return False

        candidate_objs = [dataset]
        for attr in ["data", "g", "graph", "dataset", "pyg_data"]:
            candidate = getattr(dataset, attr, None)
            if candidate is not None:
                candidate_objs.append(candidate)

        for candidate in candidate_objs:
            x = None
            y = None
            edge_payload = None

            for attr in ["x", "features", "feat", "node_features"]:
                value = getattr(candidate, attr, None)
                if value is not None:
                    x = value
                    break

            for attr in ["y", "labels", "label", "node_labels"]:
                value = getattr(candidate, attr, None)
                if value is not None:
                    y = value
                    break

            for attr in ["edge_index", "edges", "adj", "A", "graph"]:
                value = getattr(candidate, attr, None)
                if value is not None:
                    edge_payload = value
                    break

            if x is None or y is None or edge_payload is None:
                continue

            self.feats = torch.as_tensor(np.asarray(x), dtype=torch.float)
            self.labels = torch.as_tensor(np.asarray(y).reshape(-1), dtype=torch.long)
            self.adj = _adj_like_to_torch_sparse(edge_payload, int(self.feats.shape[0]))
            if feat_norm:
                self.feats = normalize(self.feats, style="row")
            return True

        raise RuntimeError(
            "OpenGSL is installed, but the wiki-cooc dataset object could not be converted "
            "to the local NoisyGL format automatically."
        )

    def _load_wiki_cooc_npz(self, feat_norm):
        filepath = next((fp for fp in self._wiki_cooc_candidates() if os.path.exists(fp)), None)
        if filepath is None:
            if self._load_wiki_cooc_opengsl(feat_norm):
                return
            expected = "\n".join(f"  - {fp}" for fp in self._wiki_cooc_candidates()[:6])
            opengsl_note = ""
            if hasattr(self, "_wiki_cooc_opengsl_error"):
                opengsl_note = (
                    "\nOpenGSL fallback was attempted but failed in this environment:\n"
                    f"  - {self._wiki_cooc_opengsl_error}\n"
                    "This usually means the installed OpenGSL stack is incompatible with the current "
                    "PyTorch version, so using a local `wiki_cooc.npz` file is the safer path."
                )
            raise FileNotFoundError(
                "wiki-cooc dataset file was not found. Expected a local npz exported "
                "from OpenGSL / Heterophilic_Benchmarks with keys "
                "`node_features`, `node_labels`, `edges`. "
                "If you want automatic loading, install OpenGSL first with "
                "`pip install opengsl`.\n"
                "Checked paths:\n"
                f"{expected}"
                f"{opengsl_note}"
            )

        print(f"  -> Loading wiki-cooc .npz: {filepath}")
        raw = np.load(filepath, mmap_mode="r", allow_pickle=False)
        required = ["node_features", "node_labels", "edges"]
        missing = [key for key in required if key not in raw.files]
        if missing:
            raise KeyError(f"{filepath} is missing keys {missing}. Expected keys: {required}")

        x = np.asarray(raw["node_features"])
        y = np.asarray(raw["node_labels"]).reshape(-1)
        edges = np.asarray(raw["edges"])

        self.feats = torch.as_tensor(x, dtype=torch.float)
        self.labels = torch.as_tensor(y, dtype=torch.long)
        self.adj = _coo_edge_array_to_torch_sparse(edges, int(self.feats.shape[0]))

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    def _load_wiki_linkx_pt(self, feat_norm):
        candidate = None
        for entry in self._wiki_linkx_candidates():
            if all(os.path.exists(path) for path in entry.values()):
                candidate = entry
                break

        if candidate is None:
            expected = []
            for entry in self._wiki_linkx_candidates()[:4]:
                expected.extend(f"  - {path}" for path in entry.values())
            raise FileNotFoundError(
                "wiki dataset files were not found. Expected LINKX raw files "
                "`wiki_features2M.pt`, `wiki_edges2M.pt`, `wiki_views2M.pt`.\n"
                "You can download them with:\n"
                "  python download_external_datasets.py --datasets wiki\n"
                "Checked paths:\n"
                + "\n".join(expected)
            )

        base_dir = os.path.dirname(next(iter(candidate.values())))
        print(f"  -> Loading wiki LINKX raw files: {base_dir}")

        self.feats = torch.load(candidate["wiki_features2M.pt"])
        self.labels = torch.load(candidate["wiki_views2M.pt"]).reshape(-1)
        edges = torch.load(candidate["wiki_edges2M.pt"])
        edge_index = edges if torch.is_tensor(edges) else torch.as_tensor(edges, dtype=torch.long)
        if edge_index.ndim != 2:
            raise ValueError(f"wiki edge tensor must be 2D, got shape={tuple(edge_index.shape)}")
        if edge_index.shape[0] != 2:
            edge_index = edge_index.t().contiguous()

        self.adj = torch.sparse_coo_tensor(
            edge_index.long(),
            torch.ones(edge_index.shape[1], dtype=torch.float32),
            (int(self.feats.shape[0]), int(self.feats.shape[0])),
        ).coalesce()

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    def _load_facebook_page_page_npz(self, feat_norm):
        filepath = next((fp for fp in self._facebook_page_page_candidates() if os.path.exists(fp)), None)
        if filepath is None:
            checked = "\n".join(f"  - {fp}" for fp in self._facebook_page_page_candidates()[:12])
            raise FileNotFoundError(
                "FacebookPagePage dataset file was not found.\n"
                "I confirmed that the installed PyG loader still points to "
                "`https://graphmining.ai/datasets/ptg/facebook.npz`, and that URL currently returns "
                "HTTP 404, so automatic download is disabled here.\n"
                "Please place a local `.npz` file with keys `features`, `target`, `edges` at one of:\n"
                f"{checked}"
            )

        print(f"  -> Loading FacebookPagePage .npz: {filepath}")
        raw = np.load(filepath, mmap_mode="r", allow_pickle=False)
        required = ["features", "target", "edges"]
        missing = [key for key in required if key not in raw.files]
        if missing:
            raise KeyError(
                f"{filepath} is missing keys {missing}. Expected PyG FacebookPagePage keys: {required}."
            )

        x = np.asarray(raw["features"])
        y = np.asarray(raw["target"]).reshape(-1)
        edges = np.asarray(raw["edges"])

        self.feats = torch.as_tensor(x, dtype=torch.float)
        self.labels = torch.as_tensor(y, dtype=torch.long)

        edge_index = torch.as_tensor(edges, dtype=torch.long)
        if edge_index.ndim != 2:
            raise ValueError(f"Expected 2D edge array in {filepath}, got shape={edges.shape}")
        if edge_index.shape[0] != 2:
            if edge_index.shape[1] == 2:
                edge_index = edge_index.t().contiguous()
            else:
                raise ValueError(f"Cannot parse edge array shape={edges.shape} in {filepath}")

        self.adj = torch.sparse_coo_tensor(
            edge_index,
            torch.ones(edge_index.shape[1], dtype=torch.float32),
            torch.Size((int(self.feats.shape[0]), int(self.feats.shape[0]))),
        ).coalesce()

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    def _bgp_candidate_dirs(self):
        return self._pathnet_candidate_dirs("Bgp")

    def _pathnet_candidate_dirs(self, dataset_dir_name):
        roots = [
            self.path,
            self.mat_path,
            self._project_root(),
            os.path.join(self.path, "PathNet"),
            os.path.join(self.mat_path, "PathNet"),
            os.path.join(self._project_root(), "PathNet"),
        ]
        candidates = []
        for root in roots:
            candidates.append(os.path.join(root, "other_data", dataset_dir_name))
            candidates.append(os.path.join(root, "PathNet", "other_data", dataset_dir_name))
            candidates.append(os.path.join(root, dataset_dir_name))
            candidates.append(os.path.join(root, dataset_dir_name.lower()))
            candidates.append(os.path.join(root, dataset_dir_name.upper()))
        return candidates

    def _load_bgp_pathnet(self, feat_norm):
        base_dir = next((fp for fp in self._bgp_candidate_dirs() if os.path.isdir(fp)), None)
        if base_dir is None:
            expected = "\n".join(f"  - {fp}" for fp in self._bgp_candidate_dirs()[:6])
            raise FileNotFoundError(
                "BGP dataset directory was not found. Expected PathNet-style files "
                "`x.npy`, `y.npy`, `edge_index.npy` under `other_data/Bgp`.\n"
                "Checked paths:\n"
                f"{expected}"
            )

        x_path = os.path.join(base_dir, "x.npy")
        y_path = os.path.join(base_dir, "y.npy")
        edge_path = os.path.join(base_dir, "edge_index.npy")
        missing = [fp for fp in [x_path, y_path, edge_path] if not os.path.exists(fp)]
        if missing:
            raise FileNotFoundError(
                f"BGP dataset is missing required files under {base_dir}: {missing}"
            )

        print(f"  -> Loading BGP PathNet files: {base_dir}")
        x = np.load(x_path)
        y = np.load(y_path).reshape(-1)
        edges = np.load(edge_path)

        self.feats = torch.as_tensor(x, dtype=torch.float)
        self.labels = torch.as_tensor(y, dtype=torch.long)
        self.adj = _coo_edge_array_to_torch_sparse(edges, int(self.feats.shape[0]))

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    def _gtn_bundle_candidate_dirs(self, bundle_name):
        bundle_aliases = {bundle_name}
        if bundle_name == "gtn-acm":
            bundle_aliases.update({"acm4GTN", "acm4gtn", "acm"})
        elif bundle_name == "gtn-imdb":
            bundle_aliases.update({"imdb4GTN", "imdb4gtn", "imdb"})

        roots = [
            self.path,
            self.mat_path,
            os.path.join(self.path, "GTN"),
            os.path.join(self.mat_path, "GTN"),
            os.path.join(self.path, "OpenHGNN"),
            os.path.join(self.mat_path, "OpenHGNN"),
        ]

        candidates = []
        for root in roots:
            for alias in bundle_aliases:
                candidates.append(os.path.join(root, alias, "raw"))
                candidates.append(os.path.join(root, alias))

        deduped = []
        seen = set()
        for path in candidates:
            norm = os.path.normpath(path)
            if norm in seen:
                continue
            seen.add(norm)
            deduped.append(path)
        return deduped

    def _load_pickle_compat(self, filepath):
        with open(filepath, "rb") as handle:
            try:
                return pickle.load(handle)
            except Exception:
                handle.seek(0)
                return pickle.load(handle, encoding="latin1")

    def _load_gtn_metapath_dataset(self, ds_name, feat_norm):
        spec = GTN_META_PATH_SPECS[ds_name]
        candidate_dirs = self._gtn_bundle_candidate_dirs(spec["bundle_name"])
        base_dir = next((fp for fp in candidate_dirs if os.path.isdir(fp)), None)
        if base_dir is None:
            expected = "\n".join(f"  - {fp}" for fp in candidate_dirs[:8])
            raise FileNotFoundError(
                f"{spec['display_name']} GTN bundle for `{ds_name}` was not found.\n"
                f"Expected `edges.pkl`, `labels.pkl`, `node_features.pkl` under a directory like "
                f"`{spec['bundle_name']}/raw`.\n"
                f"You can populate it with:\n"
                f"  python download_external_datasets.py --datasets {spec['display_name'].lower()}\n"
                f"Checked paths:\n{expected}"
            )

        edge_path = os.path.join(base_dir, "edges.pkl")
        label_path = os.path.join(base_dir, "labels.pkl")
        feat_path = os.path.join(base_dir, "node_features.pkl")
        missing = [fp for fp in [edge_path, label_path, feat_path] if not os.path.exists(fp)]
        if missing:
            raise FileNotFoundError(
                f"{spec['display_name']} GTN bundle is missing required files under {base_dir}: {missing}"
            )

        print(
            f"  -> Loading {spec['display_name']} GTN files: {base_dir} "
            f"(meta-path {spec['meta_path']})"
        )

        edges = self._load_pickle_compat(edge_path)
        labels = self._load_pickle_compat(label_path)
        node_features = self._load_pickle_compat(feat_path)

        if sp.issparse(node_features):
            node_features = np.asarray(node_features.todense(), dtype=np.float32)
        else:
            node_features = np.asarray(node_features, dtype=np.float32)

        relation_mats = []
        for edge in edges:
            if sp.issparse(edge):
                relation_mats.append(edge.tocsr())
            else:
                relation_mats.append(sp.csr_matrix(edge))

        meta_adj = relation_mats[spec["edge_sequence"][0]]
        for rel_idx in spec["edge_sequence"][1:]:
            meta_adj = meta_adj @ relation_mats[rel_idx]

        split_arrays = [np.asarray(split) for split in labels]
        target_node_ids = np.unique(np.concatenate([split[:, 0].astype(np.int64) for split in split_arrays]))
        target_node_ids.sort()
        local_id = {int(node_id): idx for idx, node_id in enumerate(target_node_ids.tolist())}

        y = -1 * np.ones(target_node_ids.shape[0], dtype=np.int64)
        train_mask = np.zeros(target_node_ids.shape[0], dtype=bool)
        val_mask = np.zeros(target_node_ids.shape[0], dtype=bool)
        test_mask = np.zeros(target_node_ids.shape[0], dtype=bool)
        mask_targets = [train_mask, val_mask, test_mask]
        for split_arr, split_mask in zip(split_arrays, mask_targets):
            for raw_idx, raw_label in split_arr[:, :2].astype(np.int64):
                mapped_idx = local_id[int(raw_idx)]
                y[mapped_idx] = int(raw_label)
                split_mask[mapped_idx] = True

        meta_adj = meta_adj[target_node_ids][:, target_node_ids].tocsr()
        meta_adj.data[:] = 1.0
        meta_adj.setdiag(0)
        meta_adj.eliminate_zeros()
        meta_adj = ((meta_adj + meta_adj.T) > 0).astype(np.float32).tocoo()

        self.feats = torch.from_numpy(node_features[target_node_ids]).float()
        self.labels = torch.from_numpy(y).long()
        self.adj = torch.sparse_coo_tensor(
            torch.from_numpy(np.vstack([meta_adj.row, meta_adj.col]).astype(np.int64)),
            torch.from_numpy(meta_adj.data.astype(np.float32)),
            torch.Size(meta_adj.shape),
        ).coalesce()
        self.g = SimpleNamespace(
            train_mask=torch.from_numpy(train_mask),
            val_mask=torch.from_numpy(val_mask),
            test_mask=torch.from_numpy(test_mask),
        )
        self.gtn_bundle_name = spec["bundle_name"]
        self.gtn_meta_path_name = spec["meta_path"]
        self.gtn_target_type = spec["target_type"]

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    def _load_pathnet_triplet(self, feat_norm, dataset_dir_name, display_name=None):
        display_name = display_name or dataset_dir_name
        candidates = self._pathnet_candidate_dirs(dataset_dir_name)
        base_dir = next((fp for fp in candidates if os.path.isdir(fp)), None)
        if base_dir is None:
            expected = "\n".join(f"  - {fp}" for fp in candidates[:6])
            raise FileNotFoundError(
                f"{display_name} dataset directory was not found. Expected PathNet-style files "
                "`x.npy`, `y.npy`, `edge_index.npy` under "
                f"`other_data/{dataset_dir_name}`.\n"
                f"You can populate it with:\n"
                f"  python download_external_datasets.py --datasets {display_name.lower()}\n"
                f"Checked paths:\n{expected}"
            )

        x_path = os.path.join(base_dir, "x.npy")
        y_path = os.path.join(base_dir, "y.npy")
        edge_path = os.path.join(base_dir, "edge_index.npy")
        missing = [fp for fp in [x_path, y_path, edge_path] if not os.path.exists(fp)]
        if missing:
            raise FileNotFoundError(
                f"{display_name} dataset is missing required files under {base_dir}: {missing}"
            )

        print(f"  -> Loading {display_name} PathNet files: {base_dir}")
        x = np.load(x_path)
        y = np.load(y_path).reshape(-1)
        edges = np.load(edge_path)

        self.feats = torch.as_tensor(x, dtype=torch.float)
        self.labels = torch.as_tensor(y, dtype=torch.long)
        self.adj = _coo_edge_array_to_torch_sparse(edges, int(self.feats.shape[0]))

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    def _liar_candidate_dirs(self):
        roots = [
            os.path.join(self.path, "liar", "raw"),
            os.path.join(self.path, "LIAR", "raw"),
            os.path.join(self.path, "liar"),
            os.path.join(self.path, "LIAR"),
            os.path.join(self._project_root(), "data", "liar", "raw"),
            os.path.join(self._project_root(), "data", "LIAR", "raw"),
            os.path.join(self._project_root(), "liar"),
            os.path.join(self._project_root(), "LIAR"),
        ]
        deduped = []
        seen = set()
        for path in roots:
            norm = os.path.normpath(path)
            if norm in seen:
                continue
            seen.add(norm)
            deduped.append(path)
        return deduped

    def _liar_tokenize(self, text):
        return LIAR_TOKEN_RE.findall(str(text).lower())

    def _liar_normalize_cell(self, value):
        value = "" if value is None else str(value)
        value = value.strip().lower()
        if value in {"", "nan", "none", "null", "unknown", "not available"}:
            return ""
        return value

    def _liar_memberships_from_series(self, series, mode):
        memberships = []
        for raw in series.tolist():
            normalized = self._liar_normalize_cell(raw)
            if not normalized:
                memberships.append([])
                continue
            if mode == "multi":
                parts = re.split(r"[,;/|]+", normalized)
                values = sorted({part.strip() for part in parts if part.strip()})
                memberships.append(values)
            else:
                memberships.append([normalized])
        return memberships

    def _liar_hashed_text_features(self, texts, dim=1024):
        n = len(texts)
        if n == 0:
            return np.zeros((0, dim), dtype=np.float32)

        feats = np.zeros((n, dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = self._liar_tokenize(text)
            if not tokens:
                continue
            for token in tokens:
                digest = hashlib.md5(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                feats[row_idx, bucket] += sign
            norm = np.linalg.norm(feats[row_idx])
            if norm > 0:
                feats[row_idx] /= norm
        return feats

    def _liar_build_adjacency(self, memberships, n_nodes):
        rows = []
        cols = []
        group_to_col = {}
        for node_idx, values in enumerate(memberships):
            for value in values:
                group_col = group_to_col.setdefault(value, len(group_to_col))
                rows.append(node_idx)
                cols.append(group_col)

        if not rows:
            return sp.coo_matrix((n_nodes, n_nodes), dtype=np.float32)

        membership = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (np.asarray(rows), np.asarray(cols))),
            shape=(n_nodes, len(group_to_col)),
        )
        adj = (membership @ membership.T).tocsr()
        adj.setdiag(0)
        adj.eliminate_zeros()
        adj.data[:] = 1.0
        return adj.tocoo()

    def _load_liar_metapath_dataset(self, ds_name, feat_norm):
        spec = LIAR_META_PATH_SPECS[ds_name]
        candidate_dirs = self._liar_candidate_dirs()
        base_dir = next((fp for fp in candidate_dirs if os.path.isdir(fp)), None)
        if base_dir is None:
            expected = "\n".join(f"  - {fp}" for fp in candidate_dirs[:8])
            raise FileNotFoundError(
                f"{spec['display_name']} raw files for `{ds_name}` were not found.\n"
                "Expected `train.tsv`, `valid.tsv`, `test.tsv` under a directory like `data/liar/raw`.\n"
                "You can populate it with:\n"
                "  python download_external_datasets.py --datasets liar\n"
                f"Checked paths:\n{expected}"
            )

        split_files = {
            "train": os.path.join(base_dir, "train.tsv"),
            "valid": os.path.join(base_dir, "valid.tsv"),
            "test": os.path.join(base_dir, "test.tsv"),
        }
        missing = [path for path in split_files.values() if not os.path.exists(path)]
        if missing:
            raise FileNotFoundError(
                f"LIAR raw bundle is missing required TSV files under {base_dir}: {missing}"
            )

        print(
            f"  -> Loading {spec['display_name']} raw files: {base_dir} "
            f"(meta-path {spec['meta_path']})"
        )

        columns = [
            "id",
            "label",
            "statement",
            "subject",
            "speaker",
            "job_title",
            "state_info",
            "party_affiliation",
            "barely_true_counts",
            "false_counts",
            "half_true_counts",
            "mostly_true_counts",
            "pants_on_fire_counts",
            "context",
        ]

        frames = []
        split_names = []
        for split_name in ["train", "valid", "test"]:
            df = pd.read_csv(
                split_files[split_name],
                sep="\t",
                header=None,
                names=columns,
                keep_default_na=False,
            )
            frames.append(df)
            split_names.extend([split_name] * len(df))

        df = pd.concat(frames, axis=0, ignore_index=True)
        n_nodes = len(df)
        label_map = {name: idx for idx, name in enumerate(LIAR_LABELS)}
        mapped_labels = df["label"].astype(str).str.strip().str.lower().map(label_map)
        if mapped_labels.isna().any():
            bad = sorted(df.loc[mapped_labels.isna(), "label"].astype(str).str.strip().unique().tolist())
            raise ValueError(f"Unexpected LIAR labels found: {bad}")
        labels = mapped_labels.to_numpy(dtype=np.int64, copy=True)

        memberships = self._liar_memberships_from_series(df[spec["field"]], spec["field_mode"])
        adj = self._liar_build_adjacency(memberships, n_nodes)
        feats = self._liar_hashed_text_features(df["statement"].tolist(), dim=1024)

        self.feats = torch.from_numpy(feats).float()
        self.labels = torch.from_numpy(labels).long()
        self.adj = torch.sparse_coo_tensor(
            torch.from_numpy(np.vstack([adj.row, adj.col]).astype(np.int64)),
            torch.from_numpy(adj.data.astype(np.float32)),
            torch.Size(adj.shape),
        ).coalesce()
        split_names = np.asarray(split_names)
        self.g = SimpleNamespace(
            train_mask=torch.from_numpy(split_names == "train"),
            val_mask=torch.from_numpy(split_names == "valid"),
            test_mask=torch.from_numpy(split_names == "test"),
        )
        self.liar_meta_path_name = spec["meta_path"]
        self.liar_field_name = spec["field"]

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    def _load_facebook100_mat(self, filepath, feat_norm):
        print(f"  -> Loading Facebook100 .mat: {filepath}")
        mat, backend = _load_mat_any(filepath)

        # --- adjacency ---
        if _mat_has(mat, "A"):
            A_raw = _mat_get_array(mat, "A", backend)
        elif _mat_has(mat, "adj"):
            A_raw = _mat_get_array(mat, "adj", backend)
        else:
            raise KeyError(f"[fb100] No adjacency key (A/adj) in mat: {filepath}")

        # ✅ robust sparse conversion
        A = _as_scipy_sparse(A_raw).tocoo()

        ei = np.vstack([A.row, A.col]).astype(np.int64)
        ev = A.data.astype(np.float32)
        self.adj = torch.sparse_coo_tensor(
            torch.from_numpy(ei), torch.from_numpy(ev), torch.Size(A.shape)
        ).coalesce()

        # --- local_info -> X,y ---
        if not _mat_has(mat, "local_info"):
            raise KeyError(f"[fb100] No local_info in mat: {filepath}")
        local_info = _mat_get_array(mat, "local_info", backend)

        X_sp, y_np, label_name, label_mapping = _facebook100_localinfo_to_x_y(
            local_info,
            label_col=self.facebook100_label,
            drop_label_from_x=True,
        )
        self.feats = torch.from_numpy(X_sp.toarray()).float()
        self.labels = torch.from_numpy(y_np).long()
        self.facebook100_label_name = label_name
        self.facebook100_label_mapping = label_mapping
        print(
            f"  -> Facebook100 label: {label_name} "
            f"(local_info col={_facebook100_label_col(self.facebook100_label)[0]}, "
            f"classes={len(label_mapping)})"
        )

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

        if backend == "h5py":
            mat.close()


    def _filtered_wiki_candidates(self, filename):
        stem = filename[:-4] if filename.endswith(".npz") else filename
        return [
            os.path.join(self.mat_path, filename),
            os.path.join(self.mat_path, "filtered_wikipedia", filename),
            os.path.join(self.path, filename),
            os.path.join(self.path, "filtered_wikipedia", filename),
            os.path.join(self.path, stem, "raw", filename),
        ]

    def _get_filtered_wiki_npz_path(self, ds_name):
        filename = FILTERED_WIKI_FILES[ds_name]
        for filepath in self._filtered_wiki_candidates(filename):
            if os.path.exists(filepath):
                return filepath

        target_dir = os.path.join(self.path, "filtered_wikipedia")
        os.makedirs(target_dir, exist_ok=True)
        target_path = os.path.join(target_dir, filename)
        url = f"{FILTERED_WIKI_URL_BASE}/{filename}"

        print(f"  -> Downloading filtered Wikipedia dataset: {url}")
        try:
            urllib.request.urlretrieve(url, target_path)
        except Exception as exc:
            raise FileNotFoundError(
                f"Could not find or download {filename}. Put the file at "
                f"{target_path} manually, or check network access to {url}."
            ) from exc
        return target_path

    def _load_filtered_wiki_npz(self, ds_name, feat_norm):
        filepath = self._get_filtered_wiki_npz_path(ds_name)
        print(f"  -> Loading filtered Wikipedia .npz: {filepath}")

        raw = np.load(filepath, mmap_mode="r", allow_pickle=False)
        required = ["node_features", "node_labels", "edges"]
        missing = [key for key in required if key not in raw.files]
        if missing:
            raise KeyError(
                f"{filepath} is missing keys {missing}. Expected Yandex "
                f"heterophilous-graphs npz keys: {required}."
            )

        x = np.asarray(raw["node_features"])
        y = np.asarray(raw["node_labels"]).reshape(-1)
        edges = np.asarray(raw["edges"])

        self.feats = torch.as_tensor(x, dtype=torch.float)
        self.labels = torch.as_tensor(y, dtype=torch.long)

        edge_index = torch.as_tensor(edges, dtype=torch.long)
        if edge_index.ndim != 2:
            raise ValueError(f"Expected 2D edge array in {filepath}, got shape={edges.shape}")
        if edge_index.shape[0] != 2:
            if edge_index.shape[1] == 2:
                edge_index = edge_index.t().contiguous()
            else:
                raise ValueError(f"Cannot parse edge array shape={edges.shape} in {filepath}")

        n_nodes = int(self.feats.shape[0])
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        adj = torch.sparse_coo_tensor(
            edge_index,
            torch.ones(edge_index.shape[1], dtype=torch.float32),
            torch.Size((n_nodes, n_nodes)),
        ).coalesce()
        self.adj = torch.sparse_coo_tensor(
            adj.indices(),
            torch.ones(adj.indices().shape[1], dtype=torch.float32),
            adj.shape,
        ).coalesce()

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    def _load_unfiltered_wiki(self, raw_name, feat_norm):
        for base_dir in [self.mat_path, self.path]:
            for filename in [f"{raw_name}.mat", f"{raw_name.replace('-', '_')}.mat"]:
                filepath = os.path.join(base_dir, filename)
                if os.path.exists(filepath):
                    self._load_mat_generic(filepath, feat_norm)
                    return

        print(f"Local unfiltered file not found. Trying PyG download for {raw_name}...")
        self._load_pyg_standard(raw_name, feat_norm)

    def _load_mat_generic(self, filepath, feat_norm):
        print(f"  -> Loading .mat: {filepath}")
        mat, backend = _load_mat_any(filepath)

        # adjacency
        if _mat_has(mat, "edge_index"):
            ei = _mat_get_array(mat, "edge_index", backend)
            ei = np.array(ei)
            if ei.shape[0] != 2:
                ei = ei.T
            n = int(ei.max()) + 1
            self.adj = torch.sparse_coo_tensor(
                torch.from_numpy(ei.astype(np.int64)),
                torch.ones(ei.shape[1], dtype=torch.float32),
                torch.Size((n, n)),
            ).coalesce()

        elif _mat_has(mat, "A"):
            A_raw = mat["A"]  # ✅ raw (do NOT np.array here)
            A = _as_scipy_sparse(A_raw).tocoo()
            ei = np.vstack([A.row, A.col]).astype(np.int64)
            ev = A.data.astype(np.float32)
            self.adj = torch.sparse_coo_tensor(
                torch.from_numpy(ei), torch.from_numpy(ev), torch.Size(A.shape)
            ).coalesce()

        elif _mat_has(mat, "adj"):
            A_raw = mat["adj"]  # ✅ raw (do NOT np.array here)
            A = _as_scipy_sparse(A_raw).tocoo()
            ei = np.vstack([A.row, A.col]).astype(np.int64)
            ev = A.data.astype(np.float32)
            self.adj = torch.sparse_coo_tensor(
                torch.from_numpy(ei), torch.from_numpy(ev), torch.Size(A.shape)
            ).coalesce()

        else:
            raise KeyError(f"No adjacency key in mat: {filepath}")

        # features
        feat_key = None
        for k in ["node_feat", "features", "X", "x"]:
            if _mat_has(mat, k):
                feat_key = k
                break

        if feat_key is not None:
            raw_feat = _mat_get_array(mat, feat_key, backend)
            if sp.issparse(raw_feat):
                raw_feat = np.asarray(raw_feat.todense(), dtype=np.float32)
            else:
                raw_feat = np.asarray(raw_feat, dtype=np.float32)
            self.feats = torch.from_numpy(raw_feat)
        else:
            self.feats = torch.eye(self.adj.shape[0], dtype=torch.float)

        # labels (more keys than before)
        label_key = None
        for k in ["label", "labels", "y", "Y", "gnd", "years", "target"]:
            if _mat_has(mat, k):
                label_key = k
                break

        if label_key is None:
            raise KeyError(f"No label key in mat: {filepath} (tried label/labels/y/Y/gnd/years/target)")

        y = _mat_get_array(mat, label_key, backend)
        y = np.asarray(y).reshape(-1)
        self.labels = torch.tensor(y, dtype=torch.long)

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

        if backend == "h5py":
            mat.close()

    def _load_pyg_standard(self, name, feat_norm):
        dataset = pyg_load_dataset(name, path=self.path)
        data = dataset[0]
        self.g = data
        self.feats = data.x
        if not isinstance(self.feats, torch.Tensor):
            self.feats = torch.as_tensor(self.feats)
        # for safety: if sparse, densify only if size is reasonable
        if self.feats.layout != torch.strided:
            # typical pyg sparse x isn't huge here; if it is huge, your model won't handle nn.Linear anyway
            self.feats = self.feats.to_dense()

        self.labels = data.y.squeeze()

        self.adj = torch.sparse_coo_tensor(
            data.edge_index,
            torch.ones(data.edge_index.shape[1], dtype=torch.float32),
            (data.num_nodes, data.num_nodes),
        ).coalesce()

        if feat_norm:
            self.feats = normalize(self.feats, style="row")

    # -------------------------------------------------------------------------
    # split / stats
    # -------------------------------------------------------------------------
    def _print_stats(self):
        print(
            f"Dataset: {self.name} | Nodes: {self.n_nodes} | "
            f"Edges: {int(self.n_edges)} | Classes: {self.n_classes} | Feats: {self.dim_feats}"
        )

    def _split_labels_and_indices(self):
        labels_np = self.labels.detach().cpu().numpy()
        labeled_indices = np.where(labels_np >= 0)[0]
        if labeled_indices.size == 0:
            raise ValueError(f"Dataset {self.name} has no labeled nodes for splitting.")
        return labels_np, labeled_indices, labels_np[labeled_indices]

    def _get_split_from_labeled_nodes(self, **kwargs):
        _, labeled_indices, labeled_labels = self._split_labels_and_indices()
        train_sub, val_sub, test_sub = get_split(labeled_labels, **kwargs)
        train_indices = labeled_indices[np.asarray(train_sub, dtype=np.int64)]
        val_indices = labeled_indices[np.asarray(val_sub, dtype=np.int64)]
        test_indices = labeled_indices[np.asarray(test_sub, dtype=np.int64)]
        return train_indices, val_indices, test_indices

    def _resolve_mask_indices(self, mask, split_name):
        if mask is None:
            raise ValueError(f"Dataset {self.name} has no {split_name}_mask for split_type=default.")

        if mask.dim() == 1:
            active_mask = mask
            split_desc = "single split"
        elif mask.dim() == 2:
            n_splits = mask.shape[1]
            split_col = int(self.split_index) % n_splits
            active_mask = mask[:, split_col]
            split_desc = f"split column {split_col}/{n_splits - 1}"
        else:
            raise ValueError(
                f"Dataset {self.name} has unsupported {split_name}_mask shape {tuple(mask.shape)}."
            )

        indices = torch.nonzero(active_mask.bool(), as_tuple=False).view(-1).cpu().numpy()
        return indices, split_desc

    def split_data(self, verbose=True):
        self.train_masks = None
        self.val_masks = None
        self.test_masks = None

        if self.split_mode == "legacy_random":
            labels_np, labeled_indices, _ = self._split_labels_and_indices()
            n_labeled = labeled_indices.size
            if verbose:
                n_unlabeled = int((labels_np < 0).sum())
                print(
                    f"Dataset {self.name}: Using legacy 60/20/20 random split "
                    f"over {n_labeled} labeled nodes"
                    + (f" ({n_unlabeled} unlabeled ignored)." if n_unlabeled > 0 else ".")
                )

            train_size = int(n_labeled * 0.60)
            val_size = int(n_labeled * 0.20)
            self.train_masks, self.val_masks, self.test_masks = self._get_split_from_labeled_nodes(
                train_size=train_size,
                val_size=val_size,
                test_size=None,
            )
            return

        if self.split_mode != "config":
            raise ValueError(
                f"Unsupported split_mode={self.split_mode}. "
                "Expected one of ['legacy_random', 'config']."
            )

        if self.split_type == "default":
            if not hasattr(self, "g"):
                raise ValueError(
                    f"Dataset {self.name} cannot use split_type=default because raw PyG masks are unavailable."
                )

            train_indices, train_type = self._resolve_mask_indices(getattr(self.g, "train_mask", None), "train")
            val_indices, val_type = self._resolve_mask_indices(getattr(self.g, "val_mask", None), "val")
            test_indices, test_type = self._resolve_mask_indices(getattr(self.g, "test_mask", None), "test")

        elif self.split_type == "percent":
            _, labeled_indices, _ = self._split_labels_and_indices()
            n_labeled = labeled_indices.size

            if self.train_size is not None:
                train_size = int(self.train_size)
                train_type = "specified"
            elif self.train_percent is not None:
                train_size = int(n_labeled * float(self.train_percent))
                train_type = f"{float(self.train_percent) * 100:.1f}% of labeled nodes"
            else:
                raise ValueError(
                    "Split error: split_type=percent requires train_size or train_percent."
                )

            if self.val_size is not None:
                val_size = int(self.val_size)
                val_type = "specified"
            elif self.val_percent is not None:
                val_size = int(n_labeled * float(self.val_percent))
                val_type = f"{float(self.val_percent) * 100:.1f}% of labeled nodes"
            else:
                raise ValueError(
                    "Split error: split_type=percent requires val_size or val_percent."
                )

            if self.test_size is not None:
                test_size = int(self.test_size)
                test_type = "specified"
            elif self.test_percent is not None:
                test_size = int(n_labeled * float(self.test_percent))
                test_type = f"{float(self.test_percent) * 100:.1f}% of labeled nodes"
            else:
                test_size = None
                test_type = "remaining labeled nodes"

            train_indices, val_indices, test_indices = self._get_split_from_labeled_nodes(
                train_size=train_size,
                val_size=val_size,
                test_size=test_size,
            )

        elif self.split_type == "samples_per_class":
            train_size = None
            val_size = None
            test_size = None

            if self.train_examples_per_class is not None:
                train_examples_per_class = int(self.train_examples_per_class)
                train_type = f"{train_examples_per_class} nodes per class"
            elif self.train_size is not None:
                train_examples_per_class = None
                train_size = int(self.train_size)
                train_type = "specified"
            else:
                raise ValueError(
                    "Split error: split_type=samples_per_class requires train_examples_per_class or train_size."
                )

            if self.val_examples_per_class is not None:
                val_examples_per_class = int(self.val_examples_per_class)
                val_type = f"{val_examples_per_class} nodes per class"
            elif self.val_size is not None:
                val_examples_per_class = None
                val_size = int(self.val_size)
                val_type = "specified"
            else:
                raise ValueError(
                    "Split error: split_type=samples_per_class requires val_examples_per_class or val_size."
                )

            if self.test_examples_per_class is not None:
                test_examples_per_class = int(self.test_examples_per_class)
                test_type = f"{test_examples_per_class} nodes per class"
            elif self.test_size is not None:
                test_examples_per_class = None
                test_size = int(self.test_size)
                test_type = "specified"
            else:
                test_examples_per_class = None
                test_type = "remaining labeled nodes"

            train_indices, val_indices, test_indices = self._get_split_from_labeled_nodes(
                train_examples_per_class=train_examples_per_class,
                val_examples_per_class=val_examples_per_class,
                test_examples_per_class=test_examples_per_class,
                train_size=train_size,
                val_size=val_size,
                test_size=test_size,
            )

        else:
            raise ValueError(f"Split error: split_type={self.split_type} not implemented.")

        self.train_masks = train_indices
        self.val_masks = val_indices
        self.test_masks = test_indices

        if verbose:
            print(
                f"Dataset {self.name}: Using configured split mode "
                f"(split_type={self.split_type}, split_mode={self.split_mode})."
            )
            print(
                "----Split statistics------'\n"
                f"                #Train samples {len(self.train_masks)} ({train_type})\n"
                f"                #Val samples {len(self.val_masks)} ({val_type})\n"
                f"                #Test samples {len(self.test_masks)} ({test_type})"
            )


# -----------------------------------------------------------------------------
# PyG dataset factory
# -----------------------------------------------------------------------------
def pyg_load_dataset(name, path="./data/"):
    name = str(name)

    # normalize name
    low = name.lower()

    # Planetoid
    planetoid_dic = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}
    if low in planetoid_dic:
        return Planetoid(root=path, name=planetoid_dic[low])

    # Amazon / Coauthor
    if low in ["amazoncom", "amazon-computers", "computers"]:
        return Amazon(root=path, name="Computers")
    if low in ["amazonpho", "amazon-photo", "photo"]:
        return Amazon(root=path, name="Photo")
    if low in ["coauthorcs", "cs"]:
        return Coauthor(root=path, name="CS")
    if low in ["coauthorph", "physics"]:
        return Coauthor(root=path, name="Physics")

    # WikiCS
    if low in ["wikics"]:
        return WikiCS(root=os.path.join(path, "WikiCS"))

    # WikipediaNetwork / WebKB / Actor
    if low in ["chameleon", "squirrel", "crocodile"]:
        return WikipediaNetwork(root=path, name=low.capitalize())
    if low in ["cornell", "texas", "wisconsin"]:
        return WebKB(root=path, name=low.capitalize())
    if low in ["actor"]:
        return Actor(root=os.path.join(path, "Actor"))

    # LastFM Asia (feature meaningful, heterophily-ish)
    if low in ["lastfm-asia", "lastfm_asia", "lastfmasia"]:
        return LastFMAsia(root=os.path.join(path, "LastFMAsia"))  # PyG class :contentReference[oaicite:2]{index=2}

    # Facebook Page-Page
    if low in [
        "facebookpagepage",
        "facebook-pagepage",
        "facebook-page-page",
        "facebook_page_page",
    ]:
        return FacebookPagePage(root=os.path.join(path, "FacebookPagePage"))

    # AttributedGraphDataset (flickr/blogcatalog)
    if low in ["blogcatalog", "flickr"]:
        return AttributedGraphDataset(root=path, name=low)

    # HeterophilousGraphDataset
    if low in ["amazon-ratings", "roman-empire", "minesweeper", "tolokers", "questions"]:
        # PyG expects CamelCase names
        dic = {
            "amazon-ratings": "Amazon-ratings",
            "roman-empire": "Roman-empire",
            "minesweeper": "Minesweeper",
            "tolokers": "Tolokers",
            "questions": "Questions",
        }
        return HeterophilousGraphDataset(root=path, name=dic[low])

    # DeezerEurope
    if low in ["deezer", "deezer-europe", "deezer_europe"]:
        return DeezerEurope(root=os.path.join(path, "DeezerEurope"))

    # LINKX datasets (Non-Homophily Large-Scale): genius, wiki, pokec, snap-patents, twitch-gamers, fb100 subsets, etc. :contentReference[oaicite:3]{index=3}
    linkx_names = {
        "genius": "Genius",
        "wiki": "Wiki",
        "pokec": "Pokec",
        "snap_patents": "Snap-Patents",
        "snap-patents": "Snap-Patents",
        "twitch-gamers": "Twitch-Gamers",
        "twitch-gamer": "Twitch-Gamers",
        "penn94": "Penn94",
        "reed98": "Reed98",
        "amherst41": "Amherst41",
        "cornell5": "Cornell5",
        "johnshopkins55": "JohnsHopkins55",
    }
    if low in linkx_names:
        return LINKXDataset(root=path, name=linkx_names[low])

    # CitationFull (dblp)
    if low in ["dblp"]:
        return CitationFull(root=path, name="DBLP")

    # fallback
    return TUDataset(root=path, name=name)
