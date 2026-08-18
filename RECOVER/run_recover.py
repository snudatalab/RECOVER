import argparse
import os

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from predictor.recover_Predictor import recover_Predictor
from utils.dataloader import Dataset, canonical_dataset_name
from utils.labelnoise import label_process
from utils.tools import load_conf, setup_seed


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
RELEASE_ROOT = BASE_DIR
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone RECOVER runner.")
    parser.add_argument("--dataset", type=str, default="cora")
    parser.add_argument(
        "--noise_type",
        type=str,
        default="structure",
        choices=["clean", "uniform", "pair", "random", "instance", "structure"],
    )
    parser.add_argument("--noise_rate", type=float, default=0.3)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument(
        "--split_mode",
        type=str,
        default="legacy_random",
        choices=["legacy_random", "config"],
    )
    parser.add_argument("--split_index", type=int, default=0)
    parser.add_argument("--data_path", type=str, default=os.path.join(REPO_ROOT, "data"))
    parser.add_argument("--mat_path", type=str, default=os.path.join(REPO_ROOT, "mat_data"))
    return parser.parse_args()


def _load_model_conf(dataset_name):
    conf_path = os.path.join(RELEASE_ROOT, "config", "recover", f"recover_{dataset_name}.yaml")
    return load_conf(path=conf_path)


def main():
    args = parse_args()
    args.dataset = canonical_dataset_name(args.dataset)
    print(args)

    setup_seed(args.seed)
    data_conf = load_conf(path=os.path.join(RELEASE_ROOT, "config", "_dataset", f"{args.dataset}.yaml"))
    model_conf = _load_model_conf(args.dataset)

    data = Dataset(
        args.dataset,
        path=args.data_path,
        mat_path=args.mat_path,
        feat_norm=data_conf.norm["feat_norm"],
        adj_norm=data_conf.norm["adj_norm"],
        train_size=data_conf.split["train_size"],
        val_size=data_conf.split["val_size"],
        test_size=data_conf.split["test_size"],
        train_percent=data_conf.split["train_percent"],
        val_percent=data_conf.split["val_percent"],
        test_percent=data_conf.split["test_percent"],
        train_examples_per_class=data_conf.split["train_examples_per_class"],
        val_examples_per_class=data_conf.split["val_examples_per_class"],
        test_examples_per_class=data_conf.split["test_examples_per_class"],
        add_self_loop=data_conf.modify["add_self_loop"],
        from_npz=data_conf.modify["from_npz_largest_component"],
        split_type=data_conf.split["split_type"],
        split_mode=args.split_mode,
        split_index=args.split_index,
        device=args.device,
    )

    noise_adj = data.adj if args.noise_type == "structure" else None
    data.noisy_label, modified_mask = label_process(
        labels=data.labels,
        features=data.feats,
        n_classes=data.n_classes,
        noise_type=args.noise_type,
        noise_rate=args.noise_rate,
        random_seed=args.seed,
        debug=True,
        adj=noise_adj,
    )

    model_conf.model["n_feat"] = data.dim_feats
    model_conf.model["n_classes"] = data.n_classes
    model_conf.training["debug"] = True

    predictor = recover_Predictor(model_conf, data, args.device)
    predictor.modified_mask = modified_mask
    print(predictor.train())


if __name__ == "__main__":
    main()
