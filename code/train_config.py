import argparse


TRAIN_CONFIG = {
    # Runtime
    "cuda": 0,
    "seed": 42,
    "graphs_path": "./heterograph_with_reverse.bin",

    # Training
    "n_epoch": 500,
    "lr": 0.0005,
    "weight_decay": 1e-4,
    "clip": 2.0,

    # Model
    "n_inp": 256,
    "n_hid": 256,
    "n_layers": 3,
    "n_heads": 4,

    # Negative sampling
    "k_neg": 1,
    "k_neg_test": 1,

    # Decoder
    "dot_scale": 10.0,

    # Logging
    "comments": "None",
    "log_path": "./logs",
    "log_file": "",
    "print_score_stats": False,
}


def str2bool(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() in ("yes", "true", "t", "1")


ARG_SPECS = [
    ("--cuda", {"type": int, "default": TRAIN_CONFIG["cuda"], "help": "cuda device index"}),
    ("--seed", {"type": int, "default": TRAIN_CONFIG["seed"], "help": "random seed"}),
    ("--graphs_path", {"type": str, "default": TRAIN_CONFIG["graphs_path"], "help": "path to the saved DGL graph"}),

    ("--n_epoch", {"type": int, "default": TRAIN_CONFIG["n_epoch"], "help": "number of epochs per fold"}),
    ("--lr", {"type": float, "default": TRAIN_CONFIG["lr"], "help": "learning rate"}),
    ("--weight_decay", {"type": float, "default": TRAIN_CONFIG["weight_decay"], "help": "AdamW weight decay"}),
    ("--clip", {"type": float, "default": TRAIN_CONFIG["clip"], "help": "gradient clipping norm"}),

    ("--n_inp", {"type": int, "default": TRAIN_CONFIG["n_inp"], "help": "input embedding size"}),
    ("--n_hid", {"type": int, "default": TRAIN_CONFIG["n_hid"], "help": "hidden size"}),
    ("--n_layers", {"type": int, "default": TRAIN_CONFIG["n_layers"], "help": "number of GNN layers"}),
    ("--n_heads", {"type": int, "default": TRAIN_CONFIG["n_heads"], "help": "number of attention heads"}),

    ("--k_neg", {"type": int, "default": TRAIN_CONFIG["k_neg"], "help": "negative samples per positive edge for training"}),
    ("--k_neg_test", {"type": int, "default": TRAIN_CONFIG["k_neg_test"], "help": "negative samples per positive edge for validation"}),

    ("--dot_scale", {"type": float, "default": TRAIN_CONFIG["dot_scale"], "help": "fixed scale for normalized dot decoder"}),

    ("--comments", {"type": str, "default": TRAIN_CONFIG["comments"], "help": "comments for this training run"}),
    ("--log_path", {"type": str, "default": TRAIN_CONFIG["log_path"], "help": "log file directory"}),
    ("--log_file", {"type": str, "default": TRAIN_CONFIG["log_file"], "help": "log file name without .log suffix"}),
    ("--print_score_stats", {"type": str2bool, "default": TRAIN_CONFIG["print_score_stats"], "help": "print train/eval logit statistics"}),
]


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Train Rad-HGNN with 5-fold circRNA-drug cross validation."
    )
    for name, kwargs in ARG_SPECS:
        parser.add_argument(name, **kwargs)
    return parser


def parse_train_args():
    return build_arg_parser().parse_args()
