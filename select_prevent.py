"""Select by validation only and isolate the effect of the activation window."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from final_rollouts import bank
from survival_policy import load, PAIRED, FINAL, WINDOW
from train_final import validate
from train_prevent import partition, SEEDS, validation_data


def select(root):
    parent, states, ids, first = bank(root/"bank.npz", 210)
    _, valid = partition(ids, first, SEEDS[0])
    args = validation_data(states[valid])
    paths = {"parent": Path("runs_final/fit/42/best.npz")}
    paths.update({str(seed): root/str(seed)/"fit/best.npz" for seed in SEEDS})
    report = {}
    for name, path in paths.items():
        w = load(path)
        if not np.array_equal(w[:PAIRED], parent):
            raise ValueError("Changed early policy")
        if name == "parent":
            if len(w) != FINAL:
                raise ValueError("Expected eight-apple baseline")
            w = np.r_[w, 12.]
        elif len(w) != WINDOW or w[-1] != 12:
            raise ValueError("Expected twelve-apple candidate")
        info = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for window in (8, 12):
            w[-1] = window
            wins, crashes, steps = validate(w, *args)
            info[str(window)] = dict(wins=wins, collisions=crashes, steps=steps,
                                     value=wins-2*crashes-steps/40)
        report[name] = info
        print(name, info, flush=True)
    primary = max(map(str, SEEDS), key=lambda key: report[key]["12"]["value"])
    result = dict(primary=primary, boards=int(valid.sum()), games=len(args[-1]), fits=report)
    with (root/"selection.json").open("x") as f:
        json.dump(result, f, indent=2)
    print("Selected", primary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=Path("runs_prevent"), nargs="?")
    select(parser.parse_args().root)
