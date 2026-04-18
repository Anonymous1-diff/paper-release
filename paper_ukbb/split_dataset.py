import argparse
import os, json, random, time
from pathlib import Path

def parse_pid(fname: str) -> str:
    """
    约定: 'MR_<pid>_xxx.pt' 取 <pid> 作为病人编号。
    """
    name = Path(fname).name
    assert name.startswith("MR_"), f"文件名不符合约定: {name}"
    rest = name[len("MR_"):]          # "<pid>_xxx.pt"
    pid = rest.split("_", 1)[0]       # "<pid>"
    return pid

def create_split_json(cache_dir, out_json,
                      val_ratio=0.1, test_ratio=0.1, seed=2025,
                      exts=(".pt",)):
    cache_dir = Path(cache_dir)
    files = sorted([str(p) for ext in exts for p in cache_dir.glob(f"MR_*{ext}")])
    if not files:
        raise RuntimeError(f"在 {cache_dir} 没找到 MR_*{exts} 文件")

    # 收集 pid -> files
    pid2files = {}
    for f in files:
        pid = parse_pid(f)
        pid2files.setdefault(pid, []).append(f)

    pids = list(pid2files.keys())
    random.Random(seed).shuffle(pids)

    n = len(pids)
    n_test = int(round(n * test_ratio))
    n_val  = int(round(n * val_ratio))
    test_pids = set(pids[:n_test])
    val_pids  = set(pids[n_test:n_test+n_val])
    train_pids= set(pids[n_test+n_val:])

    def collect(pids_set):
        out = []
        for pid in sorted(pids_set):
            out.extend(sorted(pid2files[pid]))
        return out

    split = {
        "meta": {
            "cache_dir": str(cache_dir.resolve()),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "val_ratio": val_ratio, "test_ratio": test_ratio, "seed": seed,
            "num_pids": {"train": len(train_pids), "val": len(val_pids), "test": len(test_pids)}
        },
        "train": collect(train_pids),
        "val":   collect(val_pids),
        "test":  collect(test_pids)
    }

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(split, f, indent=2)
    print(f"[split] 保存到 {out_json} | "
          f"train/val/test files = {len(split['train'])}/{len(split['val'])}/{len(split['test'])}")
    return str(out_json)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create UKBB train/val/test split from cached MR files")
    parser.add_argument("--cache-dir", default="data/ukbb/cache_transform")
    parser.add_argument("--out-json", default="dataset/NII/mr_ecg_split.json")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    create_split_json(args.cache_dir, args.out_json, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed)
