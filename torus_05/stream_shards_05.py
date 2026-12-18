import os
import time
import numpy as np
import tiktoken
from datasets import load_dataset

OUT_DIR = "/root/ipc_lab/data_05_20b"
TOKENS_PER_SHARD = 1_000_000_000  # 1.0B per shard x 20 = 20.0B tokens
NUM_SHARDS = 20
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    fw = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    cosmo = iter(load_dataset("HuggingFaceTB/smollm-corpus", name="cosmopedia-v2", split="train", streaming=True))
    code = iter(load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True))

    # 75% FineWeb-Edu (15), 15% Cosmopedia-v2 (3), 10% CodeParrot (2)
    schedule = (["fw"] * 15) + (["cosmo"] * 3) + (["code"] * 2)
    t0 = time.time()
    doc_cnt = 0

    for shard_idx in range(NUM_SHARDS):
        out_path = os.path.join(OUT_DIR, f"shard_{shard_idx}.bin")
        if os.path.exists(out_path):
            print(f"SKIP existing {out_path}", flush=True)
            continue
        tmp_path = out_path + ".tmp"
        buf = np.empty(TOKENS_PER_SHARD, dtype=np.uint16)
        idx = 0
        while idx < TOKENS_PER_SHARD:
            src = schedule[doc_cnt % len(schedule)]
            doc_cnt += 1
            try:
                if src == "fw":
                    txt = next(fw)["text"]
                elif src == "cosmo":
                    txt = next(cosmo)["text"]
                else:
                    txt = next(code)["content"]
            except StopIteration:
                if src == "fw":
                    fw = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
                    txt = next(fw)["text"]
                elif src == "cosmo":
                    cosmo = iter(load_dataset("HuggingFaceTB/smollm-corpus", name="cosmopedia-v2", split="train", streaming=True))
                    txt = next(cosmo)["text"]
                else:
                    code = iter(load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True))
                    txt = next(code)["content"]
            toks = enc.encode_ordinary(txt)
            toks.append(eot)
            n = min(len(toks), TOKENS_PER_SHARD - idx)
            buf[idx : idx + n] = np.asarray(toks[:n], dtype=np.uint16)
            idx += n
            if doc_cnt % 50000 == 0:
                print(f"shard={shard_idx} idx={idx:,}/{TOKENS_PER_SHARD:,} docs={doc_cnt:,} ({time.time()-t0:.1f}s)", flush=True)
        buf.tofile(tmp_path)
        os.replace(tmp_path, out_path)
        print(f"SAVED {out_path} ({time.time()-t0:.1f}s, docs={doc_cnt:,})", flush=True)


if __name__ == "__main__":
    main()
