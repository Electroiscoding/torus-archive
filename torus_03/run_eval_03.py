import json
import sys
import time
import tiktoken
import torch
import torch.nn.functional as F
from tqdm import tqdm
import lm_eval
from lm_eval.api.model import TemplateLM
from lm_eval.api.registry import register_model

sys.path.insert(0, "/root/ipc_lab")
from models.torus_03 import Torus03LM
from telemetry import PowerMonitor

torch.set_float32_matmul_precision("high")


@register_model("torus03")
class Torus03EvalLM(TemplateLM):
    def __init__(self, ckpt_path: str, batch_size: int = 32, **kwargs):
        super().__init__()
        self.enc = tiktoken.get_encoding("gpt2")
        self._max_length = 2048
        self._batch_size = int(batch_size)
        self.model = Torus03LM().cuda()
        raw = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        sd = raw["model_state_dict"] if "model_state_dict" in raw else raw
        clean = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        self.model.load_state_dict(clean, strict=True)
        self.model = self.model.to(dtype=torch.bfloat16)
        self.model.eval()

    @property
    def eot_token_id(self):
        return self.enc.eot_token

    @property
    def max_length(self):
        return self._max_length

    @property
    def max_gen_toks(self):
        return 256

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return torch.device("cuda")

    def tok_encode(self, string: str, **kwargs):
        return self.enc.encode_ordinary(string)

    def tok_decode(self, tokens, skip_special_tokens=True):
        return self.enc.decode(tokens)

    def _model_call(self, inps):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = self.model(inps)
            return logits

    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        out, _, _ = self.model.generate(
            context, max_new_tokens=max(1, max_length - context.size(1)),
            temperature=0.0, top_k=0, rep_penalty=1.0, early_exit_conf=0.0,
            eos_token_id=self.eot_token_id,
        )
        return out

    def generate_until(self, requests, disable_tqdm=False):
        res = []
        for req in tqdm(requests, disable=disable_tqdm):
            ctx, gen_kwargs = req.args
            until = gen_kwargs.get("until", [])
            max_toks = gen_kwargs.get("max_gen_toks", 64)
            c_ids = self.tok_encode(ctx)[-self.max_length:]
            inp = torch.tensor([c_ids], dtype=torch.long, device="cuda")
            out, _, _ = self.model.generate(
                inp, max_new_tokens=max_toks, temperature=0.0, top_k=0, rep_penalty=1.0,
                early_exit_conf=0.0, eos_token_id=self.eot_token_id,
            )
            txt = self.tok_decode(out[0, len(c_ids):].tolist())
            for s in until:
                if s in txt:
                    txt = txt.split(s)[0]
            res.append(txt)
        return res

    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        indexed = list(enumerate(requests))
        indexed.sort(key=lambda x: len(x[1][1]) + len(x[1][2]))
        results = [None] * len(requests)
        bs = self._batch_size

        for start in tqdm(range(0, len(indexed), bs), disable=disable_tqdm):
            batch = indexed[start : start + bs]
            seqs = []
            cont_lens = []
            max_l = 0
            for _, (_, ctx_enc, cont_enc) in batch:
                inp = (ctx_enc + cont_enc)[-(self.max_length + 1) :][:-1]
                if len(inp) == 0:
                    inp = [self.eot_token_id]
                seqs.append((inp, cont_enc))
                cont_lens.append(min(len(cont_enc), len(inp)))
                if len(inp) > max_l:
                    max_l = len(inp)

            inps = torch.full((len(batch), max_l), self.eot_token_id, dtype=torch.long, device="cuda")
            for bi, (inp, _) in enumerate(seqs):
                inps[bi, : len(inp)] = torch.tensor(inp, dtype=torch.long, device="cuda")

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = self.model(inps)

            for bi, ((orig_idx, _), (inp, cont_enc), clen) in enumerate(zip(batch, seqs, cont_lens)):
                seq_len = len(inp)
                lp = F.log_softmax(logits[bi, seq_len - clen : seq_len, :].float(), dim=-1)
                ct = torch.tensor(cont_enc[-clen:], dtype=torch.long, device="cuda")
                tok_lps = lp.gather(1, ct.unsqueeze(1)).squeeze(1)
                greedy = bool((lp.argmax(dim=-1) == ct).all().item())
                results[orig_idx] = (float(tok_lps.sum().item()), greedy)

        return results

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        res = []
        for req in tqdm(requests, disable=disable_tqdm):
            (string,) = req.args
            rolling_token_windows = list(
                map(
                    lm_eval.utils.make_disjoint_window,
                    lm_eval.utils.get_rolling_token_windows(
                        token_list=self.tok_encode(string),
                        prefix_token=self.eot_token_id,
                        max_seq_len=self.max_length,
                        context_len=1,
                    ),
                )
            )
            total_ll = 0.0
            for prefix, pred in rolling_token_windows:
                full = prefix + pred
                inps = torch.tensor([full[:-1]], dtype=torch.long, device="cuda")
                targets = torch.tensor(full[1:], dtype=torch.long, device="cuda")
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = self.model(inps)
                    lp = F.log_softmax(logits[0].float(), dim=-1)
                n_pred = len(pred)
                tok_lps = lp[-n_pred:].gather(1, targets[-n_pred:].unsqueeze(1)).squeeze(1)
                total_ll += float(tok_lps.sum().item())
            res.append(total_ll)
        return res


def profile_systems(ckpt_path: str, label: str, ee_conf: float):
    enc = tiktoken.get_encoding("gpt2")
    model = Torus03LM().cuda()
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["model_state_dict"] if "model_state_dict" in raw else raw
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()}, strict=True)
    model = model.to(dtype=torch.bfloat16)
    model.eval()

    prompts = [
        "In modern physics, symmetry plays a fundamental role because",
        "The history of ancient Rome is marked by",
        "def binary_search(arr, target):\n",
        "Once upon a time near a quiet harbor,",
    ]
    # Warmup
    warm_ids = torch.tensor([enc.encode_ordinary("Warmup prompt")], dtype=torch.long, device="cuda")
    with torch.no_grad():
        model.generate(warm_ids, max_new_tokens=8, temperature=0.55, top_k=35, early_exit_conf=ee_conf)
    torch.cuda.synchronize()

    total_gen = 0
    total_ee = 0
    with PowerMonitor(interval_s=0.1) as pm:
        for p in prompts:
            ids = torch.tensor([enc.encode_ordinary(p)], dtype=torch.long, device="cuda")
            with torch.no_grad():
                _, ee, gen = model.generate(ids, max_new_tokens=64, temperature=0.55, top_k=35, rep_penalty=1.15, early_exit_conf=ee_conf)
            total_ee += ee
            total_gen += gen
        torch.cuda.synchronize()
    summ = pm.summary(total_gen)
    summ["label"] = label
    summ["early_exit_rate_pct"] = round(100.0 * total_ee / max(1, total_gen), 2)
    summ["usd_per_1m_tok_bs1"] = round((summ["duration_s"] / 3600.0) * 1.99 * (1_000_000 / max(1, total_gen)), 2)
    print(f"[sys] {label}: {summ['tok_per_s']:.1f} tok/s | {summ['mean_watts']:.1f}W | {summ['kj_per_1m_tok']:.1f} kJ/1M | ee={summ['early_exit_rate_pct']}%", flush=True)
    del model
    torch.cuda.empty_cache()
    return summ


def main():
    tasks = ["wikitext", "lambada_openai", "arc_easy", "hellaswag", "piqa"]
    out = {"lm_eval": {}, "systems": []}

    for label, ckpt in [
        ("Torus 0.3 (500M Base)", "/root/ipc_lab/checkpoints_03/torus_03_step183105.pt"),
        ("Torus 0.3 (500M SFT)", "/root/ipc_lab/checkpoints_03/torus_03_sft.pt"),
    ]:
        print(f"\n=== lm-eval: {label} ===", flush=True)
        res = lm_eval.simple_evaluate(
            model="torus03",
            model_args={"ckpt_path": ckpt},
            tasks=tasks,
            batch_size=32,
            device="cuda",
        )
        out["lm_eval"][label] = res["results"]
        print(json.dumps(res["results"], indent=2), flush=True)
        torch.cuda.empty_cache()

    for label, ckpt, ee in [
        ("Torus 0.3 Base (Full 24L)", "/root/ipc_lab/checkpoints_03/torus_03_step183105.pt", 0.0),
        ("Torus 0.3 Base (Early-Exit, conf >= 0.35)", "/root/ipc_lab/checkpoints_03/torus_03_step183105.pt", 0.35),
        ("Torus 0.3 SFT (Early-Exit, conf >= 0.35)", "/root/ipc_lab/checkpoints_03/torus_03_sft.pt", 0.35),
    ]:
        out["systems"].append(profile_systems(ckpt, label, ee))

    with open("/root/ipc_lab/results/eval_03_all.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== EVAL_03_ALL_DONE ===", flush=True)


if __name__ == "__main__":
    main()
