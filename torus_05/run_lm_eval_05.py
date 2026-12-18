import json
import sys
import tiktoken
import torch
import torch.nn.functional as F
from tqdm import tqdm
import lm_eval
from lm_eval.api.model import TemplateLM
from lm_eval.api.registry import register_model

sys.path.insert(0, '/root/ipc_lab')
from models.torus_05 import Torus05LM

torch.set_float32_matmul_precision('high')


@register_model('torus05')
class Torus05EvalLM(TemplateLM):
    def __init__(self, ckpt_path: str, batch_size: int = 32, **kwargs):
        super().__init__()
        self.enc = tiktoken.get_encoding('gpt2')
        self._max_length = 1024
        self._batch_size = int(batch_size)
        self.model = Torus05LM().cuda()
        raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = raw['model_state_dict'] if isinstance(raw, dict) and 'model_state_dict' in raw else raw
        clean = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}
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
        return torch.device('cuda')

    def tok_encode(self, string: str, **kwargs):
        return self.enc.encode_ordinary(string)

    def tok_decode(self, tokens, skip_special_tokens=True):
        return self.enc.decode(tokens)

    def _model_call(self, inps):
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = self.model(inps)
            return logits

    def generate_until(self, requests, disable_tqdm=False):
        res = []
        for req in tqdm(requests, disable=disable_tqdm):
            ctx, gen_kwargs = req.args
            until = gen_kwargs.get('until', [])
            max_toks = gen_kwargs.get('max_gen_toks', 64)
            c_ids = self.tok_encode(ctx)[-self.max_length:]
            inp = torch.tensor([c_ids], dtype=torch.long, device='cuda')
            out, _, _ = self.model.generate(
                inp, max_new_tokens=max_toks, temperature=0.0, top_k=0, rep_penalty=1.0,
                early_exit_conf=0.0, eos_token_id=self.eot_token_id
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
            batch = indexed[start:start + bs]
            seqs = []
            cont_lens = []
            max_l = 0
            for _, (_, ctx_enc, cont_enc) in batch:
                inp = (ctx_enc + cont_enc)[-(self.max_length + 1):][:-1]
                if len(inp) == 0:
                    inp = [self.eot_token_id]
                seqs.append((inp, cont_enc))
                cont_lens.append(min(len(cont_enc), len(inp)))
                if len(inp) > max_l:
                    max_l = len(inp)

            inps = torch.full((len(batch), max_l), self.eot_token_id, dtype=torch.long, device='cuda')
            for bi, (inp, _) in enumerate(seqs):
                inps[bi, :len(inp)] = torch.tensor(inp, dtype=torch.long, device='cuda')

            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits, _ = self.model(inps)

            for bi, ((orig_idx, _), (inp, cont_enc), clen) in enumerate(zip(batch, seqs, cont_lens)):
                seq_len = len(inp)
                lp = F.log_softmax(logits[bi, seq_len - clen:seq_len, :].float(), dim=-1)
                ct = torch.tensor(cont_enc[-clen:], dtype=torch.long, device='cuda')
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
                inps = torch.tensor([full[:-1]], dtype=torch.long, device='cuda')
                targets = torch.tensor(full[1:], dtype=torch.long, device='cuda')
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    logits, _ = self.model(inps)
                    lp = F.log_softmax(logits[0].float(), dim=-1)
                n_pred = len(pred)
                tok_lps = lp[-n_pred:].gather(1, targets[-n_pred:].unsqueeze(1)).squeeze(1)
                total_ll += float(tok_lps.sum().item())
            res.append(total_ll)
        return res


TASKS = ['wikitext', 'lambada_openai', 'arc_easy', 'hellaswag', 'piqa']


def main():
    runs = [
        ('Torus 0.5 (464M Base)', 'torus05', {'ckpt_path': '/root/ipc_lab/checkpoints_05/torus_05_step305175.pt'}),
        ('Torus 0.5 (464M SFT)', 'torus05', {'ckpt_path': '/root/ipc_lab/checkpoints_05/torus_05_sft.pt'}),
    ]
    summary = {}
    for label, model_type, model_args in runs:
        print(f'\n=== lm-eval: {label} ===', flush=True)
        out = lm_eval.simple_evaluate(
            model=model_type,
            model_args=model_args,
            tasks=TASKS,
            batch_size=32,
            device='cuda',
        )
        summary[label] = out['results']
        print(json.dumps(out['results'], indent=2), flush=True)
        torch.cuda.empty_cache()

    with open('/root/ipc_lab/results/lm_eval_05.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print('\n=== LM_EVAL_05 COMPLETE ===', flush=True)


if __name__ == '__main__':
    main()
