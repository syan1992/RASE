"""Single-property molecular editing with RASE."""

import os


os.environ.setdefault('CUDA_VISIBLE_DEVICES', '2')
import argparse
import csv
import json
import pickle
import random
import zlib
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors, DataStructs, AllChem
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

RDLogger.DisableLog('rdApp.*')


MODEL_NAME         = "nfsrulesFR/mega-grpo"
INTERMEDIATE_LAYER = 16
Z_DIM              = 256
HIDDEN_DIM         = 512
TOP_K_PAIRS        = 10
EPOCHS             = 15
LR                 = 3e-4
BETA               = 0.1
BETA_WARMUP_EPOCHS = 5
GRAD_CLIP          = 1.0
N_SAMPLES          = 5
N_TEST             = 500
RANDOM_SEED        = 42
TANIMOTO_THRESHOLD = 0.4


SAMPLE_TEMPERATURE = 0.7
SAMPLE_TOP_P       = 0.9

NORMALIZE_C        = False
SCALE_RATIO        = 0.1
W_SIM              = 1.0
PREFILTER_K        = 500
DIRECTION_PENALTY  = 1000.0


ALPHA              = 1.0
V_NORM_CAP         = None
STEER_PROMPT       = True
LATENT_TEMP        = 1.0


LOG_VAR_MIN        = -10.0
LOG_VAR_MAX        = 10.0


CVAE_DTYPE         = torch.float32


_DEBUG = {"first": True}


K_VALUES = [1, 3, 5]

SUCCESS_MAE_THRESH = {
    101: 0.5, 102: 0.5, 103: 0.1, 104: 0.1,
    105: 10.0, 106: 10.0, 107: 1.0, 108: 1.0,
}

_parser = argparse.ArgumentParser()
_parser.add_argument("--task_id", type=int, default=None,
                     help='Single-property task ID (101–108); omit to evaluate all tasks.')
_parser.add_argument("--n_test", type=int, default=N_TEST)
_parser.add_argument("--targets_csv", type=str,
                     default="sketchmol_targets_single.csv",
                     help='CSV with task_id, input_smiles and target_delta; empty string samples validation pairs.')
_parser.add_argument("--alpha", type=float, default=ALPHA,
                     help='Steering vector scale.')
_parser.add_argument("--v_norm_cap", type=float, default=None,
                     help='Maximum steering norm relative to the hidden-state norm.')
_parser.add_argument("--no_steer_prompt", action="store_true",
                     help='Apply steering only to generated tokens.')
_parser.add_argument("--latent_temp", type=float, default=LATENT_TEMP,
                     help='Inference-time latent standard deviation multiplier.')
_parser.add_argument("--w_sim", type=float, default=W_SIM,
                     help='Structural similarity weight in retrieval.')
_parser.add_argument("--epochs", type=int, default=EPOCHS,
                     help='Adaptation epochs per query.')
_parser.add_argument("--lr", type=float, default=LR,
                     help='Adaptation learning rate.')
_parser.add_argument("--det_mode",
                     choices=["mu", "mean", "medoid",
                              "snapshot", "snapmean", "snapmedoid"],
                     default="mean",
                     help='Readout rule for the deterministic variational reference.')
_parser.add_argument("--pool_mode",
                     choices=["iid", "diverse", "detsample"], default="iid",
                     help='Candidate pool construction: independent latents, diverse latents, or fixed-vector token sampling.')
_parser.add_argument("--pool_mc", type=int, default=64,
                     help='Latent pool size before diverse vector selection.')
_parser.add_argument("--pool_include_mean", type=int, default=1,
                     help='Include the expected vector in the diverse pool (0 or 1).')
_parser.add_argument("--snapshot_n", type=int, default=5,
                     help='Number of final adaptation epochs used for snapshot averaging.')
_parser.add_argument("--det_mc", type=int, default=64,
                     help='Monte Carlo draws for expected-vector estimation.')
_parser.add_argument("--layer", type=int, default=INTERMEDIATE_LAYER,
                     help='Transformer layer for steering injection.')
_parser.add_argument("--steer_first_k", type=int, default=0,
                     help='Limit steering to the first K generated tokens; 0 means all.')
_parser.add_argument("--cap_sweep", type=str, default="",
                     help='Comma-separated inference-only norm caps (use none to disable).')
_parser.add_argument("--latent_temp_sweep", type=str, default="",
                     help='Comma-separated inference-time latent temperatures.')
_parser.add_argument("--scale_delta", choices=["off", "cap", "full"],
                     default="off",
                     help='Property-condition scaling mode.')
_parser.add_argument("--sample_temperature", type=float, default=None,
                     help='Nucleus sampling temperature.')
_parser.add_argument("--sample_top_p", type=float, default=None,
                     help='Nucleus sampling probability threshold.')
_parser.add_argument("--skip_rase", action="store_true",
                     help='Evaluate only the unsteered baseline.')
_parser.add_argument("--skip_baseline", action="store_true",
                     help='Evaluate only the steering model.')
_parser.add_argument("--tag", type=str, default="",
                     help='Additional output filename tag.')
_parser.add_argument("--n_samples", type=int, default=N_SAMPLES,
                     help='Candidate budget per method.')
_parser.add_argument("--seed", type=int, default=42,
                     help='Random seed.')
_parser.add_argument("--adapter", choices=["variational", "mlp"], default="variational",
                     help='Variational steering or independently trained deterministic MLP.')
_args = _parser.parse_args()
ADAPTER = _args.adapter
if ADAPTER == "mlp":
    _args.pool_mode = "detsample"
    _args.det_mode = "mu"

N_TEST      = _args.n_test
N_SAMPLES   = _args.n_samples


K_VALUES    = sorted({k for k in K_VALUES if k <= N_SAMPLES} | {N_SAMPLES})
RANDOM_SEED = _args.seed
TARGETS_CSV = _args.targets_csv.strip()
TASKS_TO_EVAL = ([_args.task_id] if _args.task_id is not None
                 else [103, 104, 101, 102, 105, 106, 107, 108])

ALPHA        = _args.alpha
V_NORM_CAP   = _args.v_norm_cap
STEER_PROMPT = not _args.no_steer_prompt
LATENT_TEMP  = _args.latent_temp
W_SIM        = _args.w_sim
EPOCHS       = _args.epochs
LR           = _args.lr
SKIP_BASELINE = _args.skip_baseline
SKIP_RASE     = _args.skip_rase
SCALE_DELTA   = _args.scale_delta
if _args.sample_temperature is not None:
    SAMPLE_TEMPERATURE = _args.sample_temperature
if _args.sample_top_p is not None:
    SAMPLE_TOP_P = _args.sample_top_p
if SKIP_BASELINE and SKIP_RASE:
    _parser.error("--skip_baseline and --skip_rase together generate nothing")
INTERMEDIATE_LAYER = _args.layer
STEER_FIRST_K      = max(0, _args.steer_first_k)
DET_MODE           = _args.det_mode
DET_MC             = max(1, _args.det_mc)
SNAPSHOT_N         = max(1, _args.snapshot_n)
POOL_MODE          = _args.pool_mode
POOL_MC            = max(1, _args.pool_mc)
POOL_INCLUDE_MEAN  = bool(_args.pool_include_mean)


_BASE_RULE = {
    "mu": "mu", "mean": "mean", "medoid": "medoid",
    "snapshot": "mu", "snapmean": "mean", "snapmedoid": "medoid",
}
_SNAPSHOT_MODES = {"snapshot", "snapmean", "snapmedoid"}


_DET_GEN = {"gen": None, "seed": RANDOM_SEED}


def det_randn(like):

    gen = _DET_GEN["gen"]
    if gen is None or gen.device != like.device:


        gen = torch.Generator(device=like.device)
        gen.manual_seed(int(_DET_GEN["seed"]))
        _DET_GEN["gen"] = gen
    return torch.randn(like.shape, generator=gen,
                       device=like.device, dtype=like.dtype)


def reseed_det_rng(seed):

    _DET_GEN["seed"] = int(seed)
    if _DET_GEN["gen"] is not None:
        _DET_GEN["gen"].manual_seed(int(seed))


_POOL_GEN = {"gen": None, "seed": RANDOM_SEED}


def pool_randn(like):
    gen = _POOL_GEN["gen"]
    if gen is None or gen.device != like.device:
        gen = torch.Generator(device=like.device)
        gen.manual_seed(int(_POOL_GEN["seed"]))
        _POOL_GEN["gen"] = gen
    return torch.randn(like.shape, generator=gen,
                       device=like.device, dtype=like.dtype)


def reseed_pool_rng(seed):
    _POOL_GEN["seed"] = int(seed)
    if _POOL_GEN["gen"] is not None:
        _POOL_GEN["gen"].manual_seed(int(seed))

_task_tag = str(_args.task_id) if _args.task_id is not None else "all"

def _config_tag():

    parts = [f"a{ALPHA:g}", f"adapter{ADAPTER}", f"n{N_TEST}"]
    if V_NORM_CAP is not None:
        parts.append(f"cap{V_NORM_CAP:g}")
    if not STEER_PROMPT:
        parts.append("genonly")
    if LATENT_TEMP != 1.0:
        parts.append(f"t{LATENT_TEMP:g}")
    if W_SIM != 1.0:
        parts.append(f"w{W_SIM:g}")
    if EPOCHS != 15:
        parts.append(f"e{EPOCHS}")
    if LR != 3e-4:
        parts.append(f"lr{LR:g}")
    if INTERMEDIATE_LAYER != 16:
        parts.append(f"L{INTERMEDIATE_LAYER}")
    if STEER_FIRST_K:
        parts.append(f"k{STEER_FIRST_K}")
    if DET_MODE != "mu":
        tag = f"det{DET_MODE}"
        if _BASE_RULE[DET_MODE] != "mu":
            tag += str(DET_MC)
        if DET_MODE in _SNAPSHOT_MODES:
            tag += f"s{SNAPSHOT_N}"
        parts.append(tag)
    if POOL_MODE == "detsample":
        parts.append("pooldetsample")
    elif POOL_MODE != "iid":
        parts.append(f"pool{POOL_MODE}{POOL_MC}"
                     + ("m" if POOL_INCLUDE_MEAN else ""))
    if SKIP_BASELINE:


        parts.append("nobase")
    if SCALE_DELTA != "off":
        parts.append(f"sdelta{SCALE_DELTA}")
    if RANDOM_SEED != 42:


        parts.append(f"s{RANDOM_SEED}")
    if N_SAMPLES != 5:


        parts.append(f"K{N_SAMPLES}")
    if SKIP_RASE:
        parts.append("norase")
    if _args.sample_temperature is not None:
        parts.append(f"T{SAMPLE_TEMPERATURE:g}")
    if _args.sample_top_p is not None:
        parts.append(f"p{SAMPLE_TOP_P:g}")
    if _args.tag:
        parts.append(_args.tag)
    return "_".join(parts)

CONFIG_TAG      = _config_tag()
CHECKPOINT_PATH = (f"checkpoint_single_property_task{_task_tag}"
                   f"_{CONFIG_TAG}.jsonl")

def _parse_cap_sweep(spec):

    caps = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        val = None if tok in ("none", "off", "-") else float(tok)
        if val not in caps:
            caps.append(val)
    return caps

CAP_SWEEP = _parse_cap_sweep(_args.cap_sweep)


def _parse_temp_sweep(spec):
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = float(tok)
        if val not in out:
            out.append(val)
    return out


TEMP_SWEEP = _parse_temp_sweep(_args.latent_temp_sweep)


def _temp_path(temp):

    saved = LATENT_TEMP
    globals()["LATENT_TEMP"] = temp
    try:
        return (f"checkpoint_single_property_task{_task_tag}"
                f"_{_config_tag()}.jsonl")
    finally:
        globals()["LATENT_TEMP"] = saved


TEMP_PATHS = {t: _temp_path(t) for t in TEMP_SWEEP}

def _sweep_path(cap):

    base = CONFIG_TAG
    cell = "icapnone" if cap is None else f"icap{cap:g}"
    return (f"checkpoint_single_property_task{_task_tag}"
            f"_{base}_{cell}.jsonl")

CAP_SWEEP_PATHS = {cap: _sweep_path(cap) for cap in CAP_SWEEP}

if CAP_SWEEP:


    CHECKPOINT_PATH = CAP_SWEEP_PATHS[CAP_SWEEP[0]]

if TEMP_SWEEP:
    if CAP_SWEEP:
        _parser.error("--cap_sweep and --latent_temp_sweep both take over the "
                      "generation loop; run them separately")
    CHECKPOINT_PATH = TEMP_PATHS[TEMP_SWEEP[0]]

TASK_PROMPTS = {
    101: "Can you make molecule {} more soluble in water? The output molecule should be similar to the input molecule.",
    102: "Can you make molecule {} less soluble in water? The output molecule should be similar to the input molecule.",
    103: "Can you make molecule {} more like a drug? The output molecule should be similar to the input molecule.",
    104: "Can you make molecule {} less like a drug? The output molecule should be similar to the input molecule.",
    105: "Can you make molecule {} higher permeability? The output molecule should be similar to the input molecule.",
    106: "Can you make molecule {} lower permeability? The output molecule should be similar to the input molecule.",
    107: "Can you make molecule {} with more hydrogen bond acceptors? The output molecule should be similar to the input molecule.",
    108: "Can you make molecule {} with more hydrogen bond donors? The output molecule should be similar to the input molecule.",
}

TASK_DIRECTION = {101: +1, 102: +1, 103: +1, 104: +1,
                  105: +1, 106: +1, 107: +1, 108: +1}

TASK_NAMES = {
    101: "Solubility UP",   102: "Solubility DOWN",
    103: "QED UP",          104: "QED DOWN",
    105: "Permeability UP", 106: "Permeability DOWN",
    107: "HBA UP",          108: "HBD UP",
}

TASK_TO_PROP_IDX = {101: 0, 102: 0, 103: 1, 104: 1,
                    105: 2, 106: 2, 107: 3, 108: 4}
N_PROPS = 6


import sys as _sys
print("Environment:")
print(f"  python       : {_sys.executable}")
print(f"  torch        : {torch.__version__}")
try:
    import transformers as _tf
    print(f"  transformers : {_tf.__version__}")
except Exception:
    pass
try:
    import bitsandbytes as _bnb
    print(f"  bitsandbytes : {_bnb.__version__}")
except Exception:
    pass

print("Loading W_all_dictionary.npy ...")
W_np  = np.load("W_all_dictionary.npy")
C_DIM = W_np.shape[0]
print(f"  shape={W_np.shape}  C_DIM={C_DIM}")

print("Loading frozen LLM...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config, device_map="cuda",
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'left'
for param in model.parameters():
    param.requires_grad = False
model.eval()
print(f"LLM loaded. dtype={model.dtype}")

target_dtype = model.dtype
W = torch.from_numpy(W_np).to(CVAE_DTYPE).cuda()

def find_layer(model, layer_idx):
    for name, module in model.named_modules():
        if f'layers.{layer_idx}' in name:
            if name.split(f'layers.{layer_idx}')[-1] == '':
                print(f"  Layer {layer_idx} at: {name}")
                return module
    raise RuntimeError(f"layers.{layer_idx} not found.")

target_layer = find_layer(model, INTERMEDIATE_LAYER)


TASK_DELTA_SCALE = {
    101: 1.013, 102: 1.024, 103: 0.138, 104: 0.216,
    105: 17.418, 106: 31.474, 107: 2.794, 108: 2.352,
}


def encode_condition_basis(delta, task_id, h_A=None):

    prop_idx  = TASK_TO_PROP_IDX[task_id]
    scale = TASK_DELTA_SCALE[task_id]
    if SCALE_DELTA == "full":
        delta = delta / scale
    elif SCALE_DELTA == "cap":


        delta = delta / max(1.0, scale)
    delta_vec = torch.zeros(N_PROPS, dtype=CVAE_DTYPE, device="cuda")
    delta_vec[prop_idx] = delta
    c = (delta_vec @ W.T).unsqueeze(0)
    if h_A is not None and NORMALIZE_C:
        c_norm = c.norm()
        if c_norm > 1e-8:
            c = c / c_norm * h_A.norm() * SCALE_RATIO
    return c


class CVAEEncoder(nn.Module):
    def __init__(self, input_dim, z_dim, hidden_dim, c_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )
        self.mu_head      = nn.Linear(hidden_dim, z_dim)
        self.log_var_head = nn.Linear(hidden_dim, z_dim)
    def forward(self, h, c):
        hidden  = self.net(h)
        log_var = self.log_var_head(hidden)


        log_var = log_var.clamp(LOG_VAR_MIN, LOG_VAR_MAX)
        return self.mu_head(hidden), log_var

class CVAEDecoder(nn.Module):
    def __init__(self, z_dim, output_dim, hidden_dim, c_dim):
        super().__init__()
        self.gamma_net = nn.Sequential(nn.Linear(c_dim, z_dim), nn.Tanh())
        self.beta_net  = nn.Linear(c_dim, z_dim)
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
    def forward(self, z, c):
        gamma = self.gamma_net(c)
        beta  = self.beta_net(c)
        return self.net(z * (1 + gamma) + beta)

class CVAE(nn.Module):
    def __init__(self, llm_hidden_dim, z_dim=Z_DIM, hidden_dim=HIDDEN_DIM, c_dim=C_DIM):
        super().__init__()
        self.encoder = CVAEEncoder(llm_hidden_dim, z_dim, hidden_dim, c_dim)
        self.decoder = CVAEDecoder(z_dim, llm_hidden_dim, hidden_dim, c_dim)
    def reparameterize(self, mu, log_var):
        return mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
    def forward(self, h, c):
        mu, log_var = self.encoder(h, c)
        return self.decoder(self.reparameterize(mu, log_var), c), mu, log_var
    @torch.no_grad()
    def sample(self, h, c, n_samples=1):
        mu, log_var = self.encoder(h, c)


        std = torch.exp(0.5 * log_var) * LATENT_TEMP
        return [self.decoder(mu + std * torch.randn_like(mu), c)
                for _ in range(n_samples)]
    @torch.no_grad()
    def sample_pool(self, h, c, k):

        if POOL_MODE == "detsample":


            v = self.det_vector(h, c, _BASE_RULE[DET_MODE])
            return [v for _ in range(k)]

        mu, log_var = self.encoder(h, c)
        std = torch.exp(0.5 * log_var) * LATENT_TEMP

        if POOL_MODE == "iid":
            return [self.decoder(mu + std * pool_randn(mu), c)
                    for _ in range(k)]

        m     = max(k, POOL_MC)
        mu_b  = mu.expand(m, *mu.shape[1:])
        std_b = std.expand(m, *std.shape[1:])
        c_b   = c.expand(m, *c.shape[1:])
        v     = self.decoder(mu_b + std_b * pool_randn(mu_b), c_b)
        vf    = v.float()

        chosen = []
        if POOL_INCLUDE_MEAN:
            chosen.append(v.mean(dim=0, keepdim=True))
        else:


            idx = int(torch.argmin(torch.cdist(vf, vf).sum(dim=1)))
            chosen.append(v[idx].unsqueeze(0))


        mind = torch.cdist(vf, torch.cat(chosen).float()).min(dim=1).values
        while len(chosen) < k:
            i = int(torch.argmax(mind))
            chosen.append(v[i].unsqueeze(0))
            mind = torch.minimum(
                mind, torch.cdist(vf, vf[i].unsqueeze(0)).squeeze(1))
        return chosen

    @torch.no_grad()
    def det_vector(self, h, c, mode):

        mu, log_var = self.encoder(h, c)
        if mode == "mu":
            return self.decoder(mu, c)

        std   = torch.exp(0.5 * log_var) * LATENT_TEMP
        mu_b  = mu.expand(DET_MC, *mu.shape[1:])
        std_b = std.expand(DET_MC, *std.shape[1:])
        c_b   = c.expand(DET_MC, *c.shape[1:])
        v     = self.decoder(mu_b + std_b * det_randn(mu_b), c_b)

        if mode == "mean":
            return v.mean(dim=0, keepdim=True)
        if mode == "medoid":


            d = torch.cdist(v.float(), v.float()).sum(dim=1)
            return v[int(torch.argmin(d))].unsqueeze(0)
        raise ValueError(f"unknown latent rule: {mode}")

    @torch.no_grad()
    def sample_deterministic(self, h, c):

        base = _BASE_RULE[DET_MODE]
        if DET_MODE in _SNAPSHOT_MODES:


            snaps = getattr(self, "_snapshots", None)
            if snaps:
                return torch.stack(snaps, dim=0).mean(dim=0)
        return self.det_vector(h, c, base)


_CLAMP_STATS = {"href": [], "v_pre": [], "v_post": [], "fired": 0, "calls": 0}


_DECODE = {"step": 0}


class DeterministicMLP(CVAE):

    def _latent(self, h):
        return self.encoder.mu_head(self.encoder.net(h))

    def forward(self, h, c):
        z = self._latent(h)
        return self.decoder(z, c), z, torch.zeros_like(z)

    @torch.no_grad()
    def sample(self, h, c, n_samples=1):
        v = self.decoder(self._latent(h), c)
        return [v] * n_samples

    @torch.no_grad()
    def sample_pool(self, h, c, k):
        return self.sample(h, c, k)

    @torch.no_grad()
    def det_vector(self, h, c, mode):
        return self.decoder(self._latent(h), c)

def _reset_clamp_stats():
    _DECODE["step"] = 0
    _CLAMP_STATS["href"]   = []
    _CLAMP_STATS["v_pre"]  = []
    _CLAMP_STATS["v_post"] = []
    _CLAMP_STATS["fired"]  = 0
    _CLAMP_STATS["calls"]  = 0


def _drain_clamp_stats():

    href = _CLAMP_STATS["href"]
    if not href:
        return None
    n      = len(href)
    v_pre  = _CLAMP_STATS["v_pre"]
    v_post = _CLAMP_STATS["v_post"]
    out = {
        "href"      : round(sum(href) / n, 2),
        "v_pre"     : round(sum(v_pre) / n, 2),
        "v_post"    : round(sum(v_post) / n, 2),
        "ratio"     : round(sum(p / (h + 1e-6)
                                for p, h in zip(v_pre, href)) / n, 4),
        "clamp_frac": round(_CLAMP_STATS["fired"] / max(1, _CLAMP_STATS["calls"]), 3),
        "calls"     : _CLAMP_STATS["calls"],
    }
    _reset_clamp_stats()
    return out


def make_hook(v, detach_v=False, prompt_len=None):

    v_vec = v.detach() if detach_v else v

    def hook(module, input, output):
        raw     = output[0] if isinstance(output, tuple) else output
        hidden  = raw if isinstance(raw, torch.Tensor) else raw[0]


        v_cast  = v_vec.to(hidden.dtype)

        if ALPHA != 1.0:
            v_cast = v_cast * ALPHA


        h_norm_t = hidden.detach().norm(dim=-1).mean()
        v_norm_t = v_cast.norm()
        h_norm   = float(h_norm_t)
        v_pre    = float(v_norm_t.detach())

        if V_NORM_CAP is not None:


            budget = V_NORM_CAP * h_norm_t
            if v_pre > float(budget):
                v_cast = v_cast * (budget / (v_norm_t + 1e-6))
                _CLAMP_STATS["fired"] += 1

        _CLAMP_STATS["calls"] += 1
        _CLAMP_STATS["href"].append(h_norm)
        _CLAMP_STATS["v_pre"].append(v_pre)
        _CLAMP_STATS["v_post"].append(float(v_cast.detach().float().norm()))

        delta = v_cast.unsqueeze(1).expand_as(hidden)


        if hidden.shape[1] > 1:
            need_mask = ((not STEER_PROMPT) or STEER_FIRST_K) and prompt_len is not None
            if need_mask:
                keep = torch.ones(hidden.shape[:2] + (1,),
                                  dtype=hidden.dtype, device=hidden.device)
                if not STEER_PROMPT:
                    keep[:, :prompt_len, :] = 0
                if STEER_FIRST_K:
                    keep[:, prompt_len + STEER_FIRST_K:, :] = 0
                delta = delta * keep
        elif STEER_FIRST_K:
            step = _DECODE["step"]
            _DECODE["step"] = step + 1
            if step >= STEER_FIRST_K:
                delta = delta * 0

        steered = hidden + delta
        if isinstance(output, tuple):
            return (steered,) + output[1:]
        return steered

    return hook

def make_prompt_ids(smiles, task_id):
    prompt = TASK_PROMPTS[task_id].format(smiles)
    text   = (f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
              f"{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    return tokenizer(text, return_tensors="pt").input_ids.cuda()

def make_training_ids(input_smiles, output_smiles, task_id):
    prompt      = TASK_PROMPTS[task_id].format(input_smiles)
    prompt_text = (f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                   f"{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    full_text   = prompt_text + output_smiles + tokenizer.eos_token
    prompt_ids  = tokenizer(prompt_text, return_tensors="pt").input_ids.cuda()
    full_ids    = tokenizer(full_text,   return_tensors="pt").input_ids.cuda()
    labels      = full_ids.clone()
    labels[:, :prompt_ids.shape[1]] = -100
    return full_ids, labels


def get_property(smiles, task_id):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return None
        if task_id == 101: return -Descriptors.MolLogP(mol)
        if task_id == 102: return  Descriptors.MolLogP(mol)
        if task_id == 103: return  QED.qed(mol)
        if task_id == 104: return -QED.qed(mol)
        if task_id == 105: return -Descriptors.TPSA(mol)
        if task_id == 106: return  Descriptors.TPSA(mol)
        if task_id == 107: return  float(Descriptors.NumHAcceptors(mol))
        if task_id == 108: return  float(Descriptors.NumHDonors(mol))
        return None
    except Exception:
        return None

def tanimoto(smi_a, smi_b):
    try:
        mol_a = Chem.MolFromSmiles(smi_a)
        mol_b = Chem.MolFromSmiles(smi_b)
        if mol_a is None or mol_b is None: return None
        fp_a = AllChem.GetMorganFingerprintAsBitVect(mol_a, 2, 2048)
        fp_b = AllChem.GetMorganFingerprintAsBitVect(mol_b, 2, 2048)
        return DataStructs.TanimotoSimilarity(fp_a, fp_b)
    except Exception:
        return None

def extract_smiles(text):
    for token in text.strip().split():
        if Chem.MolFromSmiles(token) is not None:
            return token
    candidate = text.strip().split('\n')[0].strip()
    return candidate if Chem.MolFromSmiles(candidate) else None

@torch.no_grad()
def get_h_pooled(smiles, task_id):
    ids = make_prompt_ids(smiles, task_id)
    h   = model(ids, output_hidden_states=True).hidden_states[INTERMEDIATE_LAYER]
    return h.mean(dim=1).to(CVAE_DTYPE)


def score_candidate(input_smiles, out_smi, task_id, target_delta_y, input_prop):

    if out_smi is None:
        return None
    out_prop = get_property(out_smi, task_id)
    if out_prop is None:
        return None
    actual_delta = out_prop - input_prop
    direction    = TASK_DIRECTION[task_id]
    mae          = abs(actual_delta - target_delta_y)
    correct_dir  = (actual_delta * direction) > 0
    score        = mae if correct_dir else mae + DIRECTION_PENALTY
    tan          = tanimoto(input_smiles, out_smi)
    success      = (correct_dir and
                    tan is not None and tan >= TANIMOTO_THRESHOLD and
                    mae <= SUCCESS_MAE_THRESH[task_id])
    return {
        "smiles"      : out_smi,
        "actual_delta": actual_delta,
        "mae"         : mae,
        "correct_dir" : correct_dir,
        "tanimoto"    : tan,
        "success"     : success,
        "score"       : score,
    }


@torch.no_grad()
def gen_baseline_greedy(input_smiles, task_id):
    prompt_ids = make_prompt_ids(input_smiles, task_id)
    out = model.generate(
        input_ids=prompt_ids, max_new_tokens=64, use_cache=True,
        pad_token_id=tokenizer.pad_token_id, do_sample=False,
    )
    text = tokenizer.decode(out[0][prompt_ids.shape[1]:], skip_special_tokens=True)
    return extract_smiles(text)

@torch.no_grad()
def gen_baseline_sampled(input_smiles, task_id, n_samples=N_SAMPLES):
    prompt_ids = make_prompt_ids(input_smiles, task_id)
    smiles_list = []
    for _ in range(n_samples):
        out = model.generate(
            input_ids=prompt_ids, max_new_tokens=64, use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=True, temperature=SAMPLE_TEMPERATURE, top_p=SAMPLE_TOP_P,
        )
        text = tokenizer.decode(out[0][prompt_ids.shape[1]:], skip_special_tokens=True)
        smiles_list.append(extract_smiles(text))
    return smiles_list

@torch.no_grad()
def _steered_generate(v, input_smiles, task_id, sample=False):

    v_norm = float(v.detach().float().norm())
    finite = bool(torch.isfinite(v).all())
    if not finite:
        return None, "<non-finite steering vector>", v_norm, None

    prompt_ids = make_prompt_ids(input_smiles, task_id)


    _reset_clamp_stats()
    handle     = target_layer.register_forward_hook(
        make_hook(v, detach_v=True, prompt_len=prompt_ids.shape[1]))
    try:
        if sample:


            out = model.generate(
                input_ids=prompt_ids, max_new_tokens=64, use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                do_sample=True, temperature=SAMPLE_TEMPERATURE,
                top_p=SAMPLE_TOP_P,
            )
        else:
            out = model.generate(
                input_ids=prompt_ids, max_new_tokens=64, use_cache=True,
                pad_token_id=tokenizer.pad_token_id, do_sample=False,
            )
    finally:
        handle.remove()
    stats = _drain_clamp_stats()
    text = tokenizer.decode(out[0][prompt_ids.shape[1]:], skip_special_tokens=True)
    return extract_smiles(text), text, v_norm, stats


@torch.no_grad()
def gen_rase(cvae, input_smiles, task_id, target_delta_y, n_samples=N_SAMPLES):

    h_A = get_h_pooled(input_smiles, task_id)
    c   = encode_condition_basis(target_delta_y, task_id, h_A=h_A)

    diag = {
        "h_norm"  : float(h_A.detach().float().norm()),
        "c_norm"  : float(c.detach().float().norm()),
        "v_norms" : [],
        "clamp"   : [],
        "raw"     : [],
    }

    smiles_list = []
    pool_samples = (POOL_MODE == "detsample")
    for v in cvae.sample_pool(h_A, c, n_samples):
        smi, text, v_norm, stats = _steered_generate(
            v, input_smiles, task_id, sample=pool_samples)
        smiles_list.append(smi)
        diag["v_norms"].append(round(v_norm, 2))
        diag["clamp"].append(stats)
        diag["raw"].append(text)


    v_det = cvae.sample_deterministic(h_A, c)
    det_smi, det_text, det_norm, det_stats = _steered_generate(
        v_det, input_smiles, task_id)
    diag["v_norms"].append(round(det_norm, 2))
    diag["clamp"].append(det_stats)
    diag["raw"].append(det_text)

    return smiles_list, det_smi, diag


@torch.no_grad()
def gen_rase_cap_sweep(cvae, input_smiles, task_id, target_delta_y, caps,
                       n_samples=N_SAMPLES):

    global V_NORM_CAP
    saved = V_NORM_CAP

    h_A = get_h_pooled(input_smiles, task_id)
    c   = encode_condition_basis(target_delta_y, task_id, h_A=h_A)


    vs    = list(cvae.sample_pool(h_A, c, n_samples))
    v_det = cvae.sample_deterministic(h_A, c)

    out = {}
    try:
        for cap in caps:
            V_NORM_CAP = cap
            diag = {
                "h_norm" : float(h_A.detach().float().norm()),
                "c_norm" : float(c.detach().float().norm()),
                "v_norms": [], "clamp": [], "raw": [],
            }
            smiles_list = []
            for v in vs:
                smi, text, v_norm, stats = _steered_generate(
                    v, input_smiles, task_id,
                    sample=(POOL_MODE == "detsample"))
                smiles_list.append(smi)
                diag["v_norms"].append(round(v_norm, 2))
                diag["clamp"].append(stats)
                diag["raw"].append(text)
            det_smi, det_text, det_norm, det_stats = _steered_generate(
                v_det, input_smiles, task_id)
            diag["v_norms"].append(round(det_norm, 2))
            diag["clamp"].append(det_stats)
            diag["raw"].append(det_text)
            out[cap] = (smiles_list, det_smi, diag)
    finally:
        V_NORM_CAP = saved
    return out


def get_pair_delta(pair, task_id):
    return pair['target_delta']

def retrieve_pairs(all_pairs, target_delta_y, target_smiles, exclude_smiles,
                   task_id, top_k=TOP_K_PAIRS):
    candidates = [p for p in all_pairs if p['input_smiles'] != exclude_smiles]
    candidates.sort(key=lambda p: abs((get_pair_delta(p, task_id) or 0) - target_delta_y))
    prefiltered = candidates[:PREFILTER_K]

    target_mol = Chem.MolFromSmiles(target_smiles)
    if target_mol is None:
        return prefiltered[:top_k]
    target_fp   = AllChem.GetMorganFingerprintAsBitVect(target_mol, 2, 2048)
    delta_dists = [abs((get_pair_delta(p, task_id) or 0) - target_delta_y)
                   for p in prefiltered]
    max_dd      = max(delta_dists) if delta_dists else 1.0

    scored = []
    for p, ddist in zip(prefiltered, delta_dists):
        mol = Chem.MolFromSmiles(p['input_smiles'])
        if mol is None: continue
        fp  = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        sim = DataStructs.TanimotoSimilarity(target_fp, fp)
        ddist_norm = ddist / max_dd if max_dd > 0 else 0.0
        scored.append((p, ddist_norm + W_SIM * (1.0 - sim)))
    scored.sort(key=lambda x: x[1])

    seen, selected = set(), []
    for p, _ in scored:
        if p['input_smiles'] not in seen:
            selected.append(p)
            seen.add(p['input_smiles'])
        if len(selected) >= top_k: break
    return selected

def train_cvae(retrieved_pairs, task_id, query_h=None, query_c=None):

    cvae = (DeterministicMLP if ADAPTER == "mlp" else CVAE)(llm_hidden_dim=model.config.hidden_size).to("cuda").to(dtype=CVAE_DTYPE)
    optimizer = torch.optim.AdamW(cvae.parameters(), lr=LR, weight_decay=1e-2)
    cvae._snapshots = []
    want_snaps = (DET_MODE in _SNAPSHOT_MODES
                  and query_h is not None and query_c is not None)

    pair_cache = []
    for pair in retrieved_pairs:
        pair_delta = get_pair_delta(pair, task_id)
        if pair_delta is None: continue
        h_A              = get_h_pooled(pair['input_smiles'], task_id)
        c                = encode_condition_basis(pair_delta, task_id, h_A=h_A)
        full_ids, labels = make_training_ids(pair['input_smiles'],
                                              pair['output_smiles'], task_id)


        prompt_len = int((labels[0] == -100).sum())


        if prompt_len >= full_ids.shape[1]:
            continue
        pair_cache.append({"h_A": h_A, "c": c,
                           "full_ids": full_ids, "labels": labels,
                           "prompt_len": prompt_len})

    n_skipped   = 0
    n_no_update = 0
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        beta = 0.0 if ADAPTER == "mlp" else BETA * min(1.0, (epoch + 1) / BETA_WARMUP_EPOCHS)
        n_ok  = 0
        for j, cache in enumerate(pair_cache):
            v, mu, log_var = cvae(cache["h_A"], cache["c"])
            if not torch.isfinite(v).all():
                n_skipped += 1
                if _DEBUG["first"]:
                    print(f"    [dbg] ep{epoch} pair{j}: v non-finite "
                          f"(|mu|={float(mu.detach().float().norm()):.3f} "
                          f"lv[{float(log_var.min()):.1f},{float(log_var.max()):.1f}])")
                continue
            handle  = target_layer.register_forward_hook(
                make_hook(v, prompt_len=cache["prompt_len"]))
            ce_loss = model(input_ids=cache["full_ids"], labels=cache["labels"]).loss
            handle.remove()
            kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
            loss = ce_loss if ADAPTER == "mlp" else ce_loss + beta * kl_loss

            if _DEBUG["first"] and epoch == 0 and j < 3:
                print(f"    [dbg] ep0 pair{j}: "
                      f"ce={float(ce_loss):.4f} kl={float(kl_loss):.4f} "
                      f"|v|={float(v.detach().float().norm()):.2f} "
                      f"|h|={float(cache['h_A'].float().norm()):.2f} "
                      f"|c|={float(cache['c'].float().norm()):.2f} "
                      f"lv=[{float(log_var.min()):.1f},{float(log_var.max()):.1f}]")

            if not loss.requires_grad:


                n_skipped += 1
                continue
            if not torch.isfinite(loss):
                n_skipped += 1
                if _DEBUG["first"]:
                    print(f"    [dbg] ep{epoch} pair{j}: loss non-finite "
                          f"(ce={float(ce_loss)} kl={float(kl_loss)}) "
                          f"-> backbone forward is the source")
                continue
            loss.backward()
            n_ok += 1

        if n_ok == 0:
            optimizer.zero_grad()
            n_no_update += 1
            continue


        grads_finite = all(torch.isfinite(p.grad).all()
                           for p in cvae.parameters() if p.grad is not None)
        if not grads_finite:
            optimizer.zero_grad()
            n_skipped   += 1
            n_no_update += 1
            if _DEBUG["first"]:
                print(f"    [dbg] ep{epoch}: non-finite gradient, step skipped")
            continue

        torch.nn.utils.clip_grad_norm_(cvae.parameters(), max_norm=GRAD_CLIP)
        optimizer.step()


        if want_snaps and epoch >= EPOCHS - SNAPSHOT_N:
            v_snap = cvae.det_vector(query_h, query_c, _BASE_RULE[DET_MODE])
            if torch.isfinite(v_snap).all():
                cvae._snapshots.append(v_snap.detach())

    if n_skipped:
        print(f"    [cVAE] skipped {n_skipped} non-finite update(s)")

    if _DEBUG["first"]:
        finite_params = all(torch.isfinite(p).all() for p in cvae.parameters())
        print(f"    [dbg] after training: params finite={finite_params}  "
              f"epochs_with_updates={EPOCHS - n_no_update}")
        _DEBUG["first"] = False

    return cvae


EMPTY = {"valid": False, "correct_dir": False, "actual_delta": None,
         "mae": None, "tanimoto": None, "success": False}

def best_of_k(candidates, k):

    pool = [c for c in candidates[:k] if c is not None]
    if not pool:
        return dict(EMPTY)
    best = min(pool, key=lambda c: c["score"])
    return {"valid": True, "correct_dir": best["correct_dir"],
            "actual_delta": best["actual_delta"], "mae": best["mae"],
            "tanimoto": best["tanimoto"], "success": best["success"]}

def summarize(metrics_list, label):
    n_total    = len(metrics_list)
    valid      = [m for m in metrics_list if m["valid"]]
    correct    = [m for m in valid if m["correct_dir"]]
    maes       = [m["mae"] for m in valid if m["mae"] is not None]
    tans       = [m["tanimoto"] for m in valid if m["tanimoto"] is not None]
    successes  = [m for m in metrics_list if m["success"]]
    return {
        "label"     : label,
        "n"         : n_total,
        "valid_rate": len(valid) / n_total * 100 if n_total else 0.0,
        "dir_acc"   : len(correct) / len(valid) * 100 if valid else 0.0,
        "mean_mae"  : sum(maes) / len(maes) if maes else float('nan'),
        "mean_tan"  : sum(tans) / len(tans) if tans else float('nan'),
        "success_r" : len(successes) / n_total * 100 if n_total else 0.0,
    }


def checkpoint_key(task_id, input_smiles):
    return f"{task_id}::{input_smiles}"

def load_checkpoint():
    done = {}
    try:
        with open(CHECKPOINT_PATH, "r") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    rec = json.loads(line)
                    done[checkpoint_key(rec["task_id"], rec["input_smiles"])] = rec
                except Exception:
                    continue
        print(f"Checkpoint found: {len(done)} molecules already completed.")
    except FileNotFoundError:
        print("No checkpoint found, starting fresh.")
    return done

def append_checkpoint(rec, path=None):
    with open(path or CHECKPOINT_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def load_targets_csv(path):

    targets, skipped = {}, 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                task_id = int(row["task_id"])
                smi     = row["input_smiles"].strip()
                delta   = abs(float(row["target_delta"]))
            except (KeyError, TypeError, ValueError):
                skipped += 1
                continue
            targets.setdefault(task_id, []).append(
                {"input_smiles": smi, "target_delta": delta})
    n = sum(len(v) for v in targets.values())
    print(f"Loaded {n} targets from {path} "
          f"(tasks: {sorted(targets)}; skipped rows: {skipped})")
    return targets


def sample_targets_from_val(val_pairs, task_id, n_test):

    seen, picked = set(), []
    for p in random.sample(val_pairs, len(val_pairs)):
        if p["input_smiles"] not in seen and \
           get_property(p["input_smiles"], task_id) is not None:
            picked.append({"input_smiles": p["input_smiles"],
                           "target_delta": p["target_delta"]})
            seen.add(p["input_smiles"])
        if len(picked) >= n_test: break
    return picked


def evaluate_task(train_buckets, val_buckets, task_id, checkpoint, targets=None):
    random.seed(RANDOM_SEED)
    train_pairs = train_buckets[task_id]

    print(f"\n{'='*70}")
    print(f"Task {task_id}: {TASK_NAMES[task_id]}")
    print(f"{'='*70}")

    if targets is not None:
        seen, test_pairs = set(), []
        for t in targets:
            if t["input_smiles"] in seen: continue
            if get_property(t["input_smiles"], task_id) is None: continue
            test_pairs.append(t)
            seen.add(t["input_smiles"])
            if len(test_pairs) >= N_TEST: break
        print(f"Test molecules (from shared target file): {len(test_pairs)}")
    else:
        test_pairs = sample_targets_from_val(val_buckets[task_id], task_id, N_TEST)
        print(f"Test molecules (sampled from validation split): {len(test_pairs)}")

    records = []
    for i, test_pair in enumerate(test_pairs):
        input_smiles   = test_pair['input_smiles']
        target_delta_y = test_pair['target_delta']
        key            = checkpoint_key(task_id, input_smiles)

        if key in checkpoint:
            records.append(checkpoint[key])
            if (i + 1) % 50 == 0:
                print(f"  [{i+1:03d}/{len(test_pairs)}] resumed from checkpoint")
            continue

        input_prop = get_property(input_smiles, task_id)
        if input_prop is None:
            print(f"  [{i+1:03d}/{len(test_pairs)}] {input_smiles[:40]}  "
                  f"[SKIP - property not computable]")
            continue


        _seed = (RANDOM_SEED ^ zlib.crc32(input_smiles.encode())) & 0x7FFFFFFF
        random.seed(_seed)
        torch.manual_seed(_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(_seed)


        reseed_det_rng(_seed ^ 0x5D1C)
        reseed_pool_rng(_seed ^ 0x2F9B)


        if SKIP_BASELINE:
            greedy_cand   = None
            sampled_cands = [None] * N_SAMPLES
        else:
            greedy_smi  = gen_baseline_greedy(input_smiles, task_id)
            greedy_cand = score_candidate(input_smiles, greedy_smi, task_id,
                                          target_delta_y, input_prop)

            sampled_smis  = gen_baseline_sampled(input_smiles, task_id, N_SAMPLES)
            sampled_cands = [score_candidate(input_smiles, s, task_id,
                                             target_delta_y, input_prop)
                             for s in sampled_smis]

        def _score_arm(smis, det):
            return ([score_candidate(input_smiles, s, task_id,
                                     target_delta_y, input_prop) for s in smis],
                    score_candidate(input_smiles, det, task_id,
                                    target_delta_y, input_prop))

        def _make_rec(cands, dcand, diag):
            return {
                "task_id"       : task_id,
                "input_smiles"  : input_smiles,
                "target_delta"  : target_delta_y,
                "greedy"        : greedy_cand,
                "baseline_cands": sampled_cands,
                "rase_cands"    : cands,
                "rase_det"      : dcand,


                "h_norm"        : diag["h_norm"],
                "c_norm"        : diag["c_norm"],
                "v_norms"       : diag["v_norms"],


                "clamp"         : diag["clamp"],


                "raw"           : [t[:200] if t else t for t in diag["raw"]],
            }


        if SKIP_RASE:


            retrieved  = []
            rase_cands = [None] * N_SAMPLES
            det_cand   = None
            rase_diag  = {"h_norm": None, "c_norm": None,
                          "v_norms": [], "clamp": [], "raw": []}
        else:
            retrieved = retrieve_pairs(train_pairs, target_delta_y, input_smiles,
                                       exclude_smiles=input_smiles,
                                       task_id=task_id)


            if DET_MODE in _SNAPSHOT_MODES:
                _q_h = get_h_pooled(input_smiles, task_id)
                _q_c = encode_condition_basis(target_delta_y, task_id, h_A=_q_h)
            else:
                _q_h = _q_c = None
            cvae = train_cvae(retrieved, task_id, _q_h, _q_c)

            if TEMP_SWEEP:


                _saved_t = LATENT_TEMP
                temp_out = {}
                try:
                    for _t in TEMP_SWEEP:
                        globals()["LATENT_TEMP"] = _t
                        temp_out[_t] = gen_rase(cvae, input_smiles, task_id,
                                                target_delta_y, N_SAMPLES)
                finally:
                    globals()["LATENT_TEMP"] = _saved_t
                for _t in TEMP_SWEEP[1:]:
                    smis_t, det_t, diag_t = temp_out[_t]
                    cands_t, dcand_t = _score_arm(smis_t, det_t)
                    append_checkpoint(_make_rec(cands_t, dcand_t, diag_t),
                                      path=TEMP_PATHS[_t])

                rase_smis, det_smi, rase_diag = temp_out[TEMP_SWEEP[0]]
            elif CAP_SWEEP:

                sweep = gen_rase_cap_sweep(cvae, input_smiles, task_id,
                                           target_delta_y, CAP_SWEEP, N_SAMPLES)
                for cap in CAP_SWEEP[1:]:
                    smis_c, det_c, diag_c = sweep[cap]
                    cands_c, dcand_c = _score_arm(smis_c, det_c)
                    append_checkpoint(_make_rec(cands_c, dcand_c, diag_c),
                                      path=CAP_SWEEP_PATHS[cap])

                rase_smis, det_smi, rase_diag = sweep[CAP_SWEEP[0]]
            else:
                rase_smis, det_smi, rase_diag = gen_rase(
                    cvae, input_smiles, task_id, target_delta_y, N_SAMPLES)

            rase_cands, det_cand = _score_arm(rase_smis, det_smi)


        if (not SKIP_RASE
                and all(c is None for c in rase_cands) and det_cand is None):
            print(f"  !! all RASE candidates invalid for {input_smiles[:40]}")
            print(f"     |h_A|={rase_diag['h_norm']:.1f}  "
                  f"|c|={rase_diag['c_norm']:.1f}  "
                  f"|v|={rase_diag['v_norms']}  "
                  f"ratio={[c['ratio'] if c else None for c in rase_diag['clamp']]}  "
                  f"n_retrieved={len(retrieved)}")
            for j, raw in enumerate(rase_diag["raw"][:2]):
                print(f"     raw[{j}]: {raw[:120]!r}")

        rec = _make_rec(rase_cands, det_cand, rase_diag)
        records.append(rec)
        append_checkpoint(rec)


        def _fmt(sel):
            if not sel["valid"]:
                return "invalid"
            mark = "OK " if sel["success"] else "   "
            return (f"{mark}d={sel['actual_delta']:+7.3f} "
                    f"mae={sel['mae']:6.3f} "
                    f"tan={sel['tanimoto']:.2f}"
                    if sel["tanimoto"] is not None else
                    f"{mark}d={sel['actual_delta']:+7.3f} "
                    f"mae={sel['mae']:6.3f} tan= n/a")

        g1 = best_of_k([greedy_cand], 1)
        b5 = best_of_k(sampled_cands, N_SAMPLES)
        d1 = best_of_k([det_cand], 1)
        r5 = best_of_k(rase_cands, N_SAMPLES)
        print(f"\n[{i+1:03d}/{len(test_pairs)}] {input_smiles[:45]}  "
              f"target={target_delta_y:+.3f}")
        print(f"    GRPO@1 (greedy)  : {_fmt(g1)}")
        print(f"    GRPO@{N_SAMPLES} (sample)  : {_fmt(b5)}")
        print(f"    RASE@1 (det)     : {_fmt(d1)}")
        print(f"    RASE@{N_SAMPLES}           : {_fmt(r5)}", flush=True)


        if (i + 1) % 10 == 0:
            run = {
                "GRPO@1"      : [best_of_k([r["greedy"]], 1)          for r in records],
                f"GRPO@{N_SAMPLES}": [best_of_k(r["baseline_cands"], N_SAMPLES) for r in records],
                "RASE@1(det)" : [best_of_k([r["rase_det"]], 1)        for r in records],
                f"RASE@{N_SAMPLES}": [best_of_k(r["rase_cands"], N_SAMPLES)     for r in records],
            }
            parts = []
            for label, mlist in run.items():
                s = summarize(mlist, label)
                parts.append(f"{label}: {s['success_r']:.1f}%/{s['mean_mae']:.3f}")
            print(f"  --- running (n={len(records)}, success%/MAE)  "
                  + "  ".join(parts), flush=True)

    return records


def main():
    print("Steering configuration:")
    print(f"  adapter      : {ADAPTER}")
    print(f"  alpha        : {ALPHA}")
    print(f"  v_norm_cap   : {V_NORM_CAP}")
    print(f"  steer_prompt : {STEER_PROMPT}")
    print(f"  latent_temp  : {LATENT_TEMP}")
    print(f"  w_sim        : {W_SIM}")
    print(f"  epochs / lr  : {EPOCHS} / {LR}")
    print(f"  pool_mode    : {POOL_MODE}"
          + (f" (mc={POOL_MC}, include_mean={POOL_INCLUDE_MEAN})"
             if POOL_MODE == "diverse" else ""))
    print(f"  det_mode     : {DET_MODE}"
          + (f" (mc={DET_MC})" if DET_MODE == "mean" else ""))
    print(f"  layer        : {INTERMEDIATE_LAYER}")
    print(f"  steer_first_k: {STEER_FIRST_K or 'all positions'}")
    print(f"  skip_baseline: {SKIP_BASELINE}")
    print(f"  skip_rase    : {SKIP_RASE}")
    if TEMP_SWEEP:
        print(f"  latent_temp_sweep: {TEMP_SWEEP}  "
              f"(one adaptation per molecule)")
        for _t in TEMP_SWEEP:
            print(f"      t={_t:<5} -> {TEMP_PATHS[_t]}")
        print("    The progress table below reports the FIRST cell only; "
              "rescore each file separately.")
    print(f"  baseline T/p : {SAMPLE_TEMPERATURE} / {SAMPLE_TOP_P}")
    print(f"  scale_delta  : {SCALE_DELTA}"
          + (f"  (task scale {TASK_DELTA_SCALE.get(_args.task_id)})"
             if SCALE_DELTA != "off" and _args.task_id else ""))
    if CAP_SWEEP:
        print(f"  cap_sweep    : {CAP_SWEEP}  (inference-only clamp, "
              f"one adaptation per molecule)")
        for cap in CAP_SWEEP:
            print(f"      cap={str(cap):<6} -> {CAP_SWEEP_PATHS[cap]}")
        print("    The progress table below reports the FIRST cell only; "
              "rescore each file separately.")
    print(f"  n_test       : {N_TEST}")
    print(f"  checkpoint   : {CHECKPOINT_PATH}")

    print("Loading task buckets...")
    with open("mega_task_buckets_train_fixed.pkl", "rb") as f:
        train_buckets = pickle.load(f)
    with open("mega_task_buckets_val_fixed.pkl", "rb") as f:
        val_buckets = pickle.load(f)

    all_targets = load_targets_csv(TARGETS_CSV) if TARGETS_CSV else None

    checkpoint = load_checkpoint()
    all_rows   = []

    for task_id in TASKS_TO_EVAL:
        task_targets = None
        if all_targets is not None:
            task_targets = all_targets.get(task_id)
            if not task_targets:
                print(f"\nTask {task_id}: no rows in {TARGETS_CSV}, skipping.")
                continue
        records = evaluate_task(train_buckets, val_buckets, task_id,
                                checkpoint, targets=task_targets)
        if not records:
            continue

        methods = {}
        methods["MEGA-GRPO@1 (greedy)"] = [best_of_k([r["greedy"]], 1) for r in records]
        methods["RASE@1 (deterministic)"] = [best_of_k([r["rase_det"]], 1) for r in records]
        for k in K_VALUES:
            methods[f"MEGA-GRPO@{k} (sampling)"] = [best_of_k(r["baseline_cands"], k)
                                                    for r in records]
            methods[f"{'MLP' if ADAPTER == 'mlp' else 'RASE'}@{k}"] = [best_of_k(r["rase_cands"], k) for r in records]

        print(f"\nTask {task_id} ({TASK_NAMES[task_id]}), n={len(records)}")
        print(f"  {'Method':<26} {'Valid%':>8} {'DirAcc%':>9} {'MAE':>9} "
              f"{'Tanimoto':>9} {'Success%':>9}")
        print("  " + "-" * 76)
        for label, mlist in methods.items():
            s = summarize(mlist, label)
            print(f"  {label:<26} {s['valid_rate']:>8.1f} {s['dir_acc']:>9.2f} "
                  f"{s['mean_mae']:>9.4f} {s['mean_tan']:>9.4f} {s['success_r']:>9.1f}")
            all_rows.append({
                "task_id"   : task_id,
                "task_name" : TASK_NAMES[task_id],
                "method"    : label,
                "n"         : s["n"],
                "valid_rate": round(s["valid_rate"], 2),
                "dir_acc"   : round(s["dir_acc"], 2),
                "mean_mae"  : round(s["mean_mae"], 4),
                "mean_tan"  : round(s["mean_tan"], 4),
                "success_r" : round(s["success_r"], 2),
            })

    if not all_rows:
        print("No results.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path  = (f"eval_single_property_task{_task_tag}"
                 f"_{CONFIG_TAG}_{timestamp}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved: {csv_path}")


    print(f"\n{'='*70}")
    print("Average across evaluated tasks")
    print(f"{'='*70}")
    print(f"  {'Method':<26} {'Valid%':>8} {'DirAcc%':>9} {'MAE':>9} {'Success%':>9}")
    print("  " + "-" * 66)
    labels = []
    for row in all_rows:
        if row["method"] not in labels:
            labels.append(row["method"])
    for label in labels:
        rows = [r for r in all_rows if r["method"] == label]
        print(f"  {label:<26} "
              f"{np.mean([r['valid_rate'] for r in rows]):>8.2f} "
              f"{np.mean([r['dir_acc'] for r in rows]):>9.2f} "
              f"{np.mean([r['mean_mae'] for r in rows]):>9.4f} "
              f"{np.mean([r['success_r'] for r in rows]):>9.2f}")

if __name__ == "__main__":
    main()
