"""Multi-property molecular editing with RASE."""

import os
import argparse as _argparse


def _int_list(s):
    s = s.strip()
    if not s:
        return []
    return [int(tok) for tok in s.replace(",", " ").split()]


_parser = _argparse.ArgumentParser(
    description="Multi-property evaluation: MEGA-GRPO baselines and/or RASE.")
_parser.add_argument("--baseline-only", action="store_true",
                     help='Baseline-only mode (not supported by this unified evaluator).')
_parser.add_argument("--gpu", type=str, default=None,
                     help='CUDA device visibility, e.g. 0.')
_parser.add_argument("--configs", type=_int_list, default=None,
                     help='Comma-separated indices of custom multi-property configurations.')
_parser.add_argument("--dataset-tasks", type=_int_list, default=None,
                     help='Comma-separated native multi-property task IDs (201–206).')
_parser.add_argument("--n-test", type=int, default=None,
                     help='Number of evaluation inputs per configuration.')
_parser.add_argument("--n-samples", type=int, default=None,
                     help='Candidate budget per generation round.')
_parser.add_argument("--cvae-batch-size", type=int, default=None,
                     help='Adaptation batch size.')
_parser.add_argument("--epochs", type=int, default=None,
                     help='Adaptation epochs per query.')
_parser.add_argument("--retrieve",
                     choices=["auto", "multi", "single", "cascade"],
                     default="auto",
                     help='Retrieval mode: automatic, joint, independent, or cascade.')
_parser.add_argument("--retrieve-top-k", type=int, default=None,
                     help='Total retrieval budget; omit for the default per-database budget.')
_parser.add_argument("--film", choices=["serial", "joint"], default="serial",
                     help='Serial or joint property conditioning.')
_parser.add_argument("--rase-decode", choices=["greedy", "sample"],
                     default="greedy",
                     help='Token decoding for variational steering.')
_parser.add_argument("--rase-null", action="store_true",
                     help='Include one unsteered candidate in the steering budget.')
_parser.add_argument("--rase-adaptive", action="store_true",
                     help='Use an unsteered probe to decide whether to apply steering.')
_parser.add_argument("--adaptive-tau", type=float, default=None,
                     help='Probe acceptance threshold in units of property tolerance.')
_parser.add_argument("--latent-scale", type=float, default=None,
                     help='Inference-time latent standard deviation multiplier.')
_parser.add_argument("--rase-deterministic", action="store_true",
                     help='Use the posterior mean instead of sampling a latent.')
_parser.add_argument("--temperature", type=float, default=None,
                     help='Nucleus sampling temperature.')
_parser.add_argument("--top-p", type=float, default=None,
                     help='Nucleus sampling probability threshold.')
_parser.add_argument("--adapter", choices=["variational", "mlp"], default="variational",
                     help='Variational steering or independently trained deterministic MLP.')
_args, _unknown = _parser.parse_known_args()
ADAPTER = _args.adapter
if ADAPTER == "mlp":
    _args.rase_deterministic = True
    _args.rase_decode = "sample"
if _unknown:
    print(f"[warn] ignoring unrecognized arguments: {_unknown}")


if _args.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _args.gpu

import pickle
import random
import json
import csv
import numpy as np
from datetime import datetime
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
EPOCHS             = 15 if _args.epochs is None else _args.epochs
CVAE_BATCH_SIZE    = 8 if _args.cvae_batch_size is None else _args.cvae_batch_size
LR                 = 3e-4
BETA               = 0.1
BETA_WARMUP_EPOCHS = 5
GRAD_CLIP          = 1.0
N_SAMPLES          = 5 if _args.n_samples is None else _args.n_samples
N_TEST             = 100 if _args.n_test is None else _args.n_test
RANDOM_SEED        = 42


BASELINE_ONLY      = _args.baseline_only
if BASELINE_ONLY:
    raise SystemExit("This unified script requires full evaluation; omit --baseline-only.")


SAMPLE_TEMPERATURE = 0.7 if _args.temperature is None else _args.temperature
SAMPLE_TOP_P       = 0.9 if _args.top_p is None else _args.top_p
K_VALUES           = [1, 3, 5]


RASE_SAMPLE         = (_args.rase_decode == "sample")
RASE_NULL_CANDIDATE = _args.rase_null
RASE_DETERMINISTIC  = _args.rase_deterministic
LATENT_SCALE        = 1.0 if _args.latent_scale is None else _args.latent_scale
RASE_ADAPTIVE       = _args.rase_adaptive
RETRIEVE_MODE       = _args.retrieve
RETRIEVE_TOP_K      = _args.retrieve_top_k
ADAPTIVE_TAU        = 1.0 if _args.adaptive_tau is None else _args.adaptive_tau

if RASE_DETERMINISTIC and not RASE_SAMPLE:
    print("[warn] --rase-deterministic with --rase-no-sample gives every "
          "steered candidate the same\n"
          "       vector AND the same decode, so they will be identical. "
          "Keep sampling on, or\n"
          "       compare at k=1.")
TANIMOTO_THRESHOLD = 0.4
NORMALIZE_C        = False
SCALE_RATIO        = 0.1
W_SIM              = 1.0
PREFILTER_K        = 500
DIRECTION_PENALTY  = 1000.0


SUCCESS_MAE_THRESH = {
    0: 0.5,
    1: 0.1,
    2: 10.0,
    3: 1.0,
    4: 1.0,
    5: 50.0,
}

MULTI_OBJ_CONFIGS = [
    {
        "name"          : "QED_UP+HBA_UP",
        "objectives"    : [
            {"task_id": 103, "prop_idx": 1, "direction": +1,
             "prompt_phrase": "more like a drug"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
        ],
        "test_source"   : 103,
        "dataset_prompt": None,
    },
    {
        "name"          : "LogP_DOWN+HBA_UP",
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
        ],
        "test_source"   : 101,

        "dataset_prompt": "Can you make molecule {} more soluble in water and with more hydrogen bond acceptors? The output molecule should be similar to the input molecule.",
    },

    {
        "name"          : "LogP_DOWN+HBA_UP+HBD_UP",
        "multi_task_id" : 301,
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 101,
        "dataset_prompt": None,
    },
    {
        "name"          : "LogP_DOWN+TPSA_DOWN+HBA_UP",
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 105, "prop_idx": 2, "direction": -1,
             "prompt_phrase": "higher permeability"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
        ],
        "test_source"   : 101,
        "dataset_prompt": None,
    },
    {
        "name"          : "LogP_DOWN+HBD_UP+HBA_UP",
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
        ],
        "test_source"   : 101,
        "dataset_prompt": None,
    },

    {
        "name"          : "LogP_DOWN+TPSA_DOWN+HBD_UP",
        "multi_task_id" : 304,
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 105, "prop_idx": 2, "direction": -1,
             "prompt_phrase": "higher permeability"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 101,
        "dataset_prompt": None,
    },
    {
        "name"          : "QED_UP+HBA_UP+HBD_UP",
        "multi_task_id" : 305,
        "objectives"    : [
            {"task_id": 103, "prop_idx": 1, "direction": +1,
             "prompt_phrase": "more like a drug"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 103,
        "dataset_prompt": None,
    },

    {
        "name"          : "LogP_DOWN+QED_UP+HBA_UP+HBD_UP",
        "multi_task_id" : 302,
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 103, "prop_idx": 1, "direction": +1,
             "prompt_phrase": "more like a drug"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 101,
        "dataset_prompt": None,
    },

    {
        "name"          : "LogP_DOWN+TPSA_DOWN+HBA_UP+HBD_UP",
        "multi_task_id" : 306,
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 105, "prop_idx": 2, "direction": -1,
             "prompt_phrase": "higher permeability"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 101,
        "dataset_prompt": None,
    },
    {
        "name"          : "QED_UP+TPSA_DOWN+HBA_UP+HBD_UP",
        "multi_task_id" : 307,
        "objectives"    : [
            {"task_id": 103, "prop_idx": 1, "direction": +1,
             "prompt_phrase": "more like a drug"},
            {"task_id": 105, "prop_idx": 2, "direction": -1,
             "prompt_phrase": "higher permeability"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 103,
        "dataset_prompt": None,
    },

    {
        "name"          : "LogP_DOWN+QED_UP+TPSA_DOWN+HBA_UP+HBD_UP",
        "multi_task_id" : 303,
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 103, "prop_idx": 1, "direction": +1,
             "prompt_phrase": "more like a drug"},
            {"task_id": 105, "prop_idx": 2, "direction": -1,
             "prompt_phrase": "higher permeability"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 101,
        "dataset_prompt": None,
    },

    {
        "name"          : "LogP_DOWN+QED_UP+HBA_UP+HBD_UP+TPSA_UP",
        "multi_task_id" : 308,
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 103, "prop_idx": 1, "direction": +1,
             "prompt_phrase": "more like a drug"},
            {"task_id": 106, "prop_idx": 2, "direction": +1,
             "prompt_phrase": "with lower permeability"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 101,
        "dataset_prompt": None,
    },
    {
        "name"          : "QED_UP+TPSA_DOWN+LogP_DOWN+HBA_UP+HBD_UP",
        "multi_task_id" : 309,
        "objectives"    : [
            {"task_id": 103, "prop_idx": 1, "direction": +1,
             "prompt_phrase": "more like a drug"},
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 105, "prop_idx": 2, "direction": -1,
             "prompt_phrase": "higher permeability"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 103,
        "dataset_prompt": None,
    },
]


DATASET_MULTI_CONFIGS = [
    {
        "name"          : "Dataset_201_LogP_DOWN+HBA_UP",
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
        ],
        "test_source"   : 201,
        "dataset_prompt": "Can you make molecule {} more soluble in water and with more hydrogen bond acceptors? The output molecule should be similar to the input molecule.",
        "use_multi_retrieve": True,
        "multi_task_id"  : 201,
    },
    {
        "name"          : "Dataset_202_LogP_UP+HBA_UP",
        "objectives"    : [
            {"task_id": 102, "prop_idx": 0, "direction": +1,
             "prompt_phrase": "less soluble in water"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
        ],
        "test_source"   : 202,
        "dataset_prompt": "Can you make molecule {} less soluble in water and with more hydrogen bond acceptors? The output molecule should be similar to the input molecule.",


        "use_multi_retrieve": True,
        "multi_task_id"  : 202,
    },
    {
        "name"          : "Dataset_203_LogP_DOWN+HBD_UP",
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 203,
        "dataset_prompt": "Can you make molecule {} more soluble in water and with more hydrogen bond donors? The output molecule should be similar to the input molecule.",
        "use_multi_retrieve": True,
        "multi_task_id"  : 203,
    },
    {
        "name"          : "Dataset_204_LogP_UP+HBD_UP",
        "objectives"    : [
            {"task_id": 102, "prop_idx": 0, "direction": +1,
             "prompt_phrase": "less soluble in water"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 204,
        "dataset_prompt": "Can you make molecule {} less soluble in water and with more hydrogen bond donors? The output molecule should be similar to the input molecule.",

        "use_multi_retrieve": True,
        "multi_task_id"  : 204,
    },
    {
        "name"          : "Dataset_205_LogP_DOWN+TPSA_DOWN",
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 105, "prop_idx": 2, "direction": -1,
             "prompt_phrase": "with higher permeability"},
        ],
        "test_source"   : 205,
        "dataset_prompt": "Can you make molecule {} more soluble in water and higher permeability? The output molecule should be similar to the input molecule.",
        "use_multi_retrieve": True,
        "multi_task_id"  : 205,
    },
    {
        "name"          : "Dataset_206_LogP_DOWN+TPSA_UP",
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 106, "prop_idx": 2, "direction": +1,
             "prompt_phrase": "with lower permeability"},
        ],
        "test_source"   : 206,
        "dataset_prompt": "Can you make molecule {} more soluble in water and lower permeability? The output molecule should be similar to the input molecule.",
        "use_multi_retrieve": True,
        "multi_task_id"  : 206,
    },
]


CUSTOM_MULTI_CONFIGS = [
    {
        "name"          : "QED_UP+HBA_UP",
        "objectives"    : [
            {"task_id": 103, "prop_idx": 1, "direction": +1,
             "prompt_phrase": "more like a drug"},
            {"task_id": 107, "prop_idx": 3, "direction": +1,
             "prompt_phrase": "with more hydrogen bond acceptors"},
        ],
        "test_source"   : 103,
        "dataset_prompt": None,
        "use_multi_retrieve": False,
    },
    {
        "name"          : "QED_UP+HBD_UP",
        "objectives"    : [
            {"task_id": 103, "prop_idx": 1, "direction": +1,
             "prompt_phrase": "more like a drug"},
            {"task_id": 108, "prop_idx": 4, "direction": +1,
             "prompt_phrase": "with more hydrogen bond donors"},
        ],
        "test_source"   : 103,
        "dataset_prompt": None,
        "use_multi_retrieve": False,
    },
    {
        "name"          : "LogP_DOWN+QED_UP",
        "objectives"    : [
            {"task_id": 101, "prop_idx": 0, "direction": -1,
             "prompt_phrase": "more soluble in water"},
            {"task_id": 103, "prop_idx": 1, "direction": +1,
             "prompt_phrase": "more like a drug"},
        ],
        "test_source"   : 101,
        "dataset_prompt": None,
        "use_multi_retrieve": False,
    },
]

DATASET_CONFIGS_TO_RUN = [204]
USE_DATASET_CONFIGS    = False
CONFIGS_TO_RUN         = [2, 5, 6, 7, 8, 9, 10, 11, 12]
USE_CUSTOM_CONFIGS     = False
CUSTOM_CONFIGS_TO_RUN  = [0, 1]


if _args.dataset_tasks:
    DATASET_CONFIGS_TO_RUN = _args.dataset_tasks
    USE_DATASET_CONFIGS    = True
    USE_CUSTOM_CONFIGS     = False
elif _args.configs:
    CONFIGS_TO_RUN         = _args.configs
    USE_DATASET_CONFIGS    = False
    USE_CUSTOM_CONFIGS     = False

PROP_IDX_MAP     = {"LogP": 0, "QED": 1, "TPSA": 2, "HBA": 3, "HBD": 4, "MW": 5}
PROP_NAME_MAP    = {v: k for k, v in PROP_IDX_MAP.items()}
PROP_IDX_MAP_INV = {v: k for k, v in PROP_IDX_MAP.items()}
N_PROPS          = 6


USE_BASIS           = True
USE_SCALAR          = False
USE_RANDOM_BASIS    = False
ZERO_SECONDARY_DELTA  = False
USE_SEPARATE_CVAE    = False
USE_SERIAL_FILM      = (_args.film == "serial")


_mode     = "combined" if (USE_BASIS and USE_SCALAR) else ("basis" if USE_BASIS else "scalar")
if USE_RANDOM_BASIS and USE_BASIS:
    _mode = "random"
_zero     = "_zerosec" if ZERO_SECONDARY_DELTA else ""
_sep      = "_sep" if USE_SEPARATE_CVAE else ""
_serial   = "_serial" if USE_SERIAL_FILM else ""
_cfg_type = "dataset" if USE_DATASET_CONFIGS else "custom"
_rsamp = "_rsamp" if RASE_SAMPLE else ""
_rdet  = "_rdet" if RASE_DETERMINISTIC else ""
_lsc   = "" if LATENT_SCALE == 1.0 else f"_ls{LATENT_SCALE:g}"
_adp   = f"_adapt{ADAPTIVE_TAU:g}" if RASE_ADAPTIVE else ""
_ret   = "" if RETRIEVE_MODE == "auto" else f"_{RETRIEVE_MODE}ret"
_rtk   = "" if RETRIEVE_TOP_K is None else f"_k{RETRIEVE_TOP_K}"


_tmp   = "" if SAMPLE_TEMPERATURE == 0.7 else f"_t{SAMPLE_TEMPERATURE:g}"
_topp  = "" if SAMPLE_TOP_P == 0.9 else f"_p{SAMPLE_TOP_P:g}"
_rnull = "_rnull" if RASE_NULL_CANDIDATE else ""


_r2sgn = "_r2sgn"
CHECKPOINT_PATH = (f"checkpoint_progress_multi_v10_{_cfg_type}_{_mode}"
                   f"{_zero}{_sep}{_serial}{_rsamp}{_rnull}{_rdet}{_lsc}{_adp}{_ret}{_rtk}{_tmp}{_topp}"
                   f"{_r2sgn}_successfirst_adapter{ADAPTER}_n{N_TEST}_s{N_SAMPLES}_e{EPOCHS}_b{CVAE_BATCH_SIZE}_train.jsonl")


BASELINE_CKPT_PATH = f"checkpoint_baseline_multi_successfirst_{_cfg_type}_k{N_SAMPLES}.jsonl"

PROP_FUNCTIONS = {
    0: lambda mol: Descriptors.MolLogP(mol),
    1: lambda mol: QED.qed(mol),
    2: lambda mol: Descriptors.TPSA(mol),
    3: lambda mol: float(Descriptors.NumHAcceptors(mol)),
    4: lambda mol: float(Descriptors.NumHDonors(mol)),
    5: lambda mol: Descriptors.MolWt(mol),
}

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


TASK_FOR_PROP_DIR = {
    (0, -1): 101, (0, +1): 102,
    (1, +1): 103, (1, -1): 104,
    (2, -1): 105, (2, +1): 106,
    (3, +1): 107,
    (4, +1): 108,
}


print("Loading W_all_dictionary.npy ...")
W_np  = np.load("W_all_dictionary.npy")
if USE_BASIS and USE_SCALAR:
    C_DIM = W_np.shape[0] + N_PROPS
elif USE_BASIS:
    C_DIM = W_np.shape[0]
else:
    C_DIM = N_PROPS
print(f"  shape={W_np.shape}  USE_BASIS={USE_BASIS}  USE_SCALAR={USE_SCALAR}  USE_RANDOM_BASIS={USE_RANDOM_BASIS}  C_DIM={C_DIM}")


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
if USE_RANDOM_BASIS and USE_BASIS:
    torch.manual_seed(42)
    W_rand = torch.randn(W_np.shape[0], W_np.shape[1])
    W_rand = W_rand / W_rand.norm(dim=0, keepdim=True)
    W = W_rand.to(target_dtype).cuda()
    print(f"  Using RANDOM unit-normalized basis")
else:
    W = torch.from_numpy(W_np).to(target_dtype).cuda()
    print(f"  Using PLS basis")

def find_layer(model, layer_idx):
    for name, module in model.named_modules():
        if f'layers.{layer_idx}' in name:
            if name.split(f'layers.{layer_idx}')[-1] == '':
                return module
    raise RuntimeError(f"layers.{layer_idx} not found.")

target_layer = find_layer(model, INTERMEDIATE_LAYER)


def encode_condition_multi(delta_dict, h_A=None):

    delta_vec = torch.zeros(N_PROPS, dtype=target_dtype, device="cuda")
    for prop_idx, delta in delta_dict.items():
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

        hidden = self.net(h)
        return self.mu_head(hidden), self.log_var_head(hidden)

class CVAEDecoder(nn.Module):
    def __init__(self, z_dim, output_dim, hidden_dim, c_dim):
        super().__init__()


        self.gamma_net = nn.Sequential(
            nn.Linear(c_dim, z_dim),
            nn.Tanh(),
        )
        self.beta_net = nn.Linear(c_dim, z_dim)

        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z, c):
        gamma = self.gamma_net(c)
        beta  = self.beta_net(c)
        z_mod = z * (1 + gamma) + beta
        return self.net(z_mod)

class CVAE(nn.Module):
    def __init__(self, llm_hidden_dim, z_dim=Z_DIM, hidden_dim=HIDDEN_DIM, c_dim=C_DIM):
        super().__init__()
        self.encoder = CVAEEncoder(llm_hidden_dim, z_dim, hidden_dim, c_dim)
        self.decoder = CVAEDecoder(z_dim, llm_hidden_dim, hidden_dim, c_dim)
    def reparameterize(self, mu, log_var, scale=1.0):

        return mu + scale * torch.exp(0.5 * log_var) * torch.randn_like(mu)
    def forward(self, h, c):
        mu, log_var = self.encoder(h, c)
        return self.decoder(self.reparameterize(mu, log_var), c), mu, log_var
    @torch.no_grad()
    def sample(self, h, c, n_samples=1):
        mu, log_var = self.encoder(h, c)
        return [self.decoder(self.reparameterize(mu, log_var, LATENT_SCALE), c)
                for _ in range(n_samples)]

    @torch.no_grad()
    def sample_deterministic(self, h, c):

        mu, _ = self.encoder(h, c)
        return self.decoder(mu, c)

    @torch.no_grad()
    def sample_deterministic_serial(self, h, objectives, target_deltas):

        mu, _ = self.encoder(h, None)
        z = mu
        for obj in objectives:
            pidx         = obj['prop_idx']
            signed_delta = target_deltas[pidx] * obj['direction']
            delta_vec    = torch.zeros(N_PROPS, dtype=z.dtype, device=z.device)
            delta_vec[pidx] = signed_delta
            if USE_BASIS:
                c_single = (delta_vec @ W.T).unsqueeze(0)
            else:
                c_single = delta_vec.unsqueeze(0)
            gamma = self.decoder.gamma_net(c_single)
            beta  = self.decoder.beta_net(c_single)
            z     = z * (1 + gamma) + beta
        return self.decoder.net(z)

    @torch.no_grad()
    def sample_serial(self, h, objectives, target_deltas, n_samples=1):

        mu, log_var = self.encoder(h, None)
        results = []
        for _ in range(n_samples):
            z = self.reparameterize(mu, log_var, LATENT_SCALE)

            for obj in objectives:
                pidx         = obj['prop_idx']
                signed_delta = target_deltas[pidx] * obj['direction']
                delta_vec    = torch.zeros(N_PROPS, dtype=z.dtype, device=z.device)
                delta_vec[pidx] = signed_delta
                if USE_BASIS:
                    c_single = (delta_vec @ W.T).unsqueeze(0)
                else:
                    c_single = delta_vec.unsqueeze(0)

                gamma = self.decoder.gamma_net(c_single)
                beta  = self.decoder.beta_net(c_single)
                z     = z * (1 + gamma) + beta

            v = self.decoder.net(z)
            results.append(v)
        return results


class DeterministicMLP(CVAE):

    def _latent(self, h):
        return self.encoder.mu_head(self.encoder.net(h))

    def forward(self, h, c):
        z = self._latent(h)
        return self.decoder(z, c), z, torch.zeros_like(z)

    @torch.no_grad()
    def sample_deterministic(self, h, c):
        return self.decoder(self._latent(h), c)

    @torch.no_grad()
    def sample_deterministic_serial(self, h, objectives, target_deltas):
        z = self._latent(h)
        for obj in objectives:
            pidx = obj['prop_idx']
            delta = torch.zeros(N_PROPS, dtype=z.dtype, device=z.device)
            delta[pidx] = target_deltas[pidx] * obj['direction']
            c = (delta @ W.T).unsqueeze(0) if USE_BASIS else delta.unsqueeze(0)
            z = z * (1 + self.decoder.gamma_net(c)) + self.decoder.beta_net(c)
        return self.decoder.net(z)

    @torch.no_grad()
    def sample(self, h, c, n_samples=1):
        return [self.sample_deterministic(h, c)] * n_samples

    @torch.no_grad()
    def sample_serial(self, h, objectives, target_deltas, n_samples=1):
        return [self.sample_deterministic_serial(h, objectives, target_deltas)] * n_samples


def make_hook(v, detach_v=False):
    v_vec = v.detach() if detach_v else v
    def hook(module, input, output):
        raw     = output[0] if isinstance(output, tuple) else output
        hidden  = raw if isinstance(raw, torch.Tensor) else raw[0]
        steered = hidden + v_vec.unsqueeze(1).expand_as(hidden)
        if isinstance(output, tuple):
            return (steered,) + output[1:]
        return steered
    return hook


def make_prompt_ids(smiles, prompt_template):
    text = (f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{prompt_template.format(smiles)}"
            f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    return tokenizer(text, return_tensors="pt").input_ids.cuda()

def make_training_ids(input_smiles, output_smiles, prompt_template):
    prompt_text = (f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                   f"{prompt_template.format(input_smiles)}"
                   f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    full_text   = prompt_text + output_smiles + tokenizer.eos_token
    prompt_ids  = tokenizer(prompt_text, return_tensors="pt").input_ids.cuda()
    full_ids    = tokenizer(full_text,   return_tensors="pt").input_ids.cuda()
    labels      = full_ids.clone()
    labels[:, :prompt_ids.shape[1]] = -100
    return full_ids, labels


def get_prop_value(smiles, prop_idx):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return None
        return PROP_FUNCTIONS[prop_idx](mol)
    except Exception:
        return None

def tanimoto(a, b):
    try:
        ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
        if ma is None or mb is None: return None
        fa = AllChem.GetMorganFingerprintAsBitVect(ma, 2, 2048)
        fb = AllChem.GetMorganFingerprintAsBitVect(mb, 2, 2048)
        return DataStructs.TanimotoSimilarity(fa, fb)
    except Exception:
        return None

def extract_smiles(text):
    for token in text.strip().split():
        if Chem.MolFromSmiles(token) is not None:
            return token
    candidate = text.strip().split('\n')[0].strip()
    return candidate if Chem.MolFromSmiles(candidate) else None

@torch.no_grad()
def get_h_pooled(smiles, prompt_template):
    ids = make_prompt_ids(smiles, prompt_template)
    h   = model(ids, output_hidden_states=True).hidden_states[INTERMEDIATE_LAYER]
    return h.mean(dim=1).to(target_dtype)


def compute_real_pair_deltas_rdkit(pair, objectives):

    mol_in  = Chem.MolFromSmiles(pair['input_smiles'])
    mol_out = Chem.MolFromSmiles(pair['output_smiles'])
    if mol_in is None or mol_out is None:
        return None
    deltas = {}
    for obj in objectives:
        pidx   = obj['prop_idx']
        v_in   = PROP_FUNCTIONS[pidx](mol_in)
        v_out  = PROP_FUNCTIONS[pidx](mol_out)
        deltas[pidx] = v_out - v_in
    return deltas

def compute_real_pair_deltas(pair, objectives, primary_task_id=None):

    mol_in  = Chem.MolFromSmiles(pair['input_smiles'])
    mol_out = Chem.MolFromSmiles(pair['output_smiles'])
    if mol_in is None or mol_out is None:
        return None

    deltas = {}
    for obj in objectives:
        pidx = obj['prop_idx']
        if ZERO_SECONDARY_DELTA and primary_task_id is not None                 and obj['task_id'] != primary_task_id:
            deltas[pidx] = 0.0
        else:
            v_in  = PROP_FUNCTIONS[pidx](mol_in)
            v_out = PROP_FUNCTIONS[pidx](mol_out)
            deltas[pidx] = v_out - v_in

    return deltas


def build_multi_prompt(objectives):
    phrases = [obj["prompt_phrase"] for obj in objectives]
    combined = " and ".join(phrases)
    return f"Can you make molecule {{}} {combined}? The output molecule should be similar to the input molecule."


def retrieve_corrective_pairs(pools, pidx, need_signed, target_smiles,
                              exclude_smiles, top_k=TOP_K_PAIRS,
                              scan_cap=4000):

    target_mol = Chem.MolFromSmiles(target_smiles)
    if target_mol is None:
        return []
    target_fp = AllChem.GetMorganFingerprintAsBitVect(target_mol, 2, 2048)

    seen, scored = set(), []
    scanned = 0
    for pool in pools:
        for p in pool:
            if scanned >= scan_cap:
                break
            scanned += 1
            smi_in = p.get('input_smiles')
            if smi_in is None or smi_in == exclude_smiles or smi_in in seen:
                continue
            mol_in  = Chem.MolFromSmiles(smi_in)
            mol_out = Chem.MolFromSmiles(p.get('output_smiles') or "")
            if mol_in is None or mol_out is None:
                continue
            try:
                actual = PROP_FUNCTIONS[pidx](mol_out) - PROP_FUNCTIONS[pidx](mol_in)
            except Exception:
                continue
            if actual * need_signed <= 0:
                continue
            seen.add(smi_in)
            fp  = AllChem.GetMorganFingerprintAsBitVect(mol_in, 2, 2048)
            sim = DataStructs.TanimotoSimilarity(target_fp, fp)
            scored.append((abs(actual - need_signed), sim, p))
        if scanned >= scan_cap:
            break

    if not scored:
        return []
    max_dd = max(d for d, _, _ in scored) or 1.0
    scored.sort(key=lambda x: x[0] / max_dd + W_SIM * (1 - x[1]))
    return [p for _, _, p in scored[:top_k]]


def retrieve_pairs_for_objective(all_pairs, target_delta, target_smiles,
                                 exclude_smiles, top_k=TOP_K_PAIRS):
    candidates = [p for p in all_pairs if p['input_smiles'] != exclude_smiles]
    abs_target = abs(target_delta)
    candidates.sort(key=lambda p: abs(p['target_delta'] - abs_target))
    prefiltered = candidates[:PREFILTER_K]

    target_mol = Chem.MolFromSmiles(target_smiles)
    if target_mol is None:
        return prefiltered[:top_k]

    target_fp   = AllChem.GetMorganFingerprintAsBitVect(target_mol, 2, 2048)
    delta_dists = [abs(p['target_delta'] - abs_target) for p in prefiltered]
    max_dd      = max(delta_dists) if delta_dists else 1.0
    if max_dd == 0:
        max_dd = 1.0

    scored = []
    for p, ddist in zip(prefiltered, delta_dists):
        mol = Chem.MolFromSmiles(p['input_smiles'])
        if mol is None: continue
        fp  = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        sim = DataStructs.TanimotoSimilarity(target_fp, fp)
        scored.append((p, ddist / max_dd + W_SIM * (1 - sim)))

    scored.sort(key=lambda x: x[1])
    seen, selected = set(), []
    for p, _ in scored:
        if p['input_smiles'] not in seen:
            selected.append(p)
            seen.add(p['input_smiles'])
        if len(selected) >= top_k:
            break
    return selected


def retrieve_pairs_multi_property(all_pairs, target_deltas, objectives,
                                   target_smiles, exclude_smiles, top_k=TOP_K_PAIRS):

    candidates = [p for p in all_pairs if p['input_smiles'] != exclude_smiles]
    if not candidates:
        return []


    primary_pidx  = objectives[0]['prop_idx']
    primary_target = target_deltas[primary_pidx]
    candidates.sort(key=lambda p: abs((p['target_delta'] or 0) - abs(primary_target)))
    prefiltered = candidates[:PREFILTER_K]

    target_mol = Chem.MolFromSmiles(target_smiles)
    if target_mol is None:
        return prefiltered[:top_k]
    target_fp = AllChem.GetMorganFingerprintAsBitVect(target_mol, 2, 2048)


    prop_delta_dists = {obj['prop_idx']: [] for obj in objectives}
    valid_pairs = []
    for p in prefiltered:
        mol_in  = Chem.MolFromSmiles(p['input_smiles'])
        mol_out = Chem.MolFromSmiles(p['output_smiles'])
        if mol_in is None or mol_out is None:
            continue
        dists = {}
        for obj in objectives:
            pidx   = obj['prop_idx']
            actual = PROP_FUNCTIONS[pidx](mol_out) - PROP_FUNCTIONS[pidx](mol_in)
            target = target_deltas[pidx] * obj['direction']
            dists[pidx] = abs(actual - target)
        valid_pairs.append((p, dists))

    if not valid_pairs:
        return prefiltered[:top_k]


    max_dists = {}
    for obj in objectives:
        pidx = obj['prop_idx']
        vals = [d[pidx] for _, d in valid_pairs]
        max_dists[pidx] = max(vals) if vals else 1.0
        if max_dists[pidx] == 0:
            max_dists[pidx] = 1.0


    scored = []
    for p, dists in valid_pairs:
        mol = Chem.MolFromSmiles(p['input_smiles'])
        if mol is None: continue
        fp  = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        sim = DataStructs.TanimotoSimilarity(target_fp, fp)
        delta_score = sum(dists[obj['prop_idx']] / max_dists[obj['prop_idx']]
                         for obj in objectives)
        scored.append((p, delta_score + W_SIM * (1 - sim)))

    scored.sort(key=lambda x: x[1])
    seen, selected = set(), []
    for p, _ in scored:
        if p['input_smiles'] not in seen:
            selected.append(p)
            seen.add(p['input_smiles'])
        if len(selected) >= top_k:
            break
    return selected


def _pad_batch(items):

    maxlen = max(it["full_ids"].shape[1] for it in items)
    pad_id = tokenizer.pad_token_id
    ids    = torch.full((len(items), maxlen), pad_id, dtype=torch.long, device="cuda")
    labels = torch.full((len(items), maxlen), -100, dtype=torch.long, device="cuda")
    mask   = torch.zeros((len(items), maxlen), dtype=torch.long, device="cuda")
    for i, it in enumerate(items):
        n = it["full_ids"].shape[1]
        ids[i, :n]    = it["full_ids"][0]
        labels[i, :n] = it["labels"][0]
        mask[i, :n]   = 1
    return ids, labels, mask


@torch.enable_grad()
def train_cvae_multi(training_samples, multi_prompt, batch_size=None):

    batch_size = CVAE_BATCH_SIZE if batch_size is None else batch_size
    cvae = (DeterministicMLP if ADAPTER == "mlp" else CVAE)(llm_hidden_dim=model.config.hidden_size).to("cuda").to(dtype=target_dtype)
    optimizer = torch.optim.AdamW(cvae.parameters(), lr=LR, weight_decay=1e-2)


    pair_cache = []
    h_cache    = {}
    for sample in training_samples:
        pair     = sample["pair"]
        c_dict   = sample["c_dict"]

        smi = pair['input_smiles']
        if smi not in h_cache:
            h_cache[smi] = get_h_pooled(smi, multi_prompt)
        h_A      = h_cache[smi]
        c        = encode_condition_multi(c_dict, h_A=h_A)

        full_ids, labels = make_training_ids(
            pair['input_smiles'], pair['output_smiles'],
            TASK_PROMPTS.get(sample["task_id"], multi_prompt)
        )
        pair_cache.append({"h_A": h_A, "c": c, "full_ids": full_ids, "labels": labels})

    if not pair_cache:
        return cvae


    pair_cache.sort(key=lambda it: it["full_ids"].shape[1])
    batches = [pair_cache[i:i + batch_size]
               for i in range(0, len(pair_cache), batch_size)]

    n_skipped = 0
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        beta = 0.0 if ADAPTER == "mlp" else BETA * min(1.0, (epoch + 1) / BETA_WARMUP_EPOCHS)
        for items in batches:
            h = torch.cat([it["h_A"] for it in items], dim=0)
            cc = torch.cat([it["c"] for it in items], dim=0)
            v, mu, log_var = cvae(h, cc)
            if not torch.isfinite(v).all():
                n_skipped += 1
                continue
            ids, labels, mask = _pad_batch(items)
            handle  = target_layer.register_forward_hook(make_hook(v))
            try:
                logits = model(input_ids=ids, attention_mask=mask).logits
            finally:
                handle.remove()


            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            tok_loss = torch.nn.functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)).float(),
                shift_labels.reshape(-1),
                ignore_index=-100, reduction="none",
            ).view(shift_labels.shape)
            n_tok  = (shift_labels != -100).sum(dim=1).clamp(min=1)
            ce_per = tok_loss.sum(dim=1) / n_tok
            kl_per = -0.5 * torch.mean(
                1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
            loss = ce_per.sum() if ADAPTER == "mlp" else (ce_per + beta * kl_per).sum()
            if not torch.isfinite(loss):
                n_skipped += 1
                continue
            loss.backward()
        torch.nn.utils.clip_grad_norm_(cvae.parameters(), max_norm=GRAD_CLIP)
        optimizer.step()

    if n_skipped:
        print(f"    [cVAE] skipped {n_skipped} non-finite batch update(s)")
    return cvae


def rase_gen_kwargs():

    if RASE_SAMPLE:
        return {"do_sample": True, "temperature": SAMPLE_TEMPERATURE,
                "top_p": SAMPLE_TOP_P}


    return {"do_sample": False}


@torch.no_grad()
def generate_cvae_multi(cvae, input_smiles, target_deltas, objectives, multi_prompt,
                        use_serial=True, audit=None):

    h_A = get_h_pooled(input_smiles, multi_prompt)
    signed_deltas = {obj['prop_idx']: target_deltas[obj['prop_idx']] * obj['direction']
                     for obj in objectives}
    c   = encode_condition_multi(signed_deltas, h_A=h_A)

    in_vals = {}
    for obj in objectives:
        v = get_prop_value(input_smiles, obj['prop_idx'])
        if v is None: return None
        in_vals[obj['prop_idx']] = v


    n_steer = N_SAMPLES - (1 if RASE_NULL_CANDIDATE else 0)
    n_steer = max(n_steer, 1)
    if RASE_DETERMINISTIC:


        v_det = (cvae.sample_deterministic_serial(h_A, objectives, target_deltas)
                 if use_serial else cvae.sample_deterministic(h_A, c))
        vs = [v_det] * n_steer
    elif use_serial:
        vs = cvae.sample_serial(h_A, objectives, target_deltas, n_samples=n_steer)
    else:
        vs = cvae.sample(h_A, c, n_samples=n_steer)
    vs = list(vs) + ([None] if RASE_NULL_CANDIDATE else [])

    def generate_one(v):

        prompt_ids = make_prompt_ids(input_smiles, multi_prompt)
        handle = (None if v is None
                  else target_layer.register_forward_hook(make_hook(v, detach_v=True)))
        try:
            out = model.generate(
                input_ids=prompt_ids, max_new_tokens=64, use_cache=True,
                pad_token_id=tokenizer.pad_token_id, **rase_gen_kwargs(),
            )
        finally:
            if handle is not None:
                handle.remove()
        text    = tokenizer.decode(out[0][prompt_ids.shape[1]:], skip_special_tokens=True)
        out_smi = extract_smiles(text)
        if out_smi is None:
            return None

        out_vals = {}
        for obj in objectives:
            v_out = get_prop_value(out_smi, obj['prop_idx'])
            if v_out is None:
                return None
            out_vals[obj['prop_idx']] = v_out

        actual_deltas = {obj['prop_idx']: out_vals[obj['prop_idx']] - in_vals[obj['prop_idx']]
                         for obj in objectives}
        dir_correct = all(
            (actual_deltas[obj['prop_idx']] * obj['direction']) > 0
            for obj in objectives
        )
        err = {obj['prop_idx']:
               abs(actual_deltas[obj['prop_idx']]
                   - target_deltas[obj['prop_idx']] * obj['direction'])
               for obj in objectives}


        combined_mae = sum(err.values())


        max_norm = max((err[p] / SUCCESS_MAE_THRESH.get(p, float('inf'))
                        for p in err), default=float('inf'))
        score = combined_mae if dir_correct else combined_mae + DIRECTION_PENALTY
        tan   = tanimoto(input_smiles, out_smi)
        return {
            "smiles"        : out_smi,
            "actual_deltas" : actual_deltas,
            "mae_per_prop"  : err,
            "combined_mae"  : combined_mae,
            "max_norm"      : max_norm,
            "success"       : bool(dir_correct and max_norm <= 1.0 and
                                   tan is not None and tan >= TANIMOTO_THRESHOLD),
            "dir_correct"   : dir_correct,
            "tanimoto"      : tan,
            "score"         : score,


            "unsteered"     : v is None,
        }

    candidates = []
    routed_unsteered = False
    if RASE_ADAPTIVE:


        probe = generate_one(None)
        candidates.append(probe)
        if probe is not None:
            routed_unsteered = (probe["dir_correct"]
                                and probe["max_norm"] <= ADAPTIVE_TAU
                                and probe["tanimoto"] is not None
                                and probe["tanimoto"] >= TANIMOTO_THRESHOLD)
        rest = [None] * (N_SAMPLES - 1) if routed_unsteered else list(vs)[:N_SAMPLES - 1]
        for v in rest:
            got = generate_one(v)
            candidates.append(got)
    else:
        for v in vs:
            got = generate_one(v)
            candidates.append(got)

    if audit is not None:
        audit["rase_round1"] = candidates
    best = best_of_k_multi(candidates, len(candidates))
    if best is None: return None
    best = dict(best)
    best["routed_unsteered"] = routed_unsteered
    return best


def generate_cvae_multi_refine(cvae, input_smiles, target_deltas, objectives,
                                multi_prompt, train_buckets, use_serial=False, audit=None):


    result_r1 = generate_cvae_multi(cvae, input_smiles, target_deltas,
                                    objectives, multi_prompt, use_serial=use_serial, audit=audit)
    if result_r1 is None:
        return None


    failed_objs = []
    for obj in objectives:
        pidx         = obj['prop_idx']
        actual_delta = result_r1["actual_deltas"][pidx]
        dir_ok       = (actual_delta * obj['direction']) > 0
        mae          = abs(actual_delta - target_deltas[pidx] * obj['direction'])
        if not dir_ok or mae > SUCCESS_MAE_THRESH.get(pidx, float('inf')):
            failed_objs.append(obj)

    if not failed_objs:

        return result_r1


    print("  [r2] " + "  ".join(
        f"{PROP_NAME_MAP[o['prop_idx']]}="
        f"{target_deltas[o['prop_idx']] * o['direction'] - result_r1['actual_deltas'][o['prop_idx']]:+.3f}"
        f"({'over' if (target_deltas[o['prop_idx']] * o['direction'] - result_r1['actual_deltas'][o['prop_idx']]) * o['direction'] < 0 else 'under'})"
        for o in failed_objs), flush=True)


    smi_r1 = result_r1["smiles"]


    remaining_signed = {}
    for obj in failed_objs:
        pidx            = obj['prop_idx']
        achieved        = result_r1["actual_deltas"][pidx]
        original_target = target_deltas[pidx] * obj['direction']
        remaining_signed[pidx] = original_target - achieved


    training_samples_r2 = []
    for obj in failed_objs:
        pidx      = obj['prop_idx']
        need      = remaining_signed[pidx]
        need_dir  = 1 if need > 0 else -1
        task_need = TASK_FOR_PROP_DIR.get((pidx, need_dir))
        if task_need is not None and task_need in train_buckets:


            pairs_ = retrieve_pairs_for_objective(
                train_buckets[task_need], abs(need),
                smi_r1, exclude_smiles=smi_r1
            )
        else:


            pools  = [train_buckets[o["task_id"]] for o in objectives
                      if o["task_id"] in train_buckets]
            pairs_ = retrieve_corrective_pairs(
                pools, pidx, need, smi_r1, exclude_smiles=smi_r1
            )
        for p in pairs_:
            mol_in  = Chem.MolFromSmiles(p['input_smiles'])
            mol_out = Chem.MolFromSmiles(p['output_smiles'])
            if mol_in is None or mol_out is None: continue
            actual = PROP_FUNCTIONS[pidx](mol_out) - PROP_FUNCTIONS[pidx](mol_in)

            joint_c = {}
            for obj2 in objectives:
                pidx2  = obj2['prop_idx']
                actual2 = PROP_FUNCTIONS[pidx2](mol_out) - PROP_FUNCTIONS[pidx2](mol_in)
                joint_c[pidx2] = actual2
            training_samples_r2.append({
                "pair"   : p,
                "task_id": obj["task_id"],
                "c_dict" : {pidx: actual},
            })
            training_samples_r2.append({
                "pair"   : p,
                "task_id": obj["task_id"],
                "c_dict" : joint_c,
            })

    if not training_samples_r2:
        return result_r1


    cvae_r2 = train_cvae_multi(training_samples_r2, multi_prompt)


    signed_remaining = {obj['prop_idx']: remaining_signed[obj['prop_idx']]
                        for obj in failed_objs}

    signed_all = {}
    for obj in objectives:
        pidx = obj['prop_idx']
        if obj in failed_objs:
            signed_all[pidx] = signed_remaining[pidx]
        else:
            signed_all[pidx] = 0.0

    h_A_r2 = get_h_pooled(smi_r1, multi_prompt)
    c_r2   = encode_condition_multi(signed_all, h_A=h_A_r2)

    in_vals_r2 = {}
    orig_vals  = {}
    for obj in objectives:
        pidx = obj['prop_idx']
        v    = get_prop_value(smi_r1, pidx)
        v0   = get_prop_value(input_smiles, pidx)
        if v is None or v0 is None: return result_r1
        in_vals_r2[pidx] = v
        orig_vals[pidx]  = v0

    if RASE_DETERMINISTIC:
        vs_r2 = [cvae_r2.sample_deterministic(h_A_r2, c_r2)] * N_SAMPLES
    else:
        vs_r2 = cvae_r2.sample(h_A_r2, c_r2, n_samples=N_SAMPLES)
    candidates = []
    for v in vs_r2:
        prompt_ids = make_prompt_ids(smi_r1, multi_prompt)
        handle     = target_layer.register_forward_hook(make_hook(v, detach_v=True))
        try:
            out = model.generate(
                input_ids=prompt_ids, max_new_tokens=64, use_cache=True,
                pad_token_id=tokenizer.pad_token_id, **rase_gen_kwargs(),
            )
        finally:
            handle.remove()
        text    = tokenizer.decode(out[0][prompt_ids.shape[1]:], skip_special_tokens=True)
        out_smi = extract_smiles(text)
        cand = score_candidate_multi(input_smiles, out_smi, objectives,
                                     target_deltas, orig_vals)
        candidates.append(cand)

    if audit is not None:
        audit["rase_round2"] = candidates
    best_r2 = best_of_k_multi(candidates, len(candidates))
    if best_r2 is not None and selection_key(best_r2) < selection_key(result_r1):
        return dict(best_r2, refined=True, unsteered=False)
    return dict(result_r1, refined=False)


@torch.no_grad()
def generate_baseline(input_smiles, prompt_template):

    prompt_ids = make_prompt_ids(input_smiles, prompt_template)
    out        = model.generate(
        input_ids=prompt_ids, max_new_tokens=64, use_cache=True,
        pad_token_id=tokenizer.pad_token_id, do_sample=False,
    )
    text = tokenizer.decode(out[0][prompt_ids.shape[1]:], skip_special_tokens=True)
    return extract_smiles(text)


@torch.no_grad()
def generate_baseline_sampled(input_smiles, prompt_template, n_samples=N_SAMPLES):

    prompt_ids  = make_prompt_ids(input_smiles, prompt_template)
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


def input_values(input_smiles, objectives):
    vals = {}
    for obj in objectives:
        v = get_prop_value(input_smiles, obj['prop_idx'])
        if v is None:
            return None
        vals[obj['prop_idx']] = v
    return vals


def score_candidate_multi(input_smiles, out_smi, objectives, target_deltas,
                          in_vals):

    if out_smi is None:
        return None
    out_vals = {}
    for obj in objectives:
        v_out = get_prop_value(out_smi, obj['prop_idx'])
        if v_out is None:
            return None
        out_vals[obj['prop_idx']] = v_out

    actual_deltas = {obj['prop_idx']: out_vals[obj['prop_idx']] - in_vals[obj['prop_idx']]
                     for obj in objectives}
    dir_correct = all((actual_deltas[o['prop_idx']] * o['direction']) > 0
                      for o in objectives)
    combined_mae = sum(
        abs(actual_deltas[o['prop_idx']] - target_deltas[o['prop_idx']] * o['direction'])
        for o in objectives
    )
    score  = combined_mae if dir_correct else combined_mae + DIRECTION_PENALTY
    tan    = tanimoto(input_smiles, out_smi)
    mae_ok = all(
        abs(actual_deltas[o['prop_idx']] - target_deltas[o['prop_idx']] * o['direction'])
        <= SUCCESS_MAE_THRESH.get(o['prop_idx'], float('inf'))
        for o in objectives
    )
    return {
        "smiles"       : out_smi,
        "actual_deltas": actual_deltas,
        "combined_mae" : combined_mae,
        "dir_correct"  : dir_correct,
        "tanimoto"     : tan,
        "success"      : bool(dir_correct and mae_ok and
                              tan is not None and tan >= TANIMOTO_THRESHOLD),
        "score"        : score,
    }


def selection_key(c):
    return (not c["success"], c["score"])


def best_of_k_multi(candidates, k):

    pool = [x for x in (candidates or [])[:k] if x is not None]
    return min(pool, key=selection_key) if pool else None


def compute_metrics_multi(input_smiles, output_smiles, objectives, target_deltas):
    if output_smiles is None:
        return {"valid": False, "dir_correct": False,
                "actual_deltas": None, "mae_per_prop": None,
                "tanimoto": None, "both_correct": False, "success": False}

    in_vals, out_vals = {}, {}
    for obj in objectives:
        pidx = obj['prop_idx']
        vi   = get_prop_value(input_smiles, pidx)
        vo   = get_prop_value(output_smiles, pidx)
        if vi is None or vo is None:
            return {"valid": False, "dir_correct": False,
                    "actual_deltas": None, "mae_per_prop": None,
                    "tanimoto": None, "both_correct": False, "success": False}
        in_vals[pidx]  = vi
        out_vals[pidx] = vo

    actual_deltas = {obj['prop_idx']: out_vals[obj['prop_idx']] - in_vals[obj['prop_idx']]
                     for obj in objectives}

    dir_per_prop = {obj['prop_idx']: (actual_deltas[obj['prop_idx']] * obj['direction']) > 0
                    for obj in objectives}
    both_correct = all(dir_per_prop.values())


    mae_per_prop = {
        obj['prop_idx']: abs(actual_deltas[obj['prop_idx']] - target_deltas[obj['prop_idx']] * obj['direction'])
        for obj in objectives
    }

    tan = tanimoto(input_smiles, output_smiles)


    mae_ok = all(
        mae_per_prop[obj['prop_idx']] <= SUCCESS_MAE_THRESH.get(obj['prop_idx'], float('inf'))
        for obj in objectives
    )
    success = both_correct and mae_ok and (tan is not None and tan >= 0.4)

    return {
        "valid"        : True,
        "dir_correct"  : both_correct,
        "dir_per_prop" : dir_per_prop,
        "actual_deltas": actual_deltas,
        "mae_per_prop" : mae_per_prop,
        "tanimoto"     : tan,
        "both_correct" : both_correct,
        "success"      : success,
    }


def checkpoint_key(config_name, input_smiles):
    return f"{config_name}::{input_smiles}"

def load_checkpoint():
    done = {}
    try:
        with open(CHECKPOINT_PATH, "r") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    rec = json.loads(line)
                    key = checkpoint_key(rec["config_name"], rec["input_smiles"])
                    done[key] = rec
                except Exception:
                    continue
        print(f"Checkpoint: {len(done)} results already done.")
    except FileNotFoundError:
        print("No checkpoint found, starting fresh.")
    return done

def append_checkpoint(config_name, input_smiles, base_metrics, cvae_metrics,
                      base_b_metrics=None, base_smi=None, base_b_smi=None,
                      cvae_smi=None, candidates=None, refined=False):
    rec = {
        "candidates"    : candidates,
        "config_name"   : config_name,
        "input_smiles"  : input_smiles,
        "base_smiles"   : base_smi,
        "base_b_smiles" : base_b_smi,
        "cvae_smiles"   : cvae_smi,
        "refined"       : refined,
        "base_metrics"  : base_metrics,
        "cvae_metrics"  : cvae_metrics,
        "base_b_metrics": base_b_metrics,
    }
    with open(CHECKPOINT_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def load_baseline_checkpoint():
    done = {}
    try:
        with open(BASELINE_CKPT_PATH, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[checkpoint_key(rec["config_name"], rec["input_smiles"])] = rec
                except Exception:
                    continue
        print(f"Baseline checkpoint: {len(done)} molecules done "
              f"({BASELINE_CKPT_PATH}).")
    except FileNotFoundError:
        print(f"No baseline checkpoint ({BASELINE_CKPT_PATH}), starting fresh.")
    return done


def append_baseline_checkpoint(config_name, input_smiles, cands):
    rec = {"config_name" : config_name,
           "input_smiles": input_smiles,
           "candidates"  : cands}
    with open(BASELINE_CKPT_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def append_rows_csv(path, rows, fieldnames=None):

    if not rows:
        return
    fieldnames = fieldnames or list(rows[0].keys())
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if is_new:
            w.writeheader()
        w.writerows(rows)
        f.flush()


def summarize_candidates(cand_recs, key, k, label):

    picked = []
    generated = 0
    n_round2 = 0
    for rec in cand_recs:
        cands = rec.get(key)
        if cands is None:
            cands = []
        elif not isinstance(cands, list):
            cands = [cands]
        picked.append(best_of_k_multi(cands, k))
        if key == "rase_refine":
            generated += len(rec.get("rase_round1", [])) + len(rec.get("rase_round2", []))
            n_round2 += bool(rec.get("rase_round2"))
        else:
            generated += 1 if key.endswith("_greedy") else min(k, len(cands))

    n     = len(picked)
    valid = [s for s in picked if s is not None]
    tans  = [s["tanimoto"] for s in valid if s["tanimoto"] is not None]
    return {
        "label"       : label,
        "n"           : n,
        "n_generated" : generated,
        "mean_generated": generated / n if n else 0.0,
        "n_round2"    : n_round2,
        "valid_rate"  : len(valid) / n * 100 if n else 0.0,
        "both_dir_acc": (sum(1 for s in valid if s["dir_correct"]) / n * 100
                         if n else 0.0),
        "both_dir_acc_valid": (sum(1 for s in valid if s["dir_correct"]) / len(valid) * 100
                               if valid else 0.0),
        "mean_mae"    : (sum(s["combined_mae"] for s in valid) / len(valid)
                         if valid else float("nan")),
        "mean_tan"    : sum(tans) / len(tans) if tans else float("nan"),
        "success_rate": (sum(1 for s in picked if s is not None and s["success"])
                         / n * 100 if n else 0.0),
    }


def baseline_budget_table(cand_recs, has_dataset_prompt):

    rows = [summarize_candidates(cand_recs, "base_greedy", 1,
                                 "MEGA-GRPO@1 (greedy)")]
    for k in K_VALUES:
        rows.append(summarize_candidates(cand_recs, "base_sampled", k,
                                         f"MEGA-GRPO@{k} (sampling)"))
    if has_dataset_prompt:
        rows.append(summarize_candidates(cand_recs, "base_b_greedy", 1,
                                         "Dataset-prompt@1 (greedy)"))
        for k in K_VALUES:
            rows.append(summarize_candidates(cand_recs, "base_b_sampled", k,
                                             f"Dataset-prompt@{k} (sampling)"))
    return rows


def summary_long_rows(config_name, methods):

    rows = []
    for m in methods:
        if not m:
            continue
        for metric, value in m.items():
            if metric in ("label", "n"):
                continue
            rows.append({"config": config_name, "method": m["label"],
                         "metric": metric,
                         "value": round(value, 4) if isinstance(value, float) else value})
    return rows


def evaluate_config(cfg, train_buckets, val_buckets, checkpoint,
                    baseline_checkpoint=None):
    random.seed(RANDOM_SEED)
    objectives   = cfg["objectives"]
    config_name  = cfg["name"]
    multi_prompt = build_multi_prompt(objectives)
    has_dataset_prompt = cfg["dataset_prompt"] is not None

    print(f"\n{'='*70}")
    print(f"Config: {config_name}")
    print(f"Objectives: {[(o['task_id'], o['prop_idx'], o['direction']) for o in objectives]}")
    print(f"Multi-prompt: {multi_prompt.format('SMILES')}")
    print(f"{'='*70}")


    test_source  = cfg["test_source"]
    val_pairs    = val_buckets[test_source]
    seen, test_pairs = set(), []
    for p in random.sample(val_pairs, len(val_pairs)):
        smi = p['input_smiles']
        if smi in seen: continue

        if all(get_prop_value(smi, obj['prop_idx']) is not None for obj in objectives):
            test_pairs.append(p)
            seen.add(smi)
        if len(test_pairs) >= N_TEST:
            break
    print(f"Test molecules: {len(test_pairs)}")

    base_results   = []
    cvae_results   = []
    base_b_results = []

    baseline_checkpoint = baseline_checkpoint or {}
    reinvent_records    = []
    cand_records        = []
    n_rase_reused       = 0
    n_unsteered_won     = 0
    n_routed_unsteered  = 0
    n_pairs_seen        = []
    n_pairs_native      = []
    n_rase_scored       = 0
    for i, test_pair in enumerate(test_pairs):
        input_smiles = test_pair['input_smiles']


        target_deltas = {}
        mol_in  = Chem.MolFromSmiles(test_pair['input_smiles'])
        mol_out = Chem.MolFromSmiles(test_pair['output_smiles'])
        use_rdkit = (mol_in is not None and mol_out is not None and
                     test_source in [201, 202, 203, 204, 205, 206])

        for obj in objectives:
            task_id = obj["task_id"]
            pidx    = obj["prop_idx"]
            if use_rdkit:
                v_in  = PROP_FUNCTIONS[pidx](mol_in)
                v_out = PROP_FUNCTIONS[pidx](mol_out)
                actual = v_out - v_in
                if actual * obj['direction'] > 0:
                    target_deltas[pidx] = abs(actual)
                else:
                    sampled = random.choice(val_buckets[task_id])
                    target_deltas[pidx] = abs(sampled['target_delta'])
            elif task_id == test_source:
                target_deltas[pidx] = abs(test_pair['target_delta'])
            else:
                sampled = random.choice(val_buckets[task_id])
                target_deltas[pidx] = abs(sampled['target_delta'])


        reinvent_records.append({
            "input_smiles" : input_smiles,
            "target_deltas": target_deltas,
        })

        key = checkpoint_key(config_name, input_smiles)


        if BASELINE_ONLY:

            rec_rase = checkpoint.get(key)
            if rec_rase and rec_rase.get("cvae_metrics"):
                cvae_results.append(rec_rase["cvae_metrics"])
                n_rase_reused += 1

            rec_b = baseline_checkpoint.get(key)
            if rec_b and rec_b.get("candidates"):
                cands = rec_b["candidates"]
                cand_records.append(cands)
                if cands.get("base_greedy"):
                    base_results.append(compute_metrics_multi(
                        input_smiles, cands["base_greedy"]["smiles"],
                        objectives, target_deltas))
                else:
                    base_results.append(compute_metrics_multi(
                        input_smiles, None, objectives, target_deltas))
                if has_dataset_prompt:
                    bg = cands.get("base_b_greedy")
                    base_b_results.append(compute_metrics_multi(
                        input_smiles, bg["smiles"] if bg else None,
                        objectives, target_deltas))
                print(f"[{i+1:03d}/{len(test_pairs)}] {input_smiles[:40]}  "
                      f"[SKIPPED - baseline done]")
                continue

            in_vals = input_values(input_smiles, objectives)
            if in_vals is None:
                print(f"[{i+1:03d}/{len(test_pairs)}] {input_smiles[:40]}  "
                      f"[SKIP - property not computable]")
                continue

            def _score(smi):
                return score_candidate_multi(input_smiles, smi, objectives,
                                             target_deltas, in_vals)

            base_smi     = generate_baseline(input_smiles, multi_prompt)
            base_greedy  = _score(base_smi)
            base_sampled = [_score(s) for s in
                            generate_baseline_sampled(input_smiles, multi_prompt)]

            base_b_greedy, base_b_sampled, base_b_smi = None, [], None
            if has_dataset_prompt:
                base_b_smi     = generate_baseline(input_smiles, cfg["dataset_prompt"])
                base_b_greedy  = _score(base_b_smi)
                base_b_sampled = [_score(s) for s in
                                  generate_baseline_sampled(input_smiles,
                                                            cfg["dataset_prompt"])]

            base_results.append(compute_metrics_multi(input_smiles, base_smi,
                                                      objectives, target_deltas))
            if has_dataset_prompt:
                base_b_results.append(compute_metrics_multi(
                    input_smiles, base_b_smi, objectives, target_deltas))

            cands = {
                "base_greedy"   : base_greedy,
                "base_sampled"  : base_sampled,
                "base_b_greedy" : base_b_greedy,
                "base_b_sampled": base_b_sampled,
            }
            cand_records.append(cands)
            append_baseline_checkpoint(config_name, input_smiles, cands)

            print(f"\n[{i+1:03d}/{len(test_pairs)}] {input_smiles[:45]}")
            tgt = "  ".join(
                f"p{o['prop_idx']}={target_deltas[o['prop_idx']]*o['direction']:+.2f}"
                for o in objectives)
            print(f"    target: {tgt}")
            shown = {"GRPO@1 (greedy)" : best_of_k_multi([base_greedy], 1)}
            for k in K_VALUES:
                shown[f"GRPO@{k} (sample)"] = best_of_k_multi(base_sampled, k)
            for label, sel in shown.items():
                if sel is None:
                    print(f"    {label:<20}: invalid")
                    continue
                got = "  ".join(
                    f"p{o['prop_idx']}={sel['actual_deltas'][o['prop_idx']]:+.2f}"
                    for o in objectives)
                mark = "OK " if sel["success"] else "   "
                tan  = f"{sel['tanimoto']:.2f}" if sel["tanimoto"] is not None else " n/a"
                print(f"    {label:<20}: {mark}{got}  "
                      f"sum|e|={sel['combined_mae']:.3f}  tan={tan}", flush=True)
            continue


        if key in checkpoint:
            rec = checkpoint[key]
            base_results.append(rec["base_metrics"])
            cvae_results.append(rec["cvae_metrics"])
            if rec.get("base_b_metrics"):
                base_b_results.append(rec["base_b_metrics"])
            if rec.get("candidates"):
                cand_records.append(rec["candidates"])
            print(f"[{i+1:03d}/{len(test_pairs)}] {input_smiles[:40]}  [SKIPPED]")
            continue

        print(f"\n[{i+1:03d}/{len(test_pairs)}] {input_smiles[:40]}")
        target_str = {obj['prop_idx']: f"{target_deltas[obj['prop_idx']]:+.3f}" for obj in objectives}
        print(f"  targets: {target_str}")

        in_vals = input_values(input_smiles, objectives)
        if in_vals is None:
            print("  [SKIP - property not computable]")
            continue

        def _score(smi):
            return score_candidate_multi(input_smiles, smi, objectives,
                                         target_deltas, in_vals)


        query_seed = RANDOM_SEED + int(test_source) * 100000 + i
        torch.manual_seed(query_seed)
        torch.cuda.manual_seed_all(query_seed)
        np.random.seed(query_seed)


        base_smi     = generate_baseline(input_smiles, multi_prompt)
        base_greedy  = _score(base_smi)
        base_sampled = [_score(s) for s in
                        generate_baseline_sampled(input_smiles, multi_prompt)]
        base_best = best_of_k_multi(base_sampled, N_SAMPLES)
        base_smi = base_best["smiles"] if base_best else None
        base_metrics = compute_metrics_multi(input_smiles, base_smi, objectives, target_deltas)


        base_b_metrics = None
        base_b_smi     = None
        base_b_greedy, base_b_sampled = None, []
        if has_dataset_prompt:
            base_b_smi     = generate_baseline(input_smiles, cfg["dataset_prompt"])
            base_b_greedy  = _score(base_b_smi)
            base_b_sampled = [_score(s) for s in
                              generate_baseline_sampled(input_smiles,
                                                        cfg["dataset_prompt"])]
            base_b_best = best_of_k_multi(base_b_sampled, N_SAMPLES)
            base_b_smi = base_b_best["smiles"] if base_b_best else None
            base_b_metrics = compute_metrics_multi(input_smiles, base_b_smi, objectives, target_deltas)


        training_samples = []
        use_multi = cfg.get("use_multi_retrieve", False)
        if RETRIEVE_MODE == "multi":
            use_multi = True
        elif RETRIEVE_MODE == "single":
            use_multi = False
        multi_task_id = cfg.get("multi_task_id", None)


        budget = RETRIEVE_TOP_K
        native_ok = bool(use_multi and multi_task_id
                         and multi_task_id in train_buckets)

        pairs_ = []
        if native_ok:
            pairs_ = retrieve_pairs_multi_property(
                train_buckets[multi_task_id], target_deltas, objectives,
                input_smiles, exclude_smiles=input_smiles,
                top_k=budget or TOP_K_PAIRS,
            )

        want = budget or (TOP_K_PAIRS * len(objectives))
        need_single = (not native_ok) or (RETRIEVE_MODE == "cascade"
                                          and len(pairs_) < want)
        if need_single:


            seen = {p['input_smiles'] for p in pairs_}
            per_obj = budget // len(objectives) if budget else TOP_K_PAIRS
            for obj in objectives:
                for p in retrieve_pairs_for_objective(
                        train_buckets[obj["task_id"]],
                        target_deltas[obj["prop_idx"]],
                        input_smiles, exclude_smiles=input_smiles,
                        top_k=max(per_obj, 1)):
                    if p['input_smiles'] in seen:
                        continue
                    pairs_.append(p)
                    seen.add(p['input_smiles'])
                    if budget and len(pairs_) >= budget:
                        break
                if budget and len(pairs_) >= budget:
                    break
        n_pairs_seen.append(len(pairs_))
        n_pairs_native.append(len(pairs_) if native_ok and not need_single
                              else (0 if not native_ok else None))

        for p in pairs_:
            mol_in  = Chem.MolFromSmiles(p['input_smiles'])
            mol_out = Chem.MolFromSmiles(p['output_smiles'])
            if mol_in is None or mol_out is None: continue


            joint_c = {}
            valid   = True
            for obj in objectives:
                pidx   = obj['prop_idx']
                actual = PROP_FUNCTIONS[pidx](mol_out) - PROP_FUNCTIONS[pidx](mol_in)
                joint_c[pidx] = actual

            task_id_for_sample = multi_task_id if use_multi else p.get("task_id",
                                  objectives[0]["task_id"])


            for obj in objectives:
                pidx = obj['prop_idx']
                training_samples.append({
                    "pair"   : p,
                    "task_id": task_id_for_sample,
                    "c_dict" : {pidx: joint_c[pidx]},
                })


            training_samples.append({
                "pair"   : p,
                "task_id": task_id_for_sample,
                "c_dict" : joint_c,
            })

        cvae         = train_cvae_multi(training_samples, multi_prompt)

        audit = {"rase_round1": [], "rase_round2": []}
        cvae_result  = generate_cvae_multi_refine(
            cvae, input_smiles, target_deltas, objectives, multi_prompt,
            train_buckets, use_serial=USE_SERIAL_FILM, audit=audit
        )
        cvae_smi     = cvae_result["smiles"] if cvae_result else None
        refined      = cvae_result.get("refined", False) if cvae_result else False


        unsteered_won = bool(cvae_result.get("unsteered")) if cvae_result else False
        n_unsteered_won += int(unsteered_won)
        n_routed_unsteered += int(bool(cvae_result.get("routed_unsteered"))
                                  if cvae_result else False)
        n_rase_scored   += int(cvae_result is not None)
        cvae_metrics = compute_metrics_multi(input_smiles, cvae_smi, objectives, target_deltas)


        for obj in objectives:
            pidx = obj['prop_idx']
            bd   = f"{base_metrics['actual_deltas'][pidx]:+.3f}" if base_metrics['actual_deltas'] else "N/A"
            cd   = f"{cvae_metrics['actual_deltas'][pidx]:+.3f}" if cvae_metrics['actual_deltas'] else "N/A"
            print(f"  prop{pidx}: base={bd}  cvae={cd}  target=+{target_deltas[pidx]:.3f}")
        print(f"  base: both_correct={base_metrics['both_correct']}  tan={base_metrics['tanimoto']}")
        print(f"  cvae: both_correct={cvae_metrics['both_correct']}  tan={cvae_metrics['tanimoto']}")

        base_results.append(base_metrics)
        cvae_results.append(cvae_metrics)
        if base_b_metrics:
            base_b_results.append(base_b_metrics)

        cands = {
            "base_greedy"   : base_greedy,
            "base_sampled"  : base_sampled,
            "base_b_greedy" : base_b_greedy,
            "base_b_sampled": base_b_sampled,
            "rase_refine"   : _score(cvae_smi),
            **audit,
            "target_deltas": target_deltas,
        }
        cand_records.append(cands)
        append_checkpoint(config_name, input_smiles, base_metrics, cvae_metrics,
                          base_b_metrics=base_b_metrics,
                          base_smi=base_smi, base_b_smi=base_b_smi,
                          cvae_smi=cvae_smi, candidates=cands, refined=refined)

    if n_pairs_seen:
        import statistics as _st
        print(f"\n  retrieved pairs per molecule: "
              f"mean {_st.fmean(n_pairs_seen):.1f}  "
              f"min {min(n_pairs_seen)}  max {max(n_pairs_seen)}  "
              f"(mode={RETRIEVE_MODE})")
    if BASELINE_ONLY:
        print(f"\n  RASE metrics reused from checkpoint for "
              f"{n_rase_reused}/{len(test_pairs)} molecules")
    elif RASE_ADAPTIVE and n_rase_scored:
        print(f"\n  routed to the unsteered path: {n_routed_unsteered}"
              f"/{n_rase_scored} "
              f"({n_routed_unsteered / n_rase_scored * 100:.0f}%) - the probe "
              f"was already inside tolerance there")
    elif RASE_NULL_CANDIDATE and n_rase_scored:
        print(f"\n  unsteered slot won {n_unsteered_won}/{n_rase_scored} "
              f"({n_unsteered_won / n_rase_scored * 100:.0f}%) - steering was "
              f"not the better move there")

    return base_results, cvae_results, base_b_results, reinvent_records, cand_records


def summarize_multi(results, objectives, label):
    valid   = [r for r in results if r["valid"]]
    n_total = len(results)

    both_correct = sum(1 for r in valid if r["both_correct"])
    tans         = [r["tanimoto"] for r in valid if r["tanimoto"] is not None]

    successes = sum(1 for r in results if r.get("success", False))

    summary = {
        "label"       : label,
        "valid_rate"  : len(valid) / n_total * 100,
        "both_dir_acc": both_correct / n_total * 100 if n_total else 0,
        "both_dir_acc_valid": both_correct / len(valid) * 100 if valid else 0,
        "mean_tan"    : sum(tans) / len(tans) if tans else float('nan'),
        "success_rate": successes / n_total * 100,
    }

    for obj in objectives:
        pidx    = obj['prop_idx']
        dir_ok  = [r for r in valid if r.get("dir_per_prop", {}).get(pidx,
                   r.get("dir_per_prop", {}).get(str(pidx), False))]
        maes    = [r["mae_per_prop"][pidx] if pidx in r.get("mae_per_prop", {})
                   else r["mae_per_prop"].get(str(pidx))
                   for r in valid
                   if r.get("mae_per_prop") and
                   (pidx in r["mae_per_prop"] or str(pidx) in r["mae_per_prop"])]
        summary[f"prop{pidx}_dir_acc"] = len(dir_ok) / n_total * 100 if n_total else 0
        summary[f"prop{pidx}_mae"]     = sum(maes) / len(maes) if maes else float('nan')

    return summary


def main():
    print("Loading task buckets...")
    with open("mega_task_buckets_train_fixed.pkl", "rb") as f:
        train_buckets = pickle.load(f)
    with open("mega_task_buckets_val_fixed.pkl", "rb") as f:
        val_buckets = pickle.load(f)

    print(f"Run settings: BASELINE_ONLY={BASELINE_ONLY} "
          f"USE_DATASET_CONFIGS={USE_DATASET_CONFIGS} "
          f"DATASET_CONFIGS_TO_RUN={DATASET_CONFIGS_TO_RUN} "
          f"CONFIGS_TO_RUN={CONFIGS_TO_RUN} "
          f"N_TEST={N_TEST} N_SAMPLES={N_SAMPLES} "
          f"RASE_SAMPLE={RASE_SAMPLE} RASE_NULL_CANDIDATE={RASE_NULL_CANDIDATE} "
          f"RASE_DETERMINISTIC={RASE_DETERMINISTIC} "
          f"USE_SERIAL_FILM={USE_SERIAL_FILM} LATENT_SCALE={LATENT_SCALE} "
          f"RASE_ADAPTIVE={RASE_ADAPTIVE} RETRIEVE_MODE={RETRIEVE_MODE} "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    if RASE_SAMPLE:
        print(f"  RASE decoding: do_sample=True temperature={SAMPLE_TEMPERATURE} "
              f"top_p={SAMPLE_TOP_P}  (same as the baselines)")
    else:
        print("  RASE decoding: backbone generation_config default")
    n_steer = max(N_SAMPLES - (1 if RASE_NULL_CANDIDATE else 0), 1)
    print(f"  RASE candidates per molecule: {n_steer} steered"
          + (" + 1 unsteered" if RASE_NULL_CANDIDATE else "")
          + f"  ({N_SAMPLES} per round; optional refinement adds up to {N_SAMPLES} more)")

    checkpoint = load_checkpoint()
    baseline_checkpoint = load_baseline_checkpoint() if BASELINE_ONLY else {}
    all_summaries = []
    _reinvent_records = []
    timestamp = ADAPTER + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    budget_path  = f"eval_multi_baseline_budget_{timestamp}.csv"
    summary_path = f"eval_multi_summary_{timestamp}.csv"
    json_path    = f"eval_multi_objective_v10_{timestamp}.json"

    if USE_DATASET_CONFIGS:
        dataset_cfgs = DATASET_MULTI_CONFIGS
        if DATASET_CONFIGS_TO_RUN is not None:
            dataset_cfgs = [c for c in dataset_cfgs
                           if c['test_source'] in DATASET_CONFIGS_TO_RUN]
    else:
        dataset_cfgs = []

    if USE_CUSTOM_CONFIGS:
        custom_cfgs = [CUSTOM_MULTI_CONFIGS[i] for i in CUSTOM_CONFIGS_TO_RUN]
    else:
        custom_cfgs = []

    if not USE_DATASET_CONFIGS and not USE_CUSTOM_CONFIGS:
        configs_list = [MULTI_OBJ_CONFIGS[i] for i in CONFIGS_TO_RUN]
    else:
        configs_list = dataset_cfgs + custom_cfgs
    for cfg in configs_list:
        objectives = cfg["objectives"]

        (base_results, cvae_results, base_b_results,
         reinvent_recs, cand_recs) = evaluate_config(
            cfg, train_buckets, val_buckets, checkpoint,
            baseline_checkpoint=baseline_checkpoint,
        )

        base_s   = summarize_multi(base_results,   objectives, "MEGA-GRPO (concat prompt, sampled best-of-k)") \
                   if base_results else None
        cvae_s   = summarize_multi(cvae_results,   objectives, "RASE (ours)") \
                   if cvae_results else None
        base_b_s = summarize_multi(base_b_results, objectives, "MEGA-GRPO (dataset prompt, sampled best-of-k)") \
                   if base_b_results else None

        all_summaries.append((cfg["name"], objectives, base_s, cvae_s, base_b_s))
        _reinvent_records.append((cfg, reinvent_recs))

        has_dp = cfg["dataset_prompt"] is not None


        if cand_recs:
            print(f"\n{'='*88}")
            print(f"MEGA-GRPO Budget Comparison - {cfg['name']}  (n={len(cand_recs)})")
            print(f"{'='*88}")
            print(f"  {'Method':<32} {'Valid%':>8} {'AllDir%':>9} "
                  f"{'sum|e|':>9} {'Tanimoto':>9} {'Success%':>9}")
            print("  " + "-" * 80)
            rows = baseline_budget_table(cand_recs, has_dp)
            if any("rase_round1" in r for r in cand_recs):
                rows.append(summarize_candidates(cand_recs, "rase_round1", N_SAMPLES,
                                                 f"RASE@{N_SAMPLES} (round 1 only)"))
            if any("rase_refine" in r for r in cand_recs):
                rows.append(summarize_candidates(
                    cand_recs, "rase_refine", 1,
                    f"RASE@{N_SAMPLES}+refine (2 rounds)"))
            for s in rows:
                print(f"  {s['label']:<32} {s['valid_rate']:>8.1f} "
                      f"{s['both_dir_acc']:>9.1f} {s['mean_mae']:>9.4f} "
                      f"{s['mean_tan']:>9.4f} {s['success_rate']:>9.1f}", flush=True)
            append_rows_csv(budget_path, [
                {"config": cfg["name"],
                 **{k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in s.items()}}
                for s in rows])
            print(f"  budget rows appended to {budget_path}")
            if BASELINE_ONLY and cvae_s:
                print(f"  RASE (from checkpoint, not rerun): "
                      f"Success%={cvae_s['success_rate']:.1f} "
                      f"AllDir%={cvae_s['both_dir_acc']:.1f} "
                      f"Tanimoto={cvae_s['mean_tan']:.4f}")


        append_rows_csv(summary_path,
                        summary_long_rows(cfg["name"], [base_s, cvae_s, base_b_s]),
                        fieldnames=["config", "method", "metric", "value"])
        print(f"  summary rows appended to {summary_path}")


        with open(json_path, "w") as f:
            json.dump([{"config": cn, "baseline": bs, "cvae": cs,
                        "baseline_b": bbs}
                       for cn, _, bs, cs, bbs in all_summaries], f, indent=2)


        prop_idx_to_col  = {0: 3, 1: 4, 2: 5, 3: 6, 4: 7}
        reinvent_path_cfg = f"reinvent4_{cfg['name']}_{timestamp}.csv"
        with open(reinvent_path_cfg, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_id", "task_name", "input_smiles",
                             "LogP_target", "QED_target", "TPSA_target",
                             "HBA_target", "HBD_target"])
            task_id      = cfg.get("multi_task_id", 0)
            task_name    = cfg["name"]
            obj_by_pidx  = {obj["prop_idx"]: obj for obj in objectives}
            for rec in reinvent_recs:
                mol = Chem.MolFromSmiles(rec["input_smiles"])
                row = [task_id, task_name, rec["input_smiles"], "", "", "", "", ""]
                if mol is not None:
                    for pidx, col_idx in prop_idx_to_col.items():
                        if pidx not in obj_by_pidx:
                            continue
                        obj       = obj_by_pidx[pidx]
                        delta_mag = rec["target_deltas"].get(pidx)
                        if delta_mag is None:
                            continue
                        try:
                            current_val = PROP_FUNCTIONS[pidx](mol)
                            abs_target  = current_val + delta_mag * obj["direction"]
                            row[col_idx] = round(abs_target, 4)
                        except Exception:
                            row[col_idx] = ""
                writer.writerow(row)
        print(f"  REINVENT4 CSV saved: {reinvent_path_cfg}")


    print(f"\n{'='*80}")
    print("Final Results — Multi-objective Evaluation")
    print(f"{'='*80}")
    for config_name, objectives, base_s, cvae_s, base_b_s in all_summaries:
        print(f"\nConfig: {config_name}")
        methods = [m for m in (base_s, cvae_s, base_b_s) if m]
        if not methods:
            print("  (no results)")
            continue

        print(f"  {'Metric':<30} " + " ".join(f"{m['label']:>25}" for m in methods))
        print("  " + "-" * (30 + 27 * len(methods)))
        print(f"  {'Valid%':<30} " + " ".join(f"{m['valid_rate']:>25.1f}" for m in methods))
        print(f"  {'Both Dir Acc%':<30} " + " ".join(f"{m['both_dir_acc']:>25.1f}" for m in methods))
        print(f"  {'Success Rate%':<30} " + " ".join(f"{m['success_rate']:>25.1f}" for m in methods))
        print(f"  {'Mean Tanimoto':<30} " + " ".join(f"{m['mean_tan']:>25.4f}" for m in methods))
        for obj in objectives:
            pidx = obj['prop_idx']
            print(f"  {f'Prop{pidx} Dir Acc%':<30} " +
                  " ".join(f"{m.get(f'prop{pidx}_dir_acc', float('nan')):>25.1f}" for m in methods))
            print(f"  {f'Prop{pidx} MAE':<30} " +
                  " ".join(f"{m.get(f'prop{pidx}_mae', float('nan')):>25.4f}" for m in methods))

    print(f"\nBudget table:  {budget_path}")
    print(f"Summary:       {summary_path}")
    print(f"JSON:          {json_path}")


    reinvent_path = f"reinvent4_eval_molecules_v10_{timestamp}.csv"
    prop_idx_to_col = {0: 3, 1: 4, 2: 5, 3: 6, 4: 7}
    with open(reinvent_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task_id", "task_name", "input_smiles",
                         "LogP_target", "QED_target", "TPSA_target",
                         "HBA_target", "HBD_target"])
        for cfg, rec_list in _reinvent_records:
            task_id   = cfg.get("multi_task_id", 0)
            task_name = cfg["name"]
            obj_by_pidx = {obj["prop_idx"]: obj for obj in cfg["objectives"]}
            for rec in rec_list:
                input_smiles = rec["input_smiles"]
                mol = Chem.MolFromSmiles(input_smiles)
                row = [task_id, task_name, input_smiles, "", "", "", "", ""]
                if mol is None:
                    writer.writerow(row)
                    continue
                for pidx, col_idx in prop_idx_to_col.items():
                    if pidx not in obj_by_pidx:
                        continue
                    obj       = obj_by_pidx[pidx]
                    delta_mag = rec["target_deltas"].get(pidx, None)
                    if delta_mag is None:
                        continue
                    try:
                        current_val = PROP_FUNCTIONS[pidx](mol)
                        abs_target  = current_val + delta_mag * obj["direction"]
                        row[col_idx] = round(abs_target, 4)
                    except Exception:
                        row[col_idx] = ""
                writer.writerow(row)
    print(f"REINVENT4 molecules saved to {reinvent_path}")


if __name__ == "__main__":
    main()
