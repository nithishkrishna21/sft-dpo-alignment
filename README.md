# Aligning a Language Model with SFT and DPO

A from-scratch implementation of the two-stage alignment pipeline used to turn a base
language model into an instruction follower:

1. **Supervised Fine-Tuning (SFT)** on an instruction dataset.
2. **Direct Preference Optimization (DPO)** on human preference pairs, implemented from
   scratch (log-probabilities, reference model, and the DPO loss) rather than using a
   library like TRL.

This was a programming assignment for **JHU CS 601.471/671: Self-Supervised Models**.
The training loops, the log-probability computation, and the DPO loss were implemented on
top of course-provided starter scaffolding (see [Attribution](#attribution)).

## What's here

| Stage | File | What it does |
|-------|------|--------------|
| SFT | `run_sft.py` | Supervised fine-tuning of a base model on an instruction dataset, with gradient accumulation and periodic sample generation. |
| DPO | `run_dpo.py` | Direct Preference Optimization on `(chosen, rejected)` preference pairs: computes per-token log-probs, a frozen reference model's log-probs, and the DPO loss. |
| Launch scripts | `run_sft.sh`, `run_dpo.sh` | Slurm batch scripts used to run each stage on a GPU cluster. |

## The pipeline

```
base model  --SFT-->  instruction-tuned model  --DPO-->  preference-aligned model
```

- **SFT** teaches the base model to follow instructions by training on
  `(instruction, response)` pairs, masking the prompt tokens so the loss is only on the
  response.
- **DPO** then nudges the model to prefer human-preferred responses over rejected ones,
  without training a separate reward model. It compares the policy model's log-probs to a
  frozen reference model's log-probs on both the chosen and rejected responses.

### How DPO is implemented

For each `(prompt, chosen, rejected)` triple:

1. Tokenize as `[instruction] + [separator] + [response]`, masking the instruction tokens
   with `-100` so only response tokens contribute.
2. Compute the summed per-token log-probability of each response under both the current
   policy model and a frozen reference copy.
3. The DPO loss uses the log-prob differences scaled by a temperature `beta`:

   ```
   logits = beta * ((logp_policy_chosen - logp_ref_chosen)
                  - (logp_policy_rejected - logp_ref_rejected))
   loss   = -log_sigmoid(logits)
   ```

## Models and data

| Stage | Base model | Dataset |
|-------|-----------|---------|
| SFT | `HuggingFaceTB/SmolLM-360M` | `databricks/databricks-dolly-15k` |
| DPO | the SFT checkpoint | `dogtooth/helpsteer2_binarized_filtered` |

## Setup

```bash
conda create --name hw7 python=3.9.18
conda activate hw7
pip install -r requirements.txt
```

## Running

Stage 1, supervised fine-tuning:

```bash
python run_sft.py --model HuggingFaceTB/SmolLM-360M \
    --dataset databricks/databricks-dolly-15k \
    --save_path ./models/ --batch_size 4 --epochs 3
```

Stage 2, DPO on top of the SFT checkpoint:

```bash
python run_dpo.py --model ./models/ \
    --dataset dogtooth/helpsteer2_binarized_filtered \
    --save_path ./dpo_models/ --epochs 2 --beta 0.01
```

Sample training output for each stage is in `sft.out` and `dpo.out`. On a Slurm cluster,
`run_sft.sh` and `run_dpo.sh` show the batch-job setup used for GPU training.

## Repo layout

```
.
├── run_sft.py      # supervised fine-tuning
├── run_dpo.py      # DPO (log-probs, reference model, DPO loss)
├── run_sft.sh      # Slurm launch script (SFT)
├── run_dpo.sh      # Slurm launch script (DPO)
├── sft.out         # sample SFT training log
├── dpo.out         # sample DPO training log
└── requirements.txt
```

## Skills demonstrated

Preference alignment (RLHF-family), Direct Preference Optimization from scratch,
supervised fine-tuning, reference-model log-probability computation, gradient
accumulation, HuggingFace `transformers` / `datasets`, GPU training on a Slurm HPC
cluster, PyTorch.

## Attribution

Built for JHU CS 601.471/671. The data loading, argument parsing, and function
signatures were provided as course starter code; the training loops, the token
log-probability helper, and the DPO loss were implemented as part of the assignment.
Models and datasets are from the Hugging Face Hub
([SmolLM-360M](https://huggingface.co/HuggingFaceTB/SmolLM-360M),
[dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k),
[HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2)). The DPO stage used a
binarized, filtered variant of HelpSteer2 (`dogtooth/helpsteer2_binarized_filtered`) that
was provided for the course and may not be publicly accessible; the public upstream is
linked above.