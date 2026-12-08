# inkling-libero

**92.85% average success on LIBERO from a general-purpose model with no robot pretraining.**

This repository holds the training and evaluation code for **Inkling-MuJoCo**: Thinking Machines'
[Inkling 2 Mini](https://thinkingmachines.ai/model-card/inkling-2-mini/), a model that takes text
and images and writes text, LoRA fine-tuned through the
[Tinker](https://tinker-docs.thinkingmachines.ai/) API to control a simulated Franka Panda arm on
the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark. The model sees two camera
images and the task instruction and replies with the next eight arm actions written as integers.

- Weights and model card: https://huggingface.co/kratikl/Inkling-MuJoCo
- Evaluation records, training split and action statistics: https://huggingface.co/datasets/kratikl/Inkling-MuJoCo
- Methodology: https://huggingface.co/kratikl/Inkling-MuJoCo/blob/main/METHODOLOGY.md

## Highlights

- **No robot pretraining.** The base model is a general text-and-image model; the 1,604 LIBERO
  training demonstrations are the only robot data used.
- **No architectural change.** No action head, no action tokenizer and no diffusion or flow
  decoder: actions are ordinary text.
- **LoRA only.** The base model is frozen; the adapter has 185,558,016 parameters (rank 16).
- **Images and instruction only.** Two 256 x 256 camera images (49 tokens each), no robot state and
  no history.
- **One model for all four suites**, trained through a hosted API on the free model variant, at a
  recorded training cost of 0.0 USD.

## Results

Success rate on the 2,000 official LIBERO initial states (4 suites x 10 tasks x 50 trials), with
Wilson 95% intervals. Both columns are the same weights (final checkpoint, step 8104) and differ
only in the decoder.

| Suite | Temporal ensembling (C1) | Median decoder |
|---|---|---|
| Spatial | **485, 97.0%** (95.1-98.2%) | 490, 98.0% (96.4-98.9%) |
| Object | **486, 97.2%** (95.4-98.3%) | 485, 97.0% (95.1-98.2%) |
| Goal | **478, 95.6%** (93.4-97.1%) | 463, 92.6% (90.0-94.6%) |
| Long (`libero_10`) | **408, 81.6%** (78.0-84.8%) | 388, 77.6% (73.7-81.0%) |
| **Average (all 2,000)** | **1,857, 92.85%** (91.6-93.9%) | 1,826, 91.3% (90.0-92.5%) |

Temporal ensembling adds 31 successes over the median decoder on the same 2,000 starts (113 starts
gained, 82 lost; exact two-sided McNemar p = 0.031), mostly on Goal (+15) and Long (+20).

Additional evaluations on official starts: an earlier checkpoint of the same run (step 3039, 3
passes, median decoder) scored 1,806 / 2,000 = 90.3% (88.9-91.5%), and a Spatial-only adapter
(`spatial_v1`, step 1242) scored 464 / 500 = 92.8% (90.2-94.8%) on Spatial. Checkpoints and decoders
were chosen on development starts that the benchmark never evaluates; each configuration was then
evaluated once on the official starts, and every official evaluation is reported. The
[methodology](https://huggingface.co/kratikl/Inkling-MuJoCo/blob/main/METHODOLOGY.md) describes the
selection procedure.

### Comparison with published LIBERO results

Published results of other methods, ordered by average success (%). The numbers are each group's
own, under its own protocol (see the notes column), and were not rerun here.

| Model | Spatial | Object | Goal | Long | Average | Source | Protocol notes |
|---|---|---|---|---|---|---|---|
| OpenVLA-OFT, one policy per suite | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 | [arXiv 2502.19645](https://arxiv.org/abs/2502.19645), Table I | Four suite-specific policies; robot-pretrained base (OpenVLA); third-person and wrist cameras, optional proprioceptive state; 500 trials per suite |
| π0.5 (openpi `pi05_libero`) | 98.8 | 98.2 | 98.0 | 92.4 | 96.85 | [openpi LIBERO README](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md) | Robot-pretrained; authors' fine-tuned checkpoint; trials per task not stated there |
| OpenVLA-OFT, one policy for all four suites | 97.7 | 98.0 | 96.1 | 95.3 | 96.8 | [arXiv 2502.19645](https://arxiv.org/abs/2502.19645), Table XIV | Joint policy; otherwise as above |
| VLA-0, per-step ensembling | 97.0 | 97.8 | 96.2 | 87.6 | 94.7 | [arXiv 2510.13054](https://arxiv.org/abs/2510.13054), Table I | Full fine-tuning of Qwen2.5-VL-3B, no robot pretraining, actions as text; a new prediction every step, 8 predictions ensembled; 50 trials per task |
| π0 (fine-tuned, openpi `pi0_libero`) | 96.8 | 98.8 | 95.8 | 85.2 | 94.15 | [openpi LIBERO README at c015073](https://github.com/Physical-Intelligence/openpi/blob/c015073f53ad083b5b03d115f071ea26447776db/examples/libero/README.md) | Robot-pretrained; authors' fine-tuning recipe, hyperparameters "not tuned" per the README; trials not stated there |
| **Inkling-MuJoCo, temporal ensembling** | **97.0** | **97.2** | **95.6** | **81.6** | **92.85** | this repository | LoRA rank 16 on a frozen base model, one model for all four suites, no robot pretraining, no robot state; 2,000 episodes |
| VLA-0, predict 8 and execute 8 | 94.0 | 97.0 | 92.8 | 84.0 | 91.95 | counted here from the authors' released result files, [ankgoyal/vla0-libero](https://huggingface.co/ankgoyal/vla0-libero) (`model_last.pth_ah_8_eval_libero`) | Not a number printed in the paper; 2,000 per-episode files counted (500 per suite); no ensembling |
| k-NN retrieval (multimodal), no policy training | 88.0 | 99.8 | 97.6 | 81.4 | 91.7 | [arXiv 2611.13160](https://arxiv.org/abs/2611.13160), Table 1 | Retrieves demonstration action chunks; hyperparameters tuned on official initial states 40-49 (91.6 on states 0-39); 2,000 episodes |
| **Inkling-MuJoCo, median decoder** | **98.0** | **97.0** | **92.6** | **77.6** | **91.3** | this repository | Same weights; 16 samples per call, execute 4 of 8; 2,000 episodes |
| CLAP, Qwen3.5-2B | 93.0 | 97.4 | 90.8 | 82.0 | 90.8 | [arXiv 2607.08974](https://arxiv.org/abs/2607.08974), Table 1 | Full fine-tuning, joint model, no robot pretraining, 17k steps, execute 8; **20 rollouts per task**; the authors' matched VLA-0-style reproduction under the same protocol scored 75.9 |
| **Inkling-MuJoCo, earlier checkpoint (step 3039, 3 passes)** | **95.6** | **99.4** | **88.2** | **78.0** | **90.3** | this repository | Median decoder; 2,000 episodes |
| SmolVLA (0.45B) | 90 | 96 | 92 | 71 | 87.3 | [arXiv 2506.01844](https://arxiv.org/abs/2506.01844), Table 2 | No robot pretraining for this row; multi-task training; **10 trials per task** |
| π0-FAST (fine-tuned) | 96.4 | 96.8 | 88.6 | 60.2 | 85.5 | [arXiv 2502.19645](https://arxiv.org/abs/2502.19645), Table I; the same numbers are in the openpi LIBERO README at c015073 | As reported in the OpenVLA-OFT paper; other papers report different π0-FAST numbers (e.g. 90.6 average re-evaluated in arXiv 2611.13160) |
| OpenVLA (fine-tuned) | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | [arXiv 2502.19645](https://arxiv.org/abs/2502.19645), Table I | LoRA fine-tuning, one model per suite; robot-pretrained; third-person image only; 500 trials per suite |
| Octo (fine-tuned) | 78.9 | 85.7 | 84.6 | 51.1 | 75.1 | [arXiv 2502.19645](https://arxiv.org/abs/2502.19645), Table I | Robot-pretrained; third-person image only (the table block shared with OpenVLA); as reported in the OpenVLA-OFT paper |
| PEAR (Qwen3.8-27B reasoning model trained by RL) | 85.8 | 97.0 | 61.4 | 53.2 | 74.4 | [arXiv 2611.18562](https://arxiv.org/abs/2611.18562), Appendix Table 2 | Reinforcement learning in simulation, reasoning at "xhigh" effort; 2,000 episodes; LIBERO-Long added at RL step 149 |
| Diffusion Policy (from scratch) | 78.3 | 92.5 | 68.3 | 50.5 | 72.4 | [arXiv 2502.19645](https://arxiv.org/abs/2502.19645), Table I | Trained from scratch; third-person image only; as reported in the OpenVLA-OFT paper |

## How it works

One model call sees one moment and predicts the next 8 actions.

- **Inputs.** The third-person camera, then the wrist camera, each 256 x 256 (49 image tokens
  each), and the instruction. No robot state, no history.
- **Output.** 8 actions x 7 numbers (dx dy dz droll dpitch dyaw gripper) = 56 integers from 0 to
  999 on one line, separated by spaces: 111 tokens.
- **Scaling.** Each dimension maps to 0-999 with the training data's per-dimension minimum and
  maximum, `round((a - min) / (max - min) * 999)`, clipped. The bounds are in
  `inkling_libero/libero_action_stats.json`. Decoding maps a bin back to its value and snaps the
  gripper to -1 or +1 by sign.
- **Images.** Training crops a random square of 90% of the area (243 of 256 px), resizes it back
  and applies colour jitter; evaluation uses the centre crop without jitter. Both are sent as JPEG
  (quality 90), and a test checks that training (augmentation off) and evaluation produce
  byte-identical model input for the same image.
- **Training.** LoRA rank 16, learning rate 5.4e-4 with linear decay, batch 256, no gradient
  clipping, reasoning effort 0, every frame of the training episodes once per pass, 8 passes
  (8,104 steps). 5% of episodes (89 of 1,693) are held out for validation loss. The loss covers
  only the reply.

**Decoding.** Exactly zero is the most common value of every arm dimension in the training data, so
greedy decoding picks the zero-motion bin for each number and leaves the arm still (6/50 greedy
against 48/50 sampled on the same development starts). Both decoders therefore sample and
aggregate:

- **Median decoder.** 16 replies per call at temperature 1.0; replies that do not parse to a full
  8-action chunk are dropped; each number is the lower median of the remaining replies; the gripper
  is the majority vote. 4 of the 8 predicted actions are executed before the model is asked again.
- **Temporal ensembling (C1).** The model is asked every 2 steps with 8 replies. The action at each
  step is the lower median (gripper by majority) over every complete reply of every call whose
  8-action chunk covers that step: up to 4 calls x 8 replies = 32. Both decoders draw 4 replies per
  executed step; C1 makes twice the calls.

## Evaluation protocol

Implemented in `inkling_libero/libero_eval.py`, following the standard LIBERO protocol:

- Suites `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` (Long); tasks 0-9; trial i
  starts from the benchmark's `init_states[i]`, trials 0-49.
- Before every episode the environment is reseeded (`seed(0)`) and reset, then 10 no-motion steps
  let objects settle, then at most 220 / 280 / 300 / 520 policy steps. Success means the
  environment reported the task done.
- **MuJoCo must be exactly 3.3.2.** On 3.8.1 some of the benchmark's start states do not settle,
  so the evaluator refuses to build a simulator on any other version. All results used mujoco
  3.3.2, robosuite 1.4.0 and hf-libero 0.1.5.
- **Development starts** (`--starts fresh`): for trial i, the scene LIBERO's own reset places with
  seed 100000 + i, which the benchmark never evaluates. All checkpoint and decoder choices used
  these starts.
- Every result records its settings and simulator versions. With the call log on,
  `python -m inkling_libero.audit_calls <out>` recomputes every executed action offline from the
  logged replies; it reproduced all calls of every reported four-suite run exactly.

## Getting started

**Setup** (CPU-only Linux; the runs used Python 3.11):

```bash
apt-get install -y mesa-vulkan-drivers libegl1 libgl1-mesa-dri libosmesa6 libglx-mesa0 vulkan-tools xvfb
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt --index-strategy unsafe-best-match
export TINKER_API_KEY=...        # only for training and model evaluation
```

Rendering is headless (EGL). On first import LIBERO may ask a question about its config file; the
commands below pipe `echo N` into it.

**Tests** (no API key needed; `-k "not sim"` skips the slower simulator tests):

```bash
echo N | python -m pytest tests/ -k "not sim" -q
```

**Data:**

```bash
hf download physical-intelligence/libero --repo-type dataset --local-dir data/libero/pi_libero
echo N | python -m inkling_libero.libero_data      # checks every episode the metadata lists
```

**Harness checks** (simulator only, no model):

```bash
echo N | python -m inkling_libero.libero_validate --task-id 0 --episodes 3   # dataset replayed through the env
echo N | python -m inkling_libero.libero_eval --policy replay-encoded --suites libero_spatial \
    --tasks 0 1 2 3 4 --trials 2 --out results/replay.json                # demos through the text codec
```

**Training** (resumable: rerun the same command after an interruption, or wrap it in
`scripts/until_done.sh`):

```bash
# all four suites: 8 passes, 8,104 steps, one kept checkpoint per pass
echo N | python -m inkling_libero.libero_train --name libero4_v1 --batch-size 256 --submit-ahead 2 \
    --epochs 8 --checkpoints 8 --action-format spaced --lr 5.4e-4 --grad-clip 0
```

**Evaluation.** `CKPT` is the Tinker sampler path of a checkpoint saved by the training run
(listed in `runs/libero4_v1/checkpoints.jsonl`). A full four-suite run takes 9 to 15 hours with 24
simulator workers of about 2 GB each.

```bash
SUITES="libero_spatial libero_object libero_goal libero_10"
# temporal ensembling (C1)
echo N | python -m inkling_libero.libero_eval --policy tinker --model-path $CKPT --run-dir runs/libero4_v1 \
    --suites $SUITES --trials 50 --starts official --temperature 1.0 --samples 8 --ensemble overlap \
    --requery-every 2 --workers 24 --out results/official_C1.json
# median decoder
echo N | python -m inkling_libero.libero_eval --policy tinker --model-path $CKPT --run-dir runs/libero4_v1 \
    --suites $SUITES --trials 50 --starts official --temperature 1.0 --samples 16 --exec-horizon 4 \
    --workers 24 --out results/official_median.json
# offline check of every executed action
python -m inkling_libero.audit_calls results/official_C1.json
```

A development panel is the same command with `--starts fresh --trial-start K --trials N
--env-per-episode`. Decoding is sampled, so a rerun differs by a few episodes.
`scripts/paired_compare.py` compares two evaluations start by start (exact McNemar).

## Cost and compute

Training and all model calls used Tinker's free model ID
`thinkingmachines/Inkling-2-Mini:peft:65536:free`; the code refuses any model ID that does not end
in `:free`. Training took 8,104 steps (706 million tokens, about 28 hours of logged step time).
Evaluation ran on one CPU-only machine with 24 simulator workers: 8.9 h for the median decoder
(87,373 model calls) and 14.6 h for temporal ensembling (169,557 calls).

## Limitations

- **Benchmark scope.** This is the standard LIBERO protocol: a policy learns the benchmark's 40
  tasks from demonstrations and is evaluated on those tasks in closed loop. Generalisation to new
  tasks, objects or scenes is outside the benchmark's scope and was not measured.
- **Simulation only.** The model has not been run on a physical robot.
- **Decoder cost.** Each action uses several sampled replies; temporal ensembling makes about
  twice as many calls as the median decoder.
- **Long-horizon tasks.** LIBERO-Long is the weakest suite (81.6%).
- **Hosted inference.** The adapter has been run only through Tinker sampling.

## Repository layout

| Path | Contents |
|---|---|
| `inkling_libero/` | Simulator wrapper (`libero_env`), action codec, prompt and images (`libero_common`), data loading (`libero_data`), training (`libero_train`), evaluation (`libero_eval`), call audit (`audit_calls`), dataset-versus-simulator check (`libero_validate`) |
| `scripts/` | `paired_compare.py` and `decoder_study_select.py` (paired comparisons of evaluations), `until_done.sh` (retry wrapper) |
| `tests/` | Offline tests; `test_sim_*` build simulators |

## Licence and acknowledgements

MIT licence (`LICENSE`). The benchmark is
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (simulator package `hf-libero`), the
training data is the Hugging Face dataset
[`physical-intelligence/libero`](https://huggingface.co/datasets/physical-intelligence/libero), and
training and sampling run on [Tinker](https://tinker-docs.thinkingmachines.ai/) with
`tinker-cookbook`. This project is not affiliated with or endorsed by Thinking Machines or the
LIBERO authors.
