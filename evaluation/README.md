# Fixed pretrained model suitability evaluation

Run from the repository root with the existing `change-agent` environment. Each worker imports exactly one model. Schedule GPU workers serially.

```powershell
D:/Anaconda3/envs/change-agent/python.exe -B -m unittest evaluation.test_evaluation -v
D:/Anaconda3/envs/change-agent/python.exe -B -m evaluation.prepare
D:/Anaconda3/envs/change-agent/python.exe -B -m evaluation.worker --model ddpm_cd --suite clean
D:/Anaconda3/envs/change-agent/python.exe -B -m evaluation.worker --model ddpm_cd --suite stress
```

Other `--model` values are `changeformer`, `bit`, and `tinycd`. A worker imports only its requested model. `--check-only` verifies all input hashes, model source and weights on CPU and exits without importing Torch or a detector. Supply `--weight` once for a binary model or twice in diffusion/head order for DDPM to override the default LEVIR checkpoint paths.

After preparation, run all eight model/suite combinations in serial with:

```powershell
python -B -m evaluation.run_all
python -B -m evaluation.benchmark
python -B -m evaluation.analyze
```

`run_all` uses `--resume` and stops on the first failed worker. Do not launch it while another GPU worker is active. The optional `--wait-for-ddpm-clean` is a handoff specifically for an already running clean DDPM worker: wait for its complete metrics and run the other seven jobs. Standard workers use the existing Python executable; dependencies are not installed or upgraded. Logs and `runner.json` stay under the run directory. A rare hard termination after all chunks commit but before finalization can leave stale `status.json`; completed `metrics.json`, validated counts and hashes determine completion.

The analysis independently checks saved mask/CSV hashes, names, protocol/model identity and every pixel confusion count against labels. It writes `reports/model-suitability-20261122/report.html`, CSV/JSON summaries, exported charts and error cases. Pressure scores are compared with the **same clean60 pairs**, never the complete clean1929 as a degradation baseline. Pairwise correction/new-FP counts and fixed OR/AND are offline diagnostics; they do not establish Agent gains or authorize a tested-on-test deployment policy. Any GT per-image oracle is explicitly diagnostic and is not the global micro-IoU optimal bound. Source profiles and real checkpoint hashes are in `model_sources.json`; each worker records the exact evaluated local source hashes.

The full DDPM run recorded one 2661.44-second elapsed-time outlier. No original latency is removed. `benchmark` separately measures the same preregistered clean60 used as stress references, one fresh serial pass per model with three warmups and identical settings. It checks every prediction equals its full-pass result. The report compares these uninterrupted short-run costs and separately retains full-pass mean/median/P95/max, including interruptions. Run it only after the accuracy workers finish; existing benchmark files are never silently overwritten. These measurements are from a shared Windows laptop, not an isolated laboratory speed benchmark.

Run the 17 CPU checks with `python -B -m unittest evaluation.test_evaluation evaluation.test_analysis -v`. These validate evaluation logic, not model accuracy. `write_canvas.py --target <absolute managed canvas path>` embeds completed report data into one standalone interactive comparison; no network or model execution occurs in that artifact.

Preparation verifies the fixed official test list SHA256 and all 5,787 local PNG byte hashes against their zip members, checks RGB256 and first-channel label values, and creates the shared frozen `protocol.json`, clean/stress manifests, and 180 stress B assets in `work/model-suitability-eval-20261122/prepared`. It never changes the original dataset. Existing different protocols/assets are rejected. Stress uses the first20 members of each GT group, then sorts the selected60 by official test order. A and GT remain unchanged; B receives right4/down4 edge-replicated shift, PIL GaussianBlur1.5, or deterministic iid RGB Gaussian sigma10. These are observation-quality pressure tests, not registration or deployment routing results.

Workers use native RGB256, batch1 FP32, threads2, seed0, TF32 off, cuDNN benchmark off, three warmups, no TTA, no time exchange, no threshold tuning, and each model's existing preprocessing. Inputs/GT are independently hash-checked before loading. Only A/B file paths enter `detect`. The timing includes existing detector image reads/validation/preprocessing, synchronized GPU inference and CPU mask; hashes, warmups, labels, metrics and writes are excluded. Different adapters have different validation costs. Allocated/reserved GPU peaks include the resident detector and are measured after warmups. Loading excludes hashes and is recorded separately for every session. These are deployment pipeline costs, not pure network speed rankings.

Workers save an atomic compressed mask chunk and JSON commit marker every25 pairs. To resume after failure use the same command with `--resume`. A changed protocol, dataset, model source, evaluator source, weight, ordering or runtime environment is rejected. A changed chunk size is allowed. At most24 uncommitted pairs are rerun. A lone NPZ without its JSON commit marker is ignored. Keep source files frozen during an active run if it must be resumed.

Each completed `work/model-suitability-eval-20261122/{clean,stress}/{model}` directory contains `per_image.csv`, `metrics.json`, `predictions.npz` (masks and ordered names), provenance, session load/memory costs, and committed chunks. Metrics aggregate pixel confusion counts globally, then compute foreground IoU/F1/precision/recall. Groups report building-positive, no-annotated-change and road-only cases, plus predeclared building-area bins and negative false-positive image/area diagnostics. Empty GT plus empty prediction yields undefined foreground IoU/F1; it is not an IoU1 image. Road128 is a negative class for the main building task. All-annotated-change scores are secondary diagnostics. Stress metrics include each perturbation separately.

This tests suitability on LEVIR-MCI tiles, not published LEVIR-CD benchmark scores or independent OOD generalization. LEVIR-CD training/geographic overlap is unexcluded. GT-defined subgroups and post-hoc best-model selection cannot establish deployable selection or Agent gains. Do not select thresholds, checkpoints, seeds or routers on these test labels and report them on the same set as held-out results.
