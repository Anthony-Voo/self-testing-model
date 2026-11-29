# GhostGate self-play: hardware-trojan attacker vs. detector (PyTorch)

Two neural networks train against each other on gate-level netlists, with no end date:

| Network | Job | Learns by |
|---|---|---|
| **Attacker** (GNN policy) | picks a victim net, 2–8 rare trigger nets, a trigger-logic style (4) and a payload style (4), then inserts a trojan | REINFORCE; reward = how badly the detector misses it |
| **Detector** (6-layer bidirectional GNN) | scores every gate: "is this trojan logic?" | supervised BCE on node and circuit labels |

The rules keep the game honest:
* **Stealth constraint.** A trojan whose trigger fires on more than 0.1 % of random vectors is rejected (functional testing would catch it), and the attacker is penalised.
* **League.** Frozen snapshots of past attackers keep training the detector, so it can't forget old tricks while chasing new ones.
* **Fixed held-out benchmark.** Each level has a benchmark that is never trained on: clean circuits, random trojans and "stealthy" trojans built from many moderately rare nets. `best.pt` is only replaced when the benchmark score improves.
* **Curriculum.** When the detector aces the level 3 evaluations in a row (balanced acc ≥ 99.5 %, node F1 ≥ 0.97, and the live attacker caught ≥ 99 % of the time), circuits grow 1.5× and a new, harder benchmark is generated. This goes up to level 10 (~2 000–7 000 gates).

## Run
```bash
pip install -r requirements.txt
./run.sh start          # background; resumes from runs/default/latest.pt automatically
./run.sh status         # last eval scores
./run.sh logs           # live output
./run.sh stop           # graceful: checkpoints on SIGTERM
```
To keep it running across reboots and logouts, use `ghostgate-selfplay.service` (instructions are inside the file).
Foreground or one-off: `python3 -m ghostgate.selfplay --run-dir runs/x --max-iters 2000`. See `--help` for the other flags.

## Auto-backup to GitHub (`--git-sync`)
```bash
python -m ghostgate.selfplay --run-dir runs/default --git-sync
```
* Every 30 minutes (`--sync-every-min`), and again when you stop with Ctrl+C, the trainer pushes `best.pt`, `latest.pt` and `log.jsonl` to the **`checkpoints`** branch of this repo.
  * Each backup replaces the previous one (one commit, force-pushed), so the repo doesn't grow with every save.
  * `main` is never touched.
* **Resuming elsewhere.** On startup, `--git-sync` pulls the backup if it's further along than the local files. Any machine with a clone can pick up where the last one stopped.
* **Safety.** A machine won't overwrite a backup that is further along than its own. Run **one** trainer at a time.
* **Failures.** A failed push (no internet, expired login) is logged as `"git_sync", "ok": false` and training carries on. It retries at the next backup.
* **Login.** Pushing uses your normal git login for this repo, the same one you'd use for `git push`.

Check progress from anywhere without the PC:
```bash
git fetch origin checkpoints && git show FETCH_HEAD:runs/default/log.jsonl
```
Or browse the `checkpoints` branch on GitHub.

## Use the detector on a real netlist (ISCAS .bench; DFFs are cut into pseudo-I/O)
```bash
python3 -m ghostgate.detect runs/default/best.pt design.bench --top 20
```

## Files
* `ghostgate/circuit.py`: netlist generator, bit-vector simulator, node features, trojan insertion, .bench I/O
* `ghostgate/models.py`: GNN, Detector, Attacker
* `ghostgate/selfplay.py`: the never-ending loop, evaluation, curriculum, checkpoints (`log.jsonl` holds every metric)
* `ghostgate/detect.py`: scanner CLI

## Limits (read before trusting the numbers)
* "Flawless" is only measured against this generator's circuits and trojan families. Real designs (TrustHub, ISCAS-85/89, your target) will differ. Fine-tune and evaluate on them before relying on it.
* The training circuits are random combinational logic. Sequential (time-bomb or counter) triggers and analog/side-channel trojans aren't modelled yet.
* Trigger reachability is checked statistically (4 096 random vectors), not with SAT.
