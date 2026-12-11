# GhostGate self-play: hardware-trojan attacker vs. detector (PyTorch)

Two neural networks train against each other on gate-level netlists, with no end date:

| Network | Job | Learns by |
|---|---|---|
| **Attacker** (6-layer, 128-wide GNN policy) | picks a victim net, 2–8 rare trigger nets, a trigger-logic style (4) and a payload style (5, including *absorbed* payloads hidden inside an existing gate), then inserts a trojan | REINFORCE; graded reward = how unsuspicious its trojan gates look compared with the innocent gates |
| **Detector** (6-layer bidirectional GNN) | scores every gate: "is this trojan logic?" | supervised BCE on node and circuit labels |

The rules keep the game honest:
* **Stealth constraint.** A trojan whose trigger fires on more than 0.1 % of random vectors is rejected (functional testing would catch it), and the attacker is penalised.
* **League.** Frozen snapshots of past attackers keep training the detector:
  * the 8 newest,
  * plus 8 older ones sampled across the **whole run** (reservoir sampling).

  A league of only the newest snapshots let detectors forget older tricks. It also caused cycling, where a detector caught 100% of its current attacker but only 61% of an earlier one. Snapshots are stored in half precision, which keeps checkpoints well under GitHub's 100 MB file limit.
* **Fixed held-out benchmark (v3).** Each level has a benchmark that is never trained on. It has 150 each of:
  * clean circuits,
  * random trojans,
  * "stealthy" trojans built from many moderately rare nets,
  * "camouflaged" trojans: 1–2 new gates, with the payload absorbed into an existing gate.

  It also has 50 trojans from each of up to 3 **frozen snapshots of the run's own trained attacker**, taken when the level starts. These are regenerated identically after a restart. `best.pt` is only replaced when the score on this whole exam improves, so "best" also means hard to fool.
* **Calibrated cutoff (exam v4).** Before every exam, the detector's decision cutoff is re-tuned on a separate set of *practice* circuits (same mix as the exam, different seeds, never the exam itself). The cutoff maximises catch rate minus false-alarm rate.
  * It's saved in each checkpoint as `threshold` (a logit) and used by `compare` and `detect`.
  * Their reported scores are shifted by it, so 0.5 is always the decision line.
  * Exam logs include `cutoff_logit`.
* **Balanced training.** Every detector batch has as many clean circuits as trojaned ones, so flagging everything is never the safe bet. This keeps false alarms down.
* **Curriculum.** The detector levels up when the **average of its last 3 exams** reaches all three bars:
  * balanced accuracy ≥ 97.5 %,
  * trojan-gate F1 ≥ 0.97,
  * live attacker caught ≥ 95 % of the time.

  Then circuits grow 1.5× and a new, harder exam is generated. This goes up to level 10 (~2 000–7 000 gates). Using an average means one unlucky exam neither blocks nor triggers a level-up.

  **Moving a run to another level.** `--reset-level N` moves a run to level N, keeping its trained models. It applies once, so it's safe to leave in the start command. For example, a model stuck on a hard level can rejoin the others lower down.

  **Plateau rule.** A detector also moves up if its best exam score hasn't improved for 40 exams (`--plateau-evals`) and its recent average balanced accuracy is at least 90 % (`--plateau-min-bal-acc`). The `level_up` log says which rule fired (`reason`). Tune with `--levelup-bal-acc`, `--levelup-f1`, `--levelup-live` and `--levelup-patience`.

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

## Stronger attacker (v2)
The original attacker stopped learning at level 8. The detector was so confident that every trojan scored about 0, so the attacker got no signal about which tricks came closest. v2 changes four things:
* **Graded reward.** The reward is `sigmoid(-logit/T)`, using the detector's raw logits for the trojan gates compared with the most suspicious innocent gate. "Caught with 99.99 % confidence" and "caught with 60 %" now score differently.
* **Absorbed payloads (payload style 4).** Instead of adding a new XOR/OR/AND gate, the trigger becomes an extra input of an existing gate that reads the victim net. For AND and NAND gates, the trigger's last gate is inverted for free. The trojan can be as small as **one new gate plus one modified gate**.
* **No odd gates.** Trigger gates are capped at 3 inputs, like every ordinary gate in the design. The 4-input gates used before were a giveaway.
* **Bigger network.** 6 layers × 128 instead of 4 × 64. Set with `--att-hid` and `--att-layers`.

**Resuming an old run** keeps the trained detector and starts the new attacker from scratch. The old league is dropped, because it's incompatible.

Each exam upgrade (v2 adds camouflaged trojans, v3 adds frozen-attacker trojans, v4 uses the calibrated cutoff) makes scores drop at first, because the new exam is harder. Best-score tracking restarts, and the previous best model is kept as `best_v1.pt`, `best_v2.pt`, `best_v3.pt`.

Run the trojan correctness tests with `python -m tests.test_trojan`. Dormant trojans must not change any output.

## Live trojans only (v0.5, exam v5)

A trojan is only real if some input can actually fire its trigger. The old rule, "fires on at most
0.1% of random inputs", was also met by triggers that can **never** fire: rare conditions that
contradict each other (net A at its rare value forces net B away from its rare value). Checked with an
exact solver, about 85% of the baseline random/camo trojans and about 87% of every trained attacker's
trojans were such dead logic, and the trojan generator had learned to make nothing else.

Now every trojan must pass `ghostgate.sat.can_fire`, a small exact circuit-SAT check (~1 ms):
* baseline trojans are live by construction (trigger nets are chosen among nets at their rare value
  on one simulated "witness" input) and then verified;
* a learned attacker's dead trojan counts as invalid, with the largest penalty;
* the exam is rebuilt from live trojans (v5). Levels and trained models are kept; each run's best
  score restarts and the old best model is kept as `best_v4.pt`.

## Cross-play (v0.4): every detector trains against every attacker

Each trainer used to practise only against its own attacker, and was blind to tricks the others found
(level-4 head-to-head: the GNN caught just 27% of the CNN attacker's trojans). Now each trainer also
loads the latest attacker from the sibling folders next to its repo (`self-testing-model`, `CNN-model`,
`RNN-model`, reading `runs/<name>/latest.pt`) and mixes their trojans into every training batch
(`--crossplay-frac`, default 0.4 of the own/league trojans). Foreign attackers are reloaded when their
checkpoint changes (`--crossplay-reload`, every 500 iters). Each eval logs `crossplay_caught`: the catch
rate on fresh trojans from each foreign attacker (a monitor; the exam itself is unchanged, so best
scores and levels carry over). `--no-crossplay` turns it off; `--crossplay gnn=PATH cnn=PATH` sets paths.

The transformer trojan generator from
[ghostgate-trojan-maker](https://github.com/Anthony-Voo/ghostgate-trojan-maker) joins cross-play as
`gen` when its package (`ghostgate_gen`) is installed and its folder sits next to this one. It builds
triggers gate by gate instead of from templates, so it adds trojan shapes no other attacker makes.

## Real designs in training (v0.6)

Trained only on random synthetic circuits, the detectors flagged hundreds of clean gates on real
hardware (CSAW'26 Challenge 2 Ascon engine: ~300 per detector; Challenge 1 crypto core: ~20% of all
gates for the CNN/RNN). Now 30% of training circuits (`--real-frac`) are random connected **windows cut
out of real gate-level designs**, sized to the current level, with trojans inserted into them the same
way as into synthetic circuits. The designs ship inside the package (`ghostgate/designs/`, gzipped
`.bench`): CSAW'26 challenge modules (Ascon engine, FIR filter, SPI and I2C controllers) and the
MIT-licensed [EPFL combinational benchmarks](https://github.com/lsils/benchmarks) (adders,
multipliers, shifters, arbiters, decoders, routers, ...). `tools/` has the yosys recipe to add more.

The **exam stays synthetic**, so scores before and after are comparable. Instead, every eval logs
`real_eval`, a test on hardware the detector never trained on (`--real-holdout`, default the Challenge 1
crypto core and the EPFL `i2c` and `max` designs):

* `windows`: catch rate, false alarms and AUC on fixed windows of the held-out designs (clean + trojaned).
* `csaw_c1_crypto_core_clean`: how many gates of the clean Challenge 1 core get flagged (all false alarms).
* `csaw_c1_crypto_core_trojan`: the same core with the **real, human-made Challenge 1 trojan** (a
  two-word "knock" that leaks the device key). `first_trojan_rank` is where its most suspicious trojan
  gate ranks among all 5,889 gates (1 = the detector's top suspect is the trojan), `trojan_flagged` /
  `clean_flagged` count flagged trojan and clean gates.

`--real-frac 0` turns real designs off.

## GNN vs. CNN vs. RNN
This repo is also the shared `ghostgate` package: circuits, trojans, attacker, exams, training loop and backup. The CNN and RNN detectors live in their own repos, [CNN-model](https://github.com/Anthony-Voo/CNN-model) and [RNN-model](https://github.com/Anthony-Voo/RNN-model), and install it as a dependency:
```bash
pip install git+https://github.com/Anthony-Voo/self-testing-model
```
They plug in through `ghostgate.selfplay.main(make_detector=...)`, so all three train in the same game and sit the same exams. Only the network differs:

| Detector | Reads the chip as | Context per gate |
|---|---|---|
| GNN (this repo) | a graph of gates and wires | 6 hops of wiring |
| CNN | a sequence of gates in logic-depth order, plus 1-hop wiring summary | about ±60 neighbouring gates |
| RNN | the same sequence, read like a sentence | the whole circuit, forwards and backwards |

Compare trained checkpoints head-to-head, split by area: false alarms, random, stealthy and camouflaged trojans, each run's own attacker, and speed:
```bash
python -m ghostgate.compare --level 4 gnn=runs/default/best.pt cnn=PATH/best.pt rnn=PATH/best.pt --attackers gnn=runs/default/latest.pt
```
`python -m ghostgate.detect` also works with any of the three checkpoints.

## Files
* `ghostgate/circuit.py`: netlist generator, bit-vector simulator, node features, trojan insertion, .bench I/O
* `ghostgate/models.py`: GNN, Detector, Attacker
* `ghostgate/selfplay.py`: the never-ending loop, evaluation, curriculum, checkpoints (`log.jsonl` holds every metric)
* `ghostgate/detect.py`: scanner CLI (any detector type)
* `ghostgate/compare.py`: head-to-head comparison of detectors
* `ghostgate/sequence.py`: shared input pipeline for sequence models (CNN, RNN)

## Limits (read before trusting the numbers)
* "Flawless" is only measured against this generator's circuits and trojan families. Real designs (TrustHub, ISCAS-85/89, your target) will differ. Fine-tune and evaluate on them before relying on it.
* The training circuits are random combinational logic. Sequential (time-bomb or counter) triggers and analog/side-channel trojans aren't modelled yet.
* Trigger reachability is checked statistically (4 096 random vectors), not with SAT.
