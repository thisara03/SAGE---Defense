# SAGE-Defence

SAGE-Defence is a research prototype for autonomous cyber defence in a simulated enterprise environment. The project explores multi-agent reinforcement learning, continual learning, observation handling, and safety governance using a cyber-range.

## Observation-memory implementation

CAGE4 can return sparse observations containing an action result without repeating every previously observed host record. The observation-memory component keeps episode-scoped host knowledge separately for each blue agent and re-encodes accumulated host records through the existing 16-feature observation adapter.

### Key files

- `environment/observation_adapter.py` — 16-feature host-observation encoder.
- `environment/observation_memory.py` — per-agent, episode-scoped observation memory with host- and evidence-group-level freshness diagnostics.
- `test_observation_memory.py` — focused unit tests.
- `experiments/observation_memory_multiseed_audit.py` — read-only multi-seed diagnostic (seeds 100–104, up to 20 steps each).
- `docs/observation_memory_integration.md` — implementation behavior and limitations.
- `docs/observation_memory_audit.md` — five-step CAGE4 audit results.
- `docs/runner_integration_patch.md` — runner wrapper integration details.

## Focused tests

From the repository root:

```powershell
python -m unittest test_observation_memory -v
```

Recorded local verification: 8 tests passed before field-group freshness was added. Re-run the suite after pulling the latest changes; the current suite includes additional field-freshness tests.

## Run the multi-seed observation-memory audit

From the repository root, with the project environment activated and the protected episode-20 checkpoint present:

```powershell
python experiments\observation_memory_multiseed_audit.py
```

This diagnostic uses deterministic actions from the legacy checkpoint only to drive the simulated environment and inspect memory behavior. It does not call `trainer.update()`, `run_episode()`, `train.py`, or `evaluate.py`. It does not save model weights or write `evaluation_results.csv`. It writes a timestamped JSON report under `results/`.

The report is an observation-memory behavior audit, not a corrected-policy performance evaluation.

## Experiment integrity

- The protected episode-20 checkpoint is a legacy baseline trained with the previous observation pipeline. Do not overwrite it.
- Do not report the legacy checkpoint under the corrected memory pipeline as corrected-policy performance. Train a separate checkpoint for the corrected observation representation.
- Retained host records are remembered observations, not necessarily freshly verified current state.
- Host freshness and the latest action-result metadata are tracked diagnostically; they are not included in the legacy 16-dimensional actor input.
- Historical replay samples collected before the observation correction may contain zero observations. Audit or rebuild them before corrected-policy rehearsal.
- Keep the existing high-risk action restrictions unless a separate safety review justifies a change.
- The multi-seed audit should finish with model parameters unchanged and checkpoint writes disabled. Stop and investigate if it reports otherwise.

This repository includes the current local project snapshot and the observation-memory research work. Review the documentation before interpreting the audit results as broader performance evidence.
