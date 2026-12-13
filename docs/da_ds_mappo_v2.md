# SAGE-Defence DA-DS-MAPPO V2 (experimental)

This package is an isolated, Python 3.12-compatible experimental implementation.
It does not replace `mappo/environment_runner.py`, `mappo/trainer.py`, the recovered
`.pyc`, existing checkpoints, or training result files.

## Files

- `mappo/rollout_buffer_v2.py`: per-agent decision transitions and synchronized environment-step records.
- `mappo/trainer_v2.py`: tick-level centralized critic updates plus duration-aware semi-Markov actor GAE.
- `mappo/environment_runner_v2.py`: asynchronous action selection, execution-state verification, discounted reward accumulation, drift and replay integration.
- `tests/test_da_ds_mappo_v2.py`: isolated unit tests for the new buffers and semi-Markov GAE.

## Installation

Copy the three files in the `mappo` folder into the existing project `mappo` folder.
Copy the test file into the project root as `test_da_ds_mappo_v2.py` or into a pytest-discovered test folder.

Do not overwrite the existing baseline files.

## Basic construction

```python
from mappo.trainer_v2 import MAPPOTrainerV2
from mappo.environment_runner_v2 import CAGE4MAPPOEnvironmentRunnerV2

trainer = MAPPOTrainerV2(actors=actors, critic=critic)
runner = CAGE4MAPPOEnvironmentRunnerV2(
    cyborg=cyborg,
    actors=actors,
    trainer=trainer,
    max_steps=100,
    device="cpu",
    continual_learning_manager=continual_learning_manager,
    drift_detector=drift_detector,
)

# Collection-only by default; no optimizer updates occur.
metrics = runner.run_episode(seed=42, update_policy=False)

# Explicitly opt into in-memory training updates after collection tests pass.
# metrics = runner.run_episode(seed=43, update_policy=True)
```

The runner intentionally defaults to `update_policy=False`. No checkpoint is saved by
these classes. Check the collected transitions and test results before enabling updates.

## Important implementation assumptions to validate in the local CAGE4 version

- `cyborg.environment_controller.actions_in_progress` exposes each pending action object.
- `cyborg.environment_controller.action[agent]` contains the exact action object scheduled/executed in the current step.
- The CAGE4 action decoder continues to produce the three enabled actions (SLEEP, ANALYSE, MONITOR) in the recovered actor-index order.

The runner checks action identity to avoid treating a replaced action as accepted. Run controlled simulation tests before integrating it into a research training run.

## Repository validation scripts

Additional local validation scripts are committed at the repository root:

- `test_v2_runner_smoke.py`: collection-only CAGE4 integration check.
- `test_v2_transition_audit.py`: checks duration windows and per-decision reward accumulation.
- `test_v2_training_update.py`: performs one in-memory update using temporary actors and critic; it does not save checkpoints.

The V2 trainer reports both `critic_environment_records` (synchronized environment records) and `critic_optimizer_updates` (optimizer steps, one per PPO epoch). The older `critic_steps` key is retained as a compatibility alias for the environment-record count.

The implementation remains experimental. Local checks cover unit tests, collection, transition accounting, and one temporary optimizer update; they do not establish multi-seed learning performance or research effectiveness.
