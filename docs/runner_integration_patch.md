# Runner integration patch

This document records the wrapper changes used in the local SAGE-Defence project to connect `ObservationMemory` to the recovered CAGE4 MAPPO runner.

## Import

Add to `mappo/environment_runner.py`:

```python
from environment.observation_memory import ObservationMemory
```

## Constructor

The recovered base runner constructor accepts `cyborg`, `actors`, `trainer`, `max_steps`, `device`, `continual_learning_manager`, and `drift_detector`. Initialize memory only after the base constructor has created `observation_adapter` and `AGENT_NAMES`:

```python
def __init__(
    self,
    cyborg,
    actors,
    trainer,
    max_steps=100,
    device="cpu",
    continual_learning_manager=None,
    drift_detector=None,
):
    super().__init__(
        cyborg=cyborg,
        actors=actors,
        trainer=trainer,
        max_steps=max_steps,
        device=device,
        continual_learning_manager=continual_learning_manager,
        drift_detector=drift_detector,
    )

    self.observation_memory = ObservationMemory(
        agent_names=self.AGENT_NAMES,
        adapter=self.observation_adapter,
    )
```

## Reset buffers

The inherited `run_episode()` calls `self.reset_buffers()` at episode start. Preserve base buffer clearing and reset memory:

```python
def reset_buffers(self):
    super().reset_buffers()

    if hasattr(self, "observation_memory"):
        self.observation_memory.reset()
```

## Agent observations

Use the accumulated memory state rather than encoding the sparse raw observation directly:

```python
def get_agent_observation(self, agent_name):
    raw_observation = self.cyborg.get_observation(agent_name)

    features = self.observation_memory.update(
        agent_name,
        raw_observation,
    )

    return torch.as_tensor(
        features,
        dtype=torch.float32,
        device=self.device,
    )
```

## Evaluation reset

The custom `evaluate_episode()` does not call `reset_buffers()`. Immediately after:

```python
self.cyborg.reset(seed=seed)
```

add:

```python
self.observation_memory.reset()
```

## Constraints

- Do not modify `environment_runner_recovered.pyc`; keep changes in the editable Python wrapper.
- The recovered base file is required by the local wrapper and is kept as a separate runtime dependency.
- Actor inputs remain 16-dimensional and the five-agent critic input remains 80-dimensional.
- Freshness and action-result metadata are diagnostic only and are not part of the legacy actor input.
- Do not overwrite or use the protected episode-20 legacy checkpoint as corrected-policy evaluation evidence.
