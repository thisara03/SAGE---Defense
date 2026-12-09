# Observation-memory integration notes

## Purpose

CAGE4 may return sparse observations: after an action, an agent may receive only top-level result metadata such as `success` and `action`, rather than a complete copy of every known host. The original adapter skips host records without `System info`; consequently, result-only observations can be encoded as all-zero 16-dimensional vectors.

`environment/observation_memory.py` maintains episode-scoped host records independently for each agent. Each incoming host record is merged into that agent's memory, then the existing `ObservationAdapter` re-encodes the accumulated data into its existing 16-feature schema.

## Runner integration

The local editable `CAGE4MAPPOEnvironmentRunner` wrapper integrates memory without modifying the recovered base `.pyc`:

- The wrapper initializes `ObservationMemory` after the base constructor creates `observation_adapter` and `AGENT_NAMES`.
- `get_agent_observation(agent_name)` obtains the raw CAGE4 observation, updates that agent's memory, and returns a float32 tensor on the runner device.
- `reset_buffers()` calls the base implementation and resets observation memory at episode start.
- The custom `evaluate_episode()` explicitly resets memory after resetting CAGE4.

The local actor observation size remains 16. Concatenating five agent observations gives the existing 80-dimensional critic state. Agent memories are isolated.

## Merge semantics

- Nested dictionaries are recursively merged.
- Lists and scalar fields replace previous values when those fields are supplied by a host record. This avoids appending duplicate process/session records.
- Top-level `success` and `action` are retained as diagnostic metadata; they are not encoded by the legacy adapter.
- Per-host last-seen observation updates are tracked for diagnostics.

The five-step seed-102 audit observed updates to `Processes` and `Interface`. It did not observe explicit empty-list updates or host-removal markers. The sample therefore does not establish all CAGE4 list-update or deletion semantics. Do not introduce a host TTL or change list-merge policy based on this small sample alone.

## Freshness limitation

Host ages are diagnostic metadata only. Freshness is not included in the legacy actor input, so a retained record is remembered knowledge, not proof that the host is still in the same state. Latest action-result metadata is also not included in the actor features.

A future versioned observation schema could add freshness and action-result signals, but it would change the policy input distribution and require a separate training and evaluation run.

## Checkpoint compatibility

The protected episode-20 checkpoint was trained using the old observation pipeline. The memory integration changes the inputs supplied to the actor and critic because sparse result-only observations no longer erase accumulated host features.

Keep that checkpoint unchanged as a legacy baseline. Do not report it as a corrected-policy evaluation. Train and evaluate a separate checkpoint under the corrected observation pipeline.

## Replay-data caution

Historical replay samples collected before this correction may contain zero observations. Audit or rebuild those samples before candidate rehearsal or corrected-policy training. Do not silently mix samples from incompatible observation pipelines.

## Local validation

Run:

```powershell
python -m unittest test_observation_memory -v
```

The recorded local run completed six tests successfully: sparse-result retention, partial host-field updates, agent isolation, selected-agent reset, unknown-agent rejection, and invalid-observation rejection.
