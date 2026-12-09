# Observation Freshness Analysis

## Purpose

This document records the design implications of per-host observation age in the SAGE-Defence observation-memory pipeline. It is an analysis note, not a policy change.

## Verified implementation behaviour

The current `ObservationMemory` implementation maintains an observation counter per Blue agent and stores the last-seen counter for each known host. Host age is calculated as:

```text
host_age_steps = current_agent_observation_step - host_last_seen_step
```

A recognised host record refreshes that host's last-seen step. A sparse action-result observation does not refresh any host. A host omitted from an observation remains in memory; omission is not interpreted as confirmed host removal.

Nested dictionaries are recursively merged. Lists and scalar values are replaced by incoming values. Consequently, an explicit empty list such as `"Sessions": []` clears the previously stored list for that field, while unmentioned fields remain available.

The existing unit suite now covers:
- increasing age when a host is not reobserved;
- age reset when the host reappears;
- sparse result retention;
- partial host updates and explicit empty-list replacement;
- per-agent isolation and selective reset;
- invalid input and unknown-agent handling.

## Model-input compatibility constraints

The current observation adapter emits 16 features per agent. The runner passes that vector directly to each actor. The current audit constructs the central critic for an 80-element global state, corresponding to five concatenated 16-element agent vectors.

Freshness is diagnostic metadata today. It is not part of the 16-element actor observation or the 80-element critic state.

Adding freshness values to neural-network inputs would therefore be an observation-schema change. It would require coordinated changes to actor input dimensions, critic global-state dimensions, checkpoint compatibility, rollout handling, and historical/recent replay data. The protected episode-20 checkpoint must not be overwritten or treated as compatible with a changed input schema.

The experience replay implementation stores observation payloads but does not, in the inspected code, enforce a versioned observation-schema contract. Replay data should be inventoried and schema-validated before it is used to train a changed policy.

## Safety interpretation

An old observation means that the agent has not received a newer record for that host during the relevant observation steps. It does not prove that the host is offline, removed, benign, or compromised.

For this reason:
- Do not delete a host solely because its age exceeds a threshold.
- Do not treat an omitted host as a confirmed removal.
- Preserve explicit empty-list semantics for a field that was actually observed.
- Keep freshness reporting separate from actor inputs until its policy and compatibility implications are tested.
- Any future safety restriction based on stale evidence must be explicit, independently validated, and recorded in the safety audit trail. The current SafetyGovernor does not automatically consume `ObservationMemory` host-age metadata.

## Read-only freshness profile experiment

The multi-seed observation-memory audit is extended to record:
- per-agent host-age summaries at each observation step;
- mean, median, 95th percentile, and maximum age;
- descriptive age bands: 0, 1–2, 3–5, 6–10, and 11+ steps;
- counts older than 3, 5, and 10 steps;
- known-host reobservations and reobservations that refresh previously aged hosts.

These bands and cutoffs are descriptive analysis buckets only. They are not recommended TTL values and do not trigger deletion, action changes, or policy restrictions.

The experiment remains read-only with respect to model parameters and checkpoint files. It uses deterministic actions from the protected legacy episode-20 checkpoint only to exercise the observation pipeline. It is not a corrected-policy performance evaluation.

## Recommended next decisions

1. Run the extended audit across the existing five seeds and inspect the age distribution over time, rather than relying only on maximum age.
2. Compare freshness profiles between agents and seeds. Determine whether large ages arise from normal sparse observation patterns or from a data-collection issue.
3. Define semantics for confirmed host removal separately from non-observation. Do not infer removal from absence alone.
4. Only after the profile is understood, decide whether freshness should remain diagnostic metadata, influence a separate safety gate, or become part of a new versioned model input.
5. If model inputs are changed, create a new architecture/checkpoint version and validate or migrate replay data independently. Preserve the original checkpoint and the current 16/80 observation contract.

## Current validation boundary

The eight observation-memory unit tests have passed locally. The extended multi-seed profile still requires a fresh local run after pulling the updated experiment script. No training or standard policy evaluation is part of this phase.
