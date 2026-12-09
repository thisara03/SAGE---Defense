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


## Multi-seed host-age findings (report: 2026-12-09 23:47:18)

The five-seed report contained 25 agent/seed combinations and 422 host-inventory entries when host counts are summed across those combinations. These are repeated agent/seed observations, not 422 unique physical hosts.

Aggregate calculations from the report:
- Weighted mean final host age: approximately 18.33 observation steps.
- 385 of 422 inventory entries (approximately 91.2%) were in the 11+ age band.
- 397 of 422 (approximately 94.1%) were in the 6–10 or 11+ bands.
- All 25 agent/seed combinations had a final median host age of 20 steps.
- There were 62 known-host reobservation events; 60 occurred when the previous host age was greater than zero.

By agent, the weighted mean age and share of entries in the 11+ band were:
- blue_agent_0: 19.20 steps; 96.7%.
- blue_agent_1: 16.02 steps; 76.8%.
- blue_agent_2: 19.20 steps; 98.3%.
- blue_agent_3: 19.09 steps; 95.4%.
- blue_agent_4: 18.20 steps; 90.1%.

These values describe how long records went without being re-observed in this particular deterministic 20-step audit. They do not establish that the underlying host state was incorrect or had changed. The legacy checkpoint drove the action-selection path, so these results are not evidence of corrected-policy effectiveness or representative agent performance.

## Field-group freshness diagnostics

The memory implementation now includes a separate timestamp map for each recognised top-level evidence group:
- System info
- Interface
- Sessions
- Processes
- User Info

The diagnostic status API exposes:
- `host_field_age_steps`: age in agent observation steps for each field group that has been observed;
- `host_unobserved_fields`: recognised evidence groups that have not yet been observed for a known host.

An omitted field retains its previous timestamp. An explicitly supplied field refreshes its timestamp, including a supplied empty list. A field never observed is represented as unknown/unobserved and is not assigned age zero. Existing `host_age_steps` remains available for compatibility.

This is evidence-group-level freshness, not yet nested-attribute freshness. If a sub-dictionary such as `System info` is itself partially updated, the group timestamp currently refreshes when that top-level group is supplied. Nested-path timestamps would be a possible later refinement if CAGE4 emits meaningful partial updates within those groups.

The multi-seed audit now records per-step field-group age summaries and separate counts of never-observed fields. This extension requires local syntax checks, unit tests, and a fresh report run before its output can be treated as validated.


## Field-group freshness audit results (2026-12-09 23:58:14)

The uploaded console extraction contained 125 final agent/seed/evidence-group summaries: 5 seeds × 5 agents × 5 evidence groups. Summed host inventories contain 422 host entries per evidence group and 2,110 host-field entries across the five groups. These are repeated agent/seed inventory records, not unique physical hosts.

Aggregate field-level results:

| Evidence group | Host-field entries | Weighted mean age | Age 11+ |
|---|---:|---:|---:|
| Interface | 422 | 18.334 | 385 (91.2%) |
| Processes | 422 | 18.334 | 385 (91.2%) |
| System info | 422 | 18.334 | 385 (91.2%) |
| Sessions | 422 | 20.000 | 422 (100.0%) |
| User Info | 422 | 20.000 | 422 (100.0%) |
| **All groups** | **2,110** | **19.000** | **1,999 (94.7%)** |

All 2,110 host-field entries were initially observed; the report shows zero never-observed fields. This means each of these evidence groups was present in the initial host record. It does not mean that each group was refreshed during the subsequent 20-step audit.

For Sessions and User Info, every recorded field age reached 20 steps. This indicates that none of these fields was supplied again during the observed window after the initial snapshot. Interface, Processes, and System info have identical age distributions in this sample, suggesting their observation/refresh events co-occurred in the recorded CAGE4 observations.

These are last-supplied/last-observed ages, not last-content-change ages. The implementation refreshes a field timestamp whenever that top-level field key is supplied, even if its value is equal to the previously stored value. The current report does not separately establish whether a supplied field's content changed.

### Per-seed aggregate field-age profile

The following means weight each field observation by the number of hosts in the seed's five agent inventories:

| Seed | Host-field entries | Weighted mean age | Age 11+ |
|---:|---:|---:|---:|
| 100 | 400 | 18.913 | 94.0% |
| 101 | 430 | 19.756 | 98.6% |
| 102 | 435 | 18.876 | 93.8% |
| 103 | 395 | 18.329 | 92.4% |
| 104 | 450 | 19.067 | 94.7% |

Seed 101 has the highest average age in this aggregate profile; seed 103 has the lowest. All remain highly aged by the end of the 20-step window.

### Interpretation

The field-group timestamps provide information that a single host timestamp cannot express. In particular, a host may receive updates to Interface, Processes, and System info while its Sessions and User Info evidence remain at their initial observation age.

This supports retaining independent evidence-group timestamps as diagnostic metadata. It does not justify a TTL or field-specific expiration threshold. The observed window is short, deterministic, and action-selected by a legacy checkpoint; it is not a controlled measure of how often each evidence type should be refreshed in a deployed network.

### Next validation questions

1. Confirm the 10-test field-freshness unit suite passes locally after the new implementation commit.
2. Examine the raw incoming CAGE4 records to determine whether Interface, Processes, and System info are indeed supplied together, and whether Sessions/User Info are intentionally static or merely omitted during this scenario.
3. Distinguish field-supplied events from field-content changes in future diagnostics.
4. Consider nested-path timestamps only if CAGE4 is shown to emit partial updates within a top-level evidence group.
5. Keep all timestamps diagnostic; do not delete evidence or alter actor inputs based on these results.
