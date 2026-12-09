# Observation-memory audit record

## Configuration

- Environment: CAGE4 through the project's CybORG setup.
- Seed: 102.
- Agents: `blue_agent_0` through `blue_agent_4`.
- Simulation window: five action/observation cycles.
- Checkpoint: protected episode-20 legacy checkpoint, loaded for deterministic action-selection and observation-path diagnostics only.
- Training: not performed.
- Checkpoint writes: none.

## Initial memory state

| Agent | Known hosts | Nonzero features |
|---|---:|---:|
| blue_agent_0 | 8 | 10 |
| blue_agent_1 | 12 | 10 |
| blue_agent_2 | 16 | 10 |
| blue_agent_3 | 11 | 10 |
| blue_agent_4 | 40 | 10 |

## Updates observed

| Step | Agent | Host | Updated fields | Nonzero features |
|---:|---|---|---|---:|
| 1 | All agents | None reported | None | 10 each |
| 2 | All agents | None reported | None | 10 each |
| 3 | blue_agent_0 | restricted_zone_a_subnet_server_host_0 | Processes, Interface | 14 |
| 3 | blue_agent_4 | office_network_subnet_server_host_2 | Processes, Interface | 14 |
| 4 | blue_agent_2 | restricted_zone_b_subnet_user_host_5 | Processes, Interface | 12 |
| 4 | blue_agent_4 | public_access_zone_subnet_user_host_8 | Processes, Interface | 14 |
| 5 | blue_agent_2 | restricted_zone_b_subnet_user_host_8 | Processes, Interface | 12 |

At the end of step 5, nonzero feature counts were 14, 10, 12, 10, and 14 for agents 0–4 respectively.

## Retention observations

- No new hosts were detected during the five simulated steps.
- No previously stored hosts were removed from memory.
- No explicit empty-list updates were detected.
- Known host counts remained 8, 12, 16, 11, and 40.
- The sample demonstrates intermittent partial updates to existing host records, not complete network discovery.

## Counter sanity

The corrected diagnostic processed one initial observation and one observation after each of five simulation steps. It reported `observation_step: 6` and `raw_observation_count: 6` for agents shown.

An earlier diagnostic accidentally processed observations more than once per step and reported counters of 11. Those earlier counters should not be used for age analysis; the corrected six-observation run supersedes them.

## Interpretation and limitations

This sample supports that sparse observations do not erase known host records and that selected partial updates can change the aggregate 16-feature representation. Agents that receive no host updates in this short window are not necessarily malfunctioning.

The sample does not establish:
- An appropriate host-data expiration interval.
- Whether CAGE4 emits explicit host-removal/tombstone records.
- Whether all list-valued fields are full snapshots.
- How representative this five-step seed is across other seeds and scenarios.

Do not introduce stale-host expiration based only on this sample. Run a longer multi-seed audit first.
