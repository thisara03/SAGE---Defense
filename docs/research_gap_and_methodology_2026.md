# SAGE-Defence Research Gap and Methodology (Literature Review Update, 9 December 2026)

## 1. Research direction

The initial SAGE-Defence implementation combines multi-agent reinforcement learning (MAPPO), episode-scoped observation memory, continual-learning components, and safety governance in a CAGE4/CybORG cyber range.

The research direction should now be narrowed. A general claim that "memory improves autonomous cyber defence under partial observability" is no longer sufficiently differentiated. Recent work has directly addressed historical information in CAGE4 and adaptive multi-agent cyber defence.

A stronger provisional direction is:

**Field-Level Evidence Freshness and Safety-Governed Continual Multi-Agent Cyber Defence under Partial Observability.**

The central idea is to distinguish:
1. what a defender has observed;
2. which evidence fields were actually refreshed;
3. how long each evidence field has remained unobserved;
4. how that uncertainty should affect investigation and safety approval; and
5. how observations and decisions can be retained for continual adaptation without treating stale or incompatible replay samples as trustworthy current evidence.

This title is provisional and requires a systematic literature review before being treated as a final novelty claim.

## 2. What the current SAGE-Defence code actually does

The inspected implementation has these properties:

- Five Blue agents maintain separate episode-scoped host memories.
- Incoming nested dictionaries are recursively merged.
- Lists and scalar values are replaced when present in the incoming host record.
- An explicitly observed empty list clears the earlier list.
- Sparse top-level action-result records do not erase stored host records.
- The current freshness counter is maintained per host, not per evidence field.
- Freshness metadata is diagnostic and is not included in the 16-element actor observation.
- The five 16-element observations form the existing 80-element critic input.

### Key technical issue: host-level freshness can hide stale fields

The implementation stores `host_last_seen_step[hostname]`. Whenever any recognised host record is received, that host-level timestamp is refreshed.

However, the host merge is partial. For example, an incoming record may contain only:

```python
{
    "Processes": [...]
}
```

The memory replaces the Processes snapshot and preserves the other fields. The host-level timestamp is refreshed even though the Sessions, Interface, System info, and User Info fields were not refreshed in that observation.

Therefore, one recent field update can make the entire host appear recently observed. This can understate the age of individual evidence groups.

This does not invalidate the existing retention tests or imply that current policy decisions are wrong. It does establish that host-level age is too coarse to serve as a reliable per-evidence freshness signal.

### Proposed data model for the next research iteration

Keep the current host-level timestamp for compatibility and diagnostics, but add a separate timestamp for each recognised evidence group:

```text
host_field_last_seen_step[hostname][field_name]
```

For the current host record schema, the field groups are:
- System info
- Interface
- Sessions
- Processes
- User Info

For an agent's current observation counter (t), define:

[
A_{h,f}(t) = t - 	au_{h,f}
]

where:
- (h) is a host;
- (f) is a specific evidence field/group;
- (	au_{h,f}) is the last observation step at which that field was explicitly supplied.

Important semantics:
- An omitted field does not refresh its timestamp.
- A supplied field refreshes its timestamp.
- A supplied empty list is an explicit empty snapshot and refreshes that field's timestamp.
- A host omitted from the current observation is not thereby confirmed removed.
- A field never observed is "unknown/not observed", not age zero.
- Age is an observation-step counter in the current simulator pipeline, not wall-clock time and not proof that the underlying state changed.

The group-level scheme is a practical first stage. If the environment supplies partial nested dictionaries within one evidence group, later work may need nested-path timestamps rather than a single timestamp per group.

## 3. Related work and implications

### 3.1 Historical information in CAGE4: very recent direct overlap

Huang et al. (2026), "Orchestrator–Expert Multi-Agent Reinforcement Learning for Cyber Network Defense", propose an orchestrator–expert MARL architecture and evaluate it in CAGE4. Their method continuously maintains historical information about unresolved security issues and ongoing defensive tasks. It uses observations and action execution feedback to update historical records across time steps. The paper also distinguishes information not yet obtained from information that has been obtained without an anomaly.

This is a close overlap with SAGE-Defence's broad observation-memory and multi-agent cyber-defence framing. The current project must not claim novelty merely for retaining historical host information in CAGE4.

The paper's described temporal handling is based on historical issue/task records. It states that explicit temporal features such as event ages, time steps, and waiting durations are not directly provided to its expert policies. This motivates investigating whether field-level evidence freshness and age-aware governance can offer a complementary contribution. A direct experimental comparison is necessary before making any superiority claim.

Bibliographic details:
- Hua Huang, Weite Liu, Fuyang Wei, Haizhuang Liu, and Haobo Zhao, "Orchestrator–Expert Multi-Agent Reinforcement Learning for Cyber Network Defense," *Symmetry*, 18(12), 2034, 2026.
- DOI: https://doi.org/10.3390/sym18122034

### 3.2 Belief-conditioned adaptive cyber defence

Kazeminajafabadi et al. (2026), "Posterior-conditioned multi-agent reinforcement learning for adaptive cyber defense", formulate decentralized cyber defence as a Dec-POMDP. Each defender conditions its policy on local history and a shared probabilistic belief about the current attack regime. The paper studies belief mismatch and reports experiments in CAGE-4 under mixed and switching attacks.

This means that "shared context belief for adaptation to changing attacks" is also an occupied research direction. SAGE-Defence should distinguish field-level evidence freshness from inference about the adversary's latent attack regime. They are related but not identical state-estimation problems.

Bibliographic details:
- Armita Kazeminajafabadi, Amirhossein Ravari, Nathaniel D. Bastian, Tian Lan, and Mahdi Imani, "Posterior-conditioned multi-agent reinforcement learning for adaptive cyber defense," *Artificial Intelligence*, Volume 360, article 104606, 2026.
- DOI: https://doi.org/10.1016/j.artint.2026.104606

### 3.3 History aggregation for partial observability

Simon, Libin, and Mees (2026), "Learning Robust Penetration-Testing Policies under Partial Observability: A systematic evaluation", compare frame stacking, historical observation augmentation, recurrent policies, and transformer-based approaches in partially observable penetration-testing scenarios. Their results indicate that history aggregation can materially improve learning in that task.

This supports the importance of history under partial observability, but the task is penetration testing rather than the specific multi-agent defensive and safety-governance problem targeted by SAGE-Defence. It does not establish the effectiveness of per-field freshness tracking for CAGE4 blue agents.

Bibliographic details:
- Raphael Simon, Pieter Libin, and Wim Mees, "Learning Robust Penetration-Testing Policies under Partial Observability: A systematic evaluation," *Transactions on Machine Learning Research*, 2026.
- Preprint: https://arxiv.org/abs/2509.20008

### 3.4 Learned inter-agent communication for cyber defence

Contractor, Li, and Al Mallah (2025) investigate learned communication between autonomous cyber-defence agents using the Differentiable Inter-Agent Learning approach. They motivate communication as a way to share known or suspected threats while controlling communication cost.

This work reinforces that local host evidence and cross-agent sharing are distinct architecture questions. SAGE-Defence's current agent memories are isolated; any future sharing mechanism should specify ownership, provenance, timestamp, and how one agent's evidence age is represented to another agent.

Bibliographic details:
- Faizan Contractor, Li Li, and Ranwa Al Mallah, "Learning to Communicate in Multi-Agent Reinforcement Learning for Autonomous Cyber Defence," arXiv:2507.14658, 2025.
- https://arxiv.org/abs/2507.14658

### 3.5 Generalisation to new network topologies

King, Bowman, and Huang (2025) propose graph-based reinforcement learning agents for automated cyber defence. Their work argues that fixed vector representations can overfit to specific network topologies and studies graph representations that preserve host and network relationships.

This is relevant to SAGE-Defence's 16-feature fixed vector design. Field-level freshness can be developed initially without changing the actor inputs, but broader claims about portability across different network sizes or topologies would require separate generalisation experiments.

Bibliographic details:
- Isaiah J. King, Benjamin Bowman, and H. Howie Huang, "Automated Cyber Defense with Generalizable Graph-based Reinforcement Learning Agents," arXiv:2509.16151, 2025.
- https://arxiv.org/abs/2509.16151

### 3.6 Age of Information under partial observability

Tahir et al. study collaborative Age of Information (AoI) minimisation under partial observability. Their application is distributed sensing and communication rather than cyber defence. They use local beliefs about information age and reinforcement-learning-based coordination.

AoI provides a useful conceptual basis for measuring the time since information was generated or refreshed, but cyber evidence has heterogeneous semantics. For example, a host's static operating-system attribute, a process inventory, and a network session list may have very different update rates and risk implications. A single universal age threshold is therefore unlikely to be defensible without field-specific experiments.

Bibliographic details:
- Anam Tahir, Kai Cui, Bastian Alt, Amr Rizk, and Heinz Koeppl, "Collaborative Optimization of the Age of Information under Partial Observability," arXiv:2312.12977, 2023.
- https://arxiv.org/abs/2312.12977

## 4. Refined research gap

The reviewed work demonstrates that historical state retention, local history aggregation, belief-conditioned adaptation, learned communication, and graph-based cyber-defence representations are active research areas.

A more focused and testable gap for SAGE-Defence is:

**The need to distinguish the freshness of individual cyber-evidence groups within partially observed multi-agent defence, and to evaluate how field-level evidence age and provenance can inform safety-governed decisions and continual-learning data quality without confusing unobserved information with confirmed absence.**

This gap is deliberately narrower than claiming that prior cyber-defence MARL systems do not use memory. The current literature search is targeted, not yet a complete systematic review. The novelty claim must be revisited after searching further databases and screening full papers.

## 5. Proposed research questions

**RQ1 — Evidence freshness representation:**  
Can field-level timestamps represent the freshness of partially updated host evidence more accurately than a single host-level last-seen timestamp?

**RQ2 — Robustness to sparse and delayed observations:**  
How does field-level freshness tracking affect evidence retention, staleness identification, and observation reconstruction under controlled observation-dropout and delay conditions?

**RQ3 — Safety governance:**  
Can freshness-aware evidence checks reduce decisions supported by stale evidence while preserving detection and response performance under simulation-only safety constraints?

**RQ4 — Continual-learning data quality:**  
Can observation-schema and freshness metadata help identify historical experiences that are stale, incomplete, or incompatible before those experiences are used for candidate-policy rehearsal?

**RQ5 — Multi-agent consistency:**  
When evidence is shared between agents in a future extension, how should source-agent identity, observation step, field provenance, and age be preserved so that the receiving agent does not treat old evidence as newly observed?

## 6. Proposed methodology

### Phase A — Baseline implementation validation

Retain the current 16-feature actor and 80-feature critic input contract. Use the existing unit tests and the read-only multi-seed audit to validate current host-level memory behaviour.

### Phase B — Field-level freshness implementation

Add a separate field timestamp map to the memory component. Do not change the adapter output, actor input, critic input, action selection, or safety policy in this phase.

Add unit tests that demonstrate:
1. an initial full host record timestamps all supplied fields;
2. a Processes-only update refreshes Processes but not Sessions or System info;
3. omitted fields continue aging;
4. an explicitly supplied empty list clears that field and refreshes its timestamp;
5. a sparse action-only result refreshes no host evidence field;
6. per-agent field freshness remains isolated;
7. reset clears all field timestamps for the selected agent or all agents.

### Phase C — Controlled observation impairment

Create a separate read-only experiment harness that can simulate controlled host-field observation dropout and delay. Suggested impairment levels are 0%, 10%, 25%, and 50%; these are experimental conditions, not real-world estimates.

Compare:
- raw sparse observations without memory;
- current recursive host memory;
- field-level freshness metadata.

Measure:
- retention correctness;
- field-age distributions;
- age-detection correctness against the synthetic dropout schedule;
- feature-vector divergence from a complete-observation reference;
- memory overhead and processing latency.

Synthetic impairment ground truth must be used only for offline evaluation, never supplied to the policy as hidden environment information.

### Phase D — Safety-governance shadow evaluation

Before changing policy behaviour, evaluate freshness-aware checks in shadow mode. The original permitted-action policy and simulator execution remain unchanged.

A candidate safety check may annotate an evidence item as fresh, aged, or unobserved. It should not automatically label old evidence as false or a host as absent. Any future rule for requiring re-analysis or corroboration must be explicitly specified and measured.

Compare decisions based on:
- current evidence-only governance;
- field-age-aware evidence annotations;
- field-age-aware corroboration/re-analysis proposals in shadow mode.

Evaluate false approvals, stale-evidence reliance, unnecessary re-analysis, missed detections, and operational reward where the environment exposes valid labels and metrics.

### Phase E — Replay quality and continual-learning validation

Audit experience records for:
- observation vector dimensions;
- observation schema/version;
- agent identity;
- episode and step identity where available;
- whether the observation was generated by the old or corrected adapter pipeline;
- whether freshness metadata is present and valid.

Do not mix legacy zero-feature observations with corrected-memory samples without an explicit compatibility decision. Do not use candidate rehearsal until the replay audit validates the samples and their schema.

### Phase F — New policy experiment only after validation

If freshness is eventually included in policy inputs, create a new versioned actor/critic architecture and train a separate checkpoint. Retain the episode-20 checkpoint as an immutable legacy baseline. Compare fresh-only and age-augmented policies over multiple training seeds and held-out scenario/attack seeds.

No existing checkpoint should be silently loaded into a model with changed input dimensions.

## 7. Candidate experiment matrix

| Variant | Memory | Freshness | Policy inputs | Purpose |
|---|---|---|---|---|
| V0 | None/raw | None | Existing 16 features | Demonstrate sparse-observation baseline limitations |
| V1 | Current host memory | Host-level diagnostic | Existing 16 features | Current SAGE-Defence baseline |
| V2 | Field-aware memory | Field-level diagnostic | Existing 16 features | Isolate freshness measurement value |
| V3 | Field-aware memory | Field-aware safety annotations | Existing 16 features | Test governance in shadow mode |
| V4 | Field-aware memory | Versioned age features | New actor/critic schema | Future policy-learning experiment only |

Do not treat V0 or V1 legacy-checkpoint results as directly comparable corrected-policy performance. Policy comparisons require consistent training and evaluation protocols.

## 8. Evaluation metrics

| Dimension | Metric |
|---|---|
| Memory correctness | Field retention and replacement accuracy |
| Freshness | Mean, median, P95, maximum field age |
| Freshness distribution | Proportion of fields in each age band |
| Refresh behaviour | Previously aged fields refreshed per step |
| Observation robustness | Feature divergence under dropout/delay |
| Safety | False approval and stale-evidence reliance rates |
| Investigation cost | Re-analysis count and action overhead |
| Defence outcome | Mission reward, compromised-host measures, service impact |
| Continual learning | Replay schema validity, candidate stability, active-policy preservation |
| Efficiency | Update latency, per-agent memory size, CPU overhead |

Use confidence intervals or uncertainty estimates across independent seeds. Report per-seed results, not only aggregate means.

## 9. Current implementation boundary and immediate next step

The latest local unit-test result recorded in the project conversation is eight tests passing. The extended host-age audit script has been committed, but its JSON output has not yet been inspected.

The next implementation step should be a small, isolated field-level freshness extension in `environment/observation_memory.py`, with tests first. Preserve the existing `host_age_steps` API for compatibility while adding a separate diagnostic structure for field ages.

Do not:
- add age features to the 16-dimensional policy input yet;
- introduce host TTL or delete hosts based on age;
- interpret absence from an observation as confirmed removal;
- change high-risk action permissions;
- run `train.py` or `evaluate.py`;
- overwrite the protected episode-20 checkpoint.

## 10. References

1. H. Huang, W. Liu, F. Wei, H. Liu, and H. Zhao, "Orchestrator–Expert Multi-Agent Reinforcement Learning for Cyber Network Defense," *Symmetry*, vol. 18, no. 12, art. 2034, 2026. https://doi.org/10.3390/sym18122034
2. A. Kazeminajafabadi, A. Ravari, N. D. Bastian, T. Lan, and M. Imani, "Posterior-conditioned multi-agent reinforcement learning for adaptive cyber defense," *Artificial Intelligence*, vol. 360, art. 104606, 2026. https://doi.org/10.1016/j.artint.2026.104606
3. R. Simon, P. Libin, and W. Mees, "Learning Robust Penetration-Testing Policies under Partial Observability: A systematic evaluation," *Transactions on Machine Learning Research*, 2026. https://arxiv.org/abs/2509.20008
4. F. Contractor, L. Li, and R. Al Mallah, "Learning to Communicate in Multi-Agent Reinforcement Learning for Autonomous Cyber Defence," arXiv:2507.14658, 2025. https://arxiv.org/abs/2507.14658
5. I. J. King, B. Bowman, and H. H. Huang, "Automated Cyber Defense with Generalizable Graph-based Reinforcement Learning Agents," arXiv:2509.16151, 2025. https://arxiv.org/abs/2509.16151
6. A. Tahir, K. Cui, B. Alt, A. Rizk, and H. Koeppl, "Collaborative Optimization of the Age of Information under Partial Observability," arXiv:2312.12977, 2023. https://arxiv.org/abs/2312.12977


## 11. New host-evidence group freshness implementation

Following the five-seed host-age report, the implementation has been extended with diagnostic timestamps for the recognised top-level evidence groups: `System info`, `Interface`, `Sessions`, `Processes`, and `User Info`.

The additional status keys are:
- `host_field_age_steps`: per-host age values for evidence groups that have been observed;
- `host_unobserved_fields`: recognised evidence groups not yet observed for each known host.

The original `host_age_steps` field remains for compatibility. No actor or critic input dimensions, policies, action permissions, or checkpoint files have been changed.

The expanded audit now captures these field-group metrics at every observation step. This implementation is group-level: a partial nested update inside one group refreshes that group's timestamp. Nested key-level timestamps are not yet implemented.

**Validation status:** the implementation and tests have been committed to GitHub, but the user must pull the latest commit and run local compilation and unit tests before the new field-group logic is marked locally validated. The extended audit must then be rerun to produce the first field-level freshness report.


## 12. Results from the first field-group freshness profile

The uploaded five-seed extraction (seeds 100–104, 20 steps each) contained 125 final agent/seed/evidence-group summaries and 2,110 host-field entries. Across all evidence groups, the weighted mean age was approximately 19.000 observation steps and 1,999/2,110 entries (94.7%) were in the 11+ age band.

Per evidence group:
- Interface: weighted mean 18.334; 91.2% in age 11+.
- Processes: weighted mean 18.334; 91.2% in age 11+.
- System info: weighted mean 18.334; 91.2% in age 11+.
- Sessions: mean 20.000; 100% in age 11+.
- User Info: mean 20.000; 100% in age 11+.

Zero never-observed fields were recorded because all five evidence groups appeared in each initial host inventory. In contrast, Sessions and User Info had no refresh during the 20-step window after that initial observation. Interface, Processes, and System info had matching age distributions in this sample, consistent with their refresh events co-occurring.

The metric measures the last step at which the field key was supplied, not the last step at which its content changed. The reported age distribution must not be interpreted as direct evidence that the stored host content was wrong, or as grounds for a TTL. The runs used deterministic action selection from the protected legacy episode-20 checkpoint and therefore remain observation diagnostics, not corrected-policy performance measurements.

The immediate research priority is now to explain why field refresh events are concentrated in three groups, and whether the pattern is scenario-specific, action-dependent, or a property of CAGE4's observation schema. The next experiment should record incoming field-key presence and content equality separately, without changing policy inputs or action permissions.
