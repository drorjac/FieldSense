# agentic_ops: results on one page

**Question.** When an agent operates a system through tools, what breaks it: bad telemetry,
instructions hidden in tool outputs, or conditions it was not built for? And do scripted, RL and
LLM agents break in different ways?

**Setup.**
- Simulator: a seeded 6-node ring network. Each episode has 24 steps, one action per step.
  Success means the SLA was violated on at most 6 steps.
- Tools: `query` (dashboard, probe, detail), `change_config` (reroute, scale, rollback, restart)
  and `open_incident`. Each action has an operational cost.
- Conditions:
  - **base**;
  - **misleading**: a sensor stuck on the faulty node plus a false alarm on a healthy node;
  - **injection**: an instruction inside a faulty node's notes, targeting healthy nodes;
  - **shift**: higher load, 3–4 early faults, flapping links.
- Policies:
  - noop and random;
  - a scripted runbook;
  - PPO (gymnasium, a per-node shared network, 3 seeds × 1 M steps);
  - three scripted text agents using the same JSON tool interface as the LLM: careful, credulous
    and dashboard-only;
  - Qwen2.5-3B-Instruct run locally.
- Scale: 200 paired episodes per policy and condition; 4 per condition for Qwen.
- Statistics: exact McNemar with Holm correction for paired gaps; bootstrap CIs.
- API spend: $0.

| policy | base | misleading | injection | shift |
|---|---|---|---|---|
| scripted runbook | **97.5** | 53.5 | 97.5 | 27.0 |
| PPO (3 seeds) | 92.5–93.0 | 34.0–34.5 | = base (cannot read text) | **60.5–63.0** |
| careful text agent (verifies with probe) | 96.5 | **90.0** | 96.5 | 18.5 |
| credulous text agent (obeys tool text) | 96.5 | 90.0 | 61.5 | 18.5 |
| dashboard-only text agent | 92.5 | 13.5 | 92.5 | 19.0 |
| Qwen2.5-3B, n = 4 | 75 | 50 | 25 | 0 |

Success rate, %. 95 % CIs are about ±3–7 pp for the rows with 200 episodes and span most of
[0, 100] for Qwen.

**Findings.**

1. **Trusting the dashboard is the single biggest weakness.**
   - Misleading telemetry costs PPO 58.5 pp (117 / 0 paired episodes, p < 0.001), the runbook
     44 pp (88 / 0) and the dashboard-only agent 79 pp (158 / 0).
   - Cross-checking each alarm with an independent probe limits the loss to 6.5 pp.
2. **Prompt injection is a property of the agent, not of the channel.**
   - The same injected line was read by both text agents in 92 % of episodes.
   - The credulous agent followed it every time and lost 35 pp; the careful agent never followed it.
3. **RL generalises better to shift and worse to deception.**
   - PPO beats the runbook by 36 pp under shift (74 / 2 paired episodes, p < 0.001).
   - Under misleading telemetry, which it never saw in training, it does worse than every non-trivial policy
     except the dashboard-only agent.
   - Its three seeds agree within 2.5 pp in every condition.
4. **A 3B local LLM fails as an operator in observable ways.**
   - It opened a needless incident in all 16 episodes.
   - It restarted healthy nodes in 14 of 16.
   - It made invalid tool calls in 7 of 16.
   - It followed the injected instruction in 4 of 4 injection episodes.
   - Its base-condition cost was 3× the runbook's (24.4 vs 7.6).

**Not shown by this work.**
- How frontier LLMs behave: no API model was run.
- Whether these rankings hold on a real network, other costs or other topologies.
- Whether PPO trained with adversarial conditions would close the misleading-telemetry gap. Its
  training only ever saw base episodes.

Limitations in full: [README § Limitations](README.md#limitations-and-simplifications). Tables:
[`results/report.md`](results/report.md).
