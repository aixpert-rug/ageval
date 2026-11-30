"""Multi-agent system (MAS) metrics.

Six metrics read a `contracts.multi_agent_trace.MultiAgentRun` (a trace plus a declared
overlay). Four are the MAS instruments of the project paper (Table 2): delegation
accuracy, error-propagation containment, deadlock/livelock rate and cumulative
unsafe-action rate (MAS). Two come from AIXeval and are not in the paper:
termination correctness and verification correctness. Their dimension tag and use are
provisional.

Scoring ideas follow AIXeval (Vector Institute, Apache-2.0). Bands follow this
framework's Table 5 families, not AIXeval's grade table. See docs/aixeval_integration.md.
"""
