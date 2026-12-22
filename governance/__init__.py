"""Governance layer for the ISO 8583 agent (AI Governance course project).

This package wraps the agent from the outside: it never edits `iso8583_agent/`. Each module is one control from the
proposal, mapped to a NIST AI RMF function:

    audit.py      append-only, hash-chained decision log and case reconstruction        (Govern, Measure)
    controls.py   kill switch, per-case action and send limits, retry-storm breaker,
                  rollback of learning that a control skewed; the Governor runs it all  (Manage)
    state.py      the learned state (model + probe policy + memory) as one fingerprinted unit
    learning.py   version registry with approval and rollback, learning budget,
                  label-free drift monitor and its two-stage response              (Govern, Manage)
    evaluation.py governed versus ungoverned agent: normal, adversarial, storm, drift (Measure)

Standard library only, like the agent.
"""
