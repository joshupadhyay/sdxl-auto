"""Autoresearch harness for SDXL+LoRA inference optimization.

Components:
    types     — shared dataclasses (CandidateConfig, JudgeResult, CandidateResult)
    judge     — Tier 2 LLM judge (OpenAI SDK), Hopper-style fidelity gate
    runner    — CandidateRunner: deploy parameterized Modal class, run train prompts
    frontier  — Pareto frontier manager (latency × judge_score), disk-persisted
    budget    — spend tracker with category breakdown
    agent     — driver loop (proposes candidates, runs them, updates state)
    skills/   — informational markdown the agent loads on demand
"""
