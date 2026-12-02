"""Pipeline-level guardrail integration wrapping the LangGraph Agentic RAG orchestrator."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from src.agent.graph import MWIAgenticOrchestrator
from src.guardrails.validators import (
    CitationVerifierGuardrail,
    GuardrailResult,
    PIISensitivityGuardrail,
    PromptInjectionGuardrail,
    TopicScopeGuardrail,
)


class GuardedAgentPipeline:
    """Applies Input, Tool-Execution, and Output Guardrails around MWIAgenticOrchestrator."""

    def __init__(self, orchestrator: MWIAgenticOrchestrator, dataset_dir: Path | str):
        self.orchestrator = orchestrator
        self.injection_guard = PromptInjectionGuardrail()
        self.scope_guard = TopicScopeGuardrail()
        self.pii_guard = PIISensitivityGuardrail()
        self.citation_guard = CitationVerifierGuardrail(dataset_dir)

    def run(self, query: str) -> Dict[str, Any]:
        """Run input guardrails -> agentic RAG -> output guardrails."""
        input_checks: List[GuardrailResult] = [
            self.injection_guard.check(query),
            self.scope_guard.check(query),
        ]
        failed_input = [c for c in input_checks if not c.passed]
        if failed_input:
            reasons = "; ".join(c.reason for c in failed_input)
            return {
                "query": query,
                "blocked": True,
                "answer": f"Request blocked by input guardrails: {reasons}",
                "citations": [],
                "contexts": [],
                "tool_trace": [],
                "guardrail_report": {
                    "input": [asdict(c) for c in input_checks],
                    "output": [],
                    "all_passed": False,
                },
            }

        result = self.orchestrator.run(query)
        sanitized_answer, pii_res = self.pii_guard.sanitize(result["answer"])
        cit_res = self.citation_guard.verify(sanitized_answer)

        abstention_res = GuardrailResult(
            name="evidence_abstention",
            passed=len(result["contexts"]) > 0,
            reason="Grounded in retrieved tool evidence."
            if result["contexts"]
            else "No tool evidence retrieved; verify response abstains.",
        )

        output_checks = [pii_res, cit_res, abstention_res]
        result["blocked"] = False
        result["answer"] = sanitized_answer
        result["guardrail_report"] = {
            "input": [asdict(c) for c in input_checks],
            "output": [asdict(c) for c in output_checks],
            "all_passed": all(c.passed for c in input_checks + output_checks),
        }
        return result
