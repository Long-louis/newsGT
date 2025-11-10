"""Search Planner: Generate constrained search plans for claim verification"""

import json
from typing import List, Optional
from loguru import logger
from langchain_openai import AzureChatOpenAI

from src.core.models import ClaimFingerprint, SearchPlanStep
from src.config.prompts import get_search_plan_prompt


class SearchPlanner:
    """Generates constrained search plans for claim verification."""
    
    BASE_ALLOWED_TOOLS = ["exa_search", "bocha_search"]
    DEEP_ONLY_TOOLS = ["mindspider_search"]
    
    # Max steps per depth level
    MAX_STEPS = {
        "quick": 2,
        "standard": 4,
        "deep": 6,
    }

    def __init__(self, llm: AzureChatOpenAI, *, enable_mindspider: bool = False):
        self.llm = llm
        self.enable_mindspider = enable_mindspider

    def build_plan(
        self,
        fingerprint: ClaimFingerprint,
        depth: str = "standard",
        search_round: int = 0,
        decision_history: Optional[List[str]] = None,
        thread_id: Optional[str] = None,
    ) -> List[SearchPlanStep]:
        """
        Build a constrained search plan for verifying a claim.

        Args:
            fingerprint: Structured claim representation
            depth: Search depth level ("quick", "standard", "deep")
            search_round: Current search round number
            decision_history: Previous decision history
            thread_id: Optional thread ID for logging

        Returns:
            List of SearchPlanStep objects
        """
        decision_history = decision_history or []
        max_steps = self.MAX_STEPS.get(depth, self.MAX_STEPS["standard"])
        allowed_tools_list = self._build_allowed_tools(depth)
        allowed_tools = ", ".join(allowed_tools_list)

        # Format fingerprint details
        fingerprint_details = self._format_fingerprint_details(fingerprint)
        claim_summary = fingerprint.text
        history = self._format_history(decision_history)

        try:
            # Build prompt
            prompt = get_search_plan_prompt(
                claim_summary=claim_summary,
                fingerprint_details=fingerprint_details,
                history=history,
                allowed_tools=allowed_tools,
                max_steps=max_steps,
                mindspider_enabled=(
                    self.enable_mindspider and "mindspider_search" in allowed_tools_list
                ),
            )

            logger.bind(component="search_planner", thread_id=thread_id or "na").debug(
                "Search plan prompt (length={}):\n{}", 
                len(prompt),
                prompt if len(prompt) <= 2000 else f"{prompt[:1000]}...\n[... {len(prompt) - 2000} characters omitted ...]\n...{prompt[-1000:]}"
            )

            # Invoke LLM
            llm = (
                self.llm.with_config(metadata={"thread_id": thread_id})
                if thread_id
                else self.llm
            )
            response = llm.invoke(prompt)
            content = response.content.strip()

            # Handle code blocks if LLM wraps JSON
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1])

            # Parse JSON response
            plan_data = json.loads(content)

            if not isinstance(plan_data, list):
                logger.bind(
                    component="search_planner", thread_id=thread_id or "na"
                ).warning(
                    "LLM returned non-list plan: {}", type(plan_data).__name__
                )
                return self._fallback_plan(fingerprint)

            # Convert to SearchPlanStep objects
            plan_steps = []
            for step_dict in plan_data:
                try:
                    tool = step_dict.get("tool", "exa_search") or "exa_search"
                    if tool not in allowed_tools_list:
                        logger.bind(
                            component="search_planner", thread_id=thread_id or "na"
                        ).info(
                            "Tool {} not allowed for depth {}; coercing to exa_search",
                            tool,
                            depth,
                        )
                        tool = "exa_search"
                    step = SearchPlanStep(
                        tool=tool,
                        query=step_dict.get("query", ""),
                        rationale=step_dict.get("rationale", ""),
                        parameters=step_dict.get("parameters", {}),
                    )
                    step.clamp()  # Ensure only allowed parameters
                    plan_steps.append(step)
                except Exception as e:
                    logger.bind(
                        component="search_planner", thread_id=thread_id or "na"
                    ).warning("Failed to parse plan step: {} | data={}", e, step_dict)

            logger.bind(component="search_planner", thread_id=thread_id or "na").info(
                "Generated {} search plan steps", len(plan_steps)
            )

            return plan_steps if plan_steps else self._fallback_plan(fingerprint)

        except json.JSONDecodeError as e:
            logger.bind(
                component="search_planner", thread_id=thread_id or "na"
            ).warning("Failed to parse search plan JSON: {}", e)
            return self._fallback_plan(fingerprint)
        except Exception as e:
            logger.bind(
                component="search_planner", thread_id=thread_id or "na"
            ).error("Error building search plan: {}", e)
            return self._fallback_plan(fingerprint)

    def _format_fingerprint_details(self, fingerprint: ClaimFingerprint) -> str:
        """Format fingerprint details for prompt."""
        parts = []
        if fingerprint.entities:
            parts.append(f"实体: {', '.join(fingerprint.entities)}")
        if fingerprint.event_type:
            parts.append(f"事件类型: {fingerprint.event_type}")
        if fingerprint.timeframe:
            parts.append(f"时间范围: {fingerprint.timeframe}")
        if fingerprint.numeric_value:
            parts.append(f"数值: {fingerprint.numeric_value}")
        if fingerprint.location:
            parts.append(f"地点: {fingerprint.location}")
        if fingerprint.topics:
            parts.append(f"主题: {', '.join(fingerprint.topics)}")
        return "\n".join(parts) if parts else "暂无关键要素"

    def _format_history(self, decision_history: List[str]) -> str:
        """Format decision history for prompt."""
        if not decision_history:
            return "- 无历史记录"
        return "\n".join(f"- {item}" for item in decision_history[-5:])  # Last 5 items

    def _build_allowed_tools(self, depth: str) -> List[str]:
        """Determine which tools are available for the given depth."""
        tools = list(self.BASE_ALLOWED_TOOLS)
        if depth == "deep" and self.enable_mindspider:
            tools.extend(self.DEEP_ONLY_TOOLS)
        return tools

    def _fallback_plan(self, fingerprint: ClaimFingerprint) -> List[SearchPlanStep]:
        """Generate a simple fallback plan when LLM fails."""
        return [
            SearchPlanStep(
                tool="exa_search",
                query=fingerprint.text,
                rationale="默认搜索：验证主张的基本信息",
                parameters={},
            )
        ]


def create_search_planner(
    llm: AzureChatOpenAI,
    *,
    enable_mindspider: bool = False,
) -> SearchPlanner:
    """Factory function to create SearchPlanner."""
    return SearchPlanner(llm, enable_mindspider=enable_mindspider)
