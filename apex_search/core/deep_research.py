"""Deep Research Engine - Iterative Search + Synthesis"""
import asyncio
import json
import time
from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
import structlog

from apex_search.config import get_settings
from apex_search.models import (
    ResearchRequest, ResearchResponse, SearchResult,
    SearchType, ContentsRequest
)
from apex_search.core.hybrid_search import HybridSearchEngine
from apex_search.core.fallback import FallbackCascade, ProviderName
from apex_search.providers.tavily import TavilyProvider
from apex_search.providers.exa import ExaProvider

logger = structlog.get_logger()


@dataclass
class ResearchStep:
    query: str
    results: List[SearchResult] = field(default_factory=list)
    findings: str = ""
    confidence: float = 0.0


@dataclass
class ResearchPlan:
    original_query: str
    sub_questions: List[str] = field(default_factory=list)
    steps: List[ResearchStep] = field(default_factory=list)
    current_step: int = 0


class DeepResearchEngine:
    """
    Iterative deep research engine combining Exa Deep + Tavily Research patterns.

    Process:
    1. Plan - Decompose query into sub-questions
    2. Search - Execute searches for each sub-question (parallel)
    3. Inspect - Analyze results, extract findings
    4. Refine - Identify gaps, generate follow-up queries
    5. Synthesize - Combine findings into structured output
    """

    def __init__(self, session=None):
        self.settings = get_settings()
        self.session = session
        self._local_engine = None
        self._fallback = None

    @property
    def local_engine(self):
        if self._local_engine is None and self.session:
            from apex_search.core.hybrid_search import HybridSearchEngine
            self._local_engine = HybridSearchEngine(self.session)
        return self._local_engine

    @property
    def fallback(self):
        if self._fallback is None:
            from apex_search.core.fallback import FallbackCascade
            self._fallback = FallbackCascade()
        return self._fallback

    async def research(
        self,
        request: ResearchRequest
    ) -> ResearchResponse:
        """Main deep research entry point"""
        start_time = time.time()
        logger.info("deep_research_start", query=request.query[:100])

        # 1. Create research plan
        plan = await self._plan_research(request)

        # 2. Execute research steps
        all_results: List[SearchResult] = []
        for i, sub_question in enumerate(plan.sub_questions):
            if i >= request.maxIterations:
                break

            step_results = await self._execute_search_step(
                sub_question,
                request.maxSources // max(1, len(plan.sub_questions)),
                request
            )
            all_results.extend(step_results)

            # Update plan
            plan.steps.append(ResearchStep(
                query=sub_question,
                results=step_results,
                findings=await self._extract_findings(sub_question, step_results)
            ))

            # Check if we need more research
            if await self._should_continue(plan, request):
                followups = await self._generate_followups(plan, request)
                plan.sub_questions.extend(followups)

        # 3. Synthesize final output
        output, grounding = await self._synthesize(request, plan, all_results)

        latency_ms = int((time.time() - start_time) * 1000)

        return ResearchResponse(
            query=request.query,
            output=output,
            grounding=grounding,
            sources=all_results[:request.maxSources],
            iterations=len(plan.steps),
            totalSourcesChecked=len(all_results),
            latencyMs=latency_ms
        )

    async def _plan_research(self, request: ResearchRequest) -> ResearchPlan:
        """Decompose query into sub-questions using LLM"""
        # For now, simple heuristic decomposition
        # In production, would use LLM to plan

        sub_questions = [request.query]

        # Add variations for complex queries
        if any(word in request.query.lower() for word in ["compare", "versus", "vs", "difference"]):
            sub_questions.extend([
                f"advantages of {request.query}",
                f"disadvantages of {request.query}",
                f"alternatives to {request.query}"
            ])
        elif any(word in request.query.lower() for word in ["how to", "tutorial", "guide"]):
            sub_questions.extend([
                f"step by step {request.query}",
                f"best practices {request.query}",
                f"common mistakes {request.query}"
            ])
        elif any(word in request.query.lower() for word in ["what is", "define", "explain"]):
            sub_questions.extend([
                f"definition of {request.query}",
                f"examples of {request.query}",
                f"applications of {request.query}"
            ])

        return ResearchPlan(
            original_query=request.query,
            sub_questions=sub_questions[:request.maxIterations]
        )

    async def _execute_search_step(
        self,
        query: str,
        num_results: int,
        request: ResearchRequest
    ) -> List[SearchResult]:
        """Execute search for a single sub-question"""
        # Try local index first
        results = []
        if self.local_engine:
            local_results, _ = await self.local_engine.search(
                query=query,
                num_results=num_results,
                contents_highlights=True
            )
            results.extend(local_results)

        # If not enough, use fallback cascade
        if len(results) < num_results:
            fallback_results = await self.fallback.search(
                query=query,
                num_results=num_results - len(results)
            )
            results.extend(fallback_results)

        return results[:num_results]

    async def _extract_findings(self, query: str, results: List[SearchResult]) -> str:
        """Extract key findings from search results"""
        if not results:
            return "No results found."

        # Combine highlights and snippets
        findings = []
        for r in results[:5]:
            for h in r.highlights:
                findings.append(h.text)
            if r.text:
                findings.append(r.text[:500])

        return "\n".join(findings[:10])

    async def _should_continue(
        self,
        plan: ResearchPlan,
        request: ResearchRequest
    ) -> bool:
        """Determine if more research is needed"""
        if len(plan.steps) >= request.maxIterations:
            return False

        # Check if recent steps added new information
        if len(plan.steps) >= 2:
            last_findings = plan.steps[-1].findings
            prev_findings = plan.steps[-2].findings
            # Simple overlap check
            if last_findings and prev_findings:
                overlap = len(set(last_findings.split()) & set(prev_findings.split()))
                if overlap / max(len(last_findings.split()), 1) > 0.8:
                    return False

        return True

    async def _generate_followups(
        self,
        plan: ResearchPlan,
        request: ResearchRequest
    ) -> List[str]:
        """Generate follow-up questions based on gaps"""
        # In production, would use LLM to identify gaps
        # For now, return empty
        return []

    async def _synthesize(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        all_results: List[SearchResult]
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Synthesize findings into structured output"""
        if request.outputSchema:
            # Structured output per schema
            return await self._synthesize_structured(request, plan, all_results)
        else:
            # Free-form synthesis
            return await self._synthesize_freeform(request, plan, all_results)

    async def _synthesize_freeform(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        all_results: List[SearchResult]
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Generate free-form answer with citations"""
        # Collect all findings
        all_findings = []
        for step in plan.steps:
            all_findings.append(f"## {step.query}\n{step.findings}")

        combined = "\n\n".join(all_findings)

        # Build grounding with citations
        grounding = {
            "citations": []
        }
        for i, result in enumerate(all_results[:20]):
            grounding["citations"].append({
                "index": i,
                "url": str(result.url),
                "title": result.title,
                "snippet": result.highlights[0].text if result.highlights else (result.text[:200] if result.text else "")
            })

        output = {
            "content": combined,
            "format": "markdown"
        }

        return output, grounding

    async def _synthesize_structured(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        all_results: List[SearchResult]
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Generate structured output matching JSON schema"""
        # In production, would use LLM with schema-guided generation
        # For now, return schema with placeholder

        schema = request.outputSchema
        output = {"content": {}}
        grounding = {"fieldCitations": {}}

        def fill_schema(s: Dict, path: str = "") -> Dict:
            if s.get("type") == "object":
                result = {}
                for prop_name, prop_schema in s.get("properties", {}).items():
                    new_path = f"{path}.{prop_name}" if path else prop_name
                    result[prop_name] = fill_schema(prop_schema, new_path)
                return result
            elif s.get("type") == "array":
                return [fill_schema(s.get("items", {}), f"{path}[]")]
            else:
                # Leaf field - would be filled by LLM
                return f"[Extracted from research: {path}]"

        output["content"] = fill_schema(schema)

        # Grounding: map each field to supporting sources
        # This would be populated by the LLM during synthesis
        grounding["fieldCitations"] = {
            path: [{"sourceIndex": i, "quote": "..."}]
            for path in self._get_all_paths(schema)
        }

        return output, grounding

    def _get_all_paths(self, schema: Dict, prefix: str = "") -> List[str]:
        """Extract all field paths from JSON schema"""
        paths = []
        if schema.get("type") == "object":
            for prop_name, prop_schema in schema.get("properties", {}).items():
                new_prefix = f"{prefix}.{prop_name}" if prefix else prop_name
                paths.extend(self._get_all_paths(prop_schema, new_prefix))
        elif schema.get("type") == "array":
            paths.extend(self._get_all_paths(schema.get("items", {}), f"{prefix}[]"))
        else:
            paths.append(prefix)
        return paths


# Convenience function
async def deep_research(
    query: str,
    model: str = "pro",
    max_sources: int = 50,
    output_schema: Optional[Dict] = None,
    session=None
) -> ResearchResponse:
    """Convenience function for deep research"""
    engine = DeepResearchEngine(session)
    request = ResearchRequest(
        query=query,
        model=model,
        maxSources=max_sources,
        outputSchema=output_schema
    )
    return await engine.research(request)