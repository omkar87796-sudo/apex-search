"""Multi-Provider Fallback Cascade with Learning"""
import asyncio
import time
import hashlib
from typing import List, Optional, Dict, Any, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
import structlog

from apex_search.config import get_settings
from apex_search.models import SearchResult, SearchType
from apex_search.providers.searxng import SearXNGProvider, search_searxng
from apex_search.providers.tavily import TavilyProvider, search_tavily
from apex_search.providers.exa import ExaProvider, search_exa

logger = structlog.get_logger()


class ProviderName(str, Enum):
    LOCAL = "local"
    SEARXNG = "searxng"
    TAVILY = "tavily"
    EXA = "exa"
    JINA = "jina"
    GOOGLE = "google"


@dataclass
class ProviderState:
    name: ProviderName
    enabled: bool = True
    consecutive_failures: int = 0
    last_failure_time: float = 0
    cooldown_until: float = 0
    total_requests: int = 0
    successful_requests: int = 0
    avg_latency_ms: float = 0.0


@dataclass
class FallbackConfig:
    providers: List[ProviderName] = field(default_factory=lambda: [
        ProviderName.LOCAL,
        ProviderName.SEARXNG,
        ProviderName.TAVILY,
        ProviderName.EXA,
    ])
    cooldown_seconds: int = 60
    max_consecutive_failures: int = 3
    timeout_per_provider: float = 15.0


class FallbackCascade:
    """
    Multi-provider fallback cascade with automatic failover and learning.

    Flow: LOCAL → SEARXNG → TAVILY → EXA → JINA → GOOGLE

    Each provider that fails goes into cooldown. Results from live providers
    are saved to local index for future queries (learning).
    """

    def __init__(self, config: Optional[FallbackConfig] = None):
        self.settings = get_settings()
        self.config = config or FallbackConfig()
        self.provider_states: Dict[ProviderName, ProviderState] = {}
        self._provider_factories: Dict[ProviderName, Callable] = {
            ProviderName.SEarXNG: self._create_searxng,
            ProviderName.TAVILY: self._create_tavily,
            ProviderName.EXA: self._create_exa,
        }
        self._init_states()

    def _init_states(self):
        for provider in self.config.providers:
            self.provider_states[provider] = ProviderState(
                name=provider,
                enabled=self._is_provider_enabled(provider)
            )

    def _is_provider_enabled(self, provider: ProviderName) -> bool:
        if provider == ProviderName.LOCAL:
            return True
        elif provider == ProviderName.SEarXNG:
            return self.settings.searxng_enabled
        elif provider == ProviderName.TAVILY:
            return self.settings.tavily_enabled and (self.settings.tavily_api_key or self.settings.tavily_free_tier)
        elif provider == ProviderName.EXA:
            return self.settings.exa_enabled and self.settings.exa_api_key is not None
        elif provider == ProviderName.JINA:
            return self.settings.jina_enabled and self.settings.jina_api_key is not None
        elif provider == ProviderName.GOOGLE:
            return self.settings.proxify_enabled and self.settings.proxify_url is not None
        return False

    def _create_searxng(self) -> SearXNGProvider:
        return SearXNGProvider()

    def _create_tavily(self) -> TavilyProvider:
        return TavilyProvider()

    def _create_exa(self) -> ExaProvider:
        return ExaProvider()

    async def search(
        self,
        query: str,
        num_results: int = 10,
        search_type: SearchType = SearchType.AUTO,
        **kwargs
    ) -> List[SearchResult]:
        """Execute search with fallback cascade"""
        start_time = time.time()
        all_results: List[SearchResult] = []
        errors: List[str] = []

        for provider_name in self.config.providers:
            state = self.provider_states[provider_name]

            # Skip if disabled or in cooldown
            if not state.enabled:
                continue
            if time.time() < state.cooldown_until:
                logger.debug("provider_in_cooldown", provider=provider_name.value)
                continue

            try:
                logger.info("trying_provider", provider=provider_name.value, query=query[:50])
                provider_start = time.time()

                # Execute search with timeout
                results = await asyncio.wait_for(
                    self._execute_provider(provider_name, query, num_results, search_type, **kwargs),
                    timeout=self.config.timeout_per_provider
                )

                provider_latency = int((time.time() - provider_start) * 1000)

                # Success - update state
                state.consecutive_failures = 0
                state.total_requests += 1
                state.successful_requests += 1
                state.avg_latency_ms = (
                    (state.avg_latency_ms * (state.successful_requests - 1) + provider_latency)
                    / state.successful_requests
                )

                # Tag results with provider
                for r in results:
                    r.source = provider_name.value

                all_results.extend(results)
                logger.info("provider_success",
                    provider=provider_name.value,
                    results=len(results),
                    latency_ms=provider_latency
                )

                # If we got enough results, stop
                if len(all_results) >= num_results:
                    break

            except asyncio.TimeoutError:
                error = f"{provider_name.value}: timeout"
                errors.append(error)
                self._record_failure(provider_name)
                logger.warning("provider_timeout", provider=provider_name.value)

            except Exception as e:
                error = f"{provider_name.value}: {str(e)}"
                errors.append(error)
                self._record_failure(provider_name)
                logger.warning("provider_failed", provider=provider_name.value, error=str(e))

        # Deduplicate results by URL
        seen_urls = set()
        unique_results = []
        for r in all_results:
            if r.url not in seen_urls:
                seen_urls.add(r.url)
                unique_results.append(r)

        total_latency = int((time.time() - start_time) * 1000)
        logger.info("cascade_complete",
            total_results=len(unique_results),
            providers_tried=len([p for p in self.config.providers if self.provider_states[p].total_requests > 0]),
            latency_ms=total_latency,
            errors=errors
        )

        return unique_results[:num_results]

    async def _execute_provider(
        self,
        provider_name: ProviderName,
        query: str,
        num_results: int,
        search_type: SearchType,
        **kwargs
    ) -> List[SearchResult]:
        """Execute search on specific provider"""
        if provider_name == ProviderName.LOCAL:
            # Local search is handled by HybridSearchEngine, not here
            return []

        factory = self._provider_factories.get(provider_name)
        if not factory:
            raise ValueError(f"No factory for provider {provider_name}")

        async with factory() as provider:
            if provider_name == ProviderName.SEarXNG:
                return await provider.search(query, num_results, **kwargs)
            elif provider_name == ProviderName.TAVILY:
                return await provider.search(query, num_results, **kwargs)
            elif provider_name == ProviderName.EXA:
                return await provider.search(query, num_results, search_type, **kwargs)

        return []

    def _record_failure(self, provider_name: ProviderName):
        state = self.provider_states[provider_name]
        state.consecutive_failures += 1
        state.last_failure_time = time.time()

        if state.consecutive_failures >= self.config.max_consecutive_failures:
            state.cooldown_until = time.time() + self.config.cooldown_seconds
            logger.warning("provider_cooldown_activated",
                provider=provider_name.value,
                cooldown_seconds=self.config.cooldown_seconds
            )

    def get_stats(self) -> Dict[str, Any]:
        """Get cascade statistics"""
        return {
            provider.value: {
                "enabled": state.enabled,
                "consecutive_failures": state.consecutive_failures,
                "in_cooldown": time.time() < state.cooldown_until,
                "total_requests": state.total_requests,
                "successful_requests": state.successful_requests,
                "success_rate": (
                    state.successful_requests / state.total_requests
                    if state.total_requests > 0 else 0
                ),
                "avg_latency_ms": state.avg_latency_ms,
            }
            for provider, state in self.provider_states.items()
        }

    async def learn_from_results(
        self,
        query: str,
        results: List[SearchResult],
        session  # Database session for indexing
    ):
        """Save live results to local index for future queries"""
        # This would index the results into the local PostgreSQL index
        # Implementation depends on the ingestion pipeline
        pass


# Convenience function
async def cascade_search(
    query: str,
    num_results: int = 10,
    **kwargs
) -> List[SearchResult]:
    """Convenience function for cascade search"""
    cascade = FallbackCascade()
    return await cascade.search(query, num_results, **kwargs)