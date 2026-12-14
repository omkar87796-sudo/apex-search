"""Apex Search - The Ultimate Open-Source AI Search Engine"""
__version__ = "0.1.0"
__author__ = "Apex Search Contributors"
__email__ = "apex-search@github.com"
__license__ = "MIT"

from .config import get_settings, Settings
from .models import (
    SearchRequest, SearchResponse, SearchResult,
    ExtractRequest, ExtractResponse,
    CrawlRequest, CrawlResponse,
    ResearchRequest, ResearchResponse,
    VerifyClaimRequest, VerifyClaimResponse,
    SearchType, SearchCategory,
)

__all__ = [
    "get_settings",
    "Settings",
    "SearchRequest",
    "SearchResponse",
    "SearchResult",
    "ExtractRequest",
    "ExtractResponse",
    "CrawlRequest",
    "CrawlResponse",
    "ResearchRequest",
    "ResearchResponse",
    "VerifyClaimRequest",
    "VerifyClaimResponse",
    "SearchType",
    "SearchCategory",
]