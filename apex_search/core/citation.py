"""Citation Envelopes & Claim Verification (Unsearch-inspired)"""
import asyncio
import hashlib
import hmac
import json
import time
from datetime import datetime
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import structlog

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from apex_search.config import get_settings
from apex_search.core.database import Document, Snapshot
from apex_search.models import CitationEnvelope, VerifyClaimResponse, VerifyCitationResponse

logger = structlog.get_logger()


@dataclass
class CitationData:
    url: str
    content: str
    content_type: str
    fetched_at: datetime
    engine: str
    agent_run_id: Optional[str] = None
    api_key_id: Optional[str] = None


class CitationService:
    """Signed citation envelopes and claim verification"""

    def __init__(self, session: AsyncSession):
        self.session = session
        self.settings = get_settings()

    def _sign_envelope(self, envelope: Dict[str, Any]) -> str:
        """Sign envelope with HMAC-SHA256"""
        if not self.settings.signing_key:
            return ""
        message = json.dumps(envelope, sort_keys=True).encode()
        return hmac.new(
            self.settings.signing_key.encode(),
            message,
            hashlib.sha256
        ).hexdigest()

    def create_envelope(self, data: CitationData) -> CitationEnvelope:
        """Create a signed citation envelope"""
        content_sha256 = hashlib.sha256(data.content.encode()).hexdigest()

        envelope = {
            "v": 1,
            "url": data.url,
            "fetchedAt": data.fetched_at.isoformat(),
            "contentSha256": content_sha256,
            "contentType": data.content_type,
            "snapshotKey": None,  # Would be R2 key
            "engine": data.engine,
            "agentRunId": data.agent_run_id,
            "apiKeyId": data.api_key_id,
        }

        signature = self._sign_envelope(envelope)
        envelope["signatureHmacSha256"] = signature

        return CitationEnvelope(**envelope)

    async def verify_envelope(self, envelope: CitationEnvelope) -> bool:
        """Verify a citation envelope signature"""
        if not self.settings.signing_key:
            return True  # No signing key configured

        # Recreate envelope without signature
        envelope_dict = envelope.model_dump()
        signature = envelope_dict.pop("signatureHmacSha256", "")

        expected = self._sign_envelope(envelope_dict)
        return hmac.compare_digest(signature, expected)

    async def store_snapshot(
        self,
        url: str,
        content: str,
        content_type: str,
        engine: str
    ) -> Snapshot:
        """Store content snapshot for verification"""
        content_sha256 = hashlib.sha256(content.encode()).hexdigest()

        # Check if snapshot already exists
        stmt = select(Snapshot).where(Snapshot.content_sha256 == content_sha256)
        result = await self.session.execute(stmt)
        existing = result.scalar_one_or_none()

        if existing:
            return existing

        # Create new snapshot
        snapshot = Snapshot(
            document_id=None,  # Would link to document if exists
            content_sha256=content_sha256,
            content_type=content_type,
            r2_key=f"snapshots/{content_sha256[:2]}/{content_sha256}.wacz",
            size_bytes=len(content.encode()),
            engine=engine,
            signature=self._sign_envelope({
                "contentSha256": content_sha256,
                "contentType": content_type,
            })
        )

        self.session.add(snapshot)
        await self.session.commit()
        return snapshot

    async def verify_claim(
        self,
        claim: str,
        source_url: str,
        source_content: Optional[str] = None
    ) -> VerifyClaimResponse:
        """
        Verify a claim against a source document.
        Returns span-level evidence with confidence scores.
        """
        # If content not provided, fetch from database or live
        if source_content is None:
            stmt = select(Document).where(Document.url == source_url)
            result = await self.session.execute(stmt)
            doc = result.scalar_one_or_none()

            if doc:
                source_content = doc.content
            else:
                # Would fetch live here
                source_content = ""

        if not source_content:
            return VerifyClaimResponse(
                claim=claim,
                sourceUrl=source_url,
                supported=False,
                confidence=0.0,
                evidenceSpans=[]
            )

        # Use NLI/entailment model for verification
        # For now, simple keyword overlap as placeholder
        evidence_spans = self._find_evidence_spans(claim, source_content)

        # Calculate confidence based on evidence
        confidence = self._calculate_confidence(claim, evidence_spans)
        supported = confidence > 0.5

        return VerifyClaimResponse(
            claim=claim,
            sourceUrl=source_url,
            supported=supported,
            confidence=confidence,
            evidenceSpans=evidence_spans
        )

    def _find_evidence_spans(
        self,
        claim: str,
        content: str,
        window_size: int = 500
    ) -> List[Dict[str, Any]]:
        """Find text spans in content that support the claim"""
        claim_terms = set(claim.lower().split())
        content_lower = content.lower()

        spans = []
        # Sliding window
        for i in range(0, len(content), window_size // 2):
            window = content[i:i + window_size]
            window_lower = window.lower()

            # Count matching terms
            matches = sum(1 for term in claim_terms if term in window_lower)
            if matches > 0:
                # Calculate relevance score
                score = matches / len(claim_terms) if claim_terms else 0
                spans.append({
                    "text": window,
                    "start": i,
                    "end": min(i + window_size, len(content)),
                    "score": score,
                    "matched_terms": [t for t in claim_terms if t in window_lower]
                })

        # Sort by score
        spans.sort(key=lambda s: s["score"], reverse=True)
        return spans[:5]  # Top 5 evidence spans

    def _calculate_confidence(
        self,
        claim: str,
        evidence_spans: List[Dict[str, Any]]
    ) -> float:
        """Calculate confidence score from evidence spans"""
        if not evidence_spans:
            return 0.0

        # Weighted average of top spans
        weights = [1.0, 0.7, 0.5, 0.3, 0.2]
        total = 0.0
        weight_sum = 0.0

        for i, span in enumerate(evidence_spans):
            if i < len(weights):
                total += span["score"] * weights[i]
                weight_sum += weights[i]

        return total / weight_sum if weight_sum > 0 else 0.0

    async def verify_citation(
        self,
        url: str,
        old_snapshot: Optional[str] = None,
        new_snapshot: Optional[str] = None
    ) -> VerifyCitationResponse:
        """Verify if a citation has changed (content drift detection)"""
        # Get current content
        stmt = select(Document).where(Document.url == url)
        result = await self.session.execute(stmt)
        doc = result.scalar_one_or_none()

        if not doc:
            return VerifyCitationResponse(
                url=url,
                changed=True,
                diff=[{"type": "missing", "message": "Document not found in index"}]
            )

        current_hash = hashlib.sha256(doc.content.encode()).hexdigest() if doc.content else ""

        if old_snapshot and old_snapshot != current_hash:
            # Content has changed since old snapshot
            diff = self._compute_diff(old_snapshot, current_hash, doc.content)
            return VerifyCitationResponse(
                url=url,
                changed=True,
                diff=diff,
                oldSnapshot=old_snapshot,
                newSnapshot=current_hash
            )

        return VerifyCitationResponse(
            url=url,
            changed=False,
            oldSnapshot=old_snapshot,
            newSnapshot=current_hash
        )

    def _compute_diff(
        self,
        old_hash: str,
        new_hash: str,
        new_content: str
    ) -> List[Dict[str, Any]]:
        """Compute diff between old and new content"""
        # Simplified - in production would use proper diff algorithm
        return [{
            "type": "content_changed",
            "oldHash": old_hash,
            "newHash": new_hash,
            "message": "Content has changed since snapshot"
        }]


async def create_citation_envelope(
    url: str,
    content: str,
    content_type: str,
    engine: str,
    session: AsyncSession
) -> CitationEnvelope:
    """Convenience function to create citation envelope"""
    service = CitationService(session)
    data = CitationData(
        url=url,
        content=content,
        content_type=content_type,
        fetched_at=datetime.utcnow(),
        engine=engine
    )
    return service.create_envelope(data)