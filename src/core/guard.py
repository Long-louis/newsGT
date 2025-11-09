"""Guard: Validate evidence and enforce quality rules"""

from loguru import logger
from typing import List, Dict, Any, Optional


class EvidenceGuard:
    """Validates evidence quality and enforces minimum standards"""
    
    def __init__(self, sources_config: Dict[str, Any]):
        self.sources_config = sources_config
                # Build whitelist
        self.whitelist_domains = []
        for tier_config in sources_config.values():
            self.whitelist_domains.extend(tier_config.get("domains", []))
        
        # High-tier domains
        self.tier1_domains = sources_config.get("tier1_official", {}).get("domains", [])
        self.tier2_domains = sources_config.get("tier2_wire", {}).get("domains", [])
    
    def validate_evidence(
        self,
        evidence_list: List[Dict[str, Any]],
        thread_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Validate evidence quality
        
        Returns:
            Validation result with pass/fail and reasons
        """
        thread_label = f"[thread_id={thread_id}]" if thread_id else "[thread_id=na]"
        logger.bind(component="guard", thread_id=thread_id or "na").info(
            "{} Validating {} evidence items",
            thread_label,
            len(evidence_list),
        )
        if not evidence_list:
            logger.bind(component="guard", thread_id=thread_id or "na").warning("{} No evidence provided", thread_label)
            return {
                "passed": False,
                "reason": "No evidence provided",
                "issues": ["No sources found"]
            }
        
        issues = []
        
        # Check 1: Are sources from whitelist?
        non_whitelist = []
        for evidence in evidence_list:
            url = evidence.get("url", "")
            if not self._is_whitelisted(url):
                non_whitelist.append(url)
        
        if non_whitelist:
            issues.append(f"{len(non_whitelist)} sources not from whitelist")
        
        # Check 2: Do we have minimum high-tier sources?
        high_tier_count = self._count_high_tier_sources(evidence_list)
        if high_tier_count < 1:
            issues.append("Less than 1 high-tier (tier1/tier2) source")
        
        # Check 3: Are URLs accessible? (basic validation)
        invalid_urls = []
        for evidence in evidence_list:
            url = evidence.get("url", "")
            if not url or not url.startswith("http"):
                invalid_urls.append(url or "empty")
        
        if invalid_urls:
            issues.append(f"{len(invalid_urls)} invalid or missing URLs")
        
        # Determine pass/fail
        passed = len(issues) == 0
        
        result = {
            "passed": passed,
            "reason": "All checks passed" if passed else "Evidence quality issues found",
            "issues": issues,
            "whitelist_compliance": len(evidence_list) - len(non_whitelist),
            "high_tier_count": high_tier_count
        }
        
        if passed:
            logger.bind(component="guard", thread_id=thread_id or "na").info(
                "{} Evidence validation passed (high_tier_count={})",
                thread_label,
                high_tier_count,
            )
        else:
            logger.bind(component="guard", thread_id=thread_id or "na").warning(
                "{} Evidence validation failed: {}",
                thread_label,
                issues,
            )
        
        return result
    
    def validate_verdict(
        self,
        verdict: Dict[str, Any],
        evidence_list: List[Dict[str, Any]],
        thread_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Validate verdict consistency with evidence
        
        Returns:
            Validation result
        """
        thread_label = f"[thread_id={thread_id}]" if thread_id else "[thread_id=na]"
        issues = []
        
        # Check 1: Supported/Contradicted verdicts require sufficient evidence
        verdict_type = verdict.get("verdict", "")
        
        if verdict_type in ["supported", "contradicted"]:
            high_tier_count = self._count_high_tier_sources(evidence_list)
            tier1_count = sum(1 for e in evidence_list if self._is_tier1(e.get("url", "")))
            
            # Rule: Need 2+ high-tier OR 1+ tier1
            if not (high_tier_count >= 2 or tier1_count >= 1):
                issues.append(
                    f"Verdict '{verdict_type}' requires ≥2 high-tier sources or ≥1 tier1 source, "
                    f"but found {high_tier_count} high-tier and {tier1_count} tier1"
                )
        
        # Check 2: Key sources should be from evidence list
        key_sources = verdict.get("key_sources", [])
        if not key_sources:
            issues.append("No key sources provided in verdict")
        
        evidence_urls = {e.get("url", "") for e in evidence_list}
        for key_source in key_sources:
            if key_source.get("url", "") not in evidence_urls:
                issues.append(f"Key source not in evidence list: {key_source.get('url', '')}")
        
        # Check 3: Confidence should match verdict quality
        confidence = verdict.get("confidence", 0)
        if verdict_type in ["supported", "contradicted"] and confidence < 0.6:
            issues.append(f"Confidence {confidence} too low for verdict '{verdict_type}'")
        
        passed = len(issues) == 0
        
        result = {
            "passed": passed,
            "reason": "Verdict validated" if passed else "Verdict validation failed",
            "issues": issues
        }
        
        if passed:
            logger.bind(component="guard", thread_id=thread_id or "na").info(
                "{} Verdict validation passed ({}, confidence={:.2f})",
                thread_label,
                verdict_type,
                verdict.get("confidence", 0),
            )
        else:
            logger.bind(component="guard", thread_id=thread_id or "na").warning(
                "{} Verdict validation issues: {}",
                thread_label,
                issues,
            )
        
        return result
    
    def enforce_minimum_standards(
        self,
        verdict: Dict[str, Any],
        evidence_validation: Dict[str, Any],
        thread_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Enforce minimum standards, downgrade verdict if needed
        
        Returns:
            Potentially modified verdict
        """
        thread_label = f"[thread_id={thread_id}]" if thread_id else "[thread_id=na]"
        # If evidence validation failed, force unverified
        if not evidence_validation.get("passed", False):
            logger.bind(component="guard", thread_id=thread_id or "na").warning(
                "{} Verdict downgraded due to evidence issues: {}",
                thread_label,
                evidence_validation.get("issues"),
            )
            return {
                **verdict,
                "verdict": "unverified",
                "confidence": min(verdict.get("confidence", 0), 0.5),
                "caveats": verdict.get("caveats", []) + [
                    "Downgraded to unverified due to evidence quality issues",
                    f"Issues: {', '.join(evidence_validation.get('issues', []))}"
                ]
            }
        
        # If high-tier count is low, cap confidence
        high_tier_count = evidence_validation.get("high_tier_count", 0)
        if high_tier_count < 2:
            max_confidence = 0.75
            if verdict.get("confidence", 0) > max_confidence:
                logger.bind(component="guard", thread_id=thread_id or "na").info(
                    "{} Confidence capped at {:.2f} due to limited high-tier sources",
                    thread_label,
                    max_confidence,
                )
                return {
                    **verdict,
                    "confidence": max_confidence,
                    "caveats": verdict.get("caveats", []) + [
                        f"Confidence capped at {max_confidence} due to limited high-tier sources"
                    ]
                }
        
        logger.bind(component="guard", thread_id=thread_id or "na").info(
            "{} Verdict passed minimum standards (verdict={}, confidence={:.2f})",
            thread_label,
            verdict.get("verdict"),
            verdict.get("confidence", 0.0),
        )
        return verdict
    
    def _is_whitelisted(self, url: str) -> bool:
        """Check if URL is from whitelist"""
        return any(domain in url for domain in self.whitelist_domains)
    
    def _is_tier1(self, url: str) -> bool:
        """Check if URL is tier1"""
        return any(domain in url for domain in self.tier1_domains)
    
    def _is_tier2(self, url: str) -> bool:
        """Check if URL is tier2"""
        return any(domain in url for domain in self.tier2_domains)
    
    def _count_high_tier_sources(self, evidence_list: List[Dict[str, Any]]) -> int:
        """Count tier1 and tier2 sources"""
        count = 0
        for evidence in evidence_list:
            url = evidence.get("url", "")
            if self._is_tier1(url) or self._is_tier2(url):
                count += 1
        return count


def create_guard(sources_config: Dict[str, Any]) -> EvidenceGuard:
    """Factory function to create EvidenceGuard"""
    return EvidenceGuard(sources_config)

