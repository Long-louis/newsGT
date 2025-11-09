"""Enhanced multi-step search strategy for fact checking"""

import json
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from langchain_openai import AzureChatOpenAI

from src.config.settings import get_settings
from src.config.prompts import get_searcher_prompt, get_citation_extractor_prompt
from src.tools.exa_search import ExaSearchTool
from src.tools.web_fetch import WebFetchTool
from src.core.domain_selector import DomainSelector


class SearchTrace:
    """Record of search process for debugging and transparency"""
    
    def __init__(self):
        self.steps: List[Dict[str, Any]] = []
    
    def add_step(self, step_name: str, query: str, results: Any, metadata: Dict = None):
        """Add a search step to the trace"""
        step = {
            "step": step_name,
            "query": query,
            "timestamp": datetime.now().isoformat(),
            "results_count": len(results) if isinstance(results, list) else 0,
            "metadata": metadata or {}
        }
        self.steps.append(step)
    
    def get_summary(self) -> str:
        """Get human-readable summary of search process"""
        summary = f"Search completed in {len(self.steps)} steps:\n"
        for step in self.steps:
            summary += f"- {step['step']}: {step['results_count']} results\n"
        return summary


class EnhancedSearcher:
    """Multi-step search strategy for finding original and credible sources"""
    
    def __init__(self, llm: AzureChatOpenAI, sources_config: Dict[str, Any]):
        self.llm = llm
        self.sources_config = sources_config
        self.exa_tool = ExaSearchTool()
        self.fetch_tool = WebFetchTool()
        self.trace = SearchTrace()
        
        # Initialize DomainSelector for intelligent domain selection
        self.domain_selector = DomainSelector(llm, sources_config)
        
        # Extract all whitelist domains (supports both old string format and new dict format)
        self.all_whitelist_domains = []
        for tier_config in sources_config.values():
            domains = tier_config.get("domains", [])
            for domain in domains:
                if isinstance(domain, dict):
                    self.all_whitelist_domains.append(domain.get("url", ""))
                elif isinstance(domain, str):
                    self.all_whitelist_domains.append(domain)
        
        # High-priority tier domains (supports both formats)
        self.official_domains = []
        official_config = sources_config.get("official", {}).get("domains", [])
        for domain in official_config:
            if isinstance(domain, dict):
                self.official_domains.append(domain.get("url", ""))
            elif isinstance(domain, str):
                self.official_domains.append(domain)
        
        self.news_wire_domains = []
        news_wire_config = sources_config.get("news_wire", {}).get("domains", [])
        for domain in news_wire_config:
            if isinstance(domain, dict):
                self.news_wire_domains.append(domain.get("url", ""))
            elif isinstance(domain, str):
                self.news_wire_domains.append(domain)
    
    def search(
        self,
        claim: str,
        key_elements: Dict[str, str],
        depth: str = "standard",
        thread_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Execute multi-step search strategy
        
        Args:
            claim: The claim to verify
            key_elements: Extracted key elements (subject, action, value, time, location)
            depth: Search depth - "quick" (2 steps), "standard" (4 steps), "deep" (5 steps)
        
        Returns:
            Dictionary with all found evidence and search trace
        """
        self.trace = SearchTrace()  # Reset trace
        all_evidence = []
        
        # Determine number of steps based on depth
        max_steps = {
            "quick": 2,
            "standard": 4,
            "deep": 5
        }.get(depth, 4)
        
        # Step 1: Whitelist priority search
        evidence_step1 = self._step1_whitelist_search(claim, key_elements, thread_id)
        all_evidence.extend(evidence_step1)
        
        if max_steps >= 2:
            # Step 2: Timeline backtracking
            evidence_step2 = self._step2_timeline_backtrack(claim, evidence_step1, thread_id)
            all_evidence.extend(evidence_step2)
        
        # Check if we can stop early (found sufficient high-tier sources)
        if self._sufficient_evidence(all_evidence) and max_steps < 5:
            return {
                "evidence": all_evidence,
                "trace": self.trace,
                "early_stop": True
            }
        
        if max_steps >= 3:
            # Step 3: Official document search
            evidence_step3 = self._step3_official_search(claim, key_elements, all_evidence)
            all_evidence.extend(evidence_step3)
        
        if max_steps >= 4:
            # Step 4: Cross-validation search
            evidence_step4 = self._step4_cross_validation(claim, key_elements, thread_id)
            all_evidence.extend(evidence_step4)
        
        if max_steps >= 5:
            # Step 5: Reverse verification (debunking search)
            evidence_step5 = self._step5_reverse_verification(claim, key_elements, thread_id)
            all_evidence.extend(evidence_step5)
        
        return {
            "evidence": all_evidence,
            "trace": self.trace,
            "early_stop": False
        }
    
    def _step1_whitelist_search(
        self,
        claim: str,
        key_elements: Dict[str, str],
        thread_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Step 1: Search with whitelist domain filtering"""
        
        # Use claim sentence directly (already extracted as concise, verifiable sentence)
        # Exa supports natural language queries, so we can use the full claim
        query = claim
        
        # Determine time range - prioritize event_time, fallback to claim_time
        event_time = key_elements.get("event_time", "")
        claim_time = key_elements.get("claim_time", "")
        # Support legacy format with single "time" field
        legacy_time = key_elements.get("time", "")
        
        # Use event_time if available, otherwise claim_time, otherwise legacy time
        time_str = event_time or claim_time or legacy_time
        time_range = self._extract_time_range(time_str)
        
        # Use DomainSelector to intelligently select relevant domains
        selected_domains = self.domain_selector.select_domains(
            claim=claim,
            key_elements=key_elements,
            max_domains=50,
            thread_id=thread_id
        )
        
        # Search with selected domains
        try:
            result_text = self.exa_tool._run(
                query=query,
                num_results=10,
                include_domains=selected_domains,
                start_published_date=time_range.get("start"),
                end_published_date=time_range.get("end")
            )
            
            # Parse results
            evidence = self._parse_search_results(result_text, "step1_whitelist")
            self.trace.add_step(
                "Step 1: Whitelist Search",
                query,
                evidence,
                {"domains": f"{len(selected_domains)} selected domains", "time_range": time_range}
            )
            
            return evidence
            
        except Exception as e:
            self.trace.add_step("Step 1: Whitelist Search", query, [], {"error": str(e)})
            return []
    
    def _step2_timeline_backtrack(
        self,
        claim: str,
        previous_evidence: List[Dict[str, Any]],
        thread_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Step 2: Backtrack timeline and extract citation sources"""
        
        if not previous_evidence:
            return []
        
        # Sort by publication date, get earliest articles
        sorted_evidence = sorted(
            previous_evidence,
            key=lambda x: x.get("published_date", "9999"),
        )
        earliest_articles = sorted_evidence[:3]
        
        new_evidence = []
        
        for article in earliest_articles:
            # Fetch full content
            try:
                content = self.fetch_tool._run(article["url"], use_cache=True)
                
                # Extract citations using LLM
                citation_prompt = get_citation_extractor_prompt(content[:3000])
                llm = self.llm.with_config(metadata={"thread_id": thread_id}) if thread_id else self.llm
                response = llm.invoke(citation_prompt)
                
                # Parse citations
                try:
                    citations = json.loads(response.content)
                    
                    # Search for cited sources
                    for org in citations.get("organizations", [])[:3]:
                        # Search in tier1 domains for original statements
                        # Use natural language query combining organization and claim
                        org_results = self.exa_tool._run(
                            query=f"{org} {claim}",
                            num_results=5,
                            include_domains=self.official_domains
                        )
                        evidence = self._parse_search_results(org_results, "step2_citation")
                        new_evidence.extend(evidence)
                
                except json.JSONDecodeError:
                    pass
                    
            except Exception as e:
                continue
        
        self.trace.add_step(
            "Step 2: Timeline Backtrack",
            f"Analyzed {len(earliest_articles)} earliest articles",
            new_evidence,
            {"earliest_dates": [a.get("published_date") for a in earliest_articles]}
        )
        
        return new_evidence
    
    def _step3_official_search(
        self,
        claim: str,
        key_elements: Dict[str, str],
        previous_evidence: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Step 3: Search official documents and government sites"""
        
        # Use natural language query for official documents
        # Combine claim with "official statement" to target official sources
        query = f"{claim} official statement"
        
        try:
            result_text = self.exa_tool._run(
                query=query,
                num_results=5,
                include_domains=self.official_domains
            )
            
            evidence = self._parse_search_results(result_text, "step3_official")
            self.trace.add_step(
                "Step 3: Official Document Search",
                query,
                evidence,
                {"domains": "official_only"}
            )
            
            return evidence
            
        except Exception as e:
            self.trace.add_step("Step 3: Official Document Search", query, [], {"error": str(e)})
            return []
    
    def _step4_cross_validation(
        self,
        claim: str,
        key_elements: Dict[str, str],
        thread_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Step 4: Cross-validation with query variations"""
        
        # Generate natural language query variations for cross-validation
        variations = []
        
        # Primary variation: use the claim directly
        variations.append(claim)
        
        # Secondary variation: subject + value (if available)
        # This helps find sources that mention the key numbers/values
        if key_elements.get("subject") and key_elements.get("value"):
            variations.append(f"{key_elements['subject']} {key_elements['value']}")
        
        # Tertiary variation: subject + time (if available)
        # This helps find sources from the relevant time period
        event_time = key_elements.get("event_time", "")
        claim_time = key_elements.get("claim_time", "")
        legacy_time = key_elements.get("time", "")
        time_str = event_time or claim_time or legacy_time
        
        if key_elements.get("subject") and time_str:
            variations.append(f"{key_elements['subject']} {time_str}")
        
        # Use DomainSelector to intelligently select relevant domains
        selected_domains = self.domain_selector.select_domains(
            claim=claim,
            key_elements=key_elements,
            max_domains=50,
            thread_id=thread_id
        )
        
        all_evidence = []
        for variant_query in variations[:2]:  # Limit to 2 variations
            try:
                result_text = self.exa_tool._run(
                    query=variant_query,
                    num_results=5,
                    include_domains=selected_domains
                )
                evidence = self._parse_search_results(result_text, "step4_crossval")
                all_evidence.extend(evidence)
            except Exception:
                continue
        
        self.trace.add_step(
            "Step 4: Cross Validation",
            f"Tested {len(variations)} keyword variations",
            all_evidence,
            {"variations": variations}
        )
        
        return all_evidence
    
    def _step5_reverse_verification(
        self,
        claim: str,
        key_elements: Dict[str, str],
        thread_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Step 5: Search for debunking and corrections"""
        
        # Search queries for debunking
        debunk_queries = [
            f"{claim[:50]} 辟谣",
            f"{claim[:50]} 澄清",
            f"{claim[:50]} fact check",
            f"{claim[:50]} debunk",
        ]
        
        # Use DomainSelector to intelligently select relevant domains
        selected_domains = self.domain_selector.select_domains(
            claim=claim,
            key_elements=key_elements,
            max_domains=50,
            thread_id=thread_id
        )
        
        all_evidence = []
        for query in debunk_queries:
            try:
                result_text = self.exa_tool._run(
                    query=query,
                    num_results=3,
                    include_domains=selected_domains
                )
                evidence = self._parse_search_results(result_text, "step5_debunk")
                all_evidence.extend(evidence)
            except Exception:
                continue
        
        self.trace.add_step(
            "Step 5: Reverse Verification",
            "Searched for debunking/corrections",
            all_evidence,
            {"queries": debunk_queries}
        )
        
        return all_evidence
    
    def _extract_time_range(self, time_str: str) -> Dict[str, Optional[str]]:
        """Extract time range from time string"""
        if not time_str or time_str == "Unknown":
            # Default: last 90 days
            end_date = datetime.now()
            start_date = end_date - timedelta(days=90)
            return {
                "start": start_date.strftime("%Y-%m-%d"),
                "end": end_date.strftime("%Y-%m-%d")
            }
        
        # Try to parse the time string
        import dateparser
        parsed = dateparser.parse(time_str)
        if parsed:
            # Search window: 7 days before to 7 days after
            start_date = parsed - timedelta(days=7)
            end_date = parsed + timedelta(days=7)
            return {
                "start": start_date.strftime("%Y-%m-%d"),
                "end": end_date.strftime("%Y-%m-%d")
            }
        
        return {"start": None, "end": None}
    
    def _parse_search_results(self, result_text: str, source_step: str) -> List[Dict[str, Any]]:
        """Parse search results from tool output"""
        evidence = []
        
        # Simple parsing of the formatted output
        # In production, should use structured output from tools
        lines = result_text.split("\n")
        current_result = {}
        
        for line in lines:
            if line.startswith("[") and "]" in line:
                # New result
                if current_result:
                    current_result["source_step"] = source_step
                    evidence.append(current_result)
                current_result = {}
                # Extract title
                title = line.split("]", 1)[1].strip()
                current_result["title"] = title
            elif line.startswith("URL:"):
                current_result["url"] = line.replace("URL:", "").strip()
            elif line.startswith("Published:"):
                current_result["published_date"] = line.replace("Published:", "").strip()
            elif line.startswith("Author:"):
                current_result["author"] = line.replace("Author:", "").strip()
            elif line.startswith("Snippet:"):
                current_result["snippet"] = line.replace("Snippet:", "").strip()
        
        # Add last result
        if current_result:
            current_result["source_step"] = source_step
            evidence.append(current_result)
        
        return evidence
    
    def _sufficient_evidence(self, evidence: List[Dict[str, Any]]) -> bool:
        """Check if we have sufficient high-quality evidence to stop early"""
        
        # Count official and news_wire sources
        high_tier_count = 0
        official_count = 0
        
        for item in evidence:
            url = item.get("url", "")
            # Check domain tier
            for domain in self.official_domains:
                if domain in url:
                    official_count += 1
                    high_tier_count += 1
                    break
            else:
                for domain in self.news_wire_domains:
                    if domain in url:
                        high_tier_count += 1
                        break
        
        # Criteria: 1 official source OR 2+ official/news_wire sources
        return official_count >= 1 or high_tier_count >= 2


def create_searcher(llm: AzureChatOpenAI, sources_config: Dict[str, Any]) -> EnhancedSearcher:
    """Factory function to create EnhancedSearcher"""
    return EnhancedSearcher(llm, sources_config)

