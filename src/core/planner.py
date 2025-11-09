"""Planner: Extract verifiable claims from input text"""

import json
from typing import List, Dict, Any, Optional
from langchain_openai import AzureChatOpenAI

from src.config.prompts import get_planner_prompt


class ClaimPlanner:
    """Extracts verifiable claims and plans search strategy"""
    
    def __init__(self, llm: AzureChatOpenAI):
        self.llm = llm
    
    def extract_claims(
        self,
        input_text: str,
        thread_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Extract verifiable claims from input text
        
        Args:
            input_text: News article or text to fact-check
        
        Returns:
            List of claims with metadata for verification
        """
        prompt = get_planner_prompt(input_text)
        llm = self.llm.with_config(metadata={"thread_id": thread_id}) if thread_id else self.llm
        
        try:
            response = llm.invoke(prompt)
            
            # Parse JSON response
            content = response.content.strip()
            
            # Handle code blocks if LLM wraps JSON
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1])
            
            claims = json.loads(content)
            
            # Validate claims structure
            if not isinstance(claims, list):
                return []
            
            # Filter out empty or invalid claims
            valid_claims = []
            for claim in claims:
                if self._validate_claim(claim):
                    valid_claims.append(claim)
            
            return valid_claims
            
        except json.JSONDecodeError as e:
            print(f"Error parsing claims JSON: {e}")
            print(f"Response content: {response.content}")
            return []
        except Exception as e:
            print(f"Error extracting claims: {e}")
            return []
    
    def _validate_claim(self, claim: Dict[str, Any]) -> bool:
        """Validate claim structure"""
        required_fields = ["claim", "key_elements", "source_type"]
        
        if not all(field in claim for field in required_fields):
            return False
        
        if not claim["claim"] or not isinstance(claim["claim"], str):
            return False
        
        if not isinstance(claim["key_elements"], dict):
            return False
        
        return True
    
    def prioritize_claims(self, claims: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Prioritize claims by importance and verifiability
        
        Factors:
        - Claims with specific values/numbers are higher priority
        - Claims with official sources are higher priority
        - Claims with time information are higher priority
        """
        scored_claims = []
        
        for claim in claims:
            score = 0
            elements = claim.get("key_elements", {})
            
            # Has specific numeric value
            if elements.get("value"):
                score += 3
            
            # Has time information
            if elements.get("time"):
                score += 2
            
            # Has clear subject
            if elements.get("subject"):
                score += 1
            
            # Official or financial claims are high priority
            source_type = claim.get("source_type", "")
            if source_type in ["official", "financial"]:
                score += 2
            
            scored_claims.append((score, claim))
        
        # Sort by score descending
        scored_claims.sort(key=lambda x: x[0], reverse=True)
        
        return [claim for score, claim in scored_claims]


def create_planner(llm: AzureChatOpenAI) -> ClaimPlanner:
    """Factory function to create ClaimPlanner"""
    return ClaimPlanner(llm)

