import json
import os
from typing import List, Dict, Any
import google.generativeai as genai

# Initialize client - expects GEMINI_API_KEY in environment
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

JUDGMENT_PROMPT = """
You are acting as a Consistency Judge for a novel.
Your goal is to determine if a specific claim from a hypothetical backstory contradicts the established narrative.

CLAIM from Backstory:
"{claim}"

ESTABLISHED NARRATIVE EVIDENCE (Retrieved from novel):
{evidence_text}

CHARACTER CONSTRAINTS (Known facts about character):
{constraints_text}

TASK:
1. Analyze if the CLAIM explicitly conflicts with the EVIDENCE or CONSTRAINTS.
2. Consider:
   - Direct factual contradictions (e.g. Claim says "born in 1880", Evidence says "born in 1890")
   - Character trait violations (e.g. Claim says "hated violence", Constraints say "war hero, loved battle")
   - Timeline impossibilities (e.g. Claim says "died in Paris", Evidence has them alive in London later)
   - Causal breaks (e.g. Claim implies X caused Y, but Evidence shows Z caused Y)

3. If consistent, output prediction 1. If contradictory, output prediction 0.
4. Provide a confidence score (0.0 - 1.0).
5. Provide a rationale explaining the judgment.

Return JSON:
{{
  "prediction": 1 or 0,
  "confidence": 0.95,
  "rationale": "The claim states... however evidence shows..."
}}
"""

def judge_consistency(
    claim: Dict,
    evidence: List[Dict],
    constraints: Dict,
    model: str = "gemini-2.0-flash"
) -> Dict:
    """
    Judge if a claim is consistent with evidence and constraints.
    """
    
    # Format evidence
    evidence_text = ""
    for i, ev in enumerate(evidence[:3]): # Top 3 pieces
        evidence_text += f"Evidence {i+1} (Sim: {ev.get('similarity',0):.2f}): {ev['passage']}\n\n"
        
    # Format constraints (relevant ones only? or all summary)
    # Ideally filtering relevant constraints is better, but passing full profile is okay for now if not huge
    constraints_text = json.dumps(constraints.get("canonical_constraints", {}), indent=2)
    
    prompt = JUDGMENT_PROMPT.format(
        claim=claim["claim"],
        evidence_text=evidence_text,
        constraints_text=constraints_text[:2000] # Truncate if too long
    )
    
    try:
        model_instance = genai.GenerativeModel(model)
        response = model_instance.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        
        result = json.loads(response.text)
        return result
        
    except Exception as e:
        print(f"Judgment failed: {e}")
        return {"prediction": 0, "confidence": 0.0, "rationale": "Error in judgment execution"}

def aggregate_scores(judgments: List[Dict]) -> Dict:
    """
    Aggregate individual claim judgments into a final consistency score.
    
    Policy:
    - If ANY major claim is definitely contradictory (pred=0, high conf), the whole backstory is contradictory.
    - Otherwise consistent.
    """
    
    contradictions = [j for j in judgments if j["prediction"] == 0 and j["confidence"] > 0.7]
    
    if contradictions:
        # Sort by confidence
        best_contradiction = max(contradictions, key=lambda x: x["confidence"])
        return {
            "prediction": 0,
            "confidence": best_contradiction["confidence"],
            "rationale": f"Contradiction found: {best_contradiction['rationale']}"
        }
    
    # If no strong contradictions
    return {
        "prediction": 1,
        "confidence": 0.8, # Baseline confidence for consistency
        "rationale": "No direct contradictions found with established narrative."
    }
