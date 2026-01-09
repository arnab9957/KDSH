import json
import os
from typing import List, Dict, Any
import google.generativeai as genai


api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

JUDGMENT_PROMPT = """
You are an expert Narrative Consistency Judge.
Your task is to rigorously verify if a new BACKSTORY CLAIM logically fits within an ESTABLISHED NARRATIVE.

CLAIM: "{claim}"

Available Information:
1. **Evidence from Narrative**: 
{evidence_text}

2. **Character Constraints**:
{constraints_text}

---

### INSTRUCTIONS

Perform a **Chain of Verification** before giving your final verdict. You must check the following dimensions explicitly:

**Step 1: Timeline Verification**
- Extract dates/ages from the CLAIM.
- Extract dates/ages from the EVIDENCE.
- *Check*: Are there chronological contradictions? (e.g., Claim says died in 1815, Evidence shows activity in 1820).

**Step 2: Causal Consistency**
- Analyze the cause-and-effect stated in the CLAIM.
- *Check*: Do specific events in the EVIDENCE contradict this causality? (e.g., Claim says X caused Y, Evidence proves Z caused Y).

**Step 3: Character & Fact Consistency**
- Check names, relationships, and traits.
- *Check*: Does the CLAIM contradict known biological or biographical facts? (e.g., Wrong parentage, wrong place of birth).

**Step 4: Surface vs. Deep Check**
- Ignore "vague plausibility". Look for **hard evidence** that makes the claim IMPOSSIBLE.
- If the claim provides specific details (dates, names) that are NOT in the evidence, but also NOT contradicted, it is "Consistent".
- Contradiction requires mutually exclusive facts.

**Step 5: Final Verdict**
- Prediction: 1 (Consistent) or 0 (Contradictory).
- Confidence: 0.0 to 1.0.
- Rationale: Summarize the SPECIFIC contradiction if one exists.

---

### OUTPUT FORMAT (JSON ONLY)
{{
  "step_by_step_analysis": {{
     "timeline_check": "...",
     "causal_check": "...",
     "fact_check": "..."
  }},
  "prediction": 0 or 1,
  "confidence": 0.0-1.0,
  "rationale": "Clear explanation of the contradiction or confirmation of consistency."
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
