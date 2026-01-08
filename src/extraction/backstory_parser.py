import json
import os
from typing import List, Dict
import google.generativeai as genai

# Initialize client - expects GEMINI_API_KEY in environment
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)


def decompose_backstory(backstory_text: str, model: str = "gemini-2.0-flash") -> List[Dict]:
    """
    Break backstory into atomic claims.
    
    Args:
        backstory_text: Full hypothetical backstory paragraph(s)
        model: LLM model
    
    Returns:
        List of {"claim": "...", "type": "event|trait|belief|motivation", "dependencies": [...]}
    """
    
    prompt = f"""
    Given this hypothetical backstory, break it into atomic claims.
    Each claim should be one independent fact or causal link.
    
    BACKSTORY:
    \"\"\"{backstory_text}\"\"\"
    
    Extract atomic claims as JSON list:
    [
      {{
        "claim": "Character grew up in poverty",
        "type": "event",
        "certainty": 0.9,
        "causal_links": []
      }},
      {{
        "claim": "Poverty caused obsession with wealth",
        "type": "causal_link",
        "certainty": 0.7,
        "causal_links": ["grew_up_in_poverty"]
      }}
    ]
    
    Types: event, trait, belief, motivation, causal_link
    Dependencies: list of claim IDs (strings) this claim depends on. 
    Use the 'claim' text itself or a short id if you generate one, but exact text matching is better for now.
    """
    
    try:
        model_instance = genai.GenerativeModel(model)
        response = model_instance.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.3
            )
        )
        
        content = response.text
        result = json.loads(content)
        
        # Handle if response is wrapper {"claims": [...]} or just list
        if isinstance(result, list):
            return result
        elif "claims" in result:
            return result["claims"]
        else:
             # Try to find list in values
             for val in result.values():
                 if isinstance(val, list):
                     return val
             return []

    except Exception as e:
        print(f"Error decomposing backstory: {e}")
        return []
