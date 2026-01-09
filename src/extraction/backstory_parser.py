import json
import os
from typing import List, Dict
import google.generativeai as genai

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
    Analyze the following hypothetical backstory and break it down into atomic, verifiable claims.
    
    BACKSTORY:
    \"\"\"{backstory_text}\"\"\"
    
    ### INSTRUCTIONS
    Perform a **Chain of Thought** analysis before outputting the final JSON:
    
    1. **Identify Key Entities**: Who is involved? What are the key objects/locations?
    2. **Temporal Order**: Arrange events in chronological order.
    3. **Causal Logic**: Identify "X happened BECAUSE Y" relationships.
    4. **Decomposition**: Split complex sentences into single facts (Atomic Claims).
    
    ### OUTPUT FORMAT
    Return ONLY a JSON object containing the claims.
    
    [
      {{
        "claim": "Text of atomic fact",
        "type": "event|trait|belief|motivation|causal_link",
        "certainty": 0.0-1.0,
        "reasoning": "Brief explanation of why this is a distinct claim"
      }}
    ]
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
