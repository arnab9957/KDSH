import json
import os
from typing import List, Dict, Any
import google.generativeai as genai

# Initialize client - expects GEMINI_API_KEY in environment
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    # Fallback or warning - though user was told to set it.
    pass
genai.configure(api_key=api_key)

EXTRACTION_PROMPT_TEMPLATE = """
You are analyzing a novel to extract facts about a central character.

NOVEL SEGMENT:
\"\"\"{segment_text}\"\"\"

CHARACTER NAME(S): {character_names}

For this character, extract and structure the following:

1. **TRAITS**: Stable characteristics or adjectives (e.g., "patient", "reckless", "intelligent").
   For each trait, provide:
   - The trait name
   - A direct quote or evidence from the text
   - Certainty (0.0-1.0): how clearly this is expressed

2. **BELIEFS**: What the character thinks about themselves, others, or the world.
   For each belief:
   - The belief statement
   - Evidence quote
   - Certainty

3. **MOTIVATIONS**: Goals, desires, ambitions, or fears driving the character.
   For each:
   - The motivation
   - Evidence
   - Certainty

4. **EVENTS**: Concrete actions, decisions, or experiences involving the character.
   For each:
   - Event description
   - Outcome or consequence
   - Evidence quote
   - Certainty

5. **WORLD_RULES**: Rules, constraints, or norms about how this world works (magic, society, technology, etc.).
   For each:
   - Rule description
   - Relevance to character
   - Certainty

Return as JSON with keys: traits, beliefs, motivations, events, world_rules.
Each entry should be a list of objects with fields: description, evidence, certainty.

{{
  "traits": [
    {{"description": "...", "evidence": "...", "certainty": 0.8}},
    ...
  ],
  "beliefs": [...],
  "motivations": [...],
  "events": [...],
  "world_rules": [...]
}}
"""

def extract_segment_facts(
    segment: Dict,
    character_names: List[str],
    model: str = "gemini-2.0-flash"
) -> Dict:
    """
    Extract facts from a segment using LLM.
    
    Args:
        segment: One narrative segment
        character_names: Character name(s)
        model: Model name
    
    Returns:
        {"traits": [...], "beliefs": [...], ...}
    """
    
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(
        segment_text=segment["text"],
        character_names=", ".join(character_names)
    )
    
    try:
        model_instance = genai.GenerativeModel(model)
        response = model_instance.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.3
            )
        )
        
        result_text = response.text
        facts = json.loads(result_text)
        facts["segment_id"] = segment["segment_id"]
        return facts
    except Exception as e:
        print(f"Error extracting facts for segment {segment['segment_id']}: {e}")
        return {
            "traits": [],
            "beliefs": [],
            "motivations": [],
            "events": [],
            "world_rules": [],
            "segment_id": segment["segment_id"],
            "error": str(e)
        }
