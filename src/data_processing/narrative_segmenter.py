import re
from typing import List, Dict

def segment_narrative(narrative_text: str, target_chunk_size: int = 1500) -> List[Dict]:
    """
    Segment narrative by chapters first, then by paragraphs within chapters.
    
    Args:
        narrative_text: Full novel text
        target_chunk_size: Target number of tokens per chunk (approximate)
    
    Returns:
        List of {"segment_id", "chapter", "text", "tokens"}
    """
    
    # Step 1: Detect and split by chapters
    # Pattern looks for Chapter, CHAPTER, Chap., etc followed by numbers
    chapter_pattern = r'(?:^|\n)\s*(?:Chapter|CHAPTER|Chap\.?|CHAP\.?)\s*[0-9IVXivx]+'
    chapter_splits = re.split(chapter_pattern, narrative_text, flags=re.MULTILINE)
    
    chapters = []
    # If the first part is empty or prologue without "Chapter 1", handle it
    # We'll just treat everything before the first explicit chapter split as "Chapter 0" or prologue
    # if it has substantial content.
    
    # re.split includes the separators if captured, but here we didn't capture groups in the split pattern itself
    # except non-capturing groups. So we get [preamble, chapter1_content, chapter2_content...]
    
    current_chapter_idx = 0
    if chapter_splits[0].strip():
        chapters.append({"chapter_id": current_chapter_idx, "text": chapter_splits[0]})
        current_chapter_idx += 1
        
    for content in chapter_splits[1:]:
        if not content.strip():
            continue
        chapters.append({"chapter_id": current_chapter_idx, "text": content})
        current_chapter_idx += 1

    # Fallback: if no chapters found (short story or different format), treat as one chapter
    if not chapters and narrative_text.strip():
        chapters.append({"chapter_id": 0, "text": narrative_text})
    
    # Step 2: Within each chapter, split by paragraphs and build chunks
    segments = []
    seg_id = 0
    
    for ch in chapters:
        paragraphs = ch["text"].split("\n\n")
        current_chunk = []
        current_token_count = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
                
            # Approximate token count (words / 0.75 is a common rule of thumb, but just splitting by spaces is fine for now)
            tokens = para.split()
            token_len = len(tokens)
            
            if current_token_count + token_len > target_chunk_size and current_chunk:
                # Flush current chunk
                chunk_text = "\n\n".join(current_chunk)
                segments.append({
                    "segment_id": seg_id,
                    "chapter": ch["chapter_id"],
                    "text": chunk_text,
                    "tokens": current_token_count
                })
                seg_id += 1
                current_chunk = [para]
                current_token_count = token_len
            else:
                current_chunk.append(para)
                current_token_count += token_len
        
        # Flush remaining
        if current_chunk:
            chunk_text = "\n\n".join(current_chunk)
            segments.append({
                "segment_id": seg_id,
                "chapter": ch["chapter_id"],
                "text": chunk_text,
                "tokens": current_token_count
            })
            seg_id += 1
    
    return segments

def mark_character_relevant_segments(segments: List[Dict], character_names: List[str]) -> List[Dict]:
    """
    Mark segments that mention the character.
    
    Args:
        segments: List of narrative segments
        character_names: List of names/aliases for the central character
    
    Returns:
        Same segments with 'relevant_to_character' boolean added
    """
    if not character_names:
        # If no character names provided, assume all are relevant (or none? better all to be safe)
        for seg in segments:
            seg["relevant_to_character"] = True
        return segments

    for seg in segments:
        text_lower = seg["text"].lower()
        is_relevant = False
        
        # Check if any character name appears
        for name in character_names:
            if name.lower() in text_lower:
                is_relevant = True
                break
        
        seg["relevant_to_character"] = is_relevant
    
    return segments
