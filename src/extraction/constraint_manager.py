import numpy as np
import os
import json
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
import copy
import google.generativeai as genai

# ... (rest of imports setup is fine, just wanted to add json)



# Setup LLM
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

# Initialize embedding model (global to avoid reloading)
# In production, this might be loaded in a singleton or passed around
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def canonicalize_cluster_llm(descriptions: List[str], model_name: str = "gemini-2.0-flash") -> str:
    """
    Use LLM to find the single best canonical representation of a cluster of facts.
    """
    if not descriptions:
        return ""
    if len(descriptions) == 1:
        return descriptions[0]
        
    # Heuristic fallback if list is huge to avoid context limit?
    # For now, assume cluster < 50 items.
    
    unique_descs = list(set(descriptions))
    if len(unique_descs) == 1:
        return unique_descs[0]

    prompt = f"""
    You are merging similar facts about a character into a single canonical statement.
    
    FACTS:
    {json.dumps(unique_descs, indent=2)}
    
    TASK:
    Create ONE concise, accurate sentence that captures the common core of these facts.
    Preserve specific details (dates, names) if they are consistent.
    If they contradict, note the conflict or choose the most specific one.
    
    Canonical Statement:
    """
    
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        # Fallback to longest
        return max(unique_descs, key=len)

def cluster_and_canonicalize(descriptions: List[str], threshold: float = 0.75) -> Dict[int, List[str]]:
    """
    Cluster similar descriptions together.
    
    Args:
        descriptions: List of trait/belief/etc descriptions
        threshold: Similarity threshold for clustering
    
    Returns:
        {cluster_id: [descriptions in cluster]}
    """
    
    if len(descriptions) == 0:
        return {}
    
    # If only 1 item, no clustering needed
    if len(descriptions) == 1:
        return {0: descriptions}
    
    embeddings = embedding_model.encode(descriptions)
    
    # Agglomerative Clustering with cosine distance
    # distance = 1 - similarity
    # We want similarity < threshold to be separate clusters
    # So distance_threshold = 1 - threshold
    
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=1.0 - threshold,
        metric='cosine',
        linkage='average'
    ).fit(embeddings)
    
    clusters = {}
    for idx, label in enumerate(clustering.labels_):
        clusters.setdefault(int(label), []).append(descriptions[idx])
    
    return clusters

def compute_support_strength(fact_entries: List[Dict]) -> float:
    """
    Compute how strongly supported a constraint is.
    
    Args:
        fact_entries: List of {"certainty": float, "segment_id": int, ...}
    
    Returns:
        Support strength in [0.0, 1.0]
    """
    if not fact_entries:
        return 0.0

    avg_certainty = np.mean([f.get("certainty", 0.5) for f in fact_entries])
    
    # Bonus for spread across narrative
    unique_segments = len(set(f.get("segment_id", -1) for f in fact_entries))
    # Cap coverage bonus. If it appears in 5+ segments, max bonus.
    coverage_bonus = min(unique_segments / 5.0, 1.0)
    
    return 0.6 * avg_certainty + 0.4 * coverage_bonus

def merge_constraints(facts_per_segment: List[Dict]) -> Dict:
    """
    Merge per-segment facts into canonical constraints.
    
    Args:
        facts_per_segment: List of segment extraction results
    
    Returns:
        {
          "traits": [{"name": "...", "variants": [...], "support": 0.8, "evidence_ids": [...]}],
          "beliefs": [...],
          ...
        }
    """
    
    canonical = {
        "traits": [],
        "beliefs": [],
        "motivations": [],
        "events": [],
        "world_rules": []
    }
    
    # Collect all descriptions per category
    all_descriptions = {cat: [] for cat in canonical.keys()}
    fact_mapping = {cat: [] for cat in canonical.keys()}  # Track which fact belongs where
    
    for facts in facts_per_segment:
        for category in canonical.keys():
            if category not in facts:
                continue
            for fact in facts[category]:
                desc = fact.get("description", "")
                if desc:
                    all_descriptions[category].append(desc)
                    fact_mapping[category].append(fact)
    
    # Cluster each category
    for category in canonical.keys():
        descriptions = all_descriptions[category]
        
        if not descriptions:
            continue
        
        clusters = cluster_and_canonicalize(descriptions)
        
        for cluster_id, cluster_descs in clusters.items():
            # Find canonical name using LLM
            canonical_name = canonicalize_cluster_llm(cluster_descs)
            
            # Gather all facts in this cluster
            cluster_facts = []
            
            current_cluster_indices = []
            for i, desc in enumerate(all_descriptions[category]):
                if desc in cluster_descs:
                    # Caution: if multiple identical descriptions exist, this logic is tricky if rely on value
                    # Improve: use indexing from clustering directly
                    pass
            
            # Better approach: 
            # clustering.labels_ corresponds strictly to all_descriptions indices
            
            pass 
        
        # Re-implementation of the loop using labels correctly
        # We need to re-run clustering or just extract labels from the function if we modify it?
        # The function `cluster_and_canonicalize` returns {label: [descs]}. 
        # It doesn't give us original indices easily unless we change it.
        # Let's rebuild the cluster map manually using the helper for clarity, 
        # OR we can just do it inline here.
        
        embeddings = embedding_model.encode(descriptions)
        if len(descriptions) > 1:
             clustering_instance = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=1.0 - 0.75, # 0.25
                metric='cosine',
                linkage='average'
            ).fit(embeddings)
             labels = clustering_instance.labels_
        else:
             labels = [0]

        # Group by label
        cluster_map = {} # label -> list of indices
        for idx, label in enumerate(labels):
            cluster_map.setdefault(label, []).append(idx)
            
        for label, indices in cluster_map.items():
            cluster_descs = [descriptions[i] for i in indices]
            cluster_facts_obj = [fact_mapping[category][i] for i in indices]
            
            canonical_name = max(cluster_descs, key=len)
            support = compute_support_strength(cluster_facts_obj)
            
            canonical[category].append({
                "name": canonical_name,
                "variants": list(set(cluster_descs)),
                "support_strength": support,
                "evidence_ids": [f.get("segment_id") for f in cluster_facts_obj],
                "avg_certainty": np.mean([f.get("certainty", 0.5) for f in cluster_facts_obj])
            })
            
    return canonical

class NarrativeStateTracker:
    """
    Maintain character state evolving chronologically through the narrative.
    """
    
    def __init__(self):
        self.state_over_time = []  # List of (segment_id, state_snapshot)
        self.current_state = {
            "traits": {},           # {trait_name: certainty}
            "beliefs": {},
            "motivations": {},
            "events": []            # Chronological list
        }
        self.contradictions = []    # Detected state changes/conflicts
    
    def update_with_segment(self, segment_facts: Dict, segment_id: int):
        """
        Update state with facts from a new segment.
        """
        
        # Process traits
        for trait_fact in segment_facts.get("traits", []):
            trait_name = trait_fact["description"]
            certainty = trait_fact["certainty"]
            
            prior_certainty = self.current_state["traits"].get(trait_name, 0.0)
            
            # If contradiction detected (high prior certainty vs low new certainty or conflict?)
            # This logic is simplistic; real contradiction needs semantic negation check.
            # Here we just flag sudden drops in certainty or significant changes if we could track negation.
            # The guide suggests: "If prior_certainty > 0.5 and certainty < 0.3" -> flag potential conflict
            
            if prior_certainty > 0.6 and certainty < 0.2:
                 self.contradictions.append({
                    "type": "trait_change",
                    "trait": trait_name,
                    "prior": prior_certainty,
                    "current": certainty,
                    "segment_id": segment_id
                })
            
            # Update state (accumulate max certainty found so far?)
            # Or moving average? Max is safe for "has validated this trait"
            self.current_state["traits"][trait_name] = max(prior_certainty, certainty)
            
        # Record events
        for event in segment_facts.get("events", []):
            self.current_state["events"].append({
                "description": event["description"],
                "segment_id": segment_id,
                "certainty": event["certainty"]
            })
        
        # Create snapshot
        self.state_over_time.append({
            "segment_id": segment_id,
            "state": copy.deepcopy(self.current_state),
            "contradictions_so_far": len(self.contradictions)
        })

    def summarize_character_arc(self) -> Dict:
        """High-level summary of character development."""
        if not self.state_over_time:
            return {}
        
        initial_state = self.state_over_time[0]["state"]
        final_state = self.state_over_time[-1]["state"]
        
        return {
            "initial_traits": initial_state["traits"],
            "final_traits": final_state["traits"],
            "key_events_count": len(final_state["events"]),
            "contradictions_count": len(self.contradictions)
        }
