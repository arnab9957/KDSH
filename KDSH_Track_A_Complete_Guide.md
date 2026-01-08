# KDSH 2026 Track A: Complete Implementation Guide
## Narrative Consistency Reasoning with NLP & Generative AI

---

## Table of Contents

1. Problem Understanding & Core Concepts
2. System Architecture Overview
3. Stage 1: Narrative Parsing & Constraint Extraction (Detailed)
4. Stage 2: Backstory Decomposition
5. Stage 3: Evidence Retrieval with Pathway
6. Stage 4: Consistency Judgment & Scoring
7. Long-Context Handling Strategies
8. Code Organization & Project Structure
9. Implementation Timeline (8 Days)
10. Testing & Validation Pipeline
11. Submission Checklist
12. Appendix: Code Skeletons & Utilities

---

# 1. Problem Understanding & Core Concepts

## 1.1 The Challenge (From Problem Statement)

**Input:**
- A complete long-form narrative (novel, 100k+ words, no truncation)
- A hypothetical backstory for one central character
- The backstory is newly written and deliberately plausible

**Output:**
- Binary classification: 1 = Consistent, 0 = Contradictory
- Optional: Evidence rationale explaining the decision

**Core Insight:**
Large Language Models struggle with **global consistency over long narratives**. They perform well on local text understanding (summarization, Q&A) but fail at tracking how events, states, and constraints accumulate over time.

In long narratives:
- Earlier events restrict what can plausibly happen later
- Characters change, but consistently
- Causal pathways are reinforced or ruled out
- Correct reasoning requires tracking constraint evolution

**What Models Often Get Wrong:**
- Confuse correlation with causation
- Treat surface-level plausibility as logical compatibility
- Produce locally coherent but globally inconsistent explanations

## 1.2 Key Evaluation Dimensions (Track A)

Your solution will be judged on:

1. **Accuracy & Robustness** – Correct classification on test set
2. **Novelty** – Thoughtful NLP/GenAI methods beyond basic RAG pipelines
3. **Long-Context Handling** – Effective chunking, retrieval, consistency preservation

**Critical:** Track A emphasizes **reasoning quality and robustness**, not just raw accuracy.

## 1.3 Track A Requirements

- **Must use Pathway meaningfully:**
  - Data ingestion from Google Drive
  - Vector store / document indexing
  - Retrieval pipeline
  - Serving as orchestration layer

- **Beyond Pathway, everything is flexible:**
  - Transformer LLMs or agentic pipelines
  - Classical NLP + symbolic reasoning
  - Hybrid symbolic-neural approaches
  - Custom classifiers or heuristics

---

# 2. System Architecture Overview

## 2.1 High-Level Pipeline

```
┌──────────────────────────────────────────────────────────────────┐
│ INPUT: Novel (100k+ words) + Hypothetical Backstory             │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 1: NARRATIVE PARSING & CONSTRAINT EXTRACTION              │
│ - Segment narrative into chapters/scenes                         │
│ - Extract traits, beliefs, motivations, events, world rules      │
│ - Build timeline of character state evolution                    │
│ Output: constraint_graph.json                                    │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 2: BACKSTORY DECOMPOSITION                                │
│ - Parse hypothetical backstory                                   │
│ - Extract atomic claims (events, traits, beliefs)                │
│ Output: list of atomic_claims                                    │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 3: EVIDENCE RETRIEVAL (PATHWAY + VECTOR STORE)            │
│ - Query Pathway vector store for each backstory claim            │
│ - Retrieve top-k relevant narrative passages                     │
│ - Rerank by relevance and entity overlap                         │
│ Output: evidence_per_claim                                       │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 4: CONSISTENCY JUDGMENT & SCORING                          │
│ - Multi-signal aggregation:                                      │
│   * Direct contradiction detection                               │
│   * Causal plausibility check                                    │
│   * Global coherence analysis                                    │
│   * Exception handling                                           │
│ - Weighted score → binary prediction                             │
│ Output: prediction (0 or 1) + confidence + rationale             │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│ OUTPUT: CSV with (story_id, prediction, rationale)               │
└──────────────────────────────────────────────────────────────────┘
```

## 2.2 Key Design Principles

1. **Modularity:** Each stage is independent, can be tested and improved separately
2. **Explainability:** Clear signal flow enables evidence rationale generation
3. **Scalability:** Pathway handles large narratives; custom logic avoids context overflow
4. **Novelty:** Custom scoring (not blind LLM judgment) differentiates from basic RAG

---

# 3. Stage 1: Narrative Parsing & Constraint Extraction

## 3.1 Objectives

For each story and its central character, extract a **constraint graph** that represents:
- What the character is like (stable traits)
- What changes about them (character arc)
- What happens to them (key events)
- How the world works (rules and norms)

This graph is what you'll compare against the backstory to check consistency.

## 3.2 Step 3.2.1: Preprocessing & Segmentation

**Goal:** Break the 100k+ word novel into semantically coherent chunks.

**Why not random chunking?**
- Random token splits break narrative coherence
- LLM may miss connections across arbitrary boundaries
- Makes retrieval less reliable

**Implementation:**

```python
import re
from typing import List, Dict

def segment_narrative(narrative_text: str, target_chunk_size: int = 1500) -> List[Dict]:
    """
    Segment narrative by chapters first, then by paragraphs within chapters.
    
    Args:
        narrative_text: Full novel text
        target_chunk_size: Target number of tokens per chunk
    
    Returns:
        List of {"segment_id", "chapter", "text", "tokens"}
    """
    
    # Step 1: Detect and split by chapters
    chapter_pattern = r'(?:^|\n)\s*(?:Chapter|CHAPTER|Chap\.?|CHAP\.?)\s*[0-9IVXivx]+'
    chapter_splits = re.split(chapter_pattern, narrative_text, flags=re.MULTILINE)
    
    chapters = []
    for i, chapter_text in enumerate(chapter_splits[1:]):  # Skip text before first chapter
        chapters.append({"chapter_id": i, "text": chapter_text})
    
    # Step 2: Within each chapter, split by paragraphs and build chunks
    segments = []
    seg_id = 0
    
    for ch_idx, chapter in enumerate(chapters):
        paragraphs = chapter["text"].split("\n\n")
        current_chunk = []
        current_token_count = 0
        
        for para in paragraphs:
            tokens = para.split()  # Simple tokenization
            
            if current_token_count + len(tokens) > target_chunk_size and current_chunk:
                # Flush current chunk
                chunk_text = "\n\n".join(current_chunk)
                segments.append({
                    "segment_id": seg_id,
                    "chapter": ch_idx,
                    "text": chunk_text,
                    "tokens": current_token_count
                })
                seg_id += 1
                current_chunk = [para]
                current_token_count = len(tokens)
            else:
                current_chunk.append(para)
                current_token_count += len(tokens)
        
        # Flush remaining
        if current_chunk:
            chunk_text = "\n\n".join(current_chunk)
            segments.append({
                "segment_id": seg_id,
                "chapter": ch_idx,
                "text": chunk_text,
                "tokens": current_token_count
            })
            seg_id += 1
    
    return segments
```

**Result:** A list of ~50–100 segments per novel (depending on length), each ~1500 tokens.

## 3.3 Step 3.3.2: Character-Centric Filtering

**Goal:** Mark which segments are relevant to the central character (to avoid processing irrelevant scenes).

```python
def mark_character_relevant_segments(segments: List[Dict], character_names: List[str]) -> List[Dict]:
    """
    Mark segments that mention the character.
    
    Args:
        segments: List of narrative segments
        character_names: List of names/aliases for the central character
    
    Returns:
        Same segments with 'relevant_to_character' boolean added
    """
    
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
```

## 3.4 Step 3.4.3: Fact & Constraint Extraction per Segment

**Goal:** Use an LLM to extract structured facts from each relevant segment.

**LLM Prompt (Claude/GPT-4):**

```python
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

{
  "traits": [
    {"description": "...", "evidence": "...", "certainty": 0.8},
    ...
  ],
  "beliefs": [...],
  "motivations": [...],
  "events": [...],
  "world_rules": [...]
}
"""

def extract_segment_facts(
    segment: Dict,
    character_names: List[str],
    llm_client,  # OpenAI, Claude, or other
    model: str = "gpt-4"
) -> Dict:
    """
    Extract facts from a segment using LLM.
    
    Args:
        segment: One narrative segment
        character_names: Character name(s)
        llm_client: LLM API client
        model: Model name
    
    Returns:
        {"traits": [...], "beliefs": [...], ...}
    """
    
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(
        segment_text=segment["text"],
        character_names=", ".join(character_names)
    )
    
    response = llm_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},  # Claude/GPT-4 structured output
        temperature=0.3  # Lower temperature for consistency
    )
    
    result_text = response.choices[0].message.content
    facts = json.loads(result_text)
    facts["segment_id"] = segment["segment_id"]
    
    return facts
```

## 3.5 Step 3.5.4: Normalize & Cluster Constraints

Once you have facts from all segments, normalize and deduplicate.

**Issue:** You'll see "hates violence", "can't stand fighting", "pacifist" all representing the same trait.

**Solution:** Cluster similar descriptions and create canonical constraints.

```python
import json
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
import numpy as np

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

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
    
    embeddings = embedding_model.encode(descriptions)
    
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=1.0 - threshold,  # Convert similarity to distance
        affinity='cosine',
        linkage='average'
    ).fit(embeddings)
    
    clusters = {}
    for idx, label in enumerate(clustering.labels_):
        clusters.setdefault(label, []).append(descriptions[idx])
    
    return clusters

def compute_support_strength(fact_entries: List[Dict]) -> float:
    """
    Compute how strongly supported a constraint is.
    
    Args:
        fact_entries: List of {"certainty": float, "segment_id": int, ...}
    
    Returns:
        Support strength in [0.0, 1.0]
    """
    
    avg_certainty = np.mean([f["certainty"] for f in fact_entries])
    
    # Bonus for spread across narrative
    unique_segments = len(set(f["segment_id"] for f in fact_entries))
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
            for fact in facts.get(category, []):
                all_descriptions[category].append(fact["description"])
                fact_mapping[category].append(fact)
    
    # Cluster each category
    for category in canonical.keys():
        descriptions = all_descriptions[category]
        
        if not descriptions:
            continue
        
        clusters = cluster_and_canonicalize(descriptions)
        
        for cluster_id, cluster_descs in clusters.items():
            # Find canonical name (longest or most frequent)
            canonical_name = max(cluster_descs, key=len)
            
            # Gather all facts in this cluster
            cluster_facts = []
            for desc in cluster_descs:
                idx = all_descriptions[category].index(desc)
                cluster_facts.append(fact_mapping[category][idx])
            
            # Compute support
            support = compute_support_strength(cluster_facts)
            
            canonical[category].append({
                "name": canonical_name,
                "variants": list(set(cluster_descs)),
                "support_strength": support,
                "evidence_ids": [f["segment_id"] for f in cluster_facts],
                "avg_certainty": np.mean([f["certainty"] for f in cluster_facts])
            })
    
    return canonical
```

## 3.6 Step 3.6.5: Timeline & Evolution Tracking

Track how the character's state evolves across the narrative.

```python
import copy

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
        
        Args:
            segment_facts: Extracted facts from LLM
            segment_id: Segment ID (in chronological order)
        """
        
        # Process traits
        for trait_fact in segment_facts.get("traits", []):
            trait_name = trait_fact["description"]
            certainty = trait_fact["certainty"]
            
            prior_certainty = self.current_state["traits"].get(trait_name, 0.0)
            
            # If contradiction detected
            if prior_certainty > 0.5 and certainty < 0.3:
                self.contradictions.append({
                    "type": "trait_change",
                    "trait": trait_name,
                    "prior": prior_certainty,
                    "current": certainty,
                    "segment_id": segment_id
                })
            
            # Update state (take max to be conservative)
            self.current_state["traits"][trait_name] = max(prior_certainty, certainty)
        
        # Similar for beliefs and motivations...
        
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
    
    def get_state_at_segment(self, segment_id: int) -> Dict:
        """Retrieve character state at a specific point in narrative."""
        for snapshot in self.state_over_time:
            if snapshot["segment_id"] >= segment_id:
                return snapshot["state"]
        return self.current_state
    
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
            "contradictions_count": len(self.contradictions),
            "primary_motivation": final_state["motivations"]
        }
```

## 3.7 Step 3.7.6: Save Constraint Graph

Store all extracted information for later stages.

```python
import json
from pathlib import Path

def save_constraint_graph(
    character_name: str,
    canonical_constraints: Dict,
    timeline: Dict,
    segments: List[Dict],
    story_id: str,
    output_dir: Path = Path("data/processed")
) -> Path:
    """
    Save constraint graph to JSON.
    """
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    graph = {
        "story_id": story_id,
        "character_name": character_name,
        "canonical_constraints": canonical_constraints,
        "timeline": timeline,
        "segment_metadata": [
            {"id": seg["segment_id"], "chapter": seg["chapter"], "tokens": seg["tokens"]}
            for seg in segments
        ]
    }
    
    output_path = output_dir / f"constraints_story_{story_id}.json"
    output_path.write_text(json.dumps(graph, ensure_ascii=False, indent=2))
    
    return output_path
```

## 3.8 Stage 1 Summary

**Input:** Novel text + character name(s)  
**Output:** Constraint graph (JSON file)

**What you've built:**
- Semantic segmentation that preserves narrative coherence
- Character-relevant filtering to focus computation
- LLM-powered fact extraction with confidence scores
- Constraint clustering and canonicalization
- Timeline tracking for character evolution

**Cost:** ~50–100 LLM calls per novel (one per segment). Budget accordingly.

---

# 4. Stage 2: Backstory Decomposition

## 4.1 Objective

Break the hypothetical backstory into **atomic claims** that can be checked independently against the narrative.

**Why?**
- Atomic claims are easier to verify (each vs. explicit narrative evidence)
- Causal chains can be checked step-by-step
- Easier to generate evidence rationales

## 4.2 Implementation

```python
def decompose_backstory(backstory_text: str, llm_client) -> List[Dict]:
    """
    Break backstory into atomic claims.
    
    Args:
        backstory_text: Full hypothetical backstory paragraph(s)
        llm_client: LLM API client
    
    Returns:
        List of {"claim": "...", "type": "event|trait|belief|motivation", "dependencies": [...]}
    """
    
    prompt = f"""
    Given this hypothetical backstory, break it into atomic claims.
    Each claim should be one independent fact or causal link.
    
    BACKSTORY:
    \"{backstory_text}\"
    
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
    Dependencies: list of claim IDs this claim depends on
    """
    
    response = llm_client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.3
    )
    
    claims = json.loads(response.choices[0].message.content)
    
    return claims
```

**Output:** List of 5–15 atomic claims per backstory.

---

# 5. Stage 3: Evidence Retrieval with Pathway

## 5.1 Architecture: Pathway + Vector Store

This is where you satisfy the Track A requirement of using Pathway meaningfully.

```python
import pathway as pw
from pathway.xpacks.llm import vector_store as vs

def build_narrative_vector_store(narrative_text: str, story_id: str):
    """
    Use Pathway to ingest narrative and build searchable vector store.
    
    Args:
        narrative_text: Full novel
        story_id: Story identifier
    
    Returns:
        Pathway vector store ready for querying
    """
    
    # Step 1: Segment narrative (reuse from Stage 1)
    segments = segment_narrative(narrative_text)
    
    # Step 2: Create Pathway table from segments
    docs = pw.debug.table_from_iterable([
        {
            "text": seg["text"],
            "segment_id": seg["segment_id"],
            "chapter": seg["chapter"]
        }
        for seg in segments
    ])
    
    # Step 3: Create vector store
    # (Pathway handles embedding via sentence-transformers or OpenAI)
    vector_store = vs.VectorStoreServer(
        docs=docs,
        embedder="sentence-transformers",  # or "openai:text-embedding-3-small"
        vector_index_type="cosine",
        documents_column="text"
    )
    
    return vector_store, docs
```

## 5.2 Retrieve Evidence for Each Claim

```python
def retrieve_evidence_for_claim(
    claim: str,
    vector_store: vs.VectorStoreServer,
    k: int = 5
) -> List[Dict]:
    """
    Retrieve top-k relevant passages for a backstory claim.
    
    Args:
        claim: Atomic claim from backstory
        vector_store: Pathway vector store
        k: Number of results to retrieve
    
    Returns:
        List of (passage, similarity_score, segment_id) tuples
    """
    
    # Query the vector store
    results = vector_store.search(query=claim, k=k)
    
    evidence = []
    for result in results:
        evidence.append({
            "passage": result["text"],
            "segment_id": result["segment_id"],
            "similarity": result["similarity"],
            "chapter": result["chapter"]
        })
    
    return evidence
```

## 5.3 Reranking Strategy

Dense retrieval may return semantically similar but logically irrelevant passages.

```python
def rerank_evidence(claim: str, passages: List[Dict], llm_client) -> List[Dict]:
    """
    Rerank retrieved passages by relevance to claim using LLM.
    
    Args:
        claim: Backstory claim
        passages: Retrieved passages from vector store
        llm_client: LLM API
    
    Returns:
        Reranked passages
    """
    
    # Score 1: Direct relevance via LLM
    prompt = f"""
    For each passage, is it relevant to evaluating this backstory claim?
    
    CLAIM: {claim}
    
    PASSAGES:
    """
    
    for i, p in enumerate(passages):
        prompt += f"\n{i+1}. {p['passage'][:200]}..."
    
    prompt += """
    
    Return JSON with scores 0.0-1.0 for each passage indicating relevance.
    {"scores": [0.8, 0.3, 0.9, ...]}
    """
    
    response = llm_client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.3
    )
    
    llm_scores = json.loads(response.choices[0].message.content)["scores"]
    
    # Combine signals
    for i, (passage, llm_score) in enumerate(zip(passages, llm_scores)):
        semantic_score = passage["similarity"]
        combined_score = 0.5 * semantic_score + 0.5 * llm_score
        passage["reranked_score"] = combined_score
    
    # Sort by combined score
    passages = sorted(passages, key=lambda p: p["reranked_score"], reverse=True)
    
    return passages[:3]  # Keep top-3
```

---

# 6. Stage 4: Consistency Judgment & Scoring

## 6.1 Multi-Signal Aggregation

Instead of asking one monolithic "is it consistent?" question, decompose into signals.

```python
def consistency_score(
    backstory_claims: List[Dict],
    constraint_graph: Dict,
    evidence_per_claim: Dict[str, List[Dict]],
    llm_client
) -> Tuple[int, float, str]:
    """
    Multi-signal consistency judgment.
    
    Args:
        backstory_claims: Atomic claims from Stage 2
        constraint_graph: Constraint graph from Stage 1
        evidence_per_claim: Retrieved evidence for each claim
        llm_client: LLM for reasoning
    
    Returns:
        (prediction, confidence, rationale)
        prediction: 1 (consistent) or 0 (contradictory)
        confidence: 0.0-1.0
        rationale: Short explanation
    """
    
    signals = []
    rationale_parts = []
    
    # SIGNAL 1: Direct Contradiction Detection
    contradiction_count = 0
    for claim in backstory_claims:
        evidence = evidence_per_claim.get(claim["claim"], [])
        
        if contradicts_constraint(claim, constraint_graph, evidence):
            contradiction_count += 1
    
    direct_contradiction_score = 1.0 - (contradiction_count / max(len(backstory_claims), 1))
    signals.append(direct_contradiction_score)
    rationale_parts.append(f"Direct contradiction score: {direct_contradiction_score:.2f}")
    
    # SIGNAL 2: Causal Plausibility
    causal_scores = []
    for claim in backstory_claims:
        if claim["type"] in ["event", "trait", "motivation"]:
            evidence = evidence_per_claim.get(claim["claim"], [])
            plausibility = judge_causal_plausibility(claim, evidence, constraint_graph, llm_client)
            causal_scores.append(plausibility)
    
    causal_signal = np.mean(causal_scores) if causal_scores else 0.5
    signals.append(causal_signal)
    rationale_parts.append(f"Causal plausibility: {causal_signal:.2f}")
    
    # SIGNAL 3: Global Coherence
    narrative_tension = analyze_narrative_tension(constraint_graph)
    backstory_tension = analyze_backstory_tension(backstory_claims)
    coherence_signal = coherence_similarity(narrative_tension, backstory_tension)
    signals.append(coherence_signal)
    rationale_parts.append(f"Global coherence: {coherence_signal:.2f}")
    
    # SIGNAL 4: Exception Handling
    unexplained_exceptions = count_unexplained_exceptions(backstory_claims, constraint_graph)
    exception_score = 1.0 - (unexplained_exceptions / max(len(backstory_claims), 1))
    signals.append(exception_score)
    rationale_parts.append(f"Exception coverage: {exception_score:.2f}")
    
    # Weighted aggregation
    weights = [0.35, 0.30, 0.20, 0.15]
    final_score = sum(w * s for w, s in zip(weights, signals))
    
    # Threshold for binary decision
    prediction = 1 if final_score > 0.5 else 0
    
    rationale = "; ".join(rationale_parts)
    
    return prediction, final_score, rationale
```

## 6.2 Helper Functions

```python
def contradicts_constraint(claim: Dict, constraint_graph: Dict, evidence: List[Dict]) -> bool:
    """
    Check if a backstory claim directly contradicts known constraints.
    """
    
    claim_text = claim["claim"].lower()
    
    # Check against canonical constraints
    for trait in constraint_graph.get("canonical_constraints", {}).get("traits", []):
        if trait["support_strength"] > 0.7:
            # If backstory claims opposite trait, it's a contradiction
            if is_opposite(claim_text, trait["name"]):
                # Check if evidence supports this contradiction
                if len(evidence) > 0:  # We have narrative evidence
                    return True
    
    return False

def judge_causal_plausibility(claim: Dict, evidence: List[Dict], constraint_graph: Dict, llm_client) -> float:
    """
    Use LLM to judge whether this claim causally explains observed behavior.
    """
    
    prompt = f"""
    Does this hypothetical backstory event causally explain the character's observed behavior
    in the narrative?
    
    CLAIM: {claim["claim"]}
    
    CHARACTER TRAITS (from narrative):
    {json.dumps(constraint_graph["canonical_constraints"]["traits"][:3], indent=2)}
    
    OBSERVED EVENTS (from narrative):
    {json.dumps(constraint_graph["canonical_constraints"]["events"][:3], indent=2)}
    
    Return JSON: {{"plausibility": 0.0-1.0, "reasoning": "..."}}
    """
    
    response = llm_client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.3
    )
    
    result = json.loads(response.choices[0].message.content)
    return result.get("plausibility", 0.5)

def analyze_narrative_tension(constraint_graph: Dict) -> Dict:
    """
    Extract tension/conflict patterns from narrative.
    """
    
    tensions = {
        "internal": [],  # Character conflicts
        "external": [],  # World vs character
        "relational": []  # With other characters
    }
    
    # Analyze from constraints and events
    # This is a simplified version; real implementation would be more sophisticated
    
    return tensions

def analyze_backstory_tension(backstory_claims: List[Dict]) -> Dict:
    """
    Extract tension patterns from backstory.
    """
    
    tensions = {"internal": [], "external": [], "relational": []}
    
    # Similar analysis as above but on backstory
    
    return tensions

def coherence_similarity(narrative_tension: Dict, backstory_tension: Dict) -> float:
    """
    Compare narrative and backstory tension profiles.
    """
    
    # Simplified: just check if both have similar levels of internal conflict
    narrative_internal_count = len(narrative_tension["internal"])
    backstory_internal_count = len(backstory_tension["internal"])
    
    if narrative_internal_count > 0:
        return min(backstory_internal_count / narrative_internal_count, 1.0)
    else:
        return 0.5
```

---

# 7. Long-Context Handling Strategies

## 7.1 Why Long-Context is Hard

- 100k+ word novels ≈ 20k–30k tokens
- Most LLMs have context limits (even extended context windows)
- Simply chunking loses global constraints
- Dense retrieval alone may miss subtle causal connections

## 7.2 Hierarchical Retrieval

Instead of flat passage retrieval, use multi-level indexing.

```python
def hierarchical_retrieve(claim: str, constraint_graph: Dict, vector_store, k: int = 5) -> List[Dict]:
    """
    Multi-level retrieval: broad chapters → specific scenes.
    """
    
    # Level 1: Find most relevant chapters
    chapter_summaries = []
    for seg_meta in constraint_graph["segment_metadata"]:
        chapter_summaries.append({
            "chapter": seg_meta["chapter"],
            "summary": generate_chapter_summary(seg_meta["id"], constraint_graph)
        })
    
    top_chapters = retrieve_top_chapters(claim, chapter_summaries, k=3)
    
    # Level 2: Within top chapters, find specific scenes
    all_evidence = []
    for chapter_id in top_chapters:
        chapter_segments = [seg for seg in constraint_graph["segment_metadata"] if seg["chapter"] == chapter_id]
        
        # Get passages for this chapter
        chapter_passages = vector_store.search(
            query=claim,
            k=2,
            filters={"chapter": chapter_id}
        )
        
        all_evidence.extend(chapter_passages)
    
    return all_evidence[:k]
```

## 7.3 State Tracking Across Long Documents

Maintain running knowledge of what's been established so far.

```python
class LongContextStateTracker:
    """
    Track established facts across the entire narrative to prevent contradictions
    from being missed.
    """
    
    def __init__(self):
        self.established_facts = {}
        self.contradictions_found = []
    
    def add_constraint(self, category: str, name: str, support: float):
        """Record a constraint with its support level."""
        key = f"{category}:{name}"
        self.established_facts[key] = support
    
    def check_backstory_claim(self, claim: str, claim_type: str) -> float:
        """
        Check if claim contradicts established facts.
        
        Returns: compatibility score 0.0-1.0
        """
        
        compatibility = 1.0
        
        # Simple keyword matching against established facts
        claim_lower = claim.lower()
        
        for (category, name), support in self.established_facts.items():
            if support > 0.6:  # Only check high-confidence facts
                if is_opposite_phrase(claim_lower, name.lower()):
                    contradiction_strength = min(support, 1.0)
                    compatibility -= contradiction_strength * 0.5
        
        return max(compatibility, 0.0)
```

---

# 8. Code Organization & Project Structure

```
kdsh-track-a/
├── README.md
├── requirements.txt
├── config.yaml
├── .gitignore
│
├── data/
│   ├── raw/
│   │   ├── train/
│   │   │   ├── story_001.txt
│   │   │   ├── story_002.txt
│   │   │   └── ...
│   │   └── backstories.csv
│   └── processed/
│       ├── constraints_story_001.json
│       ├── constraints_story_002.json
│       └── ...
│
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration loader
│   ├── data_loader.py         # Load stories, backstories from Drive/local
│   │
│   ├── stage1/
│   │   ├── __init__.py
│   │   ├── segmentation.py    # Narrative chunking
│   │   ├── extraction.py      # LLM fact extraction
│   │   ├── normalization.py   # Constraint clustering
│   │   ├── timeline.py        # State tracking
│   │   └── pipeline.py        # Orchestration
│   │
│   ├── stage2/
│   │   ├── __init__.py
│   │   └── decomposition.py   # Backstory decomposition
│   │
│   ├── stage3/
│   │   ├── __init__.py
│   │   ├── pathway_ingest.py  # Pathway + Drive
│   │   ├── vector_store.py    # Vector indexing
│   │   ├── retrieval.py       # Evidence retrieval
│   │   └── reranking.py       # Result reranking
│   │
│   ├── stage4/
│   │   ├── __init__.py
│   │   ├── signals.py         # Multi-signal scoring
│   │   └── judgment.py        # Final consistency decision
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── embedding.py       # Embedding utilities
│   │   ├── llm.py             # LLM API wrappers
│   │   ├── db.py              # Data storage helpers
│   │   └── metrics.py         # Evaluation metrics
│   │
│   └── main.py                # Entry point
│
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory data analysis
│   ├── 02_stage1_debug.ipynb  # Debug Stage 1 on one story
│   └── 03_evaluation.ipynb    # Validation & analysis
│
├── tests/
│   ├── test_stage1.py
│   ├── test_stage2.py
│   ├── test_stage3.py
│   └── test_stage4.py
│
├── results/
│   ├── results.csv            # Submission file
│   ├── detailed_rationale.json
│   └── evaluation_metrics.txt
│
└── credentials/
    └── gdrive_service.json    # Google API credentials (git-ignored)
```

---

# 9. Implementation Timeline (8 Days)

## Day 1: Setup & Data Exploration
- [ ] Clone repo structure
- [ ] Download sample stories from Drive (1–2 stories)
- [ ] Inspect dataset format (novel .txt, backstory format)
- [ ] Confirm story_id mapping
- **Deliverable:** List of story files + confirmed data schema

## Day 2: Stage 1 – Segmentation & Filtering
- [ ] Implement `segmentation.py` (smart chunking by chapters)
- [ ] Implement character mention filtering
- [ ] Test on one story, print 10 sample segments
- **Deliverable:** Verified segment list for one story

## Day 3: Stage 1 – LLM-Powered Extraction
- [ ] Set up LLM client (OpenAI or Claude)
- [ ] Implement `extraction.py` (fact extraction prompt + parsing)
- [ ] Run on 3–5 segments of one story
- [ ] Check output quality (do extracted traits make sense?)
- **Deliverable:** Sample extracted facts in JSON

## Day 4: Stage 1 – Normalization & Timeline
- [ ] Implement `normalization.py` (clustering, canonicalization)
- [ ] Implement `timeline.py` (state tracking)
- [ ] Run full Stage 1 pipeline on one story
- [ ] Save `constraints_story_001.json`
- **Deliverable:** Complete constraint graph for one story

## Day 5: Stage 2–3 – Backstory & Retrieval
- [ ] Implement Stage 2 (backstory decomposition)
- [ ] Set up Pathway + Drive connector (basic template)
- [ ] Implement Stage 3 retrieval (vector store queries)
- [ ] Test on one story + one backstory
- **Deliverable:** Retrieved evidence for 1–2 backstory claims

## Day 6: Stage 4 – Consistency Judgment
- [ ] Implement multi-signal scoring
- [ ] Implement consistency judgment logic
- [ ] Test on one story (manual verification)
- [ ] Tune weights based on test cases
- **Deliverable:** Predicted label + confidence for one story

## Day 7: Full Pipeline + Testing
- [ ] Wire all stages together in `main.py`
- [ ] Run end-to-end on all available train stories
- [ ] Validate reproducibility (same seed → same results)
- [ ] Generate evaluation metrics
- **Deliverable:** `results.csv` with all predictions + rationale

## Day 8: Finalization & Submission
- [ ] Code cleanup and documentation
- [ ] Write report (approach, results, limitations)
- [ ] Create reproducibility script (`run.py`)
- [ ] Package into `<TEAMNAME>_KDSH_2026.zip`
- **Deliverable:** Submission-ready ZIP file

---

# 10. Testing & Validation Pipeline

## 10.1 Unit Tests

```python
# tests/test_stage1.py

import pytest
from src.stage1.segmentation import segment_narrative

def test_segmentation_preserves_text():
    """Ensure no text is lost during segmentation."""
    original = "Chapter 1\nSome text.\n\nMore text."
    segments = segment_narrative(original)
    reconstructed = "\n".join([seg["text"] for seg in segments])
    assert len(reconstructed) >= len(original.strip())

def test_segmentation_finds_chapters():
    """Check that chapters are detected."""
    text = "Chapter 1\nText.\n\nChapter 2\nMore text."
    segments = segment_narrative(text)
    chapters = set(seg["chapter"] for seg in segments)
    assert len(chapters) >= 2
```

## 10.2 Integration Tests

```python
# tests/test_full_pipeline.py

def test_stage1_to_stage4():
    """Full end-to-end test on one story."""
    
    # Load test story
    story_text = load_test_story("sample_story.txt")
    backstory = load_test_backstory("sample_backstory.txt")
    
    # Run full pipeline
    prediction, confidence, rationale = full_pipeline(story_text, backstory)
    
    # Check outputs
    assert prediction in [0, 1]
    assert 0 <= confidence <= 1
    assert len(rationale) > 0
```

## 10.3 Validation Metrics

```python
def evaluate_predictions(predictions, ground_truth):
    """Compute evaluation metrics."""
    
    accuracy = np.mean(predictions == ground_truth)
    
    tn = np.sum((predictions == 0) & (ground_truth == 0))
    tp = np.sum((predictions == 1) & (ground_truth == 1))
    fp = np.sum((predictions == 1) & (ground_truth == 0))
    fn = np.sum((predictions == 0) & (ground_truth == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn
    }
```

## 10.4 Ablation Study (For Report)

Demonstrate contribution of each component:

```python
def ablation_study(stories, ground_truth):
    """Run system with/without each signal."""
    
    experiments = [
        ("Full system", [True, True, True, True]),
        ("No causal reasoning", [False, True, True, True]),
        ("No state tracking", [True, False, True, True]),
        ("No hierarchical retrieval", [True, True, False, True]),
        ("No reranking", [True, True, True, False]),
    ]
    
    for name, config in experiments:
        predictions = []
        for story_id, story_text, backstory in stories:
            pred = consistency_judgment(
                story_text, backstory,
                use_causal=config[0],
                use_state_tracking=config[1],
                use_hierarchical=config[2],
                use_reranking=config[3]
            )
            predictions.append(pred)
        
        metrics = evaluate_predictions(predictions, ground_truth)
        print(f"{name}: Accuracy={metrics['accuracy']:.3f}, F1={metrics['f1']:.3f}")
```

---

# 11. Submission Checklist

Before submitting your ZIP file:

**Code:**
- [ ] All code runs without errors in clean environment
- [ ] No hardcoded paths (use config files)
- [ ] No API keys in code (use environment variables)
- [ ] Requirements.txt is complete and tested
- [ ] README.md has clear setup + run instructions

**Results:**
- [ ] `results.csv` has correct format: story_id, prediction, rationale
- [ ] One row per test example
- [ ] Predictions are binary (0 or 1)
- [ ] Rationale is concise but informative

**Report:**
- [ ] Max 10 pages (excluding appendix)
- [ ] Covers: approach, long-context handling, causal reasoning, limitations
- [ ] Includes results and ablation study
- [ ] Cites Track A evaluation criteria

**Reproducibility:**
- [ ] Provided script runs end-to-end
- [ ] Random seeds set
- [ ] No manual steps required
- [ ] Code matches submitted predictions

**Pathway Integration:**
- [ ] Meaningfully uses Pathway in at least one pipeline component
- [ ] Document how Pathway was used in report
- [ ] Justified why Pathway choice adds value

**ZIP File:**
- [ ] Named `<TEAMNAME>_KDSH_2026.zip`
- [ ] Contains: code/, report.pdf, results.csv, README.md
- [ ] Extracted cleanly without issues

---

# 12. Appendix: Code Skeletons

## 12.1 Config File (config.yaml)

```yaml
# Paths
data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  results_dir: "results"

# LLM Configuration
llm:
  provider: "openai"  # or "anthropic"
  model: "gpt-4"
  temperature: 0.3
  max_tokens: 2000

# Stage 1 Parameters
stage1:
  segment_size: 1500  # tokens
  character_extraction: true
  use_clustering: true
  clustering_threshold: 0.75

# Stage 3 (Retrieval)
stage3:
  retrieval_k: 5
  reranking_k: 3
  use_hierarchical: true
  embedding_model: "all-MiniLM-L6-v2"

# Stage 4 (Judgment)
stage4:
  signal_weights:
    direct_contradiction: 0.35
    causal_plausibility: 0.30
    global_coherence: 0.20
    exception_handling: 0.15
  threshold: 0.5

# Pathway Configuration
pathway:
  gdrive_enabled: true
  service_account_path: "credentials/gdrive_service.json"
  vector_store_type: "cosine"
```

## 12.2 Main Entry Point (main.py)

```python
import os
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from src.config import load_config
from src.data_loader import load_stories, load_backstories
from src.stage1.pipeline import run_stage1
from src.stage2.decomposition import run_stage2
from src.stage3.pipeline import run_stage3
from src.stage4.judgment import run_stage4

def main():
    # Load configuration
    config = load_config("config.yaml")
    
    # Set random seeds for reproducibility
    import random
    import numpy as np
    import torch
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Load data
    stories = load_stories(Path(config["data"]["raw_dir"]))
    backstories = load_backstories(Path(config["data"]["raw_dir"]) / "backstories.csv")
    
    results = []
    
    for story_id, story_text in tqdm(stories.items(), desc="Processing stories"):
        backstory = backstories[story_id]
        
        # Stage 1: Extract constraints
        constraint_graph = run_stage1(story_text, backstory, config)
        
        # Stage 2: Decompose backstory
        backstory_claims = run_stage2(backstory, config)
        
        # Stage 3: Retrieve evidence
        evidence_per_claim = run_stage3(backstory_claims, constraint_graph, config)
        
        # Stage 4: Consistency judgment
        prediction, confidence, rationale = run_stage4(
            backstory_claims, constraint_graph, evidence_per_claim, config
        )
        
        results.append({
            "story_id": story_id,
            "prediction": prediction,
            "rationale": rationale
        })
    
    # Save results
    df = pd.DataFrame(results)
    output_path = Path(config["data"]["results_dir"]) / "results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Predictions saved to {output_path}")

if __name__ == "__main__":
    main()
```

## 12.3 Utility: LLM Wrapper (utils/llm.py)

```python
import os
import json
from typing import Dict, Any

class LLMClient:
    def __init__(self, provider: str = "openai", model: str = "gpt-4"):
        self.provider = provider
        self.model = model
        
        if provider == "openai":
            import openai
            self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    
    def extract_json(self, prompt: str, model: str = None, temperature: float = 0.3) -> Dict:
        """Call LLM with JSON response format."""
        model = model or self.model
        
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=temperature
            )
            result = json.loads(response.choices[0].message.content)
        else:  # anthropic
            response = self.client.messages.create(
                model=model,
                max_tokens=2048,
                messages=[{"role": "user", "content": prompt}]
            )
            result = json.loads(response.content[0].text)
        
        return result
    
    def call(self, prompt: str, model: str = None, temperature: float = 0.3) -> str:
        """Generic LLM call."""
        model = model or self.model
        
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature
            )
            return response.choices[0].message.content
        else:  # anthropic
            response = self.client.messages.create(
                model=model,
                max_tokens=2048,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
```

---

## Conclusion

This document provides a complete roadmap for implementing Track A of the Kharagpur Data Science Hackathon 2026. Follow the stages sequentially, test at each level, and focus on **reasoning quality over brute-force approaches**.

Key success factors:
1. **Constraint extraction**: Accurate foundation determines everything downstream
2. **Long-context handling**: Hierarchical retrieval + state tracking prevent hallucinations
3. **Multi-signal scoring**: Robust consistency judgment beats single-signal classifiers
4. **Pathway integration**: Meaningful use of framework demonstrates engineering maturity

Good luck with your hackathon! 🚀

---

*Version 1.0 | January 2026*
*For KDSH 2026 Track A: Narrative Consistency Reasoning*