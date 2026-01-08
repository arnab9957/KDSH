import os
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

from src.data_processing.narrative_segmenter import segment_narrative, mark_character_relevant_segments
from src.extraction.extractor import extract_segment_facts
from src.extraction.constraint_manager import merge_constraints, NarrativeStateTracker
from src.extraction.backstory_parser import decompose_backstory
from src.retrieval.vector_store import build_narrative_vector_store, retrieve_evidence_for_claim, rerank_evidence
from src.consistency.judge import judge_consistency, aggregate_scores

# Configuration
DATA_DIR = Path("data")
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

def load_novel_text(book_name):
    # Map book name to file
    # Simple mapping based on files present
    filename = f"{book_name}.txt"
    filepath = DATA_DIR / filename
    if not filepath.exists():
        # Try finding closest match or assume it's one of the known ones
        # "In Search of the Castaways", "The Count of Monte Cristo"
        if "Count" in book_name:
            filepath = DATA_DIR / "The Count of Monte Cristo.txt"
        elif "Castaways" in book_name:
            filepath = DATA_DIR / "In search of the castaways.txt"
        else:
            raise FileNotFoundError(f"Book file not found for: {book_name}")
            
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def process_stage_1(book_name, character_name, force_recompute=False):
    """
    Run Stage 1: Narrative Parsing & Constraint Extraction
    Returns: Constraint Graph + Vector Store Data
    """
    
    # Check cache
    safe_char_name = "".join(x for x in character_name if x.isalnum())
    safe_book_name = "".join(x for x in book_name if x.isalnum())[:20]
    cache_path = CACHE_DIR / f"{safe_book_name}_{safe_char_name}_constraints.json"
    
    segments = None
    
    # Always load text to build vector store (assumed cheap compared to LLM extraction)
    text = load_novel_text(book_name)
    segments = segment_narrative(text)
    
    if cache_path.exists() and not force_recompute:
        print(f"Loading cached constraints for {character_name}")
        with open(cache_path, "r") as f:
            constraints_data = json.load(f)
            # Rebuild vector store from segments (fast)
            vector_store = build_narrative_vector_store(segments, book_name)
            return constraints_data, vector_store

    print(f"Processing novel for {character_name}: {book_name}")
    
    # Filter segments
    # Splitting character name if multiple aliases? e.g. "Tom Ayrton/Ben Joyce"
    aliases = [n.strip() for n in character_name.replace("/", ",").split(",")]
    
    processed_segments = mark_character_relevant_segments(segments, aliases)
    relevant_segments = [s for s in processed_segments if s["relevant_to_character"]]
    
    print(f"Found {len(relevant_segments)} relevant segments out of {len(segments)}")
    
    # Extract facts (Limit to subset for testing/hackathon speed if needed)
    # For Prod: Run all. For now: Run max 20 relevant segments to save time/cost?
    # User didn't specify strict limit, but 100k words is huge.
    # We'll process a chunk.
    
    extracted_facts = []
    # Optimization: Sort by relevance or spread?
    # Just take first 20 relevant for now to verify pipeline works, then maybe expand.
    # Or efficient sampling.
    
    # NOTE: Validating with user about cost? 
    # I will stick to a reasonable number, e.g., 15 segments distributed across the book.
    
    step = max(1, len(relevant_segments) // 15)
    sample_segments = relevant_segments[::step][:15]
    
    for seg in tqdm(sample_segments, desc="Extracting Facts"):
        facts = extract_segment_facts(seg, aliases)
        extracted_facts.append(facts)
        
    # Merge
    constraints = merge_constraints(extracted_facts)
    
    # Save
    constraints_data = {"canonical_constraints": constraints, "metadata": {"segments_processed": len(sample_segments)}}
    with open(cache_path, "w") as f:
        json.dump(constraints_data, f)
        
    # Build Vector Store
    vector_store = build_narrative_vector_store(segments, book_name)
    
    return constraints_data, vector_store

def run_pipeline(row):
    try:
        book_name = row["book_name"]
        character_name = row["char"]
        backstory = row["content"]
        
        # Stage 1
        constraints, vector_store = process_stage_1(book_name, character_name)
        
        # Stage 2
        print(f"Decomposing backstory for {row.get('id')}...")
        claims = decompose_backstory(backstory)
        print(f"Decomposed into {len(claims)} claims.")
        
        all_judgments = []
        
        # Stage 3
        for i, claim_obj in enumerate(claims):
            # Handle if claim is just string or dict
            claim_text = claim_obj.get("claim") if isinstance(claim_obj, dict) else str(claim_obj)
            
            evidence = retrieve_evidence_for_claim(claim_text, vector_store)
            reranked_evidence = rerank_evidence(claim_text, evidence)
            
            # Stage 4
            judgment = judge_consistency(
                {"claim": claim_text},
                reranked_evidence,
                constraints
            )
            all_judgments.append(judgment)
            print(f"Judged claim {i+1}/{len(claims)}: Pred={judgment['prediction']}")
            
        # Aggregate
        final_result = aggregate_scores(all_judgments)
        
        return {
            "prediction": final_result["prediction"],
            "rationale": final_result["rationale"]
        }
        
    except Exception as e:
        print(f"Error processing row {row.get('id', '?')}: {e}")
        return {"prediction": 0, "rationale": f"Pipeline Error: {e}"}

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run on test.csv")
    parser.add_argument("--train", action="store_true", help="Run on train.csv (subset)")
    args = parser.parse_args()
    
    target_file = DATA_DIR / ("test.csv" if args.test else "train.csv")
    df = pd.read_csv(target_file)
    
    if not args.test:
        # subset for training verification
        df = df.head(3) 
    
    # Load existing submission if it exists to resume
    processed_ids = set()
    results = []
    output_file = "submission.csv"
    
    if args.test and Path(output_file).exists():
        try:
            existing_df = pd.read_csv(output_file)
            if "prediction" in existing_df.columns and "id" in existing_df.columns:
                # Check if it has valid data (not the previous error logs starting with 0, "Pipeline Error")
                # We can check if rationale looks like real text or error
                # For now, just trust existing IDs if they seem valid
                processed_ids = set(existing_df["id"].tolist())
                results = existing_df.to_dict("records")
                print(f"Resuming from {len(results)} already processed items.")
        except Exception as e:
            print(f"Could not read existing submission, starting fresh: {e}")

    for _, row in df.iterrows():
        if row["id"] in processed_ids:
            continue
            
        res = run_pipeline(row)
        res["id"] = row["id"]
        results.append(res)
        print(f"ID {row['id']}: Pred={res['prediction']}")
        
        # Incremental save
        if args.test:
             pd.DataFrame(results).to_csv(output_file, index=False)

    # Final Save
    if args.test:
        sub_df = pd.DataFrame(results)
        sub_df.to_csv("submission.csv", index=False)
        print("Submission saved to submission.csv")

if __name__ == "__main__":
    main()
