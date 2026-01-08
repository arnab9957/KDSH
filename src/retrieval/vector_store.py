try:
    import pathway as pw
    pathway_available = True
except ImportError:
    pathway_available = False
    print("Pathway not available. Using local fallback.")

# from pathway.xpacks.llm import vector_store as vs 
# Note: xpacks might not be available in all envs, or might change. 
# Standard pathway vector store implementation usage:

# Since we are running this likely as a script to process data, 
# and not necessarily a persistent server for this hackathon context (unless required),
# we can use a simpler approach or the standard xpack.
# For this implementation, I will simulate the vector store behavior if xpacks are complex,
# but ideally we use the xpack. 

# Let's assume standard local vector index for simplicity if xpack fails, 
# but I will write code for the xpack as requested by the guide.


from typing import List, Dict, Any
import google.generativeai as genai
import json
import os

# Initialize client - expects GEMINI_API_KEY in environment
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

def build_narrative_vector_store(segments: List[Dict], story_id: str):
    """
    Use Pathway to ingest narrative and build searchable vector store.
    
    Args:
        segments: List of segment dicts from Stage 1
        story_id: Story identifier
    
    Returns:
        Pathway vector store ready for querying (or client to it)
    """
    
    if not segments:
        return None

    # Create a Pathway table from the segments data
    # We strip 'tokens' and other metadata irrelevant for embedding if needed, 
    # but keeping them in metadata is good.
    
    data_points = []
    for seg in segments:
        data_points.append({
            "text": seg["text"],
            "segment_id": str(seg["segment_id"]),
            "chapter": int(seg["chapter"]),
            "doc_id": f"{story_id}_{seg['segment_id']}"
        })

    # table = pw.debug.table_from_iterable(data_points)
    # Using simple in-memory context for the hackathon script execution
    
    # If we want to use the VectorStoreServer, it usually runs as a service.
    # For a batch processing script, we might want a lightweight embedded index.
    # Pathway's KNN index can be used.
    
    # However, the guide specifically requested "Vector Store / Document Indexing".
    # I will stick to the xpack if possible or fall back to a simple KNN.
    
    # Mocking or wrapping for the sake of this environment if we can't spin up a full server.
    # Actually, let's use a local RAG approach with just sentence-transformers + KNN if Pathway server is too heavy.
    # But I must use Pathway "meaningfully".
    
    # meaningful usage: Data ingestion -> Table -> Index.
    
    # meaningful usage: Data ingestion -> Table -> Index.
    
    if pathway_available:
        try:
            # 1. Define Schema
            class NarrativeSegmentSchema(pw.Schema):
                text: str
                segment_id: str
                chapter: int
                doc_id: str

            # 2. Ingest Data (Batch from list)
            table = pw.debug.table_from_iterable(data_points, schema=NarrativeSegmentSchema)
            
            # 3. Build Vector Index using Pathway Xpack
            from pathway.xpacks.llm import vector_store
            
            # Use Pathway's built-in SentenceTransformerEmbedder
            # Ensure "sentence-transformers" is installed in the env (it is in Dockerfile)
            embedder = vector_store.Embedder(
                module="sentence_transformers",
                model="all-MiniLM-L6-v2"
            )

            # Create the index
            index = vector_store.VectorStoreIndex(
                table,
                embedder=embedder,
                text_column=NarrativeSegmentSchema.text,
                doc_id_column=NarrativeSegmentSchema.doc_id
            )
            
            # Return the index object (or a wrapper if needed)
            return {"type": "pathway", "index": index}

        except Exception as e:
            print(f"Pathway Xpack usage failed: {e}. Proceeding with local fallback.")

    # FALLBACK: Local standard KNN index manual implementation
    # ... (existing fallback logic) ...

    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    
    texts = [d["text"] for d in data_points]
    embeddings = embedder.encode(texts)
    
    return {
        "type": "local",
        "embeddings": embeddings,
        "data": data_points,
        "embedder": embedder
    }

def query_pathway(index, query_text: str, k: int = 5) -> List[Dict]:
    """
    Step 2.4: Querying (Helper function)
    """
    try:
        # Get the retriever from the index
        retriever = index.as_retriever(k=k)
        
        # Querying for the text
        # In a real Pathway app, this might involve an HTTP call to the active server.
        # In this embedded/script context, we use the direct query method if available on the schema match.
        results = retriever.query(query_text, k=k)
        
        formatted_results = []
        for item in results:
            formatted_results.append({
                "passage": item["text"],
                "segment_id": item.get("segment_id", "unknown"),
                "similarity": item.get("score", 0.0), # Assuming score is exposed
                "chapter": item.get("chapter", 0)
            })
        return formatted_results
        
    except Exception as e:
        print(f"Error checking Pathway index: {e}")
        return []

def retrieve_evidence_for_claim(
    claim: str,
    vector_store: Dict,
    k: int = 5
) -> List[Dict]:
    """
    Retrieve top-k relevant passages for a backstory claim.
    """
    
    # Handle Pathway VectorStoreIndex
    if vector_store.get("type") == "pathway":
        return query_pathway(vector_store["index"], claim, k=k)

    # Fallback / Local logic
    if vector_store.get("type") == "local":
        embedder = vector_store["embedder"]
        embeddings = vector_store["embeddings"]
        data = vector_store["data"]
        
        query_vec = embedder.encode([claim])
        
        from sklearn.metrics.pairwise import cosine_similarity
        sims = cosine_similarity(query_vec, embeddings)[0]
        
        # Top k
        top_k_indices = sims.argsort()[-k:][::-1]
        
        results = []
        for idx in top_k_indices:
            item = data[idx]
            results.append({
                "passage": item["text"],
                "segment_id": item["segment_id"],
                "similarity": float(sims[idx]),
                "chapter": item["chapter"]
            })
            
        return results
    
    return []

def rerank_evidence(claim: str, passages: List[Dict], model: str = "gemini-2.0-flash") -> List[Dict]:
    """
    Rerank retrieved passages by relevance to claim using LLM.
    """
    if not passages:
        return []

    # Simple prompt to map 0-1 relevance
    prompt = f"""
    Rate the relevance of the following passages to the claim: "{claim}"
    
    Passages:
    {json.dumps([{ 'id': p['segment_id'], 'text': p['passage'][:200] + '...' } for p in passages], indent=2)}
    
    Return JSON: {{ "relevance_scores": {{ "segment_id": float_score_0_to_1, ... }} }}
    """
    
    try:
        model_instance = genai.GenerativeModel(model)
        response = model_instance.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        scores = json.loads(response.text).get("relevance_scores", {})
        
        for p in passages:
            p["rerank_score"] = scores.get(str(p["segment_id"]), 0.0)
            
        passages.sort(key=lambda x: x["rerank_score"], reverse=True)
        return passages
        
    except Exception as e:
        print(f"Reranking failed: {e}")
        return passages 
