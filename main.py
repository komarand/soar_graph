import logging

from src.memory.memory_manager import SoarMemoryManager

logging.basicConfig(level=logging.INFO)

def main():
    print("=== SOAR Agent Memory Initialization ===")

    # Initialize the memory manager
    memory_manager = SoarMemoryManager(
        redis_host="localhost",
        redis_port=6379,
        falkordb_host="localhost",
        falkordb_port=6380,
        pg_dsn="dbname=soar_db user=user password=password host=localhost port=5432"
    )

    print("\n--- Working Memory (Redis) ---")
    session_id = "sess_001"
    memory_manager.working_memory.set_focus(
        session_id=session_id,
        key="active_focus",
        value={"contract_text": "Party A agrees to pay Party B..."},
        ttl_seconds=3600
    )
    focus = memory_manager.working_memory.get_focus(session_id, "active_focus")
    print(f"Retrieved focus: {focus}")

    print("\n--- Semantic Memory (FalkorDB) ---")
    doc_id = "doc_100"
    # Example query (may fail gracefully if DB is not running)
    deps = memory_manager.semantic_memory.get_document_dependencies(doc_id)
    print(f"Dependencies for {doc_id}: {deps}")

    print("\n--- Episodic Memory (PGVector) ---")
    # Example embeddings (1536 dims simulated with a small list)
    dummy_embedding = [0.1, 0.2, 0.3] * 512
    memory_manager.episodic_memory.store_experience(
        goal="Extract names from contract",
        reflection_summary="Used regex pattern matching, successful.",
        vector_embedding=dummy_embedding,
        metadata={"success": True, "tool": "regex"}
    )

    similar_exp = memory_manager.episodic_memory.retrieve_relevant_experience(
        query_embedding=dummy_embedding,
        top_k=1
    )
    print(f"Relevant past experiences: {similar_exp}")

if __name__ == "__main__":
    main()
