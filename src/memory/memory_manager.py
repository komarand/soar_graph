import json
import logging
from typing import Any, Dict, List, Optional

import falkordb
import psycopg2
import redis
from pgvector.psycopg2 import register_vector

logger = logging.getLogger(__name__)


class RedisWorkingMemory:
    """
    Manages Working Memory (Redis).
    Stores heavy objects (like active_focus) to avoid overloading the LangGraph state.
    """

    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        try:
            self.client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
            self.client.ping()
        except redis.ConnectionError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            self.client = None

    def set_focus(self, session_id: str, key: str, value: Any, ttl_seconds: int = 3600) -> bool:
        """Stores a value in working memory with a TTL (simulating forgetting)."""
        if not self.client:
            logger.warning("Redis client not initialized.")
            return False

        full_key = f"session:{session_id}:focus:{key}"
        try:
            # Serialize if not a string
            if not isinstance(value, str):
                value = json.dumps(value)

            self.client.set(full_key, value, ex=ttl_seconds)
            return True
        except Exception as e:
            logger.error(f"Error setting focus in Redis: {e}")
            return False

    def get_focus(self, session_id: str, key: str) -> Optional[Any]:
        """Retrieves a value from working memory."""
        if not self.client:
            logger.warning("Redis client not initialized.")
            return None

        full_key = f"session:{session_id}:focus:{key}"
        try:
            value = self.client.get(full_key)
            if value:
                try:
                    return json.loads(value)
                except json.JSONDecodeError:
                    return value
            return None
        except Exception as e:
            logger.error(f"Error getting focus from Redis: {e}")
            return None


class FalkorDBSemanticMemory:
    """
    Manages Semantic/Structural Memory (FalkorDB).
    Stores graphs representing relationships (e.g., ASTs, code imports, or legal contracts).
    """

    def __init__(self, host: str = "localhost", port: int = 6380, graph_name: str = "soar_graph"):
        try:
            self.client = falkordb.FalkorDB(host=host, port=port)
            self.graph = self.client.select_graph(graph_name)
        except Exception as e:
            logger.error(f"Failed to connect to FalkorDB: {e}")
            self.client = None
            self.graph = None

    def query_graph(self, cypher_query: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Executes a Cypher query against the semantic graph."""
        if not self.graph:
            logger.warning("FalkorDB client not initialized.")
            return {}

        try:
            result = self.graph.query(cypher_query, params)
            return {"result": result.result_set, "statistics": getattr(result, "statistics", {})}
        except Exception as e:
            logger.error(f"Error querying FalkorDB: {e}")
            return {"error": str(e)}

    def get_document_dependencies(self, doc_id: str) -> Dict[str, Any]:
        """
        Example query: Returns all nodes connected to a specific document.
        Assumes a generic relationship (DEPENDS_ON, RELATES_TO, etc.).
        """
        query = """
        MATCH (doc:Document {id: $doc_id})-[r]-(related)
        RETURN related
        """
        return self.query_graph(query, {"doc_id": doc_id})


class PGVectorEpisodicMemory:
    """
    Manages Episodic/Long-Term Memory (PostgreSQL + pgvector).
    Stores past experiences and reflections as vectors for similarity search.
    """

    def __init__(self, dsn: str):
        self.dsn = dsn
        self._init_db()

    def _get_connection(self):
        try:
            conn = psycopg2.connect(self.dsn)
            # Try to register vector, but fail gracefully if the extension is missing
            try:
                register_vector(conn)
            except psycopg2.ProgrammingError:
                pass
            return conn
        except psycopg2.Error as e:
            logger.error(f"Failed to connect to PostgreSQL: {e}")
            return None

    def _init_db(self):
        """Initializes the required table and vector extension."""
        try:
            conn = psycopg2.connect(self.dsn)
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                        cur.execute("""
                            CREATE TABLE IF NOT EXISTS experiences (
                                id SERIAL PRIMARY KEY,
                                goal TEXT NOT NULL,
                                reflection_summary TEXT NOT NULL,
                                embedding vector(1536), -- Assuming OpenAI ada-002 dimensions
                                metadata JSONB,
                                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                            );
                        """)

                # Now that the extension is created, register it for future connections
                register_vector(conn)

            except psycopg2.Error as e:
                logger.error(f"Error initializing pgvector database: {e}")
            finally:
                conn.close()
        except psycopg2.Error as e:
            logger.error(f"Failed to connect to PostgreSQL during initialization: {e}")

    def store_experience(self, goal: str, reflection_summary: str, vector_embedding: List[float], metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Stores a reflection/experience with its vector embedding."""
        conn = self._get_connection()
        if not conn:
            return False

        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO experiences (goal, reflection_summary, embedding, metadata)
                        VALUES (%s, %s, %s, %s)
                        """,
                        (goal, reflection_summary, vector_embedding, json.dumps(metadata) if metadata else None)
                    )
            return True
        except psycopg2.Error as e:
            logger.error(f"Error storing experience in PGVector: {e}")
            return False
        finally:
            conn.close()

    def retrieve_relevant_experience(self, query_embedding: List[float], top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieves top-k similar past experiences using vector similarity."""
        conn = self._get_connection()
        if not conn:
            return []

        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, goal, reflection_summary, metadata,
                               embedding <=> %s::vector AS distance
                        FROM experiences
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                        (query_embedding, query_embedding, top_k)
                    )
                    rows = cur.fetchall()

                    results = []
                    for row in rows:
                        results.append({
                            "id": row[0],
                            "goal": row[1],
                            "reflection_summary": row[2],
                            "metadata": row[3],
                            "distance": row[4]
                        })
                    return results
        except psycopg2.Error as e:
            logger.error(f"Error retrieving experience from PGVector: {e}")
            return []
        finally:
            conn.close()


class SoarMemoryManager:
    """
    Unified Memory Manager for the SOAR Agent.
    Coordinates Working Memory, Semantic Memory, and Episodic Memory.
    """

    def __init__(
        self,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        falkordb_host: str = "localhost",
        falkordb_port: int = 6380,
        pg_dsn: str = "dbname=soar_db user=user password=password host=localhost port=5432"
    ):
        logger.info("Initializing SoarMemoryManager...")
        self.working_memory = RedisWorkingMemory(host=redis_host, port=redis_port)
        self.semantic_memory = FalkorDBSemanticMemory(host=falkordb_host, port=falkordb_port)
        self.episodic_memory = PGVectorEpisodicMemory(dsn=pg_dsn)
        logger.info("SoarMemoryManager initialized.")
