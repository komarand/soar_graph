import logging
import unittest
from unittest.mock import MagicMock, patch

from src.memory.memory_manager import (
    FalkorDBSemanticMemory,
    PGVectorEpisodicMemory,
    RedisWorkingMemory,
    SoarMemoryManager,
)

logging.basicConfig(level=logging.ERROR)

class TestMemoryManager(unittest.TestCase):

    @patch("redis.Redis")
    def test_redis_working_memory(self, mock_redis):
        # Setup mock
        mock_client = MagicMock()
        mock_redis.return_value = mock_client

        # Initialize
        wm = RedisWorkingMemory()

        # Test set_focus
        wm.set_focus("sess123", "active_doc", {"text": "hello"}, 3600)
        mock_client.set.assert_called_with('session:sess123:focus:active_doc', '{"text": "hello"}', ex=3600)

        # Test get_focus
        mock_client.get.return_value = '{"text": "hello"}'
        result = wm.get_focus("sess123", "active_doc")
        self.assertEqual(result, {"text": "hello"})
        mock_client.get.assert_called_with('session:sess123:focus:active_doc')

    @patch("falkordb.FalkorDB")
    def test_falkordb_semantic_memory(self, mock_falkordb):
        # Setup mock
        mock_client = MagicMock()
        mock_graph = MagicMock()
        mock_client.select_graph.return_value = mock_graph
        mock_falkordb.return_value = mock_client

        # Mock result set
        mock_result = MagicMock()
        mock_result.result_set = [["NodeA"], ["NodeB"]]
        mock_graph.query.return_value = mock_result

        # Initialize
        sm = FalkorDBSemanticMemory()

        # Test query_graph
        query = "MATCH (n) RETURN n"
        result = sm.query_graph(query)
        self.assertEqual(result["result"], [["NodeA"], ["NodeB"]])
        mock_graph.query.assert_called_with(query, None)

        # Test get_document_dependencies
        doc_id = "doc123"
        deps = sm.get_document_dependencies(doc_id)
        self.assertEqual(deps["result"], [["NodeA"], ["NodeB"]])

    @patch("psycopg2.connect")
    @patch("src.memory.memory_manager.register_vector")
    def test_pgvector_episodic_memory(self, mock_register, mock_connect):
        # Setup mock
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_connect.return_value = mock_conn

        # Initialize
        em = PGVectorEpisodicMemory("dummy_dsn")

        # Test store_experience
        em.store_experience("Solve math", "Used algebra", [0.1, 0.2, 0.3], {"success": True})
        mock_cursor.execute.assert_called() # Should be called for INSERT

        # Test retrieve_relevant_experience
        mock_cursor.fetchall.return_value = [
            (1, "Solve math", "Used algebra", {"success": True}, 0.05)
        ]
        results = em.retrieve_relevant_experience([0.1, 0.2, 0.3], top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], 1)
        self.assertEqual(results[0]["distance"], 0.05)

    @patch("src.memory.memory_manager.RedisWorkingMemory")
    @patch("src.memory.memory_manager.FalkorDBSemanticMemory")
    @patch("src.memory.memory_manager.PGVectorEpisodicMemory")
    def test_soar_memory_manager(self, mock_em, mock_sm, mock_wm):
        # Initialize the unified manager
        manager = SoarMemoryManager()

        # Check that individual components were instantiated
        mock_wm.assert_called_once()
        mock_sm.assert_called_once()
        mock_em.assert_called_once()

        self.assertIsNotNone(manager.working_memory)
        self.assertIsNotNone(manager.semantic_memory)
        self.assertIsNotNone(manager.episodic_memory)

if __name__ == "__main__":
    unittest.main()
