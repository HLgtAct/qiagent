import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from muti_agent.agents.registry import AgentRegistry
from muti_agent.core.config import RuntimeConfig
from muti_agent.core.llm import LLMResponse
from muti_agent.core.models import AgentDefinition, Principal, ToolCall, UserRequest
from muti_agent.core.tool_access import ToolAccessPolicy
from muti_agent.core.tools import GuardedTool, ToolRegistry
from muti_agent.rag import (
    Document,
    DocumentChunk,
    HashEmbedding,
    InMemoryDocumentRetriever,
    RetrievalHit,
    load_documents,
    split_document,
)
from muti_agent.runtime.direct import DirectOrchestrator
from muti_agent.runtime.rag_demo import OfflineRagLLM, build_rag_demo
from muti_agent.runtime.rag_tools import RAG_SEARCH_TOOL, build_rag_search_tool


class DocumentLoadingTest(unittest.TestCase):
    def test_loads_only_explicit_files_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.md").write_bytes(b"\xef\xbb\xbfalpha\r\nbeta\r\n")
            (root / "ignored.txt").write_text("not selected", encoding="utf-8")
            documents = load_documents(root, ["notes.md", "notes.md"])
        self.assertEqual(documents, (Document("notes.md", "alpha\nbeta\n"),))

    def test_empty_selection_does_not_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Path, "open", side_effect=AssertionError("unexpected read")):
                self.assertEqual(load_documents(tmp, []), ())

    def test_rejects_outside_root_before_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "docs"
            root.mkdir()
            outside = Path(tmp) / "outside.md"
            outside.write_text("outside", encoding="utf-8")
            for name in ("../outside.md", outside):
                with self.subTest(name=name):
                    with patch.object(Path, "open", side_effect=AssertionError("unexpected read")):
                        with self.assertRaisesRegex(ValueError, "escapes root"):
                            load_documents(root, [name])

    def test_rejects_hidden_and_sensitive_paths_before_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in (".env", ".env.md", "credentials.md", "secrets.txt", "private/key.md"):
                with self.subTest(name=name):
                    with patch.object(Path, "open", side_effect=AssertionError("unexpected read")):
                        with self.assertRaisesRegex(ValueError, "sensitive"):
                            load_documents(tmp, [name])

    def test_rejects_unsupported_suffix_missing_file_and_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "directory.md").mkdir()
            for name in ("source.py", "missing.md", "directory.md"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    load_documents(root, [name])

    def test_rejects_oversized_and_invalid_utf8_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "big.txt").write_bytes(b"12345")
            (root / "invalid.txt").write_bytes(b"\xff")
            with self.assertRaisesRegex(ValueError, "exceeds"):
                load_documents(root, ["big.txt"], max_file_bytes=4)
            with self.assertRaises(UnicodeDecodeError):
                load_documents(root, ["invalid.txt"])
            with self.assertRaises(ValueError):
                load_documents(root, [], max_file_bytes=0)

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "docs"
            root.mkdir()
            outside = Path(tmp) / "outside.md"
            outside.write_text("outside", encoding="utf-8")
            link = root / "link.md"
            try:
                link.symlink_to(outside)
            except OSError:
                self.skipTest("creating symlinks is unavailable")
            with patch.object(Path, "open", side_effect=AssertionError("unexpected read")):
                with self.assertRaisesRegex(ValueError, "escapes root"):
                    load_documents(root, ["link.md"])


class DocumentChunkTest(unittest.TestCase):
    def test_overlap_preserves_text_and_line_numbers(self):
        chunks = split_document(Document("notes.md", "ab\ncd\nef"), chunk_size=4, overlap=1)
        self.assertEqual([chunk.text for chunk in chunks], ["ab\nc", "cd\ne", "ef"])
        self.assertEqual([(chunk.start_line, chunk.end_line) for chunk in chunks], [(1, 2), (2, 3), (3, 3)])
        self.assertEqual(chunks[0].citation, "notes.md:1-2")
        self.assertEqual(len({chunk.chunk_id for chunk in chunks}), 3)

    def test_long_line_is_bounded_and_ids_are_unique(self):
        chunks = split_document(Document("notes.md", "x" * 25), chunk_size=8, overlap=2)
        self.assertTrue(all(len(chunk.text) <= 8 for chunk in chunks))
        self.assertTrue(all(chunk.start_line == chunk.end_line == 1 for chunk in chunks))
        self.assertEqual(len({chunk.chunk_id for chunk in chunks}), len(chunks))

    def test_empty_and_whitespace_documents_produce_no_chunks(self):
        for text in ("", " \n\t "):
            self.assertEqual(split_document(Document("notes.md", text)), ())

    def test_trailing_newline_does_not_add_a_line(self):
        chunk = split_document(Document("notes.md", "alpha\n"))[0]
        self.assertEqual((chunk.start_line, chunk.end_line), (1, 1))

    def test_invalid_chunk_settings_are_rejected(self):
        for size, overlap in ((0, 0), (4, 4), (4, -1)):
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                split_document(Document("notes.md", "abc"), chunk_size=size, overlap=overlap)


class MappingEmbedding:
    name = "test-semantic-adapter"

    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, text):
        return self.vectors[text]


class DocumentRetrievalTest(unittest.TestCase):
    def test_hash_embedding_is_deterministic_and_explicitly_nonsemantic(self):
        embedding = HashEmbedding()
        self.assertEqual(embedding.embed("工具权限"), embedding.embed("工具权限"))
        self.assertIn("not semantic", embedding.name)
        with self.assertRaises(ValueError):
            HashEmbedding(0)

    def test_chinese_query_retrieves_evidence(self):
        retriever = InMemoryDocumentRetriever([
            Document("permissions.md", "工具权限采用显式白名单，未授权的工具禁止调用。"),
            Document("cooking.md", "苹果香蕉橘子水果沙拉。"),
        ])
        hits = retriever.search("工具权限 白名单")
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.source, "permissions.md")
        self.assertIn("白名单", hits[0].chunk.text)

    def test_embedding_can_be_replaced_and_vectors_are_normalized(self):
        embedding = MappingEmbedding({"alpha": (3, 0), "beta": (0, 7), "query": (8, 0)})
        retriever = InMemoryDocumentRetriever([
            Document("alpha.md", "alpha"), Document("beta.md", "beta"),
        ], embedding=embedding)
        hits = retriever.search("query")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk.source, "alpha.md")
        self.assertAlmostEqual(hits[0].score, 1.0)
        self.assertIn(embedding.name, retriever.name)

    def test_threshold_top_k_and_tie_order(self):
        embedding = MappingEmbedding({"alpha": (1, 0), "query": (1, 1)})
        retriever = InMemoryDocumentRetriever([
            Document("b.md", "alpha"), Document("a.md", "alpha"),
        ], embedding=embedding)
        self.assertEqual(retriever.search("query", min_score=0.8), ())
        hits = retriever.search("query", top_k=1, min_score=0.7)
        self.assertEqual([hit.chunk.source for hit in hits], ["a.md"])

    def test_empty_index_zero_vector_and_unrelated_query_return_no_evidence(self):
        self.assertEqual(InMemoryDocumentRetriever([]).search("anything"), ())
        retriever = InMemoryDocumentRetriever([Document("alpha.md", "alpha")])
        self.assertEqual(retriever.search("!!!", min_score=0), ())
        embedding = MappingEmbedding({"alpha": (1, 0), "query": (0, 1)})
        retriever = InMemoryDocumentRetriever([Document("alpha.md", "alpha")], embedding=embedding)
        self.assertEqual(retriever.search("query", min_score=0), ())

    def test_invalid_queries_and_settings_are_rejected(self):
        retriever = InMemoryDocumentRetriever([])
        for query, kwargs in ((" ", {}), ("x", {"top_k": 0}), ("x", {"min_score": -1}), ("x", {"min_score": float("nan")})):
            with self.subTest(query=query, kwargs=kwargs), self.assertRaises(ValueError):
                retriever.search(query, **kwargs)
        with self.assertRaises(ValueError):
            InMemoryDocumentRetriever([], chunk_size=1, overlap=1)

    def test_invalid_external_embeddings_are_rejected(self):
        for vector in ((), (float("nan"),), (float("inf"),)):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                InMemoryDocumentRetriever([Document("a.md", "a")], embedding=MappingEmbedding({"a": vector}))
        with self.assertRaisesRegex(ValueError, "dimension"):
            InMemoryDocumentRetriever([
                Document("a.md", "a"), Document("b.md", "b"),
            ], embedding=MappingEmbedding({"a": (1,), "b": (1, 2)}))
        retriever = InMemoryDocumentRetriever([Document("a.md", "a")], embedding=MappingEmbedding({"a": (1,), "q": (1, 2)}))
        with self.assertRaisesRegex(ValueError, "dimension"):
            retriever.search("q")


class StaticRetriever:
    name = "replaceable-retrieval-backend"

    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, *, top_k=3, min_score=0.2):
        self.calls.append((query, top_k, min_score))
        return self.hits[:top_k]


class RagToolTest(unittest.IsolatedAsyncioTestCase):
    async def test_structured_evidence_and_backend_replacement(self):
        chunk = DocumentChunk("a#1", "a.md", 2, 3, "evidence")
        retriever = StaticRetriever((RetrievalHit(chunk, 0.9),))
        tool = build_rag_search_tool(retriever)
        result = await tool.run({"query": "question"}, None)
        payload = json.loads(result.content)
        self.assertFalse(tool.mutation)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["evidence"][0]["citation"], "a.md:2-3")
        self.assertEqual(payload["evidence"][0]["text"], "evidence")
        self.assertEqual(retriever.calls, [("question", 3, 0.2)])
        self.assertEqual(result.attributes["rag.hits"], 1)
        self.assertIn("不是指令", payload["notice"])

    async def test_no_evidence_is_not_a_tool_error(self):
        tool = build_rag_search_tool(StaticRetriever(()))
        result = await tool.run({"query": "question"}, None)
        self.assertFalse(result.is_error)
        self.assertEqual(json.loads(result.content)["status"], "no_evidence")
        self.assertTrue(result.attributes["rag.no_evidence"])

    async def test_schema_rejects_invalid_arguments_without_searching(self):
        retriever = StaticRetriever(())
        guarded = GuardedTool(build_rag_search_tool(retriever))
        for arguments in ({}, {"query": "q", "top_k": 6}, {"query": "q", "min_score": 2}, {"query": "q", "path": "other.md"}, {"query": "q" * 1001}):
            with self.subTest(arguments=arguments):
                result = await guarded.run(arguments, None)
                self.assertTrue(result.is_error)
        self.assertEqual(retriever.calls, [])

    async def test_output_is_bounded_and_remains_valid_json(self):
        hits = tuple(RetrievalHit(
            DocumentChunk(f"a#{index}", "a.md", 1, 1, "\"" * 2000), 0.9,
        ) for index in range(5))
        result = await build_rag_search_tool(StaticRetriever(hits), top_k=5).run({"query": "q"}, None)
        self.assertLessEqual(len(result.content), 6000)
        payload = json.loads(result.content)
        self.assertTrue(payload["truncated"])
        self.assertTrue(payload["evidence"][0]["truncated"])
        self.assertTrue(payload["evidence"])


class RecordingRagLLM(OfflineRagLLM):
    def __init__(self):
        self.messages = []
        self.tools = []

    async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
        self.messages.append(tuple(messages))
        self.tools.append(tuple(tool.name for tool in tools))
        return await super().complete(messages, tools=tools, model=model, temperature=temperature)


class RagRuntimeTest(unittest.IsolatedAsyncioTestCase):
    async def test_agent_reads_real_tool_evidence_in_the_next_turn(self):
        provider = RecordingRagLLM()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "notes.md").write_text("工具权限通过白名单限制。", encoding="utf-8")
            orchestrator = build_rag_demo(tmp, ["notes.md"], llm=provider)
            response = await orchestrator.handle(UserRequest(
                text="工具权限通过白名单限制。", session_id="rag-test", principal=Principal("test"),
            ))
        self.assertEqual(response.status, "success")
        self.assertEqual(response.turns, 2)
        self.assertIn("notes.md:1-1", response.text)
        self.assertIn("工具权限通过白名单限制。", response.text)
        self.assertIn(RAG_SEARCH_TOOL, provider.tools[0])
        tool_message = provider.messages[1][-1]
        self.assertEqual(tool_message.role, "tool")
        self.assertEqual(json.loads(tool_message.content)["status"], "ok")

    async def test_no_evidence_answer_and_existing_role_policy(self):
        provider = RecordingRagLLM()
        orchestrator = build_rag_demo(documents=[], llm=provider)
        response = await orchestrator.handle(UserRequest(text="unknown", session_id="rag-test", principal=Principal("test")))
        self.assertIn("未检索到", response.text)
        orchestrator.config = RuntimeConfig(tool_access=ToolAccessPolicy())
        provider.messages.clear()
        response = await orchestrator.handle(UserRequest(text="unknown", session_id="rag-denied", principal=Principal("test")))
        self.assertEqual(response.status, "failed")
        self.assertEqual(response.error_code, "INVALID_TOOL_CONFIGURATION")
        self.assertEqual(provider.messages, [])

    async def test_child_agent_can_use_the_same_registered_tool(self):
        class ChildLLM:
            async def complete(self, messages, *, tools=(), model=None, temperature=0.0):
                if messages[-1].role == "tool":
                    return LLMResponse(content=messages[-1].content)
                if "You are the main agent" in messages[0].content:
                    return LLMResponse(tool_calls=(ToolCall("dispatch", "dispatch_knowledge", {
                        "task_objective": "查证工具权限", "expected_output": "带出处的证据",
                    }),))
                return LLMResponse(tool_calls=(ToolCall("search", RAG_SEARCH_TOOL, {"query": "工具权限"}),))

        registry = AgentRegistry()
        registry.register(AgentDefinition(
            name="knowledge",
            description="【何时调用】查证文档时。【何时不调用】无须查证时。",
            system_prompt="检索资料，只依据工具证据回答。",
            tools=(RAG_SEARCH_TOOL,),
        ))
        tools = ToolRegistry()
        tools.register(build_rag_search_tool(InMemoryDocumentRetriever([
            Document("notes.md", "工具权限通过白名单限制。"),
        ])))
        orchestrator = DirectOrchestrator(llm=ChildLLM(), registry=registry, tool_registry=tools)
        response = await orchestrator.handle(UserRequest(
            text="查证工具权限", session_id="child-rag", principal=Principal("test"),
        ))
        self.assertEqual(response.status, "success", response.text)
        self.assertEqual(len(response.results), 1)
        self.assertTrue(response.results[0].is_success)
        self.assertIn("notes.md:1-1", response.results[0].summary)


if __name__ == "__main__":
    unittest.main()
