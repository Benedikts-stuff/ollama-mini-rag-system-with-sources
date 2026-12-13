import unittest

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from tests.helpers import OfflineTestCase, rag_engine


class ChatHistoryTest(unittest.TestCase):
    def test_keeps_only_the_last_window_messages(self):
        messages = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(10)
        ]
        history = rag_engine.build_chat_history(messages, 6)
        self.assertEqual([m.content for m in history], [f"m{i}" for i in range(4, 10)])
        self.assertIsInstance(history[0], HumanMessage)
        self.assertIsInstance(history[1], AIMessage)

    def test_skips_unknown_roles(self):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        self.assertEqual(rag_engine.build_chat_history(messages, 6), [HumanMessage(content="u")])


class CollectSourcesTest(unittest.TestCase):
    def test_deduplicates_file_and_page_in_retrieval_order(self):
        docs = [
            Document(page_content="a", metadata={"source": "Files/b.pdf", "page": 1}),
            Document(page_content="b", metadata={"source": "Files/a.pdf", "page": 0}),
            Document(page_content="c", metadata={"source": "Files/b.pdf", "page": 1}),
        ]
        self.assertEqual(
            rag_engine.collect_sources(docs),
            [{"file": "b.pdf", "page": 2}, {"file": "a.pdf", "page": 1}],
        )

    def test_missing_page_defaults_to_first_page(self):
        docs = [Document(page_content="a", metadata={"source": "x/c.pdf"})]
        self.assertEqual(rag_engine.collect_sources(docs), [{"file": "c.pdf", "page": 1}])


class NoIndexTest(unittest.TestCase):
    def test_returns_hint_in_the_normal_response_shape(self):
        response = rag_engine.get_llm_response("q", None, [])
        self.assertEqual(response, {"answer": rag_engine.NO_INDEX_MESSAGE, "context": []})


class GetLlmResponseTest(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.db, _ = self.build_index()

    def test_uses_the_configured_local_model(self):
        rag_engine.get_llm_response("How much energy?", self.db, [])
        self.assertEqual(
            self.llm_log[0]["init"],
            {"model": "gemma3:4b", "temperature": 0.1, "num_ctx": 16384, "keep_alive": "5m"},
        )

    def test_returns_answer_and_top_k_context(self):
        response = rag_engine.get_llm_response("How much energy did the solar plant produce?", self.db, [])
        self.assertEqual(response["answer"], "answer-0")
        self.assertEqual(len(response["context"]), 3)  # only 3 chunks exist, k is 5
        self.assertLessEqual(len(response["context"]), rag_engine.RETRIEVER_K)

    def test_question_without_history_is_not_rephrased(self):
        rag_engine.get_llm_response("How much energy?", self.db, [])
        calls = self.llm_calls()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], ("system", calls[0][0][1]))
        self.assertIn("Panel efficiency", calls[0][0][1])  # retrieved context is in the system prompt
        self.assertEqual(calls[0][-1], ("human", "How much energy?"))

    def test_followup_is_rephrased_with_history_before_answering(self):
        history = [HumanMessage(content="Tell me about wind."), AIMessage(content="answer-x")]
        rag_engine.get_llm_response("And how many turbines?", self.db, history)
        calls = self.llm_calls()
        self.assertEqual(len(calls), 2)
        rephrase, answer = calls
        self.assertEqual(rephrase[0], ("system", rag_engine.CONTEXTUALIZE_Q_SYSTEM_PROMPT))
        self.assertEqual(rephrase[1:], [("human", "Tell me about wind."), ("ai", "answer-x"),
                                        ("human", "And how many turbines?")])
        self.assertEqual(answer[1:], rephrase[1:])


if __name__ == "__main__":
    unittest.main()
