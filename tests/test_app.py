import unittest

from tests.helpers import FakeStreamlit, OfflineTestCase, rag_engine


class AppTest(OfflineTestCase):
    def test_first_load_without_index_shows_warning(self):
        self.run_app()
        self.assertEqual(len(self.st.calls("warning")), 1)
        self.assertIsNone(self.st.session_state.vector_db)

    def test_question_without_index_shows_hint_instead_of_crashing(self):
        self.run_app()
        self.run_app(chat="What is in the reports?")  # used to raise TypeError
        self.assertIn(rag_engine.NO_INDEX_MESSAGE, self.st.calls("warning"))
        self.assertEqual(self.st.session_state.messages, [])
        self.assertEqual(self.llm_calls(), [])

    def test_rebuild_then_question_shows_answer_and_sources(self):
        self.run_app(button=True)
        self.assertIsNotNone(self.st.session_state.vector_db)
        log = self.run_app(chat="How much energy did the solar plant produce?")
        messages = self.st.session_state.messages
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertTrue(messages[1]["content"].startswith("answer-"))
        self.assertEqual(
            sorted((s["file"], s["page"]) for s in messages[1]["sources"]),
            [("solar_report.pdf", 1), ("solar_report.pdf", 2), ("wind_report.pdf", 1)],
        )
        self.assertEqual(len([e for e in log if e[0] == "expander"]), 1)

    def test_second_rebuild_in_a_session_keeps_one_copy_of_each_chunk(self):
        self.run_app(button=True)
        self.run_app(button=True)
        self.assertEqual(len(self.st.session_state.vector_db.get()["ids"]), 3)
        self.run_app(chat="How much energy did the solar plant produce?")
        self.assertEqual(len(self.st.session_state.messages[-1]["sources"]), 3)

    def test_current_question_is_sent_once_and_not_as_history(self):
        self.run_app(button=True)
        self.run_app(chat="How much energy did the solar plant produce?")
        calls = self.llm_calls()
        self.assertEqual(len(calls), 1)  # no history yet, so no rephrase call
        self.assertEqual(calls[0][1:], [("human", "How much energy did the solar plant produce?")])

        self.run_app(chat="And the wind farm?")
        rephrase, answer = self.llm_calls()[1:]
        expected = [
            ("human", "How much energy did the solar plant produce?"),
            ("ai", self.st.session_state.messages[1]["content"]),
            ("human", "And the wind farm?"),
        ]
        self.assertEqual(rephrase[1:], expected)
        self.assertEqual(answer[1:], expected)

    def test_failed_rebuild_keeps_the_loaded_index(self):
        self.run_app(button=True)
        for pdf in self.files_dir.glob("*.pdf"):
            pdf.unlink()
        self.run_app(button=True)
        self.assertIsNotNone(self.st.session_state.vector_db)
        self.assertEqual(self.st.calls("warning"), ["No PDFs found in ./Files."])
        self.assertEqual(self.st.calls("success"), ["Index loaded"])

    def test_replayed_answer_without_sources_has_no_empty_expander(self):
        self.run_app(button=True)
        self.st.session_state.messages = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "nothing retrieved", "sources": []},
        ]
        log = self.run_app()
        self.assertEqual([e for e in log if e[0] == "expander"], [])

    def test_rebuild_in_another_tab_does_not_break_this_tab(self):
        self.run_app(button=True)
        first_tab = self.st
        self.st = FakeStreamlit()  # second browser tab = second Streamlit session
        self.run_app()
        self.run_app(button=True)
        self.st = first_tab
        self.run_app(chat="How much energy did the solar plant produce?")  # used to raise NotFoundError
        self.assertEqual(len(first_tab.session_state.messages[-1]["sources"]), 3)

    def test_new_session_loads_index_from_disk(self):
        self.run_app(button=True)
        self.st.session_state.clear()
        self.run_app()
        self.assertIsNotNone(self.st.session_state.vector_db)
        self.assertEqual(self.st.calls("warning"), [])


if __name__ == "__main__":
    unittest.main()
