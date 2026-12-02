import unittest

import rag
from evaluation_questions import (
    PART_C_QUESTIONS,
    RAG_QUESTIONS,
    SEMANTIC_QUERIES,
    UNSUPPORTED_QUESTIONS,
)


class RagPipelineTests(unittest.TestCase):
    def test_loads_the_seven_expected_documents(self):
        documents = rag.load_documents()
        self.assertEqual(len(documents), 7)
        self.assertEqual(
            {document["source"] for document in documents},
            rag.EXPECTED_DOCUMENTS,
        )

    def test_build_chunks_rejects_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, "Unknown chunking mode"):
            rag.build_chunks("paragraphs")

    def test_search_rejects_empty_queries_and_nonpositive_top_k(self):
        store = rag.TfidfStore(rag.build_chunks("chunked"))
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            store.search("  ")
        for top_k in (0, -1, True):
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    store.search("opening hours", top_k)

    def test_keyword_search_rejects_an_empty_query(self):
        with self.assertRaisesRegex(ValueError, "at least one word"):
            rag.keyword_search("   ")

    def test_answerable_evaluation_evidence_exists_in_its_sources(self):
        documents = {doc["source"]: doc["text"] for doc in rag.load_documents()}
        answerable_cases = RAG_QUESTIONS + SEMANTIC_QUERIES + tuple(
            case for case in PART_C_QUESTIONS if case.sources
        )
        for case in answerable_cases:
            with self.subTest(question=case.question):
                self.assertTrue(case.sources)
                self.assertTrue(
                    any(
                        case.evidence in documents[source]
                        for source in case.sources
                    ),
                    f"Evidence not found for {case.question!r}",
                )

    def test_unavailable_evaluation_cases_have_no_supporting_source(self):
        for case in UNSUPPORTED_QUESTIONS + (PART_C_QUESTIONS[-1],):
            with self.subTest(question=case.question):
                self.assertEqual(case.sources, ())
                self.assertEqual(case.evidence, "")


if __name__ == "__main__":
    unittest.main()
