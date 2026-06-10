import unittest

from backend.pdf_utils import infer_document_title, split_text_into_chunks


class TestPdfUtils(unittest.TestCase):
    def test_split_text_into_chunks_short_text(self):
        text = "uno dos tres"
        chunks = split_text_into_chunks(text, chunk_size=10, overlap=2)
        self.assertEqual(chunks, ["uno dos tres"])

    def test_split_text_into_chunks_overlap(self):
        text = " ".join(f"w{i}" for i in range(20))
        chunks = split_text_into_chunks(text, chunk_size=8, overlap=3)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(isinstance(chunk, str) and chunk for chunk in chunks))

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            split_text_into_chunks("a b c", chunk_size=3, overlap=3)

    def test_infer_document_title_prefers_first_short_line(self):
        text = "\n\nMi título real\nEste es el contenido del documento."
        title = infer_document_title(text, "archivo_prueba.pdf")
        self.assertEqual(title, "Mi título real")

    def test_infer_document_title_falls_back_to_filename(self):
        text = ""
        title = infer_document_title(text, "Servicio APC -CRAI (3).pdf")
        self.assertEqual(title, "Servicio APC -CRAI (3)")


if __name__ == "__main__":
    unittest.main()
