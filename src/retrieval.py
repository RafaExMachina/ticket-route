"""Busca lexical no manual local de suporte."""

from pathlib import Path

import faiss
import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer

MANUAL = Path(__file__).resolve().parents[1] / "docs" / "manual.pdf"


class ManualIndex:
    """Índice FAISS em memória para pequenos manuais textuais."""

    def __init__(self, path: Path = MANUAL):
        """Carrega o PDF e indexa os trechos por página.

        Args:
            path: Caminho do PDF confiável.

        Raises:
            ValueError: Se o PDF não tiver texto utilizável.
        """
        pages = PyPDFLoader(str(path)).load()
        for number, page in enumerate(pages, start=1):
            page.metadata = {"source": path.name, "page": number}
        splitter = RecursiveCharacterTextSplitter(chunk_size=410, chunk_overlap=60)
        self.chunks = splitter.split_documents(pages)
        if not self.chunks:
            raise ValueError("O manual precisa conter texto extraível.")
        self.vectorizer = TfidfVectorizer(
            strip_accents="unicode", ngram_range=(1, 2), dtype=np.float32,
            stop_words=["como", "para", "do", "da", "de", "os", "as", "em", "no", "na"],
        )
        matrix = self.vectorizer.fit_transform(doc.page_content for doc in self.chunks)
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix.toarray())

    def search(self, question: str) -> list[Document]:
        """Recupera até três trechos por similaridade de cosseno.

        Args:
            question: Pergunta do usuário.

        Returns:
            Trechos com pontuação mínima de 0,12 em ordem decrescente.
        """
        vector = self.vectorizer.transform([question]).toarray()
        scores, ids = self.index.search(vector, 3)
        return [self.chunks[i] for score, i in zip(scores[0], ids[0])
                if i >= 0 and score >= 0.12]
