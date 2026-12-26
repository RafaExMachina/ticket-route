"""Busca lexical no manual local de suporte."""

from pathlib import Path
import re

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
            # Preserva os procedimentos e notas do TR-100 como unidades distintas.
            text = re.sub(r"^TR-100[^\n]*\n|\nTicketRoute[^\n]*$", "", page.page_content)
            text = re.sub(r"\n([123])\n", r"\n\1. ", text)
            page.page_content = text.replace("\nNota\n", "\n\n")
            page.metadata = {"source": path.name, "page": number}
        splitter = RecursiveCharacterTextSplitter(chunk_size=410, chunk_overlap=60)
        sections = [Document(page_content=" ".join(part.split()), metadata=page.metadata)
                    for page in pages for part in page.page_content.split("\n\n")
                    if part.strip()]
        self.chunks = splitter.split_documents(sections)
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
        # Uma palavra genérica como "roteador" não basta para fundamentar a consulta.
        terms = set(self.vectorizer.build_analyzer()(question))
        specific = {word for word in terms if " " not in word and len(word) >= 3}
        specific -= {"roteador", "rede", "internet", "qual", "que", "com", "por",
                     "uma", "meu", "minha", "dos", "das", "sem", "tem", "tr", "100", "configurar", "alterar", "habilitar"}
        if not specific.intersection(self.vectorizer.vocabulary_) and not terms.intersection({"endereco", "ip"}):
            return []
        if "endereco" in terms or "ip" in terms:
            question += " http"
        vector = self.vectorizer.transform([question]).toarray()
        scores, ids = self.index.search(vector, 3)
        return [self.chunks[i] for score, i in zip(scores[0], ids[0])
                if i >= 0 and score >= 0.12]
