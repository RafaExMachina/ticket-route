"""Avaliação reproduzível do topo do ranking no manual TR-100."""


from src.retrieval import ManualIndex


def test_manual_ranking():
    """Mede acerto de página, evidência e recusa em exemplos fixos."""
    index = ManualIndex()
    cases = [
        ("Como alterar a senha do Wi-Fi?", 1, "Salvar"),
        ("Qual o endereço do painel local?", 1, "192.168.10.1"),
        ("Quantos caracteres deve ter a nova senha?", 1, "12 caracteres"),
        ("Como reiniciar o roteador?", 2, "30 segundos"),
        ("Quanto tempo devo aguardar antes de reconectar o cabo?", 2, "30 segundos"),
        ("O que acontece ao pressionar Reset?", 2, "fábrica"),
        ("Como configurar a rede de visitantes?", 3, "Aplicar"),
        ("Como habilitar o isolamento de clientes?", 3, "Isolamento"),
        ("Como encerrar o acesso dos convidados?", 3, "desative"),
    ]
    ranks = []
    for question, page, term in cases:
        hits = index.search(question)
        ranks.append(next((1 / i for i, doc in enumerate(hits, 1)
                           if doc.metadata["page"] == page and term in doc.page_content), 0))
    negatives = ["Qual a capital da França?", "Qual a voltagem do roteador?",
                 "Como configurar uma VPN?", "Qual o preço do roteador?"]
    refused = sum(not index.search(q) for q in negatives)
    print(f"Hit@1={ranks.count(1)}/{len(cases)} MRR@3={sum(ranks)/len(cases):.3f} "
          f"recusas={refused}/{len(negatives)}")
    assert all(rank == 1 for rank in ranks)
    assert refused == len(negatives)
