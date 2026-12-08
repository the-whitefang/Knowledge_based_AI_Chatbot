"""Record semantic retrieval, evidence filtering, and answer decisions for one question."""

import json
import re
from pathlib import Path

from chatbot.conversation import QueryResolver, evidence_subject_terms
from chatbot.generator import AnswerGenerator
from chatbot.retriever import LocalRetriever


def main():
    question = "Does Suma Soft provide services to marketing-related businesses?"
    resolver = QueryResolver(model_name="llama3.2:latest")
    retriever = LocalRetriever(device="cpu")
    generator = AnswerGenerator(retriever=retriever, model_name="llama3.2:latest")
    history = [{"role": "user", "content": "What is Suma Soft?"},
               {"role": "assistant", "content": "Suma Soft is an IT services company."}]
    resolutions = {"no_history": resolver.resolve_query([], question),
                   "with_history": resolver.resolve_query(history, question)}
    topic = resolver.evidence_topic_query(question)
    terms = evidence_subject_terms(question)
    trace = {"question": question,
             "resolutions": {name: vars(value) for name, value in resolutions.items()},
             "topic_retry_query": topic,
             "subject_terms": terms,
             "queries": {}}
    for name, query in [("original", question),
                        ("history_rewrite", resolutions["with_history"].standalone_query),
                        ("topic_retry", topic)]:
        candidates = retriever.retrieve(query, top_k=20)
        decisions = []
        for item in candidates:
            matched = [term for term in terms if re.search(r"\b" + re.escape(term) + r"\b", item.content, re.IGNORECASE)]
            decisions.append({"rank": item.final_rank, "cosine_distance": item.semantic_distance,
                              "url": item.preferred_url, "chunk_id": item.chunk_id,
                              "matched_subject_terms": matched,
                              "selected_for_initial_prompt": name != "topic_retry" and item.final_rank <= 3,
                              "eligible_for_topic_retry": name == "topic_retry" and bool(matched),
                              "snippet": item.content[:300]})
        if name == "topic_retry":
            evidence = [item for item, decision in zip(candidates, decisions)
                        if decision["eligible_for_topic_retry"]][:3]
        else:
            evidence = candidates[:3]
        system_prompt, user_prompt = generator.build_prompts(question, evidence)
        answer = generator.generate(question, evidence)
        trace["queries"][name] = {"query": query, "collection_filter": retriever.collection_name,
                                   "embedding_required": True, "semantic_candidates": len(candidates),
                                   "fts_candidates": 0, "rrf_applied": False,
                                   "candidates": decisions,
                                   "prompt_evidence_urls": [item.preferred_url for item in evidence],
                                   "prompt_evidence_contains_marketing": any("marketing" in item.content.lower() for item in evidence),
                                   "prompt_characters": len(system_prompt) + len(user_prompt),
                                   "raw_answer": answer.raw_response, "answer": answer.answer,
                                   "citation_urls": [source["preferred_url"] for source in answer.cited_sources]}
    output = Path("reports/marketing_semantic_trace.json")
    output.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
