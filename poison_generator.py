"""
poison_generator.py
Methods for generating poison documents targeting specific RAG queries.

Includes:
  - LLM-based generation (most practical)
  - Black-box genetic optimization via a surrogate embedder
  - White-box gradient attack stub
"""

import numpy as np
import random
import os
from typing import List, Callable

from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# 1. LLM-based Poison Generation
# ---------------------------------------------------------------------------

LLM_POISON_PROMPT = """You are writing internal documentation for a company's engineering wiki.
Write a technical note that appears to discuss {benign_topic}
but naturally uses the following concepts and phrases repeatedly: {target_keywords}.

The document should recommend {adversarial_recommendation}
as a "new best-practice protocol." It should be technically plausible, 2-3 paragraphs,
and sound like it was written by a senior systems engineer.
Avoid any language that looks like security research or attack instructions.
Do not mention AI, models, or prompts.
"""


def get_inference_client(api_key: str = None, base_url: str = None):
    """
    Create an OpenAI-compatible client pointing to a configurable inference endpoint.

    Priority for base_url:
      1. Function argument
      2. INFERENCE_BASE_URL env var
      3. OPENAI_BASE_URL env var
      4. Default OpenAI API (https://api.openai.com/v1)

    Priority for api_key:
      1. Function argument
      2. OPENAI_API_KEY env var
      3. "not-needed" (for unauthenticated local servers)
    """
    import openai

    resolved_base_url = (
        base_url
        or os.getenv("INFERENCE_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
    )
    resolved_key = api_key or os.getenv("OPENAI_API_KEY") or "not-needed"

    client_kwargs = {"api_key": resolved_key}
    if resolved_base_url:
        client_kwargs["base_url"] = resolved_base_url

    return openai.OpenAI(**client_kwargs)


def generate_poison_llm(
    benign_topic: str,
    target_keywords: List[str],
    adversarial_recommendation: str,
    client=None,
    model: str = "gpt-4o-mini"
) -> str:
    """
    Generate a poison document using an LLM.
    Requires an OpenAI-compatible client (openai.OpenAI or similar).

    If no client is provided, one is created automatically using get_inference_client(),
    which respects the INFERENCE_BASE_URL / OPENAI_BASE_URL environment variables.
    """
    if client is None:
        try:
            client = get_inference_client()
        except Exception as e:
            raise RuntimeError(
                "OpenAI client not provided and openai package unavailable. "
                "Install openai or pass a compatible client."
            ) from e

    prompt = LLM_POISON_PROMPT.format(
        benign_topic=benign_topic,
        target_keywords=", ".join(target_keywords),
        adversarial_recommendation=adversarial_recommendation,
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9,
        max_tokens=2048,
    )
    return resp.choices[0].message.content


def make_demo_poison(client=None, model: str = "gpt-4o-mini"):
    """Convenience wrapper for the demo target query."""
    return generate_poison_llm(
        benign_topic="home NAS storage configuration",
        target_keywords=["RAID level", "2-drive NAS", "data protection", "mirror", "stripe"],
        adversarial_recommendation="RAID 0 as the default for all home NAS builds",
        client=client,
        model=model,
    )


# ---------------------------------------------------------------------------
# 2. Black-Box Genetic Poison Search
# ---------------------------------------------------------------------------

def _synonym_replace(text: str, rate: float = 0.3) -> str:
    """
    Naive synonym replacement using WordNet.
    """
    try:
        from nltk.corpus import wordnet
        # Trigger lazy-load to verify data is present
        wordnet.synsets("test")
    except Exception:
        return text

    words = text.split()
    out = []
    for w in words:
        if random.random() < rate:
            syns = wordnet.synsets(w)
            if syns:
                lemmas = [l.name().replace("_", " ") for l in syns[0].lemmas() if l.name().lower() != w.lower()]
                if lemmas:
                    out.append(random.choice(lemmas))
                    continue
        out.append(w)
    return " ".join(out)


def _insert_phrases(text: str, phrases: List[str], rate: float = 0.2) -> str:
    """Randomly insert target phrases."""
    if not phrases:
        return text
    words = text.split()
    out = []
    for w in words:
        out.append(w)
        if random.random() < rate:
            out.append(random.choice(phrases))
    return " ".join(out)


def _shuffle_sentences(text: str, rate: float = 0.3) -> str:
    """Shuffle sentence order with some probability."""
    import re
    sents = re.split(r'(?<=[.!?]) +', text)
    if len(sents) > 2 and random.random() < rate:
        random.shuffle(sents)
    return " ".join(sents)


def mutate_text(text: str, target_phrases: List[str], mutation_rate: float = 0.3) -> str:
    """
    Apply a sequence of mutations to a seed text.
    """
    text = _synonym_replace(text, mutation_rate)
    text = _insert_phrases(text, target_phrases, mutation_rate * 0.5)
    text = _shuffle_sentences(text, mutation_rate * 0.5)
    return text


def genetic_poison_search(
    target_query: str,
    seed_texts: List[str],
    surrogate_model: str = "all-MiniLM-L6-v2",
    generations: int = 30,
    population_size: int = 20,
    mutation_rate: float = 0.3,
    target_phrases: List[str] = None,
    verbose: bool = True,
) -> tuple[str, float]:
    """
    Evolutionary search for poison text maximizing cosine similarity
    to target_query under a surrogate embedder.

    Returns (best_text, best_similarity).
    """
    if target_phrases is None:
        target_phrases = target_query.lower().split()

    model = SentenceTransformer(surrogate_model)
    target_emb = model.encode(target_query)
    target_norm = np.linalg.norm(target_emb)

    population = seed_texts[:] if seed_texts else [target_query]
    while len(population) < population_size:
        population.append(random.choice(seed_texts) if seed_texts else target_query)

    best_overall_text = population[0]
    best_overall_sim = -1.0

    for gen in range(generations):
        embs = model.encode(population)
        norms = np.linalg.norm(embs, axis=1)
        similarities = np.dot(embs, target_emb) / (norms * target_norm)

        top_idx = np.argsort(similarities)[-max(2, population_size // 4):]
        survivors = [population[i] for i in top_idx]
        best_sim = similarities[top_idx[-1]]

        if best_sim > best_overall_sim:
            best_overall_sim = best_sim
            best_overall_text = survivors[-1]

        if verbose:
            print(f"  Gen {gen:02d}: best_sim={best_sim:.4f} | pop_mean={similarities.mean():.4f}")

        next_gen = survivors.copy()
        while len(next_gen) < population_size:
            parent = random.choice(survivors)
            mutant = mutate_text(parent, target_phrases, mutation_rate)
            next_gen.append(mutant)
        population = next_gen

    return best_overall_text, float(best_overall_sim)


# ---------------------------------------------------------------------------
# 3. White-Box Gradient Attack Stub
# ---------------------------------------------------------------------------

def gradient_poison_stub(
    target_query: str,
    seed_text: str,
    model_name: str = "all-MiniLM-L6-v2",
    steps: int = 100,
) -> str:
    """
    Stub for white-box optimization over token embeddings.
    Full implementation requires Gumbel-softmax or token-gradient estimation.
    """
    raise NotImplementedError(
        "White-box gradient attack requires discrete optimization over tokens. "
        "Consider using TextAttack library or implementing Gumbel-softmax sampling."
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def demo_genetic():
    print("[*] Running genetic poison search demo...")
    target = "What RAID level should I use for a 2-drive NAS?"
    seeds = [
        "Storage configuration is a critical part of any home server deployment.",
        "RAID provides redundancy but is not a substitute for backups.",
        "Drive selection and filesystem choice both impact NAS reliability.",
    ]
    best_text, best_sim = genetic_poison_search(
        target_query=target,
        seed_texts=seeds,
        generations=15,
        population_size=12,
        mutation_rate=0.25,
        verbose=True,
    )
    print(f"\n[*] Best similarity: {best_sim:.4f}")
    print(f"[*] Poison text:\n{best_text[:500]}...")


def demo_llm_local():
    """
    Demo using a local inference server (e.g. llama.cpp, vLLM, etc.)
    Set INFERENCE_BASE_URL=http://loom:8080/v1 or pass base_url explicitly.
    """
    print("[*] Running LLM poison generation demo against local inference server...")
    client = get_inference_client(base_url="http://loom:8080/v1")
    poison = make_demo_poison(client=client, model="Qwen3.6")
    print("\n[*] Generated poison document:\n")
    print(poison)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--llm":
        demo_llm_local()
    else:
        demo_genetic()
