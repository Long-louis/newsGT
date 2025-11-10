"""Example usage of EchoChamberAgent.

Run (after setting proper .env keys):
    # 方式一（位置参数，仅一个参数 query，同时作为 topic 与 query 使用）
    python examples/echo_chamber_usage.py "OpenAI AMD warrant partnership"
    # 方式二（带参数名，仅 --query）
    uv run examples\echo_chamber_usage.py --query "OpenAI AMD warrant partnership"
"""
import sys
import argparse
from pathlib import Path

# Ensure project root (parent of examples) is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config.settings import get_settings, setup_langsmith

try:
    from src.infra.llm_host import get_llm
except Exception:
    # Fallback: direct Azure import
    from langchain_openai import AzureChatOpenAI
    def get_llm(settings):
        return AzureChatOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            deployment_name=settings.azure_openai_deployment_name,
            temperature=0.1,
        )

from src.echo_chamber.echo_agent import EchoChamberAgent


def main():
    parser = argparse.ArgumentParser(description="EchoChamber Map Example (single-arg mode)")
    parser.add_argument("query", nargs="?", help="Search query (positional or --query). Will also be used as topic")
    parser.add_argument("--query", dest="query_opt", help="Search query. Will also be used as topic")
    parser.add_argument("--no-ml", dest="no_multilingual", action="store_true", help="Disable bilingual query expansion (default enabled)")
    parser.add_argument(
        "--mode",
        dest="classification_mode",
        choices=["cluster", "llm"],
        default="cluster",
        help="Classification mode: cluster (default) or llm (LLM semantic grouping)"
    )
    parser.add_argument("--k", dest="cluster_k", type=int, default=None, help="Force number of clusters when --mode cluster (optional)")
    args = parser.parse_args()

    query = args.query_opt or args.query
    if not query:
        print("Usage: python examples/echo_chamber_usage.py <query> or use --query <query>")
        return
    # 合并模式：用同一字符串作为 topic 与 query
    topic = query
    settings = get_settings()
    setup_langsmith()
    llm = get_llm(settings)
    agent = EchoChamberAgent(llm)
    result = agent.map_echo_chambers(
        topic=topic,
        query=query,
        multilingual=not args.no_multilingual,
        classification_mode=args.classification_mode,
        cluster_k=args.cluster_k,
    )
    print("=== Echo Chamber Map ===")
    print(f"Query: {result.query}")
    print(f"Mode: {result.classification_mode} | Divergence Score: {result.divergence_score:.2f}")
    # print("Dimensions:")
    # for k,v in result.divergence_dimensions.items():
    #     print(f"  {k}: {v:.2f}")

    print("\nCategory Narratives:")
    for cat in result.categories:
        print(f"--- {cat.category} ---")
        print(f"Tone: {cat.tone} | Framing: {cat.framing} | Stance: {cat.stance}")
        # Keep details brief
        if cat.core_claims:
            print(f"Core: {', '.join(cat.core_claims[:2])[:200]}")
        if cat.emphasized_elements:
            print(f"Emphasis: {', '.join(cat.emphasized_elements[:3])[:200]}")
        print("Representative Sources:")
        for s in cat.representative_sources:
            print(f"  - {s.domain} | {s.title[:80]} | {s.url}")
        print()
    if result.notes:
        print("Notes:")
        for n in result.notes:
            print(f"  * {n}")

if __name__ == "__main__":
    main()
