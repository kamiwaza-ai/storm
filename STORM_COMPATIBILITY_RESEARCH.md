# Stanford Storm Compatibility Research

**Date:** December 17, 2025
**Branch:** claude/storm-compatibility-research-fEQ8i

## Executive Summary

This document analyzes the current state of this codebase relative to Stanford's official STORM project and its recent evolution. This codebase is a **standalone re-implementation** of STORM patterns designed for API-callable deep research purposes, with custom Kamiwaza integration.

---

## Stanford STORM: Recent Evolution

### Official Release Timeline

| Version | Date | Key Changes |
|---------|------|-------------|
| **v1.1.0** | Jan 2025 | LiteLLM integration for language/embedding models, Serper bug fix, Azure AI Search |
| **v1.0.0** | Sep 2024 | Co-STORM launch (human-AI collaborative knowledge curation), EMNLP 2024 acceptance |
| **v0.2.4** | Aug 2024 | GoogleModel, DeepSeekModel, SerperRM, BraveRM |
| **v0.2.3** | Jul 2024 | PyPI release (`pip install knowledge-storm`), Ollama support |
| **v0.2.0** | Jul 2024 | VectorRM for user documents, demo UI |
| **v0.1.0** | Apr 2024 | Refactored codebase with module interfaces |

### Major Upstream Changes Since v1.0.0

1. **LiteLLM Integration (v1.1.0)** - Unified model interface supporting 100+ providers
2. **Co-STORM** - Human-in-the-loop collaborative discourse with multi-agent system
3. **Dynamic Knowledge Base** - Mind-map style hierarchical knowledge organization
4. **New Retrievers** - Azure AI Search, expanded Serper support

---

## This Codebase vs. Upstream Stanford Storm

### Version Alignment

| Aspect | This Codebase | Upstream Stanford |
|--------|---------------|-------------------|
| **Package Version** | `1.0.1` | `1.1.1` (latest on PyPI) |
| **Core Architecture** | STORM + Co-STORM | STORM + Co-STORM |
| **LiteLLM Integration** | ❌ Not present | ✅ Added in v1.1.0 |
| **DSPy Version** | `2.4.9` | `2.4.9` |

### What This Codebase HAS (Aligned with Stanford)

✅ **Full STORM Pipeline**
- Knowledge Curation Module (perspective-guided question asking)
- Outline Generation Module
- Article Generation Module with citations
- Article Polishing Module

✅ **Co-STORM Architecture**
- Multi-agent system (CoStormExpert, Moderator, SimulatedUser)
- Dynamic KnowledgeBase with hierarchical nodes
- DiscourseManager for turn policy
- Warm-start module for initialization

✅ **Multiple LM Providers**
- OpenAIModel, AzureOpenAIModel, ClaudeModel
- VLLMClient, TGIClient, OllamaClient
- GoogleModel, DeepSeekModel, GroqModel
- TogetherClient

✅ **Multiple Retrieval Modules**
- YouRM, BingSearch, VectorRM
- SerperRM, BraveRM, DuckDuckGoSearchRM
- TavilySearchRM, SearXNG, GoogleSearch
- AzureAISearch

### What This Codebase HAS (Custom Extensions)

🔧 **Kamiwaza Integration** (Unique to this codebase)
- `KamiwazaModel` class in `lm.py:820-887`
- Custom endpoint: `http://turbo.kamiwaza.ai:51222/v1`
- OpenAI-compatible interface for Kamiwaza GPU inference
- `kamiwaza` package in requirements

### What This Codebase is MISSING vs. Upstream

❌ **LiteLLM Integration** (Added in Stanford v1.1.0)
- Upstream now uses LiteLLM for unified model access
- Supports 100+ LLM providers through single interface
- Unified embedding model interface
- Missing from requirements: `litellm`, `diskcache`

❌ **Latest Dependency Updates**
- Upstream has `numpy` unpinned; this has `numpy==1.26.4`
- Missing `diskcache` for caching

---

## Detailed Comparison: LM Providers

### This Codebase (lm.py)
```python
# 10 model classes, each with custom implementation
OpenAIModel          # dspy.OpenAI wrapper
AzureOpenAIModel     # dspy.AzureOpenAI wrapper
ClaudeModel          # Custom Anthropic implementation
VLLMClient           # vLLM HTTP server
OllamaClient         # dspy.OllamaLocal wrapper
TGIClient            # dspy.HFClientTGI
TogetherClient       # dspy.HFModel derivative
GoogleModel          # Google Gemini API
DeepSeekModel        # DeepSeek API
GroqModel            # Groq API
KamiwazaModel        # Custom Kamiwaza endpoint (UNIQUE)
```

### Stanford Upstream (v1.1.0+)
```python
# LiteLLM-based unified interface
from litellm import completion
# Supports all providers through single API
```

---

## Requirements Comparison

### This Codebase (`requirements.txt`)
```
dspy_ai==2.4.9
wikipedia==1.4.0
sentence-transformers
toml
langchain-text-splitters
trafilatura
langchain-huggingface
qdrant-client
langchain-qdrant
numpy==1.26.4
kamiwaza              # Custom addition
```

### Stanford Upstream
```
dspy_ai==2.4.9
wikipedia==1.4.0
sentence-transformers
toml
langchain-text-splitters
trafilatura
langchain-huggingface
qdrant-client
langchain-qdrant
numpy                 # Unpinned
litellm               # NEW in v1.1.0
diskcache             # NEW in v1.1.0
```

---

## Architectural Differences

### Model Configuration Pattern

**This Codebase** - Per-provider classes:
```python
from knowledge_storm.lm import OpenAIModel, ClaudeModel, KamiwazaModel

lm_configs.set_conv_simulator_lm(OpenAIModel(model='gpt-4o-mini'))
lm_configs.set_article_gen_lm(ClaudeModel(model='claude-3-opus'))
```

**Stanford Upstream (v1.1.0+)** - LiteLLM unified:
```python
# Uses litellm model strings directly
# e.g., "gpt-4", "claude-3-opus", "together_ai/mistral"
```

### API Design Philosophy

| This Codebase | Stanford Upstream |
|---------------|-------------------|
| Direct API integration | LiteLLM abstraction |
| Custom KamiwazaModel | No Kamiwaza support |
| Explicit provider classes | Unified model strings |
| Fine-grained control | Simpler configuration |

---

## Recommendations for Alignment

### Priority 1: Consider LiteLLM Integration
The v1.1.0 update to LiteLLM provides:
- Unified interface for 100+ providers
- Automatic retry/fallback logic
- Cost tracking across providers
- Simplified configuration

**Trade-off:** Would lose direct Kamiwaza integration unless wrapped.

### Priority 2: Keep Kamiwaza as Custom Extension
If LiteLLM is adopted, Kamiwaza support could be:
- Wrapped as a custom LiteLLM provider
- Kept as a parallel option alongside LiteLLM
- Enhanced with the custom endpoint logic

### Priority 3: Dependency Updates
```bash
# Add to requirements.txt
litellm
diskcache

# Consider unpinning numpy
numpy  # instead of numpy==1.26.4
```

---

## Summary

This codebase is a **well-aligned fork** of Stanford's STORM that:

1. **Maintains functional parity** with STORM/Co-STORM core features
2. **Extends with Kamiwaza integration** for custom GPU inference
3. **Lags one minor version** behind upstream (1.0.1 vs 1.1.1)
4. **Missing LiteLLM integration** - the major change in v1.1.0

The codebase is suitable for API-callable deep research with the current architecture. The main decision point is whether to adopt LiteLLM for simplified multi-provider support while preserving Kamiwaza functionality.

---

## Sources

- [Stanford STORM GitHub](https://github.com/stanford-oval/storm)
- [Stanford STORM Research Page](https://storm-project.stanford.edu/research/storm/)
- [knowledge-storm on PyPI](https://pypi.org/project/knowledge-storm/)
- [STORM Releases](https://github.com/stanford-oval/storm/releases)
- [Stanford STORM Live Demo](https://storm.genie.stanford.edu/)
