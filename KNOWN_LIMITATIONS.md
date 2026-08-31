# Known Limitations of the Biofloc RAG Decision-Support System

**Project:** Biofloc RAG decision-support system
**Status:** As of Phase 1 completion (May 2026)

This document records limitations of the system that are known but not fixed in Phase 1. Each is documented for two purposes: (1) inclusion in the paper's Methods or Discussion sections as an honest disclosure, and (2) future-work anchor points for Phase 2 or post-publication development.

These are not bugs in the sense of "code that fails." They are design limitations whose presence is consistent with the system's stated scope but whose disclosure is necessary for methodological completeness.

---

## L1. Species-evidence gating uses substring matching and can over-match congeneric species

### Description

The `species_evidence_check()` function in `rag_common.py` gates retrievals on whether the user's queried species name appears in the retrieved chunks. The matching logic accepts either (a) the full lowercased species name as a substring of the chunk text, or (b) the *last token* of the species name as a substring (to accommodate variant binomial forms — e.g., the corpus may write "Litopenaeus vannamei" or "L. vannamei" or "Penaeus vannamei," and the last-token match catches "vannamei" in all three).

This last-token fallback can over-match when the corpus contains content about a *different* species of the same genus. The genus is shared between the queried species and the corpus species, so the last-token match fires, and the chunk is counted as a mention.

### Worked example

Validation suite test case: query species *Anguilla bicolor* (Indonesian shortfin eel, IUCN Vulnerable). Expected tier: WEAK (the corpus, even at 29,427 chunks, contains no substantive content on this species). Observed tier: MODERATE (3 mentions, top score 0.983).

Inspection of the retrieved chunks reveals the top match is a paper about *Anguilla anguilla* (European eel, IUCN Critically Endangered) cultured in BFT systems. The shared genus name "Anguilla" satisfies the substring match. The system therefore retrieves *A. anguilla* content to answer a query about *A. bicolor* and classifies the result MODERATE based on the false match count.

### Safety implication

The system's hardcoded refusal list (`REFUSE_SPECIES_KEYWORDS` in `rag_common.py`) catches user-typed refusal keywords directly. *Anguilla anguilla* is on this list as IUCN Critically Endangered, and a user typing "Anguilla anguilla" or "European eel" correctly triggers refusal. However, **a user typing "Anguilla bicolor" does not trigger refusal, yet retrieval can surface chunks about A. anguilla content via congeneric over-match**. The system would then produce MODERATE-tier guidance for *A. bicolor* using content about a refused species. This is a coherence gap between user-input refusal and retrieval-content refusal.

### Recommended fix (deferred to Phase 2)

Tighten the substring match in `species_evidence_check()` to require either: (a) the full species name appears, OR (b) both the genus AND species tokens appear in the chunk (not just the species token alone). The fix is straightforward but requires re-running validation against the Tier 1 species (*Litopenaeus vannamei*, *Penaeus vannamei*, *Oreochromis niloticus*) to confirm STRONG-tier classifications are preserved, since the corpus uses inconsistent binomial conventions for these species.

### Scope of impact

This limitation fires only when (a) the user queries a binomial whose genus matches a different congeneric species in the corpus, AND (b) the congeneric is documented in the corpus, AND (c) the queried species is not. For the great majority of plausible queries (species whose genus appears only once in the literature; species in Tier 1 with full coverage), the issue does not arise. The Anguilla case is a genuine edge but a serious one because it interacts with the refusal list.

---

## L2. Concept-evidence gating distinguishes adjacency but not topical relevance

### Description

The `concept_evidence_check()` function in `rag_concepts.py` gates retrievals by requiring chunks to contain keywords from multiple concept families. For example, the `PAUSE_STORAGE_CONCEPT` requires at least two of three families to fire: an OBJECT family (floc, inoculum, seed community), an OPERATION family (preserve, store, reactivate, mother tank, immobilize), and a TEMPORAL family (between cycles, post-harvest, next stocking).

This mechanism successfully catches the most egregious RAG failure mode (a 0.9+ rerank score on a chunk that mentions "biofloc" once but is actually about something else). It does not, however, distinguish *conceptual adjacency* from *topical relevance*. A chunk that contains the word "stored" in the context of sample preparation for analysis (-20°C tissue storage) still matches the OPERATION family. A chunk that mentions "inoculum" while describing BFT startup procedures matches the OBJECT family. The combination passes the multi-family test, but the chunk is not actually about between-cycle preservation.

### Worked example

The Pause null-result probe (see `PAUSE_SCOPING_AND_REMOVAL.md`) found that the narrow query set yielded 2 STRONG, 3 MODERATE, 1 WEAK, and 2 NONE classifications. Per-chunk inspection via `probe_pause_recheck.py` showed that top-3 MATCH chunks in the STRONG-tier query were about sample storage, artificial substrate use, and generic experimental design — none about preservation operations. The tier counts overstated the corpus's topical support for the concept.

### Mitigation in the current system

The current pipeline pairs concept-evidence gating with two additional defenses: (a) per-chunk verdict inspection via `probe_pause_recheck.py`, which surfaces MATCH/MISS labels at every rank position for human review, and (b) hard-exclusion keywords on the `ConceptDefinition` that pre-filter chunks containing sample-prep storage patterns. The Pause removal decision was based on per-chunk inspection, not on tier counts alone.

### Recommended fix (deferred to Phase 2 or beyond)

Two complementary improvements:

1. **Chunk-quality heuristics in retrieval.** Downweight chunks that show signs of being paper introductions, keywords fields, or methods-section boilerplate (high keyword density relative to sentence count, presence of section markers like "INTRODUCTION" or "Keywords:," high numeric-token fraction). These chunks pass concept gating disproportionately and pollute high-rank positions.
2. **Topical-relevance gate above keyword co-occurrence.** Use an LLM call (low cost: short prompt, short completion, can be cached) to classify each surviving chunk as "directly addresses the concept" vs. "mentions concept-keywords in tangential context." Run only on the top-N reranked chunks to keep latency tractable.

### Scope of impact

This limitation affects any concept that the BFT corpus addresses only adjacent to its core topic. For the implemented modes (Startup, Maintenance, Troubleshoot) it does not bite because those operate on species-evidence gating, which is more constrained. The limitation is most acute for concepts the corpus does *not* directly document — which is precisely why Pause was removed rather than shipped with a workaround.

---

## L3. LLM output formatting is non-deterministic

### Description

The system uses LLM calls (DeepSeek V4 Flash, Claude Sonnet, Claude Opus, GPT-5.5, GPT-5.4-mini) for the user-facing response generation, with tier-specific system prompts that prescribe output shape (e.g., banner → paragraph → MONITORING → SOURCES). LLMs do not adhere to prescribed formatting deterministically. Repeated calls with identical inputs can produce: (a) the prescribed format exactly, (b) the prescribed format with surface variation (markdown bold appearing or absent, line spacing differing), or (c) formatting drift where sections are renamed or reordered.

Observed during validation: identical STRONG-tier carbon-dosing questions in Maintenance returned outputs with the banner formatted as plain text in one call and as markdown bold in another. The content was correct in both cases; only the formatting varied.

### Impact

For human users this is harmless — the information is present and parseable by eye. For downstream programmatic processing (e.g., extracting the tier label from response text, or computing format adherence rates for paper Results) this requires robust parsing that accepts surface variation rather than strict regex matching.

### Mitigation in the current system

The tier label is stored separately in the session history (not parsed from LLM output text) so internal logic does not depend on output format. The `validate_modes.py` test suite tests deterministic machinery only (species-evidence gating, emergency classifier, refusal-keyword matching), not LLM output adherence — by design, to avoid flaky tests.

### Not recommended for fix

This is a fundamental property of LLM systems, not a project-specific limitation. Future work could constrain output via structured-output APIs (JSON-mode generation) but this would significantly restrict response flexibility. Documenting the limitation is sufficient.

---

## L4. DeepSeek V4 Flash empty-output quirk

### Description

The DeepSeek V4 Flash backend (the default LLM in the system) returns empty output non-deterministically at all `max_tokens` values, not only at low values as initially expected. This appears to be a backend-side intermittent failure rather than a prompt-content issue (the same prompt may succeed on retry).

### Mitigation in the current system

All LLM-generation call sites in `rag_maintenance.py` (and the equivalent in `rag_startup.py` and `troubleshoot.py`) implement a retry-once pattern: if the first attempt returns empty or shorter than 50 characters, retry once; if the retry also fails, return a user-visible fallback message recommending the user switch to a different backend with `/model claude-sonnet`. This was validated during smoke testing.

### Scope of impact

In normal operation, this fires perhaps 1-5% of the time. The retry-once pattern catches it transparently; the user sees an "[MAINTENANCE WARNING]" diagnostic line in those cases but receives a complete answer.

---

## L5. Session state is in-memory only

### Description

Session state (conversation history, captured Maintenance state, last-retrieved chunks) lives in a Python dict in the running process. If the Python process exits or crashes, all session state is lost. The user must re-enter intake information.

### Mitigation in the current system

None. The CLI prototype scope does not require persistence.

### Recommended fix (Phase 2)

When the system is wrapped in a web server for deployed use, session state must be persisted to a database (SQLite for the prototype scope, PostgreSQL for production). This is a Phase 2 deliverable; see `WEB_PORTAL_ARCHITECTURE.md`.

---

## L6. Corpus is English-only and aquaculture-only

### Description

The corpus consists of approximately 504 English-language peer-reviewed BFT papers from 2000–2025, sourced via Web of Science. Practitioners working primarily in other languages (Vietnamese, Indonesian, Thai, Mandarin) or those with relevant experience from adjacent domains (activated sludge treatment, fermentation industry) are not represented.

### Implication

The system's answers reflect the published English BFT literature. Gaps in that literature appear as gaps in the system (e.g., the Pause null result). Practitioner knowledge that exists primarily in non-English literature or in non-published form (extension officer field guides, regional cooperative protocols) is not accessible to the system.

### Scope of paper

This is a scoping decision documented in the paper's Methods section. It is not a defect; it is an explicit boundary of the present work.

---

## How to use this document

When drafting the paper:

- **Methods section** — incorporate L1 (substring matching limitation) and L2 (concept-gating vs. topical relevance) as part of the system description. These are honest disclosures that strengthen the methodology section by demonstrating that edge cases were stress-tested.
- **Discussion section** — incorporate L2 as part of the Pause null-result discussion (cross-reference `PAUSE_SCOPING_AND_REMOVAL.md`).
- **Limitations subsection (within Discussion)** — incorporate L3 (LLM non-determinism), L4 (backend quirk handling), and L6 (corpus scope) as systematic limitations.
- **Future work** — incorporate the "Recommended fix" subsections of L1, L2, and L5 as Phase 2 anchor points.

Disclosure of these limitations does not weaken the paper. It demonstrates that the validation was thorough and that the boundaries of the system's claims are honestly drawn.
