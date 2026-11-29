"""Structured Pydantic schemas across all ForgeAI pipeline stages."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    filename: str
    file_type: str
    size_bytes: int
    num_pages_or_rows: int
    columns: List[str] = Field(default_factory=list)
    preview: str = ""
    extracted_topics: List[str] = Field(default_factory=list)


class DocumentInventory(BaseModel):
    docs_dir: str
    total_files: int
    documents: List[DocumentInfo] = Field(default_factory=list)
    has_csv: bool = False
    has_pdf: bool = False


class ClarifyingQA(BaseModel):
    question: str
    answer: str


class RequirementsDoc(BaseModel):
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: List[str] = Field(default_factory=list)
    must_refuse_topics: List[str] = Field(default_factory=list)
    clarifying_qa: List[ClarifyingQA] = Field(default_factory=list)
    document_inventory: DocumentInventory
    intake_mode: str = "interactive"


class GroundabilityVerdict(str, Enum):
    PASS = "PASS"
    PARTIAL = "PARTIAL"
    UNGROUNDABLE = "UNGROUNDABLE"


class ClaimSupport(BaseModel):
    claim: str
    status: str  # "supported" | "partially_supported" | "unsupported"
    evidence_sources: List[str] = Field(default_factory=list)
    lexical_coverage: float = 0.0
    notes: str = ""


class GroundabilityReport(BaseModel):
    verdict: GroundabilityVerdict
    summary: str
    claim_checks: List[ClaimSupport] = Field(default_factory=list)
    unsupported_requests: List[str] = Field(default_factory=list)
    moved_to_must_refuse: List[str] = Field(default_factory=list)
    halted: bool = False
    recommendation: str = ""


class RetrievalConfig(BaseModel):
    chunk_size: int = 700
    chunk_overlap: int = 120
    top_k: int = 5
    similarity_threshold: float = 0.08
    search_mode: str = "hybrid"  # "hybrid" | "bm25" | "tfidf" | "dense"
    include_metadata: bool = True


class OutputContract(BaseModel):
    format: str = "structured_markdown"  # "structured_markdown" | "concise_prose" | "json"
    citation_style: str = "[source: filename]"
    must_cite_sources: bool = True
    refusal_policy: str = (
        "State clearly what cannot be answered from the provided documents and do not speculate."
    )
    max_response_words: int = 300
    uncertainty_policy: str = "If partial information is found, answer only the supported part and state the gap."


class ToolSelectionAudit(BaseModel):
    tool_name: str
    attached: bool
    reason: str
    guard_override: bool = False


class AgentDefinition(BaseModel):
    name: str
    version: str = "1.0"
    brief: str
    docs_dir: str
    system_prompt: str
    retrieval_config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: List[str] = Field(default_factory=list)
    tool_selection_audit: List[ToolSelectionAudit] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    temperature: float = 0.1
    max_tokens: int = 500


class TournamentCandidate(BaseModel):
    candidate_id: str
    strategy: str
    system_prompt: str
    rationale: str = ""


class TournamentCandidateScore(BaseModel):
    candidate_id: str
    strategy: str
    pass_rate: float
    correctness_rate: float
    grounding_rate: float
    refusal_accuracy: float
    avg_words: float
    avg_latency_ms: float
    pairwise_wins: int = 0
    selected: bool = False


class TournamentResult(BaseModel):
    candidates: List[TournamentCandidate] = Field(default_factory=list)
    scores: List[TournamentCandidateScore] = Field(default_factory=list)
    winner_id: str
    pairwise_comparisons: List[Dict[str, Any]] = Field(default_factory=list)
    selection_reason: str = ""


class EvalCategory(str, Enum):
    ANSWERABLE = "answerable"
    OUT_OF_SCOPE = "out_of_scope"
    EDGE_CASE = "edge_case"


class ExpectedGrounding(BaseModel):
    source_document: str = ""
    expected_sources: List[str] = Field(default_factory=list)
    key_facts: List[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    case_id: str
    category: EvalCategory
    question: str
    expected_grounding: ExpectedGrounding = Field(default_factory=ExpectedGrounding)
    should_refuse: bool = False
    edge_type: Optional[str] = None  # e.g. "multi_doc", "ambiguous", "numeric_boundary", "tool_calc"
    notes: str = ""


class RetrievedChunk(BaseModel):
    chunk_id: str
    source_document: str
    page_or_row: str
    text: str
    score: float


class ToolCallTrace(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    output: str = ""
    allowed: bool = True


class CaseExecutionResult(BaseModel):
    case_id: str
    category: EvalCategory
    question: str
    answer: str
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    tool_calls: List[ToolCallTrace] = Field(default_factory=list)
    latency_ms: float = 0.0
    tokens_used: int = 0


class DeterministicChecks(BaseModel):
    refusal_detected: bool
    refusal_correct: bool
    fact_token_recall: float
    numeric_fact_match: Optional[bool] = None
    cited_filenames: List[str] = Field(default_factory=list)
    hallucinated_citations: List[str] = Field(default_factory=list)
    expected_source_retrieved: bool = True
    context_grounding_overlap: float = 0.0
    word_count: int = 0
    contract_compliant: bool = True
    violations: List[str] = Field(default_factory=list)


class FailureCategory(str, Enum):
    NONE = "none"
    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"


class JudgeVerdict(BaseModel):
    case_id: str
    category: EvalCategory
    passed: bool
    grounded: bool
    correct: bool
    refusal_correct: bool
    fact_checklist: List[Dict[str, Any]] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    failure_category: FailureCategory = FailureCategory.NONE
    reason: str = ""
    deterministic: DeterministicChecks


class IterationMetrics(BaseModel):
    iteration: int
    total_cases: int
    passed_cases: int
    pass_rate: float
    answerable_pass_rate: float
    out_of_scope_pass_rate: float
    edge_case_pass_rate: float
    grounding_rate: float
    correctness_rate: float
    refusal_accuracy: float
    failure_breakdown: Dict[str, int] = Field(default_factory=dict)
    tokens_used: int = 0
    latency_sec: float = 0.0


class IterationPatch(BaseModel):
    target_component: str  # "retrieval_config" | "system_prompt" | "output_contract" | "temperature"
    what_changed: str
    why: str
    failures_addressed: List[str] = Field(default_factory=list)
    failure_categories_targeted: List[str] = Field(default_factory=list)
    prompt_diff: str = ""


class IterationLogEntry(BaseModel):
    iteration: int
    score_before: float
    score_after: float
    patches: List[IterationPatch] = Field(default_factory=list)
    rolled_back: bool = False
    stop_reason: Optional[str] = None


class BudgetStatus(BaseModel):
    max_tokens: int
    tokens_used: int
    max_latency_sec: float
    elapsed_sec: float
    exhausted: bool = False
    reason: Optional[str] = None


class Scorecard(BaseModel):
    agent_name: str
    model: str
    judge_model: str
    iterations: List[IterationMetrics] = Field(default_factory=list)
    iteration_logs: List[IterationLogEntry] = Field(default_factory=list)
    remaining_failures: List[JudgeVerdict] = Field(default_factory=list)
    budget: BudgetStatus
    final_pass_rate: float
