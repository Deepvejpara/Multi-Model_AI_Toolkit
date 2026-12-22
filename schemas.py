"""
schemas.py — Pydantic v2 data models for GenAI PR 2: Multi-Provider AI Toolkit.
Covers Tasks 4, 5, 6, 7, 8, and 9 with strict validation, Field constraints,
Literal enums, and custom arithmetic validators.
"""

from typing import List, Literal, Optional, Any, Dict
from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Task 4: Text Transformation (Messy Notes -> Structured JSON)
# ---------------------------------------------------------------------------
class MessyNotesStructured(BaseModel):
    title: str = Field(..., min_length=3, max_length=120, description="Concise title summarizing the notes")
    summary: str = Field(..., min_length=10, description="2-3 sentence executive summary")
    action_items: List[str] = Field(..., min_length=1, description="Concrete next steps extracted from the notes")


# ---------------------------------------------------------------------------
# Task 6: Sentiment Analysis Model (supports English & Hinglish)
# ---------------------------------------------------------------------------
class SentimentResult(BaseModel):
    label: Literal["positive", "negative", "neutral", "mixed"] = Field(
        ..., description="Overall sentiment polarity of the message"
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")
    reasons: List[str] = Field(..., min_length=1, max_length=5, description="Key cues justifying the sentiment")


# ---------------------------------------------------------------------------
# Task 7 (Project 1): WhatsApp Reply Assistant
# ---------------------------------------------------------------------------
class ReplyOption(BaseModel):
    style_tag: str = Field(..., min_length=2, max_length=40, description="Short label e.g. Warm, Direct, Playful")
    reply_text: str = Field(..., min_length=2, description="Ready-to-send WhatsApp reply")


class WhatsAppReplyResponse(BaseModel):
    incoming_sentiment: SentimentResult
    replies: List[ReplyOption] = Field(
        ..., min_length=3, max_length=3, description="Exactly 3 distinct reply options"
    )


# ---------------------------------------------------------------------------
# Task 7: JSON Dataset Generator
# ---------------------------------------------------------------------------
class GeneratedDataset(BaseModel):
    dataset_name: str = Field(..., min_length=2, description="Descriptive name for the dataset")
    description: str = Field(..., min_length=5, description="Brief description of what the dataset represents")
    rows: List[Dict[str, Any]] = Field(..., min_length=1, description="Array of generated JSON objects")


# ---------------------------------------------------------------------------
# Task 7 (Project 2): Notes Quiz Maker
# ---------------------------------------------------------------------------
class MCQItem(BaseModel):
    question: str = Field(..., min_length=8, description="Question grounded strictly in the provided notes")
    options: List[str] = Field(..., min_length=4, max_length=4, description="Exactly 4 answer choices")
    correct_index: int = Field(..., ge=0, le=3, description="0-based index of the correct option (0..3)")
    explanation: str = Field(..., min_length=10, description="Short explanation referencing the source notes")


class QuizResponse(BaseModel):
    topic: str = Field(..., min_length=2)
    questions: List[MCQItem] = Field(..., min_length=1, max_length=20)


# ---------------------------------------------------------------------------
# Task 8: Story Image Creator (Chained Pipeline)
# ---------------------------------------------------------------------------
class StoryScene(BaseModel):
    scene_number: int = Field(..., ge=1, le=6)
    title: str = Field(..., min_length=3, max_length=80)
    narration: str = Field(..., min_length=20, description="2-4 sentences of story text for this page")
    image_prompt: str = Field(
        ...,
        min_length=25,
        description="Detailed visual prompt incorporating the consistent character description and art style",
    )


class StoryPlan(BaseModel):
    title: str = Field(..., min_length=3, max_length=100)
    art_style: str = Field(..., min_length=3, max_length=100)
    character_description: str = Field(
        ...,
        min_length=20,
        description="Canonical visual appearance of the protagonist repeated across every scene prompt",
    )
    scenes: List[StoryScene] = Field(..., min_length=3, max_length=4)


# ---------------------------------------------------------------------------
# Task 9: Vision AI — Image Describer, Document Analyzer, Comparison
# ---------------------------------------------------------------------------
class ImageDescription(BaseModel):
    brief: str = Field(..., min_length=10, description="1-sentence overview")
    detailed: str = Field(..., min_length=30, description="Rich paragraph describing objects, layout, colors, text")
    technical: str = Field(..., min_length=20, description="Composition, lighting, typography or visual structure")
    alt_text: str = Field(..., min_length=10, max_length=180, description="Concise accessibility alt-text")


class DocumentQA(BaseModel):
    question: str = Field(..., min_length=5)
    answer: str = Field(..., min_length=2)


class DocumentAnalysis(BaseModel):
    document_type: str = Field(..., description="e.g., ticket, menu, marksheet, receipt, chart")
    key_facts: List[str] = Field(..., min_length=3, description="Bullet list of extracted key facts")
    qa_pairs: List[DocumentQA] = Field(..., min_length=3, max_length=3, description="3 grounded Q&A pairs")


class ImageComparison(BaseModel):
    similarities: List[str] = Field(..., min_length=1)
    differences: List[str] = Field(..., min_length=1)
    summary: str = Field(..., min_length=15)


# ---------------------------------------------------------------------------
# Task 9 (Project 3): Invoice Extractor with Arithmetic Validators
# ---------------------------------------------------------------------------
class InvoiceLineItem(BaseModel):
    description: str = Field(..., min_length=1)
    quantity: float = Field(..., gt=0)
    unit_price: float = Field(..., ge=0)
    line_total: float = Field(..., ge=0)

    @model_validator(mode="after")
    def verify_line_math(self) -> "InvoiceLineItem":
        expected = round(self.quantity * self.unit_price, 2)
        if abs(expected - self.line_total) > 0.01:
            raise ValueError(
                f"Line item '{self.description}' mismatch: "
                f"qty({self.quantity}) * unit_price({self.unit_price}) = {expected}, got {self.line_total}"
            )
        return self


class Invoice(BaseModel):
    vendor: str = Field(..., min_length=1, description="Seller or company name")
    invoice_number: str = Field(..., min_length=1, description="Unique invoice ID")
    date: str = Field(..., min_length=4, description="Invoice date (YYYY-MM-DD preferred)")
    currency: str = Field(default="USD", min_length=1, max_length=10, description="Currency code e.g. USD, INR, EUR")
    line_items: List[InvoiceLineItem] = Field(..., min_length=1)
    subtotal: float = Field(..., ge=0)
    tax: float = Field(..., ge=0)
    total: float = Field(..., ge=0)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, v: str) -> str:
        return v.strip().upper()

    @model_validator(mode="after")
    def verify_invoice_totals(self) -> "Invoice":
        calc_subtotal = round(sum(item.line_total for item in self.line_items), 2)
        if abs(calc_subtotal - self.subtotal) > 0.01:
            raise ValueError(
                f"Subtotal mismatch: sum of line_items ({calc_subtotal:.2f}) != subtotal ({self.subtotal:.2f})"
            )
        calc_total = round(self.subtotal + self.tax, 2)
        if abs(calc_total - self.total) > 0.01:
            raise ValueError(
                f"Total mismatch: subtotal ({self.subtotal:.2f}) + tax ({self.tax:.2f}) = "
                f"{calc_total:.2f} != total ({self.total:.2f})"
            )
        return self


class InvoiceExtractionRaw(BaseModel):
    """Permissive fallback schema used to capture raw extraction for human review when strict math fails."""
    vendor: str = ""
    invoice_number: str = ""
    date: str = ""
    currency: str = "USD"
    line_items: List[Dict[str, Any]] = Field(default_factory=list)
    subtotal: float = 0.0
    tax: float = 0.0
    total: float = 0.0
    needs_human_review: bool = True
    review_reason: str = ""
