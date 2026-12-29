# Retry Strategies

`ReceiptParser.parse_with_validation_driven_retry` makes one parse, then up to **2 retries**,
tried in this order while retries are left:

| Strategy | Trigger | Description |
|----------|---------|-------------|
| **LLM Self-Correction** | Small/medium errors | Send original text + error back to LLM with correction prompt |
| **RAG + Focused Context** | Medium/large errors | Re-parse with the lines that look like totals or prices pulled out first |
| **OCR Fallback** | OCR quality < 0.25 (`LOW_OCR_QUALITY`), and the OCR text didn't already come from Vision | Re-extract with OpenAI Vision, then re-parse |

Severity comes from the validation error: a total/item-sum mismatch under $1.00 is small, up to
$5.00 medium, above that large; a missing field counts as medium. An empty extraction (no items
or total) is retried only through OCR Fallback, so with good OCR text it is not retried.

## Result

The first valid attempt is returned. Otherwise the best attempt is kept (`attempt_rank`): a
valid one, then the smallest gap between total and item sum (among attempts with items), then
the most items; a later attempt replaces an earlier one only if it ranks strictly better.

`ValidationService.validate_receipt` then decides the outcome:

- **success**: valid, with at least one item and a total → saved
- **partial**: invalid, but with items or a non-zero total → saved for review
- **failure**: anything else (e.g. no items and a zero or missing total) → not saved

Token usage is **accumulated across all attempts**, Vision OCR calls included, and goes into
the image's estimated cost and its `processing_runs` row.
