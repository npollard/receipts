# Retry Strategies

`ReceiptParser.parse_with_validation_driven_retry` makes one parse, then up to **2 retries**,
tried in this order while retries are left:

| Strategy | Trigger | Description |
|----------|---------|-------------|
| **LLM Self-Correction** | Small/medium errors | Send original text + error back to LLM with correction prompt |
| **RAG + Focused Context** | Medium/large errors | Re-parse with the lines that look like totals or prices pulled out first |
| **OCR Fallback** | OCR quality < 0.25 (`LOW_OCR_QUALITY`), and the OCR text didn't already come from Vision | Re-extract with OpenAI Vision, then re-parse |

Severity comes from the validation error: a total/item-sum mismatch under $1.00 is small, up to
$5.00 medium, above that large; a missing field counts as medium, and so does a total not
printed in the OCR text (below). An empty extraction (no items or total) is retried only through
OCR Fallback, so with good OCR text it is not retried.

**Grounded total.** Every attempt's total must be an amount printed in the OCR text it was parsed
from (the Vision re-OCR text for OCR Fallback): `domain/validation/grounding.py`
(`amounts_in_text`, `total_is_grounded`). Otherwise the attempt is invalid, "Total … not found in
OCR text". This stops a retry from making the items add up by changing the total or dropping an
item. The retry prompts also say so: the printed total is the ground truth; fix item prices,
missing items, savings or deposits instead.

## Result

The first valid attempt is returned. Otherwise the best attempt is kept (`attempt_rank`): a
valid one, then (among attempts with items and a total) one whose total is printed in the OCR
text, then the smallest gap between total and item sum, then the most items; a later attempt replaces an earlier one only if it ranks strictly better.

`ValidationService.validate_receipt` then decides the outcome:

- **success**: valid, with at least one item and a total → saved
- **partial**: invalid, but with items or a non-zero total → saved for review
- **failure**: anything else (e.g. no items and a zero or missing total) → not saved

Token usage is **accumulated across all attempts**, Vision OCR calls included, and goes into
the image's estimated cost and its `processing_runs` row.
