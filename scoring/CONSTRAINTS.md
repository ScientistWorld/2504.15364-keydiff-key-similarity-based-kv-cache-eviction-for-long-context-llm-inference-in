# Scientist Constraints

## Model
The scientist must use Qwen2.5-1.5B-Instruct (approximately 1.5B parameters) as the base model.
- Architecture: Qwen2.5 with GQA attention (2 KV heads)
- Pretrained weights: `Qwen/Qwen2.5-1.5B-Instruct` from HuggingFace (available in shared/models/)
- No modifications to the model weights or architecture (no fine-tuning)
- The scientist may NOT use Llama 3.1-8B-Instruct or other larger models — the constraint is specifically small-class models

## Data
The scientist must evaluate on the LongBench benchmark (`THUDM/LongBench` on HuggingFace).
- Use only the test split of each LongBench task
- Use the same task subset as this paper: English tasks (NarrativeQA, Qasper, MultiFieldQA-en, HotpotQA, 2WikiMQA, Musique, GovReport, QMSum, MultiNews, TREC, TriviaQA, SAMSum, PassageCount, PassageRetrieval-en, LCC, RepoBench-P)
- The scientist may NOT use proprietary or additional datasets beyond LongBench

## Evaluation Protocol
- Block-wise prompt processing with block size B=128 (same as paper)
- Greedy decoding (temperature=0) for generation
- Maximum new tokens: 128
- Cache budgets to evaluate: 2K, 4K, 6K, 8K
- Metrics: per-task metrics as defined by LongBench (ROUGE-L for summarization, F1 for QA, accuracy for retrieval/count tasks)

## Eviction Method
The eviction policy must be KV cache eviction based on key similarity (not attention-based).
- The scientist may NOT use attention scores as the eviction criterion
- Methods like H2O, TOVA, SnapKV are baselines for comparison, not targets to improve
- Any proposed improvement must use key geometry/cimilarity as the primary eviction signal

## Compliance Checklist
- [ ] Model is Qwen2.5-1.5B-Instruct (approximately 1.5B params), not a larger model
- [ ] Evaluation on LongBench benchmark only (no external datasets)
- [ ] Block size B=128 for prompt processing
- [ ] Greedy decoding (temperature=0)
- [ ] Eviction policy uses key similarity, not attention scores
- [ ] Cache budget is respected throughout all inference steps
