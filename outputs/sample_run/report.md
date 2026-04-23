# Lab 16 Benchmark Report

## Metadata
- Dataset: hotpot_100.json
- Mode: real
- Records: 200
- Agents: react, reflexion

## Summary
| Metric | ReAct | Reflexion | Delta |
|---|---:|---:|---:|
| EM | 0.87 | 1.0 | 0.13 |
| Avg attempts | 1 | 1.14 | 0.14 |
| Avg token estimate | 367.73 | 482.37 | 114.64 |
| Avg latency (ms) | 3306.02 | 4612.81 | 1306.79 |

## Failure modes
```json
{
  "react": {
    "none": 87,
    "wrong_final_answer": 13
  },
  "reflexion": {
    "none": 100
  },
  "overall": {
    "none": 187,
    "wrong_final_answer": 13
  }
}
```

## Extensions implemented
- structured_evaluator
- reflection_memory
- benchmark_report_json

## Discussion
This benchmark compares a single-shot ReAct-style answerer against a multi-attempt Reflexion loop on HotpotQA. In practice, the reflection memory is most helpful when the first answer misses a bridge entity, stops after only one hop, or commits too early to a plausible but wrong person, place, or date. The evaluator can recover some of that loss by feeding a targeted failure explanation into the next attempt, but the tradeoff is higher latency and more total token use. The remaining errors usually come from retrieval gaps inside the provided context, evaluator false negatives or false positives, and cases where the model keeps rephrasing the same incorrect chain of thought instead of changing strategy.
