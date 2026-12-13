# Tool-use extension (pilot seeds 100-102, K = 5)

Mean over 3 seeds (SD). Dev is primary; test is exploratory.

## Accuracy on dev

| Editor | LLM only | Num → LLM | LLM → Num | (Numerical only) |
|---|---|---|---|---|
| No tools (pilot) | 0.6334 (0.0095) | 0.6728 (0.0057) | 0.6732 (0.0143) | 0.6716 (0.0024) |
| Calculator | 0.6495 (0.0178) | 0.6747 (0.0007) | 0.6804 (0.0048) | 0.6716 (0.0024) |
| Calculator + dot() | 0.6407 (0.0118) | 0.6797 (0.0088) | 0.6827 (0.0096) | 0.6716 (0.0024) |
| numpy + math | 0.6479 (0.0289) | 0.6724 (0.0035) | 0.6923 (0.0098) | 0.6716 (0.0024) |

## Accuracy on test

| Editor | LLM only | Num → LLM | LLM → Num | (Numerical only) |
|---|---|---|---|---|
| No tools (pilot) | 0.6335 (0.0091) | 0.6495 (0.0055) | 0.6659 (0.0088) | 0.6498 (0.0008) |
| Calculator | 0.6401 (0.0030) | 0.6515 (0.0008) | 0.6670 (0.0088) | 0.6498 (0.0008) |
| Calculator + dot() | 0.6401 (0.0049) | 0.6560 (0.0082) | 0.6637 (0.0082) | 0.6498 (0.0008) |
| numpy + math | 0.6416 (0.0220) | 0.6509 (0.0073) | 0.6734 (0.0018) | 0.6498 (0.0008) |

## Accuracy on feedback

| Editor | LLM only | Num → LLM | LLM → Num | (Numerical only) |
|---|---|---|---|---|
| No tools (pilot) | 0.6823 (0.0163) | 0.7865 (0.0316) | 0.7786 (0.0296) | 0.7266 (0.0078) |
| Calculator | 0.6719 (0.0620) | 0.7604 (0.0316) | 0.7734 (0.0078) | 0.7266 (0.0078) |
| Calculator + dot() | 0.6536 (0.0119) | 0.7708 (0.0239) | 0.7812 (0.0207) | 0.7266 (0.0078) |
| numpy + math | 0.6849 (0.0325) | 0.7760 (0.0163) | 0.7917 (0.0163) | 0.7266 (0.0078) |

## Feedback cross-entropy (what the editor optimises)

| Editor | LLM only | Num → LLM |
|---|---|---|
| No tools (pilot) | 0.5172 | 0.5077 |
| Calculator | 0.5376 | 0.5135 |
| Calculator + dot() | 0.5320 | 0.5048 |
| numpy + math | 0.5200 | 0.5048 |

## Num → LLM: examples corrected / introduced vs numerical only (sum over seeds)

| Editor | feedback | dev | test |
|---|---|---|---|
| No tools (pilot) | +25 / −2 | +43 / −40 | +88 / −90 |
| Calculator | +17 / −4 | +27 / −19 | +68 / −59 |
| Calculator + dot() | +29 / −12 | +74 / −53 | +188 / −154 |
| numpy + math | +23 / −4 | +34 / −32 | +81 / −75 |

## LLM → Num early learning (dev acc at AdamW step)

| Editor | 0 | 50 | 100 | 200 | 1000 |
|---|---|---|---|---|---|
| No tools (pilot) | 0.633 | 0.635 | 0.639 | 0.652 | 0.673 |
| Calculator | 0.649 | 0.654 | 0.661 | 0.667 | 0.680 |
| Calculator + dot() | 0.641 | 0.645 | 0.650 | 0.664 | 0.683 |
| numpy + math | 0.648 | 0.667 | 0.670 | 0.679 | 0.692 |

## Editor behaviour and cost (30 rounds per editor)

| Editor | accepted / rejected / invalid | tool calls per round | tool errors | flagged calls | output tokens per round | wall s per round | cost |
|---|---|---|---|---|---|---|---|
| No tools (pilot) | 29 / 1 / 0 | 0.0 | 0 | 0 | 2247 | 21 | $7.03 |
| Calculator | 30 / 0 / 0 | 1.1 | 9 | 0 | 2700 | 193 | $8.90 |
| Calculator + dot() | 30 / 0 / 0 | 0.8 | 0 | 0 | 2769 | 27 | $7.73 |
| numpy + math | 30 / 0 / 0 | 2.4 | 14 | 3 | 2869 | 152 | $8.72 |

## Per-seed dev accuracy

| Editor | seed | LLM only | Num → LLM | LLM → Num |
|---|---|---|---|---|
| No tools (pilot) | 100 | 0.6411 | 0.6766 | 0.6617 |
| No tools (pilot) | 101 | 0.6227 | 0.6755 | 0.6686 |
| No tools (pilot) | 102 | 0.6365 | 0.6663 | 0.6892 |
| Calculator | 100 | 0.6296 | 0.6755 | 0.6858 |
| Calculator | 101 | 0.6640 | 0.6743 | 0.6789 |
| Calculator | 102 | 0.6548 | 0.6743 | 0.6766 |
| Calculator + dot() | 100 | 0.6376 | 0.6720 | 0.6778 |
| Calculator + dot() | 101 | 0.6307 | 0.6778 | 0.6766 |
| Calculator + dot() | 102 | 0.6537 | 0.6892 | 0.6938 |
| numpy + math | 100 | 0.6147 | 0.6755 | 0.6812 |
| numpy + math | 101 | 0.6663 | 0.6732 | 0.6961 |
| numpy + math | 102 | 0.6628 | 0.6686 | 0.6995 |
