# Session and voter linking: data feasibility, value, and compliance

Written 2026-12-05. Research only. **Nothing in this document is used in v1, v2, or any submission.**
Scripts: `e22_session_feasibility.py`, `e22_link_value.py`.
Results: `results/e22_session_feasibility.json`, `results/e22_link_value_prompt_group.json`, `results/e22_link_value_fingerprint.json`.

## 1. The question

Earlier work (round 3) found a strong per-prompt latent. The intraclass correlation of v1's residuals within a prompt group is 0.23 for `tie` and 0.32 for `both_bad`. Battles on the same prompt agree on their vote more than the features can explain. Most likely the same user is re-asking and voting in a consistent style, or the prompt itself is unanswerable.

"Session linking" means connecting a competition row to other battles from the same user or prompt, and using what is known about those battles. Two kinds of link are possible in principle:

- **Order or identity links:** user id, timestamp, turn index, or neighbours in file order.
- **Content links:** the same prompt appears elsewhere.

## 2. What links exist in the data (label-free checks)

| Check | Result |
|---|---|
| User id, session id, timestamp, or turn column in either file | **None.** The only id columns are `id` (training) and `row_id` (competition). |
| Training `id` format | Random UUIDv4. It carries no time or session information. |
| Competition `row_id` | Exactly `0 … 26131`. It is a re-index and carries no information. |
| Do neighbouring rows in the competition file share a prompt fingerprint? | 3.8e-5 observed vs 4.5e-5 expected under a random order (ratio 0.85). **No order structure.** |
| Do neighbouring rows in train+val share a prompt? | 0 observed vs 1.6e-5 expected. **No order structure.** |
| Do neighbouring train+val rows with *different* prompts agree on the vote? | Agreement 0.3034 vs 0.3042 expected by chance. P(tie/both_bad \| previous row tie/both_bad) is 0.2685, and 0.2688 otherwise. **No voter-history signal in file order.** |

**Conclusion:** voter or session history in the usual sense (who voted, and in what sequence) cannot be recovered from these files. The files are shuffled and anonymised. The only possible link is by content: rows with identical prompt features.

How good is a content link? The 54 `prompt_*`/`cat_*` columns form a fingerprint. Within train+val, where the true prompt group is known:

- 22.1% of rows share their fingerprint with another row. Only 10.4% of rows have a truly recurring prompt.
- Among a row's fingerprint mates, 37% have the same prompt on average (52% for prompts over five words). Short prompts such as "hi" collide by chance.
- 89% of true same-prompt pairs have the same fingerprint.

Across files (a count only, no labels):

- 5.4% of competition rows have a fingerprint that also occurs in train+val.
- 3.6% have one if prompts of five words or fewer are excluded.

Given the precision above, roughly 2–3% of competition rows plausibly share a prompt with the labelled data. This fits the rules' statement that the competition rows are *new battles*: prompts may recur, but battles do not.

## 3. What a link would be worth (simulated inside train+val, own labels only)

The setup:

- For each row with mates, add the leave-one-out mean vote of its mates to v1's out-of-fold probabilities.
- A small stacker (multinomial logistic regression) learns how to combine the two.
- Evaluation uses the project's grouped 5-fold split. Class weights are nested, and the confidence interval comes from a paired prompt-group bootstrap (B = 500).
- No competition data is used.

| Link key | Rows with mates | macro-F1, v1 only | macro-F1, + mate votes | Difference [95% CI] | F1 tie | F1 both_bad |
|---|---|---|---|---|---|---|
| True prompt group (perfect link) | 8,142 (10.4%) | 0.365 | 0.457 | **+0.092 [+0.077, +0.107]** | 0.266 → 0.380 | 0.331 → 0.513 |
| Feature fingerprint (realistic link) | 17,358 (22.1%) | 0.376 | 0.409 | **+0.033 [+0.025, +0.042]** | 0.237 → 0.291 | 0.292 → 0.364 |

This is the largest effect found in the project for the minority classes. It confirms the missing-information diagnosis from round 4: a large share of what predicts `tie` and `both_bad` is a property of the prompt and its user, not of the two responses.

The overall value for the competition is small, because only about 5% of competition rows can be linked at all. A rough bound is 0.054 × 0.033 ≈ **+0.002 macro-F1** for fingerprint links. Perfect links on the ~2–3% of rows with a true shared prompt give a similar figure. This is below the leaderboard noise of one submission (SD 0.0058). Macro-F1 is not exactly additive over rows, so treat this as an order of magnitude.

## 4. Compliance analysis

### Rules in the notebook

Cell 167, rule 1: the same protocol, a fixed grouped split, `SEED = 42`, only table features or features built from these columns, and no model names.

Cell 167, rule 2: all choices on train or validation, and the leaderboard is not used as validation.

Cell 167, evaluation criteria: the method must have no data leakage.

Cell 175 says:

- The competition rows are new battles that are not in the training or validation data.
- The original id is replaced by `row_id`.
- The labels of the competition file must not be found or reconstructed from any source.

### Three tiers of linking

| Tier | What it uses | Status |
|---|---|---|
| **0. Within-file repeat count** (v2's `clu_n_other`) | Competition features only. No labels, no cross-file link. | Already used in v2. Transductive (a row's value depends on other rows of the same file), but label-free. Built "from these columns". Low risk. |
| **1. Label-free cross-file indicator** (e.g., "this prompt fingerprint occurs in the training data") | Features of both files. No labels. | Gray. No label is used, but the feature exists only because the competition file overlaps the training file. Grouped CV cannot estimate its effect honestly, because the grouped split removes this overlap by design. Expected value ≈ 0. **Not recommended.** |
| **2. Label transfer** (the votes of linked training battles as a feature or prior for a competition row) | Training labels attached to competition rows through content matching. | **Treat as prohibited** unless the instructor explicitly allows it. Reasons below. |

### Why tier 2 should be treated as prohibited

1. **It defeats the protocol's own definition of leakage.** The project splits by prompt group specifically so that information about a prompt cannot cross from training to evaluation. Tier 2 moves exactly that information across the train/competition boundary. Applied to the notebook's own test split, it would be leakage by the project's definition. There is no reason to judge it differently on the competition file.
2. **It cannot be selected on train/validation under the protocol.** Under the fixed grouped split its effect is zero by construction. The simulation above needed a different evaluation (mates inside the same fold). The only place its real effect would show is the leaderboard, which rule 2 forbids as a validation set.
3. **It is not a table feature of the row.** It is built from the `winner` column of other rows. Rule 1 allows features built from the table's columns, and `winner` is the target, not an input.
4. **It comes close to "reconstructing labels from a source."** The linked training votes are not the competition row's own label, since the battles are new. But the purpose of the feature is to infer that label from the same user's or prompt's other recorded votes. A strict reading of cell 175 covers this.
5. **Fairness:** the competition is individual and ranks people on the hidden part. A method that profits from cross-split prompt overlap measures access to overlap, not modelling.

### What remains legitimate

- The finding itself is legitimate and valuable: the vote depends on a prompt/user latent that response features cannot see.
- So is the training-side use of grouped structure. Examples are hierarchical models or random effects estimated within training, and the residual-correlation analysis already in the project.
- Reporting the simulated ceiling (section 3) is legitimate, because it uses only our own labels inside train+val.

## 5. Recommendation

- Do not use tier 1 or tier 2 in the official pipeline or any submission. Tier 0 stays as it is (v2).
- If you want a definitive ruling, ask the instructor a concrete question. A draft:

  > In §7 we found that battles on the same prompt strongly agree on tie/both_bad. About 5% of rows in `test_features.csv` have prompt features identical to rows in the training data. Is it allowed to use the training votes of such matching rows as a feature for the competition prediction? (We have not used it. In our own grouped-CV simulation it would add about +0.002 macro-F1 overall.)

  Persian version:

  > در بخش ۷ دیدیم battleهایی که پرامپت یکسان دارند در `tie` و `both_bad` به‌شدت هم‌رأی‌اند. حدود ۵٪ ردیف‌های `test_features.csv` ویژگی‌های پرامپت کاملاً یکسانی با ردیف‌هایی از داده آموزش دارند. آیا مجاز است رأی‌های آموزشی این ردیف‌های هم‌پرامپت را به‌عنوان ویژگی در پیش‌بینی مسابقه به کار ببریم؟ (استفاده نکرده‌ایم؛ در شبیه‌سازی grouped-CV خودمان اثر کلی حدود +0.002 macro-F1 است.)

- Even if the answer is yes, the expected gain is below leaderboard noise. The research value lies in the finding in section 3, not in the leaderboard.

## 6. Limitations

- The simulation measures mates *within* train+val. Competition battles may come from a later period or a different sampling, and their link to training mates could be weaker. The cross-file gain could therefore be lower than estimated.
- The fingerprint can only see what the 54 columns encode. Two different prompts with identical counts are indistinguishable, which is why the realistic link is much weaker than the perfect one.
- The stacker is deliberately small. A richer model could extract somewhat more from mate votes, but this would not change the conclusion about overall value.
