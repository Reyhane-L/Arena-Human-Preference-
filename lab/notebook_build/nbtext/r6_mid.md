<div dir="ltr" style="text-align: left">

### 7.6.3 Is there voter or session structure to exploit? (E22, E23)

The cell below checks, with no competition label, whether the data carry any user, session or order information. Results (v1 context; the checks do not depend on the model):

- **There is none.** Neither file has a user, session, timestamp or turn column. Training `id`s are random UUIDs and the competition `row_id` is just 0…26131. Both files are shuffled: neighbouring rows share a prompt at about 0.85× the random-order rate, and neighbouring rows with different prompts agree on the vote at chance (0.3034 vs 0.3042).
- **Only content links exist (identical prompt features).** The 54 prompt/category columns identify a prompt imperfectly: on average 37% of a row's fingerprint mates share its prompt (52% for prompts over five words); counted over all pairs the precision is only 0.13, because a few very common short prompts create huge collision groups (recall is 0.89). 5.4% of competition rows have a fingerprint that also occurs in train+val (3.6% above five words).

**Value of such a link, measured inside train+val with our own labels only** (grouped CV; a small stacker adds the other battles' mean vote to v1's out-of-fold probabilities; paired bootstrap):

| Link | Rows with mates | macro-F1: v1 → + mates' votes | Difference [95% CI] | tie F1 | both_bad F1 |
|---|---|---|---|---|---|
| True prompt group | 10.4% | 0.365 → 0.457 | **+0.092 [+0.077, +0.107]** | 0.266 → 0.380 | 0.331 → 0.513 |
| 54-column fingerprint | 22.1% | 0.376 → 0.409 | **+0.033 [+0.025, +0.042]** | 0.237 → 0.291 | 0.292 → 0.364 |

This is the strongest effect found for the minority classes, and it confirms that a large part of `tie` and `both_bad` is a property of the prompt or the voter. **It was not used.** Transferring training votes to competition rows would defeat the grouped-split protocol, cannot be validated without the leaderboard (rule 2 of §7), is not a feature of the row, and comes close to reconstructing labels from another source (§7.4). With only about 5% of competition rows linkable, the overall gain would be about +0.002, below the leaderboard noise. `SESSION_LINKING_COMPLIANCE.md` documents the analysis and a question for the instructor.

**E23, the label-free version.** Blend each row's v1 probabilities with the model's *predictions* for its fingerprint mates in the same file (same transductive status as v2's repeat count; strength chosen nested). Result: macro-F1 **+0.0002 [−0.0003, +0.0006]** (full smoothing) and +0.0000 [−0.0003, +0.0003] (tie/both_bad only). The mates' *votes* add +0.03 to +0.09 while the model's *predictions* for them add nothing, so what the battles of a prompt share is not in the table's features at all.

</div>
