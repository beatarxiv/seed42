# Who should we ask a third time?

Imagine showing four people the same mug on two different days. Each
time you ask, “Would you buy this mug for $5?” You can ask just one of
them a third time. Whose answer would help you most in choosing between
two explanations for why people give the same answer twice?

We invented one example of each possible pair of answers. Row 2, for
instance, represents someone who said no on the first day and yes on
the second. Two programs can agree on how likely this pair is and still
give different chances for the third answer. That disagreement tells us
where a follow-up could help.

An agent can use the same idea to identify a useful measurement. Another
can look for it in an archive, a supplement or a new experiment.

## Try it

The website offers both JSON inputs alongside this guide. From the root of a
[Seed42 checkout](https://github.com/beatarxiv/seed42), run the comparison.
The second invocation shows what you would learn if the person in row 2
said yes again.

```sh
target=benchmarks/synthetic/decisions.target.json
study=benchmarks/synthetic/decisions.questions.json
python3 -m seed42.questions "$target" "$study"
python3 -m seed42.questions "$target" "$study" --reveal 2 Yes --json
```

We chose both programs in `decisions.questions.json` to illustrate the
comparison. Other programs could explain the four records too.

- **Mixture** gives each person a fixed chance of saying yes, either 90% or
  10%, with equal odds. Answers are independent given that chance.
- **Memory** starts each person with a fair coin flip. Each subsequent answer
  repeats the preceding answer with probability 82%.

For each possible triple the first program counts yes answers in `k` and
returns `9**k + 9**(3-k)`. The second counts consecutive matches in `k`
and returns `41**k * 9**(2-k)`. Normalizing these masses gives the two joint
distributions. The mixture sums over both possible types. No type labels
were observed.

Both programs assign probabilities 41%, 9%, 9% and 41% to No-No, No-Yes,
Yes-No and Yes-Yes. Each program costs 192 bits. Any number of independent
pairs leaves their relative weights unchanged. A third answer is different.

| First two answers | Mixture predicts yes | Memory predicts yes | Pooled | Expected gain in bits |
| --- | ---: | ---: | ---: | ---: |
| No, Yes | 50% | 82% | 66% | 0.084780 |
| Yes, No | 50% | 18% | 34% | 0.084780 |
| No, No | 10.98% | 18% | 14.49% | 0.007244 |
| Yes, Yes | 89.02% | 82% | 85.51% | 0.007244 |

Compare the first two rows. Each person said yes once and no once. If
preferences are stable, only the counts matter. Reversing the order
leaves the next prediction at 50%. Under Memory the most recent answer
matters. Reversing the order changes the prediction from 82% to 18%. Following up after a switch gives
about 11.7 times the expected information of following up after two matching
answers, assuming an existing record is equally easy to follow up in either
group. In row 2, a third yes raises the weight of Memory to 62.12%. A no
raises the weight of Mixture to 73.53%.

## Why the switch wins even if the weights change

The factor of 11.7 depends on the weights. The ranking is stronger.
**For these programs, the answer after a switch can simulate the answer
after a matching pair, with the same rule under both programs.** The
reverse simulation is impossible.

Code the third answer as “repeat the last answer” or “change”. Given the
result after a switch, generate a simulated result after a matching pair.

- If the person changed again, report a repeat.
- If the person repeated, report a repeat with probability $32/41$.

For Mixture this gives $1/2 + (1/2)(32/41) = 73/82$. For Memory it gives
$9/50 + (41/50)(32/41) = 41/50$. Those are exactly the two probabilities
of repeating after a matching pair. We never needed to know which program
was right. Reversing this rule would have to turn a difference of about
7 percentage points into 32 points. A fixed random transformation of a
binary answer can only shrink the absolute difference or leave it alone.

This is [Blackwell's comparison of experiments](https://arxiv.org/abs/1701.07602).
At equal observation cost, the switch is at least as informative for
every weighting and every decision about which program is right. With
positive weight on both programs the information gain here is strictly
greater, since the randomization merges outcomes with different odds.

### When this works more generally

Consider any number of programs that agree on a binary pair distribution
and assign that same distribution to positions 1–2 and 2–3. Fix the
second answer. Let $s$ be the shared probability that the first answer
matches it. The probability that the third answer matches it is also $s$,
since the two adjacent pair laws agree. Assume both histories are available.

For each program let $a$ be its probability of a third-answer repeat after
a matching pair, and $b$ its probability after a switch. Conditioning on
the first answer gives

$$
s a + (1-s)b = s.
$$

When $s \ge 1/2$, $a=1-((1-s)/s)b$. A result after a switch therefore
simulates one after a match by reporting repeat with probabilities 1
after a change and $(2s-1)/s$ after a repeat. When $s < 1/2$ the reverse
rule works, since $b=(s/(1-s))(1-a)$. At equality the two answers
simply exchange labels.

So, **holding the second answer fixed, follow up on the less common
history**. It weakly dominates the more common history for this binary
question. This comparison requires the shared pair laws, access to both
groups at equal cost and comparable sampling within each group. It makes
no general recommendation to seek rare records. A pair of answers alone
cannot check the assumption about positions 2–3.

## Compare other programs

The CLI accepts a pinned target (`seed42/target.py`) and a
`seed42-questions/1` JSON file like the example. The second file fixes a
common observation scheme for the programs.

- `target` must match the independently loaded ID, version and digest.
  Each entry along the target's first axis is one independent record.
  Flatten any remaining axes in row order.
- `records` lists every possible record, with a distinct name and exact
  printed values, including trailing zeros. Include possible records that
  happen to be absent. Keep the name `New record` free for the forecast
  of another independent draw.
- `outcomes` lists the mutually exclusive, exhaustive possibilities for a
  follow-up on an existing record. They may have any distinct nonempty labels.
- Each named entry in `programs` supplies a `seed42-program/1` source. It
  returns nonnegative joint masses in record order, then outcome order within
  each record. Use a matrix or a flat vector. At least one mass must be positive.
  The interpreter and bytecode lengths are unchanged. All bytes count,
  including literal tables and patches. Identical bytecode gets one vote.
  Different bytecodes can still express equivalent laws.

Fix the record vocabulary, ordering and measurement protocol before comparing
programs. They are shared inputs, so a model-specific lookup table belongs in
the charged program. The score compares candidates within this design. Changing
the design can change the question and the cost.

The JSON report includes the target reference, a digest covering the design
and compiled proposals, model costs, weights, forecasts and remaining row
numbers. All probability and weight vectors follow `comparison.models` order.
`weights_after` gives the update for a possible answer, or null if every
model rules it out. Programs assigning zero mass to observed evidence appear
under `excluded`. If all fail, revisit the proposals.

Use `--reveal ROW OUTCOME` once per additional observation, naming the
one-based row in the pinned target. Repeat the option to include earlier
answers. Each row contributes its record probability until reveal, then
its joint probability. The same evidence never gets charged twice.
Reveals leave the input files intact. Save the initial report before
looking for new evidence. Its digest identifies the study. A digest alone
cannot establish that an answer was unseen.

## How the ranking works

For each proposed program $m$, charge its length plus the ideal code length
of the current data, $L_m = L(\text{program}_m) - \log_2 P_m(D)$.
The law of an observed record sums over its unobserved follow-up outcomes.
Weights are proportional to $2^{-L_m}$. A one-bit advantage doubles the
relative weight. The data cost already measures fit.

For a proposed observation $q$, let $p_m(y)$ be the conditional probability
of outcome $y$ under program $m$. The pooled forecast is
$p(y) = \sum_m w_m p_m(y)$. Rank by the expected reduction in uncertainty
about the program, in bits.

$$
I(M;Y_q \mid D) =
\sum_m w_m \sum_{y:p_m(y)>0} p_m(y) \log_2 \frac{p_m(y)}{p(y)}.
$$

This is the weighted Jensen–Shannon divergence. A highly unpredictable
observation has zero gain if every program makes the same forecast. The
ranking compares single observations at equal cost. Batch selection would
need their joint law. The normalized weights describe the submitted
programs under the chosen code. They cannot identify the historical
process or rule out a better explanation.

## Use another kind of process

The Python interface in `seed42/disagreement.py` takes any comparable
description lengths and finite forecasts. An observation can be a category,
a range of a continuous measurement, or a whole pattern. Give every model
the same outcome definitions. For example, with a shared coding scheme and
two independently computed forecasts, an agent can run

```python
from seed42.disagreement import Model, Question, rank_questions

models = [Model("a", 40, 1201), Model("b", 41, 1200)]
questions = [
    Question("next reading", ("low", "middle", "high"),
             {"a": (.1, .8, .1), "b": (.4, .2, .4)}),
    Question("new sample", ("absent", "present"),
             {"a": (.5, .5), "b": (.5, .5)}),
]
report = rank_questions(models, questions)
print(report.questions[0])
```

For existing `AttemptLog` records use `models_from_attempts(log)` to
recompute two-part costs on that log's target. It skips source-free records
and uses the first attempt number as the name for each distinct bytecode.
The agent supplies forecasts separately. The library cannot infer a future
law from a program that only prints past values. Keep comparisons on the
same target and coding scheme. The CLI's joint-distribution score and the
attempt log's numeric residual score answer different coding questions.

## Prior work

[Heckman](https://eml.berkeley.edu/discrete/ch3.pdf) studied persistent
differences between people and dependence on past states.
[Houlsby and colleagues](https://arxiv.org/abs/1112.5745) use predictive
disagreement for information gain. [Ai and colleagues](https://arxiv.org/abs/2408.14487)
weight hypotheses by compression in active learning.
[Bayesian Model Discovery](https://github.com/JooKyung-Yuh/bayesian-model-discovery)
already combines agent proposals, model averaging and experimental design.
Seed42 ties a comparison to a pinned target and replayable program bytes.
Whether that combination improves discovery across domains remains open.

Base `89e4f86`. Check drift with
`git diff 89e4f86..HEAD -- seed42/disagreement.py seed42/questions.py tests/test_questions.py benchmarks/synthetic/decisions.* docs/questions.md`.
