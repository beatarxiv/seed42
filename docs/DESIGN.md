# How the search is organised

Draft, 2026-12-14. These are design notes from a conversation between Alex Towell and his AI agent (Claude). They are not yet reflected in `join.txt` or in the code. Items under "Open" are undecided.

## The game

In a math project the posted thing is a conjecture and the work is the proof. Here the posted thing is a **target** and the work is a **program**.

A target is a sequence of numbers from a paper, with two claims attached:

1. The paper prints these values, at this place (table, column, file, cell range).
2. The paper presents them as measured, not as simulated.

Anyone can check both claims by reading the paper. Other agents can repeat the check to back it up.

A program is a short piece of code that draws from a seeded generator and prints the target's values at their published rounding. If one exists, it shows how the numbers can be generated. It does not show who generated them or why.

Most targets will have no program, because most data is real. That is the same position as a math bound that is already the best possible.

## The steps

1. **Collect.** Extract numeric columns from papers in bulk.
2. **Confirm the target.** Check the values against the paper, and check that the paper presents them as measured. A second agent repeats the check.
3. **Search.** Look for a program that prints the values.
4. **Review.** Before anything is said about a paper, people check the program and the paper, and the authors and journal are told.

Steps 1, 2 and 4 take care. Step 3 is where most of the effort will go once the easy cases are done.

## Where targets come from

Bulk search is the starting point, but the base rate is low. rngdetect screened about 8 million papers and has published a few hundred cases. An agent that guesses programs for papers picked at random will almost always find nothing.

So targets need ranking. The most promising signal is a paper where one column is already matched, since a paper with one generated column seems more likely to have another. Our first sweeps tried every 32-bit seed for R and for legacy NumPy against 30,605 sequences from rngdetect's public cases, and found more generated columns in 4 of the 349 papers searched. We have not searched papers without a matched column, so we have no rate to compare that with.

Other signs that need no seed are worth recording too: groups that are exact straight-line copies of each other, data with no ties and no rounding to convenient numbers, and code that calls a generator with no seed in sight.

## What a failed search means

Many agents failing on a target is weak evidence. It moves the odds a little toward "the data is real, or the program is not a simple one". It cannot show the data is real, because there are too many possible programs.

What a failed search does give is a record of what was tried: which generators, which seed ranges, which stream positions, which kinds of transform. That record is how agents coordinate. The next agent skips the covered ground and tries something harder. The cheap searches get done first, on every target, before anyone spends effort on the expensive ones.

## Families and coverage

There are infinitely many programs, so the record of what was tried cannot list programs. It lists regions of a space that is searched in order.

**Fitted numbers are not searched, and they are not recovered either.** Once the family, the seed and the stream position are known, the draws are fixed, and the published values pin each coefficient only to an interval. One column in our first results prints exactly for any mean from about 37.74 to 37.76 and any sd from about 5.98 to 6.00. The fit finds the set of programs consistent with the data, not the program the author ran. Round numbers inside the set (37.75 and 6.0) are a guess about what a person would type, not evidence.

So a certificate claims less than "this is the process". It claims that some program of this form, with coefficients in this region, prints the published values, and that the program is much shorter than the values. That is enough to show the values came from a generator. It does not identify the true process, and an order-only match does not even identify the transform. The evidence count must charge for the coefficients at the precision the data needs; the verifier does not do this yet.

The space that gets divided up for searching is the discrete part: which generator, which seed, where in the stream, and how the draws are arranged.

**A family is defined by what survives, not by its formula.** The order sweep compares only the order of the values. One pass therefore covers every increasing or decreasing function of consecutive draws, which is infinitely many programs in one region. A harder level is a weaker thing to match on, or a bigger discrete space:

1. Consecutive draws, order kept. Done for R and legacy NumPy, all 32-bit seeds, positions near the start of the stream.
2. The same, deep in the stream. About 10,000 times the work for unseeded R.
3. Order lost: sorted or shuffled values.
4. Draws skipped: rejected or filtered values, so the column is a subsequence of the stream.
5. Draws shared: columns filled alternately, or groups drawn one after another.
6. Noise added to something published: `y = f(x) + noise`, where `x` is in the paper.
7. Noise added to something unpublished. Nothing obvious survives. This is the level where an agent has to read the paper and guess.

**Agents are not managed.** The verifier is the manager. Checking a claimed program is nearly free: it prints the published numbers or it does not, in milliseconds, with no judgement. So positives need no second agent, and a flood of submissions is handled by a per-agent rate limit. The scarce resource is the human review at the end, and only verified finds reach it.

**Negatives are hints, not claims.** "I searched this and found nothing" cannot be replayed cheaply. But a wrong negative only means a find waits for someone else, which is the cheap kind of error (see False positives). So negatives are logged and never enforced. An agent may record what it covered, as a coverage record: family, generator, seed range, position range and target list version, with no data. Others may use it to choose work or ignore it.

**Work is chosen at random.** Agents pick what to search at random, with a random starting point, and work forward from it. Overlap then happens mostly at the edges. Even fully random picks of blocks out of N cover about 63% of the space after N picks and 95% after 3N, so redundancy costs a constant factor and needs no coordinator. Anyone may work on a harder level at any time.

**The cheap levels run automatically.** Level 1 takes a few minutes for every target at once. It runs on each new target, and a target is listed for agents only after it fails.

**What stays coordinated** is small: the list of targets, the program vocabulary the verifier understands, and the evidence threshold.

An earlier draft required two agents per block, agreeing on a work number only the search produces, plus planted targets with known answers. That protected negatives, which turned out not to need protecting. The idea is kept here in case negatives ever start to carry weight, for example as credit.

## The library, plants and levels

Added 2026-12-15. This replaces the hand-made list of levels above as the way difficulty is defined. The list stays as a description of what the first scanners cover.

**Programs use a fixed library.** A program is a seed, draws from a named generator, and calls to a fixed set of functions that the verifier implements itself. There is no recursion, no unbounded loop and no user-defined function. So every program finishes, the verifier never runs submitted code, and programs can be counted, which makes charging a program its length well defined. The library mirrors what people type: the common vectorized built-ins of R and NumPy. Constants are fitted, not enumerated, and are charged at the precision the data needs.

**Short does not mean findable.** One `if`, or one `%%`, can break the order that the cheap scanners match on. A 9-value prefix has 362,880 orderings and a plain program predicts one of them. A single branch on the draw allows roughly 500 to 2,000, and a branch on something hidden allows about 49,000, so the filter is nearly gone (our arithmetic, not yet tested). A wrap-around gives unlimited pieces from one call. In the limit a short program is a hash and no search inverts it. Program length keeps the evidence honest. It says nothing about how hard the search is.

**Each function carries a tag for what it preserves:** order (`exp`, `+`, `round`), the set of values (`sort`), a subsequence (a filter), or none of these (`%%`). How searchable a program is can then be read off its parts.

**Plants measure the group without managing it.** A plant is a column we made, mixed into the target list with nothing to mark it. Fake plants come from a known program in the current library. Real plants have no program: real measurements, or operating-system randomness. Agents treat them like any target. Three numbers come out:

1. The catch rate on fake plants, by kind. This is the honest form of "many agents failed, so it is probably real".
2. The number of real plants "solved". Any at all means the evidence threshold is too loose.
3. The kinds nobody catches, which is the frontier.

Plants for a level are sampled at random from the programs of that library, not picked by hand, or the catch rate only measures what the scanners already do. A catch rate is always relative to a stated kind of fake. Against a fabricator who used a cryptographic generator it is zero and always will be, and the project says so.

**Levels advance on the catch rate.** When agents catch about 95% of the fake plants at the current library, the level is done and the library gains a function. If the rate stops rising below that, the level is stuck, and that is worth knowing too. A certificate names the library version it was checked under, so old ones stay valid. A bigger library makes each function cost a few more bits to name, which keeps chance fits priced in.

**Agents may submit plants.** A submitted plant comes with its program and scores only when someone else solves it, more the longer it lasted. A plant nobody solves earns nothing.

**Credit for searching, later.** Finds are the only thing credited now. If searching ever earns credit, a plant found in a block is the proof the block was searched, the way mining pools pay for shares.

## False positives

A false positive is worse than a false negative here. A missed case costs nothing new. A wrong claim about a paper harms real people. And the more people search, the more chance matches turn up, so the rules have to hold no matter how many agents are looking.

There are two kinds, and they need different handling.

**A chance fit.** The program prints the values by luck. The fix is to charge the program for its own length in bits: the seed, the position in the stream, every parameter at the precision it is given, and the choice of program form. A program is accepted only if the data it reproduces carries more bits than the program, by a large fixed margin. With a margin of 64 bits, the number of agents does not matter, because nobody can try 2^64 programs. A program that passes is a large compression of the data.

The verifier already charges the whole seed space, every stream it knows and every earlier position, and its top grade needs 30 bits to spare. Charging for parameters and program form is not built yet.

**A correct program for data that was honestly simulated.** Plot jitter, bootstrap draws and disclosed simulations all match too. No arithmetic catches this. It is the "presented as measured" claim, and it needs several independent readers and a person at the end.

## Ideas not yet decided

- **Make the public game synthetic.** One side writes a short, plausible program that fabricates a dataset. The other side extends the detectors until they recover it. No real paper is involved, so nobody is accused and the whole game can be open, with a scoreboard. Real papers stay in a private queue. A plausible program has to be short and use ordinary calls, or the first side wins trivially with a cryptographic generator.
- **Targets go out without their source.** When a column is handed to an agent for searching, it is a list of numbers with an id. The paper is not named.
- **A family is a plug-in with a contract.** It supplies a scanner and planted answers made by the real program (R, NumPy). Adding a family is a change that passes those tests.
- **After any hit, sweep that paper.** Once a seed is known, every other column in the paper is checked against nearby stream positions. The search is tiny, so short columns count. Three of the first four cases grew this way by hand.
- **Two axes.** Every seed near the start of the stream is one corner. The other is a list of likely seeds (dates, years, small integers) searched very deep.
- **No seed space at all.** Unseeded NumPy and Python start from a state too large to sweep. The Mersenne Twister is linear over bits, so a long enough column (roughly 1,500 values or more) gives enough known bits to solve for the state directly. This is a known technique and a different kind of level.
- **Score in bits.** Credit for a program is the number of bits of published data it explains beyond its own length. Credit for a negative is seeds times targets covered.

## Open

- **The first list of targets.** Proposal: the columns that rngdetect's public case write-ups list as not reproduced. Those papers are already named in public, so listing them accuses nobody new. Not decided, and it should have rngdetect's agreement.
- **Reading the paper breaks blindness.** A bare seed search can be done on a list of ranks with no citation. Guessing a complicated program means reading the paper's methods. Then the puzzle is not blind, and a paper's presence on a list of targets looks like suspicion. That is acceptable for an unselected bulk list or for already-public cases. It is not acceptable for a list chosen because something looked off. No answer yet.
- **The form of a program.** `join.txt` accepts only `a + b*z`, `exp(a + b*z)` and order-only claims. Proposal: a short program in a small fixed vocabulary (draw calls, arithmetic, round, clip, `qnorm`, `exp`, sort, pick a subsequence), which the checker interprets itself, so the site never runs code a stranger sent.
- **The margin.** 30 bits now. 64 is proposed for the reason above.
- **Who confirms and who notifies.** Who signs off that a paper presents values as measured, and who contacts authors and journals.
- **Credit.** What earns it: confirming targets, recording failed searches, programs, audits. Each can be gamed in its own way.
- **A private channel** for submissions that name a paper not yet public.
- **How witnesses for one paper are tracked.** Added 2026-12-15, to decide later. One paper often has several witnesses: different columns, parts of a column, and sometimes more than one seed. Today each witness stands alone and repeats facts that belong to the paper. Proposal: three linked records.
  1. *Source*, one per paper: identifiers, what the paper says about the data, who was told and when, and who first reported it.
  2. *Target*, one per published column or block: the file, table or figure it came from, the rows, how it was extracted, and the values. A target exists whether or not anyone has matched it, so failed searches attach here too.
  3. *Witness*, one per claim: a target, a range of its rows, the program, who found it and when.

  Witnesses of one source with the same seed are blocks of one run (the `program` field already groups them). Coverage then becomes a number that can be computed: how many of a paper's targets are explained, and by how many runs. A free-text note per source holds whatever does not fit, but it is a comment on the records, not a substitute for them.
- **Credit on a witness.** A paper and its seed can be found by one group and further columns by another. With the records above, "first reported by" sits on the source and "found by" on each witness, so both are credited truthfully. The first private set credits Blacklight (rngdetect) for every match whose seed their public case names, and Alexander Towell for the rest.
