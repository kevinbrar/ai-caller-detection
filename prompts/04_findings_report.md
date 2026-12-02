# Prompt: findings report

Use with the pilot agent after a run with labels.

---

Write a one-page findings report from the files in the run's output folder. Aggregate
numbers only; no transcript text, IDs or personal details.

1. **Data:** calls, caller turns, confirmed AI calls, how the comparison set was chosen.
2. **Schema notes:** what differed from the skeleton's guesses, and what you changed.
3. **Features:** for each feature in `eda_separation.csv`, did it separate, and in the
   hypothesised direction? Group as timing, style, sameness. Call out any that mainly track
   turn length.
4. **Masked-declaration test:** separation with declarations masked versus kept.
5. **Models:** per-turn versus prefix: false-alarm rate, catch rate, flag precision at the
   stated prevalence, undecided share, median turns to decision. Say how many calls each
   number rests on.
6. **Mining yield:** share of labeled calls that were AI, per stratum of the label batch.
   Prevalence estimate from the uniform random stratum.
7. **What failed or surprised.**
8. **Next step:** the one or two rows of `docs/EXTENSIONS.md` the results point to.

State uncertainty plainly. With fewer than about 100 confirmed AI calls, report direction,
not effect sizes.
