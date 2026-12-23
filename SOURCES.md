# Source files and measurement conventions

## Amini-TransFuser

We use the [replication package](https://github.com/anonoymous9423013/anonymous_paper/tree/205a03ed2e98ffbe44f97a0defb7addc9b639678) accompanying [Amini, Naseri and Nejati, Empirical Software Engineering, 2024](https://doi.org/10.1007/s10664-023-10433-5). The [CSV at the pinned revision](https://raw.githubusercontent.com/anonoymous9423013/anonymous_paper/205a03ed2e98ffbe44f97a0defb7addc9b639678/data/ds_transfuser.csv) is included verbatim at `data/ds_transfuser.csv`.

- Git blob f6cc14d3e15cadfd5a52749d7cda25c2fea7bab4. SHA-256 of the LF version is acd5d1adce98489e272d74a358c1ec31fe911f5e034443a394d55be238a0b98d.
- `data/amini_transfuser_canonical.csv` preserves the original fields. The unnamed zero-based row number becomes raw_index. Group by route_id and number the rows from one within each ID in file order. Define a failure if at least one of collisions_layout, collisions_pedestrian, collisions_vehicle or red_light is positive. There are 251 failures. All rows and their duration text are checked in verify.py.
- The first 360 rows give 36 distinct IDs with ten records each. The other 140 add ten records each for 14 of these IDs. This yields 22 groups of ten and 14 groups of twenty. The article uses the released file as its population. The [author manuscript, section 4.2, p. 14](https://arxiv.org/pdf/2311.18768#page=14) describes a larger Tran experiment with 100 inputs, 1,000 executions and an average of about 12 minutes. These sample sizes differ. There is no documented map from all 1,000 executions to these 500 observations.
- The [setup description](https://github.com/anonoymous9423013/anonymous_paper/blob/205a03ed2e98ffbe44f97a0defb7addc9b639678/setups/readme.md#L77-L92) calls the field scenario duration. The released header does not name a clock or a unit. The [TransFuser implementation inspected for comparison](https://github.com/autonomousvision/transfuser/blob/21bdb7eaf3aa9fa95219329883d520b3d48e4892/leaderboard/leaderboard/scenarios/scenario_manager.py#L196-L200) computes elapsed system and game times separately. Its [statistics writer](https://github.com/autonomousvision/transfuser/blob/21bdb7eaf3aa9fa95219329883d520b3d48e4892/leaderboard/leaderboard/utils/statistics_manager.py#L134-L135) keeps both fields. That implementation does not establish which field the dataset exporter used. We found no exporter mapping either field to the published column in the seven commits of the released benchmark branch.
- The raw mean is 3911.186345 and the sum is 1955593.172639. The main budgets are fractions of the sum. With the mean as one cost unit, the pool costs 500 and the three budgets are 25, 50 and 100. The first-ten, omitted-route and excluded-record checks retain the same absolute allowances in the original cost coordinate system. Cost priors use the remaining pool. The release gives no basis for attributing a reason to the extra 140 records.
- Raw and mean-normalized execution paths match for all 3,456 paired campaigns of the three primary policies (251,255 decisions). A global unit change cancels in cost ratios and in budget-to-cost ratios. This exact path comparison checks for finite-precision and tie effects. Changing the relative cost of one candidate can still change the result.

For Amini, archived columns such as t1, t3, B, used, *_s, first_s and pass costs retain the numerical scale of the original csv. The historical suffix is a schema label only. Use ratios for this benchmark. The file `records/driving/runs.csv` expresses the first pass and capped third-confirmation cost relative to the budget of that row. A missed or late third completion is charged the full allowance for that measure. The subprocess experiment has its own measured wall times in seconds.

## CANNIER

The [original study](https://doi.org/10.1007/s10664-023-10307-w) and the [experiment repository](https://github.com/flake-it/cannier-experiment) supply suite modes, project pins and recorded counts. Each `data/pools/*.npz` file holds item_id, shuffle failure count F, the individual cost and the total price B_pass. Only rows with 30 features runs, 2,500 ordinary runs and 2,500 shuffle runs enter this pool. The archive exports the item identifiers and matched counts to `data/items.csv` and ordered dependency pairs to `data/links.csv`. The input counts were extracted with the following SQLite queries per project.

```sql
SELECT id,n_fail_baseline,n_fail_shuffle,n_runs_victim
FROM item WHERE n_runs_features=30 AND n_runs_baseline=2500
AND n_runs_shuffle=2500 ORDER BY id;
SELECT victim_id,polluter_id FROM dependency ORDER BY victim_id,polluter_id;
```

The [pair scan implementation](https://github.com/flake-it/pytest-cannier/blob/2d58145c2786477a721c754e3a05639017c080d4/pytest_cannier/victim.py) stores outcome changes including possible skips. The audit excludes self-links when counting a different predecessor. Links never enter priorities. Surcharges add 1 or 9 project-average prices per draw, with the original budget fixed. These modeled prices are separate from the 840 measured processes.

## SensoDat

The [SensoDat source](https://doi.org/10.1145/3643991.3644891) supplies scenarios for fixed-outcome replay. The bundled numerical extract keeps only X_spec, y, generator and duration_s. Code in `code/fixed.py` reconstructs source draws and the common target. The target features are available before execution. The source subsamples overlap, the target stays fixed and the three tie repetitions are averaged within each fit. The reported control measures allocation with a prior and a fixed observation per scenario.
