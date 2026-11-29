# Seeded stream generation

`bounded_memory.stream.generate_episode(config, seed=...)` generates the entire fact stream and quiz independently of any policy actions. It implements the fixed and hidden-hot-key settings using only the standard library. Memory operations and answer scoring belong to separate modules.

## API

```python
from bounded_memory.config import EnvironmentConfig
from bounded_memory.stream import generate_episode

episode = generate_episode(EnvironmentConfig(setting="context"), seed=42)
for fact in episode.facts:
    print(fact.key, fact.value, fact.version)
print(episode.quiz_keys)
```

`Fact` is an immutable record with integer `key`, `value`, and `version`. Keys are A=0, B=1, C=2, D=3. `GeneratedEpisode` is immutable and contains:

- `facts`: stream in arrival order; the index is the zero-based decision index.
- `event_types`: one label per fact: introduction, update, repetition, or distractor. Fallback updates are labeled repetition, reflecting the actual event.
- `quiz_keys`: final query keys, sampled independently with replacement.
- `ground_truth`: final latest facts in A/B/C order, so `ground_truth[key]` is the final answer fact for a queryable key. D is excluded.
- `query_probabilities`: A/B/C probabilities for this episode.
- `hot_key`: hidden key in context episodes, or `None` in fixed episodes.
- `seed`, `config`, and `generator_version`: reproducibility metadata. The current generator version is 1.

The episode object contains privileged simulator data. The environment may present only the incoming fact and allowed memory/count features to the policy. Do not pass future facts, ground truth, event labels, hot key, query probabilities, or quiz contents to `act()`.

## Generation rules

The first three facts introduce A/B/C in a random permutation, with uniform initial values and version 0. Remaining positions follow the configured distractor/update/repetition probabilities. Distractors use D, a uniform value, and version 0; they do not change queryable ground truth.

Updates select uniformly among queryable keys still at version 0 and choose uniformly among values different from the current one, producing version 1. After all three keys have been updated, an update draw becomes a repetition. Repetitions always reuse the latest value/version; they never replay an outdated fact.

Fixed-setting repetitions select A/B/C uniformly, regardless of fixed quiz priorities. In context episodes, a uniformly sampled hidden hot key determines the repetition and quiz probabilities. Defaults are 0.6 for the hot key and 0.2 for each other key. Update selection remains uniform over eligible keys in both settings.

`EnvironmentConfig` validates probability ranges/sums, key-distribution length, and integer sizes. Streams require at least three facts, at least one question, and at least two possible values so updates can change values. The generator records but does not use memory capacity or count cap; the current downstream shared observation/action contract still assumes two slots and capped counts of two. Changing those requires coordinated changes beyond stream generation.

## Reproducibility

An episode seed derives separate local RNGs for fact generation, quiz sampling, and hidden-hot-key selection. No global RNG or agent RNG is read or mutated. Changing quiz length preserves the fact stream; changing stream length preserves the quiz for the same setting/seed. Prefixes of longer quizzes also match shorter quizzes.

Save the complete episode when exact replay matters. Reproduction should record Python version and generator revision as well as the episode seed; do not assume all future generator/runtime versions produce identical data. `episode.to_dict()` is JSON-serializable and includes the configuration and hidden simulator metadata. Loading that dictionary back into typed records is not implemented yet.

## Inspect or export an episode

After package installation:

```sh
bounded-memory --setting fixed --generate-episode 42
bounded-memory --setting context --generate-episode 42
```

Without installation, use `PYTHONPATH=src python3 -m bounded_memory` with the same options. The command prints simulator data as JSON; it does not execute memory decisions or report policy performance. To save it, redirect output to a local file. These generated episodes are inputs, not project results.

## Memory/environment integration

At reset, the adapter calls `generate_episode(config, seed=seed)` and starts with empty memory. For decision t, it reads `episode.facts[t]`, updates the capped appearance counts, and constructs the shared observation. After the final action, scoring uses `episode.quiz_keys` and `episode.ground_truth` against final stored facts/provenance.

The adapter records actual transitions and exports the shared terminal `EpisodeTrace` required by the training loop. `GeneratedEpisode` and `EpisodeTrace` serve different purposes: the first defines the hidden input data; the second records what happened under a policy. Neither requires implementing the other to unit-test generation or memory operations independently.
