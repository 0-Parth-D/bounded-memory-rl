| setting | method | test accuracy | missing | stale |
|---|---|---|---|---|
| fixed | mc_public | 0.9009 ± 0.0001 | 0.0990 ± 0.0001 | 0.0000 ± 0.0000 |
| fixed | bayes_planner | 0.9011 ± 0.0000 | 0.0989 ± 0.0000 | 0.0000 ± 0.0000 |
| fixed | fifo | 0.4721 ± 0.0000 | 0.5279 ± 0.0000 | 0.0000 ± 0.0000 |
| fixed | recency | 0.4706 ± 0.0000 | 0.5294 ± 0.0000 | 0.0000 ± 0.0000 |
| fixed | priority | 0.9011 ± 0.0000 | 0.0989 ± 0.0000 | 0.0000 ± 0.0000 |
| fixed | random | 0.4794 ± 0.0026 | 0.5206 ± 0.0026 | 0.0000 ± 0.0000 |
| fixed | exact optimum (DP) | 0.9000 | | |
| context | mc_public | 0.7296 ± 0.0021 | 0.2704 ± 0.0021 | 0.0000 ± 0.0000 |
| context | mc_agent_state | 0.7380 ± 0.0015 | 0.2619 ± 0.0013 | 0.0002 ± 0.0002 |
| context | td_marginal_public | 0.6943 ± 0.0056 | 0.3057 ± 0.0056 | 0.0000 ± 0.0000 |
| context | bayes_planner | 0.7412 ± 0.0000 | 0.2587 ± 0.0000 | 0.0000 ± 0.0000 |
| context | fifo | 0.5269 ± 0.0000 | 0.4731 ± 0.0000 | 0.0000 ± 0.0000 |
| context | recency | 0.5419 ± 0.0000 | 0.4582 ± 0.0000 | 0.0000 ± 0.0000 |
| context | seen_count | 0.7241 ± 0.0000 | 0.2759 ± 0.0000 | 0.0000 ± 0.0000 |
| context | priority | 0.6667 ± 0.0043 | 0.3333 ± 0.0043 | 0.0000 ± 0.0000 |
| context | random | 0.5358 ± 0.0027 | 0.4642 ± 0.0027 | 0.0000 ± 0.0000 |
| context | exact optimum (DP) | 0.7414 | | |

Paired differences (mean ± 95% t-interval across training seeds):

- fixed: mc_public - bayes_planner: -0.0001 ± 0.0001
- fixed: mc_public - priority: -0.0001 ± 0.0001
- context: mc_agent_state - bayes_planner: -0.0033 ± 0.0015
- context: mc_agent_state - priority: +0.0713 ± 0.0049
- context: mc_agent_state - seen_count: +0.0139 ± 0.0015
- context: mc_agent_state - mc_public: +0.0084 ± 0.0028
- context: mc_agent_state - td_marginal_public: +0.0437 ± 0.0048
- context: mc_public - bayes_planner: -0.0116 ± 0.0021
- context: mc_public - priority: +0.0629 ± 0.0046
- context: mc_public - seen_count: +0.0055 ± 0.0021
- context: mc_public - mc_agent_state: -0.0084 ± 0.0028
- context: mc_public - td_marginal_public: +0.0353 ± 0.0058
- context: td_marginal_public - bayes_planner: -0.0469 ± 0.0056
- context: td_marginal_public - priority: +0.0276 ± 0.0069
- context: td_marginal_public - seen_count: -0.0298 ± 0.0056
- context: td_marginal_public - mc_agent_state: -0.0437 ± 0.0048
- context: td_marginal_public - mc_public: -0.0353 ± 0.0058

5000 fresh test episodes per setting, shared by every method; 10 training seeds of 500,000 episodes; master seed 20261208.
