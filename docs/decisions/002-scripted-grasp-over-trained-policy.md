# 002: Scripted grasp over the trained policy

## Context

The gripper needs one controller for picking and placing. A scripted grasp was built first, so later versions would not wait for reinforcement learning on a laptop GPU with 4 GB of memory. A policy was then trained with PPO to correct the script during the contact phases.

The rule for using it: the policy must succeed at least as often as the script and break items at most as often.

## Decision

The scripted grasp is the default controller, because the policy missed both parts of that rule. Both were tested on the same 200 seeds, which were kept out of training:

| Controller | Success | Breaks | Grasps with a warning | Mean place error |
|---|---:|---:|---:|---:|
| Script | 96% | 3% | 2.5% | 2.6 mm |
| Policy | 95% | 4% | 25% | 3.3 mm |

## Alternatives

- Use the trained policy. Rejected by the rule above. It also caused ten times as many warnings.
- Train longer. The run was stopped at about 342,000 of 1,000,000 steps. Training success had not climbed after the first 40 minutes.

## Consequences

- Packing needs no trained weights and no PyTorch.
- The script still fails in 8 of 200 grasps, and the policy fixed none of those.
- The gap in success is two grasps out of 200, which may be chance.
- The training code stays in the repository and has to be maintained.
- Git ignores `runs/`, so a fresh clone has neither the weights nor the evaluation file.
