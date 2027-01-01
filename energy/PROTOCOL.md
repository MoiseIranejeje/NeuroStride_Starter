# Does the spiking walking network save energy?

**Status: run on 2027-01-01. See [RESULTS.md](RESULTS.md).** These rules were written before the runs they judge. Any deviation is added at the bottom.

## The idea in plain words

A standard network does one multiply-and-add for every connection, every time. A spiking network only does work when a spike arrives, and that work is a plain add, which is cheaper. But it repeats over several time steps. So it saves energy only if it stays quiet enough.

We count the operations of each network while it walks, and price them with commonly quoted 45 nm chip figures (Horowitz, ISSCC 2014). Two price lists are used, because the answer can depend on them: 32-bit float (4.6 pJ per multiply-and-add, 0.9 per add) and 8-bit (0.3 and 0.1).

## Networks

All are trained like `C_gentle` in [`tall_walk`](../tall_walk/RESULTS.md): same teacher, same practice, same 350 inputs.

| Setup | Kind | Neurons per layer | Time steps |
| --- | --- | --- | --- |
| `C_gentle` | spiking, the tall walker | 128 | 16 |
| `L_lean` | spiking, made quieter | 128 | 4 |
| `L_lean_h64` | spiking, quieter and smaller | 64 | 4 |
| `N_standard` | standard | 128 | none |
| `N_h64` | standard | 64 | none |
| `N_h32` | standard | 32 | none |

Shrinking only the spiking network would be unfair, so the standard one is shrunk too.

## What is run

Training seeds 21 to 25 for each new setup, and the existing Round 2 networks (11 to 15) for `C_gentle`. Each walks the same ten new starts, **9301 to 9310**, at 0.45 m/s for 8 s on flat ground: 300 walks.

## Rules

A network type counts only if it **does the job**: the same goal as before (at least 90% of walks pass the v1 rule, at least 8 of 10 for every network, average height at least 38.5 cm, average sideways error at most 11.4 cm).

A spiking network **uses less** only if both networks do the job and its estimate is lower under **both** price lists.

- **Q1:** `C_gentle` against the same-size standard network.
- **Q2:** each lean spiking network against the same-size standard network.
- **Q3:** the cheapest spiking network that does the job against the cheapest standard one that does the job. Cheapest is by the 32-bit prices.

Q3 is the one that matters for the claim "spiking saves energy for this walk".

## What was already seen

One trial network of each kind (training seed 90, starts 7601 to 7603) was used to pick these setups, along with seven others that were dropped. From the operation counts, `C_gentle` was expected to lose Q1, the lean networks to win Q2 at 32-bit prices, and `N_h32` to be hard to beat in Q3.

## Limits

- This is an estimate from counting, not a measurement on a chip.
- Moving data in memory is left out. It often costs more than the arithmetic. [Yan and others](https://arxiv.org/abs/2409.08290) find that including it makes it harder for spiking networks to win.
- The steering network and the motors are left out. They are the same for every network here, and the motors use far more energy than any of these networks.

## Deviations

None.
