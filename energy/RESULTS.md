# Results: the spiking network does not save energy here

Run on 2027-01-01, on Linux, after the rules in [PROTOCOL.md](PROTOCOL.md) were fixed. All 300 walks are in [`evidence/walks.csv`](evidence/walks.csv).

**By this estimate, the spiking walker uses more energy than a standard network doing the same walk.** None of the three questions came out in favour of spiking.

| Network | Walks passed | Sideways | Adds per decision | Multiply-and-adds | 32-bit estimate | 8-bit estimate |
| --- | --- | --- | --- | --- | --- | --- |
| `C_gentle`, spiking, 128 | **50/50** | 3.2 cm | 1,248,912 | 7,246 | 1.157 µJ | 0.127 µJ |
| `L_lean`, spiking, 128 | 14/50 | 12.3 cm | 118,283 | 4,174 | 0.126 µJ | 0.013 µJ |
| `L_lean_h64`, spiking, 64 | 14/50 | 17.0 cm | 80,153 | 3,662 | 0.089 µJ | 0.009 µJ |
| `N_standard`, 128 | **50/50** | 0.8 cm | 0 | 62,720 | 0.289 µJ | 0.019 µJ |
| `N_h64`, 64 | **50/50** | 1.4 cm | 0 | 27,264 | 0.125 µJ | 0.008 µJ |
| `N_h32`, 32 | **50/50** | 1.2 cm | 0 | 12,608 | 0.058 µJ | 0.004 µJ |

- **Q1, same size: no.** `C_gentle` uses about 4 times the energy of the same-size standard network at 32-bit prices, and 7 times at 8-bit.
- **Q2, lean spiking: no.** `L_lean` would use less than half at 32-bit prices, but it does not do the job. It passed 14 of 50 walks and fell in 25. `L_lean_h64` also passed 14 of 50, and fell in 9.
- **Q3, cheapest that works: no.** The cheapest working standard network needs about one twentieth of the energy of the cheapest working spiking one at 32-bit prices.

## Why

One add costs less than one multiply-and-add, about a fifth at 32-bit prices. But `C_gentle` does about 20 times as many operations. Around 90% of them come from turning the 350 sensor readings into spikes: about 8,700 input spikes per decision, each reaching 128 neurons. The hidden neurons fire on about 42% of time steps, which is also far from quiet.

Cutting the input spikes by a factor of ten made the sums look good, but the walk became unreliable. The single trial network of each lean kind had passed all three of its walks. Five networks on ten starts showed that was luck, which is why the plan asks for several seeds.

## What this does and does not say

- It is about this network, this way of turning readings into spikes, and this task. It does not show that spiking networks can never save energy here.
- It is an estimate from counting. No chip was measured, and memory traffic is left out.
- The lean networks got one set of training settings. Longer training might make them reliable. That has not been tested.

To change the answer, a spiking walker would need far fewer input spikes while still walking reliably. It would also have to beat a 32-neuron standard network, which already does this walk.

## Repeat it

```
python go2_tall_walk.py train --setup N_h32 --seed 21
python go2_tall_walk.py test --setup N_h32 --seed 21 --starts 9301 9302 9303 9304 9305 9306 9307 9308 9309 9310 --tag repeat
python energy/estimate.py energy/evidence/walks.csv
```

Starts 9301 to 9310 are now used.
