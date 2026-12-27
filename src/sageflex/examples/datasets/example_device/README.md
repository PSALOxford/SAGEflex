# Historical eight-day profile fixture

This tiny two-ID, eight-day source is retained for EPyMARL compatibility and
focused benchmark checks. The full example dataset is in `../realistic_default/`.

The fixture has 768 contiguous 15-minute steps per source ID. Its manifest
provides the same agent, demand, solar, outdoor-temperature, and network-demand
schemas as the built-in environments. Battery and generator parameters remain
static configuration values.

Benchmark code may read this source directly to reproduce its historical data
contract. For training, copy the files into your project and run `sageflex verify-data`.
