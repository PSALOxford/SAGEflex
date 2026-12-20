# Historical eight-day profile fixture

This tiny two-ID, eight-day source is retained for EPyMARL compatibility and
focused benchmark checks. It is **not** the default selected by `sageflex
init-data`; the current default is `../realistic_default/`.

The fixture has 768 contiguous 15-minute steps per source ID. Its manifest
provides the same agent, demand, solar, outdoor-temperature, and network-demand
schemas as the built-in environments. Battery and generator parameters remain
static configuration values.

Benchmark code may read this source directly to reproduce its historical data
contract. Normal experiments must instead create a package below `data/` with
`init-data` and certify it with `verify-data`.
