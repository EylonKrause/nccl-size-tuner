# nccl-size-tuner

A small, configurable **[NCCL](https://github.com/NVIDIA/nccl) tuner plugin** that steers NCCL's
collective algorithm/protocol/channel selection with a classic
**latency-vs-bandwidth crossover**, without modifying NCCL core.

## How it works

NCCL builds a cost table `cost[algo][proto]` for each collective, hands it to a loaded tuner
plugin's `getCollInfo()`, then picks the cheapest entry. This plugin rewrites that table:

| Message size | Algorithm | Protocol | Channels | Rationale |
|---|---|---|---|---|
| `< crossover` | **Tree** | **LL**     | few (1) | minimize latency |
| `>= crossover`| **Ring** | **Simple** | more (4)| maximize bandwidth |

It respects `NCCL_ALGO_PROTO_IGNORE`: if the preferred (algo, proto) isn't viable on the current
hardware, the plugin leaves the table untouched and lets NCCL decide.

## Build

```bash
make            # produces libnccl-tuner-eylon.so
```

## Use

```bash
NCCL_TUNER_PLUGIN=$PWD/libnccl-tuner-eylon.so ./your_nccl_program
```

### Tunables (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `NCCL_TUNER_CROSSOVER_BYTES` | `32768` | latency/bandwidth crossover point (bytes) |
| `NCCL_TUNER_SMALL_CHANNELS`  | `1`     | channels for small messages |
| `NCCL_TUNER_LARGE_CHANNELS`  | `4`     | channels for large messages |

## Verified behavior

Loaded against a 2-rank all-reduce (4 MB), with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING`:

- **Default** (`crossover=32 KiB`, so 4 MB is "large") → plugin forces **Ring/Simple**, and NCCL's
  selection log resolves to `Algo RING proto SIMPLE`.
- **`NCCL_TUNER_CROSSOVER_BYTES=999999999`** (so 4 MB is treated as "small") → plugin forces
  **Tree/LL**, and the log resolves to `Algo TREE proto LL`.

Same collective, opposite algorithm — purely from the plugin's table edits.

## Notes

The `nccl/` headers (`tuner.h`, `common.h`, `err.h`) are the NCCL tuner plugin ABI, vendored from
NVIDIA/nccl (the plugin is compiled against the `ncclTunerPlugin_v4` interface). They retain their
original NVIDIA copyright. The plugin implementation (`plugin.c`) is provided under the MIT license
(see `LICENSE`).
