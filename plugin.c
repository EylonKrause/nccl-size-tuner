/*************************************************************************
 * Size-aware NCCL tuner plugin (ncclTunerPlugin_v4).
 *
 * A tuner plugin runs inside NCCL's algorithm selection: NCCL core builds a
 * cost table (cost[algo][proto]), hands it to getCollInfo(), and then picks
 * the cheapest entry. By rewriting the table we steer that choice without
 * touching core NCCL -- the supported extension point.
 *
 * Heuristic implemented here -- the classic latency-vs-bandwidth crossover:
 *   - small messages  -> Tree + LL     on few channels (minimize latency)
 *   - large  messages -> Ring + Simple on more channels (maximize bandwidth)
 *
 * Tunables (environment variables, all optional):
 *   NCCL_TUNER_CROSSOVER_BYTES  crossover point in bytes      (default 32768)
 *   NCCL_TUNER_SMALL_CHANNELS   channels for small messages   (default 1)
 *   NCCL_TUNER_LARGE_CHANNELS   channels for large messages   (default 4)
 *************************************************************************/
#include <stdlib.h>
#include <stddef.h>
#include "tuner.h"

#define __hidden __attribute__ ((visibility("hidden")))

static ncclDebugLogger_t logFn = NULL;
static size_t crossoverBytes = 32768;   /* 32 KiB */
static int    smallChannels  = 1;
static int    largeChannels  = 4;

static long readEnvLong(const char* name, long defVal) {
  const char* s = getenv(name);
  if (s == NULL || s[0] == '\0') return defVal;
  char* end = NULL;
  long v = strtol(s, &end, 10);
  if (end == s || v <= 0) return defVal;   /* ignore garbage / non-positive */
  return v;
}

__hidden ncclResult_t pluginInit(size_t nRanks, size_t nNodes,
                                 ncclDebugLogger_t logFunction, void** context) {
  logFn = logFunction;
  crossoverBytes = (size_t)readEnvLong("NCCL_TUNER_CROSSOVER_BYTES", (long)crossoverBytes);
  smallChannels  = (int)readEnvLong("NCCL_TUNER_SMALL_CHANNELS", smallChannels);
  largeChannels  = (int)readEnvLong("NCCL_TUNER_LARGE_CHANNELS", largeChannels);
  if (logFn) logFn(NCCL_LOG_INFO, NCCL_TUNING, __FILE__, __LINE__,
                   "eylonk-tuner init: nRanks=%zu nNodes=%zu crossover=%zuB small=%dch large=%dch",
                   nRanks, nNodes, crossoverBytes, smallChannels, largeChannels);
  if (context) *context = NULL;
  return ncclSuccess;
}

/* Make (algo,proto) the cheapest option -- but only if NCCL didn't already
 * mark it unavailable (NCCL_ALGO_PROTO_IGNORE). If it's unavailable we leave
 * the table untouched and let NCCL's own costs decide. Returns 1 if applied. */
static int prefer(float (*table)[NCCL_NUM_PROTOCOLS], int algo, int proto,
                  int numAlgo, int numProto) {
  if (algo < 0 || proto < 0 || algo >= numAlgo || proto >= numProto) return 0;
  if (table[algo][proto] == NCCL_ALGO_PROTO_IGNORE) return 0;
  table[algo][proto] = 0.0f;
  return 1;
}

__hidden ncclResult_t pluginGetCollInfo(void* context, ncclFunc_t collType, size_t nBytes,
                                        int numPipeOps, float** collCostTable,
                                        int numAlgo, int numProto, int regBuff, int* nChannels) {
  float (*table)[NCCL_NUM_PROTOCOLS] = (float (*)[NCCL_NUM_PROTOCOLS])collCostTable;
  int algo, proto, ch, applied;
  const char* band;

  if (nBytes < crossoverBytes) {                 /* latency-bound */
    algo = NCCL_ALGO_TREE; proto = NCCL_PROTO_LL;     ch = smallChannels; band = "small/latency";
  } else {                                        /* bandwidth-bound */
    algo = NCCL_ALGO_RING; proto = NCCL_PROTO_SIMPLE; ch = largeChannels; band = "large/bandwidth";
  }

  applied = prefer(table, algo, proto, numAlgo, numProto);
  if (applied) *nChannels = ch;                  /* only steer channels if our combo is viable */

  if (logFn) logFn(NCCL_LOG_INFO, NCCL_TUNING, __FILE__, __LINE__,
                   "eylonk-tuner: coll=%d nBytes=%zu -> %s algo=%d proto=%d nChannels=%d%s",
                   collType, nBytes, band, algo, proto, applied ? ch : -1,
                   applied ? "" : " (combo unavailable, deferring to NCCL)");
  return ncclSuccess;
}

__hidden ncclResult_t pluginDestroy(void* context) { return ncclSuccess; }

#define PLUGIN_NAME "EylonSizeTuner"

const ncclTuner_v4_t ncclTunerPlugin_v4 = {
  .name = PLUGIN_NAME,
  .init = pluginInit,
  .getCollInfo = pluginGetCollInfo,
  .destroy = pluginDestroy
};
