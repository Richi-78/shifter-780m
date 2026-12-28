// One 256-thread workgroup, eight required wave32 subgroups. Number experts
// by subgroup and lane, independent of the mapping to gl_LocalInvocationID.
shared uvec2 waveSums[8];

// Exclusive offsets for (records, tiles/active experts), in expert order.
// Each wave scans the same eight subtotals to avoid another workgroup barrier.
uvec2 groupOffsets(uvec2 counts, out uvec2 total) {
  uint lane = gl_SubgroupInvocationID;
  uvec2 prefix = subgroupExclusiveAdd(counts);
  if (lane == 31u) waveSums[gl_SubgroupID] = prefix + counts;
  barrier();
  uvec2 waves = subgroupExclusiveAdd(lane < 8u ? waveSums[lane] : uvec2(0));
  total = subgroupShuffle(waves, 8u);
  return prefix + subgroupShuffle(waves, gl_SubgroupID);
}
