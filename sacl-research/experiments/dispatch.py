"""Generate all (config, seed) jobs and shard round-robin into K worker files."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.run_matrix import build_matrix
K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
jobs = []
for e in build_matrix():
    for s in e["seeds"]:
        jobs.append((e["name"], s))
# big groups first for better load balance (round robin already mixes)
os.makedirs("results/shards", exist_ok=True)
for k in range(K):
    with open(f"results/shards/shard{k}.txt", "w") as f:
        for i, (nm, s) in enumerate(jobs):
            if i % K == k:
                f.write(f"{nm}\t{s}\n")
print(f"{len(jobs)} jobs into {K} shards")
