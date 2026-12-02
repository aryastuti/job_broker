"""Domain thesaurus: everyday wording and raw error text -> the same concept.

Why: users say "exit code 137", "disk is full" or "loss turned to NaN"; the logs say
"OOMKilled", "no space left on device", "Divergence detected". Plain keyword search cannot
connect them. Each concept is a list of regex fragments covering the general vocabulary of that
failure type (how engineers describe it), not copied from the labelled questions. The same
rules run on indexed logs and on queries, and concept overlap is one of the three ranking
signals. Known cost: coverage is bounded by this vocabulary; see README "Limitations".
"""
import re

CONCEPTS = {
    "gpu_oom": [
        r"out of memory", r"\boom\b", r"oom[- ]?kill", r"memory (?:exhaust|error|limit|usage|leak)", r"exit(?:ed)?(?: with)? code 137",
        r"\b137\b", r"gpu memory", r"\bvram\b", r"cuda.{0,30}memory", r"not enough memory", r"ran out of memory",
        r"memory.{0,15}(?:full|exceed|insufficient|too (?:big|large|much))", r"(?:card|gpu|device).{0,25}memory",
        r"cannot allocate", r"tensor allocation", r"allocat\w* .{0,20}(?:tensor|memory)", r"killed.{0,20}memory",
        r"(?:kernel|container|pod|process).{0,20}killed|killed by the (?:kernel|oom)|sigkill|signal 9"],
    "nccl_comm": [
        r"nccl", r"all-?reduce", r"collective", r"communicator", r"\branks?\b", r"multi-?gpu", r"distributed", r"process group",
        r"interconnect", r"\bhang\w*", r"\bgloo\b|\bmpi\b|\bhorovod\b|\bbarrier\b",
        r"gpu.{0,15}communicat", r"(?:stuck|freez)\w*.{0,30}(?:gpu|rank|node|all|worker)",
        r"sync\w*.{0,25}(?:gradient|weight|machine|node|worker|gpu|host)", r"between (?:machines|nodes|workers|gpus|hosts)",
        r"(?:lost|dropped|broken|reset).{0,10}connection|connection (?:reset|lost|dropped)", r"\bworkers?\b.{0,25}(?:timeout|timed|lost|unreachable)"],
    "training_diverged": [
        r"\bnans?\b", r"not[- ]a[- ]number", r"diverg", r"blew up|blow(?:n)? up|blowing up", r"explod", r"infinit", r"\binf\b",
        r"gradient.{0,20}(?:inf|nan|overflow|large|huge|blow)", r"loss.{0,30}(?:spik|increas|explod|nan|inf|jump|went|turn|became|shot|blew)",
        r"(?:weights?|parameters?|activations?).{0,25}(?:nan|inf\b|corrupt|became)", r"optimi[sz]er.{0,20}(?:gave up|fail|abort)",
        r"unstable|instabil", r"learning rate.{0,20}too (?:high|large)", r"(?:numerical|fp16) overflow|loss scale"],
    "disk_full": [
        r"no space left", r"no (?:free |more )?(?:disk )?space", r"(?:free|available) (?:disk )?space", r"out of (?:disk|space|storage)",
        r"\bdisk\b", r"disk.{0,15}(?:full|usage|space|quota)", r"(?:device|volume|storage|scratch|filesystem|partition).{0,25}(?:full|exhaust|100%)",
        r"\bscratch\b", r"quota exceeded", r"\benospc\b", r"\b100%", r"(?:cannot|can.t|unable to|failed to) write|write failed|writing.{0,20}failed",
        r"\b(?:checkpoint|save|saving|write|writing)\b.{0,25}\b(?:fail|error|crash|die|died)",
        r"\b(?:fail|crash|die|died|error)\w*\b.{0,25}\b(?:checkpoint|saving|writing)"],
    "registry_auth": [
        r"image pull", r"pull access", r"\bregistry\b", r"\bdocker\b|\bcontainerd\b|\bpodman\b|\becr\b|\bgcr\b|\bquay\b", r"container image",
        r"(?:pull|pulling|download|downloading|fetch)\w*.{0,40}(?:image|container)",
        r"(?:image|container).{0,40}(?:pull|download|rejected|unauthori|denied|will not start|won.t start)", r"imagepull", r"pull secret"],
    "dataset_access": [
        r"permission denied|permission problem|\bpermissions?\b", r"filenotfound|file not found|no such (?:file|directory)", r"\beacces\b", r"errno (?:2|13)\b",
        r"/mnt\b|\bnfs\b|\bmount", r"training data|input data|storage policy", r"read.?only",
        r"(?:files?|data|dataset|inputs?|labels?|csv|folder|director\w+).{0,25}(?:not found|missing|absent|unavailable|permission)",
        r"(?:not found|missing|cannot find|can.t find).{0,25}(?:files?|data|dataset|inputs?|labels?|csv)",
        r"cannot (?:read|open|find|access) (?:the |my |any )?\w{0,15} ?(?:data|dataset|files?|paths?|csv|json|parquet|folder|director\w+)\b",
        r"(?:access )?denied.{0,25}(?:file|data|dataset|path|folder)"],
    "node_interrupted": [
        r"terminat\w* notice", r"interrupt", r"reclaim", r"taken (?:back|away)", r"preempt", r"\bspot\b", r"revok", r"evict", r"heartbeat missed",
        r"(?:node|machine|instance|vm|host|server).{0,25}(?:taken|removed|revoked|shut ?down|terminated|stopped|pulled|went away|disappear|vanish|gone|lost)",
        r"(?:two|2) minutes?.{0,10}(?:warning|notice)|(?:warning|notice).{0,20}(?:minutes?|seconds)|120 seconds",
        r"(?:cheap|discount)\w* (?:node|instance|machine)"],
    "auth_token": [
        r"\btokens?\b", r"expir", r"\bjwt\b", r"unauthori[sz]ed", r"forbidden", r"\b40[13]\b", r"\bauth\w*", r"\bbearer\b", r"credential",
        r"api (?:key|scope)", r"session (?:ended|timed)", r"no longer valid|invalid (?:token|credential|key)|\boauth\b|\bsso\b"],
    "cuda_mismatch": [
        r"libcud\w*", r"cu(?:dnn|blas|fft|solver|sparse)", r"undefined symbol", r"driver", r"cuda (?:version|runtime|toolkit|driver)",
        r"requires cuda", r"runtime reports", r"incompatib", r"mismatch", r"too old", r"shared object", r"cannot open shared",
        r"torch.{0,30}cuda", r"cuda.{0,30}(?:torch|pytorch|tensorflow)", r"framework.{0,10}(?:version|mismatch)", r"compatib",
        r"(?:built|compiled) for.{0,30}cuda|(?:newer|older) cuda|installed driver", r"driver.{0,30}(?:support|version|older|newer|insufficient)",
        r"library not found|\.so\b|libnvidia|nvidia-smi", r"(?:import\w*).{0,20}(?:torch|tensorflow)"],
}
_PATTERNS = {name: [re.compile(p) for p in patterns] for name, patterns in CONCEPTS.items()}
_COMPILED = {name: re.compile("|".join(f"(?:{p})" for p in patterns)) for name, patterns in CONCEPTS.items()}


def concepts_of(text: str) -> frozenset:
    low = text.lower()
    return frozenset(name for name, rx in _COMPILED.items() if rx.search(low))


def concept_support(text: str) -> dict:
    """concept -> how many of its phrases appear in the text (only concepts that appear at all).
    A query that says "libcudnn ... shared object" backs the CUDA concept with several phrases but
    the dataset concept with one ("cannot open ... file"); more evidence should count for more."""
    low = text.lower()
    support = {name: sum(1 for rx in rxs if rx.search(low)) for name, rxs in _PATTERNS.items()}
    return {name: n for name, n in support.items() if n}
