"""Unroll independent cumulative depth queries. Emit temporary C++ only."""
import re
import csv
import io

WIDTHS = (1, 2, 3, 4, 6, 8, 12, 24)


def generate():
    lines = []
    for n in WIDTHS:
        lines.append(f'extern "C" __declspec(noinline) void batch{n}(const int *z, int count, const int *t, int *out) {{')
        lines.append(f"    for(int i=0;i<24;i+={n}) {{")
        for j in range(n):
            lines.append(f"        auto c{j}=_mm256_setzero_si256();")
            lines.append(f"        auto k{j}=_mm256_set1_epi32(t[i+{j}]-1);")
        lines += ["        for(int q=0;q<count;q+=8) {",
                  "            auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(z+q));"]
        for j in range(n):
            lines.append(f"            c{j}=_mm256_sub_epi32(c{j},_mm256_cmpgt_epi32(v,k{j}));")
        lines.append("        }")
        for j in range(n):
            lines.append(f"        out[i+{j}]=horizontal(c{j});")
        lines.append("    }\n}")
    lines.append("const std::vector<Method> methods={")
    lines.extend(f'    {{"batch{n}",batch{n}}},' for n in WIDTHS)
    lines.append('    {"hist",hist}, {"table",table<1>}, {"four",table<4>}, {"eight",table<8>}};')
    return "\n".join(lines)+"\n"


def listing(text):
    """Find the repeated vector loop. Exclude setup and ABI saves."""
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow("width,compare,subtract,registers,threshold_reads,acc_reads,acc_writes,other_stack".split(","))
    for n in WIDTHS:
        body = re.split(rf"(?m)^batch{n}\s+PROC", text)[1].split("ENDP")[0]
        match = re.search(r"(?m)^\s*jl\s+(?:SHORT\s+)?(\$[\w@]+)", body)
        if not match:
            raise ValueError("vector loop not found")
        if match[1]+":" not in body[:match.start()]:
            raise ValueError("loop start not found")
        inner = body[:match.start()].split(match[1]+":")[-1].lower()
        lines = [s.partition(";")[0].strip() for s in inner.splitlines()]
        ops = [s.split()[0] for s in lines if s]
        if ops.count("vpcmpgtd") != n or ops.count("vpsubd") != n:
            raise ValueError(("unexpected vectorization", n, ops))
        stack = [s for s in lines if "ymmword ptr" in s and re.search(r"\[r(?:sp|bp)", s)]
        thresholds = [s for s in stack if re.search(r"ptr k\d+\$", s)]
        accum = [s for s in stack if re.search(r"ptr c\d+\$", s)]
        writes = sum("ymmword ptr" in s.split(",")[0] for s in accum)
        writer.writerow([n, ops.count("vpcmpgtd"), ops.count("vpsubd"),
                         len(set(re.findall(r"\bymm\d+\b", inner))), len(thresholds),
                         len(accum)-writes, writes, len(stack)-len(accum)-len(thresholds)])
    return stream.getvalue()
