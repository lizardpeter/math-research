# A border makes a local comparison exact across a step

**The extra work still favored direct depth.** On the GTX 970 the bordered method took **566.168 µs** over the five held-out paths. That saved 6.25% against the global rank shader in the same run, but cost 19.84% more than the fixed D32 scan at **472.436 µs**. It lost all 25 launch comparisons to that scan. The tiled D32 control averaged 454.353 µs.

Ignoring terrain height differences at a step produced **5,759,890 incorrect visibility numerators** among 13,877,248 crossing footprints. The local method matched every reference value, including on those footprints. Keeping full depth at steps is one way to avoid these errors. The border provides another, with a measurable cost.

| Held-out path | D32 tile | D32 scan | Global rank, row | Local byte, row | Certified local, row | Chosen format |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Turn | 452.848 | 475.336 | 611.756 | 600.884 | 600.360 | Byte |
| Zoom | 448.676 | 447.912 | 613.944 | 589.044 | 540.748 | Bit |
| Mesh | 453.428 | 479.340 | 586.284 | 548.640 | 499.112 | Bit |
| Lift | 454.072 | 460.904 | 596.748 | 568.592 | 568.564 | Byte |
| Drums | 462.740 | 498.688 | 610.684 | 628.576 | 622.056 | Byte |

Cells are GPU µs per frame, using the [same path statistic](TERRACES.md). On Mesh the certified local code cut 14.87% from the rank method, but lost 10.08% to tiled D32. The local producer took about 266 µs against 263 µs for D32. Its screen pass took 233 against 191 µs. The pooled p95 was 500.576 µs for the local code, 521.248 µs for the fixed scan and 454.496 µs for tiled D32. On Drums even the global rank method was faster than the local code by median in all five launches.

## Store heights in the receiver's coordinate system

Divide the original 2048² map into 32 × 32 regions of 64² texels, each on one terrace. A receiver on a given terrace can sample a different terrace at the edge of its filter. Store each region with a border of four texels on each side. This gives 72² per region and a 2304² map. The producer evaluates **26.56% more texels**. Each duplicate uses the actual caster at that location and the elevation of the region receiving the shadow.

For a center coordinate `c`, the region is `b = floor(c/64)`. The local map coordinate for offset `i` is `d = c + 8b + 4 + i`. The offsets run from −3 to +4. Thus `d` lies between `72b + 1` and `72b + 71`, so no lookup leaves the receiving region. Subtracting `8b + 4` yields the original texel. Outside the map, the producer clamps to the nearest valid texel. The measured receiver footprints are interior to the original map.

Define `h` as caster height plus the source terrace elevation minus the receiving terrace elevation. The [single-plane threshold](CODES.md) now applies. Compare `h` to an integer `T` in 45 through 84 by comparing `clamp(h − 45, 0, 40)` to `T − 45`. A single visibility bit is sufficient if no possible `h` lies in 46 through 84. Enumerating the possible elevations and moving heights certifies Court, Grating, Zoom and Mesh on all eight phases. The other four paths use the byte representation. That certificate depends on these known inputs.

## Reproduction

```text
python borders.py --detail
python borders.py --check-only
python borders.py --run --save new-borders
```

Use the [frame protocol](README.md#checks-and-reproduction) and the [same terraces and paths](TERRACES.md). Choose separately among the eight existing controls and the four local candidates on Court, Near and Grating. Freeze both methods before timing the other five paths. The totals charge production, synchronization, projection, filtering and final RGBA shading. The local bit path uses 32-lane ballots. A 72-texel row can cross a word boundary. Each lane uses its own receiving region when creating the horizontal words.

The [reader](borders.py) checks the border mapping, integer boundaries and frame statistics against the [previous reference](terraces/check.csv). The [CPU checks](borders.hpp) examine every new texel and independently recompute the negative control on every 8×8 footprint spanning a region edge, including taps with zero weight. The [shader](borders.slang) and the other timed paths passed 805,306,368 final pixel checks and as many visibility and route checks. All 36 modules passed SPIR-V validation. A separate run used synchronization validation.

[Checks and negative controls](borders/check.csv) · [Training](borders/train.csv) · [Choice](borders/selection.csv) · [Held-out times](borders/held.csv) · [Stage profiles](borders/stages.csv) · [Registers](borders/stats.csv)
