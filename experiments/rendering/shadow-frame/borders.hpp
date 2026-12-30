#pragma once

constexpr int padded = 32 * 72;
bool bitBorder(int scene) { return scene == 0 || scene == 2 || scene == 4 || scene == 5; }

void checkBorders(const Reference &ref, int scene, int source, const U *words) {
    bool binary = source == 7 && bitBorder(scene);
    U incorrect = 0;
#pragma omp parallel for num_threads(4) reduction(+ : incorrect)
    for (int j = 0; j < padded; j++) {
        int y = clamp((j / 72) * 64 + (j % 72) - 4, 0, Z - 1);
        for (int i = 0; i < padded; i++) {
            int x = clamp((i / 72) * 64 + (i % 72) - 4, 0, Z - 1);
            int receiver = elevation((i / 72) * 64, (j / 72) * 64, scene);
            int h = floorDepth(x, y) - ref.depth[y * Z + x] - receiver;
            int q = j * padded + i;
            if (binary) {
                incorrect += h > 45 && h <= 84;
                incorrect += ((words[q / 32] >> (q % 32)) & 1) != (h <= 45);
            } else {
                incorrect += int((words[q / 4] >> (8 * (q % 4))) & 255) != clamp(h - 45, 0, 40);
            }
        }
    }
    test(!incorrect, "invalid extended map");
}

// Negative control. Sample the original caster, but incorrectly extend
// the center terrace through its neighbors. Interior footprints cannot fail.
pair<int, int> seamControl(const Reference &ref, int scene, int t) {
    int crossed = 0, wrong = 0;
#pragma omp parallel for num_threads(4) reduction(+ : crossed, wrong)
    for (int q = 0; q < S * S; q++) {
        Projection p(q % S, q / S, scene, t);
        int x = p.u / 16 - 3, y = p.v / 16 - 3, fx = p.u % 16, fy = p.v % 16;
        if (x / 64 == (x + 7) / 64 && y / 64 == (y + 7) / 64)
            continue;
        crossed++;
        U score = 0;
        for (int j = 0; j < 8; j++) {
            int row = 0;
            for (int i = 0; i < 8; i++) {
                int z = ref.depth[(y + j) * Z + x + i] + elevation(x + i, y + j, scene) - p.level;
                if (z >= p.threshold())
                    row += i == 0 ? 16 - fx : i == 7 ? fx : 16;
            }
            score += row * (j == 0 ? 16 - fy : j == 7 ? fy : 16);
        }
        wrong += score != ref.visible[q];
    }
    return {crossed, wrong};
}
