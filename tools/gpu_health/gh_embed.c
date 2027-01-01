/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file gh_embed.c
 * @brief Writes a PTX file as a C header: `static const char NAME[] = "...";`.
 *
 * Usage: gh_embed NAME in.ptx out.h
 *
 * @status complete
 * @issues none
 * @todo none
 */

#include <stdio.h>

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: gh_embed NAME in.ptx out.h\n");
        return 2;
    }
    FILE *in = fopen(argv[2], "rb"), *out = in ? fopen(argv[3], "w") : NULL;
    if (!in || !out) {
        fprintf(stderr, "gh_embed: cannot open %s or %s\n", argv[2], argv[3]);
        if (in)
            fclose(in);
        return 1;
    }
    fprintf(out, "/* SPDX-License-Identifier: AGPL-3.0-or-later */\n"
                 "/* Copyright (C) 2026 David (Corey) Herrera */\n"
                 "/* Generated from tools/gpu_health/gh_kernels.cu by `make gpu-health-ptx`"
                 " (nvcc, sm_37). Do not edit. */\n"
                 "#ifndef GH_KERNELS_PTX_H\n#define GH_KERNELS_PTX_H\n"
                 "static const char %s[] =\n\"", argv[1]);
    int c;
    while ((c = fgetc(in)) != EOF) {
        if (c == '\n') {
            fputs("\\n\"\n\"", out);
            continue;
        }
        if (c == '"' || c == '\\')
            fprintf(out, "\\%c", c);
        else if (c == '\t')
            fputs("\\t", out);
        else if (c < 0x20 || c > 0x7e)
            fprintf(out, "\\%03o", c);
        else
            fputc(c, out);
    }
    fputs("\";\n#endif\n", out);
    fclose(in);
    return fclose(out) ? 1 : 0;
}
