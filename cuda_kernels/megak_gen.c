/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   megak_gen.c
 * @brief  Generates the decode megakernel's body registry from FC_MK_REG lines in the
 *         kernel sources: megak_reg.h (body ids + host table) and megak_cases.cuh (the
 *         interpreter's switch cases).
 * @status None
 * @issues None
 * @todo   None
 *
 * A kernel the megakernel can run is registered by one comment next to it:
 *
 *   FC_MK_REG(fc_sigmoid, NOSYNC, float *x, int n)
 *
 * entry name (or "stem:entry" when another module loads it, e.g. moe_q80h), SYNC if the
 * kernel (or anything it calls) uses __syncthreads, else NOSYNC, optionally followed by HEAVY
 * (a body whose registers or shared memory would cut the interpreter's occupancy: it is left
 * out of the default build and replays as a launch), then its parameters in signature order.
 * The interpreter calls the kernel itself, compiled as a device function (megak_prelude.cuh),
 * with the arguments unpacked from the op record.
 * The host checks every registered entry against its PTX .param list at load.
 *
 * Build: cc -O1 -o megak_gen megak_gen.c; ./megak_gen <out_dir> <kernel files...>
 * (cuda_kernels/Makefile: make megak-gen). Both outputs are checked in.
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_REG 256
#define MAX_PAR 32

typedef struct {
    char entry[96], stem[64];
    int sync, heavy;
    int n;
    char type[MAX_PAR][96], name[MAX_PAR][64];
} reg_t;

static reg_t regs[MAX_REG];
static int n_regs;

static void trim(char *s)
{
    size_t n = strlen(s);
    while (n && isspace((unsigned char)s[n - 1]))
        s[--n] = 0;
    size_t i = 0;
    while (isspace((unsigned char)s[i]))
        i++;
    memmove(s, s + i, strlen(s + i) + 1);
}

/* Collapse runs of whitespace (a registration may span lines inside a comment: drop the
 * leading '*' of continuation lines). */
static void squash(char *s)
{
    char *o = s;
    int sp = 0;
    for (char *p = s; *p; p++) {
        if (*p == '\n') {
            *o++ = ' ';
            p++;
            while (*p == ' ' || *p == '\t')
                p++;
            if (*p == '*' && p[1] != '/')
                continue;
            p--;
            sp = 1;
            continue;
        }
        if (isspace((unsigned char)*p)) {
            if (!sp)
                *o++ = ' ';
            sp = 1;
        } else {
            *o++ = *p;
            sp = 0;
        }
    }
    *o = 0;
}

static int die(const char *file, const char *msg, const char *at)
{
    fprintf(stderr, "megak_gen: %s: %s near '%.60s'\n", file, msg, at);
    exit(1);
}

/* One parameter "const float *x" -> type "const float *", name "x". */
static void split_param(const char *file, char *p, char *type, char *name)
{
    trim(p);
    size_t n = strlen(p);
    size_t e = n;
    while (e && (isalnum((unsigned char)p[e - 1]) || p[e - 1] == '_'))
        e--;
    if (e == n || e == 0)
        die(file, "bad parameter", p);
    snprintf(name, 64, "%s", p + e);
    p[e] = 0;
    trim(p);
    snprintf(type, 96, "%s", p);
}

static void stem_of(const char *path, char *stem)
{
    const char *b = strrchr(path, '/');
    b = b ? b + 1 : path;
    snprintf(stem, 64, "%s", b);
    char *dot = strchr(stem, '.');
    if (dot)
        *dot = 0;
}

static void scan(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz)
        exit(1);
    buf[sz] = 0;
    fclose(f);
    for (char *p = buf; (p = strstr(p, "FC_MK_REG(")) != NULL;) {
        /* skip the macro's own mention in prose: a registration starts a comment line */
        char *q = p + strlen("FC_MK_REG(");
        int depth = 1;
        char *e = q;
        while (*e && depth) {
            if (*e == '(')
                depth++;
            else if (*e == ')')
                depth--;
            e++;
        }
        if (depth)
            die(path, "unterminated FC_MK_REG", p);
        size_t len = (size_t)(e - 1 - q);
        char *body = malloc(len + 1);
        memcpy(body, q, len);
        body[len] = 0;
        squash(body);
        p = e;
        if (strstr(body, "...")) {   /* the format line in a comment */
            free(body);
            continue;
        }
        if (n_regs == MAX_REG)
            die(path, "too many registrations", body);
        reg_t *r = &regs[n_regs];
        memset(r, 0, sizeof(*r));
        stem_of(path, r->stem);
        char *save = NULL;
        char *tok = strtok_r(body, ",", &save);
        if (!tok)
            die(path, "empty FC_MK_REG", body);
        trim(tok);
        char *colon = strchr(tok, ':');   /* "stem:entry": the module that loads it */
        if (colon) {
            *colon = 0;
            snprintf(r->stem, sizeof(r->stem), "%s", tok);
            tok = colon + 1;
        }
        snprintf(r->entry, sizeof(r->entry), "%s", tok);
        trim(r->entry);
        tok = strtok_r(NULL, ",", &save);
        if (!tok)
            die(path, "FC_MK_REG without SYNC / NOSYNC", r->entry);
        trim(tok);
        char *hv = strstr(tok, " HEAVY");   /* "SYNC HEAVY": left out of the default build */
        if (hv) {
            *hv = 0;
            r->heavy = 1;
        }
        if (!strcmp(tok, "SYNC"))
            r->sync = 1;
        else if (strcmp(tok, "NOSYNC"))
            die(path, "expected SYNC or NOSYNC [HEAVY]", tok);
        while ((tok = strtok_r(NULL, ",", &save)) != NULL) {
            if (r->n == MAX_PAR)
                die(path, "too many parameters", r->entry);
            split_param(path, tok, r->type[r->n], r->name[r->n]);
            r->n++;
        }
        for (int i = 0; i < n_regs; i++)
            if (!strcmp(regs[i].entry, r->entry))
                die(path, "entry registered twice", r->entry);
        n_regs++;
        free(body);
    }
    free(buf);
}

static void upper(const char *s, char *o)
{
    while (*s)
        *o++ = (char)toupper((unsigned char)*s++);
    *o = 0;
}

/* Size of a known scalar or pointer type; 0 if not known here (a struct: the PTX says). */
static int known_size(const char *t)
{
    if (strchr(t, '*'))
        return 8;
    char s[96];
    snprintf(s, sizeof(s), "%s", t);
    char *c = strstr(s, "const ");
    if (c == s)
        memmove(s, s + 6, strlen(s + 6) + 1);
    trim(s);
    static const char *const four[] = { "int", "unsigned", "unsigned int", "float",
                                        "uint32_t", "int32_t" };
    static const char *const eight[] = { "long long", "unsigned long long", "size_t",
                                         "double", "uint64_t", "int64_t" };
    for (size_t i = 0; i < sizeof(four) / sizeof(four[0]); i++)
        if (!strcmp(s, four[i]))
            return 4;
    for (size_t i = 0; i < sizeof(eight) / sizeof(eight[0]); i++)
        if (!strcmp(s, eight[i]))
            return 8;
    return 0;
}

static int cmp_reg(const void *a, const void *b)
{
    return strcmp(((const reg_t *)a)->entry, ((const reg_t *)b)->entry);
}

static FILE *open_out(const char *dir, const char *name)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "w");
    if (!f) {
        perror(path);
        exit(1);
    }
    fprintf(f, "/* SPDX-License-Identifier: AGPL-3.0-or-later */\n"
               "/* Copyright (C) 2026 David (Corey) Herrera */\n"
               "/**\n"
               " * @file   %s\n"
               " * @brief  Generated by megak_gen.c from the FC_MK_REG lines. DO NOT EDIT\n"
               " *         (cd cuda_kernels && make megak-gen).\n"
               " * @status None\n"
               " * @issues None\n"
               " * @todo   None\n"
               " */\n",
            name);
    return f;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: megak_gen <out_dir> <kernel files...>\n");
        return 2;
    }
    for (int i = 2; i < argc; i++)
        scan(argv[i]);
    if (!n_regs) {
        fprintf(stderr, "megak_gen: no FC_MK_REG lines\n");
        return 1;
    }
    qsort(regs, (size_t)n_regs, sizeof(regs[0]), cmp_reg);   /* stable ids across file order */

    FILE *h = open_out(argv[1], "megak_reg.h");
    fprintf(h, "#ifndef FC_MEGAK_REG_H\n#define FC_MEGAK_REG_H\n\n"
               "/* Body ids. 0 is never a body (an unknown id aborts the megakernel). */\nenum {\n"
               "    FC_MK_BODY_NONE = 0,\n");
    for (int i = 0; i < n_regs; i++) {
        char u[96];
        upper(regs[i].entry, u);
        fprintf(h, "    FC_MK_BODY_%s,\n", u + 3);   /* drop the "FC_" prefix */
    }
    fprintf(h, "    FC_MK_BODY_COUNT\n};\n\n");
    fprintf(h, "#ifndef __CUDACC__\n"
               "/* Host side: entry, source module stem, __syncthreads, parameter count and the\n"
               " * sizes of the parameters whose type is known here (0 = the PTX says). */\n"
               "typedef struct fc_mk_reg_entry {\n"
               "    const char *entry, *stem;\n"
               "    int sync, heavy, n_par;\n"
               "    signed char size[%d];\n"
               "} fc_mk_reg_entry;\n\n"
               "static const fc_mk_reg_entry fc_mk_reg[FC_MK_BODY_COUNT] = {\n",
            MAX_PAR);
    for (int i = 0; i < n_regs; i++) {
        char u[96];
        upper(regs[i].entry, u);
        fprintf(h, "    [FC_MK_BODY_%s] = { \"%s\", \"%s\", %d, %d, %d, {", u + 3, regs[i].entry,
                regs[i].stem, regs[i].sync, regs[i].heavy, regs[i].n);
        for (int k = 0; k < regs[i].n; k++)
            fprintf(h, "%s%d", k ? ", " : " ", known_size(regs[i].type[k]));
        fprintf(h, " } },\n");
    }
    fprintf(h, "};\n#endif\n\n#endif /* FC_MEGAK_REG_H */\n");
    fclose(h);

    FILE *c = open_out(argv[1], "megak_cases.cuh");
    fprintf(c, "/* Inside fc_mk_run's switch: one case per registered entry. fc_mk_a = the record's\n"
               " * packed arguments (cuLaunchKernel layout: each at its natural alignment). FC_MK_ONLY = n\n"
               " * builds an interpreter with body n alone (the per-body register census); HEAVY bodies\n"
               " * are in an FC_MK_HEAVY build only. */\n");
    for (int i = 0; i < n_regs; i++) {
        const reg_t *r = &regs[i];
        char u[96];
        upper(r->entry, u);
        if (r->heavy)   /* only in an FC_MK_HEAVY build */
            fprintf(c, "#if (!defined(FC_MK_ONLY) && defined(FC_MK_HEAVY)) || FC_MK_ONLY == %d\n",
                    i + 1);
        else
            fprintf(c, "#if !defined(FC_MK_ONLY) || FC_MK_ONLY == %d\n", i + 1);
        fprintf(c, "case FC_MK_BODY_%s: {\n", u + 3);
        for (int k = 0; k < r->n; k++) {
            if (k == 0)
                fprintf(c, "    constexpr unsigned fc_mk_o0 = 0;\n");
            else
                fprintf(c, "    constexpr unsigned fc_mk_o%d = fc_mk_next<%s, %s>(fc_mk_o%d);\n", k,
                        r->type[k - 1], r->type[k], k - 1);
            fprintf(c, "    %s const %s = fc_mk_arg<%s>(fc_mk_a, fc_mk_o%d);\n", r->type[k], r->name[k],
                    r->type[k], k);
        }
        fprintf(c, "    FC_MK_VB_LOOP(%d, %s(", r->sync, r->entry);
        for (int k = 0; k < r->n; k++)
            fprintf(c, "%s%s", k ? ", " : "", r->name[k]);
        fprintf(c, "));\n    break;\n}\n#endif\n");
    }
    fclose(c);
    printf("megak_gen: %d entries\n", n_regs);
    return 0;
}
