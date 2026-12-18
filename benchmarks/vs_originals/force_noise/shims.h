/* Stand-ins for FORCE's ARD, brick and allocation helpers, so that FORCE's own screen_noise (copied verbatim into
 * noise_harness.c by make_harness.sh) runs on plain arrays. One brick_t is one date of the ARD (one band, nc pixels).
 *
 * FORCE 3.11.00, Copyright (C) 2013-2022 David Frantz, GPL-3.0-or-later; the shims are Zeit's, same license. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <stdbool.h>
#include <time.h>
#include <omp.h>

#define SUCCESS 0
#define FAILURE 1
#define CANCEL  2

typedef unsigned char small;

typedef struct {
  int nc;        /* pixels */
  short nodata;
  int ce;        /* days since the current era, FORCE's calendar (year*365+doy) */
} brick_t;

typedef struct {
  brick_t *MSK;  /* the brick of the mask: only its number of pixels is read */
  brick_t *DAT;  /* the brick of the data: nodata and ce */
  bool *msk;     /* [pixel] */
  short **dat;   /* [band][pixel], one band */
} ard_t;

typedef struct {
  float above_noise;
  float below_noise;
} par_qai_t;

static int   get_brick_chunkncells(brick_t *b){ return b->nc; }
static short get_brick_nodata(brick_t *b, int band){ (void)band; return b->nodata; }
static int   get_brick_ce(brick_t *b, int band){ (void)band; return b->ce; }
static small *get_band_small(brick_t *b, int band){ (void)b; (void)band; return NULL; }

/* alloc-cl.c's alloc, as it behaves: zeroed memory */
static void alloc(void **ptr, size_t n, size_t size){ *ptr = calloc(n, size); }
