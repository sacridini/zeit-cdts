/* The Landsat harness of the Level 1 comparison (Zeit), compiled against FORCE 3.11.00's own headers and linked with FORCE's
 * own object files (see make_harness.sh), so that `parse_metadata` (`parse_metadata_landsat`, `parse_metadata_band` and
 * `check_metadata`), `bounds_level1` (with `impulse_noise_level1`), `sun_target_view` and `convert_level1` run as the L2PS
 * runs them. Copyright (C) 2013-2022 David Frantz, GPL-3.0-or-later, for what it links; this file is Zeit's, same license.
 *
 * `parse_metadata` is the real one: it finds the `*MTL.txt` of the scene directory, reads it, and opens the first band file
 * with GDAL for the projection (GeoTIFFs under the names of the MTL). `read_level1` is not run: the digital numbers are
 * given, in a brick of the size the MTL says (no window). `check_metadata` calls `exit(1)` on an unacceptable tier: the
 * process ends with status 1 and "Unacceptable tier." on stdout.
 *
 *   l1_landsat_harness scene_dir out.bin max_tier impulse bufnodata [dn.bin]
 *     scene_dir: FORCE's d_level1 (the directory of the MTL file and of the bands)
 *     dn.bin (little endian): int32 nx, ny; uint16 dn[nb][nx*ny]
 *     out.bin: int32 status (0 ok, 1 parse_metadata failed, 2 later failure);
 *       int32 nb; per band: int32 rsr_band, float32 lmax, lmin, qmax, qmin, rmul, radd, k1, k2, wavelength;
 *         char fname[1024], char domain[16];
 *       char sensor[8]; int32 dtype, sat, tier, b_temp, b_cirrus (-1 if none); char refsys_id[8];
 *       int32 year, month, day, doy, hh, mm, ss, tz; float64 res, ulx, uly; int32 ncols, nrows;
 *       int32 atc_nx, atc_ny; float64 atc_res;
 *       if dn.bin: int32 status (0 ok, 2 bounds_level1 failed: nothing follows); int32 nx, ny; int16 qai_bounds[nx*ny] (after bounds_level1);
 *         float32 cZEN[atc_nx*atc_ny] (after sun_target_view); int16 qai[nx*ny] (after convert_level1);
 *         int16 toa[nb][nx*ny]. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "read-ll.h"
#include "atc-ll.h"
#include "sunview-ll.h"
#include "../cross-level/date-cl.h"

/* brdf_factor of brdf-ll.c is not linked (nothing here calls it) */
int brdf_factor(brick_t *sun, brick_t *view, brick_t *cor, int g){ (void)sun; (void)view; (void)cor; (void)g; return SUCCESS; }

static void w32(FILE *f, int v){ fwrite(&v, 4, 1, f); }
static void wf(FILE *f, float v){ fwrite(&v, 4, 1, f); }
static void wd(FILE *f, double v){ fwrite(&v, 8, 1, f); }
static void wstr(FILE *f, const char *s, int n){ char buf[NPOW_10 + 1] = {0}; strncpy(buf, s, n - 1); fwrite(buf, 1, n, f); }

int main(int argc, char **argv){
  if (argc < 6){ fprintf(stderr, "usage: l1_landsat_harness scene_dir out.bin max_tier impulse bufnodata [dn.bin]\n"); return 2; }
  FILE *fo = fopen(argv[2], "wb");
  if (fo == NULL) return 2;

  GDALAllRegister();

  par_ll_t *pl2 = allocate_param_lower();
  pl2->params = allocate_params();
  strcpy(pl2->params->log, "harness"); /* set_brick_par copies it (an empty string is refused) */
  snprintf(pl2->d_level1, NPOW_10, "%s", argv[1]);
  snprintf(pl2->b_level1, NPOW_10, "harness");
  pl2->tier = atoi(argv[3]); pl2->impulse = atoi(argv[4]); pl2->bufnodata = atoi(argv[5]);
  pl2->doreproj = 0; pl2->dotile = 0;
  pl2->nthread = 1; pl2->ithread = 0;
  pl2->res_sentinel2 = 10; pl2->res_landsat = 30;
  default_gdaloptions(_FMT_GTIFF_, &pl2->gdalopt);
  pl2->d_temp = strdup("/tmp"); pl2->d_log = strdup("NULL"); pl2->d_aod = strdup("NULL"); pl2->d_wvp = strdup("NULL");
  pl2->fdem = strdup("NULL");

  meta_t *meta = NULL; brick_t *DN = NULL; int mission = 0;
  if (parse_metadata(pl2, &meta, &DN, &mission) == FAILURE){ w32(fo, 1); fclose(fo); return 0; }
  if (mission != LANDSAT){ w32(fo, 1); fclose(fo); return 0; }

  int nb = get_brick_nbands(DN);
  int b_temp = find_domain(DN, "TEMP"), b_cirrus = find_domain(DN, "CIRRUS");
  w32(fo, 0);
  w32(fo, nb);
  for (int b = 0; b < nb; b++){
    cal_t *c = &meta->cal[b];
    char dom[32]; get_brick_domain(DN, b, dom, 32);
    w32(fo, c->rsr_band);
    wf(fo, c->lmax); wf(fo, c->lmin); wf(fo, c->qmax); wf(fo, c->qmin); wf(fo, c->rmul); wf(fo, c->radd); wf(fo, c->k1); wf(fo, c->k2);
    wf(fo, get_brick_wavelength(DN, b));
    wstr(fo, c->fname, NPOW_10); wstr(fo, dom, 16);
  }
  char sensor[32]; get_brick_sensor(DN, 0, sensor, 32); wstr(fo, sensor, 8);
  w32(fo, meta->dtype); w32(fo, meta->sat); w32(fo, meta->tier); w32(fo, b_temp); w32(fo, b_cirrus);
  wstr(fo, meta->refsys_id, 8);
  date_t date = get_brick_date(DN, 0);
  w32(fo, date.year); w32(fo, date.month); w32(fo, date.day); w32(fo, date.doy); w32(fo, date.hh); w32(fo, date.mm);
  w32(fo, date.ss); w32(fo, date.tz);
  wd(fo, get_brick_res(DN)); wd(fo, get_brick_ulx(DN)); wd(fo, get_brick_uly(DN));
  w32(fo, get_brick_ncols(DN)); w32(fo, get_brick_nrows(DN));

  atc_t *atc = allocate_atc(pl2, meta, DN);
  if (atc == NULL){ fprintf(stderr, "allocate_atc failed\n"); return 2; }
  int anx = get_brick_ncols(atc->xy_sun), any = get_brick_nrows(atc->xy_sun);
  w32(fo, anx); w32(fo, any); wd(fo, get_brick_res(atc->xy_sun));

  if (argc > 6){
    FILE *fi = fopen(argv[6], "rb");
    if (fi == NULL){ fclose(fo); return 2; }
    int nx, ny;
    if (fread(&nx, 4, 1, fi) != 1 || fread(&ny, 4, 1, fi) != 1) return 2;
    if (nx != get_brick_ncols(DN) || ny != get_brick_nrows(DN)){ fprintf(stderr, "dn size is not the MTL's\n"); return 2; }
    int nc = nx * ny;
    /* read_level1 stand-in: the bands, in the brick of the metadata's size */
    allocate_brick_bands(DN, nb, nc, _DT_USHORT_);
    ushort **dn = get_bands_ushort(DN);
    for (int b = 0; b < nb; b++) if (fread(dn[b], 2, nc, fi) != (size_t)nc) return 2;
    fclose(fi);

    brick_t *QAI = NULL, *TOA = NULL;
    if (bounds_level1(meta, DN, &QAI, pl2) == FAILURE){ w32(fo, 2); fclose(fo); return 0; }
    w32(fo, 0);
    w32(fo, nx); w32(fo, ny);
    fwrite(get_band_short(QAI, 0), 2, nc, fo);
    if (sun_target_view(pl2, meta, LANDSAT, atc, QAI) != SUCCESS){ fprintf(stderr, "sun_target_view failed\n"); return 2; }
    fwrite(get_band_float(atc->xy_sun, cZEN), 4, anx * any, fo);
    if (convert_level1(meta, mission, atc, DN, &TOA, QAI) != SUCCESS){ fprintf(stderr, "convert_level1 failed\n"); return 2; }
    fwrite(get_band_short(QAI, 0), 2, nc, fo);
    short **toa = get_bands_short(TOA);
    for (int b = 0; b < nb; b++) fwrite(toa[b], 2, nc, fo);
  }
  fclose(fo);
  return 0;
}
