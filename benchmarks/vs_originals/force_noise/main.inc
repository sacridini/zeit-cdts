
/* ---- the harness (Zeit's) ------------------------------------------------------------------------------------------
 * noise_harness IN OUT
 *   IN:  int32 nt, int32 npix, float above, float below, int16 nodata, int32 ce[nt], int16 dat[npix][nt], uint8 msk[npix][nt]
 *   OUT: uint8 msk[npix][nt] after screen_noise, then int32 the return code
 */
int main(int argc, char **argv){
  if (argc != 3){ fprintf(stderr, "usage: noise_harness IN OUT\n"); return 2; }
  FILE *f = fopen(argv[1], "rb");
  if (!f){ perror("IN"); return 2; }
  int nt, npix; float above, below; short nodata;
  if (fread(&nt, 4, 1, f) != 1 || fread(&npix, 4, 1, f) != 1 || fread(&above, 4, 1, f) != 1 ||
      fread(&below, 4, 1, f) != 1 || fread(&nodata, 2, 1, f) != 1){ fprintf(stderr, "short header\n"); return 2; }
  int *ce = malloc(nt*sizeof(int));
  short *dat = malloc((size_t)nt*npix*sizeof(short));
  unsigned char *msk = malloc((size_t)nt*npix);
  if (fread(ce, 4, nt, f) != (size_t)nt || fread(dat, 2, (size_t)nt*npix, f) != (size_t)nt*npix ||
      fread(msk, 1, (size_t)nt*npix, f) != (size_t)nt*npix){ fprintf(stderr, "short body\n"); return 2; }
  fclose(f);

  brick_t *bricks = calloc(nt, sizeof(brick_t));
  ard_t *ard = calloc(nt, sizeof(ard_t));
  for (int t = 0; t < nt; t++){
    bricks[t].nc = npix; bricks[t].nodata = nodata; bricks[t].ce = ce[t];
    ard[t].MSK = &bricks[t]; ard[t].DAT = &bricks[t];
    ard[t].msk = calloc(npix, sizeof(bool));
    ard[t].dat = calloc(1, sizeof(short*));
    ard[t].dat[0] = calloc(npix, sizeof(short));
    for (int p = 0; p < npix; p++){
      ard[t].msk[p] = msk[(size_t)p*nt + t] != 0;
      ard[t].dat[0][p] = dat[(size_t)p*nt + t];
    }
  }
  par_qai_t rule = { above, below };

  int rc = screen_noise(ard, nt, NULL, &rule);

  for (int t = 0; t < nt; t++)
    for (int p = 0; p < npix; p++) msk[(size_t)p*nt + t] = ard[t].msk[p] ? 1 : 0;
  f = fopen(argv[2], "wb");
  fwrite(msk, 1, (size_t)nt*npix, f);
  fwrite(&rc, 4, 1, f);
  fclose(f);
  return 0;
}
