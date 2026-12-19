## Recorder of NormalizeBT: fmask4_landsat.py makes NormalizeBT_rec.m (a copy of NormalizeBT.m with two lines added) so that the
## values the .m keeps inside can be compared: the samples of the stratified sampling ("ids", after stratiedSampleHanlder, the
## .m clears them soon after) and the fit ("fit", after regress: the coefficients, the statistics and the data of the fit).
function fm_rec_norm (kind, a, b, c, d)
  global FM_NORM
  if (strcmp (kind, "ids"))
    FM_NORM.ids = double (a(:)');
    FM_NORM.dem_all = double (b(:)');
    FM_NORM.dem_bt = double (c(:)');
  else
    FM_NORM.b = double (a(:)');
    FM_NORM.stats = double (b(:)');
    FM_NORM.x = double (c(:)');
    FM_NORM.y = double (d(:)');
  endif
endfunction
