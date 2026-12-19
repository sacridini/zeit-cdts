## The Octave side of benchmarks/vs_originals/fmask4_landsat.py: for each line of FMASK_DIR/cases.txt,
##   "land <id> rows cols <sensor> hasdem hascirrus hastopo zen azi"   the chain of autoFmask.m for one Landsat 30 m scene
##   "norm <id> rows cols hasdem"                                      NormalizeBT and its recorder, alone
##   "params <id> 0 0 <sensor>"                                         FmaskParameters of a sensor
## The original .m files of Fmask 4.7 (FMASK_SRC on the path) are called as they are; none is edited (NormalizeBT_rec.m is
## a copy with a recorder line added, made by the harness). The shims (FMASK_SHIMS: imresize, fmask_disk, the patched @strel,
## bwlabeln, rng, randperm, and graythresh as MATLAB documents it) are first in the path.
pkg load image statistics
global FMASK_ORIG_IMRESIZE FMASK_ORIG_BWLABELN FMASK_RNG_HI FMASK_RNG_LO FM_NORM
FMASK_ORIG_IMRESIZE = @imresize;
FMASK_ORIG_BWLABELN = @bwlabeln;
FMASK_RNG_HI = uint64 (0);
FMASK_RNG_LO = uint64 (1);
if (! isempty (getenv ("FMASK_SRC")))
  addpath (getenv ("FMASK_SRC"));
endif
addpath (fileparts (mfilename ("fullpath")));
addpath (getenv ("FMASK_SHIMS"));
dir = getenv ("FMASK_DIR");

function x = rd (f, rows, cols, cls)
  fid = fopen (f, "rb");
  x = fread (fid, [cols, rows], [cls "=>" cls])';
  fclose (fid);
endfunction

function wr (f, x, cls)
  fid = fopen (f, "wb");
  fwrite (fid, x', cls);
  fclose (fid);
endfunction

## autoFmask.m lines 135-251 for a Landsat scene, from the TOA and BT bands on (LoadData and nd2toarbt are not run). The
## calls, their arguments and their order are those of autoFmask.m; the only things that are not: the data come from files,
## and every result is also written. Between them, the values the .m keeps inside are recomputed by literal replicas.
function fm_land_scene (dir, id, rows, cols, sensor, hasdem, hascirrus, hastopo, zen, azi)
  global FM_NORM
  b = [dir "/" id];
  td.BandBlue   = rd ([b ".blue"],   rows, cols, "single");
  td.BandGreen  = rd ([b ".green"],  rows, cols, "single");
  td.BandRed    = rd ([b ".red"],    rows, cols, "single");
  td.BandNIR    = rd ([b ".nir"],    rows, cols, "single");
  td.BandSWIR1  = rd ([b ".swir1"],  rows, cols, "single");
  td.BandSWIR2  = rd ([b ".swir2"],  rows, cols, "single");
  td.BandCirrus = [];
  if (hascirrus)
    td.BandCirrus = rd ([b ".cirrus"], rows, cols, "single");
  endif
  td.BandVRE3   = [];
  td.BandNIR8   = [];
  td.BandBT     = rd ([b ".bt"],     rows, cols, "single");
  td.SatuBlue   = logical (rd ([b ".sb"], rows, cols, "uint8"));
  td.SatuGreen  = logical (rd ([b ".sg"], rows, cols, "uint8"));
  td.SatuRed    = logical (rd ([b ".sr"], rows, cols, "uint8"));
  dem = []; slope = []; aspect = []; water_occur = [];
  if (hasdem)
    dem = rd ([b ".dem"], rows, cols, "single");
  endif
  if (hastopo)
    slope = rd ([b ".slope"], rows, cols, "single");
    aspect = rd ([b ".aspect"], rows, cols, "single");
  endif
  data_meta.Dim = [rows cols];
  data_meta.Resolution = [30 30];
  data_meta.Sensor = sensor;
  data_meta.Zen = zen;
  data_meta.Azi = azi;
  angles_view = [];

  default_paras = FmaskParameters (sensor);
  tpw = default_paras.ThinWeight;
  resolution = default_paras.OutputResolution;
  cldpix = default_paras.CloudBuffer;
  sdpix = default_paras.CloudShadowBuffer;
  snpix = default_paras.SnowBuffer;
  expdpix = round (default_paras.PFPCLayerExtensinRadius / resolution);
  erdpix = round (default_paras.PFPCErosionRadius / resolution);
  cldprob = default_paras.CloudProbabilityThershold;
  isShadowater = default_paras.ShadowWater;

  mask = ObservMask (td.BandBlue);
  wr ([b ".mask"], mask, "uint8");
  if (! isempty (dem))
    dem_nan = isnan (dem);
    dem(dem_nan) = double (prctile (dem(! dem_nan & mask), 0.001));
    clear dem_nan;
  endif
  ndvi = NDVI (td.BandRed, td.BandNIR);
  ndsi = NDSI (td.BandGreen, td.BandSWIR1);
  cdi = CDI (td.BandVRE3, td.BandNIR8, td.BandNIR);
  wr ([b ".cdiempty"], isempty (cdi), "uint8");
  satu_Bv = Saturate (td.SatuBlue, td.SatuGreen, td.SatuRed);
  td.SatuBlue = [];
  wr ([b ".ndvi"], ndvi, "single");
  wr ([b ".ndsi"], ndsi, "single");
  wr ([b ".satubv"], satu_Bv, "uint8");

  psnow = DetectSnow (data_meta.Dim, td.BandGreen, td.BandNIR, td.BandBT, ndsi);
  wr ([b ".psnow0"], psnow, "uint8");
  [water, waterAll] = DetectWater (data_meta.Dim, mask, td.BandNIR, ndvi, psnow, slope, water_occur);
  wr ([b ".water"], water, "uint8");
  wr ([b ".waterall"], waterAll, "uint8");

  [idplcd, BandCirrusNormal, whiteness, HOT] = DetectPotentialPixels (mask, td, dem, ndvi, ndsi, satu_Bv);
  wr ([b ".idplcd0"], idplcd, "uint8");
  wr ([b ".cnempty"], isempty (BandCirrusNormal), "uint8");
  if (! isempty (BandCirrusNormal))
    wr ([b ".cn"], BandCirrusNormal, "double");
  endif
  wr ([b ".whiteness"], whiteness, "single");
  wr ([b ".hot"], HOT, "single");
  td.BandBlue = [];
  td.BandRed = [];
  td.BandSWIR2 = [];
  clear satu_Bv;
  td.BandCirrus = BandCirrusNormal;
  clear BandCirrusNormal;

  abs_snow = DetectAbsSnow (td.BandGreen, td.SatuGreen, ndsi, psnow, data_meta.Resolution(1));
  wr ([b ".absempty"], isempty (abs_snow), "uint8");
  if (! isnan (abs_snow))
    wr ([b ".abssnow"], abs_snow, "uint8");
    idplcd(abs_snow == 1) = 0; clear abs_snow;
  endif
  wr ([b ".idplcd"], idplcd, "uint8");

  ndbi = NDBI (td.BandNIR, td.BandSWIR1);
  wr ([b ".ndbi"], ndbi, "single");
  [sum_clr, pcloud_all, idlnd, t_templ, t_temph] = DetectPotentialCloud (data_meta, mask, water, td, dem, ndvi, ndsi, ndbi, idplcd, whiteness, HOT, tpw, cldprob);
  wr ([b ".sumclr"], sum_clr, "double");
  wr ([b ".cloud"], pcloud_all, "uint8");
  wr ([b ".idusedempty"], isempty (idlnd), "uint8");
  if (! isempty (idlnd))
    wr ([b ".idused"], idlnd, "uint8");
  endif
  wr ([b ".tl"], [t_templ t_temph], "double");
  wr ([b ".tlclass"], strcmp (class (t_templ), "single"), "uint8");

  ## the values the .m keeps inside DetectPotentialCloud.m, by literal replicas of its lines 56-123 (sum_clr > 40000)
  if (sum_clr > 40000)
    l_pt = 0.175; h_pt = 1 - l_pt;
    idclr = idplcd == false & mask == 1;
    idlnd_ = idclr & water == false;
    idwt = idclr & water == true;
    prob_thin = 0;
    if (! isempty (td.BandCirrus))
      prob_thin = probThin (td.BandCirrus);
    endif
    wprob_temp = probwTemperature (td.BandBT, idwt, h_pt);
    wr ([b ".wprob_temp"], wprob_temp, "single");
    wr ([b ".wtclass"], strcmp (class (wprob_temp), "single"), "uint8");
    wprob_brightness = probwBrightness (td.BandSWIR1);
    lndptm = 100 * sum (idlnd_(:)) / sum (mask(:));
    if (lndptm >= 0.1)
      idused = idlnd_;
    else
      idused = idclr;
    endif
    ## NormalizeBT_rec.m is NormalizeBT.m with two recorder lines (the harness makes it); DetectPotentialCloud above calls the
    ## original, and its t_templ and t_temph come from the same normalized BT, which the comparison of them proves equal.
    FM_NORM = [];
    BTn = NormalizeBT_rec (data_meta.Dim, dem, mask, td.BandBT, idused, l_pt, h_pt, data_meta.Resolution(1));
    wr ([b ".btn"], BTn, "double");
    wr ([b ".btnclass"], strcmp (class (BTn), "double"), "uint8");
    wr ([b ".normn"], numel (FM_NORM), "double");
    if (! isempty (FM_NORM))
      wr ([b ".normb"], FM_NORM.b, "double");
      wr ([b ".norms"], FM_NORM.stats, "double");
      wr ([b ".normids"], FM_NORM.ids, "double");
    wr ([b ".normall"], FM_NORM.dem_all, "double");
    wr ([b ".normbt"], FM_NORM.dem_bt, "double");
      wr ([b ".normx"], FM_NORM.x, "double");
      wr ([b ".normy"], FM_NORM.y, "double");
    endif
    [lprob_temp, tl2, th2] = problTemperature (BTn, idused, l_pt, h_pt);
    wr ([b ".lprob_temp"], lprob_temp, "double");
    wr ([b ".ltclass"], strcmp (class (lprob_temp), "double"), "uint8");
    wr ([b ".tl2"], [tl2 th2], "double");
    lprob_vari = problSpectralVaribility (ndvi, ndsi, ndbi, whiteness, td.SatuGreen, td.SatuRed);
    lprob_brightness = 1;
    wprob_final = wprob_temp .* wprob_brightness + tpw .* prob_thin;
    wprob_final = 100 .* wprob_final;
    wclr_h = prctile (wprob_final(idwt), 100 * h_pt);
    lprob_final = lprob_temp .* lprob_vari .* lprob_brightness + tpw .* prob_thin;
    lprob_final = 100 .* lprob_final;
    clr_h = prctile (lprob_final(idlnd_), 100 * h_pt);
    wclr_max = wclr_h + cldprob;
    clr_max = clr_h + cldprob;
    wr ([b ".lprob"], lprob_final, "single");
    wr ([b ".wprob"], wprob_final, "single");
    wr ([b ".thr"], [clr_max wclr_max], "single");
    wr ([b ".probclass"], [strcmp(class(lprob_final),"single") strcmp(class(wprob_final),"single") strcmp(class(clr_max),"single") strcmp(class(wclr_max),"single")], "uint8");
    wr ([b ".thin"], double (isempty (td.BandCirrus)), "double");
    clear lprob_temp lprob_vari wprob_temp wprob_brightness;
  endif
  idplcd_keep = idplcd;
  clear ndsi idplcd whiteness HOT tpw cldprob;
  td.SatuGreen = [];
  td.SatuRed = [];
  td.BandCirrus = [];

  ## DetectPotentialFalsePositivePixels.m with the BT: the Otsu level and the cold level inside, by a replica of lines 4-24
  enh = EnhanceLine (ndbi);
  wr ([b ".ndbienh"], enh, "single");
  pf0 = (enh > 0) & (enh > ndvi) & mask & water == 0;
  wr ([b ".pf0n"], sum (pf0(:)), "double");
  if (any (pf0(:)))
    bt_pfpl = td.BandBT(pf0 == 1);
    t = graythresh (bt_pfpl);
    BW = imbinarize (bt_pfpl, t);
    cold_tmp = min (bt_pfpl(BW));
    cold = -1;
    if (! isempty (cold_tmp))
      cold = double (cold_tmp(1));
    endif
    wr ([b ".otsu"], [double(t) double(isempty (cold_tmp)) cold], "double");
  endif
  pfpl = DetectPotentialFalsePositivePixels (mask, psnow, slope, ndbi, ndvi, td.BandBT, cdi, water, data_meta.Resolution(1));
  wr ([b ".pfpl_raw"], pfpl, "uint8");
  clear ndbi ndvi;
  if (expdpix > 0)
    PFPCEs = strel ("square", 2 * expdpix + 1);
    pfpl = imdilate (pfpl, PFPCEs);
    clear PFPCEs;
  endif
  wr ([b ".pfpl"], pfpl, "uint8");

  pcloud = ErodeCommissons (data_meta, pcloud_all, pfpl, water, cdi, erdpix);
  clear cdi;
  wr ([b ".pcloud_eroded"], pcloud, "uint8");

  cs_final = zeros (data_meta.Dim, "uint8");
  cs_final(water == 1) = 1;

  tshadow = 0; tmatch = 0;
  if (sum_clr <= 40000)
    pcloud = pcloud > 0;
    pshadow = ! pcloud;
    wr ([b ".path"], 0, "uint8");
    pcloud0 = pcloud;
  else
    tic;
    pshadow = DetectPotentialCloudShadow (data_meta, td.BandNIR, td.BandSWIR1, idlnd, mask, slope, aspect);
    tshadow = toc;
    wr ([b ".pshadow_pot"], pshadow, "uint8");
    td.BandNIR = [];
    td.BandSWIR1 = [];
    data_bt_c = td.BandBT;
    tic;
    [sim, pcloud, pshadow] = MatchCloudShadow (mask, pcloud, pshadow, isShadowater, waterAll, dem, data_bt_c, t_templ, t_temph, data_meta, sum_clr, 14, angles_view);
    tmatch = toc;
    wr ([b ".sim"], sim(:)', "double");
    wr ([b ".match_cloud"], pcloud, "uint8");
    wr ([b ".match_shadow"], pshadow, "uint8");
    wr ([b ".path"], 1, "uint8");
    pcloud0 = pcloud;
    [pcloud, pshadow, psnow] = BufferMasks (pcloud, cldpix, pshadow, sdpix, psnow, snpix);
  endif
  wr ([b ".pcloud0"], pcloud0, "uint8");
  wr ([b ".pcloud"], pcloud, "uint8");
  wr ([b ".pshadow"], pshadow, "uint8");
  wr ([b ".psnow"], psnow, "uint8");

  cs_final(psnow == 1) = 3;
  cs_final(pshadow == 1) = 2;
  cs_final(pcloud == 1) = 4;
  cs_final(mask == 0) = 255;
  wr ([b ".cs_final"], cs_final, "uint8");
  clr_pct = 100 * (1 - sum (pcloud(:)) / sum (mask(:)));
  wr ([b ".clrpct"], clr_pct, "double");
  printf ("  scene %s: DetectPotentialCloudShadow %.1f s, MatchCloudShadow %.1f s\n", id, tshadow, tmatch);
endfunction

## FmaskParameters of one sensor.
function fm_land_params (dir, id, sensor)
  b = [dir "/" id];
  prm = FmaskParameters (sensor);
  wr ([b ".prm"], [prm.CloudBuffer prm.CloudShadowBuffer prm.SnowBuffer prm.ThinWeight prm.CloudProbabilityThershold ...
                   prm.PFPCLayerExtensinRadius prm.PFPCErosionRadius prm.OutputResolution prm.ShadowWater], "double");
endfunction

## NormalizeBT alone, with its recorder, on arrays of the harness (clear-sky pixels and the BT given), and the
## stratified sampler with the distance rule alone: files <id>.{bt,dem} single, <id>.{mask,used} uint8.
function fm_land_norm (dir, id, rows, cols, hasdem)
  global FM_NORM
  b = [dir "/" id];
  bt = rd ([b ".bt"], rows, cols, "single");
  mask = logical (rd ([b ".mask"], rows, cols, "uint8"));
  used = logical (rd ([b ".used"], rows, cols, "uint8"));
  dem = [];
  if (hasdem)
    dem = rd ([b ".dem"], rows, cols, "single");
  endif
  FM_NORM = [];
  r = NormalizeBT_rec ([rows cols], dem, mask, bt, used, 0.175, 1 - 0.175, 30);
  wr ([b ".btn"], r, "double");
  wr ([b ".btnclass"], strcmp (class (r), "double"), "uint8");
  if (! isempty (FM_NORM))
    wr ([b ".normb"], FM_NORM.b, "double");
    wr ([b ".norms"], FM_NORM.stats, "double");
    wr ([b ".normids"], FM_NORM.ids, "double");
    wr ([b ".normall"], FM_NORM.dem_all, "double");
    wr ([b ".normbt"], FM_NORM.dem_bt, "double");
    wr ([b ".normx"], FM_NORM.x, "double");
    wr ([b ".normy"], FM_NORM.y, "double");
  endif
endfunction

fid = fopen ([dir "/cases.txt"], "r");
while (true)
  ln = fgetl (fid);
  if (! ischar (ln)) break; endif
  t = strsplit (strtrim (ln), " ");
  op = t{1}; id = t{2}; rows = str2double (t{3}); cols = str2double (t{4});
  tic;
  try
    switch (op)
      case "land"
        fm_land_scene (dir, id, rows, cols, t{5}, str2double (t{6}), str2double (t{7}), str2double (t{8}), str2double (t{9}), str2double (t{10}));
      case "params"
        fm_land_params (dir, id, t{5});
      case "norm"
        fm_land_norm (dir, id, rows, cols, str2double (t{5}));
    endswitch
  catch err
    fid2 = fopen ([dir "/" id ".err"], "w"); fputs (fid2, [err.message " @ " err.stack(1).name ":" num2str(err.stack(1).line)]); fclose (fid2);
    printf ("ERROR %s: %s\n", id, err.message);
  end_try_catch
  printf ("%s %s %.3f s\n", op, id, toc);
  fflush (stdout);
endwhile
fclose (fid);
