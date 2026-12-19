## Shim of graythresh for the comparison of Zeit's Landsat branch of Fmask with GNU Octave (fmask4_landsat.py).
##
## Fmask's DetectPotentialFalsePositivePixels.m calls graythresh (bt_pfpl) on a single column of brightness
## temperatures. Octave's graythresh (image package) takes a non-negative float vector as a HISTOGRAM, which MATLAB's
## does not, so it cannot stand for MATLAB there. This is graythresh as MATLAB documents it (R2019b and later): the
## values are taken to uint8 by im2uint8 (a single is an intensity in 0..1: below 0 is 0, above 1 is 255, NaN is 0), the
## 256-bin histogram goes to otsuthresh, whose level is (mean (find (sigma_b^2 == max (sigma_b^2))) - 1) / 255, or 0 if
## that maximum is not finite. Written apart from the Rust one (zeit_core::fmask::mlab::graythresh_otsu), from the same
## description: that is a check of the code, not of MATLAB itself.
function level = graythresh (I)
  I = single (I(:));
  I(isnan (I)) = 0;
  b = uint8 (round (255 * min (max (I, 0), 1)));
  counts = accumarray (double (b) + 1, 1, [256 1]);
  p = counts / sum (counts);
  omega = cumsum (p);
  mu = cumsum (p .* (1:256)');
  mu_t = mu(end);
  sigma_b_squared = (mu_t * omega - mu) .^ 2 ./ (omega .* (1 - omega));
  maxval = max (sigma_b_squared);
  if (isfinite (maxval))
    idx = mean (find (sigma_b_squared == maxval));
    level = (idx - 1) / (256 - 1);
  else
    level = 0.0;
  endif
endfunction
